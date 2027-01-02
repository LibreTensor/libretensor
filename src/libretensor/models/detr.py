"""Parts used by several set-prediction families: building blocks, matching, postprocess.

A set-prediction detector (DETR, arXiv 2005.12872) emits a fixed number of queries per
image, each with class logits and one box, and is trained with a one-to-one matching of
queries and ground truths. Nothing here has a default that belongs to one family: where the
families differ, each has its own code.

Shapes use ``G`` for the number of ground truths, ``Q`` or ``K`` for the number of queries and
``C`` for the number of classes.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

LOGIT_EPS = 1e-5
CLASS_COST_ALPHA = 0.25
CLASS_COST_GAMMA = 2.0
EPS_LOG = 1e-8  # keeps the logarithms of the class cost finite
COST_LIMIT = 1e8  # the solver clamps the costs to [-COST_LIMIT, COST_LIMIT]; NaN becomes COST_LIMIT


def logit(x: Tensor) -> Tensor:
    """Inverse sigmoid in float32, clamped to about +-11.5."""
    x = x.float().clamp(0.0, 1.0)
    return (x.clamp(min=LOGIT_EPS) / (1.0 - x).clamp(min=LOGIT_EPS)).log()


class ConvBN(nn.Sequential):
    """Convolution without bias, batch normalisation, activation (none by default)."""

    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1, act: type[nn.Module] = nn.Identity) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride, padding=(kernel - 1) // 2, bias=False)
        self.norm = nn.BatchNorm2d(c_out)
        self.act = act()


class RepBlock(nn.Module):
    """Sum of a 3x3 and a 1x1 convolution, each batch-normalised, then SiLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv3 = ConvBN(channels, channels, 3)
        self.conv1 = ConvBN(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.conv3(x) + self.conv1(x))


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention with a separate linear map, and bias, for query, key, value and output."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = math.sqrt(dim / num_heads)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def _split(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)  # [B, M, T, d / M]

    def forward(self, query: Tensor, key: Tensor, value: Tensor, allowed: Tensor | None = None) -> Tensor:
        """``allowed`` is bool ``[B, T_query, T_key]``; every row needs at least one True."""
        q, k, v = self._split(self.query(query)), self._split(self.key(key)), self._split(self.value(value))
        scores = q @ k.transpose(-2, -1) / self.scale
        if allowed is not None:
            scores = scores.masked_fill(~allowed[:, None], -torch.inf)
        return self.out((scores.softmax(dim=-1) @ v).transpose(1, 2).flatten(2))


def initial_offsets(num_heads: int, points: tuple[int, ...]) -> Tensor:
    """Sampling offsets ``[M, P, 2]``: one direction per head, the rank of the point within its level as length."""
    angle = 2 * math.pi * torch.arange(num_heads, dtype=torch.float64) / num_heads
    direction = torch.stack((angle.cos(), angle.sin()), dim=-1)
    direction = direction / direction.abs().amax(dim=-1, keepdim=True)
    rank = torch.cat([torch.arange(1, n + 1) for n in points])
    return (direction[:, None] * rank[:, None]).float()


class CostWeights(NamedTuple):
    """Weights of the three terms of the matching cost."""

    cls: float = 2.0
    l1: float = 5.0
    giou: float = 2.0


def classification_cost(logits: Tensor) -> Tensor:
    """Focal loss of calling the query a positive of the class minus that of calling it a negative.

    ``logits`` are those of the ground truth's class. The other classes of a query add the
    same loss whether or not it is matched, so they do not affect the optimum.
    """
    p = logits.sigmoid()
    positive = CLASS_COST_ALPHA * (1 - p) ** CLASS_COST_GAMMA * -(p + EPS_LOG).log()
    negative = (1 - CLASS_COST_ALPHA) * p**CLASS_COST_GAMMA * -(1 - p + EPS_LOG).log()
    return positive - negative


def assign(cost: Tensor) -> list[tuple[int, int]]:
    """Exact minimum of the rectangular assignment problem.

    Chooses ``min(rows, columns)`` cells of the matrix ``cost``, no two in one row or
    column, with the smallest sum, and returns them as ``(row, column)`` sorted by row.
    Deterministic when several choices are optimal. Non-finite costs are never an error,
    see :data:`COST_LIMIT`.
    """
    matrix = cost.detach().cpu().double().numpy()
    if matrix.size == 0:
        return []
    matrix = np.clip(np.where(np.isnan(matrix), COST_LIMIT, matrix), -COST_LIMIT, COST_LIMIT)
    if matrix.shape[0] > matrix.shape[1]:
        return [(row, column) for column, row in _solve(matrix.T)]
    return sorted(_solve(matrix))


def _solve(matrix: np.ndarray) -> list[tuple[int, int]]:
    """Shortest augmenting paths with potentials (Hungarian algorithm).

    Needs ``rows <= columns`` and finite costs; returns ``(row, column)`` pairs sorted by column.
    Inside, rows and columns count from 1. Column 0 is virtual: it owns the row being inserted
    and is the start of its path.
    """
    rows, columns = matrix.shape
    cost = np.zeros((rows + 1, columns + 1))
    cost[1:, 1:] = matrix
    row_potential = np.zeros(rows + 1)
    column_potential = np.zeros(columns + 1)
    owner = np.zeros(columns + 1, dtype=np.int64)  # row assigned to each column, 0 = free

    for row in range(1, rows + 1):
        owner[0] = row
        current = 0
        slack = np.full(columns + 1, np.inf)  # cheapest reduced cost seen so far into each column
        back = np.zeros(columns + 1, dtype=np.int64)  # column from which that edge came
        visited = np.zeros(columns + 1, dtype=bool)
        while True:
            visited[current] = True
            i = owner[current]
            reduced = cost[i] - row_potential[i] - column_potential
            better = ~visited & (reduced < slack)
            slack[better] = reduced[better]
            back[better] = current
            following = int(np.where(visited, np.inf, slack).argmin())  # the first of equal minima
            delta = slack[following]
            row_potential[owner[visited]] += delta
            column_potential[visited] -= delta
            slack[~visited] -= delta
            current = following
            if owner[current] == 0:
                break
        while current != 0:  # shift the owners along the path back to the virtual column
            owner[current] = owner[back[current]]
            current = int(back[current])

    return [(int(owner[j]) - 1, j - 1) for j in range(1, columns + 1) if owner[j] != 0]


@torch.no_grad()
def query_postprocess(
    raw: dict[str, Tensor], score_thr: float, nms_iou: float, max_det: int
) -> list[dict[str, Tensor]]:
    """Per image ``{"boxes": [K, 4] xyxy, "scores": [K], "labels": [K] int64}``.

    ``raw`` holds ``logits [B, Q, C]`` and ``boxes [B, Q, 4]`` as clipped xyxy pixels. The scores
    are the sigmoids of the logits. Sorted by descending score, ``K <= max_det``. One query may
    yield several classes. The model is trained to emit one box per object, so there is no NMS
    and ``nms_iou`` is ignored.
    """
    results = []
    for logits, boxes in zip(raw["logits"].float(), raw["boxes"].float()):
        scores = logits.sigmoid()
        visible = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        candidate = (scores > score_thr) & visible[:, None]
        query, labels = candidate.nonzero(as_tuple=True)  # ascending (query, class)
        kept_scores = scores[query, labels]
        order = kept_scores.argsort(descending=True, stable=True)[:max_det]
        results.append({"boxes": boxes[query[order]], "scores": kept_scores[order], "labels": labels[order]})
    return results


def align_queries(reference: list[Tensor], other: list[Tensor]) -> tuple[list[Tensor], int]:
    """Bring the queries of ``other`` into the order of ``reference`` -> ``(aligned, queries moved)``.

    Both are ``[logits [B, K, C], boxes [B, K, 4]]``. The order of the queries carries no meaning,
    and two whose selection scores are closer than the rounding noise may change places between
    runtimes. Several queries of an image may also be equal: encoder tokens on the border of a
    large input share one feature, and all of them that are selected give the same output. So the
    reference queries take, one after the other, the nearest query of ``other`` that is still
    free, by the maximum absolute difference. Equal queries are thereby interchangeable.

    The distance is the one the parity check reports, in the units of the outputs. If the new
    order does not lower that difference, ``other`` comes back unchanged.
    """
    distance = torch.cdist(torch.cat(reference, dim=-1), torch.cat(other, dim=-1), p=float("inf"))  # [B, K, K]
    distance = torch.nan_to_num(distance, nan=torch.inf).clamp(max=torch.finfo(distance.dtype).max)
    identity = torch.arange(distance.shape[1])
    order = torch.empty(distance.shape[:2], dtype=torch.int64)
    for image, rows in enumerate(distance):
        taken = torch.zeros(len(rows), dtype=torch.bool)
        for query, row in enumerate(rows):
            order[image, query] = row.masked_fill(taken, torch.inf).argmin()
            taken[order[image, query]] = True
    image = torch.arange(distance.shape[0])[:, None]
    if not distance[image, identity, order].max() < distance[:, identity, identity].max():
        return other, 0
    return [values[image, order] for values in other], int((order != identity).sum())
