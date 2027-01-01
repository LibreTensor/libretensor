"""One-to-one matching of queries and ground truths (DETR, arXiv 2005.12872).

Shapes use ``G`` for the number of ground truths, ``Q`` for the number of queries
and ``C`` for the number of classes. Boxes are normalised ``(cx, cy, w, h)`` unless
stated otherwise.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from libretensor.boxes import box_area, cxcywh_to_xyxy

CLASS_COST_ALPHA = 0.25
CLASS_COST_GAMMA = 2.0
# Not specified in the papers:
EPS_LOG = 1e-8  # keeps the logarithms of the class cost finite
EPS_AREA = 1e-9  # guards the divisions by the areas of union and hull; areas are normalised, of order 1e-6 ... 1
COST_LIMIT = 1e8  # the solver clamps the costs to [-COST_LIMIT, COST_LIMIT]; NaN becomes COST_LIMIT


class CostWeights(NamedTuple):
    """Weights of the three terms of the matching cost."""

    cls: float = 2.0
    l1: float = 5.0
    giou: float = 2.0


def iou_and_giou(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """IoU and generalised IoU (arXiv 1902.09630) of normalised xyxy boxes.

    ``a [..., 4]``, ``b [..., 4]`` -> two tensors ``[...]``; the leading axes broadcast. The
    epsilon differs from :mod:`libretensor.boxes`, whose functions expect pixels.
    """
    inter_wh = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp(min=0)
    hull_wh = torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])
    inter = inter_wh[..., 0] * inter_wh[..., 1]
    hull = hull_wh[..., 0] * hull_wh[..., 1]
    union = box_area(a) + box_area(b) - inter
    iou = inter / (union + EPS_AREA)
    return iou, iou - (hull - union) / (hull + EPS_AREA)


def classification_cost(logits: Tensor) -> Tensor:
    """Focal loss of calling the query a positive of the class minus that of calling it a negative.

    ``logits`` are those of the ground truth's class. The other classes of a query add the
    same loss whether or not it is matched, so they do not affect the optimum.
    """
    p = logits.sigmoid()
    positive = CLASS_COST_ALPHA * (1 - p) ** CLASS_COST_GAMMA * -(p + EPS_LOG).log()
    negative = (1 - CLASS_COST_ALPHA) * p**CLASS_COST_GAMMA * -(1 - p + EPS_LOG).log()
    return positive - negative


def matching_cost(
    logits: Tensor, boxes: Tensor, gt_boxes: Tensor, gt_labels: Tensor, weights: CostWeights = CostWeights()
) -> Tensor:
    """``logits [..., Q, C]``, ``boxes [..., Q, 4]``, ``gt_boxes [G, 4]``, ``gt_labels [G]`` -> ``[..., G, Q]``."""
    boxes, gt_boxes = boxes[..., None, :, :], gt_boxes[:, None]  # [..., 1, Q, 4] and [G, 1, 4]
    cost_cls = classification_cost(logits[..., gt_labels]).transpose(-1, -2)
    cost_l1 = (boxes - gt_boxes).abs().sum(dim=-1)
    _, giou = iou_and_giou(cxcywh_to_xyxy(boxes), cxcywh_to_xyxy(gt_boxes))
    return weights.cls * cost_cls + weights.l1 * cost_l1 - weights.giou * giou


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
def match_image(
    logits: Tensor, boxes: Tensor, gt_boxes: Tensor, gt_labels: Tensor, weights: CostWeights = CostWeights()
) -> list[list[tuple[int, int]]]:
    """Match each of ``S`` output sets of one image on its own.

    ``logits [S, Q, C]``, ``boxes [S, Q, 4]``, ``gt_boxes [G, 4]``, ``gt_labels [G]``, all float32
    except the labels. Returns ``S`` lists of ``min(G, Q)`` pairs ``(ground truth, query)``.
    """
    if gt_boxes.shape[0] == 0:
        return [[] for _ in range(logits.shape[0])]
    # One transfer for all sets.
    return [assign(cost) for cost in matching_cost(logits, boxes, gt_boxes, gt_labels, weights).cpu()]
