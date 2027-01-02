"""Matching of queries and ground truths for D-FINE (arXiv 2410.13842) and the union of several matchings.

Shapes use ``G`` for the number of ground truths, ``Q`` for the number of queries and ``C`` for
the number of classes. Predicted boxes are normalised ``(cx, cy, w, h)`` and may have a width or
height of zero or below; ground truths have a positive size.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from libretensor.boxes import cxcywh_to_xyxy
from libretensor.models.rtdetrv2.assign import CostWeights, assign, classification_cost

NAN_COST = 1.0  # a cost that is not a number counts as this


def to_corners(boxes: Tensor) -> Tensor:
    """``(cx, cy, w, h)`` -> ``(x1, y1, x2, y2)`` with width and height floored at 0; ``[..., 4]``."""
    cx, cy, w, h = boxes.unbind(-1)
    half_w, half_h = 0.5 * w.clamp(min=0), 0.5 * h.clamp(min=0)
    return torch.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), dim=-1)


def iou_and_giou(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """IoU and generalised IoU (arXiv 1902.09630) of xyxy boxes whose corners are in order.

    ``a [..., 4]``, ``b [..., 4]`` -> two tensors ``[...]``; the leading axes broadcast. There is no
    epsilon: the result is finite as long as one of the two boxes has a positive area.
    """
    inter_wh = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp(min=0)
    hull_wh = (torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])).clamp(min=0)
    inter = inter_wh[..., 0] * inter_wh[..., 1]
    hull = hull_wh[..., 0] * hull_wh[..., 1]
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - inter
    iou = inter / union
    return iou, iou - (hull - union) / hull


def matching_cost(
    logits: Tensor, boxes: Tensor, gt_boxes: Tensor, gt_labels: Tensor, weights: CostWeights = CostWeights()
) -> Tensor:
    """``logits [..., Q, C]``, ``boxes [..., Q, 4]``, ``gt_boxes [G, 4]``, ``gt_labels [G]`` -> ``[..., G, Q]``.

    Never NaN or infinite: NaN becomes ``NAN_COST``, an infinity the largest finite number of its sign.
    """
    boxes, gt_boxes = boxes[..., None, :, :], gt_boxes[:, None]  # [..., 1, Q, 4] and [G, 1, 4]
    cost_cls = classification_cost(logits[..., gt_labels]).transpose(-1, -2)
    cost_l1 = (boxes - gt_boxes).abs().sum(dim=-1)
    _, giou = iou_and_giou(to_corners(boxes), cxcywh_to_xyxy(gt_boxes))
    return torch.nan_to_num(weights.cls * cost_cls + weights.l1 * cost_l1 - weights.giou * giou, nan=NAN_COST)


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


def union_set(matchings: Sequence[Sequence[tuple[int, int]]]) -> list[tuple[int, int]]:
    """Merge the matchings of one image into one set of pairs ``(ground truth, query)``, sorted.

    Every query that is matched in any of them appears once, with the ground truth it was paired
    with most often. Among equally frequent ones the pair of the earliest matching wins, so the
    matchings must come in descending priority. A ground truth may appear with several queries.
    """
    votes: dict[int, dict[int, int]] = {}
    for pairs in matchings:
        for gt, query in pairs:
            counts = votes.setdefault(query, {})
            counts[gt] = counts.get(gt, 0) + 1
    # max returns the first of equal counts, and a dict keeps the order of first appearance.
    return sorted((max(counts, key=counts.__getitem__), query) for query, counts in votes.items())
