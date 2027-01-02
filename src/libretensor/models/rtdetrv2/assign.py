"""One-to-one matching of queries and ground truths (DETR, arXiv 2005.12872).

Shapes use ``G`` for the number of ground truths, ``Q`` for the number of queries
and ``C`` for the number of classes. Boxes are normalised ``(cx, cy, w, h)`` unless
stated otherwise.
"""

from __future__ import annotations

import torch
from torch import Tensor

from libretensor.boxes import cxcywh_to_xyxy
from libretensor.models.detr import CostWeights, assign, classification_cost

__all__ = ["CostWeights", "assign", "classification_cost", "iou_and_giou", "match_image", "matching_cost"]


def iou_and_giou(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """IoU and generalised IoU (arXiv 1902.09630) of normalised xyxy boxes.

    ``a [..., 4]``, ``b [..., 4]`` -> two tensors ``[...]``; the leading axes broadcast. There is
    no epsilon: a ground truth has a positive area, which keeps both divisions defined.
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
    """``logits [..., Q, C]``, ``boxes [..., Q, 4]``, ``gt_boxes [G, 4]``, ``gt_labels [G]`` -> ``[..., G, Q]``."""
    boxes, gt_boxes = boxes[..., None, :, :], gt_boxes[:, None]  # [..., 1, Q, 4] and [G, 1, 4]
    cost_cls = classification_cost(logits[..., gt_labels]).transpose(-1, -2)
    cost_l1 = (boxes - gt_boxes).abs().sum(dim=-1)
    _, giou = iou_and_giou(cxcywh_to_xyxy(boxes), cxcywh_to_xyxy(gt_boxes))
    return weights.cls * cost_cls + weights.l1 * cost_l1 - weights.giou * giou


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
