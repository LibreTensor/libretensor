"""Label-assignment steps used by several families.

Shapes use ``G`` for the number of ground truths and ``A`` for the number of anchors.
"""

from __future__ import annotations

import torch
from torch import Tensor


def in_box_mask(gt_boxes: Tensor, centres: Tensor) -> Tensor:
    """bool ``[G, A]``: the anchor centre lies strictly inside the ground-truth box."""
    points = centres[None]
    return ((points > gt_boxes[:, None, :2]) & (points < gt_boxes[:, None, 2:])).all(dim=-1)


def dynamic_k_match(cost: Tensor, iou: Tensor, cand: Tensor, topq: int) -> tuple[Tensor, Tensor]:
    """Select positives: ``cost``, ``iou``, ``cand`` (bool) are ``[G, A]`` -> ``(fg [A], matched_gt [A])``.

    Dynamic k estimation of OTA (arXiv 2103.14259): each ground truth takes its
    ``k`` cheapest candidates, ``k`` being the floored sum of its ``topq`` largest
    candidate IoUs, at least 1. An anchor taken by several ground truths goes to
    the cheapest one. Ties: lower anchor index, then lower ground-truth index.
    ``matched_gt`` is -1 for background.
    """
    num_gt, num_anchors = cost.shape
    if num_gt == 0:
        matched_gt = torch.full((num_anchors,), -1, dtype=torch.int64, device=cost.device)
        return matched_gt >= 0, matched_gt

    limit = min(topq, num_anchors)
    # IoU >= 0, so zeros in place of non-candidates do not change the sum.
    top_iou = iou.masked_fill(~cand, 0.0).topk(limit, dim=1).values
    k = torch.minimum(top_iou.sum(dim=1).floor().clamp(min=1), cand.sum(dim=1))

    # A candidate whose cost overflowed must still rank before all other anchors.
    cost = cost.clamp(max=torch.finfo(cost.dtype).max).masked_fill(~cand, torch.inf)
    order = cost.argsort(dim=1, stable=True)[:, :limit]  # k <= limit
    chosen = torch.arange(limit, device=cost.device)[None] < k[:, None]
    selected = torch.zeros_like(cand).scatter_(1, order, chosen)

    # argmin does not guarantee which of several equal minima it returns, hence the amin over indices.
    selected_cost = cost.masked_fill(~selected, torch.inf)
    cheapest = selected & (selected_cost == selected_cost.amin(dim=0))
    gt_index = torch.arange(num_gt, device=cost.device)[:, None]
    first = torch.where(cheapest, gt_index, num_gt).amin(dim=0)
    matched_gt = torch.where(first < num_gt, first, -1)
    return matched_gt >= 0, matched_gt
