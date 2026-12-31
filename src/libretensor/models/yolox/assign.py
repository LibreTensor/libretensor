"""SimOTA label assignment for one image (YOLOX, arXiv 2107.08430; OTA, arXiv 2103.14259).

Shapes use ``G`` for the number of ground truths and ``A`` for the number of
anchors; floating-point inputs are float32.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn.functional import softplus

from libretensor.boxes import pairwise_iou
from libretensor.models.grid import AnchorGrid
from libretensor.models.matching import dynamic_k_match, in_box_mask

# Not specified in the YOLOX paper:
CENTRE_RADIUS = 2.5  # in strides of the anchor's level: 5 x 5 cells, the centre prior of OTA
IOU_COST_WEIGHT = 3.0
DYNAMIC_K_TOPQ = 10  # OTA uses 20 with five levels instead of three
OUT_OF_BOX_PENALTY = 1.0e4
COST_MAX = 1.0e3  # keeps the penalty dominant


def centre_region_mask(gt_boxes: Tensor, grid: AnchorGrid, radius: float = CENTRE_RADIUS) -> Tensor:
    """bool ``[G, A]``: the anchor centre is less than ``radius`` strides from the box centre in x and in y."""
    gt_centre = (gt_boxes[:, None, :2] + gt_boxes[:, None, 2:]) / 2
    return ((grid.centres[None] - gt_centre).abs() < radius * grid.strides[None, :, None]).all(dim=-1)


def classification_cost(cls_logits: Tensor, gt_labels: Tensor) -> Tensor:
    """One-hot BCE summed over classes: ``cls_logits [A, C]``, ``gt_labels [G]`` -> ``[G, A]``."""
    # softplus(-z) = softplus(z) - z, which avoids a [G, A, C] tensor.
    total = softplus(cls_logits).sum(dim=1, keepdim=True)
    return (total - cls_logits[:, gt_labels]).T


def total_cost(
    cost_cls: Tensor, iou: Tensor, in_box: Tensor, iou_cost_weight: float = IOU_COST_WEIGHT
) -> Tensor:
    """Total cost ``[G, A]``; anchors outside the box rank behind all anchors inside it."""
    cost_reg = -(iou + 1e-8).log()
    base = (cost_cls + iou_cost_weight * cost_reg).clamp(max=COST_MAX)
    return base + OUT_OF_BOX_PENALTY * (~in_box)


@torch.no_grad()
def assign_image(
    gt_boxes: Tensor,
    gt_labels: Tensor,
    pred_boxes: Tensor,
    cls_logits: Tensor,
    grid: AnchorGrid,
    *,
    radius: float = CENTRE_RADIUS,
    iou_cost_weight: float = IOU_COST_WEIGHT,
    topq: int = DYNAMIC_K_TOPQ,
) -> tuple[Tensor, Tensor]:
    """Assign one image -> ``(fg [A] bool, matched_gt [A] int64, -1 for background)``.

    ``gt_boxes [G, 4]`` xyxy, ``gt_labels [G]``, decoded ``pred_boxes [A, 4]`` xyxy,
    ``cls_logits [A, C]``.
    """
    num_anchors, device = grid.centres.shape[0], grid.centres.device
    cand = centre_region_mask(gt_boxes, grid, radius)
    # Only anchors that are a candidate of some ground truth can become positive.
    active = cand.any(dim=0).nonzero()[:, 0]
    iou = pairwise_iou(gt_boxes, pred_boxes[active])
    cost = total_cost(
        classification_cost(cls_logits[active], gt_labels),
        iou,
        in_box_mask(gt_boxes, grid.centres[active]),
        iou_cost_weight,
    )
    active_fg, active_gt = dynamic_k_match(cost, iou, cand[:, active], topq)

    fg = torch.zeros(num_anchors, dtype=torch.bool, device=device)
    matched_gt = torch.full((num_anchors,), -1, dtype=torch.int64, device=device)
    fg[active] = active_fg
    matched_gt[active] = active_gt
    return fg, matched_gt
