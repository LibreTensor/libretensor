"""Dynamic soft label assignment for one image (RTMDet, arXiv 2212.07784, section 3.3).

Shapes use ``G`` for the number of ground truths and ``A`` for the number of
anchors; floating-point inputs are float32.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import binary_cross_entropy_with_logits

from libretensor.boxes import pairwise_iou
from libretensor.models.grid import STRIDES, AnchorGrid
from libretensor.models.matching import dynamic_k_match, in_box_mask

IOU_COST_WEIGHT = 3.0  # lambda_2 in Eq. 1
CENTRE_COST_ALPHA = 10.0  # alpha in Eq. 4
CENTRE_COST_BETA = 3.0  # beta in Eq. 4, in strides
# Not specified in the RTMDet paper:
DYNAMIC_K_TOPQ = 10  # number of IoUs summed for k
D_MAX = 10.0  # clamp of the centre distance in strides; keeps alpha^distance finite
EPS_IOU = 1e-7  # floor of the IoU inside the logarithm


class Assignment(NamedTuple):
    fg: Tensor  # bool [A], positive anchors
    matched_gt: Tensor  # int64 [A], ground-truth index, -1 for background
    matched_iou: Tensor  # float32 [A], IoU with the matched ground truth, 0 for background


def centre_cell_mask(
    gt_boxes: Tensor, level_sizes: Sequence[tuple[int, int]], strides: Sequence[int] = STRIDES
) -> Tensor:
    """bool ``[G, A]``: on each level, the one cell that contains the box centre (clamped to the map)."""
    centre = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2
    index, offset = [], 0
    for (rows, cols), stride in zip(level_sizes, strides):
        i = (centre[:, 0] / stride).floor().clamp(0, cols - 1).long()
        j = (centre[:, 1] / stride).floor().clamp(0, rows - 1).long()
        index.append(offset + j * cols + i)
        offset += rows * cols
    mask = torch.zeros(gt_boxes.shape[0], offset, dtype=torch.bool, device=gt_boxes.device)
    return mask.scatter_(1, torch.stack(index, dim=1), True)


def candidate_mask(gt_boxes: Tensor, centres: Tensor, level_sizes: Sequence[tuple[int, int]]) -> Tensor:
    """bool ``[G, A]``: in-box anchors, plus the centre cell of every level without an in-box anchor.

    The paper does not define the candidates. The per-level fallback keeps small objects
    trainable: a box narrower than a stride can miss every anchor centre of that level.
    """
    in_box = in_box_mask(gt_boxes, centres)
    levels = in_box.split([rows * cols for rows, cols in level_sizes], dim=1)
    covered = torch.cat([level.any(dim=1, keepdim=True).expand_as(level) for level in levels], dim=1)
    return in_box | (~covered & centre_cell_mask(gt_boxes, level_sizes))


def classification_cost(cls_logits: Tensor, gt_labels: Tensor, iou: Tensor) -> Tensor:
    """Eq. 2: BCE between the logit of the true class and the IoU, times their squared difference.

    ``cls_logits [A, C]``, ``gt_labels [G]``, ``iou [G, A]`` -> ``[G, A]``.
    """
    logits = cls_logits[:, gt_labels].T
    bce = binary_cross_entropy_with_logits(logits, iou, reduction="none")
    return bce * (iou - logits.sigmoid()).square()


def regression_cost(iou: Tensor) -> Tensor:
    """Eq. 3: ``-ln(IoU)``, at most ``-ln(EPS_IOU)``."""
    return -iou.clamp(min=EPS_IOU).log()


def centre_distance(gt_boxes: Tensor, centres: Tensor, strides: Tensor) -> Tensor:
    """``[G, A]``: Euclidean distance from box centre to anchor centre, in strides of the anchor.

    The paper gives no unit. With strides, beta = 3 corresponds to the 3x3 centre region that
    the cost replaces.
    """
    gt_centre = (gt_boxes[:, None, :2] + gt_boxes[:, None, 2:]) / 2
    return (centres[None] - gt_centre).square().sum(dim=-1).sqrt() / strides


def centre_cost(distance: Tensor, alpha: float = CENTRE_COST_ALPHA, beta: float = CENTRE_COST_BETA) -> Tensor:
    """Eq. 4: ``alpha ^ (distance - beta)``, the distance clamped to ``D_MAX``."""
    return alpha ** (distance.clamp(max=D_MAX) - beta)


def total_cost(
    cost_cls: Tensor, cost_reg: Tensor, cost_ctr: Tensor, iou_cost_weight: float = IOU_COST_WEIGHT
) -> Tensor:
    """Eq. 1; :func:`~libretensor.models.matching.dynamic_k_match` excludes the non-candidates."""
    return cost_cls + iou_cost_weight * cost_reg + cost_ctr


@torch.no_grad()
def assign_image(
    gt_boxes: Tensor,
    gt_labels: Tensor,
    pred_boxes: Tensor,
    cls_logits: Tensor,
    grid: AnchorGrid,
    level_sizes: Sequence[tuple[int, int]],
    *,
    iou_cost_weight: float = IOU_COST_WEIGHT,
    alpha: float = CENTRE_COST_ALPHA,
    beta: float = CENTRE_COST_BETA,
    topq: int = DYNAMIC_K_TOPQ,
) -> Assignment:
    """Assign one image.

    ``gt_boxes [G, 4]`` xyxy, ``gt_labels [G]``, decoded ``pred_boxes [A, 4]`` xyxy,
    ``cls_logits [A, C]``; ``level_sizes`` are the ``(H_l, W_l)`` that ``grid`` was built from.
    """
    num_anchors, device = grid.centres.shape[0], grid.centres.device
    cand = candidate_mask(gt_boxes, grid.centres, level_sizes)
    # Only anchors that are a candidate of some ground truth can become positive.
    active = cand.any(dim=0).nonzero()[:, 0]
    iou = pairwise_iou(gt_boxes, pred_boxes[active])
    distance = centre_distance(gt_boxes, grid.centres[active], grid.strides[active])
    cost = total_cost(
        classification_cost(cls_logits[active], gt_labels, iou),
        regression_cost(iou),
        centre_cost(distance, alpha, beta),
        iou_cost_weight,
    )
    active_fg, active_gt = dynamic_k_match(cost, iou, cand[:, active], topq)

    fg = torch.zeros(num_anchors, dtype=torch.bool, device=device)
    matched_gt = torch.full((num_anchors,), -1, dtype=torch.int64, device=device)
    matched_iou = torch.zeros(num_anchors, dtype=torch.float32, device=device)
    fg[active] = active_fg
    matched_gt[active] = active_gt
    matched_iou[active] = torch.where(active_fg, iou.gather(0, active_gt.clamp(min=0)[None])[0], 0.0)
    return Assignment(fg, matched_gt, matched_iou)
