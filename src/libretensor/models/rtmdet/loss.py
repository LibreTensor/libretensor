"""Training criterion of the RTMDet family (arXiv 2212.07784).

The paper names GIoU as the box loss and trains the classes with the IoU as soft label,
but gives neither the classification loss nor the weights. Quality focal loss, the box
weight 2 and the division by the number of positives follow GFL (arXiv 2006.04388).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.functional import binary_cross_entropy_with_logits

from libretensor.boxes import elementwise_giou
from libretensor.models import validate
from libretensor.models.grid import AnchorGrid, decode_boxes, flatten_raw, grid_for_raw
from libretensor.models.rtmdet.assign import (
    CENTRE_COST_ALPHA,
    CENTRE_COST_BETA,
    DYNAMIC_K_TOPQ,
    IOU_COST_WEIGHT,
    assign_image,
)

CRITERION_DEFAULTS: dict[str, Any] = {
    "box_loss_weight": 2.0,
    "iou_cost_weight": IOU_COST_WEIGHT,
    "center_cost_alpha": CENTRE_COST_ALPHA,
    "center_cost_beta": CENTRE_COST_BETA,
    "dynamic_k_topq": DYNAMIC_K_TOPQ,
}


def quality_focal_loss(logits: Tensor, target: Tensor) -> Tensor:
    """``|y - sigmoid(z)|^2 * BCE(z, y)`` per element; both factors carry gradient."""
    bce = binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (target - logits.sigmoid()).square() * bce


class RtmdetCriterion(nn.Module):
    """Dynamic soft label assignment plus quality focal and GIoU loss.

    Every term is summed over the batch and divided by the number of positives.
    Only the :data:`CRITERION_DEFAULTS` keys of ``cfg`` are read.
    """

    def __init__(self, num_classes: int, cfg: dict[str, Any]) -> None:
        super().__init__()
        options = {**CRITERION_DEFAULTS, **cfg}
        self.num_classes = num_classes
        self.box_loss_weight = float(validate.positive("box_loss_weight", options["box_loss_weight"]))
        self.iou_cost_weight = float(validate.positive("iou_cost_weight", options["iou_cost_weight"]))
        self.center_cost_alpha = float(validate.positive("center_cost_alpha", options["center_cost_alpha"]))
        if self.center_cost_alpha <= 1:
            raise ValueError(f"center_cost_alpha must be greater than 1, got {self.center_cost_alpha!r}")
        self.center_cost_beta = float(validate.positive("center_cost_beta", options["center_cost_beta"]))
        self.dynamic_k_topq = validate.integer("dynamic_k_topq", options["dynamic_k_topq"], minimum=1)

    def forward(self, raw: Sequence[Tensor], targets: Sequence[dict]) -> dict[str, Tensor]:
        with torch.autocast(device_type=raw[0].device.type, enabled=False):
            return self._loss(raw, targets)

    def _loss(self, raw: Sequence[Tensor], targets: Sequence[dict]) -> dict[str, Tensor]:
        flat = flatten_raw(raw)  # float32 [B, A, 4 + C]
        if flat.shape[2] != 4 + self.num_classes:
            raise ValueError(f"raw output has {flat.shape[2]} channels, expected {4 + self.num_classes}")
        if flat.shape[0] != len(targets):
            raise ValueError(f"raw output has batch size {flat.shape[0]} but there are {len(targets)} targets")
        grid = grid_for_raw(raw)
        level_sizes = [(out.shape[2], out.shape[3]) for out in raw]
        fg, gt_boxes, gt_labels, quality = self._assign(flat.detach(), grid, level_sizes, targets)

        num_pos = fg.sum()
        normaliser = num_pos.clamp(min=1)

        # Positives in (image, anchor) order, the order of gt_boxes, gt_labels and quality.
        image_index, anchor_index = fg.nonzero(as_tuple=True)

        cls_logits = flat[..., 4:]
        soft_target = torch.zeros_like(cls_logits)
        soft_target[image_index, anchor_index, gt_labels] = quality.clamp(0.0, 1.0)
        loss_cls = quality_focal_loss(cls_logits, soft_target).sum() / normaliser

        pred_boxes = decode_boxes(
            flat[image_index, anchor_index, :4], grid.corners[anchor_index], grid.strides[anchor_index]
        )
        loss_box = self.box_loss_weight * (1.0 - elementwise_giou(pred_boxes, gt_boxes)).sum() / normaliser

        return {
            "loss": loss_cls + loss_box,
            "loss_cls": loss_cls.detach(),
            "loss_box": loss_box.detach(),
            "num_pos": num_pos.to(flat.dtype),
        }

    def _assign(
        self, flat: Tensor, grid: AnchorGrid, level_sizes: list[tuple[int, int]], targets: Sequence[dict]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Assign every image: ``fg [B, A]`` and, per positive, the matched box, its label and the IoU."""
        decoded = decode_boxes(flat[..., :4], grid.corners, grid.strides)
        fg, boxes, labels, quality = [], [], [], []
        for index, target in enumerate(targets):
            image_boxes = target["boxes"].float().reshape(-1, 4)
            image_labels = target["labels"].long()
            result = assign_image(
                image_boxes,
                image_labels,
                decoded[index],
                flat[index, :, 4:],
                grid,
                level_sizes,
                iou_cost_weight=self.iou_cost_weight,
                alpha=self.center_cost_alpha,
                beta=self.center_cost_beta,
                topq=self.dynamic_k_topq,
            )
            matched = result.matched_gt[result.fg]
            fg.append(result.fg)
            boxes.append(image_boxes[matched])
            labels.append(image_labels[matched])
            quality.append(result.matched_iou[result.fg])
        return torch.stack(fg), torch.cat(boxes), torch.cat(labels), torch.cat(quality)
