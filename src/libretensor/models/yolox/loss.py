"""Training criterion of the YOLOX family (arXiv 2107.08430)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.functional import binary_cross_entropy_with_logits, one_hot

from libretensor.boxes import elementwise_giou, elementwise_iou
from libretensor.models import validate
from libretensor.models.grid import AnchorGrid, decode_boxes, encode_boxes, flatten_raw, grid_for_raw
from libretensor.models.yolox.assign import CENTRE_RADIUS, DYNAMIC_K_TOPQ, IOU_COST_WEIGHT, assign_image

CRITERION_DEFAULTS: dict[str, Any] = {
    "box_loss": "iou",  # "iou" or "giou"
    "box_loss_weight": 5.0,
    "center_radius": CENTRE_RADIUS,
    "iou_cost_weight": IOU_COST_WEIGHT,
    "dynamic_k_topq": DYNAMIC_K_TOPQ,
    "final_epochs": 15,  # L1 is on in these last epochs; same default as the augmentation
    "l1_from_start": False,
}


class YoloxCriterion(nn.Module):
    """SimOTA assignment plus box, objectness, class and optional L1 loss.

    Every term is summed over the batch and divided by the number of positives.
    Only the :data:`CRITERION_DEFAULTS` keys of ``cfg`` are read.
    """

    def __init__(self, num_classes: int, cfg: dict[str, Any]) -> None:
        super().__init__()
        options = {**CRITERION_DEFAULTS, **cfg}
        self.num_classes = num_classes
        self.box_loss = validate.choice("box_loss", options["box_loss"], ("iou", "giou"))
        self.box_loss_weight = float(validate.positive("box_loss_weight", options["box_loss_weight"]))
        self.center_radius = float(validate.positive("center_radius", options["center_radius"]))
        self.iou_cost_weight = float(validate.positive("iou_cost_weight", options["iou_cost_weight"]))
        self.dynamic_k_topq = validate.integer("dynamic_k_topq", options["dynamic_k_topq"], minimum=1)
        self.final_epochs = validate.integer("final_epochs", options["final_epochs"], minimum=0)
        self.l1_enabled: bool = validate.boolean("l1_from_start", options["l1_from_start"])

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        """Switch L1 on in the last ``final_epochs`` epochs (``epoch`` is 0-based); never off."""
        if epoch >= total_epochs - self.final_epochs:
            self.l1_enabled = True

    def forward(self, raw: Sequence[Tensor], targets: Sequence[dict]) -> dict[str, Tensor]:
        with torch.autocast(device_type=raw[0].device.type, enabled=False):
            return self._loss(raw, targets)

    def _loss(self, raw: Sequence[Tensor], targets: Sequence[dict]) -> dict[str, Tensor]:
        flat = flatten_raw(raw)  # float32 [B, A, 5 + C]
        if flat.shape[2] != 5 + self.num_classes:
            raise ValueError(f"raw output has {flat.shape[2]} channels, expected {5 + self.num_classes}")
        if flat.shape[0] != len(targets):
            raise ValueError(f"raw output has batch size {flat.shape[0]} but there are {len(targets)} targets")
        grid = grid_for_raw(raw)
        fg, gt_boxes, gt_labels = self._assign(flat.detach(), grid, targets)

        num_pos = fg.sum()
        normaliser = num_pos.clamp(min=1)

        # Positives in (image, anchor) order, the order of gt_boxes and gt_labels.
        # Without positives every sum below is over an empty tensor: zero, with a graph.
        image_index, anchor_index = fg.nonzero(as_tuple=True)
        positive = flat[image_index, anchor_index]
        corners, strides = grid.corners[anchor_index], grid.strides[anchor_index]
        pred_boxes = decode_boxes(positive[:, :4], corners, strides)

        iou = elementwise_iou(pred_boxes, gt_boxes)
        overlap = iou if self.box_loss == "iou" else elementwise_giou(pred_boxes, gt_boxes)
        loss_box = self.box_loss_weight * (1.0 - overlap).sum() / normaliser

        obj_logits = flat[..., 4]
        obj_target = torch.zeros_like(obj_logits)
        # The paper calls this branch "IoU-aware" without defining the target; the plain IoU is used here.
        obj_target[image_index, anchor_index] = iou.detach().clamp(0.0, 1.0)
        loss_obj = binary_cross_entropy_with_logits(obj_logits, obj_target, reduction="sum") / normaliser

        cls_target = one_hot(gt_labels, self.num_classes).to(flat.dtype)
        loss_cls = binary_cross_entropy_with_logits(positive[:, 5:], cls_target, reduction="sum") / normaliser

        if self.l1_enabled:
            l1_target = encode_boxes(gt_boxes, corners, strides)
            loss_l1 = (positive[:, :4] - l1_target).abs().sum() / normaliser
        else:
            loss_l1 = flat.new_zeros(())

        return {
            "loss": loss_box + loss_obj + loss_cls + loss_l1,
            "loss_box": loss_box.detach(),
            "loss_obj": loss_obj.detach(),
            "loss_cls": loss_cls.detach(),
            "loss_l1": loss_l1.detach(),
            "num_pos": num_pos.to(flat.dtype),
        }

    def _assign(self, flat: Tensor, grid: AnchorGrid, targets: Sequence[dict]) -> tuple[Tensor, Tensor, Tensor]:
        """Assign every image: ``fg [B, A]`` and the matched box and label of each positive."""
        decoded = decode_boxes(flat[..., :4], grid.corners, grid.strides)
        fg, boxes, labels = [], [], []
        for index, target in enumerate(targets):
            image_boxes = target["boxes"].float().reshape(-1, 4)
            image_labels = target["labels"].long()
            image_fg, matched_gt = assign_image(
                image_boxes,
                image_labels,
                decoded[index],
                flat[index, :, 5:],
                grid,
                radius=self.center_radius,
                iou_cost_weight=self.iou_cost_weight,
                topq=self.dynamic_k_topq,
            )
            matched = matched_gt[image_fg]
            fg.append(image_fg)
            boxes.append(image_boxes[matched])
            labels.append(image_labels[matched])
        return torch.stack(fg), torch.cat(boxes), torch.cat(labels)
