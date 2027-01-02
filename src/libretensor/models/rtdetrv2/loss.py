"""Training criterion of the RT-DETRv2 family (arXiv 2407.17140, 2304.08069).

The RT-DETR papers print the weights of the loss and the alpha and gamma of its class term, but
not its form. Varifocal loss (arXiv 2008.13367) with the IoU of the matched pair as target has the
same alpha and gamma and ties the class score to the localisation, as the papers ask for.

Every logit of every query enters the class term, those of padding slots and of negative
denoising slots as background.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.functional import binary_cross_entropy_with_logits

from libretensor.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh
from libretensor.models import validate
from libretensor.models.rtdetrv2.assign import CostWeights, iou_and_giou, match_image
from libretensor.models.rtdetrv2.denoise import slot_layout

VFL_ALPHA = 0.75
VFL_GAMMA = 2.0

CRITERION_DEFAULTS: dict[str, Any] = {
    "cost_class": 2.0,
    "cost_l1": 5.0,
    "cost_giou": 2.0,
    "loss_class": 1.0,
    "loss_l1": 5.0,
    "loss_giou": 2.0,
}


class Pairs(NamedTuple):
    """Matched pairs of ``S`` output sets, one entry per pair, all int64 ``[P]``."""

    set_index: Tensor
    image: Tensor
    query: Tensor
    gt: Tensor  # index into the ground truths of the whole batch


def varifocal_loss(logits: Tensor, target: Tensor, matched: Tensor) -> Tensor:
    """BCE per element, weighted by the target where ``matched`` (bool) is set, else by ``alpha * p^gamma``.

    The weight carries no gradient. A matched element whose target is 0 therefore has the value 0
    and no gradient; it is not treated as background.
    """
    background = VFL_ALPHA * logits.detach().sigmoid() ** VFL_GAMMA
    weight = torch.where(matched, target, background)
    return weight * binary_cross_entropy_with_logits(logits, target, reduction="none")


def denoising_positives(num_gt: Sequence[int], dn_groups: Tensor | None, width: int) -> tuple[Tensor, int]:
    """Rebuild which of the ``width`` denoising slots of every image reconstructs which ground truth.

    ``dn_groups`` is the number of groups ``R``. A group is ``2 g`` slots, ``g = width / (2 R)``:
    ``g`` positive slots in the order of the ground truths, then ``g`` negative ones. Returns the
    positive slots that have a ground truth, ``[P, 3]`` as ``(image, slot, batch-wide ground-truth
    index)``, and ``R``. Raises ``ValueError`` if slots, groups and ground truths do not fit.
    """
    integer = dn_groups is not None and not dn_groups.is_floating_point() and dn_groups.dtype != torch.bool
    if not integer or dn_groups.numel() != 1 or dn_groups.ndim != 0:
        got = None if dn_groups is None else (dn_groups.dtype, tuple(dn_groups.shape))
        raise ValueError(f"dn_groups must be an integer scalar tensor, got {got}")
    groups = int(dn_groups)
    if groups < 1 or width % (2 * groups):
        raise ValueError(f"{width} denoising slots cannot be {groups} groups of positive and negative slots")
    per_kind = width // (2 * groups)
    if max(num_gt, default=0) > per_kind:
        raise ValueError(
            f"an image has {max(num_gt)} ground truths, but a denoising group has only {per_kind} positive slots"
        )
    layout = slot_layout(num_gt, groups, per_kind)
    image, slot = (layout.real & ~layout.negative[None]).nonzero(as_tuple=True)
    first_gt = torch.tensor([0, *num_gt[:-1]], dtype=torch.int64).cumsum(0)
    return torch.stack((image, slot, first_gt[image] + layout.gt_index[slot]), dim=1), groups


class Rtdetrv2Criterion(nn.Module):
    """Set loss of every decoder layer and of the query selection, plus the loss of the denoising slots.

    Each output set has its own one-to-one matching and weight 1. The class term is summed over
    all queries and classes, the box terms over the matched pairs; all are divided by the number
    of ground truths in the batch, for denoising slots times the number of groups. Only the
    :data:`CRITERION_DEFAULTS` keys of ``cfg`` are read.
    """

    def __init__(self, num_classes: int, cfg: dict[str, Any]) -> None:
        super().__init__()
        options = {**CRITERION_DEFAULTS, **cfg}
        self.num_classes = num_classes
        self.cost_weights = CostWeights(
            *(_non_negative(key, options[key]) for key in ("cost_class", "cost_l1", "cost_giou"))
        )
        if not any(self.cost_weights):
            raise ValueError("cost_class, cost_l1 and cost_giou must not all be 0")
        self.loss_class = float(validate.positive("loss_class", options["loss_class"]))
        self.loss_l1 = float(validate.positive("loss_l1", options["loss_l1"]))
        self.loss_giou = float(validate.positive("loss_giou", options["loss_giou"]))

    def forward(self, raw: dict[str, Any], targets: Sequence[dict]) -> dict[str, Tensor]:
        train = raw.get("train")
        if train is None:
            raise ValueError('the criterion needs raw["train"], which the model returns in training mode only')
        with torch.autocast(device_type=train["dec_logits"].device.type, enabled=False):
            return self._loss(train, targets)

    def _loss(self, train: dict[str, Tensor], targets: Sequence[dict]) -> dict[str, Tensor]:
        dec_logits, dec_boxes = train["dec_logits"].float(), train["dec_boxes"].float()  # [L, B, D + K, ...]
        enc_logits, enc_boxes = train["enc_logits"].float(), train["enc_boxes"].float()  # [B, K, ...]
        num_layers, batch, width, classes = dec_logits.shape
        if classes != self.num_classes:
            raise ValueError(f"raw output has {classes} classes, expected {self.num_classes}")
        if batch != len(targets):
            raise ValueError(f"raw output has batch size {batch} but there are {len(targets)} targets")
        num_dn = width - enc_logits.shape[1]
        if num_dn < 0:
            raise ValueError(f"the decoder has {width} queries, fewer than the {enc_logits.shape[1]} selected ones")
        device = dec_logits.device

        num_gt = [len(target["labels"]) for target in targets]
        normaliser = max(sum(num_gt), 1)
        height_width = train["size"].float()
        scale = height_width.flip(0).repeat(2)  # (W, H, W, H)
        gt_boxes = xyxy_to_cxcywh(torch.cat([t["boxes"].float().reshape(-1, 4) for t in targets]).to(device)) / scale
        gt_labels = torch.cat([t["labels"].long() for t in targets]).to(device)

        # The sets are the decoder layers in order, then the query selection.
        logits = torch.cat((dec_logits[:, :, num_dn:], enc_logits[None]))
        boxes = torch.cat((dec_boxes[:, :, num_dn:], enc_boxes[None]))
        pairs = self._match(logits.detach(), boxes.detach(), gt_boxes, gt_labels, num_gt)
        terms = self._set_loss(logits, boxes, pairs, gt_boxes, gt_labels, normaliser)
        totals = terms.sum(dim=0)
        last = num_layers - 1

        loss_dn = logits.new_zeros(())
        if num_dn > 0:
            positives, groups = denoising_positives(num_gt, train.get("dn_groups"), num_dn)
            layer = torch.arange(num_layers, device=device).repeat_interleave(positives.shape[0])
            dn_pairs = Pairs(layer, *positives.to(device).repeat(num_layers, 1).unbind(1))
            loss_dn = self._set_loss(
                dec_logits[:, :, :num_dn], dec_boxes[:, :, :num_dn], dn_pairs, gt_boxes, gt_labels, normaliser * groups
            ).sum()

        return {
            "loss": totals.sum() + loss_dn,
            "loss_vfl": terms[0, last].detach(),
            "loss_l1": terms[1, last].detach(),
            "loss_giou": terms[2, last].detach(),
            "loss_aux": totals[:last].sum().detach(),
            "loss_enc": totals[num_layers].detach(),
            "loss_dn": loss_dn.detach(),
            "num_gt": logits.new_tensor(float(sum(num_gt))),
        }

    def _match(
        self, logits: Tensor, boxes: Tensor, gt_boxes: Tensor, gt_labels: Tensor, num_gt: Sequence[int]
    ) -> Pairs:
        """Match every set of every image: ``logits [S, B, K, C]``, ``boxes [S, B, K, 4]``."""
        rows = []
        offset = 0
        for image, count in enumerate(num_gt):
            own = slice(offset, offset + count)
            matches = match_image(
                logits[:, image], boxes[:, image], gt_boxes[own], gt_labels[own], self.cost_weights
            )
            rows += [(s, image, q, offset + g) for s, pairs in enumerate(matches) for g, q in pairs]
            offset += count
        return Pairs(*torch.tensor(rows, dtype=torch.int64, device=logits.device).reshape(-1, 4).unbind(1))

    def _set_loss(
        self, logits: Tensor, boxes: Tensor, pairs: Pairs, gt_boxes: Tensor, gt_labels: Tensor, normaliser: int
    ) -> Tensor:
        """Weighted class, L1 and GIoU term of every set: ``[3, S]``.

        ``logits [S, B, Q, C]``, ``boxes [S, B, Q, 4]``. The target of a pair is its IoU, at the
        class of its ground truth; every other element has the target 0.
        """
        matched = boxes[pairs.set_index, pairs.image, pairs.query]
        wanted = gt_boxes[pairs.gt]
        iou, giou = iou_and_giou(cxcywh_to_xyxy(matched), cxcywh_to_xyxy(wanted))

        element = (pairs.set_index, pairs.image, pairs.query, gt_labels[pairs.gt])
        target = torch.zeros_like(logits)
        target[element] = iou.detach()
        is_matched = torch.zeros_like(logits, dtype=torch.bool)
        is_matched[element] = True
        loss_cls = varifocal_loss(logits, target, is_matched).sum(dim=(1, 2, 3))

        def per_set(values: Tensor) -> Tensor:
            return values.new_zeros(logits.shape[0]).index_add(0, pairs.set_index, values)

        loss_l1 = per_set((matched - wanted).abs().sum(dim=-1))
        loss_giou = per_set(1.0 - giou)
        weighted = (self.loss_class * loss_cls, self.loss_l1 * loss_l1, self.loss_giou * loss_giou)
        return torch.stack(weighted) / normaliser


def _non_negative(key: str, value: Any) -> float:
    number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if not number or value < 0:
        raise ValueError(f"{key} must be a number >= 0, got {value!r}")
    return float(value)
