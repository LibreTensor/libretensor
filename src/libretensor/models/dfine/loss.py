"""Training criterion of the D-FINE family (arXiv 2410.13842).

The paper prints the five weights of the loss and, as equations, its two new terms: the
fine-grained localisation loss on the edge distributions and the distillation of the last layer's
distributions into the layers before it. Reductions, normalisers and the treatment of the initial
box, of the query selection and of the denoising slots are not in the paper and are design choices.

Localisation terms of all output sets use one union of their matchings, classification terms the
matching of the set itself.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.functional import binary_cross_entropy_with_logits

from libretensor.boxes import xyxy_to_cxcywh
from libretensor.models import validate
from libretensor.models.detr import CostWeights
from libretensor.models.dfine.assign import iou_and_giou, match_image, to_corners, union_set
from libretensor.models.dfine.denoise import slot_layout
from libretensor.models.dfine.network import NETWORK_DEFAULTS, check_fdr, weighting_function

VFL_ALPHA = 0.75
VFL_GAMMA = 2.0
CLASS_LOSSES = ("vfl", "mal")  # varifocal, or the matchability-aware loss of DEIM (arXiv 2412.04234)
MAL_GAMMA = 1.5
SIZE_GUARD = 1e-16  # divided by fdr_c, added to the size of the initial box before it divides

CRITERION_DEFAULTS: dict[str, Any] = {
    "cost_class": 2.0,
    "cost_l1": 5.0,
    "cost_giou": 2.0,
    "loss_class": 1.0,
    "loss_l1": 5.0,
    "loss_giou": 2.0,
    "loss_fgl": 0.15,
    "loss_ddf": 1.5,
    "distill_temperature": 5.0,
}

TRAIN_ENTRIES = (
    "size", "dec_logits", "dec_boxes", "enc_logits", "enc_boxes", "pre_logits", "pre_boxes", "dist_logits",
)


class Pairs(NamedTuple):
    """Pairs of a query and a ground truth, one entry per pair, all int64 ``[P]``."""

    image: Tensor
    query: Tensor
    gt: Tensor  # index into the ground truths of the whole batch


def varifocal_loss(logits: Tensor, target: Tensor, positive: Tensor) -> Tensor:
    """BCE per element (arXiv 2008.13367), weighted by the target where ``positive``, else by ``alpha * p^gamma``.

    The weight carries no gradient. A positive element with target 0 has weight 0.
    """
    weight = torch.where(positive, target, VFL_ALPHA * logits.detach().sigmoid() ** VFL_GAMMA)
    return weight * binary_cross_entropy_with_logits(logits, target, reduction="none")


def matchability_loss(logits: Tensor, iou: Tensor, positive: Tensor, gamma: float) -> Tensor:
    """BCE per element against ``iou^gamma`` (DEIM, arXiv 2412.04234); weight 1 where ``positive``, else ``p^gamma``.

    ``iou`` is 0 where not ``positive``. Neither the weight nor the target carries gradient. A
    positive element with IoU 0 has the full weight and the target 0.
    """
    weight = torch.where(positive, torch.ones_like(iou), logits.detach().sigmoid() ** gamma)
    return weight * binary_cross_entropy_with_logits(logits, iou.detach() ** gamma, reduction="none")


def fgl_targets(base: Tensor, gt_corners: Tensor, table: Tensor, guard: float) -> tuple[Tensor, Tensor]:
    """The two bins next to the offset that moves each edge of ``base`` onto the ground truth.

    ``base [P, 4]`` cxcywh, ``gt_corners [P, 4]`` xyxy -> ``(left [P, 4] int64, weight [P, 4])``: the
    lower bin and its weight; the bin above it has the rest. An offset outside the table is
    clamped to its ends.
    """
    cx, cy, w, h = base.unbind(-1)
    w, h = w + guard, h + guard
    x1, y1, x2, y2 = gt_corners.unbind(-1)
    offset = torch.stack(((cx - x1) / w, (cy - y1) / h, (x2 - cx) / w, (y2 - cy) / h), dim=-1) - 0.5
    offset = offset.clamp(table[0], table[-1])
    left = ((table[:-1] <= offset[..., None]).sum(dim=-1) - 1).clamp(min=0)
    low, high = table[left], table[left + 1]
    return left, (high - offset) / (high - low)


def fgl_cross_entropy(dist_logits: Tensor, left: Tensor, weight: Tensor) -> Tensor:
    """Cross-entropy of edge distributions ``[..., 4, Q]`` with the two bins of :func:`fgl_targets` -> ``[..., 4]``."""
    log_prob = dist_logits.log_softmax(dim=-1)
    left = left.expand(log_prob.shape[:-1])[..., None]  # the targets may lack leading axes
    lower = log_prob.gather(-1, left)[..., 0]
    upper = log_prob.gather(-1, left + 1)[..., 0]
    return -weight * lower - (1 - weight) * upper


def union_ratio(matched: int, unmatched: int) -> float:
    """Share of the matched group in the distillation loss: ``sqrt(m) / (sqrt(m) + sqrt(u))``."""
    return math.sqrt(matched) / (math.sqrt(matched) + math.sqrt(unmatched)) if matched else 0.0


def ddf_loss(
    student: Tensor, teacher: Tensor, weight: Tensor, matched: Tensor, ratio: float, temperature: float
) -> Tensor:
    """Divergence of the student's edge distributions from the teacher's, softened by ``temperature``.

    ``student``, ``teacher [..., 4, Q]`` logits, ``weight [...]`` and the bool ``matched [...]`` per
    query. The mean over the edges of the matched queries gets the share ``ratio``, that over the
    others the rest; an empty group counts as 0. Exactly 0 if the two logit tensors are equal.
    """
    teacher = teacher.detach()
    if torch.equal(student, teacher):
        return student.new_zeros(())
    target = (teacher / temperature).softmax(dim=-1)
    difference = target.log() - (student / temperature).log_softmax(dim=-1)
    divergence = torch.where(target > 0, target * difference, torch.zeros_like(target)).sum(dim=-1)
    element = weight[..., None] * temperature**2 * divergence
    in_union, others = element[matched], element[~matched]
    mean_m = in_union.sum() / max(in_union.numel(), 1)
    mean_u = others.sum() / max(others.numel(), 1)
    return ratio * mean_m + (1 - ratio) * mean_u


class DfineCriterion(nn.Module):
    """Loss of every decoder layer, of the initial box and of the query selection, ordinary and denoising queries.

    Each output set has its own one-to-one matching for its class term, which is summed over all
    queries and classes and divided by the number of ground truths. The box terms and the
    fine-grained localisation term of all sets run over the union of the matchings and are divided
    by its size. Denoising slots need no matching; their terms are divided by the number of positive
    slots. The distillation term is a weighted mean per layer. A term that is not finite is replaced
    (NaN by 0, an infinity by the largest finite number) and counted in ``num_nan``.

    Four entries of the result are not part of the loss: the mean IoU with their ground truths of
    the initial boxes and of the last layer's boxes, over the pairs of the union (``iou_pre``,
    ``iou_last``) and over the positive denoising slots (``iou_dn_pre``, ``iou_dn_last``); 0
    without pairs.

    Only the :data:`CRITERION_DEFAULTS` keys of ``cfg`` and those of the weighting function are read.

    ``class_loss`` and ``mal_gamma`` are not configuration keys of this family: "vfl" is D-FINE, and
    "mal" replaces the class term of every output set by :func:`matchability_loss` for a family that
    trains as DEIM does. The entry of the last layer's class term is then called ``loss_mal``.
    """

    def __init__(
        self, num_classes: int, cfg: dict[str, Any], class_loss: str = "vfl", mal_gamma: float = MAL_GAMMA
    ) -> None:
        super().__init__()
        self.class_loss = validate.choice("class_loss", class_loss, CLASS_LOSSES)
        self.mal_gamma = float(validate.positive("mal_gamma", mal_gamma))
        table_defaults = {key: NETWORK_DEFAULTS[key] for key in ("fdr_bins", "fdr_a", "fdr_c")}
        options = {**table_defaults, **CRITERION_DEFAULTS, **cfg}
        check_fdr(options)
        self.num_classes = num_classes
        self.cost_weights = CostWeights(
            *(_non_negative(key, options[key]) for key in ("cost_class", "cost_l1", "cost_giou"))
        )
        if not any(self.cost_weights):
            raise ValueError("cost_class, cost_l1 and cost_giou must not all be 0")
        self.loss_class = float(validate.positive("loss_class", options["loss_class"]))
        self.loss_l1 = float(validate.positive("loss_l1", options["loss_l1"]))
        self.loss_giou = float(validate.positive("loss_giou", options["loss_giou"]))
        self.loss_fgl = _non_negative("loss_fgl", options["loss_fgl"])
        self.loss_ddf = _non_negative("loss_ddf", options["loss_ddf"])
        self.temperature = float(validate.positive("distill_temperature", options["distill_temperature"]))
        self.bins: int = options["fdr_bins"]
        self.size_guard = SIZE_GUARD / options["fdr_c"]
        table = weighting_function(options["fdr_bins"], options["fdr_a"], options["fdr_c"])
        self.register_buffer("table", table, persistent=False)

    def forward(self, raw: dict[str, Any], targets: Sequence[dict]) -> dict[str, Tensor]:
        train = raw.get("train")
        if train is None:
            raise ValueError('the criterion needs raw["train"], which the model returns in training mode only')
        missing = [key for key in TRAIN_ENTRIES if train.get(key) is None]
        if missing:
            raise ValueError(f'raw["train"] lacks {", ".join(missing)}')
        with torch.autocast(device_type=train["dec_logits"].device.type, enabled=False):
            return self._loss(train, targets)

    def _loss(self, train: dict[str, Tensor], targets: Sequence[dict]) -> dict[str, Tensor]:
        dec_logits, dec_boxes = train["dec_logits"].float(), train["dec_boxes"].float()  # [L, B, D + K, ...]
        pre_logits, pre_boxes = train["pre_logits"].float(), train["pre_boxes"].float()  # [B, D + K, ...]
        enc_logits, enc_boxes = train["enc_logits"].float(), train["enc_boxes"].float()  # [B, K, ...]
        dist = train["dist_logits"].float()  # [L, B, D + K, 4, Q]
        num_layers, batch, width, classes = dec_logits.shape
        if classes != self.num_classes:
            raise ValueError(f"raw output has {classes} classes, expected {self.num_classes}")
        if batch != len(targets):
            raise ValueError(f"raw output has batch size {batch} but there are {len(targets)} targets")
        if dist.shape[-1] != self.bins + 1:
            raise ValueError(f"dist_logits has {dist.shape[-1]} bins per edge, expected fdr_bins + 1 = {self.bins + 1}")
        queries = enc_logits.shape[1]
        num_dn = width - queries
        if num_dn < 0:
            raise ValueError(f"the decoder has {width} queries, fewer than the {queries} selected ones")
        device = dec_logits.device
        table = self.table.to(device)

        num_gt = [len(target["labels"]) for target in targets]
        scale = train["size"].float().flip(0).repeat(2)  # (W, H, W, H)
        gt_corners = torch.cat([t["boxes"].float().reshape(-1, 4) for t in targets]).to(device) / scale
        gt_boxes = xyxy_to_cxcywh(gt_corners)
        gt_labels = torch.cat([t["labels"].long() for t in targets]).to(device)
        ground_truth = (gt_corners, gt_labels)

        # The ordinary sets are the decoder layers in order, then the initial box and the query selection.
        logits = torch.cat((dec_logits[:, :, num_dn:], pre_logits[None, :, num_dn:], enc_logits[None]))
        boxes = torch.cat((dec_boxes[:, :, num_dn:], pre_boxes[None, :, num_dn:], enc_boxes[None]))
        own, union = self._match(logits.detach(), boxes.detach(), gt_boxes, gt_labels, num_gt)
        num_union = int(union.image.shape[0])
        terms, iou = self._set_terms(
            logits, boxes, dist[:, :, num_dn:], own, union, ground_truth, max(sum(num_gt), 1), max(num_union, 1), table,
        )

        ratio = union_ratio(num_union, batch * queries - num_union)
        in_union = torch.zeros((batch, queries), dtype=torch.bool, device=device)
        in_union[union.image, union.query] = True
        ddf = self._distillation(
            dist[:, :, num_dn:], dec_logits[-1, :, num_dn:], in_union, (union.image, union.query), iou, ratio
        )

        dn_terms, dn_ddf = terms.new_zeros((4, num_layers + 1)), ddf.new_zeros(ddf.shape)
        dn_iou = iou.new_zeros((num_layers + 1, 0))
        if num_dn > 0:
            positives, is_positive = self._denoising_pairs(num_gt, train.get("dn_groups"), num_dn, device)
            count = int(positives.image.shape[0])
            sets = torch.arange(num_layers + 1, device=device).repeat_interleave(count)
            own_dn = (sets, Pairs(*(index.repeat(num_layers + 1) for index in positives)))
            dn_terms, dn_iou = self._set_terms(
                torch.cat((dec_logits[:, :, :num_dn], pre_logits[None, :, :num_dn])),
                torch.cat((dec_boxes[:, :, :num_dn], pre_boxes[None, :, :num_dn])),
                dist[:, :, :num_dn], own_dn, positives, ground_truth, max(count, 1), max(count, 1), table,
            )
            dn_ddf = self._distillation(
                dist[:, :, :num_dn], dec_logits[-1, :, :num_dn], is_positive, (positives.image, positives.query),
                dn_iou, ratio,
            )

        # Replace what is not finite, term by term, and count it.
        parts = (terms, ddf, dn_terms, dn_ddf)
        num_nan = sum((~part.isfinite()).sum() for part in parts)
        terms, ddf, dn_terms, dn_ddf = (torch.nan_to_num(part, nan=0.0) for part in parts)

        totals = terms.sum(dim=0)  # [L + 2]
        last = num_layers - 1
        loss_ddf = ddf.sum()
        loss_dn = dn_terms.sum() + dn_ddf.sum()
        return {
            "loss": totals.sum() + loss_ddf + loss_dn,
            f"loss_{self.class_loss}": terms[0, last].detach(),
            "loss_l1": terms[1, last].detach(),
            "loss_giou": terms[2, last].detach(),
            "loss_fgl": terms[3, last].detach(),
            "loss_aux": totals[:last].sum().detach(),
            "loss_pre": totals[num_layers].detach(),
            "loss_enc": totals[num_layers + 1].detach(),
            "loss_ddf": loss_ddf.detach(),
            "loss_dn": loss_dn.detach(),
            "num_gt": logits.new_tensor(float(sum(num_gt))),
            "num_union": logits.new_tensor(float(num_union)),
            "num_nan": num_nan.float().detach(),
            "iou_pre": _mean_iou(iou[num_layers]),
            "iou_last": _mean_iou(iou[last]),
            "iou_dn_pre": _mean_iou(dn_iou[num_layers]),
            "iou_dn_last": _mean_iou(dn_iou[last]),
        }

    def _match(
        self, logits: Tensor, boxes: Tensor, gt_boxes: Tensor, gt_labels: Tensor, num_gt: Sequence[int]
    ) -> tuple[tuple[Tensor, Pairs], Pairs]:
        """Match every set of every image: ``logits [S, B, K, C]``, ``boxes [S, B, K, 4]``.

        Returns the pairs of the sets, as ``(set index [P], pairs)``, and the union of the sets of
        every image. The sets are the ``S - 2`` decoder layers, the initial box and the selection;
        a tie in the union goes to the deepest layer, then to the initial box.
        """
        num_layers = logits.shape[0] - 2
        priority = [*reversed(range(num_layers)), num_layers, num_layers + 1]
        rows, merged = [], []
        offset = 0
        for image, count in enumerate(num_gt):
            gts = slice(offset, offset + count)
            matches = match_image(logits[:, image], boxes[:, image], gt_boxes[gts], gt_labels[gts], self.cost_weights)
            rows += [(s, image, q, offset + g) for s, pairs in enumerate(matches) for g, q in pairs]
            merged += [(image, q, offset + g) for g, q in union_set([matches[s] for s in priority])]
            offset += count
        device = logits.device
        sets, *own = torch.tensor(rows, dtype=torch.int64, device=device).reshape(-1, 4).unbind(1)
        union = torch.tensor(merged, dtype=torch.int64, device=device).reshape(-1, 3).unbind(1)
        return (sets, Pairs(*own)), Pairs(*union)

    def _denoising_pairs(
        self, num_gt: Sequence[int], groups: Any, width: int, device: torch.device
    ) -> tuple[Pairs, Tensor]:
        """The positive slots with their ground truths, and the bool mask ``[B, width]`` of these slots.

        Raises ``ValueError`` if ``groups`` groups for these ground truths do not fill ``width`` slots.
        """
        if groups is None:
            raise ValueError('raw["train"] lacks dn_groups, which is needed with denoising slots')
        groups = int(groups)
        layout = slot_layout(num_gt, groups, device)
        if groups < 1 or layout.real.shape[1] != width:
            raise ValueError(
                f"{width} denoising slots do not fit {groups} group(s) of images with up to "
                f"{max(num_gt, default=0)} ground truths"
            )
        is_positive = layout.real & ~layout.negative
        image, slot = is_positive.nonzero(as_tuple=True)
        first_gt = torch.tensor([0, *num_gt[:-1]], device=device).cumsum(0)
        return Pairs(image, slot, first_gt[image] + layout.gt_index[slot]), is_positive

    def _set_terms(
        self,
        logits: Tensor,
        boxes: Tensor,
        dist: Tensor,
        own: tuple[Tensor, Pairs],
        shared: Pairs,
        ground_truth: tuple[Tensor, Tensor],
        class_normaliser: int,
        box_normaliser: int,
        table: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Weighted and normalised class, L1, GIoU and distribution term of every set: ``[4, S]``.

        ``logits [S, B, Q, C]``, ``boxes [S, B, Q, 4]``; the first ``L`` sets are the decoder layers
        with the edge distributions ``dist [L, B, Q, 4, bins + 1]``, and set ``L`` holds the initial
        boxes. The class term of a set uses its pairs in ``own``, the other terms of all sets use
        ``shared``. Also returns the IoU ``[S, P]`` of every set's boxes with the ground truths of
        ``shared``, without gradient.
        """
        gt_corners, gt_labels = ground_truth
        sets, pairs = own
        with torch.no_grad():
            own_iou, _ = iou_and_giou(to_corners(boxes[sets, pairs.image, pairs.query]), gt_corners[pairs.gt])
        where = (sets, pairs.image, pairs.query, gt_labels[pairs.gt])
        target = torch.zeros_like(logits).index_put(where, own_iou)
        positive = torch.zeros_like(logits, dtype=torch.bool).index_put(where, own_iou.new_ones((), dtype=torch.bool))
        if self.class_loss == "mal":
            loss_cls = matchability_loss(logits, target, positive, self.mal_gamma).sum(dim=(1, 2, 3))
        else:
            loss_cls = varifocal_loss(logits, target, positive).sum(dim=(1, 2, 3))

        matched = boxes[:, shared.image, shared.query]  # [S, P, 4]
        wanted = gt_corners[shared.gt]
        iou, giou = iou_and_giou(to_corners(matched), wanted)
        iou = iou.detach()
        loss_l1 = (matched - xyxy_to_cxcywh(wanted)).abs().sum(dim=(1, 2))
        loss_giou = (1.0 - giou).sum(dim=1)

        num_layers = dist.shape[0]
        left, weight = fgl_targets(matched[num_layers].detach(), wanted, table, self.size_guard)
        cross_entropy = fgl_cross_entropy(dist[:, shared.image, shared.query], left, weight)  # [L, P, 4]
        loss_fgl = loss_cls.new_zeros(logits.shape[0])
        loss_fgl[:num_layers] = (iou[:num_layers] * cross_entropy.sum(dim=-1)).sum(dim=1)

        terms = torch.stack((
            self.loss_class * loss_cls / class_normaliser,
            self.loss_l1 * loss_l1 / box_normaliser,
            self.loss_giou * loss_giou / box_normaliser,
            self.loss_fgl * loss_fgl / box_normaliser,
        ))
        return terms, iou

    def _distillation(
        self,
        dist: Tensor,
        last_logits: Tensor,
        matched: Tensor,
        where: tuple[Tensor, Tensor],
        iou: Tensor,
        ratio: float,
    ) -> Tensor:
        """Weighted distillation term of every layer but the last: ``[L - 1]``.

        ``dist [L, B, Q, 4, bins + 1]``, ``last_logits [B, Q, C]`` of the last layer. A query in
        ``matched [B, Q]`` is weighted by the IoU of the student layer's own box, ``iou [S, P]`` for
        the queries ``where``; any other query by its largest class probability in the last layer.
        """
        confidence = last_logits.detach().sigmoid().amax(dim=-1)
        terms = [
            ddf_loss(
                dist[layer], dist[-1], confidence.index_put(where, iou[layer]), matched, ratio, self.temperature
            )
            for layer in range(dist.shape[0] - 1)
        ]
        return self.loss_ddf * torch.stack(terms) if terms else dist.new_zeros(0)


def _mean_iou(iou: Tensor) -> Tensor:
    """Mean of ``[P]`` values without gradient, 0 if there are none; a value that is not finite counts as 0."""
    return torch.nan_to_num(iou.detach(), nan=0.0, posinf=0.0, neginf=0.0).sum() / max(iou.numel(), 1)


def _non_negative(key: str, value: Any) -> float:
    number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if not number or value < 0:
        raise ValueError(f"{key} must be a number >= 0, got {value!r}")
    return float(value)
