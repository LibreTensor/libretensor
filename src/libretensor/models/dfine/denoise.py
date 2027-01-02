"""Denoising queries of D-FINE: noised copies of the ground truths as extra decoder queries during training.

DN-DETR (arXiv 2203.01305) introduced them, DINO (arXiv 2203.03605) the pairs of positive and
negative copies. The papers give neither the number of groups nor the exact noise; both are
design choices here, and they differ from those of RT-DETRv2 in this code base.

The ``D`` denoising slots of an image come before its ordinary queries, and every image of a
batch has the same layout. With ``g`` the largest number of ground truths of an image, a group
is ``2 g`` consecutive slots: ``g`` positives in the order of the ground truths, then ``g``
negatives. An image with fewer ground truths has padding slots inside both halves of every group.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from libretensor.models.rtdetrv2.network import logit


class SlotLayout(NamedTuple):
    """Meaning of the ``D = 2 * per_kind * groups`` denoising slots of every image of a batch."""

    groups: int  # number of groups, 0 without denoising
    per_kind: int  # positives (and negatives) of a group: the largest number of ground truths of an image
    real: Tensor  # bool [B, D], False for padding
    group: Tensor  # int64 [D], group index
    negative: Tensor  # bool [D]
    gt_index: Tensor  # int64 [D], index into the targets of the image


class DenoisingQueries(NamedTuple):
    layout: SlotLayout
    labels: Tensor  # int64 [B, D], row of the label table; ``num_classes`` for padding
    boxes: Tensor  # float32 [B, D, 4], normalised cxcywh reference boxes


def group_count(max_gt: int, dn_queries: int) -> int:
    """Number of denoising groups of a batch; ``dn_queries`` counts positives and negatives."""
    if max_gt == 0 or dn_queries == 0:
        return 0
    return max(dn_queries // (2 * max_gt), 1)


def slot_layout(num_gt: Sequence[int], groups: int, device: torch.device | str | None = None) -> SlotLayout:
    """Layout of ``groups`` groups for a batch whose images hold ``num_gt`` ground truths."""
    per_kind = max(num_gt, default=0) if groups > 0 else 0
    slot = torch.arange(2 * per_kind * groups, device=device)
    gt_index = slot % max(per_kind, 1)
    counts = torch.tensor(list(num_gt), dtype=torch.int64, device=device)
    return SlotLayout(
        groups=groups,
        per_kind=per_kind,
        real=gt_index[None] < counts[:, None],
        group=slot // max(2 * per_kind, 1),
        negative=slot % max(2 * per_kind, 1) >= per_kind,
        gt_index=gt_index,
    )


def attention_mask(layout: SlotLayout, num_queries: int) -> Tensor:
    """bool ``[T, T]``, ``T = D + num_queries``: entry ``[u, v]`` allows query ``u`` to attend to ``v``.

    Everyone sees the ordinary queries, which see no denoising slot. A denoising slot also sees
    its own group, padding slots included.
    """
    width = layout.group.shape[0]
    total = width + num_queries
    allowed = torch.zeros((total, total), dtype=torch.bool, device=layout.group.device)
    allowed[:, width:] = True
    allowed[:width, :width] = layout.group[:, None] == layout.group[None, :]
    return allowed


def noise_labels(labels: Tensor, num_classes: int, ratio: float) -> Tensor:
    """Replace each label with probability ``ratio / 2`` by a class drawn uniformly from all classes."""
    flip = torch.rand(labels.shape, device=labels.device) < ratio / 2
    drawn = torch.randint(num_classes, labels.shape, device=labels.device)
    return torch.where(flip, drawn, labels)


def noise_boxes(corners: Tensor, negative: Tensor, sign: Tensor, draw: Tensor, box_noise: float) -> Tensor:
    """Displace the corners of normalised xyxy boxes ``[S, 4]`` -> cxcywh ``[S, 4]``.

    ``negative [S]`` is bool; ``sign`` (-1 or 1) and ``draw`` (in ``[0, 1)``) are ``[S, 4]``.
    In units of ``box_noise / 2`` times the box size, a positive corner moves by ``draw``
    and a negative one by ``1 + draw``. The corners are clipped to the image. Corners that
    cross are not repaired: the size is the absolute difference, and may be 0.
    """
    unit = box_noise * (corners[:, 2:] - corners[:, :2]).repeat(1, 2) / 2
    moved = (corners + sign * (negative[:, None] + draw) * unit).clamp(0.0, 1.0)
    low, high = moved[:, :2], moved[:, 2:]
    return torch.cat(((low + high) / 2, (high - low).abs()), dim=-1)


@torch.no_grad()
def build_denoising(
    targets: Sequence[dict],
    size: tuple[int, int],
    num_classes: int,
    dn_queries: int,
    label_noise: float,
    box_noise: float,
    device: torch.device | str | None = None,
) -> DenoisingQueries:
    """Denoising queries for target dicts with xyxy pixel ``boxes`` in an input of ``size = (H, W)``.

    The reference box of a slot is the sigmoid of the clamped logit of its noised box, that of a
    padding slot the same of an all-zero box. Draws from the global random generator, for real
    slots only.
    """
    num_gt = [int(target["boxes"].shape[0]) for target in targets]
    layout = slot_layout(num_gt, group_count(max(num_gt, default=0), dn_queries), device)
    shape = layout.real.shape
    labels = torch.full(shape, num_classes, dtype=torch.int64, device=device)
    noised = torch.zeros((*shape, 4), dtype=torch.float32, device=device)
    if shape[1] == 0:
        return DenoisingQueries(layout, labels, noised)

    height, width = size
    scale = torch.tensor((width, height, width, height), dtype=torch.float32, device=device)
    gt_boxes = torch.cat([target["boxes"].float().reshape(-1, 4) for target in targets]).to(device) / scale
    gt_labels = torch.cat([target["labels"].long() for target in targets]).to(device)
    first_gt = torch.tensor([0, *num_gt[:-1]], device=device).cumsum(0)
    source = (first_gt[:, None] + layout.gt_index[None])[layout.real]  # one entry per real slot

    corners = gt_boxes[source]
    sign = torch.randint(2, corners.shape, device=device) * 2 - 1
    draw = torch.rand(corners.shape, device=device)
    labels[layout.real] = noise_labels(gt_labels[source], num_classes, label_noise)
    negative = layout.negative[None].expand(shape)[layout.real]
    noised[layout.real] = noise_boxes(corners, negative, sign, draw, box_noise)
    return DenoisingQueries(layout, labels, logit(noised).sigmoid())
