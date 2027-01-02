"""Denoising queries: noised copies of the ground truths as extra decoder queries during training.

DN-DETR (arXiv 2203.01305) introduced them, DINO (arXiv 2203.03605) the pairs of positive
and negative copies and a number of groups that is adjusted to the number of objects. The
papers give neither the formula for that number nor the exact noise.

The ``D`` denoising slots of an image come before its ordinary queries, and every image of a
batch has the same layout. With ``g`` the largest number of ground truths of an image, a group
is ``2 g`` consecutive slots: ``g`` positives in the order of the ground truths, then ``g``
negatives. An image with fewer ground truths has padding slots inside both halves of every
group. A padding slot is a query like any other: its group attends to it, and the criterion
trains it as background.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from libretensor.boxes import cxcywh_to_xyxy
from libretensor.models.detr import logit

EMPTY_BATCH_BOX = (0.5, 0.5, 0.1, 0.1)  # cxcywh that the two slots of a batch without ground truths start from


class SlotLayout(NamedTuple):
    """Meaning of the ``D = 2 * per_kind * groups`` denoising slots of every image of a batch."""

    groups: int  # number of groups, 0 without denoising
    per_kind: int  # positives (and negatives) of a group
    real: Tensor  # bool [B, D], False for padding
    group: Tensor  # int64 [D], group index
    negative: Tensor  # bool [D]
    gt_index: Tensor  # int64 [D], index into the targets of the image


class DenoisingQueries(NamedTuple):
    layout: SlotLayout
    labels: Tensor  # int64 [B, D], row of the label table; ``num_classes`` for padding
    boxes: Tensor  # float32 [B, D, 4], normalised cxcywh reference boxes


def layout_counts(num_gt: Sequence[int], dn_queries: int) -> tuple[int, int]:
    """``(groups, per_kind)`` of a batch; ``dn_queries`` is the budget of slots of one image.

    The image with the most ground truths sets both numbers. A batch without any ground
    truth gets one group of one positive and one negative slot.
    """
    if dn_queries == 0 or len(num_gt) == 0:
        return 0, 0
    most = max(num_gt)
    if most == 0:
        return 1, 1
    return max(1, dn_queries // (2 * most)), most


def slot_layout(
    num_gt: Sequence[int], groups: int, per_kind: int, device: torch.device | str | None = None
) -> SlotLayout:
    """Layout of ``groups`` groups of ``2 * per_kind`` slots for images that hold ``num_gt`` ground truths."""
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
    redraw = torch.rand(labels.shape, device=labels.device) < ratio / 2
    drawn = torch.randint(num_classes, labels.shape, device=labels.device)
    return torch.where(redraw, drawn, labels)


def noise_boxes(corners: Tensor, negative: Tensor, sign: Tensor, draw: Tensor, box_noise: float) -> Tensor:
    """Displace the corners of normalised xyxy boxes ``[..., 4]`` -> cxcywh ``[..., 4]``.

    ``negative [...]`` is bool; ``sign`` (-1 or 1) and ``draw`` (in ``[0, 1)``) are ``[..., 4]``.
    In units of ``box_noise / 2`` times the box size, a positive corner moves by ``draw``
    and a negative one by ``1 + draw``. The corners are clipped to the image and not put back
    in order: where those of a negative have crossed, the width or height is zero or below.
    """
    size = corners[..., 2:] - corners[..., :2]
    unit = box_noise * torch.cat((size, size), dim=-1) / 2
    moved = (corners + sign * (negative[..., None] + draw) * unit).clamp(0.0, 1.0)
    low, high = moved[..., :2], moved[..., 2:]
    return torch.cat(((low + high) / 2, high - low), dim=-1)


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

    The reference box of a slot is the sigmoid of the clamped logit of its noised box, so a size
    of zero or below becomes about 1e-5. A padding slot has the class index ``num_classes`` and
    an all-zero box before the noise, which leaves it there. Draws from the global random generator.
    """
    num_gt = [int(target["boxes"].shape[0]) for target in targets]
    layout = slot_layout(num_gt, *layout_counts(num_gt, dn_queries), device)
    shape = layout.real.shape
    labels = torch.full(shape, num_classes, dtype=torch.int64, device=device)
    corners = torch.zeros((*shape, 4), dtype=torch.float32, device=device)
    if shape[1] == 0:
        return DenoisingQueries(layout, labels, corners)

    if sum(num_gt) == 0:
        corners[:] = cxcywh_to_xyxy(torch.tensor(EMPTY_BATCH_BOX, dtype=torch.float32, device=device))
    else:
        height, width = size
        scale = torch.tensor((width, height, width, height), dtype=torch.float32, device=device)
        gt_boxes = torch.cat([target["boxes"].float().reshape(-1, 4) for target in targets]).to(device) / scale
        gt_labels = torch.cat([target["labels"].long() for target in targets]).to(device)
        first_gt = torch.tensor([0, *num_gt[:-1]], device=device).cumsum(0)
        source = (first_gt[:, None] + layout.gt_index[None])[layout.real]  # one entry per real slot
        corners[layout.real] = gt_boxes[source]
        labels[layout.real] = noise_labels(gt_labels[source], num_classes, label_noise)

    sign = torch.randint(2, corners.shape, device=device) * 2 - 1
    draw = torch.rand(corners.shape, device=device)
    noised = noise_boxes(corners, layout.negative[None].expand(shape), sign, draw, box_noise)
    return DenoisingQueries(layout, labels, logit(noised).sigmoid())
