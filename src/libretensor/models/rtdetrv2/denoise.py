"""Denoising queries: noised copies of the ground truths as extra decoder queries during training.

DN-DETR (arXiv 2203.01305) introduced them, DINO (arXiv 2203.03605) the pairs of positive
and negative copies and a number of groups that depends on the image. The papers give
neither the formula for that number nor the exact noise; both are design choices here.

The ``D`` denoising slots of an image come before its ordinary queries. A group is ``2 G``
consecutive slots: the ``G`` positives in the order of the ground truths, then the ``G``
negatives. Images with fewer valid slots than the widest image end in padding slots.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

MIN_BOX_SIZE = 1e-4  # smallest width and height of a noised box, normalised
PADDING_BOX = (0.5, 0.5, 0.5, 0.5)


class SlotLayout(NamedTuple):
    """Meaning of every denoising slot; all fields except ``slots`` are ``[B, D]``."""

    slots: Tensor  # int64 [B], number of valid slots
    valid: Tensor  # bool, False for padding
    group: Tensor  # int64, group index, -1 for padding
    negative: Tensor  # bool, False for padding
    gt_index: Tensor  # int64, index into the targets of the image, 0 for padding


class DenoisingQueries(NamedTuple):
    layout: SlotLayout
    labels: Tensor  # int64 [B, D], class whose embedding is the content of the query
    boxes: Tensor  # float32 [B, D, 4], normalised cxcywh reference boxes
    ignore: Tensor  # bool [B, D], negatives that the criterion leaves out


def group_count(num_gt: int, dn_queries: int) -> int:
    """Number of denoising groups of one image; ``dn_queries`` counts positives and negatives."""
    if num_gt == 0 or dn_queries == 0:
        return 0
    return max(1, dn_queries // (2 * num_gt))


def slot_layout(num_gt: Sequence[int], dn_queries: int, device: torch.device | str | None = None) -> SlotLayout:
    """Layout for a batch whose images hold ``num_gt`` ground truths."""
    counts = [2 * n * group_count(n, dn_queries) for n in num_gt]
    slots = torch.tensor(counts, dtype=torch.int64, device=device)
    per_kind = torch.tensor(num_gt, dtype=torch.int64, device=device).clamp(min=1)[:, None]
    index = torch.arange(max(counts, default=0), device=device)[None]
    valid = index < slots[:, None]
    return SlotLayout(
        slots=slots,
        valid=valid,
        group=torch.where(valid, index // (2 * per_kind), -1),
        negative=valid & (index % (2 * per_kind) >= per_kind),
        gt_index=torch.where(valid, index % per_kind, 0),
    )


def attention_mask(layout: SlotLayout, num_queries: int) -> Tensor:
    """bool ``[B, T, T]``, ``T = D + num_queries``: entry ``[b, u, v]`` allows query ``u`` to attend to ``v``.

    Everyone sees the ordinary queries, which see no denoising slot. A denoising slot
    also sees its own group, a padding slot only itself.
    """
    batch, width = layout.group.shape
    total = width + num_queries
    group = layout.group
    same_group = layout.valid[:, :, None] & (group[:, :, None] == group[:, None, :])
    allowed = torch.zeros((batch, total, total), dtype=torch.bool, device=group.device)
    allowed[:, :, width:] = True
    allowed[:, :width, :width] = same_group | torch.eye(width, dtype=torch.bool, device=group.device)
    return allowed


def noise_labels(labels: Tensor, num_classes: int, ratio: float) -> Tensor:
    """Replace each label with probability ``ratio`` by one of the other classes, drawn uniformly."""
    if num_classes == 1:
        return labels
    flip = torch.rand(labels.shape, device=labels.device) < ratio
    other = torch.randint(num_classes - 1, labels.shape, device=labels.device)
    other = other + (other >= labels)  # skips the current class
    return torch.where(flip, other, labels)


def noise_boxes(
    corners: Tensor, negative: Tensor, sign: Tensor, draw: Tensor, box_noise: float
) -> tuple[Tensor, Tensor]:
    """Displace the corners of normalised xyxy boxes ``[S, 4]`` -> ``(cxcywh [S, 4], ignore [S])``.

    ``negative [S]`` is bool; ``sign`` (-1 or 1) and ``draw`` (in ``[0, 1)``) are ``[S, 4]``.
    In units of ``box_noise / 2`` times the box size, a positive corner moves by ``draw``
    and a negative one by ``1 + draw``. Negative corners that cross are mirrored outwards:
    swapping them would give a box that the positives produce as well.

    ``ignore`` marks the negatives that clamping to the image has moved back into the range
    of the positives (every corner closer than one unit). No paper describes this case.
    """
    unit = box_noise * (corners[:, 2:] - corners[:, :2]).repeat(1, 2) / 2
    shift = sign * (negative[:, None] + draw) * unit
    moved = corners + shift
    crossed = negative[:, None] & (moved[:, :2] >= moved[:, 2:])
    moved = torch.where(crossed.repeat(1, 2), corners - shift, moved).clamp(0.0, 1.0)
    low, high = moved[:, :2], moved[:, 2:]
    boxes = torch.cat(((low + high) / 2, (high - low).clamp(min=MIN_BOX_SIZE)), dim=-1)
    ignore = negative & ((moved - corners).abs() < unit).all(dim=-1)
    return boxes, ignore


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

    Draws from the global random generator, for valid slots only.
    """
    num_gt = [int(target["boxes"].shape[0]) for target in targets]
    layout = slot_layout(num_gt, dn_queries, device)
    shape = layout.valid.shape
    labels = torch.zeros(shape, dtype=torch.int64, device=device)
    boxes = torch.tensor(PADDING_BOX, dtype=torch.float32, device=device).repeat(*shape, 1)
    ignore = torch.zeros(shape, dtype=torch.bool, device=device)
    if shape[1] == 0:
        return DenoisingQueries(layout, labels, boxes, ignore)

    height, width = size
    scale = torch.tensor((width, height, width, height), dtype=torch.float32, device=device)
    gt_boxes = torch.cat([target["boxes"].float().reshape(-1, 4) for target in targets]) / scale
    gt_labels = torch.cat([target["labels"].long() for target in targets])
    first_gt = torch.tensor([0, *num_gt[:-1]], device=device).cumsum(0)
    source = (first_gt[:, None] + layout.gt_index)[layout.valid]  # one entry per valid slot

    corners = gt_boxes[source]
    sign = torch.randint(2, corners.shape, device=device) * 2 - 1
    draw = torch.rand(corners.shape, device=device)
    labels[layout.valid] = noise_labels(gt_labels[source], num_classes, label_noise)
    boxes[layout.valid], ignore[layout.valid] = noise_boxes(
        corners, layout.negative[layout.valid], sign, draw, box_noise
    )
    return DenoisingQueries(layout, labels, boxes, ignore)
