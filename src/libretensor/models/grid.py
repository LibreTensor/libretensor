"""Anchor points, raw-output flattening and box coding of dense detectors.

An anchor is one cell of one feature level. A raw box ``(t_x, t_y, t_w, t_h)`` is
the box centre relative to the cell *corner* and the logarithm of the box size,
both in strides; the label assignments use the cell *centre*.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from libretensor.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh

STRIDES = (8, 16, 32)
T_MAX = 8.0  # upper clamp of the raw log-sizes before exp
LOG_EPS = 1e-8


class AnchorGrid(NamedTuple):
    """Anchors of all levels in flattened order (level, then row, then column)."""

    corners: Tensor  # [A, 2] (x, y) of the top-left cell corner, pixels
    centres: Tensor  # [A, 2] (x, y) of the cell centre, pixels
    strides: Tensor  # [A] stride of the level, pixels


def build_grid(
    level_sizes: Sequence[tuple[int, int]],
    strides: Sequence[int] = STRIDES,
    device: torch.device | str | None = None,
) -> AnchorGrid:
    """Anchor grid (float32) for feature maps of ``level_sizes = [(H_l, W_l), ...]``."""
    if len(level_sizes) != len(strides):
        raise ValueError(f"{len(level_sizes)} feature maps but {len(strides)} strides")
    corners, stride_values = [], []
    for (rows, cols), stride in zip(level_sizes, strides):
        x = torch.arange(cols, dtype=torch.float32, device=device) * stride
        y = torch.arange(rows, dtype=torch.float32, device=device) * stride
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        corners.append(torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2))
        stride_values.append(torch.full((rows * cols,), float(stride), dtype=torch.float32, device=device))
    corner = torch.cat(corners)
    stride_per_anchor = torch.cat(stride_values)
    return AnchorGrid(corner, corner + 0.5 * stride_per_anchor[:, None], stride_per_anchor)


def grid_for_raw(raw: Sequence[Tensor]) -> AnchorGrid:
    """Anchor grid of a raw output tuple, on its device."""
    return build_grid([(out.shape[2], out.shape[3]) for out in raw], device=raw[0].device)


def flatten_raw(raw: Sequence[Tensor]) -> Tensor:
    """Raw tuple of ``[B, D, H_l, W_l]`` -> float32 ``[B, A, D]``."""
    if len(raw) != len(STRIDES):
        raise ValueError(f"expected {len(STRIDES)} raw feature maps, got {len(raw)}")
    # Cast first: decoding overflows in half precision.
    return torch.cat([out.float().flatten(2).transpose(1, 2) for out in raw], dim=1)


def decode_boxes(raw_boxes: Tensor, corners: Tensor, strides: Tensor) -> Tensor:
    """Raw boxes ``[..., A, 4]`` -> xyxy pixels, float32, not clipped.

    ``corners [A, 2]`` and ``strides [A]`` broadcast against the leading dimensions.
    """
    raw_boxes = raw_boxes.float()
    stride = strides[..., None]
    centre = corners + raw_boxes[..., :2] * stride
    size = stride * raw_boxes[..., 2:].clamp(max=T_MAX).exp()
    return cxcywh_to_xyxy(torch.cat((centre, size), dim=-1))


def encode_boxes(boxes: Tensor, corners: Tensor, strides: Tensor) -> Tensor:
    """Inverse of :func:`decode_boxes`: xyxy ``[..., A, 4]`` -> raw boxes."""
    centre_size = xyxy_to_cxcywh(boxes.float())
    stride = strides[..., None]
    offset = (centre_size[..., :2] - corners) / stride
    log_size = (centre_size[..., 2:] / stride + LOG_EPS).log()
    return torch.cat((offset, log_size), dim=-1)
