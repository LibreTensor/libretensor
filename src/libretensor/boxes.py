"""Box conversions, IoU and clipping.

Boxes are ``xyxy`` = ``(x1, y1, x2, y2)`` in absolute pixels unless stated
otherwise. Coordinates are continuous: the image spans ``[0, W] x [0, H]`` and a
box is ``x2 - x1`` wide.
"""

from __future__ import annotations

import torch
from torch import Tensor


def xywh_to_xyxy(boxes: Tensor) -> Tensor:
    """``(x, y, w, h)`` (top-left corner + size) -> ``(x1, y1, x2, y2)``; ``[..., 4]``."""
    x, y, w, h = boxes.unbind(-1)
    return torch.stack((x, y, x + w, y + h), dim=-1)


def xyxy_to_xywh(boxes: Tensor) -> Tensor:
    """``(x1, y1, x2, y2)`` -> ``(x, y, w, h)`` (top-left corner + size); ``[..., 4]``."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack((x1, y1, x2 - x1, y2 - y1), dim=-1)


def cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    """``(cx, cy, w, h)`` (centre + size) -> ``(x1, y1, x2, y2)``; ``[..., 4]``."""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), dim=-1)


def xyxy_to_cxcywh(boxes: Tensor) -> Tensor:
    """``(x1, y1, x2, y2)`` -> ``(cx, cy, w, h)`` (centre + size); ``[..., 4]``."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), dim=-1)


def box_area(boxes: Tensor) -> Tensor:
    """Area of xyxy boxes ``[..., 4]`` -> ``[...]``. Inverted boxes have area 0."""
    w = (boxes[..., 2] - boxes[..., 0]).clamp(min=0)
    h = (boxes[..., 3] - boxes[..., 1]).clamp(min=0)
    return w * h


def pairwise_iou(a: Tensor, b: Tensor) -> Tensor:
    """IoU between every pair of xyxy boxes: ``a [N, 4]``, ``b [M, 4]`` -> ``[N, M]``."""
    return elementwise_iou(a[:, None], b[None, :])


def elementwise_iou(a: Tensor, b: Tensor) -> Tensor:
    """IoU between matching xyxy boxes: ``a [..., 4]``, ``b [..., 4]`` -> ``[...]``.

    Degenerate (zero-area or inverted) boxes give IoU 0, never NaN.
    """
    lt = torch.maximum(a[..., :2], b[..., :2])
    rb = torch.minimum(a[..., 2:], b[..., 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(a) + box_area(b) - inter
    return torch.where(union > 0, inter / union.clamp(min=torch.finfo(inter.dtype).tiny), torch.zeros_like(inter))


def elementwise_giou(a: Tensor, b: Tensor) -> Tensor:
    """Generalised IoU (arXiv 1902.09630) between matching xyxy boxes: ``[..., 4]``, ``[..., 4]`` -> ``[...]``."""
    overlap = torch.cat((torch.maximum(a[..., :2], b[..., :2]), torch.minimum(a[..., 2:], b[..., 2:])), dim=-1)
    hull = torch.cat((torch.minimum(a[..., :2], b[..., :2]), torch.maximum(a[..., 2:], b[..., 2:])), dim=-1)
    union = box_area(a) + box_area(b) - box_area(overlap)
    enclosing = box_area(hull)
    return elementwise_iou(a, b) - (enclosing - union) / (enclosing + 1e-7)


def clip_boxes(boxes: Tensor, size: tuple[int, int]) -> Tensor:
    """Clip xyxy boxes ``[..., 4]`` to an image of ``size = (h, w)``: x to ``[0, w]``, y to ``[0, h]``."""
    h, w = size
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(
        (x1.clamp(0, w), y1.clamp(0, h), x2.clamp(0, w), y2.clamp(0, h)), dim=-1
    )


def valid_box_mask(boxes: Tensor, min_size: float = 1.0) -> Tensor:
    """Boolean mask ``[...]`` of xyxy boxes ``[..., 4]`` that are finite and at least ``min_size`` wide and high."""
    w = boxes[..., 2] - boxes[..., 0]
    h = boxes[..., 3] - boxes[..., 1]
    return torch.isfinite(boxes).all(dim=-1) & (w >= min_size) & (h >= min_size)
