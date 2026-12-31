"""Greedy non-maximum suppression.

Boxes are visited by descending score (ties: lower input index first); a kept box
removes every later box whose IoU with it is strictly greater than ``iou_thr``.

The sorted boxes are processed in blocks: IoUs are computed on the device of the
boxes, and only each block's own suppression matrix is copied to the CPU for the
sequential part. This bounds memory to ``block x N`` and needs a few device
synchronisations per block instead of one per kept box.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from libretensor.boxes import pairwise_iou

_BLOCK = 1024  # affects speed and memory only, never the result


def _greedy(boxes: Tensor, scores: Tensor, iou_thr: float, labels: Tensor | None) -> Tensor:
    remaining = torch.argsort(scores, descending=True, stable=True)
    keep: list[Tensor] = [remaining[:0]]
    while remaining.numel() > 0:
        block, rest = remaining[:_BLOCK], remaining[_BLOCK:]
        # suppresses[i, j]: box i of the block, if kept, removes remaining box j > i
        suppresses = pairwise_iou(boxes[block], boxes[remaining]) > iou_thr
        if labels is not None:
            suppresses &= labels[block][:, None] == labels[remaining][None, :]

        inside = suppresses[:, :_BLOCK].cpu().numpy()
        alive = np.ones(len(inside), dtype=bool)
        for i in range(len(inside)):
            if alive[i]:
                alive[i + 1 :] &= ~inside[i, i + 1 :]
        kept = torch.from_numpy(np.flatnonzero(alive)).to(boxes.device)

        keep.append(block[kept])
        if rest.numel() == 0:
            break
        remaining = rest[~suppresses[kept, _BLOCK:].any(dim=0)]
    return torch.cat(keep)


def nms(boxes: Tensor, scores: Tensor, iou_thr: float) -> Tensor:
    """Class-agnostic NMS of ``boxes [N, 4]`` (xyxy) with ``scores [N]``.

    Returns ``int64 [K]`` indices into the input, ordered by descending score.
    """
    return _greedy(boxes, scores, iou_thr, None)


def batched_nms(boxes: Tensor, scores: Tensor, labels: Tensor, iou_thr: float) -> Tensor:
    """Like :func:`nms`, but boxes with different ``labels [N]`` never suppress each other."""
    return _greedy(boxes, scores, iou_thr, labels)
