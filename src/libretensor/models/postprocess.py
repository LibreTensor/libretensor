"""Raw outputs of dense detectors -> detections in the input frame."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from libretensor.boxes import clip_boxes
from libretensor.models.grid import STRIDES, decode_boxes, flatten_raw, grid_for_raw
from libretensor.ops.nms import batched_nms


@torch.no_grad()
def dense_postprocess(
    raw: Sequence[Tensor],
    class_scores: Callable[[Tensor], Tensor],
    score_thr: float,
    nms_iou: float,
    max_det: int,
    pre_nms_topk: int,
) -> list[dict[str, Tensor]]:
    """Per image ``{"boxes": [K, 4] xyxy, "scores": [K], "labels": [K] int64}``.

    Sorted by descending score, ``K <= max_det``, boxes clipped to the input
    frame. The first four of the ``D`` raw channels are the box; ``class_scores``
    maps the raw anchors ``[A, D]`` of one image to scores ``[A, C]``. One anchor
    may yield several classes. NMS sees the ``pre_nms_topk`` best pairs of anchor
    and class.
    """
    with torch.autocast(device_type=raw[0].device.type, enabled=False):
        flat = flatten_raw(raw)
        grid = grid_for_raw(raw)
        input_size = (raw[0].shape[2] * STRIDES[0], raw[0].shape[3] * STRIDES[0])
        results = []
        for image in flat:
            scores = class_scores(image)
            num_classes = scores.shape[1]
            scores = scores.flatten()
            pair = (scores > score_thr).nonzero()[:, 0]  # flat index a * C + c, ascending
            if pair.numel() > pre_nms_topk:
                pair = pair[scores[pair].argsort(descending=True, stable=True)[:pre_nms_topk]]
            anchor = pair // num_classes
            boxes = decode_boxes(image[anchor, :4], grid.corners[anchor], grid.strides[anchor])
            boxes = clip_boxes(boxes, input_size)
            visible = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes, pair = boxes[visible], pair[visible]
            labels, kept_scores = pair % num_classes, scores[pair]
            keep = batched_nms(boxes, kept_scores, labels, nms_iou)[:max_det]  # descending score
            results.append({"boxes": boxes[keep], "scores": kept_scores[keep], "labels": labels[keep]})
    return results
