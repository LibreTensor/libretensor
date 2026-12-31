"""YOLOX raw outputs -> detections in the input frame."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from libretensor.models.postprocess import dense_postprocess

PRE_NMS_TOPK = 1000


def class_scores(flat: Tensor) -> Tensor:
    """Objectness times class probability: raw ``[A, 5 + C]`` -> ``[A, C]``."""
    return flat[:, 4:5].sigmoid() * flat[:, 5:].sigmoid()


def yolox_postprocess(
    raw: Sequence[Tensor], score_thr: float, nms_iou: float, max_det: int
) -> list[dict[str, Tensor]]:
    """Detections per image, see :func:`~libretensor.models.postprocess.dense_postprocess`."""
    return dense_postprocess(raw, class_scores, score_thr, nms_iou, max_det, PRE_NMS_TOPK)
