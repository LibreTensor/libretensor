"""RT-DETRv2 raw outputs -> detections in the input frame; comparison of raw outputs."""

from __future__ import annotations

from libretensor.models.detr import align_queries, query_postprocess

# Scores are the sigmoids of the logits, boxes without positive width and height are dropped, no NMS.
rtdetrv2_postprocess = query_postprocess

__all__ = ["align_queries", "rtdetrv2_postprocess"]
