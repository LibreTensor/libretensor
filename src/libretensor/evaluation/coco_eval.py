"""COCO bbox evaluation: run the model, map boxes back, score with pycocotools."""

from __future__ import annotations

import contextlib
import io
import json
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from libretensor.data.coco import ClassMap, CocoDetection
from libretensor.data.collate import collate, ensure_open_file_headroom
from libretensor.data.transforms import detections_to_original_frame

METRIC_NAMES = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")


@torch.no_grad()
def collect_detections(
    model: nn.Module,
    postprocess: Callable[..., list[dict[str, Any]]],
    dataset: CocoDetection,
    class_map: ClassMap,
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 0,
    score_thr: float = 0.001,
    nms_iou: float = 0.65,
    max_det: int = 100,
) -> list[dict[str, Any]]:
    """Run ``model`` over ``dataset``, which must use an eval transform.

    Returns COCO result dicts ``{"image_id", "category_id", "bbox": [x, y, w,
    h], "score"}`` with boxes in original image pixels. Detections smaller than
    1 px there are dropped.
    """
    if workers > 0:
        ensure_open_file_headroom()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=collate)
    was_training = model.training
    model.eval()
    results: list[dict[str, Any]] = []
    try:
        for images, targets in loader:
            raw = model(images.to(device))
            for det, target in zip(postprocess(raw, score_thr, nms_iou, max_det), targets, strict=True):
                for (x1, y1, x2, y2), score, label in zip(*detections_to_original_frame(det, target)):
                    results.append(
                        {
                            "image_id": target["image_id"],
                            "category_id": class_map.to_category_id(label),
                            "bbox": [x1, y1, x2 - x1, y2 - y1],
                            "score": score,
                        }
                    )
    finally:
        model.train(was_training)
    return results


def coco_bbox_metrics(ann_file: str, results: list[dict[str, Any]], image_ids: list[int]) -> dict[str, float]:
    """Standard COCO bbox metrics of ``results`` against ``ann_file``, restricted to ``image_ids``.

    The 12 values of the pycocotools summary are keyed by :data:`METRIC_NAMES`.
    Without detections all of them are 0.0.
    """
    if not results:
        return {name: 0.0 for name in METRIC_NAMES}
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints progress
        gt = COCO()
        with open(ann_file, encoding="utf-8") as fh:
            gt.dataset = json.load(fh)
        gt.dataset.setdefault("info", {})  # some pycocotools versions require the key
        for ann in gt.dataset.get("annotations", []):
            ann.setdefault("iscrowd", 0)  # required by pycocotools
        gt.createIndex()
        dt = gt.loadRes(results)
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = sorted(image_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {name: float(value) for name, value in zip(METRIC_NAMES, evaluator.stats, strict=True)}


def evaluate(
    model: nn.Module,
    postprocess: Callable[..., list[dict[str, Any]]],
    dataset: CocoDetection,
    class_map: ClassMap,
    device: torch.device,
    **kwargs: Any,
) -> dict[str, float]:
    """:func:`collect_detections` followed by :func:`coco_bbox_metrics` on the dataset's images."""
    results = collect_detections(model, postprocess, dataset, class_map, device, **kwargs)
    return coco_bbox_metrics(dataset.ann_file, results, dataset.image_ids)
