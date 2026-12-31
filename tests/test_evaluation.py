"""COCO evaluation, mostly with a stub detector that returns the ground truth."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from libretensor.config import DataConfig
from libretensor.data.coco import CocoDetection
from libretensor.data.transforms import default_eval_transform
from libretensor.evaluation.coco_eval import METRIC_NAMES, coco_bbox_metrics, collect_detections, evaluate

INPUT_SIZE = (96, 128)  # (height, width)
CATEGORY_IDS = [3, 7, 20]  # model index = position in this list
# image id -> (height, width, [(category id, [x, y, w, h]), ...]); all non-square, larger and smaller than the input
IMAGES = {
    11: (60, 200, [(3, [100, 10, 60, 40]), (20, [5, 30, 33, 21])]),
    12: (240, 90, [(7, [20, 150, 50, 70])]),
    15: (300, 400, [(20, [210, 120, 150, 160]), (3, [15, 25, 40, 30]), (7, [300, 10, 45, 90])]),
    19: (48, 40, [(7, [12, 20, 18, 22])]),
    23: (96, 100, [(3, [50, 40, 45, 50]), (20, [10, 5, 30, 25])]),
}


@pytest.fixture()
def gt_dataset(tmp_path) -> CocoDetection:
    images, annotations = [], []
    for image_id, (h, w, objects) in IMAGES.items():
        Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8)).save(tmp_path / f"{image_id}.png")
        images.append({"id": image_id, "file_name": f"{image_id}.png", "height": h, "width": w})
        for category_id, box in objects:
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": category_id,
                                "bbox": box, "area": box[2] * box[3], "iscrowd": 0})
    ann_file = tmp_path / "instances.json"
    categories = [{"id": i, "name": str(i)} for i in CATEGORY_IDS]
    ann_file.write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories}))
    return CocoDetection(ann_file, tmp_path, transform=default_eval_transform(DataConfig(input_size=INPUT_SIZE)))


class GroundTruthModel(nn.Module):
    """Emits, for the n-th image it sees, the row number n. It only works in eval mode."""

    def __init__(self) -> None:
        super().__init__()
        self.seen = 0

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        assert images.shape[1:] == (3, *INPUT_SIZE)
        rows = torch.arange(self.seen, self.seen + images.shape[0])
        self.seen += images.shape[0]
        return torch.full_like(rows, -1) if self.training else rows


def ground_truth_postprocess(raw, score_thr, nms_iou, max_det):
    """Ground-truth boxes in the input frame, letterboxed independently of the library."""
    outputs = []
    for row in raw.tolist():
        h, w, objects = list(IMAGES.values())[row] if row >= 0 else (1, 1, [])
        r = min(INPUT_SIZE[0] / h, INPUT_SIZE[1] / w)
        boxes = [[x * r, y * r, (x + bw) * r, (y + bh) * r] for _, (x, y, bw, bh) in objects]
        outputs.append({
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "scores": torch.linspace(0.9, 0.8, len(objects)),
            "labels": torch.tensor([CATEGORY_IDS.index(c) for c, _ in objects], dtype=torch.int64),
        })
    return outputs


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_ground_truth_detections_give_perfect_ap(gt_dataset, batch_size):
    model = GroundTruthModel().train()
    metrics = evaluate(model, ground_truth_postprocess, gt_dataset, gt_dataset.class_map, torch.device("cpu"),
                       batch_size=batch_size)
    assert tuple(metrics) == METRIC_NAMES
    for name in ("AP", "AP50", "AP75", "AR100"):
        assert metrics[name] == pytest.approx(1.0), name
    assert model.training  # the mode is restored


def test_results_are_coco_xywh_in_original_pixels(gt_dataset):
    results = collect_detections(GroundTruthModel(), ground_truth_postprocess, gt_dataset, gt_dataset.class_map,
                                 torch.device("cpu"), batch_size=2)
    expected = [(image_id, c, box) for image_id, (_, _, objects) in IMAGES.items() for c, box in objects]
    assert [(r["image_id"], r["category_id"]) for r in results] == [(i, c) for i, c, _ in expected]
    for result, (_, _, box) in zip(results, expected, strict=True):
        assert result["bbox"] == pytest.approx(box, abs=1e-3)


def test_detections_in_the_padding_are_not_reported(gt_dataset):
    def with_padding_box(raw, *args):
        outputs = ground_truth_postprocess(raw, *args)
        for out in outputs:  # bottom-right input corner: padding for every image here except the 3:4 one
            out["boxes"] = torch.cat((torch.tensor([[127.0, 95.0, 128.0, 96.0]]), out["boxes"]))
            out["scores"] = torch.cat((torch.tensor([0.99]), out["scores"]))
            out["labels"] = torch.cat((torch.tensor([0]), out["labels"]))
        return outputs

    results = collect_detections(GroundTruthModel(), with_padding_box, gt_dataset, gt_dataset.class_map, torch.device("cpu"))
    corner = [r for r in results if r["score"] > 0.95]
    assert [r["image_id"] for r in corner] == [15]  # 300 x 400 fills the whole input
    assert all(r["bbox"][2] >= 0.999 and r["bbox"][3] >= 0.999 for r in results)


def test_evaluation_without_iscrowd(gt_dataset):
    with open(gt_dataset.ann_file, encoding="utf-8") as fh:
        data = json.load(fh)
    for ann in data["annotations"]:
        del ann["iscrowd"]
    with open(gt_dataset.ann_file, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    metrics = evaluate(GroundTruthModel(), ground_truth_postprocess, gt_dataset, gt_dataset.class_map, torch.device("cpu"))
    assert metrics["AP"] == pytest.approx(1.0)


def test_coco_metrics_of_perfect_missing_and_no_detections(coco_dirs):
    data = json.loads(coco_dirs["val_ann"].read_text())
    image_ids = [img["id"] for img in data["images"]]
    assert coco_bbox_metrics(str(coco_dirs["val_ann"]), [], image_ids) == {n: 0.0 for n in METRIC_NAMES}

    perfect = [
        {"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.9}
        for a in data["annotations"]
        if not a["iscrowd"] and a["bbox"][2] > 0
    ]
    # the first image holds a zero-width ground truth that no detection can match
    metrics = coco_bbox_metrics(str(coco_dirs["val_ann"]), perfect, image_ids[1:])
    assert tuple(metrics) == METRIC_NAMES
    assert metrics["AP"] == pytest.approx(1.0) and metrics["AP50"] == pytest.approx(1.0)
    assert 0.5 < coco_bbox_metrics(str(coco_dirs["val_ann"]), perfect, image_ids)["AP"] < 1.0

    # restricted to an image whose detections are all missing -> zero recall there
    first = image_ids[0]
    partial = [r for r in perfect if r["image_id"] != first]
    assert coco_bbox_metrics(str(coco_dirs["val_ann"]), partial, [first])["AR100"] == 0.0
