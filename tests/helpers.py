"""Synthetic images, targets and raw outputs shared by the tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from libretensor.boxes import pairwise_iou, valid_box_mask
from libretensor.data.augment import Sample
from libretensor.training import trainer

# (image size, boxes); every box is painted in a colour that is unique to its label
LAYOUT = [
    ((200, 300), [(10, 10, 90, 70), (120, 20, 200, 90), (30, 110, 130, 190), (180, 120, 290, 195)]),
    ((300, 200), [(5, 5, 95, 95), (105, 40, 195, 140), (20, 160, 120, 290)]),
    ((160, 160), [(0, 0, 70, 70), (85, 85, 160, 160)]),
    ((240, 320), [(20, 30, 140, 110), (170, 60, 310, 220)]),
    ((100, 100), []),
]
NUM_LABELS = sum(len(boxes) for _, boxes in LAYOUT)

SCENE_COLOURS = {4: (220, 30, 30), 9: (30, 200, 30), 17: (40, 40, 230)}  # category id -> colour
# (height, width) and [(category id, xyxy box)]; non-square images need the letterbox to be undone.
SCENES = [
    ((128, 128), [(4, (12, 20, 60, 70)), (17, (74, 66, 118, 116))]),
    ((96, 128), [(9, (20, 16, 84, 64))]),
    ((128, 96), [(17, (10, 60, 70, 112)), (4, (40, 8, 88, 44))]),
    ((128, 128), [(9, (60, 10, 116, 58)), (4, (14, 72, 58, 120))]),
    ((64, 128), [(17, (50, 8, 106, 56))]),
    ((128, 128), [(9, (30, 40, 100, 100))]),
    ((192, 256), [(4, (30, 30, 130, 120)), (9, (150, 80, 240, 170))]),
    ((128, 128), [(17, (8, 8, 56, 48)), (9, (66, 70, 122, 122))]),
]


def make_target(boxes=(), labels=(), size=(128, 128), image_id=0) -> dict:
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "image_id": image_id, "orig_size": size, "scale": 1.0, "pad": (0.0, 0.0),
    }


def random_raw(channels, batch=2, size=(128, 128), seed=0, requires_grad=True):
    """Normally distributed raw outputs of the strides 8, 16 and 32."""
    gen = torch.Generator().manual_seed(seed)
    return tuple(
        torch.randn(batch, channels, size[0] // s, size[1] // s, generator=gen).requires_grad_(requires_grad)
        for s in (8, 16, 32)
    )


def reference_match(cost, iou, cand, topq):
    """Dynamic-k selection with Python loops; nested lists ``[G][A]``."""
    num_gt, num_anchors = len(cost), len(cost[0])
    selected = [[False] * num_anchors for _ in range(num_gt)]
    for g in range(num_gt):
        idx = [a for a in range(num_anchors) if cand[g][a]]
        if not idx:
            continue
        top = sorted((iou[g][a] for a in idx), reverse=True)[:topq]
        k = min(max(math.floor(sum(top)), 1), len(idx))
        for a in sorted(idx, key=lambda a: (cost[g][a], a))[:k]:
            selected[g][a] = True
    matched = []
    for a in range(num_anchors):
        gs = [g for g in range(num_gt) if selected[g][a]]
        matched.append(min(gs, key=lambda g: (cost[g][a], g)) if gs else -1)
    return matched


def label_colour(label: int) -> tuple[int, int, int]:
    return (60 + 60 * (label % 4), 60 + 60 * (label // 4 % 4), 255 - 15 * label)


def painted(index: int) -> tuple[np.ndarray, dict]:
    """Image ``index`` of ``LAYOUT``, black outside the boxes, and its target."""
    size, boxes = LAYOUT[index]
    first = sum(len(b) for _, b in LAYOUT[:index])
    labels = list(range(first, first + len(boxes)))
    image = np.zeros((*size, 3), dtype=np.uint8)
    for label, (x1, y1, x2, y2) in zip(labels, boxes):
        image[y1:y2, x1:x2] = label_colour(label)
    return image, make_target(boxes, labels, size, image_id=index)


def painted_sample(index: int) -> Sample:
    image, target = painted(index)
    return Sample(image, target["boxes"], target["labels"])


def solid(value: int, size) -> np.ndarray:
    return np.full((*size, 3), value, dtype=np.uint8)


def unlabelled(image: np.ndarray) -> Sample:
    return Sample(image, torch.zeros(0, 4), torch.zeros(0, dtype=torch.int64))


def to_pixels(image: torch.Tensor) -> np.ndarray:
    """Undo ``ToTensor`` with mean 0 and standard deviation 1."""
    return (image * 255).round().permute(1, 2, 0).numpy().astype(np.uint8)


def assert_valid_output(image: torch.Tensor, target: dict, size) -> None:
    """Shapes, types and box limits that every training transform guarantees."""
    assert image.shape == (3, *size) and image.dtype == torch.float32
    boxes = target["boxes"]
    assert boxes.dtype == torch.float32 and boxes.shape == (len(target["labels"]), 4)
    assert target["labels"].dtype == torch.int64
    assert bool(valid_box_mask(boxes).all())
    assert (boxes >= 0).all() and (boxes[:, [0, 2]] <= size[1]).all() and (boxes[:, [1, 3]] <= size[0]).all()


def assert_boxes_match_pixels(pixels: np.ndarray, boxes, labels, tight: bool = True) -> None:
    """The box interior has the colour of its label; with ``tight`` that colour also ends at every edge.

    A margin of 2 px on both sides allows for interpolation. ``tight`` needs
    images that occur only once on the canvas.
    """
    height, width = pixels.shape[:2]

    def is_colour(region, label):
        return np.abs(region.astype(int) - label_colour(label)).max(axis=-1) <= 4

    for (x1, y1, x2, y2), label in zip(boxes.tolist(), labels.tolist()):
        inner = pixels[math.ceil(y1) + 2 : math.floor(y2) - 2, math.ceil(x1) + 2 : math.floor(x2) - 2]
        assert is_colour(inner, label).all(), (label, (x1, y1, x2, y2))
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        assert np.abs(pixels[cy, cx].astype(int) - label_colour(label)).max() <= 3, (label, (x1, y1, x2, y2))
        if not tight:
            continue
        for x, y in ((math.floor(x1) - 3, cy), (math.ceil(x2) + 2, cy), (cx, math.floor(y1) - 3), (cx, math.ceil(y2) + 2)):
            if 0 <= x < width and 0 <= y < height:
                assert not is_colour(pixels[y, x], label), (label, (x1, y1, x2, y2), (x, y))


def write_scenes(root: Path, repeats: int) -> Path:
    """Write ``SCENES`` as a COCO dataset that lists every image ``repeats`` times; returns the annotation file."""
    images, annotations = [], []
    for index, ((height, width), objects) in enumerate(SCENES):
        pixels = solid(114, (height, width))
        for category, (x1, y1, x2, y2) in objects:
            pixels[y1:y2, x1:x2] = SCENE_COLOURS[category]
        Image.fromarray(pixels).save(root / f"{index}.png")
        for _ in range(repeats):
            image_id = len(images) + 1
            images.append({"id": image_id, "file_name": f"{index}.png", "height": height, "width": width})
            for category, (x1, y1, x2, y2) in objects:
                annotations.append({
                    "id": len(annotations) + 1, "image_id": image_id, "category_id": category, "iscrowd": 0,
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
                })
    categories = [{"id": category, "name": f"class{category}"} for category in SCENE_COLOURS]
    ann_file = root / "instances.json"
    ann_file.write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories}))
    return ann_file


def scene_paths(root: Path) -> list[str]:
    return [str(root / f"{index}.png") for index in range(len(SCENES))]


def assert_every_object_found_and_ranked_first(results):
    for result, (_, objects) in zip(results, SCENES, strict=True):
        detections = result["detections"]
        assert detections, result
        iou = pairwise_iou(
            torch.tensor([box for _, box in objects], dtype=torch.float32),
            torch.tensor([d["box"] for d in detections]),
        )
        same_class = torch.tensor([[d["category_id"] == category for d in detections] for category, _ in objects])
        correct = (iou > 0.5) & same_class
        near_object = iou > 0.3
        scores = torch.tensor([d["score"] for d in detections])
        assert correct.any(dim=1).all(), f"object not found: {result}"
        assert near_object.any(dim=0).all(), f"detection away from every object: {result}"
        # After this short training a second class or a loose duplicate box may remain on an object,
        # but only with a lower score than the correct detection.
        best_right = torch.where(correct, scores, torch.zeros(())).amax(dim=1)
        best_other = torch.where(near_object & ~correct, scores, torch.zeros(())).amax(dim=1)
        assert (best_right > best_other).all(), f"a wrong detection ranked first: {result}"


class Interrupted(Exception):
    """Raised by :func:`interrupt` in place of a crash of the run."""


def interrupt(monkeypatch, *, at_step=None, at_evaluation=None, at_second_save_of_epoch=None):
    """Make the next run fail before iteration ``at_step``, in its ``at_evaluation``-th evaluation, or when it
    writes ``last.pt`` after the evaluation of epoch ``at_second_save_of_epoch``."""
    real_build, real_evaluate, evaluations = trainer.build, trainer.evaluate, []
    real_save = trainer.save_checkpoint

    def save(path, **kwargs):
        if path.name == "last.pt" and kwargs["epoch"] == at_second_save_of_epoch and kwargs["train_state"]["evaluated"]:
            raise Interrupted
        real_save(path, **kwargs)

    monkeypatch.setattr(trainer, "save_checkpoint", save)

    def build(*args):
        family = real_build(*args)
        original = getattr(family.criterion, "on_step", None)

        def on_step(step, total_steps):
            if step == at_step:
                raise Interrupted
            if original is not None:
                original(step, total_steps)

        family.criterion.on_step = on_step
        return family

    def evaluate(*args, **kwargs):
        evaluations.append(None)
        if len(evaluations) == at_evaluation:
            raise Interrupted
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(trainer, "build", build)
    monkeypatch.setattr(trainer, "evaluate", evaluate)


# Four images (height, width) with one box each, in pixels of its image: the sources of a worked mosaic.
MOSAIC_SIZES = [(480, 640), (640, 480), (427, 640), (375, 500)]
MOSAIC_BOXES = [(100, 120, 300, 360), (50, 200, 250, 600), (320, 100, 640, 427), (10, 10, 60, 40)]


def mosaic_sources() -> list[tuple[np.ndarray, dict]]:
    """The four images with the labels 1 to 4; every pixel has a value of its own position."""
    samples = []
    for index, ((height, width), box) in enumerate(zip(MOSAIC_SIZES, MOSAIC_BOXES)):
        rows, cols = np.mgrid[0:height, 0:width]
        image = np.stack((rows % 256, cols % 256, (rows // 3 + cols // 5 + 60 * index) % 256), axis=-1).astype(np.uint8)
        samples.append((image, make_target([box], [index + 1], size=(height, width), image_id=10 + index)))
    return samples


class RawSamples:
    """A dataset of raw samples that records which of them are read."""

    def __init__(self, samples) -> None:
        self.samples = list(samples)
        self.read: list[int] = []

    def __len__(self) -> int:
        return len(self.samples)

    def load_raw(self, index: int):
        self.read.append(index)
        image, target = self.samples[index]
        return image.copy(), {**target, "boxes": target["boxes"].clone(), "labels": target["labels"].clone()}
