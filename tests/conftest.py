"""Shared fixtures: a tiny synthetic COCO-style dataset written to a temporary directory."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import toy_family  # noqa: F401  (registers the "toy" family)

CATEGORIES = [
    {"id": 20, "name": "blue"},  # deliberately unsorted and non-contiguous
    {"id": 3, "name": "red"},
    {"id": 7, "name": "green"},
]
COLOURS = {3: (220, 30, 30), 7: (30, 200, 30), 20: (30, 30, 220)}
SIZES = [(64, 96), (96, 64), (80, 80), (50, 120), (64, 64), (72, 100)]  # (h, w)


def _write_split(root: Path, name: str, first_id: int) -> tuple[Path, Path]:
    image_dir = root / name
    image_dir.mkdir()
    rng = np.random.default_rng(first_id)
    images, annotations = [], []
    ann_id = 1
    for i, (h, w) in enumerate(SIZES):
        image_id = first_id + i * 3
        pixels = rng.integers(90, 130, size=(h, w, 3), dtype=np.uint8)
        boxes: list[tuple[int, list[float], int]] = []
        if i != 2:  # image index 2 has no annotations at all
            for k, cat in enumerate((3, 7, 20)[: 1 + i % 3]):
                x, y = 4 + 14 * k, 6 + 10 * k
                bw, bh = 20 + 2 * i, 16 + 3 * k
                pixels[y : y + bh, x : x + bw] = COLOURS[cat]
                boxes.append((cat, [x, y, bw, bh], 0))
        if i == 0:
            boxes.append((7, [1, 1, 30, 30], 1))      # crowd: not a training target
            boxes.append((3, [10, 10, 0, 12], 0))     # zero width: invalid
            boxes.append((3, [w + 5, 2, 10, 10], 0))  # fully outside: invalid after clipping
            boxes.append((20, [w - 10.5, h - 8.25, 40, 40], 0))  # partly outside: clipped
        Image.fromarray(pixels).save(image_dir / f"{image_id}.png")
        images.append({"id": image_id, "file_name": f"{image_id}.png", "height": h, "width": w})
        for cat, bbox, crowd in boxes:
            annotations.append(
                {"id": ann_id, "image_id": image_id, "category_id": cat, "bbox": bbox,
                 "area": float(bbox[2] * bbox[3]), "iscrowd": crowd}
            )
            ann_id += 1
    ann_file = root / f"instances_{name}.json"
    ann_file.write_text(json.dumps({"images": images, "annotations": annotations, "categories": CATEGORIES}))
    return ann_file, image_dir


@pytest.fixture()
def coco_dirs(tmp_path: Path) -> dict[str, Path]:
    train_ann, train_images = _write_split(tmp_path, "train", 100)
    val_ann, val_images = _write_split(tmp_path, "val", 500)
    return {
        "root": tmp_path,
        "train_ann": train_ann, "train_images": train_images,
        "val_ann": val_ann, "val_images": val_images,
    }


@pytest.fixture()
def toy_config_file(coco_dirs: dict[str, Path]) -> Path:
    """A TOML config training the toy family on the synthetic data."""
    path = coco_dirs["root"] / "toy.toml"
    path.write_text(
        f"""
[data]
train_ann = "{coco_dirs['train_ann']}"
train_images = "{coco_dirs['train_images']}"
val_ann = "{coco_dirs['val_ann']}"
val_images = "{coco_dirs['val_images']}"
input_size = [64, 64]
workers = 0

[model]
family = "toy"

[model.params]
num_boxes = 4
width = 8
custom_transform = true

[optim]
optimizer = "sgd"
lr = 0.05
weight_decay = 1e-4
warmup_steps = 2
epochs = 3
batch_size = 2
grad_clip = 5.0
ema = true
ema_decay = 0.9

[eval]
score_thr = 0.0

[runtime]
seed = 7
device = "cpu"
log_interval = 1
eval_interval = 1
output_dir = "{coco_dirs['root'] / 'run'}"
"""
    )
    return path


@pytest.fixture(scope="module")
def one_thread():
    """Tiny tensors do not gain from a thread pool."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)
