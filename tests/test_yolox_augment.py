"""YOLOX training augmentation."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from helpers import (
    LAYOUT,
    NUM_LABELS,
    assert_boxes_match_pixels,
    assert_valid_output,
    label_colour,
    make_target,
    painted,
    solid,
    to_pixels,
    unlabelled,
)
from libretensor.config import DataConfig
from libretensor.data.coco import CocoDetection
from libretensor.data.collate import collate
from libretensor.data.transforms import FILL_VALUE
from libretensor.models.yolox import augment
from libretensor.models.yolox.augment import AUG_DEFAULTS, YoloxTrainTransform

RAW = dict(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))  # keeps pixel values readable
PLAIN = {"mosaic": False, "color_jitter": False, "flip_prob": 0.0}


class PaintedDataset:
    def __len__(self) -> int:
        return len(LAYOUT)

    def load_raw(self, index: int):
        return painted(index)


def _pipeline(size=(128, 160), **cfg):
    transform = YoloxTrainTransform(DataConfig(input_size=size, **RAW), cfg)
    dataset = PaintedDataset()
    transform.bind(dataset)
    return transform, dataset


def test_mosaic_boxes_follow_pixels():
    transform, dataset = _pipeline(color_jitter=False)
    seen: set[int] = set()
    for seed in range(60):
        torch.manual_seed(seed)
        image, target = transform(*dataset.load_raw(seed % len(dataset)))
        assert_valid_output(image, target, (128, 160))
        assert_boxes_match_pixels(to_pixels(image), target["boxes"], target["labels"], tight=False)
        assert target["scale"] == 1.0 and target["pad"] == (0.0, 0.0)
        assert target["image_id"] == seed % len(dataset)
        seen |= set(target["labels"].tolist())
    assert seen == set(range(NUM_LABELS))


def test_mosaic_places_the_samples_in_the_order_drawn():
    """The current image is top-left; the others fill top-right, bottom-left and bottom-right."""
    loaded = []

    class Solid:
        def __len__(self):
            return 100

        def load_raw(self, index):
            loaded.append(index)
            return solid(index, (128, 160)), make_target()

    transform, _ = _pipeline(color_jitter=False, flip_prob=0.0, mosaic_scale=[2.0, 2.0])  # fills every quadrant
    transform.bind(Solid())
    torch.manual_seed(0)
    image, _ = transform(solid(200, (128, 160)), make_target())
    pixels = to_pixels(image)[..., 0]
    assert len(set(loaded)) == 3
    assert [pixels[y, x] for y in (0, -1) for x in (0, -1)] == [200, *loaded]


def test_mixup_blends_and_concatenates():
    transform, dataset = _pipeline(mosaic=False, mixup=True, color_jitter=False, flip_prob=0.0)
    for seed in range(20):
        torch.manual_seed(seed)
        image, target = transform(*dataset.load_raw(4))  # no boxes of its own, all black
        assert_valid_output(image, target, (128, 160))
        pixels = to_pixels(image)
        for (x1, y1, x2, y2), label in zip(target["boxes"].tolist(), target["labels"].tolist()):
            cx, cy = math.floor((x1 + x2) / 2), math.floor((y1 + y2) / 2)
            own = 0 if cx < 128 else FILL_VALUE  # the 100x100 image covers 128 columns
            expected = (np.array(label_colour(label)) + own) / 2
            assert np.abs(pixels[cy, cx] - expected).max() <= 3
    torch.manual_seed(0)
    _, own_target = transform(*dataset.load_raw(0))
    assert own_target["labels"][:4].tolist() == [0, 1, 2, 3]  # own boxes come first


def test_blending_and_color_jitter_round_halves_to_even(monkeypatch):
    transform, _ = _pipeline(mosaic=False, mixup=True, flip_prob=0.0)
    monkeypatch.setattr(augment, "color_jitter", lambda image: image + np.float32(0.5))
    monkeypatch.setattr(transform, "_draw", lambda: unlabelled(solid(FILL_VALUE, (128, 160))))
    for value, blended in ((101, 108), (103, 108)):  # (101 + 114) / 2 = 107.5, (103 + 114) / 2 = 108.5
        image, _ = transform(solid(value, (128, 160)), make_target())
        assert (to_pixels(image) == blended).all()  # 108 + 0.5 -> 108


def test_letterbox_phase_is_exact_and_flip_mirrors():
    size = (100, 150)
    plain, dataset = _pipeline(size, **PLAIN)
    flipped, _ = _pipeline(size, **{**PLAIN, "flip_prob": 1.0})
    image, target = plain(*dataset.load_raw(0))  # 200 x 300 -> exactly half
    assert torch.equal(target["boxes"], dataset.load_raw(0)[1]["boxes"] / 2)
    assert target["scale"] == 0.5
    assert_boxes_match_pixels(to_pixels(image), target["boxes"], target["labels"])
    mirrored, mirrored_target = flipped(*dataset.load_raw(0))
    assert torch.equal(mirrored, image.flip(-1))
    x1, y1, x2, y2 = target["boxes"].unbind(1)
    assert torch.equal(mirrored_target["boxes"], torch.stack((150 - x2, y1, 150 - x1, y2), dim=1))
    assert torch.equal(mirrored_target["labels"], target["labels"])


def test_letterbox_drops_boxes_below_one_pixel():
    transform, _ = _pipeline((64, 64), **PLAIN)
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    boxes = [(0, 0, 5, 100), (0, 0, 10, 10), (100, 100, 300, 300)]
    _, target = transform(image, make_target(boxes, [0, 1, 2], (640, 640)))
    assert target["labels"].tolist() == [1, 2]


@pytest.mark.parametrize("final_epochs, strong", [
    (2, [True] * 4 + [False] * 2), (0, [True] * 6), (10, [False] * 6),
])
@pytest.mark.filterwarnings("ignore:final_epochs")
def test_strong_phase_ends_before_the_final_epochs(final_epochs, strong):
    transform, _ = _pipeline(final_epochs=final_epochs)
    states = []
    for epoch in range(6):
        transform.on_epoch_start(epoch, 6)
        states.append(transform.strong)
    assert states == strong


def test_final_phase_is_the_plain_letterbox_pipeline():
    transform, dataset = _pipeline(final_epochs=2, mixup=True, color_jitter=False, flip_prob=0.0)
    reference, _ = _pipeline(**PLAIN)
    expected, expected_target = reference(*dataset.load_raw(1))
    transform.on_epoch_start(5, 6)
    image, target = transform(*dataset.load_raw(1))
    assert torch.equal(image, expected) and torch.equal(target["boxes"], expected_target["boxes"])
    transform.on_epoch_start(0, 6)
    assert not torch.equal(transform(*dataset.load_raw(1))[0], expected)


@pytest.mark.parametrize("cfg", [{}, {"mixup": True}, {"mosaic": False}])
def test_empty_targets(cfg):
    transform = YoloxTrainTransform(DataConfig(input_size=(64, 96), **RAW), cfg)

    class Empty:
        def __len__(self):
            return 3

        def load_raw(self, index):
            return np.full((50, 70, 3), 200, dtype=np.uint8), make_target([], [], (50, 70), index)

    transform.bind(Empty())
    image, target = transform(*Empty().load_raw(0))
    assert_valid_output(image, target, (64, 96))
    assert target["boxes"].shape == (0, 4) and target["labels"].shape == (0,)


def test_determinism_and_no_input_mutation():
    transform, dataset = _pipeline(mixup=True)
    raw_image, raw_target = dataset.load_raw(0)
    outputs = []
    for seed in (3, 3, 4):
        torch.manual_seed(seed)
        outputs.append(transform(raw_image, raw_target))
    assert torch.equal(outputs[0][0], outputs[1][0]) and torch.equal(outputs[0][1]["boxes"], outputs[1][1]["boxes"])
    assert not torch.equal(outputs[0][0], outputs[2][0])
    clean_image, clean_target = dataset.load_raw(0)
    assert np.array_equal(raw_image, clean_image) and torch.equal(raw_target["boxes"], clean_target["boxes"])


def test_default_options():
    transform = YoloxTrainTransform(DataConfig(input_size=(64, 64)), {})
    assert transform.mosaic and not transform.mixup and transform.color_jitter
    assert transform.mosaic_scale == (0.5, 1.5) and transform.final_epochs == 15 and transform._flip.p == 0.5
    assert set(AUG_DEFAULTS) == {"mosaic", "mosaic_scale", "mixup", "color_jitter", "flip_prob", "final_epochs"}


@pytest.mark.parametrize("key, value", [
    ("mosaic", 1), ("mosaic_scale", [1.5, 0.5]), ("mosaic_scale", [0.0, 1.0]), ("mosaic_scale", [1.0]),
    ("mosaic_scale", "ab"), ("mosaic_scale", 1.0), ("mosaic_scale", ["0.5", "1.5"]), ("mosaic_scale", [0.5, math.inf]),
    ("mixup", "false"), ("color_jitter", 0), ("flip_prob", 1.5), ("flip_prob", -0.1), ("flip_prob", "0.5"),
    ("flip_prob", True), ("final_epochs", -1), ("final_epochs", 1.5),
])
def test_invalid_option_raises_and_names_the_key(key, value):
    with pytest.raises(ValueError, match=f"^{key} must be"):
        YoloxTrainTransform(DataConfig(input_size=(64, 64)), {key: value})


def test_mosaic_without_a_dataset_raises():
    transform = YoloxTrainTransform(DataConfig(input_size=(64, 64)), {})
    with pytest.raises(RuntimeError, match="bind"):
        transform(np.zeros((8, 8, 3), dtype=np.uint8), make_target([], [], (8, 8)))


@pytest.mark.parametrize("workers", [0, 2])
def test_through_dataset_and_loader(coco_dirs, workers):
    size = (64, 96)
    transform = YoloxTrainTransform(DataConfig(input_size=size), {"mixup": True, "final_epochs": 1})
    dataset = CocoDetection(coco_dirs["train_ann"], coco_dirs["train_images"], transform=transform)
    assert transform.dataset is dataset
    torch.manual_seed(0)
    loader = DataLoader(dataset, batch_size=3, num_workers=workers, collate_fn=collate)
    for epoch in range(2):
        transform.on_epoch_start(epoch, 2)
        ids = []
        for images, targets in loader:
            assert images.shape == (3, 3, *size)
            for image, target in zip(images, targets):
                assert_valid_output(image, target, size)
                ids.append(target["image_id"])
                # Mosaic sets scale 1, so the scale shows whether the workers saw the phase switch.
                h, w = target["orig_size"]
                expected = 1.0 if epoch == 0 else min(size[0] / h, size[1] / w)
                assert target["scale"] == pytest.approx(expected)
        assert ids == dataset.image_ids


def test_warns_once_when_the_final_phase_covers_the_whole_run():
    transform, _ = _pipeline(final_epochs=5)
    with pytest.warns(UserWarning, match="final_epochs = 5 covers all 5 epochs: mosaic and mixup will never run"):
        transform.on_epoch_start(0, 5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        transform.on_epoch_start(1, 5)


@pytest.mark.parametrize("cfg, epochs", [({"mosaic": False}, 5), ({}, 6)], ids=["nothing-to-skip", "one-strong-epoch"])
def test_no_warning_when_no_augmentation_is_lost(cfg, epochs):
    transform, _ = _pipeline(final_epochs=5, **cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        transform.on_epoch_start(0, epochs)
