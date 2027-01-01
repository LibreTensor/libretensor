"""RT-DETRv2 training augmentation."""

from __future__ import annotations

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
    make_target,
    painted,
    painted_sample,
    solid,
    to_pixels,
    unlabelled,
)
from libretensor.boxes import pairwise_iou
from libretensor.config import DataConfig
from libretensor.data.augment import Sample
from libretensor.data.coco import CocoDetection
from libretensor.data.collate import collate
from libretensor.data.transforms import FILL_VALUE, default_eval_transform
from libretensor.models.rtdetrv2 import augment
from libretensor.models.rtdetrv2.augment import AUG_DEFAULTS, Rtdetrv2TrainTransform, validate_options

SIZE = (128, 160)
RAW = dict(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))  # keeps pixel values readable
OFF = {"photometric": False, "zoom_out": False, "iou_crop": False}
STEPS = ("photometric_distortion", "zoom_out", "iou_crop")


def _transform(size=SIZE, **cfg):
    return Rtdetrv2TrainTransform(DataConfig(input_size=size, **RAW), cfg)


def _script(monkeypatch, draws=(), integers=()):
    """Replace the random draws: ``draws`` are fractions of the range, ``integers`` the values themselves."""
    draws, integers, counts = iter(draws), iter(integers), []
    monkeypatch.setattr(augment, "uniform", lambda low, high: low + (high - low) * next(draws))
    monkeypatch.setattr(augment, "randint", lambda count: (counts.append(count), next(integers))[1])
    return counts


# --- photometric distortion ---------------------------------------------------------------------

PIXEL = np.array([[[200, 100, 50]]], dtype=np.uint8)
ON, NO = 0.0, 0.5  # a step runs if its draw is below 1/2


@pytest.mark.parametrize("draws, expected", [
    ([NO, NO, NO], (200, 100, 50)),
    ([ON, 1.0, NO, NO], (232, 132, 82)),
    ([ON, 0.0, NO, NO], (168, 68, 18)),
    ([NO, ON, 0.0, NO], (100, 50, 25)),
    ([NO, ON, 1.0, NO], (255, 150, 75)),
    # grey = 0.299 * 200 + 0.587 * 100 + 0.114 * 50 = 124.2
    ([NO, NO, ON, 0.0], (162, 112, 87)),  # 162.1, 112.1, 87.1
    ([NO, NO, ON, 1.0], (238, 88, 13)),  # 237.9, 87.9, 12.9
    # (232, 132, 82) * 1.5 = (348, 198, 123), grey 234.3; clipping between the steps would change the result
    ([ON, 1.0, ON, 1.0, ON, 0.0], (255, 216, 179)),
])
def test_photometric_steps(monkeypatch, draws, expected):
    _script(monkeypatch, draws)
    out = augment.photometric_distortion(PIXEL)
    assert out.dtype == np.uint8 and out[0, 0].tolist() == list(expected)


def test_photometric_rounds_halves_up_and_keeps_the_input(monkeypatch):
    image = np.array([[[1, 3, 5]]], dtype=np.uint8)
    _script(monkeypatch, [NO, ON, 0.0, NO])  # times 0.5
    assert augment.photometric_distortion(image)[0, 0].tolist() == [1, 2, 3]
    assert image[0, 0].tolist() == [1, 3, 5]


def test_photometric_steps_are_independent_with_probability_one_half():
    torch.manual_seed(0)
    # None of the three steps runs in 1/8 of the cases.
    unchanged = sum(np.array_equal(augment.photometric_distortion(PIXEL), PIXEL) for _ in range(2000))
    assert 190 <= unchanged <= 310  # expected 250, standard deviation 15, a few more from rounding


# --- zoom-out -----------------------------------------------------------------------------------


def test_zoom_out_exact(monkeypatch):
    image = np.zeros((10, 21, 3), dtype=np.uint8)
    sample = Sample(image, torch.tensor([[1.0, 2, 11, 9]]), torch.tensor([4]))
    counts = _script(monkeypatch, [0.5], [3, 2])  # r = 1.5: canvas 15 x 31.5 -> 32
    out = augment.zoom_out(sample, 2.0)
    assert out.image.shape == (15, 32, 3) and counts == [32 - 21 + 1, 15 - 10 + 1]
    inside = (out.image == 0).all(axis=-1)
    assert inside[2:12, 3:24].all() and inside.sum() == 210 and (out.image[~inside] == FILL_VALUE).all()
    assert out.boxes.tolist() == [[4, 4, 14, 11]] and out.labels.tolist() == [4]
    assert sample.boxes.tolist() == [[1, 2, 11, 9]]


def test_zoom_out_ratio_one_changes_nothing():
    sample = painted_sample(0)
    out = augment.zoom_out(sample, 1.0)
    assert np.array_equal(out.image, sample.image) and torch.equal(out.boxes, sample.boxes)


def test_zoom_out_range_and_boxes():
    ratios = []
    for seed in range(200):
        torch.manual_seed(seed)
        index = seed % 4
        out = augment.zoom_out(painted_sample(index), 4.0)
        h, w = LAYOUT[index][0]
        ratios.append(out.image.shape[0] / h)
        assert out.image.shape[1] / w == pytest.approx(ratios[-1], abs=0.01)
        assert_boxes_match_pixels(out.image, out.boxes, out.labels)
    assert min(ratios) < 1.1 and max(ratios) > 3.9 and max(ratios) <= 4.0
    assert np.mean(ratios) == pytest.approx(2.5, abs=0.25)  # standard deviation 0.06


# --- IoU crop -----------------------------------------------------------------------------------


def _crops(draws):
    """Fractions of [0.3, 1] that give the relative crop sides ``draws``."""
    return [(d - 0.3) / 0.7 for d in draws]


def test_iou_crop_exact(monkeypatch):
    image = np.arange(100 * 100 * 3, dtype=np.uint32).reshape(100, 100, 3).astype(np.uint8)
    boxes = [[20, 20, 60, 60], [50, 50, 90, 90], [0, 0, 20, 20], [65, 30, 75, 40]]
    sample = Sample(image, torch.tensor(boxes, dtype=torch.float32), torch.arange(4))
    counts = _script(monkeypatch, _crops([0.5, 0.4]), [1, 10, 20])  # width 50, height 40 at (10, 20)
    out = augment.iou_crop(sample)
    assert counts == [6, 51, 61]
    assert np.array_equal(out.image, image[20:60, 10:60])
    # centres: (40, 40) inside; (70, 70) and (10, 10) outside; (70, 35) outside
    assert out.labels.tolist() == [0] and out.boxes.tolist() == [[10, 0, 50, 40]]


def test_centre_on_the_crop_border_is_outside(monkeypatch):
    sample = Sample(solid(0, (100, 100)), torch.tensor([[0.0, 0, 20, 60], [10, 0, 50, 60]]), torch.arange(2))
    _script(monkeypatch, _crops([0.5, 0.5]), [1, 10, 0])  # crop (10, 0, 60, 50): x = 10 is the first centre
    assert augment.iou_crop(sample).labels.tolist() == [1]


@pytest.mark.parametrize("choice, accepted", [(1, True), (2, True), (3, False), (4, False), (5, False)])
def test_iou_crop_measures_the_whole_boxes(monkeypatch, choice, accepted):
    """IoU 0.4 with the whole box; clipped to the crop the box would have IoU 0.5."""
    sample = Sample(solid(0, (100, 100)), torch.tensor([[25.0, 0, 62.5, 50]]), torch.tensor([0]))
    crop = torch.tensor([[0.0, 0, 50, 50]])
    iou = float(pairwise_iou(sample.boxes, crop))
    assert iou == pytest.approx(0.4, abs=1e-6)
    _script(monkeypatch, _crops([0.5, 0.5]) * 40, [choice, *[0, 0] * 40])
    out = augment.iou_crop(sample)
    assert (out is not sample) == accepted
    assert out.image.shape == ((50, 50, 3) if accepted else (100, 100, 3))


def test_iou_crop_needs_only_one_box_above_the_threshold(monkeypatch):
    """IoU 0.4 and 0.04 with the crop: the largest counts at threshold 0.3, and both boxes are kept."""
    boxes = torch.tensor([[25.0, 0, 62.5, 50], [10, 10, 20, 20]])
    for order in ([0, 1], [1, 0]):
        sample = Sample(solid(0, (100, 100)), boxes[order], torch.tensor(order))
        _script(monkeypatch, _crops([0.5, 0.5]) * 40, [2, *[0, 0] * 40])
        out = augment.iou_crop(sample)
        assert out.image.shape == (50, 50, 3) and out.labels.tolist() == order


def test_iou_crop_accepts_an_iou_equal_to_the_threshold(monkeypatch):
    sample = Sample(solid(0, (100, 100)), torch.tensor([[0.0, 0, 50, 25]]), torch.tensor([0]))
    assert float(pairwise_iou(sample.boxes, torch.tensor([[0.0, 0, 50, 50]]))) == 0.5 == augment.MIN_IOUS[3]
    _script(monkeypatch, _crops([0.5, 0.5]) * 40, [3, *[0, 0] * 40])
    assert augment.iou_crop(sample).image.shape == (50, 50, 3)


def test_iou_crop_without_boxes_or_threshold_returns_the_sample(monkeypatch):
    empty, sample = unlabelled(solid(0, (50, 50))), painted_sample(0)
    _script(monkeypatch, [], [5, 0])
    assert augment.iou_crop(empty) is empty
    assert augment.iou_crop(sample) is sample


@pytest.mark.parametrize("width, height, skipped", [(0.3, 0.6, False), (0.3, 0.61, True), (0.61, 0.3, True), (0.6, 0.3, False)])
def test_iou_crop_aspect_ratio(monkeypatch, width, height, skipped):
    sample = Sample(solid(0, (100, 100)), torch.tensor([[0.0, 0, 30, 30]]), torch.tensor([0]))
    counts = _script(monkeypatch, [*_crops([width, height]), *_crops([0.5, 0.5])], [1, 0, 0])
    assert augment.iou_crop(sample).image.shape[0] == (50 if skipped else round(100 * height))
    assert len(counts) == 3  # a skipped attempt draws no position


def test_iou_crop_gives_up_after_forty_attempts(monkeypatch):
    sample = Sample(solid(0, (100, 100)), torch.tensor([[90.0, 90, 100, 100]]), torch.tensor([0]))
    counts = _script(monkeypatch, _crops([0.5, 0.5]) * 40, [1, *[0, 0] * 40])
    assert augment.iou_crop(sample) is sample
    assert len(counts) == 1 + 2 * 40


def test_iou_crop_properties():
    seen, cropped = set(), 0
    for seed in range(400):
        torch.manual_seed(seed)
        index = seed % 4
        sample = painted_sample(index)
        out = augment.iou_crop(sample)
        h, w = out.image.shape[:2]
        if out is sample:
            continue
        cropped += 1
        (full_h, full_w), _ = LAYOUT[index]
        assert 0.3 * full_h - 0.5 <= h <= full_h and 0.3 * full_w - 0.5 <= w <= full_w and 0.5 <= h / w <= 2
        assert len(out.labels) > 0 and (out.boxes >= 0).all() and (out.boxes <= torch.tensor([w, h, w, h])).all()
        assert_boxes_match_pixels(out.image, out.boxes, out.labels)
        seen |= set(out.labels.tolist())
    assert seen == set(range(NUM_LABELS)) and 100 < cropped < 340  # at least one sixth stays uncropped


def test_iou_crop_of_tiny_images():
    for size in ((1, 1), (1, 7), (2, 3)):
        sample = Sample(solid(9, size), torch.tensor([[0.0, 0, size[1], size[0]]]), torch.tensor([0]))
        for seed in range(50):
            torch.manual_seed(seed)
            out = augment.iou_crop(sample)
            assert min(out.image.shape[:2]) >= 1 and len(out.labels) == 1


# --- pipeline -----------------------------------------------------------------------------------


def test_final_phase_has_the_geometry_of_the_evaluation():
    transform = _transform(final_epochs=1, flip_prob=0.0)
    transform.on_epoch_start(1, 2)
    evaluation = default_eval_transform(DataConfig(input_size=SIZE, **RAW))
    for index in range(len(LAYOUT)):
        image, target = transform(*painted(index))
        expected, expected_target = evaluation(*painted(index))
        assert torch.equal(image, expected) and torch.equal(target["boxes"], expected_target["boxes"])
        assert target["image_id"] == index


def test_flip_comes_before_the_letterbox():
    """The padding stays at the bottom right, as in the evaluation."""
    size = (100, 200)  # image 1 is 300 x 200: scale 1/3, 100 x 67
    image, target = _transform(size, **OFF, flip_prob=1.0)(*painted(1))
    pixels = to_pixels(image)
    assert (pixels[:, 67:] == FILL_VALUE).all() and not (pixels[:, :67] == FILL_VALUE).all(axis=(0, 2)).any()
    expected = [[(200 - x2) / 3, y1 / 3, (200 - x1) / 3, y2 / 3] for x1, y1, x2, y2 in LAYOUT[1][1]]
    torch.testing.assert_close(target["boxes"], torch.tensor(expected))
    assert_boxes_match_pixels(pixels, target["boxes"], target["labels"])


def test_boxes_below_one_pixel_are_dropped():
    boxes = [(0, 0, 5, 100), (0, 0, 10, 10), (100, 100, 300, 300)]
    _, target = _transform((64, 64), **OFF, flip_prob=0.0)(solid(0, (640, 640)), make_target(boxes, [0, 1, 2]))
    assert target["labels"].tolist() == [1, 2]


@pytest.mark.parametrize("epoch", [0, 9])
def test_pipeline_boxes_follow_pixels(epoch):
    transform = _transform((256, 320), photometric=False, zoom_out_max=1.5, final_epochs=5)
    transform.on_epoch_start(epoch, 10)
    for seed in range(80):
        torch.manual_seed(seed)
        original, target = painted(seed % len(LAYOUT))
        image, out = transform(original, target)
        assert_valid_output(image, out, (256, 320))
        assert out["scale"] == 1.0 and out["pad"] == (0.0, 0.0) and out["image_id"] == seed % len(LAYOUT)
        # Thin remains of cropped boxes have no clean interior left.
        sides = out["boxes"][:, 2:] - out["boxes"][:, :2]
        large = (sides > 12).all(dim=1)
        assert_boxes_match_pixels(to_pixels(image), out["boxes"][large], out["labels"][large])
        clean, clean_target = painted(seed % len(LAYOUT))
        assert np.array_equal(original, clean) and torch.equal(target["boxes"], clean_target["boxes"])


def _record(monkeypatch) -> list[str]:
    calls = []
    for name in STEPS:
        original = getattr(augment, name)
        monkeypatch.setattr(augment, name, lambda *a, _f=original, _n=name: (calls.append(_n), _f(*a))[1])
    return calls


def test_phase_switch_and_order(monkeypatch):
    calls = _record(monkeypatch)
    monkeypatch.setattr(augment, "STEP_PROB", 1.0)
    transform = _transform(final_epochs=2)
    for epoch, expected in enumerate([list(STEPS)] * 4 + [[]] * 2):
        calls.clear()
        transform.on_epoch_start(epoch, 6)
        transform(*painted(1))
        assert calls == expected, epoch
    never = _transform(final_epochs=0)
    never.on_epoch_start(5, 6)
    assert never.strong


@pytest.mark.parametrize("key, step", list(zip(("photometric", "zoom_out", "iou_crop"), STEPS)))
def test_each_step_has_its_switch(monkeypatch, key, step):
    calls = _record(monkeypatch)
    monkeypatch.setattr(augment, "STEP_PROB", 1.0)
    _transform(**{key: False})(*painted(0))
    assert calls == [s for s in STEPS if s != step]


def test_zoom_out_probability(monkeypatch):
    calls = _record(monkeypatch)
    transform = _transform((32, 32), **{**OFF, "zoom_out": True})
    torch.manual_seed(0)
    for _ in range(400):
        transform(*painted(4))
    assert 160 <= len(calls) <= 240  # standard deviation 10


def test_warns_once_when_the_final_phase_covers_the_whole_run():
    transform = _transform(final_epochs=3)
    with pytest.warns(UserWarning, match="final_epochs = 3 covers all 3 epochs: .* never run") as caught:
        for epoch in range(3):
            transform.on_epoch_start(epoch, 3)
            assert not transform.strong
    assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _transform(final_epochs=3).on_epoch_start(0, 4)
        _transform(**OFF, final_epochs=3).on_epoch_start(0, 3)  # nothing is lost


@pytest.mark.parametrize("epoch", [0, 1])
def test_empty_targets(epoch):
    transform = _transform((64, 96), final_epochs=1)
    transform.on_epoch_start(epoch, 2)
    for _ in range(10):
        image, target = transform(solid(200, (50, 70)), make_target([], [], (50, 70)))
        assert_valid_output(image, target, (64, 96))
        assert target["boxes"].shape == (0, 4)


def test_determinism():
    outputs = []
    for seed in (3, 3, 4):
        torch.manual_seed(seed)
        transform = _transform()
        outputs.append([transform(*painted(i)) for i in range(4)])
    for (image, target), (same_image, same_target), (other_image, _) in zip(*outputs):
        assert torch.equal(image, same_image) and torch.equal(target["boxes"], same_target["boxes"])
        assert not torch.equal(image, other_image)


def test_defaults():
    assert AUG_DEFAULTS == {"final_epochs": 2, "photometric": True, "zoom_out": True, "zoom_out_max": 4.0,
                            "iou_crop": True, "flip_prob": 0.5}
    transform = _transform(hidden_dim=64)  # other keys are ignored
    assert transform.photometric and transform.zoom_out and transform.iou_crop
    assert (transform.zoom_out_max, transform.final_epochs, transform._flip.p) == (4.0, 2, 0.5)
    assert not hasattr(transform, "bind")  # needs no other samples


@pytest.mark.parametrize("cfg", [
    {"photometric": 1}, {"zoom_out": "false"}, {"iou_crop": 0}, {"zoom_out_max": 0.99}, {"zoom_out_max": 0},
    {"zoom_out_max": "4"}, {"zoom_out_max": float("inf")}, {"zoom_out_max": True}, {"flip_prob": -0.1},
    {"flip_prob": True}, {"final_epochs": -1}, {"final_epochs": 1.5},
], ids=str)
def test_invalid_options(cfg):
    for check in (validate_options, lambda c: _transform(**c)):
        with pytest.raises(ValueError, match=f"^{next(iter(cfg))} must be"):
            check(cfg)


@pytest.mark.parametrize("workers", [0, 2])
def test_through_dataset_and_loader(coco_dirs, workers):
    size = (64, 96)
    transform = _transform(size, final_epochs=1)
    dataset = CocoDetection(coco_dirs["train_ann"], coco_dirs["train_images"], transform=transform)
    plain = CocoDetection(coco_dirs["train_ann"], coco_dirs["train_images"],
                          transform=default_eval_transform(DataConfig(input_size=size, **RAW)))
    transform._flip.p = 0.0
    torch.manual_seed(0)
    loader = DataLoader(dataset, batch_size=3, num_workers=workers, collate_fn=collate)
    for epoch in range(2):
        transform.on_epoch_start(epoch, 2)
        images = torch.cat([images for images, _ in loader])
        assert images.shape == (6, 3, *size)
        unchanged = [torch.equal(image, plain[i][0]) for i, image in enumerate(images)]
        assert all(unchanged) if epoch == 1 else not all(unchanged)  # workers have seen the switch
