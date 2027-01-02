"""RT-DETRv2 training augmentation."""

from __future__ import annotations

import itertools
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
    """The transform with the defaults of the family for the options that ``cfg`` leaves out."""
    return Rtdetrv2TrainTransform(DataConfig(input_size=size, **RAW), {**AUG_DEFAULTS, **cfg})


def _script(monkeypatch, draws=(), integers=()):
    """Replace the random draws by the given values -> the ranges and the counts that were asked for."""
    draws, integers, spans, counts = iter(draws), iter(integers), [], []
    monkeypatch.setattr(augment, "uniform", lambda low, high: (spans.append((low, high)), next(draws))[1])
    monkeypatch.setattr(augment, "randint", lambda count: (counts.append(count), next(integers))[1])
    return spans, counts


def _float(pixels):
    return np.array(pixels, dtype=np.float32)


# --- photometric distortion ---------------------------------------------------------------------

PIXEL = np.array([[[200, 100, 50]]], dtype=np.uint8)
PAIR = [[[200, 100, 50], [1, 1, 1]]]  # grey 124.2 -> 124 and 1
ON, NO = 0.0, 0.5  # a step runs if its draw is below 1/2
EARLY, LATE = 0.0, 0.5  # the contrast comes before the saturation or after the hue
UNIT = (0.0, 1.0)


def test_constants():
    assert augment.STEP_PROB == 0.5
    assert (augment.BRIGHTNESS, augment.CONTRAST, augment.SATURATION) == ((0.875, 1.125), (0.5, 1.5), (0.5, 1.5))
    assert (augment.HUE, augment.HUE_STEPS) == ((-0.05, 0.05), 256)
    assert sorted(augment.CHANNEL_ORDERS) == sorted(itertools.permutations(range(3)))
    assert len(augment.CHANNEL_ORDERS) == 6
    assert augment.MIN_IOUS == (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
    assert (augment.CROP_ATTEMPTS, augment.CROP_SCALE, augment.MAX_CROP_ASPECT) == (40, (0.3, 1.0), 2.0)


def test_brightness_is_a_blend_with_black():
    assert augment.adjust_brightness(_float(PAIR), 1.125).tolist() == [[[225, 113, 56], [1, 1, 1]]]  # 112.5, 56.25
    assert augment.adjust_brightness(_float(PAIR), 0.875).tolist() == [[[175, 88, 44], [1, 1, 1]]]  # 87.5, 43.75
    assert augment.adjust_brightness(_float([[[240, 100, 0]]]), 1.125).tolist() == [[[255, 113, 0]]]  # 270 clamped


@pytest.mark.parametrize("rows", [1, 7, 32, 50, 1000])
def test_colour_operations_do_not_depend_on_the_block_height(monkeypatch, rows):
    image = np.random.default_rng(0).integers(0, 256, (50, 31, 3)).astype(np.float32)
    image[:20] //= 4  # the blocks differ in their mean grey
    operations = (
        lambda: augment.adjust_brightness(image, 1.1),
        lambda: augment.adjust_contrast(image, 1.4),
        lambda: augment.adjust_saturation(image, 0.6),
        lambda: augment.shift_hue(image, 7),
    )
    grey = np.floor(image @ augment.LUMA + np.float32(0.5))
    mean = np.float32(np.floor(grey.mean(dtype=np.float64) + 0.5))
    before = image.copy()
    monkeypatch.setattr(augment, "BLOCK_ROWS", 50)  # the whole image at once
    whole = [operation() for operation in operations]
    assert np.array_equal(whole[1], np.clip(np.floor(mean + np.float32(1.4) * (image - mean) + 0.5), 0, 255))
    monkeypatch.setattr(augment, "BLOCK_ROWS", rows)
    for operation, expected in zip(operations, whole, strict=True):
        out = operation()
        assert out.dtype == np.float32 and np.array_equal(out, expected)
    assert np.array_equal(image, before)


def test_contrast_is_a_blend_with_the_rounded_mean_grey():
    # The mean of the grey values 124 and 1 is 62.5, which becomes 63.
    assert augment.adjust_contrast(_float(PAIR), 0.5).tolist() == [[[132, 82, 57], [32, 32, 32]]]  # 131.5, 81.5, 56.5
    assert augment.adjust_contrast(_float(PAIR), 1.5).tolist() == [[[255, 119, 44], [0, 0, 0]]]  # 268.5, 118.5, 43.5
    assert augment.adjust_contrast(_float(PAIR), 0.0).tolist() == [[[63, 63, 63], [63, 63, 63]]]
    # Grey values 124 and 0: the mean is 62 and not the 62.1 of the grey values before they are rounded.
    two = _float([[[200, 100, 50], [0, 0, 0]]])
    assert augment.adjust_contrast(two, 0.0).tolist() == [[[62, 62, 62], [62, 62, 62]]]


def test_saturation_is_a_blend_with_the_grey_image():
    assert augment.adjust_saturation(_float(PAIR), 0.0).tolist() == [[[124, 124, 124], [1, 1, 1]]]
    assert augment.adjust_saturation(_float(PAIR), 0.5).tolist() == [[[162, 112, 87], [1, 1, 1]]]
    assert augment.adjust_saturation(_float(PAIR), 1.5).tolist() == [[[238, 88, 13], [1, 1, 1]]]
    # 0.299 * 10 + 0.587 * 20 + 0.114 * 31 = 18.264 -> 18; twice the distance from it, clamped below.
    assert augment.adjust_saturation(_float([[[10, 20, 31]]]), 2.0).tolist() == [[[2, 22, 44]]]
    assert augment.adjust_saturation(_float([[[0, 255, 0]]]), 1.5).tolist() == [[[0, 255, 0]]]  # grey 150: -75, 307.5


@pytest.mark.parametrize("pixel, steps, expected", [
    ((255, 0, 0), 64, (128, 255, 0)),  # a quarter turn: half way from yellow to green, 127.5
    ((255, 0, 0), 12, (255, 72, 0)),  # 255 * 6 * 12 / 256 = 71.7
    ((255, 0, 0), -12, (255, 0, 72)),
    ((255, 0, 0), 244, (255, 0, 72)),  # the hue wraps around
    ((0, 0, 255), 128, (255, 255, 0)),
    ((200, 100, 50), 128, (50, 150, 200)),  # value 200 and saturation 0.75 stay
    ((200, 100, 50), 0, (200, 100, 50)),
    ((200, 100, 50), 256, (200, 100, 50)),
    ((90, 90, 90), 100, (90, 90, 90)),  # grey has no hue
    ((0, 0, 0), 37, (0, 0, 0)),
])
def test_hue_shift(pixel, steps, expected):
    assert augment.shift_hue(_float([[pixel]]), steps)[0, 0].tolist() == list(expected)


def test_hue_shift_keeps_value_and_saturation():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (16, 16, 3)).astype(np.float32)
    for steps in (-12, -5, 1, 7, 12, 85):
        out = augment.shift_hue(image, steps)
        assert out.dtype == np.float32 and np.array_equal(out, np.floor(out))
        assert np.abs(out.max(axis=-1) - image.max(axis=-1)).max() <= 1  # the value, up to the rounding
        assert np.abs(out.min(axis=-1) - image.min(axis=-1)).max() <= 1  # with it the saturation
        back = augment.shift_hue(out, -steps)
        assert np.abs(back - image).max() <= 2
    thirds = augment.shift_hue(augment.shift_hue(augment.shift_hue(image, 85), 85), 86)  # a full turn in three parts
    assert np.abs(thirds - image).max() <= 2


@pytest.mark.parametrize("draws, expected", [
    ([NO, NO, NO, NO, EARLY, NO], (200, 100, 50)),
    ([ON, 1.125, NO, NO, NO, EARLY, NO], (225, 113, 56)),
    ([ON, 0.875, NO, NO, NO, LATE, NO], (175, 88, 44)),
    # One pixel: the mean grey of the contrast is its own grey, 124.
    ([NO, ON, 0.5, NO, NO, EARLY, NO], (162, 112, 87)),
    ([NO, ON, 1.5, NO, NO, LATE, NO], (238, 88, 13)),
    ([NO, NO, ON, 0.5, NO, EARLY, NO], (162, 112, 87)),
    ([NO, NO, ON, 1.5, NO, LATE, NO], (238, 88, 13)),
    ([NO, NO, NO, ON, 0.0, EARLY, NO], (200, 100, 50)),
])
def test_photometric_steps(monkeypatch, draws, expected):
    spans, counts = _script(monkeypatch, draws)
    out = augment.photometric_distortion(PIXEL)
    assert out.dtype == np.uint8 and out[0, 0].tolist() == list(expected)
    assert len(spans) == len(draws) and counts == []
    ranges = {span for span in spans if span != UNIT}
    assert ranges <= {augment.BRIGHTNESS, augment.CONTRAST, augment.SATURATION, augment.HUE} and len(ranges) <= 1


@pytest.mark.parametrize("draw, expected", [
    (0.05, (255, 72, 0)),  # 12.75 steps are cut to 12
    (-0.05, (255, 0, 72)),  # -12.75 to -12: towards zero
    (0.0392, (255, 54, 0)),  # 9.996 -> 9: 255 * 6 * 9 / 256 = 53.8
    (0.003, (255, 0, 0)),  # 0.765 -> 0
    (-0.003, (255, 0, 0)),  # -0.765 -> 0, so no shift is twice as likely as any other
    (-0.004, (255, 0, 6)),  # -1.02 -> -1: 5.98
])
def test_hue_draw_is_cut_to_whole_steps(monkeypatch, draw, expected):
    _script(monkeypatch, [NO, NO, NO, ON, draw, EARLY, NO])
    red = np.array([[[255, 0, 0]]], dtype=np.uint8)
    assert augment.photometric_distortion(red)[0, 0].tolist() == list(expected)


@pytest.mark.parametrize("order", range(6))
def test_channel_permutation(monkeypatch, order):
    spans, counts = _script(monkeypatch, [NO, NO, NO, NO, EARLY, ON], [order])
    out = augment.photometric_distortion(PIXEL)[0, 0].tolist()
    assert out == [PIXEL[0, 0, c] for c in augment.CHANNEL_ORDERS[order]] and counts == [6]
    assert sorted(out) == [50, 100, 200] and len(spans) == 6


@pytest.mark.parametrize("position", [EARLY, LATE])
def test_photometric_order(monkeypatch, position):
    """Brightness, contrast if early, saturation, hue, contrast if late, permutation; whole numbers between them."""
    image = np.array([[[240, 180, 30], [20, 90, 160]], [[255, 255, 255], [3, 2, 1]]], dtype=np.uint8)
    _script(monkeypatch, [ON, 1.1, ON, 1.4, ON, 0.6, ON, 0.03, position, ON], [3])
    out = augment.photometric_distortion(image)
    expected = augment.adjust_brightness(image.astype(np.float32), 1.1)
    if position == EARLY:
        expected = augment.adjust_contrast(expected, 1.4)
    expected = augment.shift_hue(augment.adjust_saturation(expected, 0.6), 7)  # 0.03 * 255 = 7.65
    if position == LATE:
        expected = augment.adjust_contrast(expected, 1.4)
    assert np.array_equal(out, expected[..., [1, 2, 0]].astype(np.uint8))
    other = augment.adjust_brightness(image.astype(np.float32), 1.1)
    if position == LATE:
        other = augment.adjust_contrast(other, 1.4)
    other = augment.shift_hue(augment.adjust_saturation(other, 0.6), 7)
    if position == EARLY:
        other = augment.adjust_contrast(other, 1.4)
    assert not np.array_equal(other, expected)  # the position of the contrast matters for this image


def test_every_photometric_operation_ends_in_clamped_whole_numbers(monkeypatch):
    """Brightness lifts 240 to 270, which is 255 before the contrast sees it: mean grey 127.5 -> 128."""
    image = np.array([[[240, 240, 240], [0, 0, 0]]], dtype=np.uint8)
    _script(monkeypatch, [ON, 1.125, ON, 0.5, NO, NO, EARLY, NO])
    out = augment.photometric_distortion(image)
    assert out.tolist() == [[[192, 192, 192], [64, 64, 64]]]  # 191.5 and 64; unclamped it would be 203 and 68
    assert image.tolist() == [[[240, 240, 240], [0, 0, 0]]]  # the input is kept


def test_photometric_draws_are_independent_with_probability_one_half(monkeypatch):
    names = ("adjust_brightness", "adjust_contrast", "adjust_saturation", "shift_hue")
    calls: list[str] = []
    for name in names:
        original = getattr(augment, name)
        monkeypatch.setattr(augment, name, lambda *a, _f=original, _n=name: (calls.append(_n), _f(*a))[1])
    original_randint = augment.randint
    monkeypatch.setattr(augment, "randint", lambda count: (calls.append(f"order {count}"), original_randint(count))[1])
    torch.manual_seed(0)
    runs, seen, unchanged = 4000, [], 0
    for _ in range(runs):
        calls.clear()
        unchanged += np.array_equal(augment.photometric_distortion(PIXEL), PIXEL)
        seen.append(tuple(calls))
    for name in (*names, "order 6"):
        assert sum(name in run for run in seen) == pytest.approx(runs / 2, abs=130)  # standard deviation 32
    for first, second in itertools.combinations((*names, "order 6"), 2):
        assert sum(first in run and second in run for run in seen) == pytest.approx(runs / 4, abs=115)  # 27
    assert sum(len(run) == 0 for run in seen) == pytest.approx(runs / 32, abs=45)  # 11
    # With contrast, saturation and hue all applied, the contrast is first in one half and last in the other.
    three = [run[-3:] if run[-1] != "order 6" else run[-4:-1] for run in seen if set(names[1:]) <= set(run)]
    early = sum(run[0] == "adjust_contrast" for run in three)
    assert all(run[0] == "adjust_contrast" or run[2] == "adjust_contrast" for run in three)
    assert len(three) == pytest.approx(runs / 8, abs=85) and early == pytest.approx(len(three) / 2, abs=50)
    # Untouched: no operation and no permutation, or the identity among the six orders: 7 / 192 of the samples,
    # and a few more in which a factor is too close to 1 or the hue shift is cut to zero.
    assert 7 / 192 * runs - 40 <= unchanged <= 7 / 192 * runs + 75


# --- zoom-out -----------------------------------------------------------------------------------


def test_zoom_out_exact(monkeypatch):
    image = np.zeros((10, 21, 3), dtype=np.uint8)
    sample = Sample(image, torch.tensor([[1.0, 2, 11, 9]]), torch.tensor([4]))
    # r = 1.5: canvas 15 x 31.5 -> 31; left 10 * 0.35 -> 3, top 5 * 0.5 -> 2.
    spans, counts = _script(monkeypatch, [1.5, 0.35, 0.5])
    out = augment.zoom_out(sample, 2.0)
    assert out.image.shape == (15, 31, 3) and spans == [(1.0, 2.0), UNIT, UNIT] and counts == []
    inside = (out.image == 0).all(axis=-1)
    assert inside[2:12, 3:24].all() and inside.sum() == 210 and (out.image[~inside] == FILL_VALUE).all()
    assert FILL_VALUE == 114
    assert out.boxes.tolist() == [[4, 4, 14, 11]] and out.labels.tolist() == [4]
    assert sample.boxes.tolist() == [[1, 2, 11, 9]]


def test_zoom_out_rounds_the_canvas_and_the_offset_down(monkeypatch):
    sample = Sample(np.zeros((10, 10, 3), dtype=np.uint8), torch.tensor([[0.0, 0, 10, 10]]), torch.tensor([0]))
    _script(monkeypatch, [1.99, 0.99, 0.0])  # canvas 19.9 -> 19; left 9 * 0.99 = 8.91 -> 8
    out = augment.zoom_out(sample, 2.0)
    assert out.image.shape == (19, 19, 3) and out.boxes.tolist() == [[8, 0, 18, 10]]
    assert (out.image[:10, 8:18] == 0).all() and (out.image[10:] == FILL_VALUE).all()


def test_zoom_out_ratio_one_changes_nothing():
    sample = painted_sample(0)
    out = augment.zoom_out(sample, 1.0)
    assert np.array_equal(out.image, sample.image) and torch.equal(out.boxes, sample.boxes)


def test_zoom_out_range_and_boxes():
    ratios, lefts = [], []
    for seed in range(200):
        torch.manual_seed(seed)
        index = seed % 4
        out = augment.zoom_out(painted_sample(index), 4.0)
        h, w = LAYOUT[index][0]
        ratios.append(out.image.shape[0] / h)
        assert out.image.shape[1] / w == pytest.approx(ratios[-1], abs=0.01)  # one ratio for both sides
        assert_boxes_match_pixels(out.image, out.boxes, out.labels)
        image_columns = (out.image != FILL_VALUE).any(axis=(0, 2)).nonzero()[0]
        lefts.append(image_columns[0] / max(out.image.shape[1] - w, 1))
    assert min(ratios) < 1.1 and max(ratios) > 3.9 and max(ratios) <= 4.0
    assert np.mean(ratios) == pytest.approx(2.5, abs=0.25)  # standard deviation 0.06
    assert min(lefts) < 0.05 and max(lefts) > 0.95 and np.mean(lefts) == pytest.approx(0.5, abs=0.08)


# --- IoU crop -----------------------------------------------------------------------------------

FIRST = [0.5, 0.5, 0.0, 0.0]  # an attempt: relative width and height, then the position: 50 x 50 at the top left


def test_iou_crop_exact(monkeypatch):
    image = np.arange(100 * 100 * 3, dtype=np.uint32).reshape(100, 100, 3).astype(np.uint8)
    boxes = [[20, 20, 60, 60], [50, 50, 90, 90], [0, 0, 20, 20], [65, 30, 75, 40]]
    sample = Sample(image, torch.tensor(boxes, dtype=torch.float32), torch.arange(4))
    # Width 50.9 -> 50, height 40; left 50 * 0.21 = 10.5 -> 10, top 60 * 0.34 = 20.4 -> 20.
    spans, counts = _script(monkeypatch, [0.509, 0.4, 0.21, 0.34], [1])
    out = augment.iou_crop(sample)
    assert counts == [7] and spans == [(0.3, 1.0), (0.3, 1.0), UNIT, UNIT]
    assert np.array_equal(out.image, image[20:60, 10:60])
    # centres: (40, 40) inside; (70, 70) and (10, 10) outside; (70, 35) outside
    assert out.labels.tolist() == [0] and out.boxes.tolist() == [[10, 0, 50, 40]]


def test_centre_on_the_crop_border_is_outside(monkeypatch):
    sample = Sample(solid(0, (100, 100)), torch.tensor([[0.0, 0, 20, 60], [10, 0, 50, 60]]), torch.arange(2))
    _script(monkeypatch, [0.5, 0.5, 0.21, 0.0], [1])  # crop (10, 0, 60, 50): x = 10 is the first centre
    assert augment.iou_crop(sample).labels.tolist() == [1]
    for box in ([10.0, 10, 90, 50], [60.0, 10, 140, 30], [10, 50, 30, 150]):  # centres (50, 30), (100, 20), (20, 100)
        sample = Sample(solid(0, (100, 100)), torch.tensor([[0.0, 0, 50, 50], box]), torch.arange(2))
        _script(monkeypatch, FIRST, [0])
        assert augment.iou_crop(sample).labels.tolist() == [0]


@pytest.mark.parametrize(
    "choice, accepted", [(0, True), (1, True), (2, True), (3, False), (4, False), (5, False), (6, False)]
)
def test_iou_crop_measures_the_whole_boxes(monkeypatch, choice, accepted):
    """IoU 0.4 with the whole box; clipped to the crop the box would have IoU 0.5."""
    sample = Sample(solid(0, (100, 100)), torch.tensor([[25.0, 0, 62.5, 50]]), torch.tensor([0]))
    crop = torch.tensor([[0.0, 0, 50, 50]])
    iou = float(pairwise_iou(sample.boxes, crop))
    assert iou == pytest.approx(0.4, abs=1e-6)
    _script(monkeypatch, FIRST * 40, [choice, 6])
    out = augment.iou_crop(sample)
    assert (out is not sample) == accepted
    assert out.image.shape == ((50, 50, 3) if accepted else (100, 100, 3))
    if accepted:
        assert out.boxes.tolist() == [[25, 0, 50, 50]]


def test_iou_crop_needs_only_one_box_above_the_threshold(monkeypatch):
    """IoU 0.4 and 0.04 with the crop: the largest counts at threshold 0.3, and both boxes are kept."""
    boxes = torch.tensor([[25.0, 0, 62.5, 50], [10, 10, 20, 20]])
    for order in ([0, 1], [1, 0]):
        sample = Sample(solid(0, (100, 100)), boxes[order], torch.tensor(order))
        _script(monkeypatch, FIRST, [2])
        out = augment.iou_crop(sample)
        assert out.image.shape == (50, 50, 3) and out.labels.tolist() == order


def test_iou_crop_ignores_the_boxes_it_does_not_keep(monkeypatch):
    """The second box has IoU 0.5 with the crop, but its centre is outside: the kept one, with 0.04, decides."""
    boxes = torch.tensor([[10.0, 10, 20, 20], [0, 0, 50, 100]])
    sample = Sample(solid(0, (100, 100)), boxes, torch.arange(2))
    spans, counts = _script(monkeypatch, FIRST * 41, [1, 0])  # fails at 0.1 forty times, then passes at 0
    out = augment.iou_crop(sample)
    assert out.image.shape == (50, 50, 3) and out.labels.tolist() == [0]
    assert counts == [7, 7] and len(spans) == 41 * 4  # not accepted at the first attempt for the other box


def test_iou_crop_accepts_an_iou_equal_to_the_threshold(monkeypatch):
    sample = Sample(solid(0, (100, 100)), torch.tensor([[0.0, 0, 50, 25]]), torch.tensor([0]))
    assert float(pairwise_iou(sample.boxes, torch.tensor([[0.0, 0, 50, 50]]))) == 0.5 == augment.MIN_IOUS[3]
    _script(monkeypatch, FIRST, [3])
    assert augment.iou_crop(sample).image.shape == (50, 50, 3)


def test_threshold_zero_accepts_any_crop_with_a_box_centre(monkeypatch):
    sample = Sample(solid(0, (100, 100)), torch.tensor([[48.0, 48, 100, 100], [0, 0, 2, 90]]), torch.arange(2))
    _script(monkeypatch, FIRST, [0])  # the centre of the first is outside; the second has IoU 0.04
    out = augment.iou_crop(sample)
    assert out.image.shape == (50, 50, 3) and out.labels.tolist() == [1] and out.boxes.tolist() == [[0, 0, 2, 50]]


def test_iou_crop_without_boxes_or_with_threshold_one_returns_the_sample(monkeypatch):
    empty, sample = unlabelled(solid(0, (50, 50))), painted_sample(0)
    spans, counts = _script(monkeypatch, [], [0, 6])
    assert augment.iou_crop(empty) is empty
    assert augment.iou_crop(sample) is sample
    assert spans == [] and counts == [7, 7]  # no attempt is made


@pytest.mark.parametrize(
    "width, height, skipped", [(0.3, 0.6, False), (0.3, 0.61, True), (0.61, 0.3, True), (0.6, 0.3, False)]
)
def test_iou_crop_aspect_ratio(monkeypatch, width, height, skipped):
    sample = Sample(solid(0, (100, 100)), torch.tensor([[0.0, 0, 30, 30]]), torch.tensor([0]))
    spans, _ = _script(monkeypatch, [width, height, *([0.5, 0.5] if skipped else []), 0.0, 0.0], [1])
    assert augment.iou_crop(sample).image.shape[0] == (50 if skipped else round(100 * height))
    assert len(spans) == (6 if skipped else 4)  # a skipped attempt draws no position


def test_iou_crop_rounds_the_sides_down_and_skips_an_empty_crop(monkeypatch):
    sample = Sample(solid(0, (3, 3)), torch.tensor([[0.0, 0, 3, 3]]), torch.tensor([0]))
    # 0.9 x 0.9 -> 0 x 0: skipped without a position. Then 2.97 x 2.01 -> 2 x 2 at left 1 * 0.99 -> 0.
    spans, _ = _script(monkeypatch, [0.3, 0.3, 0.99, 0.67, 0.99, 0.0], [0])
    out = augment.iou_crop(sample)
    assert out.image.shape == (2, 2, 3) and out.boxes.tolist() == [[0, 0, 2, 2]]
    assert len(spans) == 2 + 4


def test_iou_crop_draws_a_new_threshold_after_forty_attempts(monkeypatch):
    sample = Sample(solid(0, (100, 100)), torch.tensor([[90.0, 90, 100, 100]]), torch.tensor([0]))
    spans, counts = _script(monkeypatch, FIRST * 120, [1, 0, 5, 6])  # no crop at the top left holds the centre
    assert augment.iou_crop(sample) is sample
    assert counts == [7] * 4 and len(spans) == 3 * 40 * 4

    sample = Sample(solid(0, (100, 100)), torch.tensor([[25.0, 0, 62.5, 50]]), torch.tensor([0]))  # IoU 0.4
    spans, counts = _script(monkeypatch, FIRST * 81, [5, 4, 2])
    assert augment.iou_crop(sample).image.shape == (50, 50, 3)
    assert counts == [7] * 3 and len(spans) == 81 * 4  # accepted by the first attempt of the third threshold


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
        assert 0.3 * full_h - 1 < h <= full_h and 0.3 * full_w - 1 < w <= full_w and 0.5 <= h / w <= 2
        assert len(out.labels) > 0 and (out.boxes >= 0).all() and (out.boxes <= torch.tensor([w, h, w, h])).all()
        assert_boxes_match_pixels(out.image, out.boxes, out.labels)
        seen |= set(out.labels.tolist())
    # One threshold in seven ends the step without a crop, also after rounds of failed attempts.
    assert seen == set(range(NUM_LABELS)) and 400 * 0.6 < cropped < 400 * 6 / 7 + 20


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


@pytest.mark.parametrize("case", ["all off", "crop skipped", "no crop drawn", "final phase", "flipped"])
def test_boxes_below_one_pixel_are_dropped_before_the_letterbox_too(monkeypatch, case):
    """The second box is half a pixel wide; the letterbox enlarges it to two pixels, which would pass afterwards."""
    cfg = {"photometric": False, "zoom_out": False, "iou_crop": case in ("crop skipped", "no crop drawn"),
           "iou_crop_prob": 0.0 if case == "crop skipped" else 1.0, "flip_prob": float(case == "flipped"),
           "final_epochs": 1}
    transform = _transform((64, 64), **cfg)
    transform.on_epoch_start(1 if case == "final phase" else 0, 2)
    assert transform.strong is (case != "final phase")
    if case == "no crop drawn":
        monkeypatch.setattr(augment, "randint", lambda count: count - 1)  # the threshold 1
    boxes = [(2, 2, 10, 10), (4, 4, 4.5, 12), (1, 1, 2, 2), (3, 6, 9, 6.9)]
    _, target = transform(solid(0, (16, 16)), make_target(boxes, [0, 1, 2, 3], (16, 16)))
    assert target["labels"].tolist() == [0, 2]
    expected = [[24, 8, 56, 40], [56, 4, 60, 8]] if case == "flipped" else [[8, 8, 40, 40], [4, 4, 8, 8]]
    assert target["boxes"].tolist() == expected


def test_box_cut_below_one_pixel_by_the_crop_is_dropped(monkeypatch):
    """Clipped to the crop the second box is 0.8 px wide; the letterbox would enlarge it to 3.2 px."""
    _script(monkeypatch, [0.0, *FIRST], [0])  # the crop runs: the top left quarter
    transform = _transform((200, 200), photometric=False, zoom_out=False, flip_prob=0.0)
    boxes = [(10, 10, 40, 40), (49.2, 20, 50.6, 30), (60, 60, 80, 80)]
    _, target = transform(solid(0, (100, 100)), make_target(boxes, [0, 1, 2], (100, 100)))
    assert target["labels"].tolist() == [0] and target["boxes"].tolist() == [[40, 40, 160, 160]]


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
    transform = _transform(final_epochs=2, iou_crop_prob=1.0)
    for epoch, expected in enumerate([list(STEPS)] * 4 + [[]] * 2):
        calls.clear()
        transform.on_epoch_start(epoch, 6)
        transform(*painted(1))
        assert calls == expected, epoch
    never = _transform(final_epochs=0)
    never.on_epoch_start(5, 6)
    assert never.strong
    default = _transform()  # the strong steps stop for the last three epochs
    phases = []
    for epoch in range(8):
        default.on_epoch_start(epoch, 8)
        phases.append(default.strong)
    assert phases == [True] * 5 + [False] * 3


@pytest.mark.parametrize("key, step", list(zip(("photometric", "zoom_out", "iou_crop"), STEPS)))
def test_each_step_has_its_switch(monkeypatch, key, step):
    calls = _record(monkeypatch)
    monkeypatch.setattr(augment, "STEP_PROB", 1.0)
    _transform(iou_crop_prob=1.0, **{key: False})(*painted(0))
    assert calls == [s for s in STEPS if s != step]


def test_zoom_out_probability(monkeypatch):
    calls = _record(monkeypatch)
    transform = _transform((32, 32), **{**OFF, "zoom_out": True})
    torch.manual_seed(0)
    for _ in range(400):
        transform(*painted(4))
    assert 160 <= len(calls) <= 240  # standard deviation 10


@pytest.mark.parametrize("prob, low, high", [(0.8, 290, 350), (0.0, 0, 0), (1.0, 400, 400), (0.25, 70, 130)])
def test_crop_probability(monkeypatch, prob, low, high):
    calls = _record(monkeypatch)
    transform = _transform((32, 32), **{**OFF, "iou_crop": True}, **({} if prob == 0.8 else {"iou_crop_prob": prob}))
    torch.manual_seed(0)
    for _ in range(400):
        transform(*painted(4))
    assert calls.count("iou_crop") == len(calls) and low <= len(calls) <= high  # standard deviation 8 at 0.8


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
    assert AUG_DEFAULTS == {"final_epochs": 3, "photometric": True, "zoom_out": True, "zoom_out_max": 4.0,
                            "iou_crop": True, "iou_crop_prob": 0.8, "flip_prob": 0.5}
    transform = _transform(hidden_dim=64)  # other keys are ignored
    assert transform.photometric and transform.zoom_out and transform.iou_crop
    assert (transform.zoom_out_max, transform.final_epochs, transform._flip.p) == (4.0, 3, 0.5)
    assert transform.iou_crop_prob == 0.8
    assert not hasattr(transform, "bind")  # needs no other samples


@pytest.mark.parametrize("key", list(AUG_DEFAULTS))
def test_transform_has_no_defaults_of_its_own(key):
    """A family passes every option, so that one family's defaults never reach another."""
    cfg = {k: v for k, v in AUG_DEFAULTS.items() if k != key}
    with pytest.raises(KeyError, match=key):
        Rtdetrv2TrainTransform(DataConfig(input_size=SIZE, **RAW), cfg)
    with pytest.raises(KeyError, match=key):
        validate_options(cfg)


@pytest.mark.parametrize("cfg", [
    {"photometric": 1}, {"zoom_out": "false"}, {"iou_crop": 0}, {"zoom_out_max": 0.99}, {"zoom_out_max": 0},
    {"zoom_out_max": "4"}, {"zoom_out_max": float("inf")}, {"zoom_out_max": True}, {"flip_prob": -0.1},
    {"flip_prob": True}, {"final_epochs": -1}, {"final_epochs": 1.5}, {"final_epochs": True},
    {"iou_crop_prob": -0.1}, {"iou_crop_prob": 1.1}, {"iou_crop_prob": True}, {"iou_crop_prob": "0.8"},
    {"iou_crop_prob": float("nan")},
], ids=str)
def test_invalid_options(cfg):
    validate_options(AUG_DEFAULTS)
    validate_options({**AUG_DEFAULTS, "iou_crop_prob": 0, "flip_prob": 1, "zoom_out_max": 1})  # whole numbers pass
    for check in (lambda c: validate_options({**AUG_DEFAULTS, **c}), lambda c: _transform(**c)):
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
