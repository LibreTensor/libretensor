"""Mosaic, resizing, cropping and colour jitter."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from helpers import (
    LAYOUT,
    NUM_LABELS,
    assert_boxes_match_pixels,
    painted_sample,
    solid,
    unlabelled,
)
from libretensor.data import augment
from libretensor.data.augment import Sample
from libretensor.data.transforms import FILL_VALUE

SIZE = (128, 160)


def test_mosaic_boxes_follow_pixels():
    seen: set[int] = set()
    for seed in range(60):
        torch.manual_seed(seed)
        order = torch.randperm(len(LAYOUT))[:4].tolist()  # four different images
        out = augment.mosaic([painted_sample(i) for i in order], SIZE, (0.5, 2.0))
        assert out.image.shape == (*SIZE, 3) and out.image.dtype == np.uint8
        assert_boxes_match_pixels(out.image, out.boxes, out.labels)
        seen |= set(out.labels.tolist())
    assert seen == set(range(NUM_LABELS))


def test_mosaic_exact_layout(monkeypatch):
    """Split point in the middle, gain 1, images already of canvas size: all numbers are known."""
    monkeypatch.setattr(augment, "uniform", lambda low, high: (low + high) / 2)
    # Each box is given relative to the image corner that touches the split point.
    boxes = [(80, 80, 100, 90), (0, 80, 20, 100), (70, 0, 100, 10), (10, 20, 30, 40)]
    samples = [Sample(solid(10 * (k + 1), (100, 100)), torch.tensor([box], dtype=torch.float32), torch.tensor([k]))
               for k, box in enumerate(boxes)]
    out = augment.mosaic(samples, (100, 100), (0.5, 1.5))
    for k, (row, col) in enumerate([(slice(0, 50), slice(0, 50)), (slice(0, 50), slice(50, 100)),
                                    (slice(50, 100), slice(0, 50)), (slice(50, 100), slice(50, 100))]):
        assert (out.image[row, col] == 10 * (k + 1)).all()
    assert out.labels.tolist() == [0, 1, 2, 3]
    assert out.boxes.tolist() == [[30, 30, 50, 40], [50, 30, 70, 50], [20, 50, 50, 60], [60, 70, 80, 90]]


def test_mosaic_leaves_uncovered_canvas_grey(monkeypatch):
    monkeypatch.setattr(augment, "uniform", lambda low, high: low)  # split at 1/4, smallest gain
    canvas = augment.mosaic([painted_sample(0)] * 4, SIZE, (0.1, 0.1)).image
    assert (canvas[-1, -1] == FILL_VALUE).all() and (canvas[0, 0] == FILL_VALUE).all()


def test_mosaic_split_point_distribution():
    """100 x 300 canvas: xc uniform in 75..225, yc in 25..75, independent of each other."""
    size = (100, 300)
    samples = [unlabelled(solid(10 * (k + 1), size)) for k in range(4)]
    splits = []
    for seed in range(600):
        torch.manual_seed(seed)
        canvas = augment.mosaic(samples, size, (2.0, 2.0)).image[..., 0]  # gain 2 fills every quadrant
        xc, yc = int((canvas[0] == 10).sum()), int((canvas[:, 0] == 10).sum())
        assert (canvas[:yc, :xc] == 10).all() and (canvas[:yc, xc:] == 20).all()
        assert (canvas[yc:, :xc] == 30).all() and (canvas[yc:, xc:] == 40).all()
        splits.append((xc, yc))
    x, y = np.array(splits).T
    for values, low, high in ((x, 75, 225), (y, 25, 75)):
        width = high - low
        assert low <= values.min() <= low + 0.04 * width and high - 0.04 * width <= values.max() <= high
        counts = np.histogram(values, bins=3, range=(low, high))[0]
        assert (np.abs(counts - 200) < 60).all()  # standard deviation 11.5, plus whole-pixel bin edges
    assert abs(np.corrcoef(x, y)[0, 1]) < 0.2  # standard deviation 0.04


def test_mosaic_split_point_rounds_halves_up(monkeypatch):
    monkeypatch.setattr(augment, "uniform", lambda low, high: (low + high) / 2)
    size = (97, 101)  # centre (48.5, 50.5) -> (49, 51)
    canvas = augment.mosaic([unlabelled(solid(10 * (k + 1), size)) for k in range(4)], size, (2.0, 2.0)).image[..., 0]
    assert (canvas[:, 0] == 10).sum() == 49 and (canvas[0] == 10).sum() == 51


def test_mosaic_images_share_one_gain():
    """All four images fit the canvas at the same size, so one gain g gives four squares of side round(100 g)."""
    samples = [unlabelled(solid(10 * (k + 1), (side, side))) for k, side in enumerate((100, 200, 50, 100))]
    sides = []
    for seed in range(100):
        torch.manual_seed(seed)
        canvas = augment.mosaic(samples, (100, 100), (0.1, 0.25)).image[..., 0]  # at most 25 px: never cropped
        areas = [int((canvas == 10 * (k + 1)).sum()) for k in range(4)]
        assert len(set(areas)) == 1, areas
        sides.append(math.isqrt(areas[0]))
        assert sides[-1] ** 2 == areas[0]
    assert min(sides) in (10, 11) and max(sides) in (24, 25)


def test_boxes_with_too_little_left_after_cropping_are_dropped():
    boxes = torch.tensor([
        [90.0, 10.0, 130.0, 50.0],  # 25 % visible: kept, clipped
        [95.0, 10.0, 135.0, 50.0],  # 12.5 % visible: dropped
        [98.5, 10.0, 101.0, 50.0],  # 60 % visible but only 1.5 px wide: dropped
        [120.0, 0.0, 140.0, 20.0],  # outside: dropped
        [10.0, 10.0, 12.0, 12.0],   # exactly 2 px: kept
    ])
    sample = Sample(np.zeros((100, 140, 3), dtype=np.uint8), boxes, torch.arange(5))
    kept, labels = augment.paste(solid(0, (100, 140)), sample, 0, 0, (0, 0, 100, 100))
    assert labels.tolist() == [0, 4]
    assert kept.tolist() == [[90, 10, 100, 50], [10, 10, 12, 12]]


def test_paste_draws_inside_the_region_only():
    canvas = augment.grey_canvas((4, 6))
    augment.paste(canvas, unlabelled(solid(7, (3, 4))), -1, 2, (0, 0, 2, 4))
    expected = np.full((4, 6), FILL_VALUE)
    expected[2:4, 0:2] = 7
    assert (canvas == expected[..., None]).all()


def _columns(values, height: int) -> np.ndarray:
    return np.broadcast_to(np.array(values, dtype=np.uint8)[None, :, None], (height, len(values), 3)).copy()


def test_resizing_is_pillow_bilinear():
    # Enlarging 2 -> 4 samples at -0.25, 0.25, 0.75, 1.25: linear in between, the edge value outside.
    resized = augment.resize(unlabelled(_columns([0, 200], 1)), 2.0)
    assert resized.image[..., 0].tolist() == [[0, 50, 150, 200]] * 2
    # Halving uses a triangle over four source pixels, weights 1/8, 3/8, 3/8, 1/8. With every fourth
    # column at 200 the results alternate between 3/8 and 1/8 of it.
    stripes = _columns([200, 0, 0, 0] * 10, 40)
    inner = augment.resize(unlabelled(stripes), 0.5).image[2:18, 2:18, 0]
    assert (inner == [75, 25] * 8).all()
    # the mosaic resizes in the same way: no source value 200 is left, only weighted means
    torch.manual_seed(0)
    canvas = augment.mosaic([unlabelled(stripes)] * 4, (40, 40), (0.5, 0.5)).image[..., 0]
    assert {25, 75} <= set(np.unique(canvas[20])) and 200 not in canvas


@pytest.mark.parametrize("factor, side", [(0.254, 25), (0.257, 26), (0.125, 13), (0.001, 1)])
def test_resized_sides_round_half_up(factor, side):
    size = (100, 100)
    sample = Sample(solid(0, size), torch.tensor([[0.0, 0, 100, 40]]), torch.tensor([3]))
    resized = augment.resize(sample, factor)
    assert resized.image.shape == (side, side, 3)
    torch.testing.assert_close(resized.boxes, torch.tensor([[0.0, 0, 100, 40]]) * factor)
    torch.manual_seed(0)
    canvas = augment.mosaic([unlabelled(solid(k + 1, size)) for k in range(4)], size, (factor, factor)).image[..., 0]
    assert (canvas != FILL_VALUE).any(axis=0).sum() == 2 * side and (canvas != FILL_VALUE).any(axis=1).sum() == 2 * side


def test_color_jitter_formula(monkeypatch):
    image = np.random.default_rng(0).integers(0, 256, size=(20, 30, 3), dtype=np.uint8)
    monkeypatch.setattr(augment, "uniform", lambda low, high: 1.0)
    assert np.array_equal(augment.color_jitter(image), image)
    monkeypatch.setattr(augment, "uniform", lambda low, high: high)
    x = image.astype(np.float64) * 1.3
    x = x.mean() + (x - x.mean()) * 1.3
    grey = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
    expected = np.clip(grey + (x - grey) * 1.5, 0, 255)
    result = augment.color_jitter(image)
    assert result.dtype == np.float32 and np.abs(result - expected).max() <= 1e-2


def test_color_jitter_ranges():
    """Recover the three factors from two grey pixels and a coloured one; the image mean is 100."""
    image = np.array([[[60] * 3, [140] * 3, [145, 100, 55]]], dtype=np.uint8)
    torch.manual_seed(0)
    factors = []
    for _ in range(1000):
        (dark, _, _), (bright, _, _), (red, _, blue) = np.rint(augment.color_jitter(image))[0].astype(float)
        both = (bright - dark) / 80            # brightness * contrast; saturation does not touch grey
        brightness = (dark + 40 * both) / 100  # dark = brightness * (100 + (60 - 100) * contrast)
        factors.append((brightness, both / brightness, (red - blue) / 90 / both))
    factors = np.array(factors)
    # the tolerances are the largest errors that rounding the output pixels can cause
    for values, low, high, tolerance in zip(factors.T, (0.7, 0.7, 0.5), (1.3, 1.3, 1.5), (0.015, 0.04, 0.07)):
        assert low - tolerance <= values.min() <= low + 0.02 + tolerance
        assert high - 0.02 - tolerance <= values.max() <= high + tolerance
        assert values.mean() == pytest.approx(1.0, abs=0.04)
    correlation = np.corrcoef(factors.T) - np.eye(3)
    assert np.abs(correlation).max() < 0.15  # drawn independently; standard deviation 0.03


def test_clip_target_drops_boxes_below_one_pixel():
    boxes = [[-5.0, -5, 10, 10], [99.5, 10, 130, 20], [20, 20, 21, 21], [30, 30, 30.5, 40]]
    target = {"boxes": torch.tensor(boxes), "labels": torch.arange(4), "image_id": 7}
    out = augment.clip_target(target, (50, 100))
    assert out["boxes"].tolist() == [[0, 0, 10, 10], [20, 20, 21, 21]]
    assert out["labels"].tolist() == [0, 2] and out["image_id"] == 7
    assert target["boxes"].tolist() == boxes
