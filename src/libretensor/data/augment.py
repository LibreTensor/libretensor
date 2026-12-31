"""Building blocks of the training augmentations: mosaic, resizing, cropping, colour.

They work on an RGB ``uint8 [H, W, 3]`` image with xyxy pixel boxes. All
randomness comes from the global ``torch`` RNG.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from libretensor.boxes import box_area, clip_boxes, valid_box_mask
from libretensor.data.transforms import FILL_VALUE, Target, round_half_up

Region = tuple[int, int, int, int]  # x1, y1, x2, y2 in canvas pixels

MIN_CROPPED_SIZE = 2.0  # a cropped box must keep at least this width and height (px) ...
MIN_VISIBLE_FRACTION = 0.2  # ... and this fraction of its area
BRIGHTNESS = (0.7, 1.3)
CONTRAST = (0.7, 1.3)
SATURATION = (0.5, 1.5)
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


class Sample(NamedTuple):
    """An image with its boxes, in the frame of that image. Never modified once created."""

    image: np.ndarray  # uint8 [h, w, 3]
    boxes: Tensor  # float32 [N, 4] xyxy
    labels: Tensor  # int64 [N]


def uniform(low: float, high: float) -> float:
    return low + (high - low) * float(torch.rand(()))


def randint(count: int) -> int:
    """Uniform integer in ``[0, count)``."""
    return int(torch.randint(count, ()))


def grey_canvas(size: tuple[int, int]) -> np.ndarray:
    return np.full((*size, 3), FILL_VALUE, dtype=np.uint8)


def fit_scale(image: np.ndarray, size: tuple[int, int]) -> float:
    """Largest factor at which ``image`` fits into ``size = (H, W)``."""
    return min(size[0] / image.shape[0], size[1] / image.shape[1])


def resize(sample: Sample, factor: float) -> Sample:
    """Bilinear resize, anti-aliased when shrinking; every side stays at least 1 px long."""
    image = sample.image
    h, w = image.shape[:2]
    new_h, new_w = max(round_half_up(h * factor), 1), max(round_half_up(w * factor), 1)
    if (new_h, new_w) != (h, w):
        image = np.asarray(Image.fromarray(image).resize((new_w, new_h), Image.Resampling.BILINEAR))
    return Sample(image, sample.boxes * factor, sample.labels)


def paste(canvas: np.ndarray, sample: Sample, left: int, top: int, region: Region) -> tuple[Tensor, Tensor]:
    """Draw ``sample`` with its top-left corner at ``(left, top)``, cropped to ``region``.

    Returns the moved and cropped boxes with their labels, without those of
    which too little remains.
    """
    image, boxes, labels = sample
    x1, y1 = max(left, region[0]), max(top, region[1])
    x2, y2 = min(left + image.shape[1], region[2]), min(top + image.shape[0], region[3])
    if x1 < x2 and y1 < y2:
        canvas[y1:y2, x1:x2] = image[y1 - top : y2 - top, x1 - left : x2 - left]

    moved = boxes + boxes.new_tensor([left, top, left, top])
    low = boxes.new_tensor([region[0], region[1], region[0], region[1]])
    high = boxes.new_tensor([region[2], region[3], region[2], region[3]])
    cropped = torch.minimum(torch.maximum(moved, low), high)
    keep = valid_box_mask(cropped, MIN_CROPPED_SIZE) & (box_area(cropped) >= MIN_VISIBLE_FRACTION * box_area(moved))
    return cropped[keep], labels[keep]


def mosaic(samples: Iterable[Sample], size: tuple[int, int], scale_range: tuple[float, float]) -> Sample:
    """Combine four samples (top-left, top-right, bottom-left, bottom-right) around a random split point.

    ``samples`` is consumed after the split point and the common gain are drawn.
    """
    out_h, out_w = size
    xc = round_half_up(uniform(0.25 * out_w, 0.75 * out_w))
    yc = round_half_up(uniform(0.25 * out_h, 0.75 * out_h))
    gain = uniform(*scale_range)

    canvas = grey_canvas(size)
    pasted = []
    for k, sample in enumerate(samples):
        is_right, is_bottom = k % 2 == 1, k >= 2
        region = (
            xc if is_right else 0,
            yc if is_bottom else 0,
            out_w if is_right else xc,
            out_h if is_bottom else yc,
        )
        resized = resize(sample, gain * fit_scale(sample.image, size))
        # The image corner facing the split point lies exactly on it.
        left = xc if is_right else xc - resized.image.shape[1]
        top = yc if is_bottom else yc - resized.image.shape[0]
        pasted.append(paste(canvas, resized, left, top, region))
    boxes, labels = zip(*pasted)
    return Sample(canvas, torch.cat(boxes), torch.cat(labels))


def color_jitter(image: np.ndarray) -> np.ndarray:
    """Random brightness, contrast and saturation, in this order.

    Returns ``float32`` values, clamped to ``[0, 255]`` once at the end and not rounded.
    """
    out = image.astype(np.float32) * uniform(*BRIGHTNESS)
    mean = float(out.mean())
    out = mean + (out - mean) * uniform(*CONTRAST)
    grey = (out @ LUMA)[..., None]
    out = grey + (out - grey) * uniform(*SATURATION)
    return np.clip(out, 0.0, 255.0)


def clip_target(target: Target, size: tuple[int, int]) -> Target:
    """Clip the boxes to an image of ``size = (H, W)`` and drop those less than 1 px wide or high."""
    boxes = clip_boxes(target["boxes"], size)
    keep = valid_box_mask(boxes)
    return {**target, "boxes": boxes[keep], "labels": target["labels"][keep]}
