"""RT-DETRv2 training augmentation: photometric distortion, zoom-out, IoU crop, flip, letterbox.

RGB ``uint8 [H, W, 3]`` and xyxy boxes in, normalised tensor of the configured
input size out. The papers (arXiv 2304.08069, 2407.17140) name the operations and
switch the first three off for the last epochs; they give no parameters. The
operations are those of SSD (arXiv 1512.02325). The image ends in the letterbox of
the evaluation, hence the model never sees a stretched image.

The transform has no defaults of its own: a family passes every option.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from torch import Tensor

from libretensor.boxes import clip_boxes, pairwise_iou, valid_box_mask
from libretensor.data.augment import LUMA, Sample, clip_target, grey_canvas, randint, uniform
from libretensor.data.transforms import Letterbox, RandomHorizontalFlip, Target, ToTensor
from libretensor.models import validate

AUG_DEFAULTS: dict[str, Any] = {
    "final_epochs": 3,
    "photometric": True,
    "zoom_out": True,
    "zoom_out_max": 4.0,
    "iou_crop": True,
    "iou_crop_prob": 0.8,
    "flip_prob": 0.5,
}

STEP_PROB = 0.5  # of each photometric step and of the zoom-out
BRIGHTNESS = (0.875, 1.125)  # factor
CONTRAST = (0.5, 1.5)
SATURATION = (0.5, 1.5)
HUE = (-0.05, 0.05)  # of a full turn, before it is cut to a whole number of steps
HUE_STEPS = 256  # a full turn
CHANNEL_ORDERS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
MIN_IOUS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)  # 1: no crop
CROP_ATTEMPTS = 40  # per threshold
CROP_SCALE = (0.3, 1.0)  # crop side relative to the image side
MAX_CROP_ASPECT = 2.0  # limit of height / width and of width / height
BLOCK_ROWS = 32  # rows per step of a colour operation: its temporary arrays stay in the cache of the processor


def _by_rows(operation: Callable[[np.ndarray], np.ndarray], image: np.ndarray) -> np.ndarray:
    """Apply an operation that treats every pixel on its own block by block; the result is that on the whole image."""
    out = np.empty_like(image)
    for top in range(0, image.shape[0], BLOCK_ROWS):
        out[top : top + BLOCK_ROWS] = operation(image[top : top + BLOCK_ROWS])
    return out


def _to_bytes(values: np.ndarray) -> np.ndarray:
    """Round halves up and clamp to 0 ... 255; stays float32."""
    return np.clip(np.floor(values + 0.5), 0.0, 255.0).astype(np.float32)


def _grey(image: np.ndarray) -> np.ndarray:
    """Greyscale image ``[H, W, 1]`` in whole numbers."""
    return np.floor(image @ LUMA + np.float32(0.5))[..., None]


def adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """Blend with black. Images are float32 ``[H, W, 3]`` holding whole numbers 0 ... 255, here and below."""
    return _by_rows(lambda rows: _to_bytes(rows * np.float32(factor)), image)


def adjust_contrast(image: np.ndarray, factor: float) -> np.ndarray:
    """Blend with the mean grey of the image, a whole number."""
    blocks = (image[top : top + BLOCK_ROWS] for top in range(0, image.shape[0], BLOCK_ROWS))
    total = sum(float(_grey(rows).sum(dtype=np.float64)) for rows in blocks)  # exact: a sum of whole numbers
    mean = np.float32(math.floor(total / (image.shape[0] * image.shape[1]) + 0.5))
    return _by_rows(lambda rows: _to_bytes(mean + np.float32(factor) * (rows - mean)), image)


def adjust_saturation(image: np.ndarray, factor: float) -> np.ndarray:
    """Blend with the greyscale image."""

    def blend(rows: np.ndarray) -> np.ndarray:
        grey = _grey(rows)
        return _to_bytes(grey + np.float32(factor) * (rows - grey))

    return _by_rows(blend, image)


def shift_hue(image: np.ndarray, steps: int) -> np.ndarray:
    """Turn the hue by ``steps / 256`` of a full turn in the hexcone model; saturation and value stay."""
    return _by_rows(lambda rows: _shift_hue(rows, steps), image)


def _shift_hue(image: np.ndarray, steps: int) -> np.ndarray:
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    value = image.max(axis=-1)
    chroma = value - image.min(axis=-1)
    safe = np.where(chroma > 0, chroma, np.float32(1.0))
    sector = np.where(
        value == red,
        ((green - blue) / safe) % 6.0,
        np.where(value == green, (blue - red) / safe + 2.0, (red - green) / safe + 4.0),
    )
    hue = np.where(chroma > 0, sector / 6.0, 0.0)  # fraction of a turn
    saturation = chroma / np.where(value > 0, value, np.float32(1.0))

    turned = ((hue + steps / HUE_STEPS) % 1.0) * 6.0
    sector = np.floor(turned)
    rest = turned - sector
    low = value * (1.0 - saturation)
    falling = value * (1.0 - saturation * rest)
    rising = value * (1.0 - saturation * (1.0 - rest))
    sector = sector.astype(np.int64) % 6
    per_sector = (  # red, green and blue in the six sectors
        (value, falling, low, low, rising, value),
        (rising, value, value, falling, low, low),
        (low, low, rising, value, value, falling),
    )
    channels = [np.choose(sector, order) for order in per_sector]
    return _to_bytes(np.stack(channels, axis=-1).astype(np.float32))


def photometric_distortion(image: np.ndarray) -> np.ndarray:
    """Brightness, contrast, saturation, hue and a permutation of the channels, each with probability 1/2.

    The contrast comes before the saturation or after the hue, with equal probability. Every
    operation ends in whole numbers 0 ... 255.
    """
    out = image.astype(np.float32)
    factors = {}
    for name, span in (("brightness", BRIGHTNESS), ("contrast", CONTRAST), ("saturation", SATURATION), ("hue", HUE)):
        if uniform(0.0, 1.0) < STEP_PROB:
            factors[name] = uniform(*span)
    contrast_first = uniform(0.0, 1.0) < 0.5
    permute = uniform(0.0, 1.0) < STEP_PROB

    if "brightness" in factors:
        out = adjust_brightness(out, factors["brightness"])
    if "contrast" in factors and contrast_first:
        out = adjust_contrast(out, factors["contrast"])
    if "saturation" in factors:
        out = adjust_saturation(out, factors["saturation"])
    if "hue" in factors:
        out = shift_hue(out, math.trunc(factors["hue"] * 255))
    if "contrast" in factors and not contrast_first:
        out = adjust_contrast(out, factors["contrast"])
    if permute:
        out = out[..., list(CHANNEL_ORDERS[randint(len(CHANNEL_ORDERS))])]
    return np.ascontiguousarray(out.astype(np.uint8))


def zoom_out(sample: Sample, max_ratio: float) -> Sample:
    """Place the image at a random position of a grey canvas up to ``max_ratio`` times as high and wide."""
    h, w = sample.image.shape[:2]
    ratio = uniform(1.0, max_ratio)
    canvas_h, canvas_w = math.floor(h * ratio), math.floor(w * ratio)
    left = math.floor((canvas_w - w) * uniform(0.0, 1.0))
    top = math.floor((canvas_h - h) * uniform(0.0, 1.0))
    canvas = grey_canvas((canvas_h, canvas_w))
    canvas[top : top + h, left : left + w] = sample.image
    return Sample(canvas, sample.boxes + sample.boxes.new_tensor([left, top, left, top]), sample.labels)


def iou_crop(sample: Sample) -> Sample:
    """Crop to a random rectangle that reaches a randomly drawn IoU with at least one box.

    Boxes whose centre lies outside the crop are dropped, the others clipped to it. When no
    attempt succeeds, a new threshold is drawn. The sample is returned unchanged when the
    threshold 1 is drawn or there is no box.
    """
    h, w = sample.image.shape[:2]
    centres = (sample.boxes[:, :2] + sample.boxes[:, 2:]) / 2
    while True:
        min_iou = MIN_IOUS[randint(len(MIN_IOUS))]
        if min_iou >= 1.0 or len(sample.boxes) == 0:
            return sample
        for _ in range(CROP_ATTEMPTS):
            crop_w, crop_h = math.floor(w * uniform(*CROP_SCALE)), math.floor(h * uniform(*CROP_SCALE))
            if crop_w == 0 or crop_h == 0 or crop_h > MAX_CROP_ASPECT * crop_w or crop_w > MAX_CROP_ASPECT * crop_h:
                continue
            left = math.floor((w - crop_w) * uniform(0.0, 1.0))
            top = math.floor((h - crop_h) * uniform(0.0, 1.0))
            crop = sample.boxes.new_tensor([left, top, left + crop_w, top + crop_h])
            kept = ((centres > crop[:2]) & (centres < crop[2:])).all(dim=1)
            # The IoU is that of the whole boxes, before they are clipped; the best box decides.
            if not kept.any() or pairwise_iou(sample.boxes[kept], crop[None]).max() < min_iou:
                continue
            boxes = clip_boxes(sample.boxes[kept] - crop[:2].repeat(2), (crop_h, crop_w))
            return Sample(sample.image[top : top + crop_h, left : left + crop_w], boxes, sample.labels[kept])


def drop_small_boxes(sample: Sample) -> Sample:
    """Remove the boxes less than 1 px wide or high."""
    keep = valid_box_mask(sample.boxes)
    return Sample(sample.image, sample.boxes[keep], sample.labels[keep])


def validate_options(cfg: dict[str, Any]) -> None:
    """Raise ``ValueError`` for an invalid augmentation option; every key of :data:`AUG_DEFAULTS` must be there."""
    for key in ("photometric", "zoom_out", "iou_crop"):
        validate.boolean(key, cfg[key])
    if validate.positive("zoom_out_max", cfg["zoom_out_max"]) < 1:
        raise ValueError(f"zoom_out_max must be at least 1, got {cfg['zoom_out_max']!r}")
    validate.probability("iou_crop_prob", cfg["iou_crop_prob"])
    validate.probability("flip_prob", cfg["flip_prob"])
    validate.integer("final_epochs", cfg["final_epochs"], minimum=0)


class Rtdetrv2TrainTransform:
    """Two-phase training pipeline.

    - strong phase: photometric distortion -> zoom-out -> IoU crop -> flip -> letterbox;
    - final phase, the last ``final_epochs`` epochs: flip -> letterbox.

    Boxes less than 1 px wide or high are removed before the flip and after the letterbox, in
    both phases. ``cfg`` must hold every key of :data:`AUG_DEFAULTS`; other keys are not read.
    """

    def __init__(self, data_cfg: Any, cfg: dict[str, Any]) -> None:
        validate_options(cfg)
        self.input_size: tuple[int, int] = data_cfg.input_size
        self.photometric: bool = cfg["photometric"]
        self.zoom_out: bool = cfg["zoom_out"]
        self.zoom_out_max: float = cfg["zoom_out_max"]
        self.iou_crop: bool = cfg["iou_crop"]
        self.iou_crop_prob: float = cfg["iou_crop_prob"]
        self.final_epochs: int = cfg["final_epochs"]
        self.strong = True
        self._warned = False
        self._flip = RandomHorizontalFlip(cfg["flip_prob"])
        self._letterbox = Letterbox(self.input_size)
        self._to_tensor = ToTensor(data_cfg.mean, data_cfg.std)

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        self.strong = epoch < total_epochs - self.final_epochs
        anything_lost = self.photometric or self.zoom_out or self.iou_crop
        if total_epochs <= self.final_epochs and anything_lost and not self._warned:
            self._warned = True
            warnings.warn(
                f"final_epochs = {self.final_epochs} covers all {total_epochs} epochs: "
                "photometric distortion, zoom-out and IoU crop will never run",
                stacklevel=2,
            )

    def _strong_sample(self, sample: Sample) -> Sample:
        if self.photometric:
            sample = sample._replace(image=photometric_distortion(sample.image))
        if self.zoom_out and uniform(0.0, 1.0) < STEP_PROB:
            sample = zoom_out(sample, self.zoom_out_max)
        if self.iou_crop and uniform(0.0, 1.0) < self.iou_crop_prob:
            sample = iou_crop(sample)
        return sample

    def __call__(self, image: np.ndarray, target: Target) -> tuple[Tensor, Target]:
        sample = Sample(image, target["boxes"], target["labels"])
        if self.strong:
            sample = self._strong_sample(sample)
        sample = drop_small_boxes(sample)
        image, target = self._flip(sample.image, {**target, "boxes": sample.boxes, "labels": sample.labels})
        image, target = self._letterbox(image, target)
        # No scale and pad describes a flipped or cropped image: neutral values.
        target = {**target, "scale": 1.0, "pad": (0.0, 0.0)}
        return self._to_tensor(image, clip_target(target, self.input_size))
