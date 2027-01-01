"""RT-DETRv2 training augmentation: photometric distortion, zoom-out, IoU crop, flip, letterbox.

RGB ``uint8 [H, W, 3]`` and xyxy boxes in, normalised tensor of the configured
input size out. The papers (arXiv 2304.08069, 2407.17140) name the operations and
switch the first three off for the last two epochs; they give no parameters, so all
ranges and probabilities are design choices. The image ends in the letterbox of the
evaluation, hence the model never sees a stretched image.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from torch import Tensor

from libretensor.boxes import clip_boxes, pairwise_iou
from libretensor.data.augment import LUMA, Sample, clip_target, grey_canvas, randint, uniform
from libretensor.data.transforms import Letterbox, RandomHorizontalFlip, Target, ToTensor, round_half_up
from libretensor.models import validate

AUG_DEFAULTS: dict[str, Any] = {
    "final_epochs": 2,
    "photometric": True,
    "zoom_out": True,
    "zoom_out_max": 4.0,
    "iou_crop": True,
    "flip_prob": 0.5,
}

STEP_PROB = 0.5  # of each photometric step and of the zoom-out
BRIGHTNESS = (-32.0, 32.0)  # added, on the 0 ... 255 scale
CONTRAST = (0.5, 1.5)
SATURATION = (0.5, 1.5)
MIN_IOUS = (None, 0.1, 0.3, 0.5, 0.7, 0.9)  # None: no crop
CROP_ATTEMPTS = 40
CROP_SCALE = (0.3, 1.0)  # crop side relative to the image side
MAX_CROP_ASPECT = 2.0  # limit of height / width and of width / height


def photometric_distortion(image: np.ndarray) -> np.ndarray:
    """Random brightness, contrast and saturation, each with probability 1/2; rounds once at the end."""
    out = image.astype(np.float32)
    if uniform(0.0, 1.0) < STEP_PROB:
        out = out + uniform(*BRIGHTNESS)
    if uniform(0.0, 1.0) < STEP_PROB:
        out = out * uniform(*CONTRAST)
    if uniform(0.0, 1.0) < STEP_PROB:
        grey = (out @ LUMA)[..., None]
        out = grey + (out - grey) * uniform(*SATURATION)
    return np.floor(np.clip(out, 0.0, 255.0) + 0.5).astype(np.uint8)


def zoom_out(sample: Sample, max_ratio: float) -> Sample:
    """Place the image at a random position of a grey canvas up to ``max_ratio`` times as high and wide."""
    h, w = sample.image.shape[:2]
    ratio = uniform(1.0, max_ratio)
    canvas_h, canvas_w = round_half_up(h * ratio), round_half_up(w * ratio)
    left, top = randint(canvas_w - w + 1), randint(canvas_h - h + 1)
    canvas = grey_canvas((canvas_h, canvas_w))
    canvas[top : top + h, left : left + w] = sample.image
    return Sample(canvas, sample.boxes + sample.boxes.new_tensor([left, top, left, top]), sample.labels)


def iou_crop(sample: Sample) -> Sample:
    """Crop to a random rectangle that reaches a randomly drawn IoU with at least one box.

    Boxes whose centre lies outside the crop are dropped, the others clipped to it. The
    sample is returned unchanged when no crop is drawn or no attempt succeeds.
    """
    min_iou = MIN_IOUS[randint(len(MIN_IOUS))]
    if min_iou is None or len(sample.boxes) == 0:
        return sample
    h, w = sample.image.shape[:2]
    centres = (sample.boxes[:, :2] + sample.boxes[:, 2:]) / 2
    for _ in range(CROP_ATTEMPTS):
        crop_w, crop_h = round_half_up(w * uniform(*CROP_SCALE)), round_half_up(h * uniform(*CROP_SCALE))
        if crop_h > MAX_CROP_ASPECT * crop_w or crop_w > MAX_CROP_ASPECT * crop_h:
            continue
        left, top = randint(w - crop_w + 1), randint(h - crop_h + 1)
        crop = sample.boxes.new_tensor([left, top, left + crop_w, top + crop_h])
        kept = ((centres > crop[:2]) & (centres < crop[2:])).all(dim=1)
        # The IoU is that of the whole boxes, before they are clipped.
        if not kept.any() or pairwise_iou(sample.boxes[kept], crop[None]).max() < min_iou:
            continue
        boxes = clip_boxes(sample.boxes[kept] - crop[:2].repeat(2), (crop_h, crop_w))
        return Sample(sample.image[top : top + crop_h, left : left + crop_w], boxes, sample.labels[kept])
    return sample


def validate_options(cfg: dict[str, Any]) -> None:
    """Raise ``ValueError`` for an invalid augmentation option; missing ones take their default."""
    options = {**AUG_DEFAULTS, **cfg}
    for key in ("photometric", "zoom_out", "iou_crop"):
        validate.boolean(key, options[key])
    if validate.positive("zoom_out_max", options["zoom_out_max"]) < 1:
        raise ValueError(f"zoom_out_max must be at least 1, got {options['zoom_out_max']!r}")
    validate.probability("flip_prob", options["flip_prob"])
    validate.integer("final_epochs", options["final_epochs"], minimum=0)


class Rtdetrv2TrainTransform:
    """Two-phase training pipeline; only the :data:`AUG_DEFAULTS` keys of ``cfg`` are read.

    - strong phase: photometric distortion -> zoom-out -> IoU crop -> flip -> letterbox;
    - final phase, the last ``final_epochs`` epochs: flip -> letterbox.
    """

    def __init__(self, data_cfg: Any, cfg: dict[str, Any]) -> None:
        validate_options(cfg)
        options = {**AUG_DEFAULTS, **cfg}
        self.input_size: tuple[int, int] = data_cfg.input_size
        self.photometric: bool = options["photometric"]
        self.zoom_out: bool = options["zoom_out"]
        self.zoom_out_max: float = options["zoom_out_max"]
        self.iou_crop: bool = options["iou_crop"]
        self.final_epochs: int = options["final_epochs"]
        self.strong = True
        self._warned = False
        self._flip = RandomHorizontalFlip(options["flip_prob"])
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
        if self.iou_crop:
            sample = iou_crop(sample)
        return sample

    def __call__(self, image: np.ndarray, target: Target) -> tuple[Tensor, Target]:
        sample = Sample(image, target["boxes"], target["labels"])
        if self.strong:
            sample = self._strong_sample(sample)
        image, target = self._flip(sample.image, {**target, "boxes": sample.boxes, "labels": sample.labels})
        image, target = self._letterbox(image, target)
        # No scale and pad describes a flipped or cropped image: neutral values.
        target = {**target, "scale": 1.0, "pad": (0.0, 0.0)}
        return self._to_tensor(image, clip_target(target, self.input_size))
