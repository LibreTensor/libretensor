"""YOLOX training augmentation: mosaic, mixup, colour jitter, flip.

RGB ``uint8 [H, W, 3]`` and xyxy boxes in, normalised tensor of the configured
input size out. The paper (arXiv 2107.08430) gives the mosaic scale ranges and the
length of the final phase; it does not give the crop limits or the mixup and
colour ranges.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from torch import Tensor

from libretensor.data.augment import (
    Sample,
    clip_target,
    color_jitter,
    fit_scale,
    grey_canvas,
    mosaic,
    paste,
    randint,
    resize,
    uniform,
)
from libretensor.data.transforms import Letterbox, RandomHorizontalFlip, Target, ToTensor
from libretensor.models import validate

# YOLOX-S values
AUG_DEFAULTS: dict[str, Any] = {
    "mosaic": True,
    "mosaic_scale": (0.5, 1.5),
    "mixup": False,
    "color_jitter": True,
    "flip_prob": 0.5,
    "final_epochs": 15,
}

MIXUP_SCALE = (0.5, 1.5)


def mixup(sample: Sample, other: Sample, flip: RandomHorizontalFlip) -> Sample:
    """Average ``sample`` with a randomly scaled and flipped ``other``; boxes of ``sample`` come first."""
    size = sample.image.shape[:2]
    resized = resize(other, uniform(*MIXUP_SCALE) * fit_scale(other.image, size))
    canvas = grey_canvas(size)
    boxes, labels = paste(canvas, resized, 0, 0, (0, 0, size[1], size[0]))
    canvas, flipped = flip(canvas, {"boxes": boxes, "labels": labels})
    blended = np.rint(0.5 * sample.image.astype(np.float32) + 0.5 * canvas.astype(np.float32)).astype(np.uint8)
    return Sample(
        blended, torch.cat((sample.boxes, flipped["boxes"])), torch.cat((sample.labels, flipped["labels"]))
    )


def validate_options(cfg: dict[str, Any]) -> None:
    """Raise ``ValueError`` for an invalid augmentation option; missing ones take their default."""
    options = {**AUG_DEFAULTS, **cfg}
    for key in ("mosaic", "mixup", "color_jitter"):
        validate.boolean(key, options[key])
    validate.scale_range("mosaic_scale", options["mosaic_scale"])
    validate.probability("flip_prob", options["flip_prob"])
    validate.integer("final_epochs", options["final_epochs"], minimum=0)


class YoloxTrainTransform:
    """Two-phase training pipeline; only the :data:`AUG_DEFAULTS` keys of ``cfg`` are read.

    - strong phase: mosaic (letterbox when ``mosaic`` is off) -> mixup -> colour jitter -> flip;
    - final phase, the last ``final_epochs`` epochs: letterbox -> colour jitter -> flip.

    Mosaic and mixup draw other samples from the dataset given to ``bind``.
    """

    def __init__(self, data_cfg: Any, cfg: dict[str, Any]) -> None:
        validate_options(cfg)
        options = {**AUG_DEFAULTS, **cfg}
        self.input_size: tuple[int, int] = data_cfg.input_size
        self.mosaic: bool = options["mosaic"]
        self.mosaic_scale = tuple(options["mosaic_scale"])
        self.mixup: bool = options["mixup"]
        self.color_jitter: bool = options["color_jitter"]
        self.final_epochs: int = options["final_epochs"]
        self.strong = True
        self.dataset: Any = None
        self._warned = False
        self._letterbox = Letterbox(self.input_size)
        self._flip = RandomHorizontalFlip(options["flip_prob"])
        self._to_tensor = ToTensor(data_cfg.mean, data_cfg.std)

    def bind(self, dataset: Any) -> None:
        self.dataset = dataset

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        self.strong = epoch < total_epochs - self.final_epochs
        if total_epochs <= self.final_epochs and (self.mosaic or self.mixup) and not self._warned:
            self._warned = True
            warnings.warn(
                f"final_epochs = {self.final_epochs} covers all {total_epochs} epochs: "
                "mosaic and mixup will never run",
                stacklevel=2,
            )

    def _draw(self) -> Sample:
        if self.dataset is None:
            raise RuntimeError("mosaic and mixup need other samples: call bind(dataset) first")
        image, target = self.dataset.load_raw(randint(len(self.dataset)))
        return Sample(image, target["boxes"], target["labels"])

    def _mosaic_samples(self, sample: Sample) -> Iterator[Sample]:
        yield sample
        for _ in range(3):
            yield self._draw()

    def __call__(self, image: np.ndarray, target: Target) -> tuple[Tensor, Target]:
        if self.strong and self.mosaic:
            samples = self._mosaic_samples(Sample(image, target["boxes"], target["labels"]))
            sample = mosaic(samples, self.input_size, self.mosaic_scale)
            # No single scale and pad describes four images: neutral values.
            target = {**target, "scale": 1.0, "pad": (0.0, 0.0)}
        else:
            image, target = self._letterbox(image, target)
            sample = Sample(image, target["boxes"], target["labels"])
        if self.strong and self.mixup:
            sample = mixup(sample, self._draw(), self._flip)
        image = sample.image
        if self.color_jitter:
            image = np.rint(color_jitter(image)).astype(np.uint8)
        image, target = self._flip(image, {**target, "boxes": sample.boxes, "labels": sample.labels})
        return self._to_tensor(image, clip_target(target, self.input_size))
