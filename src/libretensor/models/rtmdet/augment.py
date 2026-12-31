"""RTMDet training augmentation: cached mosaic and mixup, then large scale jittering.

RGB ``uint8 [H, W, 3]`` and xyxy boxes in, normalised tensor of the configured
input size out. The two phases, the caches and the scale ranges follow the paper
(arXiv 2212.07784); it does not give the crop limits or the colour ranges.
"""

from __future__ import annotations

import warnings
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

# RTMDet-Tiny values
AUG_DEFAULTS: dict[str, Any] = {
    "mosaic": True,
    "mosaic_scale": (0.5, 2.0),
    "mosaic_cache_len": 10,
    "mixup": True,
    "mixup_prob": 1.0,
    "mixup_cache_len": 10,
    "cache_pop": "fifo",
    "color_jitter": True,
    "flip_prob": 0.5,
    "lsj_scale": (0.1, 2.0),
    "final_epochs": 20,
}


def mixup(sample: Sample, other: Sample) -> Sample:
    """Average two canvases of equal size (halves round up); boxes of ``sample`` come first."""
    blended = ((sample.image.astype(np.uint16) + other.image + 1) // 2).astype(np.uint8)
    return Sample(blended, torch.cat((sample.boxes, other.boxes)), torch.cat((sample.labels, other.labels)))


def large_scale_jitter(sample: Sample, size: tuple[int, int], scale_range: tuple[float, float]) -> Sample:
    """Resize by a random factor relative to the letterbox fit, then crop randomly or pad to ``size``."""
    out_h, out_w = size
    resized = resize(sample, uniform(*scale_range) * fit_scale(sample.image, size))
    h, w = resized.image.shape[:2]
    left = randint(max(w - out_w, 0) + 1)
    top = randint(max(h - out_h, 0) + 1)
    canvas = grey_canvas(size)
    region = (0, 0, min(w - left, out_w), min(h - top, out_h))
    boxes, labels = paste(canvas, resized, -left, -top, region)
    return Sample(canvas, boxes, labels)


class SampleCache:
    """Bounded list of samples.

    When ``append`` exceeds ``max_len`` one entry is removed: the oldest
    (``pop="fifo"``) or a random one other than the entry just appended
    (``pop="random"``).
    """

    def __init__(self, max_len: int, pop: str) -> None:
        self.max_len = max_len
        self.pop = pop
        self.items: list[Sample] = []

    def __len__(self) -> int:
        return len(self.items)

    def append(self, sample: Sample) -> None:
        self.items.append(sample)
        if len(self.items) > self.max_len:
            del self.items[0 if self.pop == "fifo" else randint(len(self.items) - 1)]

    def draw(self) -> Sample:
        """Uniformly random entry; it stays in the cache."""
        return self.items[randint(len(self.items))]

    def clear(self) -> None:
        self.items.clear()


def validate_options(cfg: dict[str, Any]) -> None:
    """Raise ``ValueError`` for an invalid augmentation option; missing ones take their default."""
    options = {**AUG_DEFAULTS, **cfg}
    for key in ("mosaic", "mixup", "color_jitter"):
        validate.boolean(key, options[key])
    for key in ("mosaic_scale", "lsj_scale"):
        validate.scale_range(key, options[key])
    for key in ("mosaic_cache_len", "mixup_cache_len"):
        validate.integer(key, options[key], minimum=1)
    for key in ("mixup_prob", "flip_prob"):
        validate.probability(key, options[key])
    validate.integer("final_epochs", options["final_epochs"], minimum=0)
    validate.choice("cache_pop", options["cache_pop"], ("fifo", "random"))
    if options["mixup"] and not options["mosaic"]:
        raise ValueError("mixup must be false when mosaic is false (it mixes cached mosaics; its default is true)")


class RtmdetTrainTransform:
    """Two-phase training pipeline; only the :data:`AUG_DEFAULTS` keys of ``cfg`` are read.

    - strong phase: cached mosaic (letterbox when ``mosaic`` is off) -> cached mixup -> colour jitter -> flip;
    - final phase, the last ``final_epochs`` epochs: large scale jittering -> flip.

    The other images of mosaic and mixup come from caches of recently seen
    samples, not from the dataset. Each data-loader worker has its own caches,
    empty at the start of every epoch; without workers they persist across epochs.
    """

    def __init__(self, data_cfg: Any, cfg: dict[str, Any]) -> None:
        validate_options(cfg)
        options = {**AUG_DEFAULTS, **cfg}
        self.input_size: tuple[int, int] = data_cfg.input_size
        self.mosaic: bool = options["mosaic"]
        self.mosaic_scale = tuple(options["mosaic_scale"])
        self.mixup: bool = options["mixup"]
        self.mixup_prob: float = options["mixup_prob"]
        self.color_jitter: bool = options["color_jitter"]
        self.lsj_scale = tuple(options["lsj_scale"])
        self.final_epochs: int = options["final_epochs"]
        self.strong = True
        self.mosaic_cache = SampleCache(options["mosaic_cache_len"], options["cache_pop"])  # raw samples
        self.mixup_cache = SampleCache(options["mixup_cache_len"], options["cache_pop"])  # mosaic outputs
        self._warned = False
        self._letterbox = Letterbox(self.input_size)
        self._flip = RandomHorizontalFlip(options["flip_prob"])
        self._to_tensor = ToTensor(data_cfg.mean, data_cfg.std)

    def _clear_caches(self) -> None:
        self.mosaic_cache.clear()
        self.mixup_cache.clear()

    def bind(self, dataset: Any) -> None:
        """Forget the samples of a previous dataset."""
        self._clear_caches()

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        self.strong = epoch < total_epochs - self.final_epochs
        if total_epochs <= self.final_epochs and (self.mosaic or self.mixup) and not self._warned:
            self._warned = True
            warnings.warn(
                f"final_epochs = {self.final_epochs} covers all {total_epochs} epochs: "
                "mosaic and mixup will never run",
                stacklevel=2,
            )
        if not self.strong:
            self._clear_caches()

    def _cached_mosaic(self, sample: Sample) -> Sample:
        self.mosaic_cache.append(sample)
        others = [self.mosaic_cache.draw() for _ in range(3)]
        return mosaic([sample, *others], self.input_size, self.mosaic_scale)

    def _cached_mixup(self, sample: Sample) -> Sample:
        mix = len(self.mixup_cache) > 0 and uniform(0.0, 1.0) < self.mixup_prob
        mixed = mixup(sample, self.mixup_cache.draw()) if mix else sample
        self.mixup_cache.append(sample)  # the unmixed canvas
        return mixed

    def _strong_sample(self, image: np.ndarray, target: Target) -> Sample:
        if self.mosaic:
            sample = self._cached_mosaic(Sample(image, target["boxes"], target["labels"]))
        else:
            image, target = self._letterbox(image, target)
            sample = Sample(image, target["boxes"], target["labels"])
        if self.mixup:
            sample = self._cached_mixup(sample)
        if self.color_jitter:
            sample = sample._replace(image=np.floor(color_jitter(sample.image) + 0.5).astype(np.uint8))
        return sample

    def __call__(self, image: np.ndarray, target: Target) -> tuple[Tensor, Target]:
        if self.strong:
            sample = self._strong_sample(image, target)
        else:
            sample = Sample(image, target["boxes"], target["labels"])
            sample = large_scale_jitter(sample, self.input_size, self.lsj_scale)
        # No single scale and pad describes a mosaic or a crop: neutral values.
        target = {**target, "boxes": sample.boxes, "labels": sample.labels, "scale": 1.0, "pad": (0.0, 0.0)}
        image, target = self._flip(sample.image, target)
        return self._to_tensor(image, clip_target(target, self.input_size))
