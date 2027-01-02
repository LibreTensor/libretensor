"""DEIM training augmentation (arXiv 2412.04234): more objects per image through mosaic and mixup.

The paper names the two augmentations, their probabilities and a schedule of four phases over the
epochs; it gives no geometry. The mosaic here puts four images, each with its shorter side at 320
pixels, into the quadrants of a black canvas and maps the canvas by a random rotation, scaling and
translation. The mixup blends every image of a batch with its neighbour. Sizes, ranges and the
rounding rules are not from the paper.

Phases, by epoch: flip and letterbox only; then mosaic per image and mixup per batch on top of the
pipeline of D-FINE; then that pipeline alone; then its final epochs. The image always ends in the
letterbox of the evaluation.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from libretensor.data.augment import randint, uniform
from libretensor.data.transforms import Target, round_half_up
from libretensor.models.dfine.augment import train_transform

AUG_DEFAULTS: dict[str, Any] = {
    "mosaic_prob": 0.5,
    "mixup_prob": 0.5,
    "aug_warmup_epochs": 4,
    "dense_stop_epoch": 64,
}

TILE_SIDE = 320  # shorter side of every image of a mosaic
MOSAIC_FILL = 0  # black: unused parts of the canvas and what the map does not cover
WARP_BLOCK_ROWS = 32  # rows mapped at a time: the coordinates of a block stay in the cache of the processor
MAX_ANGLE = 10.0  # degrees, both directions
MAX_SHIFT = 0.1  # of the canvas width and height, both directions
SCALE_RANGE = (0.5, 1.5)
MIXUP_RATIO = (0.45, 0.55)  # share of an image in its mixture
MIXUP_DECIMALS = 6

WARMUP, DENSE, ORDINARY, CLOSED = "warmup", "dense", "ordinary", "closed"
RawSample = tuple[np.ndarray, Target]  # RGB uint8 [h, w, 3] and its target, boxes xyxy in pixels of that image


class Affine(NamedTuple):
    """Rotation, scaling and translation of a mosaic canvas about its centre."""

    angle: float  # degrees; a positive angle turns the x axis towards the y axis
    shift: tuple[float, float]  # (x, y) in pixels; applied as whole pixels
    scale: float


def phase_of(epoch: int, total_epochs: int, warmup_epochs: int, dense_stop_epoch: int, final_epochs: int) -> str:
    """Phase of a 0-based epoch; the final epochs win over the warm-up, the warm-up over the dense phase."""
    if epoch >= total_epochs - final_epochs:
        return CLOSED
    if epoch < warmup_epochs:
        return WARMUP
    if epoch < dense_stop_epoch:
        return DENSE
    return ORDINARY


class PhaseSchedule:
    """The phase of the current epoch, ``None`` until the first epoch starts; reads the three phase keys of ``cfg``."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.warmup_epochs: int = cfg["aug_warmup_epochs"]
        self.dense_stop_epoch: int = cfg["dense_stop_epoch"]
        self.final_epochs: int = cfg["final_epochs"]
        self.phase: str | None = None
        self._warned = False

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        self.phase = phase_of(epoch, total_epochs, self.warmup_epochs, self.dense_stop_epoch, self.final_epochs)
        first_final = total_epochs - self.final_epochs
        if self._warned:
            return
        if first_final <= 0:
            message = f"final_epochs = {self.final_epochs} covers all {total_epochs} epochs: every epoch is a final one"
        elif self.dense_stop_epoch > first_final:
            message = (
                f"with {total_epochs} epochs the run ends or its final phase starts at epoch {first_final}, before "
                f"dense_stop_epoch = {self.dense_stop_epoch}: the dense phase is cut short or never runs"
            )
        else:
            return
        self._warned = True
        warnings.warn(message, stacklevel=3)


def draw_affine(canvas_size: tuple[int, int]) -> Affine:
    """Random map for a canvas of ``(height, width)``: angle, shift in x, shift in y, scale, drawn in this order."""
    height, width = canvas_size
    angle = uniform(-MAX_ANGLE, MAX_ANGLE)
    shift_x = uniform(-MAX_SHIFT * width, MAX_SHIFT * width)
    shift_y = uniform(-MAX_SHIFT * height, MAX_SHIFT * height)
    return Affine(angle, (shift_x, shift_y), uniform(*SCALE_RANGE))


def _map_terms(affine: Affine, canvas_size: tuple[int, int]) -> tuple[float, float, float, float, float, float]:
    """Cosine and sine of the angle, the centre and the shift in whole pixels."""
    height, width = canvas_size
    angle = math.radians(affine.angle)
    shift_x, shift_y = (float(round_half_up(value)) for value in affine.shift)
    return math.cos(angle), math.sin(angle), width / 2, height / 2, shift_x, shift_y


def tile(image: np.ndarray, boxes: Tensor) -> tuple[np.ndarray, Tensor]:
    """Resize so that the shorter side is :data:`TILE_SIDE`; the longer side is cut to whole pixels.

    Bilinear on the 8-bit image, anti-aliased when it shrinks. The boxes ``[N, 4]`` follow with the
    two ratios of new to old size and come back as float64.
    """
    height, width = image.shape[:2]
    if height <= width:
        new_height, new_width = TILE_SIDE, TILE_SIDE * width // height
    else:
        new_height, new_width = TILE_SIDE * height // width, TILE_SIDE
    if (new_height, new_width) != (height, width):
        image = np.asarray(Image.fromarray(image).resize((new_width, new_height), Image.Resampling.BILINEAR))
    ratios = torch.tensor([new_width / width, new_height / height], dtype=torch.float64).repeat(2)
    return image, boxes.double() * ratios


def compose(samples: Sequence[RawSample]) -> tuple[np.ndarray, Tensor, Tensor]:
    """Four images as tiles in the quadrants of a black canvas -> ``(canvas, boxes float64 [N, 4], labels [N])``.

    The canvas is twice as wide and high as the widest and the highest tile. Every tile lies with
    its top-left corner at that of its quadrant: top-left, top-right, bottom-left, bottom-right.
    No box is clipped or removed.
    """
    if len(samples) != 4:
        raise ValueError(f"a mosaic takes four images, got {len(samples)}")
    tiles = [tile(image, target["boxes"]) for image, target in samples]
    quad_h = max(image.shape[0] for image, _ in tiles)
    quad_w = max(image.shape[1] for image, _ in tiles)
    canvas = np.full((2 * quad_h, 2 * quad_w, 3), MOSAIC_FILL, dtype=np.uint8)
    boxes = []
    for index, (image, tile_boxes) in enumerate(tiles):
        left, top = quad_w * (index % 2), quad_h * (index // 2)
        canvas[top : top + image.shape[0], left : left + image.shape[1]] = image
        boxes.append(tile_boxes + tile_boxes.new_tensor([left, top, left, top]))
    return canvas, torch.cat(boxes), torch.cat([target["labels"] for _, target in samples])


def warp_image(canvas: np.ndarray, affine: Affine, block_rows: int = WARP_BLOCK_ROWS) -> np.ndarray:
    """Map the canvas about its centre; same size, nearest neighbour, black where the map does not reach.

    An output pixel takes the value of the canvas pixel that contains the point its centre comes from.
    The rows are mapped ``block_rows`` at a time; the result does not depend on that number.
    """
    if block_rows < 1:
        raise ValueError(f"block_rows must be at least 1, got {block_rows}")
    height, width = canvas.shape[:2]
    cos, sin, centre_x, centre_y, shift_x, shift_y = _map_terms(affine, (height, width))
    x = np.arange(width, dtype=np.float64) + 0.5 - centre_x - shift_x
    cos_x, sin_x = cos * x, sin * x
    out = np.full_like(canvas, MOSAIC_FILL)
    for top in range(0, height, block_rows):
        rows = np.arange(top, min(top + block_rows, height), dtype=np.float64)
        y = (rows + 0.5 - centre_y - shift_y)[:, None]
        source_x = np.floor(centre_x + (cos_x + sin * y) / affine.scale)
        source_y = np.floor(centre_y + (cos * y - sin_x) / affine.scale)
        inside = (source_x >= 0) & (source_x < width) & (source_y >= 0) & (source_y < height)
        block = out[top : top + block_rows]  # a view: the pixels are written in place
        block[inside] = canvas[source_y[inside].astype(np.int64), source_x[inside].astype(np.int64)]
    return out


def warp_boxes(boxes: Tensor, affine: Affine, canvas_size: tuple[int, int]) -> Tensor:
    """Hull of the four mapped corners of every xyxy box ``[N, 4]``, clipped to the canvas; float64.

    A box that leaves the canvas entirely becomes one without width or height on its border.
    """
    height, width = canvas_size
    cos, sin, centre_x, centre_y, shift_x, shift_y = _map_terms(affine, canvas_size)
    boxes = boxes.double()
    x = boxes[:, [0, 2, 0, 2]] - centre_x  # the corners: top-left, top-right, bottom-left, bottom-right
    y = boxes[:, [1, 1, 3, 3]] - centre_y
    mapped_x = centre_x + affine.scale * (cos * x - sin * y) + shift_x
    mapped_y = centre_y + affine.scale * (sin * x + cos * y) + shift_y
    hull = torch.stack(
        (mapped_x.amin(dim=1), mapped_y.amin(dim=1), mapped_x.amax(dim=1), mapped_y.amax(dim=1)), dim=1
    )
    return torch.minimum(hull.clamp(min=0), hull.new_tensor([width, height, width, height]))


def mosaic(samples: Sequence[RawSample], affine: Affine | None = None) -> RawSample:
    """Mosaic of four raw samples, mapped by ``affine`` or by a random map -> a raw sample.

    The boxes of all four are kept, in the order of the samples, also those that the map leaves
    without width or height. The other entries of the target are those of the first sample.
    """
    canvas, boxes, labels = compose(samples)
    size = canvas.shape[:2]
    if affine is None:
        affine = draw_affine(size)
    boxes = warp_boxes(boxes, affine, size).float()
    return warp_image(canvas, affine), {**samples[0][1], "boxes": boxes, "labels": labels}


class DeimTrainTransform:
    """Four-phase training pipeline around the transform of D-FINE.

    - warm-up, the first ``aug_warmup_epochs`` epochs: flip -> letterbox;
    - dense phase, until epoch ``dense_stop_epoch``: with probability ``mosaic_prob`` a mosaic of the
      image and three others of the dataset -> photometric distortion -> flip -> letterbox,
      otherwise the strong pipeline of D-FINE;
    - then the strong pipeline of D-FINE, and in the last ``final_epochs`` epochs its final one.

    Before the first epoch starts it is flip -> letterbox. The mosaic needs ``bind``.
    ``cfg`` holds the keys of :data:`AUG_DEFAULTS` and the augmentation keys of D-FINE.
    """

    def __init__(self, data_cfg: Any, cfg: dict[str, Any]) -> None:
        light = {"zoom_out": False, "iou_crop": False, "final_epochs": 0}
        self.ordinary = train_transform(data_cfg, cfg)
        self.plain = train_transform(data_cfg, {**cfg, **light, "photometric": False})
        self.tail = train_transform(data_cfg, {**cfg, **light})  # what follows a mosaic
        self.mosaic_prob: float = cfg["mosaic_prob"]
        self.schedule = PhaseSchedule(cfg)
        self.dataset: Any = None

    @property
    def phase(self) -> str | None:
        return self.schedule.phase

    def bind(self, dataset: Any) -> None:
        self.dataset = dataset

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        self.schedule.on_epoch_start(epoch, total_epochs)
        self.ordinary.on_epoch_start(epoch, total_epochs)

    def mosaic(
        self, image: np.ndarray, target: Target, indices: Sequence[int] | None = None, affine: Affine | None = None
    ) -> RawSample:
        """Mosaic of the sample and three others of the dataset; ``indices`` and ``affine`` replace the draws."""
        if self.dataset is None:
            raise RuntimeError("the mosaic reads other images of the dataset: call bind(dataset) first")
        if indices is None:
            indices = [randint(len(self.dataset)) for _ in range(3)]
        return mosaic([(image, target), *(self.dataset.load_raw(index) for index in indices)], affine)

    def __call__(self, image: np.ndarray, target: Target) -> tuple[Tensor, Target]:
        phase = self.schedule.phase
        if phase is None or phase == WARMUP:
            return self.plain(image, target)
        if phase == DENSE and self.mosaic_prob > 0 and float(torch.rand(())) < self.mosaic_prob:
            return self.tail(*self.mosaic(image, target))
        return self.ordinary(image, target)


def mixup_ratio(draw: float) -> float:
    """Share of an image in its mixture for a uniform ``draw`` from [0, 1), rounded to six decimals."""
    low, high = MIXUP_RATIO
    return round(low + (high - low) * draw, MIXUP_DECIMALS)


def mixup(images: Tensor, targets: Sequence[Target], ratio: float) -> tuple[Tensor, list[Target]]:
    """Blend image ``i`` with image ``i - 1`` of the batch (the first with the last) at ``ratio`` to ``1 - ratio``.

    Every image gets the boxes and labels of both, its own first, all of them as full targets.
    """
    mixed = torch.lerp(images.roll(1, dims=0), images, ratio)
    merged = [
        {
            **target,
            "boxes": torch.cat((target["boxes"], targets[index - 1]["boxes"])),
            "labels": torch.cat((target["labels"], targets[index - 1]["labels"])),
        }
        for index, target in enumerate(targets)
    ]
    return mixed, merged


class DeimBatchMixup:
    """Mixup of a collated training batch with probability ``mixup_prob``, in the dense phase only.

    One decision and one ratio per batch. A batch that stays as it is comes back as the same
    objects. Outside the dense phase, with probability 0 and for a batch of one image nothing is
    drawn; otherwise one number per batch, and a second one for a batch that is mixed.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.mixup_prob: float = cfg["mixup_prob"]
        self.schedule = PhaseSchedule(cfg)

    @property
    def phase(self) -> str | None:
        return self.schedule.phase

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        self.schedule.on_epoch_start(epoch, total_epochs)

    def __call__(self, images: Tensor, targets: list[Target]) -> tuple[Tensor, list[Target]]:
        if self.schedule.phase != DENSE or self.mixup_prob == 0 or images.shape[0] < 2:
            return images, targets
        if float(torch.rand(())) >= self.mixup_prob:
            return images, targets
        return mixup(images, targets, mixup_ratio(float(torch.rand(()))))
