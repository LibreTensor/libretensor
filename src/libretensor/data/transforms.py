"""Joint image/target transforms.

A transform is a callable ``(image, target) -> (image, target)``. ``image`` is an
RGB ``uint8`` array ``[H, W, 3]`` until :class:`ToTensor` turns it into a
normalised ``float32`` tensor ``[3, H, W]``. ``target`` is the dict returned by
:meth:`CocoDetection.load_raw <libretensor.data.coco.CocoDetection.load_raw>`,
with ``boxes`` (xyxy) in the frame of the image. Inputs are never modified in
place. Randomness comes from the global ``torch`` RNG, which ``DataLoader`` seeds
per worker. A complete pipeline ends with a tensor of the configured input size.

``scale`` and ``pad = (left, top)`` map from the original image: ``x_input =
x_orig * scale + left``. Only :class:`Letterbox` maintains them; they are
meaningless after a geometric augmentation.

Optional hooks:

- ``bind(dataset)`` is called once with the dataset. Multi-image augmentations
  keep the reference to fetch further samples with ``dataset.load_raw(i)``.
- ``on_epoch_start(epoch, total_epochs)`` (0-based) is called by the trainer
  before it starts the workers of that epoch, so they see the updated state.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from libretensor.boxes import clip_boxes, valid_box_mask

Target = dict[str, Any]
Transform = Callable[[Any, Target], tuple[Any, Target]]

FILL_VALUE = 114  # grey canvas value (out of 255)


class Compose:
    """Apply transforms in order; forwards the ``bind`` and ``on_epoch_start`` hooks."""

    def __init__(self, transforms: Sequence[Transform]) -> None:
        self.transforms = list(transforms)

    def __call__(self, image: Any, target: Target) -> tuple[Any, Target]:
        for transform in self.transforms:
            image, target = transform(image, target)
        return image, target

    def bind(self, dataset: Any) -> None:
        for transform in self.transforms:
            if hasattr(transform, "bind"):
                transform.bind(dataset)

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        for transform in self.transforms:
            if hasattr(transform, "on_epoch_start"):
                transform.on_epoch_start(epoch, total_epochs)


def round_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def letterbox_params(image_size: tuple[int, int], input_size: tuple[int, int]) -> tuple[float, int, int]:
    """Scale and resized size ``(r, new_h, new_w)`` that fit an image of ``(h, w)`` into ``(H_in, W_in)``."""
    h, w = image_size
    in_h, in_w = input_size
    r = min(in_h / h, in_w / w)
    new_h = min(max(round_half_up(h * r), 1), in_h)
    new_w = min(max(round_half_up(w * r), 1), in_w)
    return r, new_h, new_w


def letterbox_image(image: np.ndarray, input_size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Resize ``uint8 [h, w, 3]`` to fit the top-left corner of a grey ``[H_in, W_in, 3]`` canvas.

    The aspect ratio is kept. Returns ``(canvas, scale)``.
    """
    r, new_h, new_w = letterbox_params(image.shape[:2], input_size)
    if (new_h, new_w) != image.shape[:2]:
        image = np.asarray(Image.fromarray(image).resize((new_w, new_h), Image.Resampling.BILINEAR))
    canvas = np.full((*input_size, 3), FILL_VALUE, dtype=np.uint8)
    canvas[:new_h, :new_w] = image
    return canvas, r


def to_original_frame(boxes: Tensor, scale: float, pad: tuple[float, float], orig_size: tuple[int, int]) -> Tensor:
    """Input-frame xyxy boxes ``[N, 4]`` -> original frame, clipped to ``orig_size = (h, w)``."""
    offset = boxes.new_tensor([pad[0], pad[1], pad[0], pad[1]])
    return clip_boxes((boxes - offset) / scale, orig_size)


def detections_to_original_frame(
    detections: dict[str, Tensor], target: Target
) -> tuple[list[list[float]], list[float], list[int]]:
    """One image's postprocess output -> ``(boxes, scores, labels)`` lists, boxes xyxy in the original image.

    Boxes are clipped to the image. Those then less than 1 px wide or high, e.g.
    because they lie in the letterbox padding, are dropped; the order is kept.
    """
    boxes = to_original_frame(detections["boxes"].float(), target["scale"], target["pad"], target["orig_size"])
    # The slack keeps boxes of exactly 1 px in spite of float32 rounding.
    keep = valid_box_mask(boxes, min_size=1.0 - 1e-3)
    return (
        boxes[keep].cpu().tolist(),
        detections["scores"][keep].float().cpu().tolist(),
        detections["labels"][keep].cpu().tolist(),
    )


class Letterbox:
    """Letterbox to ``input_size = (H_in, W_in)`` and move the boxes along.

    Composes with an earlier ``scale`` and ``pad``. Boxes are not filtered.
    """

    def __init__(self, input_size: tuple[int, int]) -> None:
        self.input_size = (int(input_size[0]), int(input_size[1]))

    def __call__(self, image: np.ndarray, target: Target) -> tuple[np.ndarray, Target]:
        image, r = letterbox_image(image, self.input_size)
        target = dict(target)
        target["boxes"] = target["boxes"] * r
        target["scale"] = float(target.get("scale", 1.0)) * r
        left, top = target.get("pad", (0.0, 0.0))
        target["pad"] = (float(left) * r, float(top) * r)
        return image, target


class RandomHorizontalFlip:
    """Mirror image and boxes left-right with probability ``p``."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, image: np.ndarray, target: Target) -> tuple[np.ndarray, Target]:
        if float(torch.rand(())) >= self.p:
            return image, target
        width = image.shape[1]
        image = np.ascontiguousarray(image[:, ::-1])
        boxes = target["boxes"]
        target = dict(target)
        target["boxes"] = torch.stack((width - boxes[:, 2], boxes[:, 1], width - boxes[:, 0], boxes[:, 3]), dim=1)
        return image, target


class ColorJitter:
    """Random brightness, contrast and saturation; each factor is uniform in ``[1 - a, 1 + a]``."""

    def __init__(self, brightness: float = 0.2, contrast: float = 0.2, saturation: float = 0.3) -> None:
        self.amounts = (brightness, contrast, saturation)

    def __call__(self, image: np.ndarray, target: Target) -> tuple[np.ndarray, Target]:
        factors = [1.0 + a * (2.0 * float(torch.rand(())) - 1.0) for a in self.amounts]
        out = image.astype(np.float32) * factors[0]
        out = (out - out.mean()) * factors[1] + out.mean()
        grey = out.mean(axis=2, keepdims=True)
        out = (out - grey) * factors[2] + grey
        return np.clip(out, 0, 255).astype(np.uint8), target


class ToTensor:
    """``uint8 [H, W, 3]`` -> ``float32 [3, H, W]`` in ``[0, 1]``, then ``(x - mean) / std`` per channel."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        self.mean = torch.tensor(list(mean), dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(list(std), dtype=torch.float32).view(3, 1, 1)

    def __call__(self, image: np.ndarray, target: Target) -> tuple[Tensor, Target]:
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).to(torch.float32) / 255.0
        return (tensor - self.mean) / self.std, target


def default_eval_transform(data_cfg: Any) -> Compose:
    """Preprocessing for evaluation and inference: letterbox and normalisation."""
    return Compose([Letterbox(data_cfg.input_size), ToTensor(data_cfg.mean, data_cfg.std)])


def default_train_transform(data_cfg: Any) -> Compose:
    """Training pipeline for families without their own: flip, colour jitter, letterbox, normalisation."""
    return Compose(
        [
            RandomHorizontalFlip(0.5),
            ColorJitter(),
            Letterbox(data_cfg.input_size),
            ToTensor(data_cfg.mean, data_cfg.std),
        ]
    )
