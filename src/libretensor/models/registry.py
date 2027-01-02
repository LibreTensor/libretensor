"""Registry of detector families.

A family lives in ``libretensor/models/<name>/`` and registers one builder::

    @register("myfamily")
    def build(model_cfg: dict, num_classes: int) -> Family: ...

``build("myfamily", ...)`` imports ``libretensor.models.myfamily`` on first use,
so the package's ``__init__`` must import the builder.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from torch import Tensor, nn


@dataclass
class Family:
    """The parts of a detector that training, evaluation and inference use.

    - ``model(images [B, 3, H, W]) -> raw``: family-specific raw outputs. The
      structure in ``eval()`` mode is what ``postprocess`` and the ONNX export
      consume; in ``train()`` mode a family may return additional entries for
      its criterion. With ``model_takes_targets`` the training loop calls
      ``model(images, targets)`` instead; evaluation, inference and export
      always call ``model(images)``.
    - ``criterion(raw, targets) -> dict[str, Tensor]``: the scalar ``"loss"`` to
      back-propagate plus named, detached components. ``targets`` is the list of
      the batch's target dicts on the model's device. The trainer calls the
      optional hooks ``on_epoch_start(epoch, total_epochs)`` and
      ``on_step(step, total_steps)`` when present.
    - ``postprocess(raw, score_thr, nms_iou, max_det) -> list[dict]``: per image
      ``{"boxes": [K, 4] xyxy in the input frame, "scores": [K], "labels": [K]
      int64}``, sorted by descending score, ``K <= max_det``.
    - ``train_transform``: factory ``(data_cfg: DataConfig) -> transform`` (see
      :mod:`libretensor.data.transforms`), or ``None`` for the default pipeline.
    - ``align_raw(reference, other) -> (aligned, moved)``: for raw outputs whose
      entries have no meaningful order. Both arguments are the flattened raw
      outputs of two runtimes for the same images. Returns ``other`` with its
      entries in the order of ``reference`` and the number of entries that
      changed place; it may permute entries but never change a value. The ONNX
      export calls it before comparing. ``None``: compare as they are.
    - ``train_batch_transform(images, targets) -> (images, targets)``: called by
      the trainer in the main process on every collated training batch, before
      anything else is done with it: normalised images ``[B, 3, H, W]`` and the
      targets with boxes in the input frame, on the CPU. It keeps the batch size,
      the image shape and every target entry but ``boxes`` and ``labels``, keeps
      the boxes valid, and returns a batch that it does not change as the same
      objects. Its random numbers come from the global ``torch`` generator only,
      and it draws none when it leaves the batch unchanged by configuration or
      phase. The optional hook ``on_epoch_start(epoch, total_epochs)`` is called
      like that of the train transform. Never called in evaluation, inference,
      export or the forward check. ``None``: no such step.
    """

    model: nn.Module
    criterion: nn.Module
    postprocess: Callable[..., list[dict[str, Any]]]
    train_transform: Callable[..., Any] | None = None
    model_takes_targets: bool = False
    align_raw: Callable[[list[Tensor], list[Tensor]], tuple[list[Tensor], int]] | None = None
    train_batch_transform: Callable[..., Any] | None = None


Builder = Callable[[dict[str, Any], int], Family]

_BUILDERS: dict[str, Builder] = {}


def register(name: str) -> Callable[[Builder], Builder]:
    """Register the decorated builder under ``name``."""

    def decorator(builder: Builder) -> Builder:
        if name in _BUILDERS and _BUILDERS[name] is not builder:
            raise ValueError(f"family {name!r} is already registered")
        _BUILDERS[name] = builder
        return builder

    return decorator


def build(name: str, model_cfg: dict[str, Any], num_classes: int) -> Family:
    """Build the family registered under ``name``."""
    if name not in _BUILDERS:
        try:
            importlib.import_module(f"libretensor.models.{name}")
        except ModuleNotFoundError as exc:
            if exc.name != f"libretensor.models.{name}":
                raise
    if name not in _BUILDERS:
        known = ", ".join(sorted(_BUILDERS)) or "none"
        raise KeyError(f"unknown model family {name!r} (registered: {known})")
    return _BUILDERS[name](dict(model_cfg), num_classes)
