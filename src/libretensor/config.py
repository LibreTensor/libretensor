"""Run configuration: frozen dataclasses, TOML loading and dumping.

Unknown tables or keys are errors, except in the free-form ``[model.params]``.
Relative paths are relative to the current working directory.
"""

from __future__ import annotations

import dataclasses
import json
import math
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataConfig:
    train_ann: str | None = None     # COCO instances JSON for training
    train_images: str | None = None  # directory with the training images
    val_ann: str | None = None       # COCO instances JSON for validation
    val_images: str | None = None
    train_subset: str | None = None  # optional subset file (see data.coco.make_subset)
    val_subset: str | None = None
    input_size: tuple[int, int] = (640, 640)  # (height, width) of the network input
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    workers: int = 4


@dataclass(frozen=True)
class ModelConfig:
    family: str = ""
    params: dict[str, Any] = field(default_factory=dict)  # passed verbatim to the family builder


@dataclass(frozen=True)
class OptimConfig:
    optimizer: str = "sgd"  # "sgd" | "adamw"
    lr: float = 0.01
    momentum: float = 0.9  # SGD momentum / AdamW beta1
    weight_decay: float = 5e-4
    nesterov: bool = False
    warmup_steps: int = 0  # set at most one of warmup_steps / warmup_epochs
    warmup_epochs: float = 0.0
    warmup_shape: str = "linear"  # "linear" | "quadratic": how the lr rises during the warm-up
    schedule: str = "cosine"    # "cosine" | "constant" (after warm-up)
    min_lr_ratio: float = 0.05  # final lr = lr * min_lr_ratio
    flat_epochs: int = 0        # lr stays at its peak until this epoch, then the cosine starts
    final_constant_epochs: int = 0  # cosine ends this many epochs early, then lr stays at the final value
    epochs: int = 1
    batch_size: int = 8
    grad_clip: float = 0.0  # max gradient norm; 0 disables clipping
    amp: bool = False       # mixed precision; only takes effect on CUDA
    ema: bool = False
    ema_decay: float = 0.9998


@dataclass(frozen=True)
class EvalConfig:
    score_thr: float = 0.001
    nms_iou: float = 0.65
    max_det: int = 100


@dataclass(frozen=True)
class RuntimeConfig:
    seed: int = 0
    device: str = "cpu"     # any torch device string, e.g. "cpu", "cuda", "cuda:0"
    log_interval: int = 10  # optimizer steps between log lines
    eval_interval: int = 1  # epochs between evaluations; 0 disables evaluation
    output_dir: str = "runs/default"


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def to_dict(self) -> dict[str, Any]:
        """Nested dict of plain values, with lists instead of tuples."""
        return _plain(dataclasses.asdict(self))


_SECTIONS = {f.name: f.default_factory for f in dataclasses.fields(Config)}  # type: ignore[misc]


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


# A check takes ``(key, value)``, raises ``ValueError`` naming the key, and returns the normalised value.
_Check = Callable[[str, Any], Any]


def _fail(key: str, expected: str, value: Any) -> ValueError:
    return ValueError(f"{key} must be {expected}, got {value!r}")


def _bool(key: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise _fail(key, "true or false", value)
    return value


def _int(low: int) -> _Check:
    def check(key: str, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise _fail(key, f"an integer >= {low}", value)
        return value

    return check


def _real(expected: str = "a finite number", accept: Callable[[float], bool] = lambda v: True) -> _Check:
    def check(key: str, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not accept(value):
            raise _fail(key, expected, value)
        return float(value)

    return check


def _string(key: str, value: Any) -> str:
    if not isinstance(value, str):
        raise _fail(key, "a string", value)
    return value


def _non_empty_string(key: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise _fail(key, "a non-empty string", value)
    return value


def _path(key: str, value: Any) -> str | None:
    return None if value is None else _string(key, value)  # None: key not set (from Config.to_dict)


def _choice(*names: str) -> _Check:
    def check(key: str, value: Any) -> str:
        if value not in names:
            raise _fail(key, " or ".join(repr(n) for n in names), value)
        return value

    return check


def _table(key: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(key, "a table", value)
    return value


def _triple(item: _Check) -> _Check:
    def check(key: str, value: Any) -> tuple[float, ...]:
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise _fail(key, "a list of three numbers", value)
        return tuple(item(f"{key}[{i}]", v) for i, v in enumerate(value))

    return check


def _input_size(key: str, value: Any) -> tuple[int, int]:
    size = value if isinstance(value, (list, tuple)) else (value, value)
    if len(size) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size):
        raise _fail(key, "a positive integer or [height, width]", value)
    return (size[0], size[1])


_POSITIVE = _real("a number > 0", lambda v: v > 0)
_NON_NEGATIVE = _real("a number >= 0", lambda v: v >= 0)
_FRACTION = _real("a number in [0, 1]", lambda v: 0 <= v <= 1)
_FRACTION_BELOW_ONE = _real("a number in [0, 1)", lambda v: 0 <= v < 1)

# One check per dataclass field.
_CHECKS: dict[str, dict[str, _Check]] = {
    "data": {
        "train_ann": _path,
        "train_images": _path,
        "val_ann": _path,
        "val_images": _path,
        "train_subset": _path,
        "val_subset": _path,
        "input_size": _input_size,
        "mean": _triple(_real()),
        "std": _triple(_POSITIVE),
        "workers": _int(0),
    },
    "model": {"family": _string, "params": _table},  # the family builder checks its own params
    "optim": {
        "optimizer": _choice("sgd", "adamw"),
        "lr": _POSITIVE,
        "momentum": _FRACTION_BELOW_ONE,
        "weight_decay": _NON_NEGATIVE,
        "nesterov": _bool,
        "warmup_steps": _int(0),
        "warmup_epochs": _NON_NEGATIVE,
        "warmup_shape": _choice("linear", "quadratic"),
        "schedule": _choice("cosine", "constant"),
        "min_lr_ratio": _FRACTION,
        "flat_epochs": _int(0),
        "final_constant_epochs": _int(0),
        "epochs": _int(1),
        "batch_size": _int(1),
        "grad_clip": _NON_NEGATIVE,
        "amp": _bool,
        "ema": _bool,
        "ema_decay": _FRACTION_BELOW_ONE,
    },
    "eval": {"score_thr": _FRACTION, "nms_iou": _FRACTION, "max_det": _int(1)},
    "runtime": {
        "seed": _int(0),
        "device": _non_empty_string,
        "log_interval": _int(1),
        "eval_interval": _int(0),
        "output_dir": _non_empty_string,
    },
}


def _section(name: str, raw: Any) -> Any:
    if not isinstance(raw, dict):
        raise ValueError(f"config section [{name}] must be a table")
    unknown = sorted(set(raw) - set(_CHECKS[name]))
    if unknown:
        raise ValueError(f"unknown key(s) in config section [{name}]: {', '.join(unknown)}")
    return _SECTIONS[name](**{key: _CHECKS[name][key](f"{name}.{key}", value) for key, value in raw.items()})


def config_from_dict(raw: dict[str, Any]) -> Config:
    """Build a validated :class:`Config` from a nested dict (e.g. parsed TOML)."""
    unknown = sorted(set(raw) - set(_SECTIONS))
    if unknown:
        raise ValueError(f"unknown config section(s): {', '.join(unknown)}")
    cfg = Config(**{name: _section(name, raw.get(name, {})) for name in _SECTIONS})
    if cfg.optim.warmup_steps and cfg.optim.warmup_epochs:
        raise ValueError("set only one of optim.warmup_steps and optim.warmup_epochs")
    if cfg.optim.final_constant_epochs and cfg.optim.schedule != "cosine":
        raise ValueError("optim.final_constant_epochs needs optim.schedule = 'cosine'")
    if cfg.optim.flat_epochs:
        if cfg.optim.schedule != "cosine":
            raise ValueError("optim.flat_epochs needs optim.schedule = 'cosine'")
        if cfg.optim.flat_epochs + cfg.optim.final_constant_epochs > cfg.optim.epochs:
            raise ValueError("optim.flat_epochs + optim.final_constant_epochs must not exceed optim.epochs")
    if cfg.optim.nesterov and cfg.optim.optimizer == "sgd" and cfg.optim.momentum == 0:
        raise ValueError("optim.nesterov needs optim.momentum > 0")
    return cfg


def load_config(path: str | Path) -> Config:
    """Read a TOML file into a :class:`Config`; unknown keys raise ``ValueError``."""
    with open(path, "rb") as fh:
        return config_from_dict(tomllib.load(fh))


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)  # JSON string escapes are valid TOML basic strings
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"cannot write value of type {type(value).__name__} to TOML")


def _toml_table(name: str, table: dict[str, Any], lines: list[str]) -> None:
    lines.append(f"[{name}]")
    subtables = []
    for key, value in table.items():
        if value is None:
            continue  # TOML has no null; absent keys fall back to the default None
        if isinstance(value, dict):
            subtables.append((key, value))
        else:
            lines.append(f"{key} = {_toml_value(value)}")
    lines.append("")
    for key, value in subtables:
        _toml_table(f"{name}.{key}", value, lines)


def dumps_config(cfg: Config) -> str:
    """Serialise as TOML that :func:`load_config` reads back."""
    lines: list[str] = []
    for name, table in cfg.to_dict().items():
        _toml_table(name, table, lines)
    return "\n".join(lines)


def dump_config(cfg: Config, path: str | Path) -> None:
    Path(path).write_text(dumps_config(cfg), encoding="utf-8")
