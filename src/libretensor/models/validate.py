"""Checks for ``[model.params]``.

The value checks return the value unchanged or raise a ``ValueError`` naming the
key. Nothing is converted: ``bool("false")`` is ``True`` and ``int(2.9)`` is ``2``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def known_keys(family: str, params: Iterable[str], known: Iterable[str]) -> None:
    """Raise ``ValueError`` if ``params`` has a key that is not in ``known``."""
    unknown = sorted(set(params) - set(known))
    if unknown:
        raise ValueError(
            f"unknown {family} key(s) in [model.params]: {', '.join(unknown)} (known: {', '.join(sorted(known))})"
        )


def boolean(key: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false, got {value!r}")
    return value


def integer(key: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}, got {value!r}")
    return value


def positive(key: str, value: Any) -> float:
    if not _is_number(value) or value <= 0:
        raise ValueError(f"{key} must be a positive number, got {value!r}")
    return value


def probability(key: str, value: Any) -> float:
    if not _is_number(value) or not 0 <= value <= 1:
        raise ValueError(f"{key} must be a number in [0, 1], got {value!r}")
    return value


def scale_range(key: str, value: Any) -> tuple[float, float]:
    valid = isinstance(value, (list, tuple)) and len(value) == 2 and all(_is_number(v) for v in value)
    if not valid or not 0 < value[0] <= value[1]:
        raise ValueError(f"{key} must be [low, high] with 0 < low <= high, got {value!r}")
    return value


def choice(key: str, value: Any, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise ValueError(f"{key} must be one of {', '.join(map(repr, allowed))}, got {value!r}")
    return value
