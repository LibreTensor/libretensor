"""Checks of ``[model.params]`` values: accepted values come back unchanged, errors start with the key."""

from __future__ import annotations

import math

import pytest

from libretensor.models import validate

CHECKS = {
    "boolean": lambda value: validate.boolean("some_key", value),
    "integer": lambda value: validate.integer("some_key", value, 1),
    "positive": lambda value: validate.positive("some_key", value),
    "probability": lambda value: validate.probability("some_key", value),
    "scale_range": lambda value: validate.scale_range("some_key", value),
    "scale_range_low": lambda value: validate.scale_range("some_key", [value, 2.0]),
    "scale_range_high": lambda value: validate.scale_range("some_key", [0.5, value]),
    "choice": lambda value: validate.choice("some_key", value, ("a", "b")),
}


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_numbers_name_the_key(check, value):
    with pytest.raises(ValueError, match="^some_key must be"):
        CHECKS[check](value)


@pytest.mark.parametrize(
    "check, values",
    [
        ("boolean", [True, False]),
        ("integer", [1, 2**31]),
        ("positive", [1, 0.5, 1e300]),
        ("probability", [0, 1, 0.5]),
        ("scale_range", [[0.5, 2.0], [1, 1]]),
        ("choice", ["a", "b"]),
    ],
)
def test_valid_values_are_returned_unchanged(check, values):
    for value in values:
        assert CHECKS[check](value) is value


@pytest.mark.parametrize(
    "check, values",
    [
        ("boolean", [0, 1, "true"]),
        ("integer", [0, -1, 1.0, "1", True]),
        ("positive", [0, -1, "1", True]),
        ("probability", [-0.1, 1.1, "0", False]),
        ("scale_range", [[2.0, 0.5], [0, 1], [1.0], 1.0, "ab"]),
        ("choice", ["c", 1, ["a"]]),
    ],
)
def test_wrong_types_and_ranges_name_the_key(check, values):
    for value in values:
        with pytest.raises(ValueError, match="^some_key must be"):
            CHECKS[check](value)


def test_unknown_keys_are_listed_with_the_known_ones():
    validate.known_keys("some", {"a": 1}, ("a", "b"))
    with pytest.raises(ValueError, match=r"unknown some key\(s\) in \[model.params\]: c, d \(known: a, b\)"):
        validate.known_keys("some", {"d": 1, "a": 1, "c": 1}, ("b", "a"))
