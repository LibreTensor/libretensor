"""Anchor grid, raw-output flattening and box coding."""

from __future__ import annotations

import math

import pytest
import torch

from helpers import random_raw
from libretensor.models.grid import build_grid, decode_boxes, encode_boxes, flatten_raw, grid_for_raw


def test_grid_points_and_strides():
    grid = build_grid([(2, 3)], strides=(8,))
    assert grid.corners.tolist() == [[0, 0], [8, 0], [16, 0], [0, 8], [8, 8], [16, 8]]
    assert grid.centres.tolist() == [[4, 4], [12, 4], [20, 4], [4, 12], [12, 12], [20, 12]]
    assert grid.strides.tolist() == [8] * 6
    assert all(t.dtype == torch.float32 for t in grid)


@pytest.mark.parametrize("size, count", [((640, 640), 8400), ((480, 640), 6300), ((320, 320), 2100)])
def test_flattened_shape_and_order(size, count):
    raw = random_raw(84, 1, size)
    flat = flatten_raw(raw)
    assert flat.shape == (1, count, 84)
    grid = grid_for_raw(raw)
    assert grid.corners.shape == (count, 2)
    offset = 0
    for out, stride in zip(raw, (8, 16, 32)):
        rows, cols = out.shape[2:]
        a = offset + 2 * cols + 5  # a = offset + j * W + i
        assert torch.equal(flat[0, a], out[0, :, 2, 5])
        assert grid.corners[a].tolist() == [5 * stride, 2 * stride]
        offset += rows * cols


def test_wrong_number_of_levels_raises():
    with pytest.raises(ValueError, match="feature maps"):
        flatten_raw(random_raw(7)[:2])
    with pytest.raises(ValueError, match="strides"):
        build_grid([(2, 2)])


@pytest.mark.parametrize(
    "stride, cell, raw, box",
    [
        (8, (2, 1), (0.5, 0.5, 0.0, 0.0), (16, 8, 24, 16)),
        # centre (48 + 0.25 * 16, 0 + 0.75 * 16) = (52, 12), size (2 * 16, 0.5 * 16) = (32, 8)
        (16, (3, 0), (0.25, 0.75, math.log(2), math.log(0.5)), (36, 8, 68, 16)),
        (32, (1, 1), (-0.5, 1.0, math.log(3), 0.0), (-32, 48, 64, 80)),
    ],
)
def test_decode_and_encode_boxes(stride, cell, raw, box):
    corner = torch.tensor([cell], dtype=torch.float32) * stride
    strides = torch.tensor([float(stride)])
    raw, box = torch.tensor([raw]), torch.tensor([box], dtype=torch.float32)
    torch.testing.assert_close(decode_boxes(raw, corner, strides), box, atol=1e-4, rtol=0)
    torch.testing.assert_close(encode_boxes(box, corner, strides), raw, atol=1e-4, rtol=0)


def test_decode_clamps_and_uses_float32():
    raw = torch.tensor([[0.0, 0.0, 20.0, 0.0]], dtype=torch.float16)  # half width 8 * e^8 / 2 = 11923.83
    out = decode_boxes(raw, torch.zeros(1, 2), torch.tensor([8.0]))
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, torch.tensor([[-11923.83, -4.0, 11923.83, 4.0]]), atol=0.1, rtol=0)
