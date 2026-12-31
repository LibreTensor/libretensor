"""Shared network blocks, scaling rules and input checks."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from libretensor.models.layers import ConvUnit, SppBlock, check_images, scale_channels, scale_repeats, upsample


def test_scaling_rounds_halves_up_with_minimum():
    assert [scale_channels(c, 0.75) for c in (64, 128, 256, 512, 1024)] == [48, 96, 192, 384, 768]
    assert [scale_channels(c, 0.375) for c in (64, 128, 256, 512, 1024)] == [24, 48, 96, 192, 384]
    assert scale_channels(4, 1.0) == 8
    assert scale_channels(20, 1.0) == 24  # 2.5 -> 3, not banker's rounding
    assert scale_channels(64, 0.01) == 8
    assert [scale_repeats(n, 1 / 3) for n in (3, 9, 9, 3)] == [1, 3, 3, 1]
    assert [scale_repeats(n, 0.33) for n in (3, 9, 9, 3)] == [1, 3, 3, 1]
    assert [scale_repeats(n, 1 / 6) for n in (3, 6)] == [1, 1]
    assert [scale_repeats(n, 0.167) for n in (3, 6)] == [1, 1]
    assert [scale_repeats(n, 0.16667) for n in (3, 6)] == [1, 1]
    assert [scale_repeats(n, 4 / 3) for n in (3, 6, 9)] == [4, 8, 12]
    assert scale_repeats(5, 0.5) == 3
    assert scale_repeats(3, 0.01) == 1


def test_conv_unit_keeps_the_size_up_to_its_stride():
    x = torch.randn(2, 8, 12, 16)
    for kernel, stride, groups in ((1, 1, 1), (3, 1, 1), (5, 1, 8), (3, 2, 1)):
        unit = ConvUnit(8, 8, kernel, stride, groups)
        assert unit(x).shape == (2, 8, 12 // stride, 16 // stride)
        assert unit.conv.groups == groups and unit.conv.bias is None


def test_spp_pools_with_kernels_5_9_13():
    """Concatenation [identity, 5, 9, 13], stride 1, borders padded with minus infinity."""
    spp = SppBlock(8)
    spp.reduce = spp.expand = nn.Identity()
    z = torch.full((1, 1, 17, 17), -1.0)
    z[0, 0, 8, 8] = 1.0
    out = spp(z)
    assert out.shape == (1, 4, 17, 17)
    for channel, kernel in enumerate((1, 5, 9, 13)):
        expected = torch.full((17, 17), -1.0)  # zero padding would show as 0 at the border
        reach = kernel // 2
        expected[8 - reach : 9 + reach, 8 - reach : 9 + reach] = 1.0
        assert torch.equal(out[0, channel], expected), kernel


def test_upsample_repeats_pixels():
    out = upsample(torch.tensor([[[[1.0, 2.0]]]]))
    assert out.tolist() == [[[[1, 1, 2, 2], [1, 1, 2, 2]]]]


@pytest.mark.parametrize("size", [(650, 640), (640, 650), (16, 32), (0, 32)])
def test_invalid_input_size_raises(size):
    with pytest.raises(ValueError, match="multiples of 32"):
        check_images(torch.zeros(1, 3, *size))


def test_invalid_image_shape_raises():
    for shape in ((3, 64, 64), (1, 1, 64, 64)):
        with pytest.raises(ValueError, match=r"\[B, 3, H, W\]"):
            check_images(torch.zeros(shape))
