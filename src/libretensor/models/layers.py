"""Network building blocks and scaling rules used by several families."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

MAX_STRIDE = 32
PREDICTION_WEIGHT_STD = 0.01
PRIOR_LOGIT = -math.log(0.99 / 0.01)  # initial class probability 0.01, as in focal loss (arXiv 1708.02002)
BOX_BIAS = (0.5, 0.5, 0.0, 0.0)  # (t_x, t_y, t_w, t_h): the initial box is the cell itself


def scale_channels(base: int, width_factor: float) -> int:
    """Scaled channel count: nearest multiple of 8, halves up, at least 8."""
    return max(8, 8 * math.floor(base * width_factor / 8 + 0.5))


def scale_repeats(base: int, depth_factor: float) -> int:
    """Scaled block count: nearest integer, halves up, at least 1."""
    return max(1, math.floor(base * depth_factor + 0.5))


def batch_norm(channels: int) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(channels, eps=1e-3, momentum=0.03)


class ConvUnit(nn.Module):
    """Convolution without bias, batch normalisation, SiLU."""

    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride, padding=(kernel - 1) // 2, groups=groups, bias=False)
        self.norm = batch_norm(c_out)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.norm(self.conv(x)))


class SppBlock(nn.Module):
    """Spatial pyramid pooling: identity plus stride-1 max-pools of size 5, 9 and 13."""

    POOL_KERNELS = (5, 9, 13)

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = channels // 2
        self.reduce = ConvUnit(channels, hidden, 1)
        self.expand = ConvUnit((1 + len(self.POOL_KERNELS)) * hidden, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        z = self.reduce(x)
        pooled = [F.max_pool2d(z, k, stride=1, padding=k // 2) for k in self.POOL_KERNELS]
        return self.expand(torch.cat([z, *pooled], dim=1))


def upsample(x: Tensor) -> Tensor:
    """Double height and width by repeating pixels."""
    return F.interpolate(x, scale_factor=2.0, mode="nearest")


def init_prediction(layer: nn.Conv2d, bias: float | Sequence[float]) -> None:
    """Small random weights and the given bias, one value for all channels or one per channel."""
    nn.init.normal_(layer.weight, mean=0.0, std=PREDICTION_WEIGHT_STD)
    with torch.no_grad():
        layer.bias.copy_(torch.tensor(bias))


def check_images(images: Tensor) -> None:
    """Raise ``ValueError`` unless ``images`` is ``[B, 3, H, W]`` with ``H`` and ``W`` multiples of 32."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"expected images of shape [B, 3, H, W], got {list(images.shape)}")
    height, width = images.shape[-2:]
    if height < 1 or width < 1 or height % MAX_STRIDE or width % MAX_STRIDE:
        raise ValueError(f"input height and width must be positive multiples of {MAX_STRIDE}, got {height}x{width}")
