"""RTMDet network: backbone, path-aggregation neck and head with shared convolutions.

Follows the RTMDet paper (arXiv 2212.07784). Details it leaves open (stem, SPP, hidden
widths) are chosen to match its published parameter counts; it does not specify the box
parameterisation either. The outputs are raw: decoding, sigmoid and exp are left to the
criterion and postprocessing.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from libretensor.models import validate
from libretensor.models.layers import (
    BOX_BIAS,
    PRIOR_LOGIT,
    ConvUnit,
    SppBlock,
    batch_norm,
    check_images,
    init_prediction,
    scale_channels,
    scale_repeats,
    upsample,
)

# RTMDet-Tiny values
NETWORK_DEFAULTS: dict[str, Any] = {"depth_factor": 1 / 6, "width_factor": 0.375}

NUM_LEVELS = 3


class LkBlock(nn.Module):
    """3x3, 5x5 depth-wise and 1x1 ConvUnit at constant width, with an optional identity shortcut."""

    def __init__(self, channels: int, shortcut: bool) -> None:
        super().__init__()
        self.conv = ConvUnit(channels, channels, 3)
        self.depthwise = ConvUnit(channels, channels, 5, groups=channels)
        self.pointwise = ConvUnit(channels, channels, 1)
        self.shortcut = shortcut

    def forward(self, x: Tensor) -> Tensor:
        y = self.pointwise(self.depthwise(self.conv(x)))
        return x + y if self.shortcut else y


class ChannelGate(nn.Module):
    """Scales every channel by a sigmoid computed from the spatial means of all channels."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x * self.conv(x.mean(dim=(2, 3), keepdim=True)).sigmoid()


class CspStage(nn.Module):
    """Two 1x1 projections, an LkBlock stack on the main one, concatenation, optional gate, 1x1 fusion."""

    def __init__(self, c_in: int, c_out: int, repeats: int, shortcut: bool, gate: bool) -> None:
        super().__init__()
        hidden = c_out // 2
        self.main_entry = ConvUnit(c_in, hidden, 1)
        self.blocks = nn.Sequential(*(LkBlock(hidden, shortcut) for _ in range(repeats)))
        self.bypass = ConvUnit(c_in, hidden, 1)
        self.gate = ChannelGate(2 * hidden) if gate else nn.Identity()
        self.fuse = ConvUnit(2 * hidden, c_out, 1)

    def forward(self, x: Tensor) -> Tensor:
        main = self.blocks(self.main_entry(x))
        return self.fuse(self.gate(torch.cat([main, self.bypass(x)], dim=1)))


class Backbone(nn.Module):
    """Three-convolution stem and four gated CSP stages; returns the stride 8, 16 and 32 features."""

    def __init__(self, channels: tuple[int, ...], repeats: tuple[int, ...]) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = channels
        n2, n3, n4, n5 = repeats
        self.stem = nn.Sequential(
            ConvUnit(3, c1 // 2, 3, 2), ConvUnit(c1 // 2, c1 // 2, 3), ConvUnit(c1 // 2, c1, 3)
        )
        self.stage2 = self._stage(c1, c2, n2)
        self.stage3 = self._stage(c2, c3, n3)
        self.stage4 = self._stage(c3, c4, n4)
        self.stage5 = self._stage(c4, c5, n5, spp=True)

    @staticmethod
    def _stage(c_in: int, c_out: int, repeats: int, spp: bool = False) -> nn.Sequential:
        layers: OrderedDict[str, nn.Module] = OrderedDict(down=ConvUnit(c_in, c_out, 3, 2))
        if spp:
            layers["spp"] = SppBlock(c_out)
        layers["csp"] = CspStage(c_out, c_out, repeats, shortcut=True, gate=True)
        return nn.Sequential(layers)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        f3 = self.stage3(self.stage2(self.stem(images)))
        f4 = self.stage4(f3)
        f5 = self.stage5(f4)
        return f3, f4, f5


class Neck(nn.Module):
    """Top-down then bottom-up aggregation; every output has ``c_out`` channels.

    Concatenations are ordered [propagated path, lateral feature].
    """

    def __init__(self, c3: int, c4: int, c5: int, c_out: int, repeats: int) -> None:
        super().__init__()
        self.lat5 = ConvUnit(c5, c4, 1)
        self.td4 = self._stage(2 * c4, c4, repeats)
        self.lat4 = ConvUnit(c4, c3, 1)
        self.td3 = self._stage(2 * c3, c3, repeats)
        self.down3 = ConvUnit(c3, c3, 3, 2)
        self.bu4 = self._stage(2 * c3, c4, repeats)
        self.down4 = ConvUnit(c4, c4, 3, 2)
        self.bu5 = self._stage(2 * c4, c5, repeats)
        self.out3 = ConvUnit(c3, c_out, 3)
        self.out4 = ConvUnit(c4, c_out, 3)
        self.out5 = ConvUnit(c5, c_out, 3)

    @staticmethod
    def _stage(c_in: int, c_out: int, repeats: int) -> CspStage:
        return CspStage(c_in, c_out, repeats, shortcut=False, gate=False)

    def forward(self, f3: Tensor, f4: Tensor, f5: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        l5 = self.lat5(f5)
        l4 = self.lat4(self.td4(torch.cat([upsample(l5), f4], dim=1)))
        n3 = self.td3(torch.cat([upsample(l4), f3], dim=1))
        n4 = self.bu4(torch.cat([self.down3(n3), l4], dim=1))
        n5 = self.bu5(torch.cat([self.down4(n4), l5], dim=1))
        return self.out3(n3), self.out4(n4), self.out5(n5)


class LevelLayers(nn.Module):
    """The head layers owned by one level: batch normalisations and predictions."""

    def __init__(self, channels: int, num_classes: int) -> None:
        super().__init__()
        self.cls_norms = nn.ModuleList(batch_norm(channels) for _ in range(2))
        self.reg_norms = nn.ModuleList(batch_norm(channels) for _ in range(2))
        self.cls_pred = nn.Conv2d(channels, num_classes, 1)
        self.reg_pred = nn.Conv2d(channels, 4, 1)
        init_prediction(self.cls_pred, PRIOR_LOGIT)
        init_prediction(self.reg_pred, BOX_BIAS)


class SharedHead(nn.Module):
    """Classification and regression branch: one set of 3x3 convolutions for all levels.

    The prediction layers are separate per level: only then does the parameter count
    match the paper. Maps features ``[B, c, H_l, W_l]`` to ``[B, 4 + C, H_l, W_l]``.
    """

    def __init__(self, channels: int, num_classes: int) -> None:
        super().__init__()
        self.cls_convs = self._branch(channels)
        self.reg_convs = self._branch(channels)
        self.levels = nn.ModuleList(LevelLayers(channels, num_classes) for _ in range(NUM_LEVELS))

    @staticmethod
    def _branch(channels: int) -> nn.ModuleList:
        return nn.ModuleList(nn.Conv2d(channels, channels, 3, padding=1, bias=False) for _ in range(2))

    @staticmethod
    def _run_branch(x: Tensor, convs: nn.ModuleList, norms: nn.ModuleList) -> Tensor:
        for conv, norm in zip(convs, norms, strict=True):
            x = F.silu(norm(conv(x)))
        return x

    def forward(self, features: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        raw = []
        for x, level in zip(features, self.levels, strict=True):
            cls_features = self._run_branch(x, self.cls_convs, level.cls_norms)
            reg_features = self._run_branch(x, self.reg_convs, level.reg_norms)
            raw.append(torch.cat([level.reg_pred(reg_features), level.cls_pred(cls_features)], dim=1))
        return tuple(raw)


class RtmdetNet(nn.Module):
    """RTMDet detector.

    ``forward(images [B, 3, H, W])`` returns ``(out_0, out_1, out_2)`` for the
    strides 8, 16 and 32, each ``[B, 4 + C, H / s, W / s]`` with the channels
    ``t_x, t_y, t_w, t_h, class logits``. ``H`` and ``W`` must be positive
    multiples of 32.
    """

    def __init__(self, num_classes: int, depth_factor: float, width_factor: float) -> None:
        super().__init__()
        validate.integer("num_classes", num_classes, minimum=1)
        validate.positive("depth_factor", depth_factor)
        validate.positive("width_factor", width_factor)
        self.num_classes = num_classes
        channels = tuple(scale_channels(c, width_factor) for c in (64, 128, 256, 512, 1024))
        repeats = tuple(scale_repeats(n, depth_factor) for n in (3, 6, 6, 3))
        head_channels = scale_channels(256, width_factor)
        self.backbone = Backbone(channels, repeats)
        self.neck = Neck(*channels[2:], c_out=head_channels, repeats=scale_repeats(3, depth_factor))
        self.head = SharedHead(head_channels, num_classes)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        check_images(images)
        return self.head(self.neck(*self.backbone(images)))
