"""YOLOX network: CSP backbone, path-aggregation neck and decoupled head.

The YOLOX paper (arXiv 2107.08430) does not give the backbone and neck layer by
layer. The arrangement here follows its description and the works it builds on, CSPNet
(arXiv 1911.11929), YOLOv3 (arXiv 1804.02767) and YOLOv4 (arXiv 2004.10934), and
reproduces the published parameter counts. The outputs are raw: decoding, sigmoid and
exp are left to the criterion and postprocessing.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from libretensor.models import validate
from libretensor.models.layers import (
    BOX_BIAS,
    PRIOR_LOGIT,
    ConvUnit,
    SppBlock,
    check_images,
    init_prediction,
    scale_channels,
    scale_repeats,
    upsample,
)

# YOLOX-S values
NETWORK_DEFAULTS: dict[str, Any] = {"depth_factor": 1 / 3, "width_factor": 0.5}


class ResUnit(nn.Module):
    """1x1 then 3x3 ConvUnit at constant width, with an optional identity shortcut."""

    def __init__(self, channels: int, shortcut: bool) -> None:
        super().__init__()
        self.conv1 = ConvUnit(channels, channels, 1)
        self.conv2 = ConvUnit(channels, channels, 3)
        self.shortcut = shortcut

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv2(self.conv1(x))
        return x + y if self.shortcut else y


class CspStage(nn.Module):
    """Two 1x1 projections, a ResUnit stack on the main one, concatenation, 1x1 transition."""

    def __init__(self, c_in: int, c_out: int, repeats: int, shortcut: bool) -> None:
        super().__init__()
        hidden = c_out // 2
        self.main_entry = ConvUnit(c_in, hidden, 1)
        self.blocks = nn.Sequential(*(ResUnit(hidden, shortcut) for _ in range(repeats)))
        self.bypass = ConvUnit(c_in, hidden, 1)
        self.transition = ConvUnit(2 * hidden, c_out, 1)

    def forward(self, x: Tensor) -> Tensor:
        main = self.blocks(self.main_entry(x))
        return self.transition(torch.cat([main, self.bypass(x)], dim=1))


class Backbone(nn.Module):
    """Stem and four down-sampling CSP stages; returns the stride 8, 16 and 32 features."""

    def __init__(self, channels: tuple[int, ...], repeats: tuple[int, ...]) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = channels
        n2, n3, n4, n5 = repeats
        self.stem = ConvUnit(3, c1, 3, 2)
        self.stage2 = self._stage(c1, c2, n2)
        self.stage3 = self._stage(c2, c3, n3)
        self.stage4 = self._stage(c3, c4, n4)
        self.stage5 = self._stage(c4, c5, n5)
        self.spp = SppBlock(c5)

    @staticmethod
    def _stage(c_in: int, c_out: int, repeats: int) -> nn.Sequential:
        return nn.Sequential(ConvUnit(c_in, c_out, 3, 2), CspStage(c_out, c_out, repeats, shortcut=True))

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        f3 = self.stage3(self.stage2(self.stem(images)))
        f4 = self.stage4(f3)
        f5 = self.spp(self.stage5(f4))
        return f3, f4, f5


class Neck(nn.Module):
    """Top-down then bottom-up aggregation.

    Concatenations are ordered [propagated path, lateral feature].
    """

    def __init__(self, c3: int, c4: int, c5: int, repeats: int) -> None:
        super().__init__()
        self.lat5 = ConvUnit(c5, c4, 1)
        self.td4 = CspStage(2 * c4, c4, repeats, shortcut=False)
        self.lat4 = ConvUnit(c4, c3, 1)
        self.td3 = CspStage(2 * c3, c3, repeats, shortcut=False)
        self.down3 = ConvUnit(c3, c3, 3, 2)
        self.bu4 = CspStage(2 * c3, c4, repeats, shortcut=False)
        self.down4 = ConvUnit(c4, c4, 3, 2)
        self.bu5 = CspStage(2 * c4, c5, repeats, shortcut=False)

    def forward(self, f3: Tensor, f4: Tensor, f5: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        l5 = self.lat5(f5)
        l4 = self.lat4(self.td4(torch.cat([upsample(l5), f4], dim=1)))
        n3 = self.td3(torch.cat([upsample(l4), f3], dim=1))
        n4 = self.bu4(torch.cat([self.down3(n3), l4], dim=1))
        n5 = self.bu5(torch.cat([self.down4(n4), l5], dim=1))
        return n3, n4, n5


class LevelHead(nn.Module):
    """Decoupled head of one level: ``[B, c_in, H, W] -> [B, 4 + 1 + C, H, W]`` raw values."""

    def __init__(self, c_in: int, hidden: int, num_classes: int) -> None:
        super().__init__()
        self.reduce = ConvUnit(c_in, hidden, 1)
        self.cls_branch = nn.Sequential(ConvUnit(hidden, hidden, 3), ConvUnit(hidden, hidden, 3))
        self.reg_branch = nn.Sequential(ConvUnit(hidden, hidden, 3), ConvUnit(hidden, hidden, 3))
        self.reg_pred = nn.Conv2d(hidden, 4, 1)
        self.obj_pred = nn.Conv2d(hidden, 1, 1)
        self.cls_pred = nn.Conv2d(hidden, num_classes, 1)
        init_prediction(self.reg_pred, BOX_BIAS)
        init_prediction(self.obj_pred, PRIOR_LOGIT)
        init_prediction(self.cls_pred, PRIOR_LOGIT)

    def forward(self, x: Tensor) -> Tensor:
        x = self.reduce(x)
        cls_features = self.cls_branch(x)
        reg_features = self.reg_branch(x)
        return torch.cat(
            [self.reg_pred(reg_features), self.obj_pred(reg_features), self.cls_pred(cls_features)], dim=1
        )


class YoloxNet(nn.Module):
    """YOLOX detector.

    ``forward(images [B, 3, H, W])`` returns ``(out_0, out_1, out_2)`` for the
    strides 8, 16 and 32, each ``[B, 5 + C, H / s, W / s]`` with the channels
    ``t_x, t_y, t_w, t_h, objectness logit, class logits``. ``H`` and ``W`` must be
    positive multiples of 32.
    """

    def __init__(self, num_classes: int, depth_factor: float, width_factor: float) -> None:
        super().__init__()
        validate.integer("num_classes", num_classes, minimum=1)
        validate.positive("depth_factor", depth_factor)
        validate.positive("width_factor", width_factor)
        self.num_classes = num_classes
        channels = tuple(scale_channels(c, width_factor) for c in (64, 128, 256, 512, 1024))
        repeats = tuple(scale_repeats(n, depth_factor) for n in (3, 9, 9, 3))
        head_channels = scale_channels(256, width_factor)
        self.backbone = Backbone(channels, repeats)
        self.neck = Neck(*channels[2:], repeats=scale_repeats(3, depth_factor))
        self.head = nn.ModuleList(LevelHead(c, head_channels, num_classes) for c in channels[2:])

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        check_images(images)
        features = self.neck(*self.backbone(images))
        return tuple(head(x) for head, x in zip(self.head, features, strict=True))
