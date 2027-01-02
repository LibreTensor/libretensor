"""D-FINE network: HGNetv2 backbone, hybrid encoder with GELAN fusion, query selection and a decoder
that refines one probability distribution per box edge.

Follows D-FINE (arXiv 2410.13842), which builds on RT-DETR (arXiv 2304.08069, 2407.17140): the
first decoder layer regresses an initial box, and every layer predicts, for each of its four
edges, a distribution over a fixed table of offsets whose logits add to those of the layer before.
The fusion block follows the GELAN figure of YOLOv9 (arXiv 2402.13616). The paper leaves much of
the graph open, among it the whole backbone and the initialisation; those parts are design choices.

Boxes inside the network are ``(cx, cy, w, h)`` divided by the input width and height. A decoded
box may have a width or height of zero or below; it is passed on as it is. Box arithmetic is done
in float32 also under autocast.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from libretensor.boxes import clip_boxes
from libretensor.models import validate
from libretensor.models.detr import MultiHeadAttention, RepBlock, initial_offsets, logit
from libretensor.models.dfine.denoise import attention_mask, build_denoising
from libretensor.models.grid import STRIDES
from libretensor.models.layers import MAX_STRIDE, PRIOR_LOGIT, check_images, upsample

# D-FINE-S values
NETWORK_DEFAULTS: dict[str, Any] = {
    "backbone": "b0",
    "scalar_affine": True,
    "feature_levels": 3,
    "encoder_dim": 256,
    "encoder_ffn_dim": 1024,
    "hidden_dim": 256,
    "ffn_dim": 1024,
    "num_heads": 8,
    "gelan_dim": 64,
    "gelan_depth": 1,
    "num_decoder_layers": 3,
    "num_queries": 300,
    "sampling_points": [3, 6, 3],
    "sampling": "bilinear",
    "fdr_bins": 32,
    "fdr_a": 0.5,
    "fdr_c": 0.25,
    "dn_queries": 200,
    "dn_label_noise": 0.5,
    "dn_box_noise": 1.0,
}

ANCHOR_SIZE = 0.05  # normalised side of the anchors of the first level in use; doubles per level
PE_TEMPERATURE = 10000.0
POS_LIMIT = 10.0  # clamp of the positional query
FEATURE_LIMIT = 65504.0  # largest finite half-precision number; clamp before the last norm of a decoder layer
QUALITY_TOP = 4  # largest probabilities per edge that the quality head sees
QUALITY_HIDDEN = 64
VALID_LOW, VALID_HIGH = 1, 99  # an anchor is valid if its values lie strictly between these, in hundredths
CONSTANT_TOLERANCE = 1e-2  # relative, of the two stored constants of the weighting function when loading

# Activation of the decoder side: the feed-forward networks of the decoder layers, the quality heads, the positional
# MLP and the box and distribution heads. ReLU is D-FINE's; SiLU is what DEIM (arXiv 2412.04234) trains it with.
DECODER_ACTIVATIONS: dict[str, type[nn.Module]] = {"relu": nn.ReLU, "silu": nn.SiLU}

LevelSizes = list[tuple[int, int]]  # (rows, columns) per level


def weighting_function(bins: int, a: float, c: float) -> Tensor:
    """The ``bins + 1`` edge offsets that the bins stand for, float32 (D-FINE, arXiv 2410.13842).

    Strictly increasing and antisymmetric: ``-2a, -a, ..., 0, ..., a, 2a`` with steps that grow
    from the centre outwards. Computed in float64.
    """
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 4 or bins % 2:
        raise ValueError(f"fdr_bins must be an even integer >= 4, got {bins!r}")
    ratio = a / c + 1
    n = torch.arange(bins + 1, dtype=torch.float64)
    lower = c - c * ratio ** ((bins - 2 * n) / (bins - 2))
    upper = -c + c * ratio ** ((2 * n - bins) / (bins - 2))
    table = torch.where(n < bins // 2, lower, upper)
    table[0], table[bins] = -2 * a, 2 * a
    return table.float()


def edge_offsets(dist_logits: Tensor, table: Tensor) -> Tensor:
    """Expected offset of every edge: ``[..., 4, Q]`` logits -> float32 ``[..., 4]``."""
    return dist_logits.float().softmax(dim=-1) @ table


def decode_corners(base: Tensor, offsets: Tensor) -> Tensor:
    """Move the edges of ``base [..., 4]`` (cxcywh) outwards by ``offsets [..., 4]`` box sizes -> xyxy.

    The offsets are (left, top, right, bottom); the first and third count in widths of the base,
    the others in heights.
    """
    cx, cy, w, h = base.float().unbind(-1)
    left, top, right, bottom = offsets.float().unbind(-1)
    x1, y1 = cx - (0.5 + left) * w, cy - (0.5 + top) * h
    x2, y2 = cx + (0.5 + right) * w, cy + (0.5 + bottom) * h
    return torch.stack((x1, y1, x2, y2), dim=-1)


def corners_to_boxes(corners: Tensor) -> Tensor:
    """xyxy -> cxcywh without reordering: crossed corners give a negative size."""
    x1, y1, x2, y2 = corners.unbind(-1)
    return torch.stack(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), dim=-1)


def decode(base: Tensor, offsets: Tensor) -> Tensor:
    """:func:`decode_corners` as normalised cxcywh."""
    return corners_to_boxes(decode_corners(base, offsets))


def sincos_encoding(rows: int, cols: int, dim: int, device: torch.device | str | None = None) -> Tensor:
    """Encoding of the integer cell indices of a map -> ``[rows * cols, dim]``, row-major.

    A quarter of the channels each for sin(row), cos(row), sin(column) and cos(column).
    """
    quarter = dim // 4
    omega = PE_TEMPERATURE ** -(torch.arange(quarter, dtype=torch.float32, device=device) / quarter)
    row = torch.arange(rows, dtype=torch.float32, device=device)[:, None] * omega  # [rows, quarter]
    column = torch.arange(cols, dtype=torch.float32, device=device)[:, None] * omega  # [cols, quarter]
    row, column = row.repeat_interleave(cols, dim=0), column.repeat(rows, 1)
    return torch.cat((row.sin(), row.cos(), column.sin(), column.cos()), dim=-1)


def make_anchors(
    level_sizes: LevelSizes, device: torch.device | str | None = None
) -> tuple[Tensor, Tensor]:
    """One normalised cxcywh box per token, centred on its cell -> ``([N, 4], valid [N])``.

    The side is ``ANCHOR_SIZE`` on the first level and doubles per level. An anchor is valid if all
    its values lie strictly between 0.01 and 0.99, which is decided on integers.
    """
    anchors, valid = [], []
    for level, (rows, cols) in enumerate(level_sizes):
        i = torch.arange(cols, device=device).repeat(rows)
        j = torch.arange(rows, device=device).repeat_interleave(cols)
        side = torch.full((rows * cols,), ANCHOR_SIZE * 2**level, dtype=torch.float32, device=device)
        anchors.append(torch.stack(((i + 0.5) / cols, (j + 0.5) / rows, side, side), dim=-1))
        inside = [
            (100 * (2 * index + 1) > 2 * VALID_LOW * count) & (100 * (2 * index + 1) < 2 * VALID_HIGH * count)
            for index, count in ((i, cols), (j, rows))
        ]
        valid.append(inside[0] & inside[1])
    return torch.cat(anchors), torch.cat(valid)


def pad_bottom_right(x: Tensor) -> Tensor:
    """One row of zeros below and one column of zeros to the right."""
    return F.pad(x, (0, 1, 0, 1))


class ConvBN(nn.Sequential):
    """Convolution without bias, batch normalisation, activation (none by default)."""

    def __init__(
        self, c_in: int, c_out: int, kernel: int, stride: int = 1, act: type[nn.Module] = nn.Identity, groups: int = 1
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride, padding=(kernel - 1) // 2, groups=groups, bias=False)
        self.norm = nn.BatchNorm2d(c_out)
        self.act = act()


class ScalarAffine(nn.Module):
    """``weight * x + bias`` with one learnable scalar each for the whole tensor."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        return self.weight * x + self.bias


class HgUnit(ConvBN):
    """Convolution, batch normalisation and, unless ``relu`` is off, ReLU; ``affine`` puts a scalar affine after it."""

    def __init__(
        self, c_in: int, c_out: int, kernel: int, stride: int = 1, relu: bool = True, groups: int = 1,
        affine: bool = False,
    ) -> None:
        super().__init__(c_in, c_out, kernel, stride, nn.ReLU if relu else nn.Identity, groups)
        if relu and affine:
            self.affine = ScalarAffine()


class Stem(nn.Module):
    """Stride-4 stem: a stride-2 convolution, max pooling beside two 2x2 convolutions, a second stride-2 convolution."""

    def __init__(self, mid: int, out: int, affine: bool) -> None:
        super().__init__()
        self.conv1 = HgUnit(3, mid, 3, 2, affine=affine)
        self.conv2a = HgUnit(mid, mid // 2, 2, affine=affine)
        self.conv2b = HgUnit(mid // 2, mid, 2, affine=affine)
        self.conv3 = HgUnit(2 * mid, mid, 3, 2, affine=affine)
        self.conv4 = HgUnit(mid, out, 1, affine=affine)

    def forward(self, x: Tensor) -> Tensor:
        # The 2x2 convolutions have no padding of their own; the zeros take part in the maximum.
        padded = pad_bottom_right(self.conv1(x))
        branch = self.conv2b(pad_bottom_right(self.conv2a(padded)))
        pooled = F.max_pool2d(padded, 2, stride=1)
        return self.conv4(self.conv3(torch.cat([pooled, branch], dim=1)))


class HgBlock(nn.Module):
    """A chain of ``layers`` convolutions whose outputs, with the block input, are concatenated and squeezed.

    A light layer is a 1x1 convolution without activation followed by a depthwise one. A residual
    block adds its input after the last activation.
    """

    def __init__(
        self, c_in: int, c_mid: int, c_out: int, layers: int, kernel: int, light: bool, residual: bool, affine: bool
    ) -> None:
        super().__init__()
        chain: list[nn.Module] = []
        for index in range(layers):
            width = c_in if index == 0 else c_mid
            if light:
                chain.append(nn.Sequential(
                    HgUnit(width, c_mid, 1, relu=False), HgUnit(c_mid, c_mid, kernel, groups=c_mid, affine=affine)
                ))
            else:
                chain.append(HgUnit(width, c_mid, kernel, affine=affine))
        self.layers = nn.ModuleList(chain)
        self.squeeze = HgUnit(c_in + layers * c_mid, c_out // 2, 1, affine=affine)
        self.expand = HgUnit(c_out // 2, c_out, 1, affine=affine)
        self.residual = residual

    def forward(self, x: Tensor) -> Tensor:
        outputs = [x]
        for layer in self.layers:
            outputs.append(layer(outputs[-1]))
        y = self.expand(self.squeeze(torch.cat(outputs, dim=1)))
        return y + x if self.residual else y


class HgStage(NamedTuple):
    c_in: int
    c_mid: int
    c_out: int
    blocks: int
    light: bool  # light layers with 5x5 kernels; otherwise ordinary 3x3 layers
    layers: int


# variant -> (stem middle width, stem output width), the four stages
HGNETS: dict[str, tuple[tuple[int, int], tuple[HgStage, HgStage, HgStage, HgStage]]] = {
    "b0": ((16, 16), (
        HgStage(16, 16, 64, 1, False, 3), HgStage(64, 32, 256, 1, False, 3),
        HgStage(256, 64, 512, 2, True, 3), HgStage(512, 128, 1024, 1, True, 3),
    )),
    "b2": ((24, 32), (
        HgStage(32, 32, 96, 1, False, 4), HgStage(96, 64, 384, 1, False, 4),
        HgStage(384, 128, 768, 3, True, 4), HgStage(768, 256, 1536, 1, True, 4),
    )),
    "b4": ((32, 48), (
        HgStage(48, 48, 128, 1, False, 6), HgStage(128, 96, 512, 1, False, 6),
        HgStage(512, 192, 1024, 3, True, 6), HgStage(1024, 384, 2048, 1, True, 6),
    )),
    "b5": ((32, 64), (
        HgStage(64, 64, 128, 1, False, 6), HgStage(128, 128, 512, 2, False, 6),
        HgStage(512, 256, 1024, 5, True, 6), HgStage(1024, 512, 2048, 2, True, 6),
    )),
}


class Backbone(nn.Module):
    """HGNetv2-B0, B2, B4 or B5 without classifier; returns the stride 8, 16 and 32 features.

    Every stage but the first starts with a depthwise stride-2 convolution. ``channels`` holds the
    widths of the three outputs.
    """

    def __init__(self, variant: str, affine: bool) -> None:
        super().__init__()
        (mid, out), stages = HGNETS[variant]
        self.stem = Stem(mid, out, affine)
        self.stage1, self.stage2, self.stage3, self.stage4 = (
            self._stage(stage, index > 0, affine) for index, stage in enumerate(stages)
        )
        self.channels = tuple(stage.c_out for stage in stages[1:])

    @staticmethod
    def _stage(stage: HgStage, down: bool, affine: bool) -> nn.Sequential:
        kernel = 5 if stage.light else 3
        modules: list[nn.Module] = []
        if down:
            modules.append(HgUnit(stage.c_in, stage.c_in, 3, 2, relu=False, groups=stage.c_in))
        for index in range(stage.blocks):
            c_in = stage.c_in if index == 0 else stage.c_out
            modules.append(
                HgBlock(c_in, stage.c_mid, stage.c_out, stage.layers, kernel, stage.light, index > 0, affine)
            )
        return nn.Sequential(*modules)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s3 = self.stage2(self.stage1(self.stem(images)))
        s4 = self.stage3(s3)
        s5 = self.stage4(s4)
        return s3, s4, s5


class CspPath(nn.Module):
    """A 1x1 convolution followed by ``depth`` re-parameterisable blocks, plus a second 1x1 convolution."""

    def __init__(self, c_in: int, channels: int, depth: int) -> None:
        super().__init__()
        self.main = nn.Sequential(
            ConvBN(c_in, channels, 1, act=nn.SiLU), *(RepBlock(channels) for _ in range(depth))
        )
        self.bypass = ConvBN(c_in, channels, 1, act=nn.SiLU)

    def forward(self, x: Tensor) -> Tensor:
        return self.main(x) + self.bypass(x)


class GelanFusion(nn.Module):
    """Fuses two maps of ``dim`` channels (GELAN, arXiv 2402.13616).

    The entry keeps all ``2 * dim`` channels; its second half runs through a chain of two modules
    of width ``hidden``, and the closing convolution sees the entry output and both modules.
    """

    def __init__(self, dim: int, hidden: int, depth: int) -> None:
        super().__init__()
        self.entry = ConvBN(2 * dim, 2 * dim, 1, act=nn.SiLU)
        self.stage1 = nn.Sequential(CspPath(dim, hidden, depth), ConvBN(hidden, hidden, 3, act=nn.SiLU))
        self.stage2 = nn.Sequential(CspPath(hidden, hidden, depth), ConvBN(hidden, hidden, 3, act=nn.SiLU))
        self.out = ConvBN(2 * dim + 2 * hidden, dim, 1, act=nn.SiLU)

    def forward(self, first: Tensor, second: Tensor) -> Tensor:
        x = self.entry(torch.cat([first, second], dim=1))
        s1 = self.stage1(x[:, x.shape[1] // 2 :])
        s2 = self.stage2(s1)
        return self.out(torch.cat([x, s1, s2], dim=1))


def feed_forward(dim: int, hidden: int, act: type[nn.Module] = nn.ReLU) -> nn.Sequential:
    """Two linear maps with an activation between them."""
    return nn.Sequential(nn.Linear(dim, hidden), act(), nn.Linear(hidden, dim))


def mlp3(dim: int, out: int, act: type[nn.Module] = nn.ReLU) -> nn.Sequential:
    """Three linear maps, the first two of width ``dim`` and each followed by an activation."""
    return nn.Sequential(nn.Linear(dim, dim), act(), nn.Linear(dim, dim), act(), nn.Linear(dim, out))


def box_mlp(dim: int, act: type[nn.Module] = nn.ReLU) -> nn.Sequential:
    """Three-layer perceptron that predicts the four box values."""
    return mlp3(dim, 4, act)


class EncoderLayer(nn.Module):
    """Post-norm transformer layer over the cells of one feature map, with an exact GELU.

    The positional encoding is added to the queries and keys of the attention, not to its values.
    """

    def __init__(self, dim: int, ffn_dim: int, num_heads: int) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = feed_forward(dim, ffn_dim, nn.GELU)
        self.norm2 = nn.LayerNorm(dim)
        self._encodings: dict[tuple[int, int, torch.device], Tensor] = {}  # of the latest size only

    def _encoding(self, rows: int, cols: int, dim: int, device: torch.device) -> Tensor:
        key = (rows, cols, device)
        if key not in self._encodings:
            self._encodings = {key: sincos_encoding(rows, cols, dim, device)}
        return self._encodings[key]

    def forward(self, x: Tensor, size: tuple[int, int]) -> Tensor:
        """``x [B, dim, rows, cols]``; ``size`` is its (rows, columns) as plain integers."""
        tokens = x.flatten(2).transpose(1, 2)
        placed = tokens + self._encoding(*size, x.shape[1], x.device)
        tokens = self.norm1(tokens + self.attention(placed, placed, tokens))
        tokens = self.norm2(tokens + self.ffn(tokens))
        return tokens.transpose(1, 2).unflatten(2, size)


class HybridEncoder(nn.Module):
    """Self-attention on the coarsest level, then top-down and bottom-up fusion at constant width.

    Takes two or three levels, finest first. List entry ``k`` of ``lateral`` and ``top_down`` belongs
    to the step that produces level ``top - 1 - k``; entry ``k`` of ``down`` and ``bottom_up`` to the
    step that produces level ``k + 1``.
    """

    def __init__(
        self, channels: tuple[int, ...], dim: int, ffn_dim: int, num_heads: int, hidden: int, depth: int
    ) -> None:
        super().__init__()
        steps = len(channels) - 1
        self.proj = nn.ModuleList(ConvBN(c, dim, 1) for c in channels)
        self.aifi = EncoderLayer(dim, ffn_dim, num_heads)
        self.lateral = nn.ModuleList(ConvBN(dim, dim, 1) for _ in range(steps))
        self.top_down = nn.ModuleList(GelanFusion(dim, hidden, depth) for _ in range(steps))
        self.down = nn.ModuleList(
            nn.Sequential(ConvBN(dim, dim, 1), ConvBN(dim, dim, 3, 2, groups=dim)) for _ in range(steps)
        )
        self.bottom_up = nn.ModuleList(GelanFusion(dim, hidden, depth) for _ in range(steps))

    def forward(self, features: tuple[Tensor, ...], coarse_size: tuple[int, int]) -> list[Tensor]:
        projected = [proj(x) for proj, x in zip(self.proj, features, strict=True)]
        current = self.aifi(projected[-1], coarse_size)
        laterals = []
        for lateral, fusion, finer in zip(self.lateral, self.top_down, reversed(projected[:-1]), strict=True):
            laterals.append(lateral(current))
            current = fusion(upsample(laterals[-1]), finer)
        outputs = [current]
        for down, fusion, lateral_map in zip(self.down, self.bottom_up, reversed(laterals), strict=True):
            current = fusion(down(current), lateral_map)
            outputs.append(current)
        return outputs


class Selection(NamedTuple):
    """The best encoder tokens, by descending score."""

    logits: Tensor  # [B, K, C]
    boxes: Tensor  # [B, K, 4], float32
    content: Tensor  # [B, K, d], without gradient


class QuerySelection(nn.Module):
    """Classifies every encoder token and turns the best ones into object queries.

    A token whose anchor is not valid enters as zeros. It still takes part in the ranking; if it is
    selected its box is ``(1, 1, 1, 1)`` and passes no gradient to the box head.
    """

    def __init__(self, dim: int, num_classes: int, act: type[nn.Module] = nn.ReLU) -> None:
        super().__init__()
        self.project = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.cls_head = nn.Linear(dim, num_classes)
        self.box_head = box_mlp(dim, act)

    def forward(self, memory: Tensor, anchors: Tensor, valid: Tensor, count: int) -> Selection:
        features = self.norm(self.project(memory * valid[:, None].to(memory.dtype)))
        logits = self.cls_head(features)
        top = logits.detach().amax(dim=-1).topk(count, dim=1).indices
        logits = logits.gather(1, top[..., None].expand(-1, -1, logits.shape[-1]))
        features = features.gather(1, top[..., None].expand(-1, -1, features.shape[-1]))
        boxes = (self.box_head(features).float() + logit(anchors[top])).sigmoid()
        boxes = torch.where(valid[top][..., None], boxes, torch.ones_like(boxes))
        return Selection(logits, boxes, features.detach())


def sample(maps: Tensor, points: Tensor, mode: str) -> Tensor:
    """Read ``maps [N, c, rows, cols]`` at normalised (x, y) ``points [N, T, P, 2]`` -> ``[N, c, T, P]``.

    The centre of cell ``i`` of a row lies at ``(i + 0.5) / cols``. "bilinear" interpolates between
    the four nearest centres and reads zeros outside the map; "discrete" reads the cell that
    contains the point, or the nearest cell of the border.
    """
    if mode == "bilinear":
        grid = 2 * points - 1
        return F.grid_sample(maps.to(points.dtype), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    rows, cols = maps.shape[-2:]
    # Clamped before and after the conversion: the integer value of NaN is arbitrary.
    column = (points[..., 0] * cols).floor().clamp(0, cols - 1).long().clamp(0, cols - 1)
    row = (points[..., 1] * rows).floor().clamp(0, rows - 1).long().clamp(0, rows - 1)
    cell = (row * cols + column).flatten(1)[:, None].expand(-1, maps.shape[1], -1)  # [N, c, T * P]
    return maps.flatten(2).gather(2, cell).unflatten(2, points.shape[1:3])


class DeformableAttention(nn.Module):
    """Multi-scale deformable cross-attention (arXiv 2010.04159) without value and output projection.

    Every head has ``points[l]`` sampling points on level ``l``. Head ``m`` reads channel group ``m``
    of the memory and writes the same group of the output; one softmax over all points of a head
    weights them. "discrete" sampling gives the offsets no gradient, so they are frozen.
    """

    def __init__(self, dim: int, num_heads: int, points: tuple[int, ...], mode: str) -> None:
        super().__init__()
        self.num_heads, self.points, self.mode = num_heads, points, mode
        total = sum(points)
        self.offsets = nn.Linear(dim, num_heads * total * 2)
        self.weights = nn.Linear(dim, num_heads * total)
        # An offset of n, the number of points of the level, reaches the border of the reference box.
        reach = torch.tensor([0.5 / n for n in points for _ in range(n)], dtype=torch.float32)
        self.register_buffer("scale", reach[:, None], persistent=False)
        if mode == "discrete":
            self.offsets.requires_grad_(False)

    def locations(self, query: Tensor, ref: Tensor) -> Tensor:
        """Normalised (x, y) of all sampling points, float32 ``[B, T, M, P, 2]``; ``ref [B, T, 4]`` is cxcywh."""
        offsets = self.offsets(query).float().unflatten(-1, (self.num_heads, -1, 2))
        ref = ref.float()[:, :, None, None]
        return ref[..., :2] + offsets * self.scale * ref[..., 2:]

    def forward(self, query: Tensor, ref: Tensor, memory: Tensor, level_sizes: LevelSizes) -> Tensor:
        """``query [B, T, d]``, ``memory [B, N, d]`` with the tokens of all levels in order -> ``[B, T, d]``."""
        heads = self.num_heads
        # Heads become batch entries: [B * M, ...].
        locations = self.locations(query, ref).transpose(1, 2).flatten(0, 1)  # [B * M, T, P, 2]
        weights = self.weights(query).unflatten(-1, (heads, -1)).softmax(dim=-1)
        weights = weights.transpose(1, 2).flatten(0, 1)[:, None]  # [B * M, 1, T, P]
        levels = memory.transpose(1, 2).split([rows * cols for rows, cols in level_sizes], dim=2)  # [B, d, n_l]
        sampled = []
        for level, size, points in zip(levels, level_sizes, locations.split(self.points, dim=2), strict=True):
            maps = level.unflatten(1, (heads, -1)).flatten(0, 1).unflatten(2, size)  # [B * M, d / M, rows, cols]
            sampled.append(sample(maps, points, self.mode))
        attended = (torch.cat(sampled, dim=-1) * weights).sum(dim=-1)  # [B * M, d / M, T]
        return attended.unflatten(0, (-1, heads)).flatten(1, 2).transpose(1, 2)


class Gate(nn.Module):
    """Mixes two inputs with one learned sigmoid gate per channel and input (D-FINE, arXiv 2410.13842)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(2 * dim, 2 * dim)

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        g1, g2 = self.linear(torch.cat([x1, x2], dim=-1)).sigmoid().chunk(2, dim=-1)
        return g1 * x1 + g2 * x2


class DecoderLayer(nn.Module):
    """Self-attention, deformable cross-attention joined through a gate, feed-forward network; post-norm."""

    def __init__(
        self, dim: int, ffn_dim: int, num_heads: int, points: tuple[int, ...], sampling: str,
        act: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attention = DeformableAttention(dim, num_heads, points, sampling)
        self.gate = Gate(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = feed_forward(dim, ffn_dim, act)
        self.norm3 = nn.LayerNorm(dim)

    def forward(
        self, h: Tensor, pos: Tensor, ref: Tensor, memory: Tensor, level_sizes: LevelSizes, allowed: Tensor | None
    ) -> Tensor:
        x = h + pos
        h = self.norm1(h + self.self_attention(x, x, h, allowed))
        h = self.norm2(self.gate(h, self.cross_attention(h + pos, ref, memory, level_sizes)))
        return self.norm3((h + self.ffn(h)).clamp(-FEATURE_LIMIT, FEATURE_LIMIT))


class QualityHead(nn.Sequential):
    """One scalar per query from the sharpness of its four edge distributions; it is added to all class logits."""

    def __init__(self, act: type[nn.Module] = nn.ReLU) -> None:
        super().__init__(nn.Linear(4 * (QUALITY_TOP + 1), QUALITY_HIDDEN), act(), nn.Linear(QUALITY_HIDDEN, 1))

    @staticmethod
    def features(dist_logits: Tensor) -> Tensor:
        """``[..., 4, Q]`` -> float32 ``[..., 20]``: per edge the largest probabilities, descending, and their mean."""
        top = dist_logits.float().softmax(dim=-1).topk(QUALITY_TOP, dim=-1).values
        return torch.cat((top, top.mean(dim=-1, keepdim=True)), dim=-1).flatten(-2)

    def forward(self, dist_logits: Tensor) -> Tensor:  # type: ignore[override]
        return super().forward(self.features(dist_logits))


def dist_mlp(dim: int, bins: int, act: type[nn.Module] = nn.ReLU) -> nn.Sequential:
    """Three-layer perceptron that predicts the ``bins + 1`` logits of each of the four edges."""
    return mlp3(dim, 4 * (bins + 1), act)


class DecoderOutput(NamedTuple):
    """Outputs of all ``L`` decoder layers; ``logits`` holds the last layer only in evaluation mode."""

    logits: Tensor  # [L or 1, B, T, C], quality term included
    boxes: Tensor  # [L, B, T, 4], float32, normalised cxcywh
    corners: Tensor  # [B, T, 4], float32, normalised xyxy of the last layer
    dist_logits: Tensor  # [L, B, T, 4, Q], float32, accumulated over the layers
    pre_boxes: Tensor  # [B, T, 4], float32, the initial box
    pre_logits: Tensor | None  # [B, T, C], class head of layer 1 without quality term; training only


class Decoder(nn.Module):
    """Predicts an initial box after the first layer and refines its edges layer by layer.

    Class, distribution and quality head exist once per layer; the box head and the positional MLP
    once. Every layer's box is decoded from the detached initial box and the layer's own offsets,
    and is the reference of the next layer.
    """

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        num_layers: int,
        points: tuple[int, ...],
        sampling: str,
        num_classes: int,
        bins: int,
        act: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        self.pos_mlp = nn.Sequential(nn.Linear(4, 2 * dim), act(), nn.Linear(2 * dim, dim))  # no output activation
        self.layers = nn.ModuleList(
            DecoderLayer(dim, ffn_dim, num_heads, points, sampling, act) for _ in range(num_layers)
        )
        self.cls_heads = nn.ModuleList(nn.Linear(dim, num_classes) for _ in range(num_layers))
        self.dist_heads = nn.ModuleList(dist_mlp(dim, bins, act) for _ in range(num_layers))
        self.quality_heads = nn.ModuleList(QualityHead(act) for _ in range(num_layers))
        self.box_head = box_mlp(dim, act)

    def forward(
        self,
        content: Tensor,
        ref: Tensor,
        memory: Tensor,
        level_sizes: LevelSizes,
        table: Tensor,
        allowed: Tensor | None = None,
    ) -> DecoderOutput:
        """``ref [B, T, 4]`` must not carry gradient; ``table`` is the weighting function."""
        h, previous = content, content
        dist = torch.zeros((*ref.shape[:2], 4, table.shape[0]), dtype=torch.float32, device=ref.device)
        base = pre_boxes = ref
        pre_logits = None
        last = len(self.layers) - 1
        logits, boxes, dists = [], [], []
        for index, layer in enumerate(self.layers):
            pos = self.pos_mlp(ref).clamp(-POS_LIMIT, POS_LIMIT)
            h = layer(h, pos, ref, memory, level_sizes, allowed)
            if index == 0:
                pre_boxes = (self.box_head(h).float() + logit(ref)).sigmoid()
                base = pre_boxes.detach()
                if self.training:
                    pre_logits = self.cls_heads[0](h)
                head_input = h
            else:
                head_input = h + previous.detach()
            dist = dist + self.dist_heads[index](head_input).float().unflatten(-1, (4, -1))
            corners = decode_corners(base, edge_offsets(dist, table))
            box = corners_to_boxes(corners)
            if self.training or index == last:
                logits.append(self.cls_heads[index](h) + self.quality_heads[index](dist))
            boxes.append(box)
            dists.append(dist)
            ref = box.detach()
            previous = h
        return DecoderOutput(
            torch.stack(logits), torch.stack(boxes), corners, torch.stack(dists), pre_boxes, pre_logits
        )


def _uniform(tensor: Tensor, bound: float) -> None:
    nn.init.uniform_(tensor, -bound, bound)


@torch.no_grad()
def init_parameters(net: DfineNet) -> None:
    """Initialisation for training from scratch; the paper starts from a pretrained backbone.

    "Default" below means uniform in ``+-1 / sqrt(fan_in)``.
    """
    for module in net.modules():
        if isinstance(module, nn.Linear):  # default weight and bias unless changed below
            _uniform(module.weight, 1 / math.sqrt(module.in_features))
            _uniform(module.bias, 1 / math.sqrt(module.in_features))
        elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
            module.reset_parameters()
        elif isinstance(module, ScalarAffine):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    for module in net.modules():
        if isinstance(module, MultiHeadAttention):
            for linear in (module.query, module.key, module.value):  # as one joint matrix of shape 3d x d
                _uniform(linear.weight, math.sqrt(6 / (4 * linear.in_features)))
            for linear in (module.query, module.key, module.value, module.out):
                nn.init.zeros_(linear.bias)
    for module in net.backbone.modules():
        if isinstance(module, nn.Conv2d):  # no zero weight in the last norm of a block: the ReLU after it would die
            fan_out = module.kernel_size[0] ** 2 * module.out_channels / module.groups
            nn.init.normal_(module.weight, std=math.sqrt(2 / fan_out))
    for module in net.encoder.modules():
        if isinstance(module, nn.Conv2d):
            _uniform(module.weight, 1 / math.sqrt(module.in_channels * module.kernel_size[0] ** 2 / module.groups))
    for proj in net.dec_proj:
        nn.init.xavier_uniform_(proj.conv.weight)

    decoder = net.decoder
    nn.init.xavier_uniform_(net.selection.project.weight)
    for head in (net.selection.cls_head, *decoder.cls_heads):
        nn.init.constant_(head.bias, PRIOR_LOGIT)
    # Boxes start as the anchors and references, distributions uniform, quality terms at 0.
    for head in (net.selection.box_head, decoder.box_head, *decoder.dist_heads, *decoder.quality_heads):
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
    for linear in (decoder.pos_mlp[0], decoder.pos_mlp[2]):
        nn.init.xavier_uniform_(linear.weight)
    first = decoder.layers[0]
    nn.init.xavier_uniform_(first.ffn[0].weight)
    nn.init.xavier_uniform_(first.ffn[2].weight)
    nn.init.zeros_(first.gate.linear.weight)  # every gate value starts at 0.5
    nn.init.zeros_(first.gate.linear.bias)
    attention = first.cross_attention
    nn.init.zeros_(attention.offsets.weight)
    attention.offsets.bias.copy_(initial_offsets(attention.num_heads, attention.points).flatten())
    nn.init.zeros_(attention.weights.weight)
    nn.init.zeros_(attention.weights.bias)
    for layer in decoder.layers[1:]:  # all layers start with the values of the first
        layer.load_state_dict(first.state_dict())
    nn.init.normal_(net.label_table.weight)
    net.label_table.weight[net.num_classes].zero_()


def _check_params(cfg: dict[str, Any]) -> None:
    validate.choice("backbone", cfg["backbone"], tuple(HGNETS))
    validate.boolean("scalar_affine", cfg["scalar_affine"])
    if validate.integer("feature_levels", cfg["feature_levels"], minimum=2) > len(STRIDES):
        raise ValueError(f"feature_levels must be 2 or {len(STRIDES)}, got {cfg['feature_levels']!r}")
    heads = validate.integer("num_heads", cfg["num_heads"], minimum=1)
    for key in ("encoder_dim", "hidden_dim"):
        if validate.integer(key, cfg[key], minimum=1) % 4 or cfg[key] % heads:
            raise ValueError(f"{key} must be a multiple of 4 and of num_heads = {heads}, got {cfg[key]}")
    for key in ("encoder_ffn_dim", "ffn_dim", "gelan_dim", "gelan_depth", "num_decoder_layers", "num_queries"):
        validate.integer(key, cfg[key], minimum=1)
    points = cfg["sampling_points"]
    if not isinstance(points, (list, tuple)) or len(points) != cfg["feature_levels"]:
        raise ValueError(
            f"sampling_points must be {cfg['feature_levels']} integers, one per feature level, got {points!r}"
        )
    for value in points:
        validate.integer("sampling_points", value, minimum=1)
    validate.choice("sampling", cfg["sampling"], ("bilinear", "discrete"))
    check_fdr(cfg)
    validate.integer("dn_queries", cfg["dn_queries"], minimum=0)
    validate.probability("dn_label_noise", cfg["dn_label_noise"])
    if validate.positive("dn_box_noise", cfg["dn_box_noise"]) > 1:
        raise ValueError(f"dn_box_noise must be at most 1, got {cfg['dn_box_noise']!r}")


def check_fdr(cfg: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` for invalid keys of the weighting function."""
    if validate.integer("fdr_bins", cfg["fdr_bins"], minimum=4) % 2:
        raise ValueError(f"fdr_bins must be even, got {cfg['fdr_bins']}")
    validate.positive("fdr_a", cfg["fdr_a"])
    validate.positive("fdr_c", cfg["fdr_c"])


class DfineNet(nn.Module):
    """D-FINE detector.

    ``cfg`` holds ``[model.params]``; keys missing from it take the values of
    ``NETWORK_DEFAULTS``, keys of other parts of the family are not looked at.

    ``forward(images [B, 3, H, W])`` returns ``{"logits": [B, K, C], "boxes": [B, K, 4]}``
    of the last decoder layer, the boxes as xyxy pixels clipped to the input; a box may be
    empty. ``H`` and ``W`` must be positive multiples of 32. ``K`` is ``num_queries``, or the
    number of encoder tokens if that is smaller.

    In training mode there is a third entry ``"train"`` for the criterion, whose boxes
    are normalised cxcywh. ``T = D + K``; the ``D`` denoising slots, built from
    ``targets``, come first::

        size         [2]              (H, W), float32
        dec_logits   [L, B, T, C]     all decoder layers
        dec_boxes    [L, B, T, 4]
        enc_logits   [B, K, C]        selected encoder tokens
        enc_boxes    [B, K, 4]
        pre_logits   [B, T, C]        class head of the first layer, without quality term
        pre_boxes    [B, T, 4]        the initial boxes
        dist_logits  [L, B, T, 4, Q]  edge distributions (left, top, right, bottom), Q = fdr_bins + 1
        dn_groups    []               number of denoising groups, int64

    The state holds the parameters and the batch-norm statistics only. ``fdr_a`` and
    ``fdr_scale`` are copies of two configuration values that are stored with the weights,
    never trained and never read; loading a state checks them against the configuration.
    Row ``C`` of ``label_table`` is the content of padding slots and stays zero.

    ``decoder_activation`` is not a configuration key of this family: "relu" is D-FINE, and "silu"
    is for a family that trains this network as DEIM does (:data:`DECODER_ACTIVATIONS`). It changes
    no parameter, no name and no initial value.
    """

    def __init__(
        self, num_classes: int, cfg: dict[str, Any] | None = None, decoder_activation: str = "relu"
    ) -> None:
        super().__init__()
        cfg = {**NETWORK_DEFAULTS, **(cfg or {})}
        validate.integer("num_classes", num_classes, minimum=1)
        _check_params(cfg)
        act = DECODER_ACTIVATIONS[validate.choice("decoder_activation", decoder_activation, tuple(DECODER_ACTIVATIONS))]
        dim, encoder_dim, heads = cfg["hidden_dim"], cfg["encoder_dim"], cfg["num_heads"]
        self.num_classes = num_classes
        self.num_queries = cfg["num_queries"]
        self.feature_levels = cfg["feature_levels"]
        self.dn_queries = cfg["dn_queries"]
        self.dn_label_noise = cfg["dn_label_noise"]
        self.dn_box_noise = cfg["dn_box_noise"]
        self.backbone = Backbone(cfg["backbone"], cfg["scalar_affine"])
        self.encoder = HybridEncoder(
            self.backbone.channels[-self.feature_levels :], encoder_dim, cfg["encoder_ffn_dim"], heads,
            cfg["gelan_dim"], cfg["gelan_depth"],
        )
        # Only where the encoder and the decoder differ in width.
        self.dec_proj = nn.ModuleList(
            ConvBN(encoder_dim, dim, 1) for _ in range(self.feature_levels if encoder_dim != dim else 0)
        )
        self.selection = QuerySelection(dim, num_classes, act)
        # Content of the denoising queries; the last row is that of padding slots.
        self.label_table = nn.Embedding(num_classes + 1, dim, padding_idx=num_classes)
        self.decoder = Decoder(
            dim, cfg["ffn_dim"], heads, cfg["num_decoder_layers"], tuple(cfg["sampling_points"]), cfg["sampling"],
            num_classes, cfg["fdr_bins"], act,
        )
        self.fdr_a = nn.Parameter(torch.tensor([float(cfg["fdr_a"])]), requires_grad=False)
        self.fdr_scale = nn.Parameter(torch.tensor([1 / cfg["fdr_c"]]), requires_grad=False)
        self._constants = {"fdr_a": float(cfg["fdr_a"]), "fdr_scale": 1 / cfg["fdr_c"]}
        table = weighting_function(cfg["fdr_bins"], cfg["fdr_a"], cfg["fdr_c"])
        self.register_buffer("table", table, persistent=False)
        init_parameters(self)

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False) -> Any:
        """Also checks the two stored constants of the weighting function against the configuration."""
        for name, expected in self._constants.items():
            stored = state_dict.get(name)
            if stored is not None and not abs(float(stored) - expected) <= CONSTANT_TOLERANCE * abs(expected):
                raise ValueError(
                    f"the state was saved with {name} = {float(stored):g}, but the configuration gives {expected:g}"
                )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, images: Tensor, targets: list[dict] | None = None) -> dict[str, Any]:
        check_images(images)
        batch, _, height, width = (int(n) for n in images.shape)  # plain integers also while tracing
        if self.training and batch * (height // MAX_STRIDE) * (width // MAX_STRIDE) <= 1:
            raise ValueError(
                f"cannot train on input size {height}x{width} with batch size {batch}: batch normalisation "
                f"needs more than one value per channel at stride {MAX_STRIDE}"
            )
        if self.training and targets is not None and len(targets) != batch:
            raise ValueError(f"got {batch} images but {len(targets)} targets")
        level_sizes = [(height // stride, width // stride) for stride in STRIDES[-self.feature_levels :]]
        features = self.encoder(self.backbone(images)[-self.feature_levels :], level_sizes[-1])
        if len(self.dec_proj) > 0:
            features = [proj(x) for proj, x in zip(self.dec_proj, features, strict=True)]
        memory = torch.cat([x.flatten(2).transpose(1, 2) for x in features], dim=1)  # [B, N, d]
        num_queries = min(self.num_queries, sum(rows * cols for rows, cols in level_sizes))
        anchors, valid = make_anchors(level_sizes, images.device)
        selected = self.selection(memory, anchors, valid, num_queries)

        content, ref, allowed, groups = selected.content, selected.boxes.detach(), None, 0
        if self.training and targets is not None:
            denoising = build_denoising(
                targets,
                (height, width),
                self.num_classes,
                self.dn_queries,
                self.dn_label_noise,
                self.dn_box_noise,
                images.device,
            )
            if denoising.layout.groups > 0:
                groups = denoising.layout.groups
                content = torch.cat([self.label_table(denoising.labels), content], dim=1)
                ref = torch.cat([denoising.boxes, ref], dim=1)
                allowed = attention_mask(denoising.layout, num_queries)[None]

        out = self.decoder(content, ref, memory, level_sizes, self.table, allowed)
        pixels = out.corners[:, -num_queries:] * out.corners.new_tensor([width, height, width, height])
        raw: dict[str, Any] = {
            "logits": out.logits[-1, :, -num_queries:],
            "boxes": clip_boxes(pixels, (height, width)),
        }
        if self.training:
            raw["train"] = {
                "size": out.boxes.new_tensor([height, width]),
                "dec_logits": out.logits,
                "dec_boxes": out.boxes,
                "enc_logits": selected.logits,
                "enc_boxes": selected.boxes,
                "pre_logits": out.pre_logits,
                "pre_boxes": out.pre_boxes,
                "dist_logits": out.dist_logits,
                "dn_groups": torch.tensor(groups, dtype=torch.int64, device=images.device),
            }
        return raw
