"""RT-DETRv2 network: ResNet backbone, hybrid encoder, query selection and deformable decoder.

Follows RT-DETR (arXiv 2304.08069) and RT-DETRv2 (arXiv 2407.17140). They leave much of the
graph open; the parts they take from DETR (arXiv 2005.12872), Deformable DETR (arXiv
2010.04159) and DINO (arXiv 2203.03605) follow those papers. What no paper fixes, such as the
positional query, the input projections and most of the initialisation, is a design choice.

Boxes inside the network are ``(cx, cy, w, h)`` divided by the input width and height. Box
arithmetic is done in float32 also under autocast.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from libretensor.boxes import clip_boxes, cxcywh_to_xyxy
from libretensor.models import validate
from libretensor.models.grid import STRIDES, build_grid
from libretensor.models.layers import MAX_STRIDE, PRIOR_LOGIT, check_images, upsample
from libretensor.models.rtdetrv2.denoise import attention_mask, build_denoising

# RT-DETRv2-S values
NETWORK_DEFAULTS: dict[str, Any] = {
    "backbone_depth": 18,
    "backbone_variant": "d",
    "backbone_width": 64,
    "hidden_dim": 256,
    "ffn_dim": 1024,
    "num_heads": 8,
    "fusion_blocks": 3,
    "fusion_expansion": 0.5,
    "num_decoder_layers": 3,
    "num_queries": 300,
    "sampling_points": [4, 4, 4],
    "sampling": "bilinear",
    "dn_queries": 200,
    "dn_label_noise": 0.5,
    "dn_box_noise": 1.0,
}

LOGIT_EPS = 1e-5
ANCHOR_SIZE = 0.05  # normalised side of the anchors of the finest level; doubles per level
PE_TEMPERATURE = 10000.0

LevelSizes = list[tuple[int, int]]  # (rows, columns) per level


def logit(x: Tensor) -> Tensor:
    """Inverse sigmoid in float32, clamped to about +-11.5."""
    x = x.float().clamp(0.0, 1.0)
    return (x.clamp(min=LOGIT_EPS) / (1.0 - x).clamp(min=LOGIT_EPS)).log()


def sincos_encoding(rows: int, cols: int, dim: int, device: torch.device | str | None = None) -> Tensor:
    """Encoding of the integer cell indices of a map -> ``[rows * cols, dim]``, row-major.

    A quarter of the channels each for sin(column), cos(column), sin(row) and cos(row).
    """
    quarter = dim // 4
    exponent = torch.arange(quarter, dtype=torch.float32, device=device) / quarter
    omega = PE_TEMPERATURE**-exponent
    x = (torch.arange(cols, dtype=torch.float32, device=device)[:, None] * omega).repeat(rows, 1)
    y = (torch.arange(rows, dtype=torch.float32, device=device)[:, None] * omega).repeat_interleave(cols, dim=0)
    return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=-1)


def make_anchors(level_sizes: LevelSizes, size: tuple[int, int], device: torch.device | str | None = None) -> Tensor:
    """One normalised cxcywh box per token, centred on its cell -> ``[N, 4]``."""
    height, width = size
    grid = build_grid(level_sizes, device=device)
    side = ANCHOR_SIZE * grid.strides / STRIDES[0]
    return torch.stack((grid.centres[:, 0] / width, grid.centres[:, 1] / height, side, side), dim=-1)


class ConvBN(nn.Sequential):
    """Convolution without bias, batch normalisation, activation (none by default)."""

    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1, act: type[nn.Module] = nn.Identity) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride, padding=(kernel - 1) // 2, bias=False)
        self.norm = nn.BatchNorm2d(c_out)
        self.act = act()


class BasicBlock(nn.Module):
    """Two 3x3 convolutions with a shortcut, which is a projection in the down-sampling blocks."""

    expansion = 1  # output channels per inner channel

    def __init__(self, c_in: int, c_out: int, stride: int, variant: str) -> None:
        super().__init__()
        self.conv1 = ConvBN(c_in, c_out, 3, stride, nn.ReLU)
        self.conv2 = ConvBN(c_out, c_out, 3)
        if stride == 1:
            self.shortcut = nn.Identity()
        elif variant == "d":
            self.shortcut = nn.Sequential(nn.AvgPool2d(2, 2), ConvBN(c_in, c_out, 1))
        else:
            self.shortcut = ConvBN(c_in, c_out, 1, stride)

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.conv2(self.conv1(x)) + self.shortcut(x))


class Bottleneck(nn.Module):
    """1x1, 3x3 and 1x1 convolution with a shortcut; the output has four times the inner width ``c_mid``.

    The shortcut is a projection where the width or the size of the map changes. A down-sampling
    block halves the map in the 3x3 convolution in variant "d" (arXiv 1812.01187) and in the first
    convolution in variant "a".
    """

    expansion = 4

    def __init__(self, c_in: int, c_mid: int, stride: int, variant: str) -> None:
        super().__init__()
        c_out = self.expansion * c_mid
        first, second = (1, stride) if variant == "d" else (stride, 1)
        self.conv1 = ConvBN(c_in, c_mid, 1, first, nn.ReLU)
        self.conv2 = ConvBN(c_mid, c_mid, 3, second, nn.ReLU)
        self.conv3 = ConvBN(c_mid, c_out, 1)
        if stride == 1 and c_in == c_out:
            self.shortcut = nn.Identity()
        elif stride == 1 or variant != "d":
            self.shortcut = ConvBN(c_in, c_out, 1, stride)
        else:
            self.shortcut = nn.Sequential(nn.AvgPool2d(2, 2), ConvBN(c_in, c_out, 1))

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.conv3(self.conv2(self.conv1(x))) + self.shortcut(x))


# depth -> residual block and number of blocks in the four stages (arXiv 1512.03385)
RESNETS: dict[int, tuple[type[BasicBlock] | type[Bottleneck], tuple[int, int, int, int]]] = {
    18: (BasicBlock, (2, 2, 2, 2)),
    34: (BasicBlock, (3, 4, 6, 3)),
    50: (Bottleneck, (3, 4, 6, 3)),
}


class Backbone(nn.Module):
    """ResNet-18, 34 or 50 without classifier; returns the stride 8, 16 and 32 features.

    Variant "a" is the original network (arXiv 1512.03385); "d" has a stem of three 3x3
    convolutions and average pooling in the down-sampling shortcuts (arXiv 1812.01187).
    ``channels`` holds the widths of the three outputs.
    """

    def __init__(self, width: int, variant: str, depth: int) -> None:
        super().__init__()
        block, counts = RESNETS[depth]
        if variant == "d":
            self.stem = nn.Sequential(
                ConvBN(3, width // 2, 3, 2, nn.ReLU),
                ConvBN(width // 2, width // 2, 3, 1, nn.ReLU),
                ConvBN(width // 2, width, 3, 1, nn.ReLU),
            )
        else:
            self.stem = ConvBN(3, width, 7, 2, nn.ReLU)
        self.pool = nn.MaxPool2d(3, 2, padding=1)
        outputs = [width * block.expansion * 2**k for k in range(4)]
        self.stage1 = self._stage(block, width, width, counts[0], 1, variant)
        self.stage2 = self._stage(block, outputs[0], 2 * width, counts[1], 2, variant)
        self.stage3 = self._stage(block, outputs[1], 4 * width, counts[2], 2, variant)
        self.stage4 = self._stage(block, outputs[2], 8 * width, counts[3], 2, variant)
        self.channels = (outputs[1], outputs[2], outputs[3])

    @staticmethod
    def _stage(
        block: type[BasicBlock] | type[Bottleneck], c_in: int, width: int, count: int, stride: int, variant: str
    ) -> nn.Sequential:
        """``count`` blocks of inner width ``width``; the first one takes ``c_in`` channels and the stride."""
        c_out = width * block.expansion
        return nn.Sequential(
            block(c_in, width, stride, variant), *(block(c_out, width, 1, variant) for _ in range(count - 1))
        )

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s3 = self.stage2(self.stage1(self.pool(self.stem(images))))
        s4 = self.stage3(s3)
        s5 = self.stage4(s4)
        return s3, s4, s5


class RepBlock(nn.Module):
    """Sum of a 3x3 and a 1x1 convolution, each batch-normalised, then SiLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv3 = ConvBN(channels, channels, 3)
        self.conv1 = ConvBN(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.conv3(x) + self.conv1(x))


class Fusion(nn.Module):
    """Fuses the propagated and the lateral map, each with ``dim`` channels, into one.

    The closing convolution exists only where the inner width ``hidden`` differs from ``dim``.
    """

    def __init__(self, dim: int, hidden: int, blocks: int) -> None:
        super().__init__()
        self.main_entry = ConvBN(2 * dim, hidden, 1, act=nn.SiLU)
        self.blocks = nn.Sequential(*(RepBlock(hidden) for _ in range(blocks)))
        self.bypass = ConvBN(2 * dim, hidden, 1, act=nn.SiLU)
        self.expand = ConvBN(hidden, dim, 1, act=nn.SiLU) if hidden != dim else nn.Identity()

    def forward(self, propagated: Tensor, lateral: Tensor) -> Tensor:
        x = torch.cat([propagated, lateral], dim=1)
        return self.expand(self.blocks(self.main_entry(x)) + self.bypass(x))


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention with a separate linear map, and bias, for query, key, value and output."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = math.sqrt(dim / num_heads)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def _split(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)  # [B, M, T, d / M]

    def forward(self, query: Tensor, key: Tensor, value: Tensor, allowed: Tensor | None = None) -> Tensor:
        """``allowed`` is bool ``[B, T_query, T_key]``; every row needs at least one True."""
        q, k, v = self._split(self.query(query)), self._split(self.key(key)), self._split(self.value(value))
        scores = q @ k.transpose(-2, -1) / self.scale
        if allowed is not None:
            scores = scores.masked_fill(~allowed[:, None], -torch.inf)
        return self.out((scores.softmax(dim=-1) @ v).transpose(1, 2).flatten(2))


def feed_forward(dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))


def box_mlp(dim: int) -> nn.Sequential:
    """Three-layer perceptron that predicts the four box values."""
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 4))


class EncoderLayer(nn.Module):
    """Post-norm transformer layer over the cells of one feature map."""

    def __init__(self, dim: int, ffn_dim: int, num_heads: int) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = feed_forward(dim, ffn_dim)
        self.norm2 = nn.LayerNorm(dim)
        self._encodings: dict[tuple[int, int, torch.device], Tensor] = {}

    def _encoding(self, rows: int, cols: int, dim: int, device: torch.device) -> Tensor:
        key = (rows, cols, device)
        if key not in self._encodings:
            self._encodings = {key: sincos_encoding(rows, cols, dim, device)}  # keeps the latest only
        return self._encodings[key]

    def forward(self, x: Tensor, size: tuple[int, int]) -> Tensor:
        """``size`` is the (rows, columns) of ``x`` as plain integers."""
        t = x.flatten(2).transpose(1, 2)
        q = t + self._encoding(*size, x.shape[1], x.device)
        t = self.norm1(t + self.attention(q, q, t))
        t = self.norm2(t + self.ffn(t))
        return t.transpose(1, 2).unflatten(2, size)


class HybridEncoder(nn.Module):
    """Self-attention on the coarsest level, then top-down and bottom-up fusion at constant width."""

    def __init__(
        self, channels: tuple[int, int, int], dim: int, ffn_dim: int, num_heads: int, hidden: int, blocks: int
    ) -> None:
        super().__init__()
        self.proj3, self.proj4, self.proj5 = (ConvBN(c, dim, 1) for c in channels)
        self.aifi = EncoderLayer(dim, ffn_dim, num_heads)
        self.lat5 = ConvBN(dim, dim, 1, act=nn.SiLU)
        self.td4 = Fusion(dim, hidden, blocks)
        self.lat4 = ConvBN(dim, dim, 1, act=nn.SiLU)
        self.td3 = Fusion(dim, hidden, blocks)
        self.down3 = ConvBN(dim, dim, 3, 2, nn.SiLU)
        self.bu4 = Fusion(dim, hidden, blocks)
        self.down4 = ConvBN(dim, dim, 3, 2, nn.SiLU)
        self.bu5 = Fusion(dim, hidden, blocks)

    def forward(self, s3: Tensor, s4: Tensor, s5: Tensor, coarse_size: tuple[int, int]) -> tuple[Tensor, ...]:
        p3, p4, p5 = self.proj3(s3), self.proj4(s4), self.proj5(s5)
        l5 = self.lat5(self.aifi(p5, coarse_size))
        l4 = self.lat4(self.td4(upsample(l5), p4))
        o3 = self.td3(upsample(l4), p3)
        o4 = self.bu4(self.down3(o3), l4)
        o5 = self.bu5(self.down4(o4), l5)
        return o3, o4, o5


class Selection(NamedTuple):
    """The best encoder tokens, by descending score."""

    logits: Tensor  # [B, K, C]
    boxes: Tensor  # [B, K, 4], float32
    content: Tensor  # [B, K, d], without gradient


class QuerySelection(nn.Module):
    """Classifies every encoder token and turns the best ones into object queries."""

    def __init__(self, dim: int, num_classes: int) -> None:
        super().__init__()
        self.project = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.cls_head = nn.Linear(dim, num_classes)
        self.box_head = box_mlp(dim)

    def forward(self, memory: Tensor, anchors: Tensor, count: int) -> Selection:
        features = self.norm(self.project(memory))
        logits = self.cls_head(features)
        top = logits.detach().amax(dim=-1).topk(count, dim=1).indices
        logits = logits.gather(1, top[..., None].expand(-1, -1, logits.shape[-1]))
        features = features.gather(1, top[..., None].expand(-1, -1, features.shape[-1]))
        boxes = (self.box_head(features).float() + logit(anchors[top])).sigmoid()
        return Selection(logits, boxes, features.detach())


def sample(values: Tensor, points: Tensor, mode: str) -> Tensor:
    """Read maps ``[N, c, rows, cols]`` at normalised (x, y) ``points [N, T, P, 2]`` -> ``[N, c, T, P]``.

    Cell centres lie at ``(i + 0.5) / cols``. "bilinear" interpolates, with zeros outside
    the map. "discrete" takes the cell that contains the point, or the nearest border cell.
    """
    if mode == "bilinear":
        return F.grid_sample(
            values.to(points.dtype), 2 * points - 1, mode="bilinear", padding_mode="zeros", align_corners=False
        )
    rows, cols = values.shape[-2:]
    # The second clamp only matters for NaN, whose integer value is arbitrary.
    i = (points[..., 0] * cols).floor().clamp(0, cols - 1).long().clamp(0, cols - 1)
    j = (points[..., 1] * rows).floor().clamp(0, rows - 1).long().clamp(0, rows - 1)
    index = (j * cols + i).flatten(1)[:, None].expand(-1, values.shape[1], -1)
    return values.flatten(2).gather(2, index).unflatten(2, points.shape[1:3])


class DeformableAttention(nn.Module):
    """Multi-scale deformable cross-attention with a separate number of sampling points per level."""

    def __init__(self, dim: int, num_heads: int, points: tuple[int, ...], mode: str) -> None:
        super().__init__()
        self.num_heads, self.points, self.mode = num_heads, points, mode
        total = sum(points)
        self.offsets = nn.Linear(dim, num_heads * total * 2)
        self.weights = nn.Linear(dim, num_heads * total)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        # An offset of n (the number of points of the level) reaches the border of the reference box.
        scale = [0.5 / n for n in points for _ in range(n)]
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32)[:, None], persistent=False)
        if mode == "discrete":  # rounding blocks the gradient
            self.offsets.requires_grad_(False)

    def locations(self, query: Tensor, ref: Tensor) -> Tensor:
        """Normalised (x, y) of all sampling points, float32 ``[B, T, M, P, 2]``."""
        offsets = self.offsets(query).float().unflatten(-1, (self.num_heads, -1, 2))
        ref = ref.float()[:, :, None, None]
        return ref[..., :2] + offsets * self.scale * ref[..., 2:]

    def forward(self, query: Tensor, ref: Tensor, memory: Tensor, level_sizes: LevelSizes) -> Tensor:
        heads = self.num_heads
        locations = self.locations(query, ref).transpose(1, 2).flatten(0, 1)  # [B * M, T, P, 2]
        weights = self.weights(query).unflatten(-1, (heads, -1)).softmax(dim=-1)
        weights = weights.transpose(1, 2).flatten(0, 1)[:, None]  # [B * M, 1, T, P]

        values = self.value(memory).transpose(1, 2)  # [B, d, N]
        levels = values.split([rows * cols for rows, cols in level_sizes], dim=2)
        sampled = []
        for level, size, points in zip(levels, level_sizes, locations.split(self.points, dim=2), strict=True):
            maps = level.unflatten(1, (heads, -1)).flatten(0, 1).unflatten(2, size)  # [B * M, d / M, rows, cols]
            sampled.append(sample(maps, points, self.mode))
        attended = (torch.cat(sampled, dim=-1) * weights).sum(dim=-1)  # [B * M, d / M, T]
        return self.out(attended.unflatten(0, (-1, heads)).flatten(1, 2).transpose(1, 2))


class DecoderLayer(nn.Module):
    """Self-attention, deformable cross-attention and feed-forward network, each followed by layer norm."""

    def __init__(self, dim: int, ffn_dim: int, num_heads: int, points: tuple[int, ...], sampling: str) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attention = DeformableAttention(dim, num_heads, points, sampling)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = feed_forward(dim, ffn_dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(
        self, h: Tensor, pos: Tensor, ref: Tensor, memory: Tensor, level_sizes: LevelSizes, allowed: Tensor | None
    ) -> Tensor:
        x = h + pos
        h = self.norm1(h + self.self_attention(x, x, h, allowed))
        h = self.norm2(h + self.cross_attention(h + pos, ref, memory, level_sizes))
        return self.norm3(h + self.ffn(h))


class Decoder(nn.Module):
    """Refines boxes and classes layer by layer; the layers share the heads and the positional MLP."""

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        num_layers: int,
        points: tuple[int, ...],
        sampling: str,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.pos_mlp = nn.Sequential(nn.Linear(4, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        self.layers = nn.ModuleList(
            DecoderLayer(dim, ffn_dim, num_heads, points, sampling) for _ in range(num_layers)
        )
        self.cls_head = nn.Linear(dim, num_classes)
        self.box_head = box_mlp(dim)

    def forward(
        self, content: Tensor, ref: Tensor, memory: Tensor, level_sizes: LevelSizes, allowed: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Logits ``[L, B, T, C]`` and normalised boxes ``[L, B, T, 4]`` (float32) of all layers.

        ``ref [B, T, 4]`` must not carry gradient.
        """
        h, live_prev = content, ref
        logits, boxes = [], []
        for layer in self.layers:
            h = layer(h, self.pos_mlp(ref), ref, memory, level_sizes, allowed)
            delta = self.box_head(h).float()
            # Same value as the refined box, but with gradient to the previous layer as well
            # ("look forward twice" in DINO).
            boxes.append((delta + logit(live_prev)).sigmoid())
            logits.append(self.cls_head(h))
            live_prev = (delta + logit(ref)).sigmoid()
            ref = live_prev.detach()
        return torch.stack(logits), torch.stack(boxes)


def initial_offsets(num_heads: int, points: tuple[int, ...]) -> Tensor:
    """Sampling offsets ``[M, P, 2]``: one direction per head, the rank of the point within its level as length."""
    angle = 2 * math.pi * torch.arange(num_heads, dtype=torch.float64) / num_heads
    direction = torch.stack((angle.cos(), angle.sin()), dim=-1)
    direction = direction / direction.abs().amax(dim=-1, keepdim=True)
    rank = torch.cat([torch.arange(1, n + 1) for n in points])
    return (direction[:, None] * rank[:, None]).float()


@torch.no_grad()
def init_parameters(net: Rtdetrv2Net) -> None:
    """Initialisation for training from scratch; the RT-DETR papers start from a pretrained backbone."""
    for module in net.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
            module.reset_parameters()
    for module in net.backbone.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, std=math.sqrt(2 / (module.kernel_size[0] ** 2 * module.out_channels)))
        elif isinstance(module, BasicBlock):
            nn.init.zeros_(module.conv2.norm.weight)  # the block starts as its shortcut (arXiv 1812.01187)
        elif isinstance(module, Bottleneck):
            nn.init.zeros_(module.conv3.norm.weight)
    for module in net.encoder.modules():
        if isinstance(module, nn.Conv2d):
            bound = 1 / math.sqrt(module.in_channels * module.kernel_size[0] ** 2)
            nn.init.uniform_(module.weight, -bound, bound)
    for heads in (net.selection, net.decoder):
        nn.init.constant_(heads.cls_head.bias, PRIOR_LOGIT)
        nn.init.zeros_(heads.box_head[-1].weight)  # boxes start as the anchors and references
    for layer in net.decoder.layers:
        attention = layer.cross_attention
        nn.init.zeros_(attention.offsets.weight)
        attention.offsets.bias.copy_(initial_offsets(attention.num_heads, attention.points).flatten())
        nn.init.zeros_(attention.weights.weight)
    nn.init.normal_(net.label_table.weight)


def _check_params(cfg: dict[str, Any]) -> None:
    depth = cfg["backbone_depth"]
    if isinstance(depth, bool) or not isinstance(depth, int) or depth not in RESNETS:
        raise ValueError(f"backbone_depth must be one of {', '.join(map(str, RESNETS))}, got {depth!r}")
    validate.choice("backbone_variant", cfg["backbone_variant"], ("d", "a"))
    if validate.integer("backbone_width", cfg["backbone_width"], minimum=8) % 2:
        raise ValueError(f"backbone_width must be even, got {cfg['backbone_width']}")
    heads = validate.integer("num_heads", cfg["num_heads"], minimum=1)
    dim = validate.integer("hidden_dim", cfg["hidden_dim"], minimum=8)
    if dim % 4 or dim % heads:
        raise ValueError(f"hidden_dim must be a multiple of 4 and of num_heads = {heads}, got {dim}")
    for key in ("ffn_dim", "fusion_blocks", "num_decoder_layers", "num_queries"):
        validate.integer(key, cfg[key], minimum=1)
    for key in ("fusion_expansion", "dn_box_noise"):
        if validate.positive(key, cfg[key]) > 1:
            raise ValueError(f"{key} must be at most 1, got {cfg[key]!r}")
    points = cfg["sampling_points"]
    if not isinstance(points, (list, tuple)) or len(points) != len(STRIDES):
        raise ValueError(f"sampling_points must be {len(STRIDES)} integers, one per level, got {points!r}")
    for value in points:
        validate.integer("sampling_points", value, minimum=1)
    validate.choice("sampling", cfg["sampling"], ("bilinear", "discrete"))
    validate.integer("dn_queries", cfg["dn_queries"], minimum=0)
    validate.probability("dn_label_noise", cfg["dn_label_noise"])


class Rtdetrv2Net(nn.Module):
    """RT-DETRv2 detector.

    ``cfg`` holds ``[model.params]``; keys missing from it take the values of
    ``NETWORK_DEFAULTS``, keys of other parts of the family are not looked at.

    ``forward(images [B, 3, H, W])`` returns ``{"logits": [B, K, C], "boxes": [B, K, 4]}``
    of the last decoder layer, the boxes as xyxy pixels clipped to the input. ``H`` and
    ``W`` must be positive multiples of 32. ``K`` is ``num_queries``, or the number of
    encoder tokens if that is smaller.

    In training mode there is a third entry ``"train"`` for the criterion, whose boxes
    are normalised cxcywh. ``T = D + K``; the ``D`` denoising slots, built from
    ``targets``, come first::

        size        [2]           (H, W), float32
        dec_logits  [L, B, T, C]  all decoder layers
        dec_boxes   [L, B, T, 4]
        enc_logits  [B, K, C]     selected encoder tokens
        enc_boxes   [B, K, 4]
        dn_slots    [B]           valid denoising slots per image, int64
        dn_ignore   [B, D]        denoising slots to leave out of the loss, bool
    """

    def __init__(self, num_classes: int, cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        cfg = {**NETWORK_DEFAULTS, **(cfg or {})}
        validate.integer("num_classes", num_classes, minimum=1)
        _check_params(cfg)
        dim, ffn_dim, heads, width = cfg["hidden_dim"], cfg["ffn_dim"], cfg["num_heads"], cfg["backbone_width"]
        fusion_width = math.floor(dim * cfg["fusion_expansion"] + 0.5)
        if fusion_width < 1:
            raise ValueError(f"fusion_expansion {cfg['fusion_expansion']!r} leaves no channels of {dim}")
        self.num_classes = num_classes
        self.num_queries = cfg["num_queries"]
        self.dn_queries = cfg["dn_queries"]
        self.dn_label_noise = cfg["dn_label_noise"]
        self.dn_box_noise = cfg["dn_box_noise"]
        self.backbone = Backbone(width, cfg["backbone_variant"], cfg["backbone_depth"])
        self.encoder = HybridEncoder(self.backbone.channels, dim, ffn_dim, heads, fusion_width, cfg["fusion_blocks"])
        self.selection = QuerySelection(dim, num_classes)
        self.label_table = nn.Embedding(num_classes, dim)  # content of the denoising queries
        self.decoder = Decoder(
            dim, ffn_dim, heads, cfg["num_decoder_layers"], tuple(cfg["sampling_points"]), cfg["sampling"], num_classes
        )
        init_parameters(self)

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
        level_sizes = [(height // stride, width // stride) for stride in STRIDES]
        features = self.encoder(*self.backbone(images), level_sizes[-1])
        memory = torch.cat([x.flatten(2).transpose(1, 2) for x in features], dim=1)  # [B, N, d]
        num_queries = min(self.num_queries, sum(rows * cols for rows, cols in level_sizes))
        selected = self.selection(memory, make_anchors(level_sizes, (height, width), images.device), num_queries)

        content, ref, allowed = selected.content, selected.boxes.detach(), None
        if self.training:
            if targets is None:  # an image without ground truths gets no denoising queries
                targets = [{"boxes": ref.new_zeros(0, 4), "labels": ref.new_zeros(0)}] * batch
            denoising = build_denoising(
                targets,
                (height, width),
                self.num_classes,
                self.dn_queries,
                self.dn_label_noise,
                self.dn_box_noise,
                images.device,
            )
            if denoising.labels.shape[1] > 0:
                content = torch.cat([self.label_table(denoising.labels), content], dim=1)
                ref = torch.cat([denoising.boxes, ref], dim=1)
                allowed = attention_mask(denoising.layout, num_queries)

        logits, boxes = self.decoder(content, ref, memory, level_sizes, allowed)
        pixels = cxcywh_to_xyxy(boxes[-1, :, -num_queries:]) * boxes.new_tensor([width, height, width, height])
        raw: dict[str, Any] = {
            "logits": logits[-1, :, -num_queries:],
            "boxes": clip_boxes(pixels, (height, width)),
        }
        if self.training:
            raw["train"] = {
                "size": boxes.new_tensor([height, width]),
                "dec_logits": logits,
                "dec_boxes": boxes,
                "enc_logits": selected.logits,
                "enc_boxes": selected.boxes,
                "dn_slots": denoising.layout.slots,
                "dn_ignore": denoising.ignore,
            }
        return raw
