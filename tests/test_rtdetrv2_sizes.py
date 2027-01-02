"""RT-DETRv2 sizes M, M*, L and X: the deeper backbones, the counts, and the names of the state of size S."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from libretensor.config import OptimConfig, config_from_dict, load_config
from libretensor.data.coco import ClassMap
from libretensor.export import export_onnx
from libretensor.models.registry import build
from libretensor.models.rtdetrv2.network import (
    NETWORK_DEFAULTS,
    RESNETS,
    Backbone,
    BasicBlock,
    Bottleneck,
    Rtdetrv2Net,
)
from libretensor.training import trainer
from libretensor.training.checkpoint import load_checkpoint, save_checkpoint
from libretensor.training.trainer import train

pytestmark = pytest.mark.usefixtures("one_thread")

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

SIZE_M = {"backbone_depth": 34, "num_decoder_layers": 4}
SIZE_MSTAR = {"backbone_depth": 50, "num_decoder_layers": 6, "eval_decoder_layers": 3}
SIZE_L = {"backbone_depth": 50, "fusion_expansion": 1.0, "num_decoder_layers": 6}
SIZE_X = {
    "backbone_depth": 101, "fusion_expansion": 1.0, "num_decoder_layers": 6, "encoder_dim": 384,
    "encoder_ffn_dim": 2048,
}
SIZES = {"m": SIZE_M, "mstar": SIZE_MSTAR, "l": SIZE_L, "x": SIZE_X}
LAYERS = {"m": 4, "mstar": 6, "l": 6, "x": 6}
NARROW = {"backbone_width": 32, "hidden_dim": 128, "ffn_dim": 512, "num_queries": 100, "dn_queries": 100}
TINY = {
    "backbone_width": 8, "hidden_dim": 32, "ffn_dim": 48, "num_heads": 4, "fusion_blocks": 1,
    "num_queries": 10, "sampling_points": [2, 3, 1], "dn_queries": 12,
}
TINY_ENCODER = {"encoder_dim": 40, "encoder_ffn_dim": 20}  # in place of the widths of size X
PRIOR = -4.595120

# SHA-256 of the JSON list of [name, shape] of the state dict of three depth-18 models: "names" with the
# present graph, recorded from this code; "earlier" as the graph was before it got projections in front of
# the decoder, a pair of heads per decoder layer, a row for padding in the label table and a projection in
# its first residual block. A state with the earlier names is refused.
RECORDED = {
    "default": {
        "entries": 549,
        "names": "b6bf8edb98517175c41ac0484698b57323c476558d5ad7e3b1bedf40d13ea769",
        "earlier_entries": 509,
        "earlier": "aaa7f7ba492ae187256ea1226a63546f799eb7572a87da66be00b591d22503f1",
    },
    "smoke": {
        "entries": 549,
        "names": "edb496630cea7904a4e06f0d8bb6d709d6188d85183806f615f8af864231fd9b",
        "earlier_entries": 509,
        "earlier": "c24403ee18e4b00a07714b3edb8bd9cdec9566a17cb0e6f5305596d7b58713af",
    },
    "variant_a": {
        "entries": 531,
        "names": "ca6611a8d4330110aec296eb0172a19e82650530457f4d03d8af2023c147049e",
        "earlier_entries": 497,
        "earlier": "c21afc8bca79258617c508bf1e66d84bcfc6311f5596091a913a01490f75da55",
    },
}


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def meta_net(num_classes: int = 80, **params) -> Rtdetrv2Net:
    """Network on the meta device: shapes without memory or initialisation."""
    with torch.device("meta"):
        return Rtdetrv2Net(num_classes, params)


def parts(net: Rtdetrv2Net) -> tuple[int, int, int]:
    """Parameters of the backbone, the encoder and everything after it."""
    after = count(net.dec_proj) + count(net.selection) + count(net.label_table) + count(net.decoder)
    return count(net.backbone), count(net.encoder), after


def stages(backbone: Backbone) -> tuple[nn.Sequential, ...]:
    return backbone.stage1, backbone.stage2, backbone.stage3, backbone.stage4


def closing_norm(block: nn.Module) -> nn.BatchNorm2d:
    """The normalisation at the end of the residual branch."""
    return block.conv3.norm if isinstance(block, Bottleneck) else block.conv2.norm


def blocks_of(net: nn.Module) -> list[nn.Module]:
    return [m for m in net.modules() if isinstance(m, (BasicBlock, Bottleneck))]


def tiny_net(size: str, seed: int = 0, active: bool = True, num_classes: int = 5, **params) -> Rtdetrv2Net:
    """Narrow network with the depth, the fusion width and the decoder layers of a size."""
    torch.manual_seed(seed)
    net = Rtdetrv2Net(num_classes, {**TINY, **tiny_size(size), **params})
    if active:  # the zero weights of the initial state would hide most of the wiring
        with torch.no_grad():
            for block in blocks_of(net):
                closing_norm(block).weight.fill_(1.0)
            for name, param in net.named_parameters():
                last_of_a_box_head = "box_head" in name and name.endswith(".4.weight")
                if name.endswith(("offsets.weight", "weights.weight")) or last_of_a_box_head:
                    param.normal_(std=0.1)
    return net


def tiny_size(size: str) -> dict:
    """The keys of a size, with an encoder width that fits a narrow model."""
    return {**SIZES[size], **(TINY_ENCODER if size == "x" else {})}


def target(boxes: list, labels: list[int]) -> dict:
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }


# Two and three ground truths in images of 64 x 96 (H x W).
TARGETS = [
    target([[10, 10, 40, 50], [50, 5, 90, 30]], [1, 4]),
    target([[0, 0, 96, 64], [20, 20, 30, 30], [60, 40, 90, 60]], [0, 2, 3]),
]


# --- counts -----------------------------------------------------------------------------------


def test_default_depth():
    assert NETWORK_DEFAULTS["backbone_depth"] == 18
    assert list(RESNETS) == [18, 34, 50, 101]
    assert RESNETS[101] == (Bottleneck, (3, 4, 23, 3))


@pytest.mark.parametrize(
    ("num_classes", "params", "total"),
    [
        (80, SIZE_M, 31_441_668),
        (80, SIZE_MSTAR, 36_647_020),
        (80, SIZE_L, 42_944_620),
        (80, SIZE_X, 76_661_740),
        (80, {**SIZE_M, "backbone_variant": "a"}, 31_418_212),
        (80, {**SIZE_MSTAR, "backbone_variant": "a"}, 36_627_788),
        (80, {**SIZE_L, "backbone_variant": "a"}, 42_925_388),
        (80, {**SIZE_X, "backbone_variant": "a"}, 76_642_508),
        (1, SIZE_M, 31_319_929),
        (1, SIZE_MSTAR, 36_484_675),
        (1, SIZE_L, 42_782_275),
        (1, SIZE_X, 76_499_395),
        (81, SIZE_M, 31_441_668 + 1_541),  # per class: a row of five class heads and one of the label table
        (81, SIZE_MSTAR, 36_647_020 + 2_055),
        (81, SIZE_L, 42_944_620 + 2_055),
        (81, SIZE_X, 76_661_740 + 2_055),
        (80, {**SIZE_L, "fusion_expansion": 1}, 42_944_620),
        (80, {"backbone_depth": 18}, 20_184_464),
        (80, {**SIZE_MSTAR, "eval_decoder_layers": 0}, 36_647_020),  # the same state whatever layer is evaluated
    ],
    ids=str,
)
def test_total_parameters(num_classes, params, total):
    assert count(meta_net(num_classes, **params)) == total


@pytest.mark.parametrize(
    ("params", "total", "expected"),
    [
        (SIZE_M, 31_441_668, (21_308_128, 4_965_120, 5_168_420)),
        (SIZE_MSTAR, 36_647_020, (23_527_264, 5_653_248, 7_466_508)),
        (SIZE_L, 42_944_620, (23_527_264, 11_950_848, 7_466_508)),
        (SIZE_X, 76_661_740, (42_519_392, 26_577_536, 7_564_812)),
        ({}, 20_184_464, (11_199_968, 4_965_120, 4_019_376)),
        ({"backbone_depth": 34}, 30_292_624, (21_308_128, 4_965_120, 4_019_376)),
        ({"backbone_depth": 50}, 33_199_888, (23_527_264, 5_653_248, 4_019_376)),
        ({"backbone_depth": 101}, 52_192_016, (42_519_392, 5_653_248, 4_019_376)),
        ({"fusion_expansion": 1.0}, 26_482_064, (11_199_968, 11_262_720, 4_019_376)),
        ({"num_decoder_layers": 6}, 23_631_596, (11_199_968, 4_965_120, 7_466_508)),
        ({"encoder_dim": 384, "encoder_ffn_dim": 2048}, 26_698_000, (11_199_968, 11_380_352, 4_117_680)),
        ({**SIZE_X, "encoder_dim": 0, "encoder_ffn_dim": 0}, 61_936_748, (42_519_392, 11_950_848, 7_466_508)),
    ],
    ids=str,
)
def test_parameters_of_key_combinations(params, total, expected):
    net = meta_net(**params)
    assert parts(net) == expected and count(net) == total == sum(expected)


NARROW_X = {**SIZE_X, "encoder_dim": 192, "encoder_ffn_dim": 1024}


@pytest.mark.parametrize(
    ("params", "total", "expected", "one_class", "variant_a", "channels"),
    [
        ({}, 5_141_024, (2_802_672, 1_245_568, 1_092_784), 5_090_148, 5_137_232, (64, 128, 256)),
        (SIZE_M, 7_982_484, (5_331_568, 1_245_568, 1_405_348), 7_921_417, 7_978_692, (64, 128, 256)),
        (SIZE_MSTAR, 9_343_420, (5_895_344, 1_417_600, 2_030_476), 9_261_971, 9_340_716, (256, 512, 1024)),
        (SIZE_L, 10_919_356, (5_895_344, 2_993_536, 2_030_476), 10_837_907, 10_916_652, (256, 512, 1024)),
        (NARROW_X, 19_364_732, (10_656_432, 6_653_248, 2_055_052), None, None, (256, 512, 1024)),
    ],
    ids=["s", "m", "mstar", "l", "x"],
)
def test_parameters_of_narrow_models(params, total, expected, one_class, variant_a, channels):
    net = meta_net(**NARROW, **params)
    assert parts(net) == expected and count(net) == total
    assert net.backbone.channels == channels
    if one_class is not None:
        assert count(meta_net(1, **NARROW, **params)) == one_class
        other = meta_net(**NARROW, **params, backbone_variant="a")
        assert count(other) == variant_a and other.backbone.channels == channels
        # The stem, and in the shallow backbones the projection of the first stage.
        difference = 3_792 if channels[0] == 64 else 2_704
        assert total - variant_a == count(net.backbone) - count(other.backbone) == difference
    fusion = 165_120
    if params.get("fusion_expansion") == 1.0:
        fusion = 1_256_448 if "encoder_dim" in params else 559_104
    assert [count(m) for m in (net.encoder.td4, net.encoder.td3, net.encoder.bu4, net.encoder.bu5)] == [fusion] * 4
    assert {count(layer) for layer in net.decoder.layers} == {268_704}
    assert count(net.dec_proj) == (74_496 if "encoder_dim" in params else 49_920)


PER_MODULE = {
    # stem and stages, the three input projections, encoder layer, lateral and down-sampling convolutions, one
    # fusion block, the projections before the decoder, everything but the backbone, and the evaluation graph
    "m": ([28_768, 226_176, 1_116_416, 6_822_400, 13_114_368], [33_280, 66_048, 131_584], 789_760, 132_096,
          1_180_672, 657_920, 198_144, 10_133_540, 30_961_416),
    "mstar": ([28_768, 215_808, 1_219_584, 7_098_368, 14_964_736], [131_584, 262_656, 524_800], 789_760, 132_096,
              1_180_672, 657_920, 198_144, 13_119_756, 32_872_808),
    "l": ([28_768, 215_808, 1_219_584, 7_098_368, 14_964_736], [131_584, 262_656, 524_800], 789_760, 132_096,
          1_180_672, 2_232_320, 198_144, 19_417_356, 42_158_024),
    "x": ([28_768, 215_808, 1_219_584, 26_090_496, 14_964_736], [197_376, 393_984, 787_200], 2_168_192, 296_448,
          2_655_744, 5_019_648, 296_448, 34_142_348, 75_875_144),
}


@pytest.mark.parametrize("size", list(PER_MODULE))
def test_parameters_per_module(size):
    stem_and_stages, projections, attention_layer, lateral, down, fusion, dec_proj, rest, evaluation = PER_MODULE[size]
    layers = LAYERS[size]
    net = meta_net(**SIZES[size])
    backbone, encoder, selection, decoder = net.backbone, net.encoder, net.selection, net.decoder
    assert [count(backbone.stem), *(count(stage) for stage in stages(backbone))] == stem_and_stages
    assert [count(m) for m in (encoder.proj3, encoder.proj4, encoder.proj5)] == projections
    assert sum(projections) == {"m": 230_912, "mstar": 919_040, "l": 919_040, "x": 1_378_560}[size]
    assert count(encoder.aifi) == attention_layer
    assert count(encoder.lat5) + count(encoder.lat4) == lateral
    assert count(encoder.down3) + count(encoder.down4) == down
    assert [count(m) for m in (encoder.td4, encoder.td3, encoder.bu4, encoder.bu5)] == [fusion] * 4
    assert count(net.dec_proj) == dec_proj and len(net.dec_proj) == 3
    assert (count(selection), count(net.label_table), count(decoder.pos_mlp)) == (219_476, 20_736, 133_888)
    assert [count(layer) for layer in decoder.layers] == [995_872] * layers
    assert [count(head) for head in decoder.cls_heads] == [20_560] * layers
    assert [count(head) for head in decoder.box_heads] == [132_612] * layers
    assert count(net) - count(backbone) == rest
    without_table = {"m": 31_420_932, "mstar": 36_626_284, "l": 42_923_884, "x": 76_641_004}[size]
    assert count(net) - count(net.label_table) == without_table
    attention = decoder.layers[0].cross_attention
    points = attention.num_heads * sum(attention.points) * net.num_queries
    assert points * layers == {"m": 115_200}.get(size, 172_800)
    assert points * decoder.eval_layers == {"m": 115_200, "mstar": 86_400}.get(size, 172_800)

    # The count of an evaluation by convention: no label table, the layers it runs, and of the heads the pair of
    # the last of these layers only (the box heads of the layers before it are read as well: they move the
    # reference boxes).
    run = decoder.eval_layers
    other_heads = [m for heads in (decoder.cls_heads, decoder.box_heads) for i, m in enumerate(heads) if i != run - 1]
    unused = [net.label_table, *decoder.layers[run:], *other_heads]
    assert count(net) - sum(count(m) for m in unused) == evaluation


@pytest.mark.parametrize(
    ("size", "total", "norms", "registered", "trained"),
    [
        ("s", 20_184_464, 9_856, None, None),
        ("m", 31_441_668, 17_280, None, None),
        ("mstar", 36_647_020, 53_248, 36_593_772, 36_565_260),
        ("l", 42_944_620, 53_248, 42_891_372, 42_862_860),
        ("x", 76_661_740, 105_472, 76_556_268, 76_527_756),
    ],
)
def test_counts_with_parts_of_the_backbone_left_out(size, total, norms, registered, trained):
    """Totals in the conventions that leave out the normalisations of the backbone, and its stem as well."""
    net = meta_net(**SIZES.get(size, {}))
    backbone_norms = sum(
        count(m) for m in net.backbone.modules() if isinstance(m, nn.BatchNorm2d)
    )
    stem = sum(m.weight.numel() for m in net.backbone.stem.modules() if isinstance(m, nn.Conv2d))
    assert (count(net), backbone_norms, stem) == (total, norms, 28_512)
    if registered is not None:
        assert (total - backbone_norms, total - backbone_norms - stem) == (registered, trained)


@pytest.mark.parametrize("variant", ["d", "a"])
def test_blocks_of_resnet_34(variant):
    backbone = meta_net(**SIZE_M, backbone_variant=variant).backbone
    assert [[count(block) for block in stage] for stage in stages(backbone)] == [
        [78_208 if variant == "d" else 73_984, *[73_984] * 2],
        [230_144, *[295_424] * 3],
        [919_040, *[1_180_672] * 5],
        [3_673_088, *[4_720_640] * 2],
    ]
    blocks = blocks_of(backbone)
    assert len(blocks) == 16 and all(type(block) is BasicBlock for block in blocks)
    assert sum(not isinstance(block.shortcut, nn.Identity) for block in blocks) == (4 if variant == "d" else 3)
    assert count(backbone.stage1[0].shortcut) == (4_224 if variant == "d" else 0)
    assert count(backbone) == (21_308_128 if variant == "d" else 21_284_672)
    assert backbone.channels == (128, 256, 512)


@pytest.mark.parametrize("variant", ["d", "a"])
def test_blocks_of_resnet_50(variant):
    backbone = meta_net(**SIZE_L, backbone_variant=variant).backbone
    assert [[count(block) for block in stage] for stage in stages(backbone)] == [
        [75_008, *[70_400] * 2],
        [379_392, *[280_064] * 3],
        [1_512_448, *[1_117_184] * 5],
        [6_039_552, *[4_462_592] * 2],
    ]
    firsts = [stage[0] for stage in stages(backbone)]
    assert [count(block.shortcut) for block in firsts] == [16_896, 132_096, 526_336, 2_101_248]
    blocks = blocks_of(backbone)
    assert len(blocks) == 16 and all(type(block) is Bottleneck for block in blocks)
    assert sum(not isinstance(block.shortcut, nn.Identity) for block in blocks) == 4
    assert count(backbone) == (23_527_264 if variant == "d" else 23_508_032)
    assert backbone.channels == (512, 1024, 2048)
    widths = [[(conv.in_channels, conv.out_channels, conv.kernel_size) for conv in _convs(stage[i])]
              for stage in stages(backbone) for i in (0, 1)]
    assert widths == [
        [(c_in, c, (1, 1)), (c, c, (3, 3)), (c, 4 * c, (1, 1))]
        for c, first in ((64, 64), (128, 256), (256, 512), (512, 1024)) for c_in in (first, 4 * c)
    ]


def _convs(block: nn.Module) -> list[nn.Conv2d]:
    """The convolutions of the residual branch."""
    return [m.conv for name, m in block.named_children() if name.startswith("conv")]


@pytest.mark.parametrize("variant", ["d", "a"])
def test_blocks_of_resnet_101(variant):
    backbone = meta_net(**SIZE_X, backbone_variant=variant).backbone
    assert [[count(block) for block in stage] for stage in stages(backbone)] == [
        [75_008, *[70_400] * 2],
        [379_392, *[280_064] * 3],
        [1_512_448, *[1_117_184] * 22],
        [6_039_552, *[4_462_592] * 2],
    ]
    blocks = blocks_of(backbone)
    assert len(blocks) == 33 and all(type(block) is Bottleneck for block in blocks)
    assert sum(not isinstance(block.shortcut, nn.Identity) for block in blocks) == 4
    assert count(backbone) == (42_519_392 if variant == "d" else 42_500_160)
    assert backbone.channels == (512, 1024, 2048)


def test_variants_differ_by_the_stem_and_the_first_projection():
    """The projection of the first stage exists in both variants where the width changes: in the bottlenecks."""
    for depth in (18, 34, 50, 101):
        d, a = (meta_net(backbone_depth=depth, backbone_variant=v).backbone for v in "da")
        first = 4_224 if depth < 50 else 0
        assert count(d.stem) - count(a.stem) == 19_232 and count(d) - count(a) == 19_232 + first
        assert count(d.stage1) - count(a.stage1) == count(d.stage1[0].shortcut) - count(a.stage1[0].shortcut) == first
        assert [count(s) for s in stages(d)[1:]] == [count(s) for s in stages(a)[1:]]
        assert isinstance(a.stage1[0].shortcut, nn.Identity) == (depth < 50)
        shortcut = d.stage1[0].shortcut
        assert shortcut.conv.kernel_size == (1, 1) and shortcut.conv.stride == (1, 1)
        assert tuple(shortcut.conv.weight.shape[:2]) == ((64, 64) if depth < 50 else (256, 64))


# --- structure of the backbones ---------------------------------------------------------------


@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize("size", ["l", "x"])
def test_strides_and_shortcuts_of_the_bottleneck_backbones(size, variant):
    backbone = meta_net(**SIZES[size], backbone_variant=variant).backbone
    assert [len(stage) for stage in stages(backbone)] == [3, 4, 23 if size == "x" else 6, 3]
    for number, stage in enumerate(stages(backbone), start=1):
        for index, block in enumerate(stage):
            down = number > 1 and index == 0
            strides = [conv.stride for conv in _convs(block)]
            if not down:
                assert strides == [(1, 1)] * 3
            elif variant == "d":
                assert strides == [(1, 1), (2, 2), (1, 1)]
            else:
                assert strides == [(2, 2), (1, 1), (1, 1)]
            pools = [m for m in block.shortcut.modules() if isinstance(m, nn.AvgPool2d)]
            projections = [m for m in block.shortcut.modules() if isinstance(m, nn.Conv2d)]
            if index > 0:
                assert isinstance(block.shortcut, nn.Identity)
                continue
            assert len(projections) == 1 and projections[0].kernel_size == (1, 1)
            assert len(pools) == (1 if down and variant == "d" else 0)
            assert projections[0].stride == ((2, 2) if down and variant == "a" else (1, 1))
            if pools:
                assert (pools[0].kernel_size, pools[0].stride, pools[0].padding) == (2, 2, 0)
            assert not any(isinstance(m, nn.ReLU) for m in block.shortcut.modules())
    assert not any(isinstance(m, (nn.AdaptiveAvgPool2d, nn.Linear)) for m in backbone.modules())


@pytest.mark.parametrize("variant", ["d", "a"])
def test_strides_and_shortcuts_of_resnet_34(variant):
    backbone = meta_net(**SIZE_M, backbone_variant=variant).backbone
    assert [len(stage) for stage in stages(backbone)] == [3, 4, 6, 3]
    for number, stage in enumerate(stages(backbone), start=1):
        for index, block in enumerate(stage):
            down = number > 1 and index == 0
            assert [conv.stride for conv in _convs(block)] == [(2, 2) if down else (1, 1), (1, 1)]
            assert [conv.kernel_size for conv in _convs(block)] == [(3, 3)] * 2
            # In variant "d" the first block of every stage has a projection, the first stage without pooling.
            projected = down or (index == 0 and variant == "d")
            assert isinstance(block.shortcut, nn.Identity) != projected
            assert any(isinstance(m, nn.AvgPool2d) for m in block.shortcut.modules()) == (down and variant == "d")
            if projected:
                convs = [m for m in block.shortcut.modules() if isinstance(m, nn.Conv2d)]
                assert len(convs) == 1 and convs[0].kernel_size == (1, 1)
                assert convs[0].stride == ((2, 2) if variant == "a" else (1, 1))


def _reference_backbone(backbone: Backbone, images: Tensor, depth: int, variant: str) -> list[Tensor]:
    """The three outputs, computed from the state dict with functional operations."""
    state = backbone.state_dict()

    def conv(name: str, x: Tensor, act: bool = False, stride: int = 1) -> Tensor:
        weight = state[f"{name}.conv.weight"]
        x = F.conv2d(x, weight, stride=stride, padding=weight.shape[-1] // 2)
        stats = (state[f"{name}.norm.{k}"] for k in ("running_mean", "running_var", "weight", "bias"))
        x = F.batch_norm(x, *stats, eps=1e-5)
        return F.relu(x) if act else x

    def shortcut(name: str, x: Tensor, down: bool, project: bool) -> Tensor:
        if down and variant == "d":
            return conv(f"{name}.shortcut.1", F.avg_pool2d(x, 2))
        if down:
            return conv(f"{name}.shortcut", x[:, :, ::2, ::2])  # a 1x1 convolution of stride 2 reads the even cells
        return conv(f"{name}.shortcut", x) if project else x

    def block(name: str, x: Tensor, down: bool, first: bool) -> Tensor:
        stride = 2 if down else 1
        if depth < 50:
            y = conv(f"{name}.conv2", conv(f"{name}.conv1", x, True, stride))
            return F.relu(y + shortcut(name, x, down, first and variant == "d"))
        first_stride, second_stride = (1, stride) if variant == "d" else (stride, 1)
        y = conv(f"{name}.conv2", conv(f"{name}.conv1", x, True, first_stride), True, second_stride)
        return F.relu(conv(f"{name}.conv3", y) + shortcut(name, x, down, first))

    if variant == "d":
        x = conv("stem.2", conv("stem.1", conv("stem.0", images, True, 2), True), True)
    else:
        x = conv("stem", images, True, 2)
    x = F.max_pool2d(x, 3, 2, padding=1)
    features = []
    for number, blocks in enumerate(RESNETS[depth][1], start=1):
        for index in range(blocks):
            x = block(f"stage{number}.{index}", x, number > 1 and index == 0, index == 0)
        features.append(x)
    return features[1:]


@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize("size", ["m", "l", "x"])
def test_backbone_equals_the_functional_reference(size, variant):
    backbone = tiny_net(size, backbone_variant=variant).backbone.double()
    images = torch.randn(2, 3, 64, 96, dtype=torch.float64)
    for module in backbone.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.momentum = 1.0  # one pass sets the running statistics, so that no signal fades out
    with torch.no_grad():
        backbone(images)
        backbone.eval()
        got = backbone(images)
        expected = _reference_backbone(backbone, images, SIZES[size]["backbone_depth"], variant)
    expansion = 1 if size == "m" else 4
    assert [tuple(f.shape) for f in got] == [
        (2, 16 * expansion, 8, 12), (2, 32 * expansion, 4, 6), (2, 64 * expansion, 2, 3),
    ]
    for value, reference in zip(got, expected, strict=True):
        assert reference.std() > 0.1
        torch.testing.assert_close(value, reference, atol=1e-8, rtol=1e-8)


def test_the_two_variants_of_resnet_50_compute_different_things():
    """Also with the same weights in the blocks: the stride sits on another convolution."""
    d, a = (tiny_net("l", backbone_variant=v).backbone.eval() for v in "da")
    a.stage2.load_state_dict({k.replace("shortcut.1.", "shortcut."): v for k, v in d.stage2.state_dict().items()})
    x = torch.randn(1, 32, 8, 12)
    with torch.no_grad():
        d_branch = d.stage2[0].conv3(d.stage2[0].conv2(d.stage2[0].conv1(x)))
        a_branch = a.stage2[0].conv3(a.stage2[0].conv2(a.stage2[0].conv1(x)))
    assert d_branch.shape == a_branch.shape == (1, 64, 4, 6)
    assert not torch.allclose(d_branch, a_branch)


# --- shapes -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "level_sizes", "num_queries"),
    [
        ((640, 640), [(80, 80), (40, 40), (20, 20)], 300),
        ((480, 640), [(60, 80), (30, 40), (15, 20)], 300),
        ((320, 320), [(40, 40), (20, 20), (10, 10)], 300),
        ((64, 96), [(8, 12), (4, 6), (2, 3)], 126),
    ],
)
@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize("name", list(SIZES))
def test_evaluation_shapes(name, variant, size, level_sizes, num_queries):
    net = meta_net(**SIZES[name], backbone_variant=variant).eval()
    widths = (128, 256, 512) if name == "m" else (512, 1024, 2048)
    images = torch.empty(2, 3, *size, device="meta")
    features = net.backbone(images)
    assert net.backbone.channels == widths
    assert [tuple(f.shape[1:]) for f in features] == [(c, *s) for c, s in zip(widths, level_sizes, strict=True)]
    stage1 = net.backbone.stage1(net.backbone.pool(net.backbone.stem(images)))
    assert tuple(stage1.shape[1:]) == (64 if name == "m" else 256, size[0] // 4, size[1] // 4)
    fused = net.encoder(*features, level_sizes[-1])
    assert [tuple(f.shape[1:]) for f in fused] == [(384 if name == "x" else 256, *s) for s in level_sizes]
    memory = [proj(f) for proj, f in zip(net.dec_proj, fused, strict=True)]
    assert [tuple(f.shape[1:]) for f in memory] == [(256, *s) for s in level_sizes]  # the width of the decoder
    raw = net(images)
    assert {k: tuple(v.shape) for k, v in raw.items()} == {
        "logits": (2, num_queries, 80), "boxes": (2, num_queries, 4),
    }


@pytest.mark.parametrize("size", list(SIZES))
def test_shapes_of_the_full_model_in_both_modes_at_a_small_input(size):
    layers = LAYERS[size]
    torch.manual_seed(0)
    net = Rtdetrv2Net(80, SIZES[size])
    images = torch.randn(2, 3, 64, 96)
    widths = (128, 256, 512) if size == "m" else (512, 1024, 2048)
    encoder_dim = 384 if size == "x" else 256
    with torch.no_grad():
        features = net.eval().backbone(images)
        assert [tuple(f.shape) for f in features] == [(2, widths[0], 8, 12), (2, widths[1], 4, 6), (2, widths[2], 2, 3)]
        fused = net.encoder(*features, (2, 3))
        assert [tuple(f.shape) for f in fused] == [(2, encoder_dim, *s) for s in ((8, 12), (4, 6), (2, 3))]
        raw = net.eval()(images, TARGETS)
        assert {k: tuple(v.shape) for k, v in raw.items()} == {"logits": (2, 126, 80), "boxes": (2, 126, 4)}
        raw = net.train()(images, TARGETS)
        without = net(images)["train"]
    train = raw["train"]
    assert set(raw) == {"logits", "boxes", "train"}
    assert raw["logits"].shape == (2, 126, 80) and raw["boxes"].shape == (2, 126, 4)
    # Three objects at most: 33 groups of three positive and three negative slots, 198 slots before the queries.
    assert train["dec_logits"].shape == (layers, 2, 324, 80) and train["dec_boxes"].shape == (layers, 2, 324, 4)
    assert train["enc_logits"].shape == (2, 126, 80) and train["enc_boxes"].shape == (2, 126, 4)
    assert train["size"].tolist() == [64, 96] and train["size"].dtype == torch.float32
    assert train["dn_groups"].item() == 33 and set(train) == {
        "size", "dec_logits", "dec_boxes", "enc_logits", "enc_boxes", "dn_groups"}
    assert torch.equal(raw["logits"], train["dec_logits"][-1, :, -126:])  # the output of the last layer
    assert without["dec_logits"].shape == (layers, 2, 126, 80) and without["dn_groups"].item() == 0


@pytest.mark.parametrize("size", list(SIZES))
def test_training_shapes_at_full_size(size):
    """The widths do not enter the output shapes, so a narrow network will do."""
    layers = LAYERS[size]
    net = tiny_net(size, num_classes=80, num_queries=300, dn_queries=200).train()
    targets = [
        {"boxes": torch.tensor([[100.0, 100.0, 300.0, 200.0]]).repeat(n, 1), "labels": torch.zeros(n).long()}
        for n in (3, 7, 0, 12)
    ]
    with torch.no_grad():
        raw = net(torch.zeros(4, 3, 640, 640), targets)
    train = raw["train"]
    assert raw["logits"].shape == (4, 300, 80) and raw["boxes"].shape == (4, 300, 4)
    assert train["dec_logits"].shape == (layers, 4, 492, 80) and train["dec_boxes"].shape == (layers, 4, 492, 4)
    assert train["enc_logits"].shape == (4, 300, 80) and train["enc_boxes"].shape == (4, 300, 4)
    assert train["dn_groups"].item() == 8


def test_size_with_fewer_layers_in_evaluation():
    """Trained with six decoder layers, evaluated after the third; the later layers do not enter the output."""
    net = tiny_net("mstar")
    images = torch.randn(2, 3, 64, 96)
    calls = []
    for index, layer in enumerate(net.decoder.layers):
        layer.register_forward_hook(lambda *_, index=index: calls.append(index))
    with torch.no_grad():
        assert net.train()(images)["train"]["dec_logits"].shape == (6, 2, 10, 5) and calls == [0, 1, 2, 3, 4, 5]
        calls.clear()
        expected = net.eval()(images)
        assert calls == [0, 1, 2]
        decoder = net.decoder
        unused = [*decoder.layers[3:], *decoder.cls_heads[:2], *decoder.cls_heads[3:], *decoder.box_heads[3:]]
        for module in unused:
            for param in module.parameters():
                param.normal_()
        again = net(images)
        assert all(torch.equal(again[k], expected[k]) for k in expected)

        shallow = tiny_net("mstar", num_decoder_layers=3, eval_decoder_layers=0).eval()
        kept = {
            k: v for k, v in net.state_dict().items()
            if not (k.startswith(("decoder.layers.", "decoder.cls_heads.", "decoder.box_heads."))
                    and int(k.split(".")[2]) >= 3)
        }
        shallow.load_state_dict(kept)
        same = shallow(images)
        assert all(torch.equal(same[k], expected[k]) for k in expected)
        full = tiny_net("mstar", eval_decoder_layers=0).eval()
        full.load_state_dict(net.state_dict())
        assert not torch.equal(full(images)["logits"], expected["logits"])


@pytest.mark.parametrize("size", list(SIZES))
def test_input_sizes(size):
    net = tiny_net(size)
    for training in (True, False):
        net.train(training)
        with pytest.raises(ValueError):
            meta_net(**TINY, **tiny_size(size)).train(training)(torch.empty(1, 3, 650, 640, device="meta"))
        for batch in (1, 2):
            for shape in ((64, 96), (32, 64)):
                with torch.no_grad():
                    assert net(torch.randn(batch, 3, *shape))["logits"].shape == (batch, 10, 5)
    image = torch.randn(1, 3, 32, 32)
    with pytest.raises(ValueError, match="32x32 with batch size 1.*more than one value per channel.*stride 32"):
        net.train()(image)
    assert net.eval()(image)["logits"].shape == (1, 10, 5)
    for shape in ((32, 64), (64, 32)):
        trainer._check_forward(net, shape, takes_targets=True)


# --- state dict -------------------------------------------------------------------------------


@pytest.mark.parametrize("size", list(SIZES))
def test_state_dict_has_one_set_of_modules_and_heads_per_layer(size):
    layers = LAYERS[size]
    net = meta_net(**SIZES[size])
    names = list(net.state_dict())
    decoder = {name.split(".")[1] for name in names if name.startswith("decoder.")}
    assert decoder == {"pos_mlp", "layers", "cls_heads", "box_heads"}
    for part in ("layers", "cls_heads", "box_heads"):
        numbers = {name.split(".")[2] for name in names if name.startswith(f"decoder.{part}.")}
        assert numbers == set(map(str, range(layers)))
    assert sum(name.endswith(".weight") and ".cls_head" in name for name in names) == layers + 1  # and the selection
    assert sum(name.startswith("decoder.pos_mlp.") for name in names) == 4  # one positional MLP
    assert len(net.decoder.layers) == len(net.decoder.cls_heads) == len(net.decoder.box_heads) == layers
    projections = [tuple(v.shape) for k, v in net.state_dict().items() if k.startswith("dec_proj.") and "conv" in k]
    assert projections == [(256, 384 if size == "x" else 256, 1, 1)] * 3
    assert net.label_table.weight.shape == (81, 256)
    closing = [name for name in names if ".expand." in name]
    fusions = (net.encoder.td4, net.encoder.td3, net.encoder.bu4, net.encoder.bu5)
    if size in ("l", "x"):
        width = 384 if size == "x" else 256
        assert not closing and all(count(fusion.expand) == 0 for fusion in fusions)
        assert all(isinstance(fusion.expand, nn.Identity) for fusion in fusions)
        assert all(fusion.main_entry.conv.out_channels == width for fusion in fusions)
        assert all(fusion.bypass.conv.out_channels == width for fusion in fusions)
    else:
        assert {name.split(".")[1] for name in closing} == {"td4", "td3", "bu4", "bu5"}
        assert [count(fusion.expand) for fusion in fusions] == [33_280] * 4
    assert all(name.rsplit(".", 1)[-1] != "in_proj_bias" for name in names)


def test_fusion_closes_with_a_convolution_exactly_when_the_width_differs():
    for expansion, hidden, closing in ((0.5, 16, True), (1.0, 32, False), (1, 32, False), (0.99, 32, False)):
        net = meta_net(**{**TINY, "fusion_expansion": expansion})
        assert net.encoder.td4.main_entry.conv.out_channels == hidden
        assert any(".expand." in name for name in net.state_dict()) == closing


def test_fusion_without_closing_convolution_returns_the_sum():
    fusion = tiny_net("l").encoder.td3.eval()
    first, second = torch.randn(2, 1, 32, 4, 6).unbind(0)
    x = torch.cat([first, second], 1)
    with torch.no_grad():
        expected = fusion.blocks(fusion.main_entry(x)) + fusion.bypass(x)
        assert torch.equal(fusion(first, second), expected)
    assert expected.min() < -0.2  # a sum of two SiLU outputs, with no activation after it


def test_a_checkpoint_of_another_size_does_not_load():
    small, medium, large = tiny_net("m", backbone_depth=18), tiny_net("m"), tiny_net("l")
    for source, destination in ((small, medium), (medium, small), (medium, large), (large, medium)):
        with pytest.raises(RuntimeError):
            destination.load_state_dict(source.state_dict())
    with pytest.raises(RuntimeError):
        tiny_net("l", fusion_expansion=0.5).load_state_dict(large.state_dict())
    with pytest.raises(RuntimeError):
        tiny_net("l", num_decoder_layers=4).load_state_dict(large.state_dict())


# --- names of the state; states of the earlier graph --------------------------------------------


def _recorded_builds() -> dict[str, tuple[dict, int]]:
    smoke = load_config(CONFIG_DIR / "rtdetrv2_smoke_overfit.toml").model.params
    return {"default": ({}, 80), "smoke": (smoke, 80), "variant_a": ({"backbone_variant": "a"}, 3)}


def _state(name: str) -> dict[str, Tensor]:
    params, num_classes = _recorded_builds()[name]
    assert "backbone_depth" not in params
    torch.manual_seed(0)
    return build("rtdetrv2", params, num_classes).model.state_dict()


def _digest(state: dict[str, Tensor]) -> str:
    names_and_shapes = json.dumps([[k, list(v.shape)] for k, v in state.items()])
    return hashlib.sha256(names_and_shapes.encode()).hexdigest()


def _earlier(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """The entries the earlier graph had, under its names: see :data:`RECORDED`."""
    classes = state["selection.cls_head.weight"].shape[0]
    earlier = {}
    for name, value in state.items():
        part = name.split(".")
        if part[0] == "dec_proj" or name.startswith("backbone.stage1.0.shortcut."):
            continue
        if part[0] == "decoder" and part[1] in ("cls_heads", "box_heads"):
            if part[2] != "0":
                continue
            name = ".".join(("decoder", part[1][:-1], *part[3:]))
        earlier[name] = value[:classes] if name == "label_table.weight" else value
    return earlier


@pytest.mark.parametrize("name", list(RECORDED))
def test_names_and_shapes_of_the_depth_18_model(name):
    state = _state(name)
    assert len(state) == RECORDED[name]["entries"]
    assert _digest(state) == RECORDED[name]["names"]


@pytest.mark.parametrize("name", list(RECORDED))
def test_state_with_the_names_of_the_earlier_graph_is_refused(name, tmp_path):
    """Whatever puts a state into the model: the model itself, the averaged copy, the loading of a checkpoint."""
    params, num_classes = _recorded_builds()[name]
    family = build("rtdetrv2", params, num_classes)
    state = _earlier(family.model.state_dict())
    assert len(state) == RECORDED[name]["earlier_entries"] and _digest(state) == RECORDED[name]["earlier"]
    message = (
        "written for an earlier graph of RT-DETRv2.*projections before the decoder, one class head and one box head "
        "per decoder layer, a label table with one more row.*neither loaded nor converted; train the model again"
    )
    with pytest.raises(ValueError, match=message) as info:
        family.model.load_state_dict(state)
    assert "one class head and one box head for all 3 decoder layers" in str(info.value)
    assert f"a label table of {num_classes} rows for {num_classes} classes" in str(info.value)
    with pytest.raises(ValueError, match=message):
        trainer.ModelEMA(family.model, 0.9999).module.load_state_dict(state)

    save_checkpoint(
        tmp_path / "model.pt", family="rtdetrv2", model_cfg=params,
        class_map=ClassMap(tuple(range(1, num_classes + 1)), tuple(f"class {i}" for i in range(num_classes))),
        model=family.model, ema_model=None, optimizer=None, step=0, epoch=0, meta={},
    )
    checkpoint = torch.load(tmp_path / "model.pt", weights_only=False)
    for key, use_ema in (("model_state", False), ("ema_state", True)):
        torch.save({**checkpoint, key: state}, tmp_path / "earlier.pt")
        with pytest.raises(ValueError, match=message):
            load_checkpoint(tmp_path / "earlier.pt", use_ema=use_ema)
    assert load_checkpoint(tmp_path / "model.pt") is not None  # the present state loads


@pytest.mark.parametrize("size", list(SIZES))
def test_state_of_the_earlier_graph_is_refused_at_every_size(size):
    net = tiny_net(size)
    with pytest.raises(ValueError, match="written for an earlier graph of RT-DETRv2"):
        net.load_state_dict(_earlier(net.state_dict()))
    fewer = tiny_net(size, num_classes=4)
    with pytest.raises(RuntimeError, match="size mismatch") as info:  # the present graph, another class count
        net.load_state_dict(fewer.state_dict())
    assert "earlier graph" not in str(info.value)
    assert not net.load_state_dict(tiny_net(size, seed=1).state_dict()).missing_keys


def test_depth_18_is_the_default():
    torch.manual_seed(3)
    implicit = Rtdetrv2Net(5, TINY).state_dict()
    torch.manual_seed(3)
    explicit = Rtdetrv2Net(5, {**TINY, "backbone_depth": 18}).state_dict()
    assert list(implicit) == list(explicit) and all(torch.equal(v, explicit[k]) for k, v in implicit.items())
    assert count(build("rtdetrv2", {}, 80).model) == 20_184_464
    blocks = blocks_of(meta_net())
    assert len(blocks) == 8 and all(type(block) is BasicBlock for block in blocks)


# --- validation -------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [152, 20, 0, -18, "50", 50.0, 34.0, 101.0, True, False, None, [50]], ids=repr)
def test_invalid_depth(value):
    for construct in (lambda p: meta_net(5, **p), lambda p: build("rtdetrv2", p, 5)):
        with pytest.raises(ValueError, match="^backbone_depth must be one of 18, 34, 50, 101, got"):
            construct({**TINY, "backbone_depth": value})


def test_depth_101_is_valid():
    net = meta_net(5, **TINY, backbone_depth=101)
    assert len(blocks_of(net)) == 33 and net.backbone.channels == (64, 128, 256)


@pytest.mark.parametrize("depth", [18, 34, 50, 101])
@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize("expansion", [0.25, 1.0])
def test_the_keys_of_the_sizes_are_independent(depth, variant, expansion):
    params = {
        **TINY, "backbone_depth": depth, "backbone_variant": variant, "fusion_expansion": expansion,
        "num_decoder_layers": 2,
    }
    net = Rtdetrv2Net(3, params).eval()
    with torch.no_grad():
        assert net(torch.randn(1, 3, 32, 64))["logits"].shape == (1, 10, 3)
    assert net.backbone.channels == tuple(8 * (4 if depth >= 50 else 1) * 2**k for k in (1, 2, 3))


@pytest.mark.parametrize("depth", [34, 50, 101])
@pytest.mark.parametrize("width", [7, 6, 9, 64.0, "64", True])
def test_backbone_width_keeps_its_limits(depth, width):
    with pytest.raises(ValueError, match="backbone_width"):
        meta_net(5, backbone_depth=depth, backbone_width=width)


INTEGER_KEYS = [
    "backbone_depth", "backbone_width", "encoder_dim", "encoder_ffn_dim", "hidden_dim", "ffn_dim", "num_heads",
    "fusion_blocks", "num_decoder_layers", "eval_decoder_layers", "num_queries", "dn_queries", "final_epochs",
]
FLOAT_KEYS = [
    "fusion_expansion", "dn_label_noise", "dn_box_noise", "cost_class", "cost_l1", "cost_giou", "loss_class",
    "loss_l1", "loss_giou", "backbone_lr_mult", "zoom_out_max", "iou_crop_prob", "flip_prob",
]


@pytest.mark.parametrize("key", INTEGER_KEYS)
def test_integer_keys_take_integers_only(key):
    default = {**NETWORK_DEFAULTS, "final_epochs": 3, **TINY}[key]
    assert type(default) is int
    build("rtdetrv2", {**TINY, key: default}, 3)
    for value in (float(default), str(default), True, False, None, [default]):
        with pytest.raises(ValueError, match=f"^{key} must be"):
            build("rtdetrv2", {**TINY, key: value}, 3)


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("value", [2.0, "2", True, None])
def test_sampling_points_are_three_integers(position, value):
    points = [2, 3, 1]
    points[position] = value
    with pytest.raises(ValueError, match="^sampling_points must be"):
        build("rtdetrv2", {**TINY, "sampling_points": points}, 3)
    for wrong in ([2, 3], [2, 3, 1, 1], 4, "444"):
        with pytest.raises(ValueError, match="^sampling_points must be"):
            build("rtdetrv2", {**TINY, "sampling_points": wrong}, 3)


@pytest.mark.parametrize("key", FLOAT_KEYS)
def test_float_keys_take_whole_numbers_but_neither_bools_nor_strings(key):
    whole = 4 if key == "zoom_out_max" else 1
    family = build("rtdetrv2", {**TINY, key: whole}, 3)
    as_float = build("rtdetrv2", {**TINY, key: float(whole)}, 3)
    assert {k: v.shape for k, v in family.model.state_dict().items()} == {
        k: v.shape for k, v in as_float.model.state_dict().items()
    }
    for value in (True, False, str(float(whole)), None, [whole], math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match=f"^{key} must be"):
            build("rtdetrv2", {**TINY, key: value}, 3)


def test_whole_number_for_the_fusion_width_of_size_l():
    as_integer, as_float = (meta_net(**{**SIZE_L, "fusion_expansion": value}) for value in (1, 1.0))
    assert count(as_integer) == count(as_float) == 42_944_620
    assert list(as_integer.state_dict()) == list(as_float.state_dict())
    for value in (True, "1.0"):
        with pytest.raises(ValueError, match="^fusion_expansion must be"):
            meta_net(**{**SIZE_L, "fusion_expansion": value})


@pytest.mark.parametrize("key", ["photometric", "zoom_out", "iou_crop"])
def test_bool_keys_take_bools_only(key):
    for value in (0, 1, 1.0, "true", None):
        with pytest.raises(ValueError, match=f"^{key} must be"):
            build("rtdetrv2", {**TINY, key: value}, 3)


@pytest.mark.parametrize(("key", "values"), [("backbone_variant", ("b", "D", 1, True, None, ["d"])),
                                            ("sampling", ("nearest", "Bilinear", 1, True, None, ["bilinear"]))])
def test_string_keys_take_a_listed_string_only(key, values):
    for value in values:
        with pytest.raises(ValueError, match=f"^{key} must be"):
            build("rtdetrv2", {**TINY, key: value}, 3)


@pytest.mark.parametrize("size", list(SIZES))
@pytest.mark.parametrize("value", [0.5, 0.1, 0.01, 2, 1.0001])
def test_one_learning_rate_at_every_depth(size, value):
    with pytest.raises(ValueError, match="^backbone_lr_mult must be 1.0"):
        build("rtdetrv2", {**TINY, **tiny_size(size), "backbone_lr_mult": value}, 3)


# --- initial state ----------------------------------------------------------------------------


@pytest.mark.parametrize("size", list(SIZES))
def test_initial_boxes_and_heads(size):
    layers = LAYERS[size]
    net = tiny_net(size, active=False).train()
    images = torch.randn(2, 3, 64, 96)
    with torch.no_grad():
        train = net(images, TARGETS)["train"]
        reference = torch.cat([train["dec_boxes"][0][:, :-10], train["enc_boxes"]], 1)
    assert len(train["dec_boxes"]) == layers
    for boxes in train["dec_boxes"]:
        torch.testing.assert_close(boxes, reference, atol=2e-5, rtol=0)
    decoder = net.decoder
    assert len(decoder.layers) == len(decoder.cls_heads) == len(decoder.box_heads) == layers
    for head in (net.selection.cls_head, *decoder.cls_heads):
        torch.testing.assert_close(head.bias, torch.full((5,), PRIOR), atol=1e-5, rtol=0)
    for head in (net.selection.box_head, *decoder.box_heads):
        assert not head[-1].weight.any() and not head[-1].bias.any()
    first = decoder.layers[0].state_dict()
    for layer in decoder.layers:
        attention = layer.cross_attention
        assert not attention.weights.weight.any() and not attention.weights.bias.any()
        assert not attention.offsets.weight.any()
        assert attention.offsets.bias.view(4, 6, 2).abs().amax() == 3
        assert all(torch.equal(value, first[name]) for name, value in layer.state_dict().items())  # copies
    weights = [head.weight for head in decoder.cls_heads] + [head[0].weight for head in decoder.box_heads]
    assert len({tuple(w.flatten()[:8].tolist()) for w in weights}) == 2 * layers  # every head drawn on its own
    assert not net.label_table.weight[5].any()


@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize("size", ["m", "l", "x"])
def test_one_normalisation_per_residual_block_starts_at_zero(size, variant):
    torch.manual_seed(0)
    net = Rtdetrv2Net(80, {**NARROW, **(NARROW_X if size == "x" else SIZES[size]), "backbone_variant": variant})
    blocks = blocks_of(net.backbone)
    assert len(blocks) == (33 if size == "x" else 16)
    zero = {id(closing_norm(block)) for block in blocks}
    norms = [m for m in net.backbone.modules() if isinstance(m, nn.BatchNorm2d)]
    assert sum(not m.weight.any() for m in norms) == len(zero) == len(blocks)
    for norm in norms:
        assert (norm.weight == (0.0 if id(norm) in zero else 1.0)).all() and not norm.bias.any()
        assert not norm.running_mean.any() and (norm.running_var == 1).all()
        assert (norm.eps, norm.momentum, norm.track_running_stats) == (1e-5, 0.1, True)
    for block in blocks:
        inner = [block.conv1.norm] if size == "m" else [block.conv1.norm, block.conv2.norm]
        inner += [m for m in block.shortcut.modules() if isinstance(m, nn.BatchNorm2d)]
        assert all((norm.weight == 1).all() for norm in inner)
    shortcuts = [m for block in blocks for m in block.shortcut.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(shortcuts) == (3 if size == "m" and variant == "a" else 4)
    assert all((m.weight == 1).all() for m in net.encoder.modules() if isinstance(m, nn.BatchNorm2d))


@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize("size", ["m", "l"])
def test_initial_distribution_of_the_backbone_convolutions(size, variant):
    torch.manual_seed(0)
    backbone = Rtdetrv2Net(80, {**NARROW, **SIZES[size], "backbone_variant": variant}).backbone
    kernels = set()
    for name, module in backbone.named_modules():
        if isinstance(module, nn.Conv2d):
            assert module.bias is None, name
            weight, kernel = module.weight.detach(), module.kernel_size[0]
            kernels.add(kernel)
            std = math.sqrt(2 / (kernel**2 * module.out_channels))
            assert weight.abs().max() > 2 * std, name  # not uniform
            if weight.numel() >= 2000:
                assert weight.std().item() == pytest.approx(std, rel=0.1), name
                assert abs(weight.mean().item()) < 0.1 * std, name
    assert kernels == ({1, 3} if variant == "d" else {1, 3, 7})
    if size == "m" and variant == "d":  # the projection of the first stage: sqrt(2 / 32) at half the width
        assert backbone.stage1[0].shortcut.conv.weight.std().item() == pytest.approx(0.25, rel=0.1)
    if size == "l":  # half the widths of the full model: sqrt(2 / 1024) and sqrt(2 / 256)
        last = backbone.stage4[0]
        assert last.conv3.conv.weight.std().item() == pytest.approx(0.0442, rel=0.05)
        projection = last.shortcut[1] if variant == "d" else last.shortcut
        assert projection.conv.weight.std().item() == pytest.approx(0.0442, rel=0.05)
        assert last.conv1.conv.weight.std().item() == pytest.approx(0.0884, rel=0.05)


@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize("size", ["m", "l"])
def test_every_block_starts_as_its_shortcut(size, variant):
    backbone = tiny_net(size, active=False, backbone_variant=variant).backbone.train()
    x = backbone.pool(backbone.stem(torch.randn(2, 3, 64, 96)))
    identities = 0
    with torch.no_grad():
        for stage in stages(backbone):
            for block in stage:
                out = block(x)
                assert torch.equal(out, F.relu(block.shortcut(x)))
                if isinstance(block.shortcut, nn.Identity):
                    assert torch.equal(out, x)
                    identities += 1
                x = out
    assert identities == (13 if size == "m" and variant == "a" else 12)
    assert x.std() > 0.1  # the signal reaches the end through the shortcuts


@pytest.mark.parametrize("size", ["m", "l"])
def test_residual_branches_learn_from_the_second_step_on(size):
    """While the closing weight is zero the branch behind it gets no gradient; the weight itself does."""
    torch.manual_seed(0)
    family = build("rtdetrv2", {**TINY, **SIZES[size]}, 5)
    model = family.model.train()
    optimizer = trainer.build_optimizer(model, OptimConfig(optimizer="adamw", lr=1e-3, weight_decay=1e-4))
    images = torch.randn(2, 3, 64, 96)
    blocks = blocks_of(model.backbone)

    def backward() -> None:
        optimizer.zero_grad()
        family.criterion(model(images, TARGETS), TARGETS)["loss"].backward()

    backward()
    for block in blocks:
        closing = closing_norm(block)
        inner = [p for name, p in block.named_parameters() if name.startswith("conv") and p is not closing.weight
                 and p is not closing.bias]
        assert all(p.grad is not None and not p.grad.any() for p in inner)
        assert closing.weight.grad.abs().sum() > 0
    assert model.backbone.stem[0].conv.weight.grad.abs().sum() > 0
    optimizer.step()
    assert all(closing_norm(block).weight.abs().sum() > 0 for block in blocks)
    backward()
    assert all(block.conv1.conv.weight.grad.abs().sum() > 0 for block in blocks)


# --- optimiser and training -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("params", "no_decay", "decay"),
    [
        ({}, 46_384, 20_138_080), (SIZE_M, 59_044, 31_382_624), (SIZE_MSTAR, 105_484, 36_541_536),
        (SIZE_L, 111_628, 42_832_992), (SIZE_X, 176_012, 76_485_728),
    ],
    ids=["s", "m", "mstar", "l", "x"],
)
def test_weight_decay_groups(params, no_decay, decay):
    net = meta_net(**params)
    optimizer = trainer.build_optimizer(net, OptimConfig(optimizer="adamw", lr=1e-4, weight_decay=1e-4))
    groups = {group["weight_decay"]: group["params"] for group in optimizer.param_groups}
    assert sum(p.numel() for p in groups[0.0]) == no_decay
    assert sum(p.numel() for p in groups[1e-4]) == decay
    seen = [id(p) for group in groups.values() for p in group]
    assert len(seen) == len(set(seen)) and set(seen) == {id(p) for p in net.parameters()}
    names = {id(p): name for name, p in net.named_parameters()}
    norms = {
        f"{name}.{k}" for name, m in net.named_modules()
        if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)) for k in ("weight", "bias")
    }
    assert {names[id(p)] for p in groups[0.0]} == norms | {n for n in names.values() if n.endswith(".bias")}
    assert any(p is net.label_table.weight for p in groups[1e-4])


@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize(("size", "sets"), [("m", 9), ("mstar", 13), ("l", 13), ("x", 13)])
def test_forward_backward_and_one_step(size, sets, variant):
    torch.manual_seed(0)
    family = build("rtdetrv2", {**TINY, **tiny_size(size), "backbone_variant": variant}, 5)
    model = family.model.train()
    optimizer = trainer.build_optimizer(model, OptimConfig(optimizer="adamw", lr=1e-3, weight_decay=1e-4))
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    raw = model(torch.randn(2, 3, 64, 96), TARGETS)
    train_raw = raw["train"]
    assert 2 * len(train_raw["dec_logits"]) + 1 == sets
    losses = family.criterion(raw, TARGETS)
    assert all(math.isfinite(value.item()) for value in losses.values()) and losses["loss"] > 0
    losses["loss"].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
    optimizer.step()
    assert all(p.isfinite().all() for p in model.parameters())
    changed = {name for name, p in model.named_parameters() if not torch.equal(p, before[name])}
    assert {"backbone.stage4.0.shortcut.conv.weight" if variant == "a" else "backbone.stage4.0.shortcut.1.conv.weight",
            "encoder.proj3.conv.weight", "encoder.td3.bypass.conv.weight", "selection.cls_head.weight",
            "dec_proj.0.conv.weight", "dec_proj.2.conv.weight",
            f"decoder.layers.{(sets - 1) // 2 - 1}.ffn.0.weight", "decoder.cls_heads.0.bias",
            f"decoder.cls_heads.{(sets - 1) // 2 - 1}.bias", f"decoder.box_heads.{(sets - 1) // 2 - 1}.4.weight",
            } <= changed
    assert ("backbone.stage1.0.shortcut.conv.weight" in changed) == (variant == "d" or size != "m")
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 96))
    assert out["logits"].shape == (1, 10, 5) and out["boxes"].isfinite().all()


@pytest.mark.parametrize("size", list(SIZES))
def test_training_through_the_trainer(coco_dirs, size):
    cfg = config_from_dict({
        "data": {"input_size": [64, 64], "workers": 0,
                 **{k: str(coco_dirs[k]) for k in ("train_ann", "train_images", "val_ann", "val_images")}},
        "model": {"family": "rtdetrv2", "params": {**TINY, **tiny_size(size), "final_epochs": 0}},
        "optim": {"optimizer": "adamw", "lr": 1e-3, "epochs": 2, "batch_size": 2, "warmup_steps": 2, "grad_clip": 0.1,
                  "schedule": "constant", "ema": True},
        "eval": {"score_thr": 0.001, "max_det": 300},
        "runtime": {"device": "cpu", "log_interval": 1, "eval_interval": 2,
                    "output_dir": str(coco_dirs["root"] / "run")},
    })
    summary = train(cfg)
    assert summary["steps"] == 6 and math.isfinite(summary["final_loss"])
    assert summary["metrics"] is not None


# --- shipped configs --------------------------------------------------------------------------


SHIPPED = {
    # keys that differ from size S, parameters with 80 classes and with one, epochs, what the header says of the rate
    "s": ({}, 20_184_464, 20_083_028, 120, None),
    "m": ({"backbone_depth": 34, "num_decoder_layers": 4}, 31_441_668, 31_319_929, 120, "5e-5"),
    "mstar": ({"backbone_depth": 50, "num_decoder_layers": 6, "eval_decoder_layers": 3}, 36_647_020, 36_484_675, 84,
              "the papers print no backbone rate for this size"),
    "l": ({"backbone_depth": 50, "fusion_expansion": 1.0, "num_decoder_layers": 6, "final_epochs": 1},
          42_944_620, 42_782_275, 72, "1e-5"),
    "x": ({"backbone_depth": 101, "fusion_expansion": 1.0, "num_decoder_layers": 6, "encoder_dim": 384,
           "encoder_ffn_dim": 2048, "final_epochs": 1}, 76_661_740, 76_499_395, 72, "1e-6"),
}
SIZE_S_PARAMS = {
    "backbone_depth": 18, "backbone_variant": "d", "backbone_width": 64, "encoder_dim": 0, "encoder_ffn_dim": 0,
    "hidden_dim": 256, "ffn_dim": 1024, "num_heads": 8, "fusion_blocks": 3, "fusion_expansion": 0.5,
    "num_decoder_layers": 3, "eval_decoder_layers": 0, "num_queries": 300, "sampling_points": [4, 4, 4],
    "sampling": "bilinear", "dn_queries": 200, "dn_label_noise": 0.5, "dn_box_noise": 1.0,
    "cost_class": 2.0, "cost_l1": 5.0, "cost_giou": 2.0, "loss_class": 1.0, "loss_l1": 5.0, "loss_giou": 2.0,
    "backbone_lr_mult": 1.0, "photometric": True, "zoom_out": True, "zoom_out_max": 4.0, "iou_crop": True,
    "iou_crop_prob": 0.8, "flip_prob": 0.5, "final_epochs": 3,
}


@pytest.mark.parametrize("size", list(SHIPPED))
def test_reference_configs(size):
    keys, total, one_class, epochs, rate = SHIPPED[size]
    path = CONFIG_DIR / f"rtdetrv2_{size}_coco.toml"
    cfg = load_config(path)
    header = " ".join(path.read_text().split("[data]")[0].replace("#", " ").split())
    name = {"mstar": "M*"}.get(size, size.upper())
    assert header.startswith(f"RT-DETRv2-{name} on full COCO")
    assert "Not trained yet: no accuracy is claimed" in header
    assert "Deviations from the papers:" in header and "no pretrained backbone" in header
    assert "fixed input size instead of multi-scale training" in header
    assert ("one learning rate" in header) == (rate is not None) and (rate is None or rate in header)
    assert (f"{epochs} epochs, where the first paper prints 72" in header) == (epochs != 72)
    final_epochs = keys.get("final_epochs", 3)
    last = "the last epoch," if final_epochs == 1 else f"the last {final_epochs} epochs,"
    assert f"stop for {last} where the paper says the last two" in header
    assert "32 GB card, without mixed precision" in header and cfg.optim.batch_size == 16
    reference = load_config(CONFIG_DIR / "rtdetrv2_s_coco.toml")
    assert cfg.model.family == "rtdetrv2" and reference.model.params == SIZE_S_PARAMS
    assert cfg.model.params == {**SIZE_S_PARAMS, **keys}
    assert cfg.data.input_size == (640, 640) and cfg.data.train_subset is None
    assert cfg.optim == dataclasses.replace(reference.optim, epochs=epochs) == OptimConfig(
        optimizer="adamw", lr=1e-4, batch_size=16, momentum=0.9, weight_decay=1e-4, warmup_steps=2000,
        schedule="constant", epochs=epochs, grad_clip=0.1, ema=True, ema_decay=0.9999, amp=False,
    )
    assert cfg.eval == reference.eval and (cfg.eval.score_thr, cfg.eval.max_det) == (0.001, 300)
    assert cfg.data == reference.data
    assert cfg.runtime == dataclasses.replace(reference.runtime, output_dir=f"runs/rtdetrv2_{size}_coco")
    with torch.device("meta"):
        models = [build("rtdetrv2", cfg.model.params, classes).model for classes in (80, 1)]
    assert [count(model) for model in models] == [total, one_class]
    assert len(models[0].decoder.layers) == cfg.model.params["num_decoder_layers"]
    assert models[0].decoder.eval_layers == (3 if size in ("s", "mstar") else len(models[0].decoder.layers))
    assert type(models[0].backbone.stage1[0]) is (BasicBlock if size in "sm" else Bottleneck)
    transform = build("rtdetrv2", {**TINY, **{k: cfg.model.params[k] for k in ("final_epochs", "iou_crop_prob")}}, 3)
    assert transform.train_transform(cfg.data).final_epochs == final_epochs


# --- export -----------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize("size", list(SIZES))
def test_export(tmp_path, size, variant):
    """The residual branches are switched on: with their initial zero weights the export would not show them."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    params = {
        "backbone_width": 16, "hidden_dim": 64, "ffn_dim": 128, "num_heads": 4, "fusion_blocks": 1, "num_queries": 30,
        **SIZES[size], **({"encoder_dim": 96, "encoder_ffn_dim": 80} if size == "x" else {}),
        "backbone_variant": variant,
    }
    torch.manual_seed(0)
    family = build("rtdetrv2", params, 3)
    with torch.no_grad():
        for block in blocks_of(family.model):
            closing_norm(block).weight.fill_(0.5)
    save_checkpoint(
        tmp_path / "model.pt", family="rtdetrv2", model_cfg=params,
        class_map=ClassMap((1, 2, 3), ("class 0", "class 1", "class 2")),
        model=family.model, ema_model=None, optimizer=None, step=0, epoch=0,
        meta={"config": {"data": {"input_size": [320, 320]}, "model": {"family": "rtdetrv2", "params": params}}},
    )
    report = export_onnx(tmp_path / "model.pt", tmp_path / "model.onnx")
    assert report["input_shape"] == [1, 3, 320, 320]
    assert report["output_shapes"] == [[1, 30, 3], [1, 30, 4]]
    assert report["max_abs_diff"] <= 1e-3, report
