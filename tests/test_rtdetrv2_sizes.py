"""RT-DETRv2 sizes M and L: the deeper backbones, the counts, and that size S is what it was."""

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
from libretensor.training.checkpoint import save_checkpoint
from libretensor.training.trainer import train

pytestmark = pytest.mark.usefixtures("one_thread")

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

SIZE_M = {"backbone_depth": 34, "num_decoder_layers": 4}
SIZE_L = {"backbone_depth": 50, "fusion_expansion": 1.0, "num_decoder_layers": 6}
SIZES = {"m": SIZE_M, "l": SIZE_L}
NARROW = {"backbone_width": 32, "hidden_dim": 128, "ffn_dim": 512, "num_queries": 100, "dn_queries": 100}
TINY = {
    "backbone_width": 8, "hidden_dim": 32, "ffn_dim": 48, "num_heads": 4, "fusion_blocks": 1,
    "num_queries": 10, "sampling_points": [2, 3, 1], "dn_queries": 12,
}
PRIOR = -4.595120

# Recorded from the code as it was before the key "backbone_depth" existed, each model built right after
# torch.manual_seed(0) on the CPU. "names" is the SHA-256 of the JSON list of [name, shape] of the state
# dict, "state" that of the names and the raw bytes of all its tensors, in order.
RECORDED_WITH_TORCH = "2.16.0+cpu"
RECORDED_SEED = 0
RECORDED = {
    "default": {
        "entries": 509,
        "names": "aaa7f7ba492ae187256ea1226a63546f799eb7572a87da66be00b591d22503f1",
        "state": "a4e81f26661828045147a34c4aec84158ef8705f766ab219297adcccbbae99fd",
    },
    "smoke": {
        "entries": 509,
        "names": "c24403ee18e4b00a07714b3edb8bd9cdec9566a17cb0e6f5305596d7b58713af",
        "state": "d887b712c914ee145b260a09f03f949aa5588f40c30ad6ba69739831cd811ce3",
    },
    "variant_a": {
        "entries": 497,
        "names": "c21afc8bca79258617c508bf1e66d84bcfc6311f5596091a913a01490f75da55",
        "state": "69242644e7abfec22e3fc00b3449bd8018b0c7a25ee1f23ccf3687cbc687101e",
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
    return count(net.backbone), count(net.encoder), count(net.selection) + count(net.label_table) + count(net.decoder)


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
    net = Rtdetrv2Net(num_classes, {**TINY, **SIZES[size], **params})
    if active:  # the zero weights of the initial state would hide most of the wiring
        with torch.no_grad():
            for block in blocks_of(net):
                closing_norm(block).weight.fill_(1.0)
            for name, param in net.named_parameters():
                if name.endswith(("offsets.weight", "weights.weight", "box_head.4.weight")):
                    param.normal_(std=0.1)
    return net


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
    assert list(RESNETS) == [18, 34, 50]


@pytest.mark.parametrize(
    ("num_classes", "params", "total"),
    [
        (80, SIZE_M, 30_779_528),
        (80, SIZE_L, 41_980_360),
        (80, {**SIZE_M, "backbone_variant": "a"}, 30_760_296),
        (80, {**SIZE_L, "backbone_variant": "a"}, 41_961_128),
        (1, SIZE_M, 30_718_698),
        (1, SIZE_L, 41_919_530),
        (81, SIZE_M, 30_779_528 + 770),
        (81, SIZE_L, 41_980_360 + 770),
        (80, {**SIZE_L, "fusion_expansion": 1}, 41_980_360),
        (80, {"backbone_depth": 18}, 19_675_496),
        (80, {"backbone_depth": 50, "num_decoder_layers": 6, "backbone_variant": "a"}, 35_663_528),
    ],
    ids=str,
)
def test_total_parameters(num_classes, params, total):
    assert count(meta_net(num_classes, **params)) == total


@pytest.mark.parametrize(
    ("params", "total", "expected"),
    [
        (SIZE_M, 30_779_528, (21_303_904, 4_965_120, 4_510_504)),
        (SIZE_L, 41_980_360, (23_527_264, 11_950_848, 6_502_248)),
        ({"backbone_depth": 50, "num_decoder_layers": 6}, 35_682_760, (23_527_264, 5_653_248, 6_502_248)),
        ({"backbone_depth": 34}, 29_783_656, (21_303_904, 4_965_120, 3_514_632)),
        ({"backbone_depth": 50}, 32_695_144, (23_527_264, 5_653_248, 3_514_632)),
        ({"fusion_expansion": 1.0}, 25_973_096, (11_195_744, 11_262_720, 3_514_632)),
        ({"num_decoder_layers": 6}, 22_663_112, (11_195_744, 4_965_120, 6_502_248)),
    ],
    ids=str,
)
def test_parameters_of_key_combinations(params, total, expected):
    net = meta_net(**params)
    assert parts(net) == expected and count(net) == total == sum(expected)


@pytest.mark.parametrize(
    ("params", "total", "expected", "one_class", "variant_a", "channels"),
    [
        (SIZE_M, 7_799_768, (5_330_480, 1_245_568, 1_223_720), 7_769_274, 7_797_064, (64, 128, 256)),
        (SIZE_L, 10_650_008, (5_895_344, 2_993_536, 1_761_128), 10_619_514, 10_647_304, (256, 512, 1024)),
        ({"backbone_depth": 50, "num_decoder_layers": 6}, 9_074_072, (5_895_344, 1_417_600, 1_761_128),
         9_043_578, 9_071_368, (256, 512, 1024)),
    ],
    ids=["m", "l", "depth 50, halved fusion"],
)
def test_parameters_of_narrow_models(params, total, expected, one_class, variant_a, channels):
    net = meta_net(**NARROW, **params)
    assert parts(net) == expected and count(net) == total
    assert count(meta_net(1, **NARROW, **params)) == one_class
    other = meta_net(**NARROW, **params, backbone_variant="a")
    assert count(other) == variant_a
    assert count(other.backbone) == expected[0] - (total - variant_a) == {64: 5_327_776, 256: 5_892_640}[channels[0]]
    assert net.backbone.channels == other.backbone.channels == channels
    fusion = 559_104 if params.get("fusion_expansion") == 1.0 else 165_120
    assert [count(m) for m in (net.encoder.td4, net.encoder.td3, net.encoder.bu4, net.encoder.bu5)] == [fusion] * 4
    assert {count(layer) for layer in net.decoder.layers} == {268_704}


@pytest.mark.parametrize(
    ("size", "stem_and_stages", "projections", "fusion", "layers", "rest"),
    [
        ("m", [28_768, 221_952, 1_116_416, 6_822_400, 13_114_368], [33_280, 66_048, 131_584], 657_920, 4, 9_475_624),
        ("l", [28_768, 215_808, 1_219_584, 7_098_368, 14_964_736], [131_584, 262_656, 524_800], 2_232_320, 6,
         18_453_096),
    ],
)
def test_parameters_per_module(size, stem_and_stages, projections, fusion, layers, rest):
    net = meta_net(**SIZES[size])
    backbone, encoder, selection, decoder = net.backbone, net.encoder, net.selection, net.decoder
    assert [count(backbone.stem), *(count(stage) for stage in stages(backbone))] == stem_and_stages
    assert [count(m) for m in (encoder.proj3, encoder.proj4, encoder.proj5)] == projections
    assert sum(projections) == {"m": 230_912, "l": 919_040}[size]
    assert count(encoder.aifi) == 789_760
    assert count(encoder.lat5) + count(encoder.lat4) == 132_096
    assert count(encoder.down3) + count(encoder.down4) == 1_180_672
    assert [count(m) for m in (encoder.td4, encoder.td3, encoder.bu4, encoder.bu5)] == [fusion] * 4
    assert (count(selection), count(net.label_table), count(decoder.pos_mlp)) == (219_476, 20_480, 133_888)
    assert [count(layer) for layer in decoder.layers] == [995_872] * layers
    assert (count(decoder.cls_head), count(decoder.box_head)) == (20_560, 132_612)
    assert count(net) - count(backbone) == rest
    assert count(net) - count(net.label_table) == {"m": 30_759_048, "l": 41_959_880}[size]
    attention = decoder.layers[0].cross_attention
    assert attention.num_heads * sum(attention.points) * net.num_queries * layers == {"m": 115_200, "l": 172_800}[size]


@pytest.mark.parametrize("variant", ["d", "a"])
def test_blocks_of_resnet_34(variant):
    backbone = meta_net(**SIZE_M, backbone_variant=variant).backbone
    assert [[count(block) for block in stage] for stage in stages(backbone)] == [
        [73_984] * 3,
        [230_144, *[295_424] * 3],
        [919_040, *[1_180_672] * 5],
        [3_673_088, *[4_720_640] * 2],
    ]
    blocks = blocks_of(backbone)
    assert len(blocks) == 16 and all(type(block) is BasicBlock for block in blocks)
    assert sum(not isinstance(block.shortcut, nn.Identity) for block in blocks) == 3
    assert count(backbone) == (21_303_904 if variant == "d" else 21_284_672)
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


def test_variants_differ_by_the_stem_only():
    for depth in (18, 34, 50):
        d, a = (meta_net(backbone_depth=depth, backbone_variant=v).backbone for v in "da")
        assert count(d) - count(a) == count(d.stem) - count(a.stem) == 19_232
        assert [count(s) for s in stages(d)] == [count(s) for s in stages(a)]


# --- structure of the backbones ---------------------------------------------------------------


@pytest.mark.parametrize("variant", ["d", "a"])
def test_strides_and_shortcuts_of_resnet_50(variant):
    backbone = meta_net(**SIZE_L, backbone_variant=variant).backbone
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
            assert isinstance(block.shortcut, nn.Identity) != down
            assert any(isinstance(m, nn.AvgPool2d) for m in block.shortcut.modules()) == (down and variant == "d")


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
            return F.relu(y + shortcut(name, x, down, False))
        first_stride, second_stride = (1, stride) if variant == "d" else (stride, 1)
        y = conv(f"{name}.conv2", conv(f"{name}.conv1", x, True, first_stride), True, second_stride)
        return F.relu(conv(f"{name}.conv3", y) + shortcut(name, x, down, first))

    if variant == "d":
        x = conv("stem.2", conv("stem.1", conv("stem.0", images, True, 2), True), True)
    else:
        x = conv("stem", images, True, 2)
    x = F.max_pool2d(x, 3, 2, padding=1)
    features = []
    for number, blocks in enumerate((3, 4, 6, 3), start=1):
        for index in range(blocks):
            x = block(f"stage{number}.{index}", x, number > 1 and index == 0, index == 0)
        features.append(x)
    return features[1:]


@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize("size", ["m", "l"])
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
    expansion = 4 if size == "l" else 1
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
@pytest.mark.parametrize(("name", "widths"), [("m", (128, 256, 512)), ("l", (512, 1024, 2048))])
def test_evaluation_shapes(name, widths, variant, size, level_sizes, num_queries):
    net = meta_net(**SIZES[name], backbone_variant=variant).eval()
    images = torch.empty(2, 3, *size, device="meta")
    features = net.backbone(images)
    assert net.backbone.channels == widths
    assert [tuple(f.shape[1:]) for f in features] == [(c, *s) for c, s in zip(widths, level_sizes, strict=True)]
    stage1 = net.backbone.stage1(net.backbone.pool(net.backbone.stem(images)))
    assert tuple(stage1.shape[1:]) == (256 if name == "l" else 64, size[0] // 4, size[1] // 4)
    fused = net.encoder(*features, level_sizes[-1])
    assert [tuple(f.shape[1:]) for f in fused] == [(256, *s) for s in level_sizes]
    raw = net(images)
    assert {k: tuple(v.shape) for k, v in raw.items()} == {
        "logits": (2, num_queries, 80), "boxes": (2, num_queries, 4),
    }


@pytest.mark.parametrize(("size", "layers"), [("m", 4), ("l", 6)])
def test_shapes_of_the_full_model_in_both_modes_at_a_small_input(size, layers):
    torch.manual_seed(0)
    net = Rtdetrv2Net(80, SIZES[size])
    images = torch.randn(2, 3, 64, 96)
    widths = (512, 1024, 2048) if size == "l" else (128, 256, 512)
    with torch.no_grad():
        features = net.eval().backbone(images)
        assert [tuple(f.shape) for f in features] == [(2, widths[0], 8, 12), (2, widths[1], 4, 6), (2, widths[2], 2, 3)]
        fused = net.encoder(*features, (2, 3))
        assert [tuple(f.shape) for f in fused] == [(2, 256, 8, 12), (2, 256, 4, 6), (2, 256, 2, 3)]
        raw = net.eval()(images, TARGETS)
        assert {k: tuple(v.shape) for k, v in raw.items()} == {"logits": (2, 126, 80), "boxes": (2, 126, 4)}
        raw = net.train()(images, TARGETS)
        without = net(images)["train"]
    train = raw["train"]
    assert set(raw) == {"logits", "boxes", "train"}
    assert raw["logits"].shape == (2, 126, 80) and raw["boxes"].shape == (2, 126, 4)
    assert train["dec_logits"].shape == (layers, 2, 326, 80) and train["dec_boxes"].shape == (layers, 2, 326, 4)
    assert train["enc_logits"].shape == (2, 126, 80) and train["enc_boxes"].shape == (2, 126, 4)
    assert train["size"].tolist() == [64, 96] and train["size"].dtype == torch.float32
    assert train["dn_slots"].tolist() == [200, 198]
    assert train["dn_ignore"].shape == (2, 200) and train["dn_ignore"].dtype == torch.bool
    assert torch.equal(raw["logits"], train["dec_logits"][-1, :, -126:])  # the output of the last layer
    assert without["dec_logits"].shape == (layers, 2, 126, 80)
    assert without["dn_slots"].tolist() == [0, 0] and without["dn_ignore"].shape == (2, 0)


@pytest.mark.parametrize(("size", "layers"), [("m", 4), ("l", 6)])
def test_training_shapes_at_full_size(size, layers):
    """The widths do not enter the output shapes, so a narrow network will do."""
    net = tiny_net(size, num_classes=80, num_queries=300, dn_queries=200).train()
    targets = [
        {"boxes": torch.tensor([[100.0, 100.0, 300.0, 200.0]]).repeat(n, 1), "labels": torch.zeros(n).long()}
        for n in (3, 7, 0, 12)
    ]
    with torch.no_grad():
        raw = net(torch.zeros(4, 3, 640, 640), targets)
    train = raw["train"]
    assert raw["logits"].shape == (4, 300, 80) and raw["boxes"].shape == (4, 300, 4)
    assert train["dec_logits"].shape == (layers, 4, 498, 80) and train["dec_boxes"].shape == (layers, 4, 498, 4)
    assert train["enc_logits"].shape == (4, 300, 80) and train["enc_boxes"].shape == (4, 300, 4)
    assert train["dn_slots"].tolist() == [198, 196, 0, 192] and train["dn_ignore"].shape == (4, 198)


@pytest.mark.parametrize("size", ["m", "l"])
def test_input_sizes(size):
    net = tiny_net(size)
    for training in (True, False):
        net.train(training)
        with pytest.raises(ValueError):
            meta_net(**TINY, **SIZES[size]).train(training)(torch.empty(1, 3, 650, 640, device="meta"))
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


@pytest.mark.parametrize(("size", "layers"), [("m", 4), ("l", 6)])
def test_state_dict_has_shared_heads_and_one_set_of_modules_per_layer(size, layers):
    net = meta_net(**SIZES[size])
    names = list(net.state_dict())
    decoder = {name.split(".")[1] for name in names if name.startswith("decoder.")}
    assert decoder == {"pos_mlp", "layers", "cls_head", "box_head"}
    assert {name.split(".")[2] for name in names if name.startswith("decoder.layers.")} == set(map(str, range(layers)))
    assert sum(name.endswith("cls_head.weight") for name in names) == 2  # query selection and decoder
    assert len(net.decoder.layers) == layers
    closing = [name for name in names if ".expand." in name]
    fusions = (net.encoder.td4, net.encoder.td3, net.encoder.bu4, net.encoder.bu5)
    if size == "l":
        assert not closing and all(count(fusion.expand) == 0 for fusion in fusions)
        assert all(isinstance(fusion.expand, nn.Identity) for fusion in fusions)
        assert all(fusion.main_entry.conv.out_channels == fusion.bypass.conv.out_channels == 256 for fusion in fusions)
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


# --- the S model is what it was ---------------------------------------------------------------


def _recorded_builds() -> dict[str, tuple[dict, int]]:
    smoke = load_config(CONFIG_DIR / "rtdetrv2_smoke_overfit.toml").model.params
    return {"default": ({}, 80), "smoke": (smoke, 80), "variant_a": ({"backbone_variant": "a"}, 3)}


def _state(name: str) -> dict[str, Tensor]:
    params, num_classes = _recorded_builds()[name]
    assert "backbone_depth" not in params
    torch.manual_seed(RECORDED_SEED)
    return build("rtdetrv2", params, num_classes).model.state_dict()


@pytest.mark.parametrize("name", list(RECORDED))
def test_names_and_shapes_of_the_depth_18_model_are_unchanged(name):
    """A checkpoint written before the other depths existed still loads strictly."""
    state = _state(name)
    names_and_shapes = json.dumps([[k, list(v.shape)] for k, v in state.items()])
    assert len(state) == RECORDED[name]["entries"]
    assert hashlib.sha256(names_and_shapes.encode()).hexdigest() == RECORDED[name]["names"]


@pytest.mark.skipif(torch.__version__ != RECORDED_WITH_TORCH, reason=f"recorded with torch {RECORDED_WITH_TORCH}")
@pytest.mark.parametrize("name", list(RECORDED))
def test_initial_state_of_the_depth_18_model_is_unchanged(name):
    """Same seed, same weights, bit for bit: earlier seeded runs stay repeatable."""
    digest = hashlib.sha256()
    for key, value in _state(name).items():
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    assert digest.hexdigest() == RECORDED[name]["state"]


def test_depth_18_is_the_default():
    torch.manual_seed(3)
    implicit = Rtdetrv2Net(5, TINY).state_dict()
    torch.manual_seed(3)
    explicit = Rtdetrv2Net(5, {**TINY, "backbone_depth": 18}).state_dict()
    assert list(implicit) == list(explicit) and all(torch.equal(v, explicit[k]) for k, v in implicit.items())
    assert count(build("rtdetrv2", {}, 80).model) == 19_675_496
    blocks = blocks_of(meta_net())
    assert len(blocks) == 8 and all(type(block) is BasicBlock for block in blocks)


# --- validation -------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [101, 152, 20, 0, -18, "50", 50.0, 34.0, True, False, None, [50]], ids=repr)
def test_invalid_depth(value):
    for construct in (lambda p: meta_net(5, **p), lambda p: build("rtdetrv2", p, 5)):
        with pytest.raises(ValueError, match="^backbone_depth must be one of 18, 34, 50, got"):
            construct({**TINY, "backbone_depth": value})


@pytest.mark.parametrize("depth", [18, 34, 50])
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
    assert net.backbone.channels == tuple(8 * (4 if depth == 50 else 1) * 2**k for k in (1, 2, 3))


@pytest.mark.parametrize("depth", [34, 50])
@pytest.mark.parametrize("width", [7, 6, 9, 64.0, "64", True])
def test_backbone_width_keeps_its_limits(depth, width):
    with pytest.raises(ValueError, match="backbone_width"):
        meta_net(5, backbone_depth=depth, backbone_width=width)


INTEGER_KEYS = [
    "backbone_depth", "backbone_width", "hidden_dim", "ffn_dim", "num_heads", "fusion_blocks", "num_decoder_layers",
    "num_queries", "dn_queries", "final_epochs",
]
FLOAT_KEYS = [
    "fusion_expansion", "dn_label_noise", "dn_box_noise", "cost_class", "cost_l1", "cost_giou", "loss_class",
    "loss_l1", "loss_giou", "backbone_lr_mult", "zoom_out_max", "flip_prob",
]


@pytest.mark.parametrize("key", INTEGER_KEYS)
def test_integer_keys_take_integers_only(key):
    default = {**NETWORK_DEFAULTS, "final_epochs": 2, **TINY}[key]
    assert type(default) is int
    build("rtdetrv2", {**TINY, key: default}, 3)
    for value in (float(default), str(default), True, None, [default]):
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
    assert count(as_integer) == count(as_float) == 41_980_360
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


@pytest.mark.parametrize("size", ["m", "l"])
@pytest.mark.parametrize("value", [0.5, 0.1, 2, 1.0001])
def test_one_learning_rate_at_every_depth(size, value):
    with pytest.raises(ValueError, match="^backbone_lr_mult must be 1.0"):
        build("rtdetrv2", {**TINY, **SIZES[size], "backbone_lr_mult": value}, 3)


# --- initial state ----------------------------------------------------------------------------


@pytest.mark.parametrize(("size", "layers"), [("m", 4), ("l", 6)])
def test_initial_boxes_and_heads(size, layers):
    net = tiny_net(size, active=False).train()
    images = torch.randn(2, 3, 64, 96)
    with torch.no_grad():
        train = net(images, TARGETS)["train"]
        reference = torch.cat([train["dec_boxes"][0][:, :-10], train["enc_boxes"]], 1)
    assert len(train["dec_boxes"]) == layers
    for boxes in train["dec_boxes"]:
        torch.testing.assert_close(boxes, reference, atol=2e-5, rtol=0)
    for part in (net.selection, net.decoder):
        torch.testing.assert_close(part.cls_head.bias, torch.full((5,), PRIOR), atol=1e-5, rtol=0)
        assert not part.box_head[-1].weight.any() and not part.box_head[-1].bias.any()
    assert len(net.decoder.layers) == layers
    for layer in net.decoder.layers:
        attention = layer.cross_attention
        assert not attention.weights.weight.any() and not attention.weights.bias.any()
        assert not attention.offsets.weight.any()
        assert torch.equal(attention.offsets.bias, net.decoder.layers[0].cross_attention.offsets.bias)
        assert attention.offsets.bias.view(4, 6, 2).abs().amax() == 3


@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize("size", ["m", "l"])
def test_one_normalisation_per_residual_block_starts_at_zero(size, variant):
    torch.manual_seed(0)
    net = Rtdetrv2Net(80, {**NARROW, **SIZES[size], "backbone_variant": variant})
    blocks = blocks_of(net.backbone)
    assert len(blocks) == 16
    zero = {id(closing_norm(block)) for block in blocks}
    norms = [m for m in net.backbone.modules() if isinstance(m, nn.BatchNorm2d)]
    assert sum(not m.weight.any() for m in norms) == len(zero) == 16
    for norm in norms:
        assert (norm.weight == (0.0 if id(norm) in zero else 1.0)).all() and not norm.bias.any()
        assert not norm.running_mean.any() and (norm.running_var == 1).all()
        assert (norm.eps, norm.momentum, norm.track_running_stats) == (1e-5, 0.1, True)
    for block in blocks:
        inner = [block.conv1.norm, block.conv2.norm] if size == "l" else [block.conv1.norm]
        inner += [m for m in block.shortcut.modules() if isinstance(m, nn.BatchNorm2d)]
        assert all((norm.weight == 1).all() for norm in inner)
    shortcuts = [m for block in blocks for m in block.shortcut.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(shortcuts) == (4 if size == "l" else 3)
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
    assert identities == (12 if size == "l" else 13)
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
    [({}, 43_528, 19_631_968), (SIZE_M, 55_592, 30_723_936), (SIZE_L, 107_112, 41_873_248)],
    ids=["s", "m", "l"],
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
@pytest.mark.parametrize(("size", "sets"), [("m", 9), ("l", 13)])
def test_forward_backward_and_one_step(size, sets, variant):
    torch.manual_seed(0)
    family = build("rtdetrv2", {**TINY, **SIZES[size], "backbone_variant": variant}, 5)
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
            f"decoder.layers.{(sets - 1) // 2 - 1}.ffn.0.weight", "decoder.cls_head.bias"} <= changed
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 96))
    assert out["logits"].shape == (1, 10, 5) and out["boxes"].isfinite().all()


@pytest.mark.parametrize("size", ["m", "l"])
def test_training_through_the_trainer(coco_dirs, size):
    cfg = config_from_dict({
        "data": {"input_size": [64, 64], "workers": 0,
                 **{k: str(coco_dirs[k]) for k in ("train_ann", "train_images", "val_ann", "val_images")}},
        "model": {"family": "rtdetrv2", "params": {**TINY, **SIZES[size], "final_epochs": 0}},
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


@pytest.mark.parametrize(
    ("size", "keys", "total", "one_class", "paper_rate"),
    [
        ("m", {"backbone_depth": 34, "fusion_expansion": 0.5, "num_decoder_layers": 4}, 30_779_528, 30_718_698, "5e-5"),
        ("l", {"backbone_depth": 50, "fusion_expansion": 1.0, "num_decoder_layers": 6}, 41_980_360, 41_919_530, "1e-5"),
    ],
)
def test_reference_configs(size, keys, total, one_class, paper_rate):
    path = CONFIG_DIR / f"rtdetrv2_{size}_coco.toml"
    cfg = load_config(path)
    header = " ".join(path.read_text().split("[data]")[0].replace("#", " ").split())
    assert f"RT-DETRv2-{size.upper()} " in header
    assert "Not trained yet: no accuracy is claimed" in header
    assert "no pretrained backbone" in header and "one learning rate" in header and paper_rate in header
    reference = load_config(CONFIG_DIR / "rtdetrv2_s_coco.toml")
    assert cfg.model.family == "rtdetrv2"
    assert cfg.model.params == {**reference.model.params, **keys}
    assert {k: cfg.model.params[k] for k in ("backbone_variant", "backbone_width", "hidden_dim", "ffn_dim")} == {
        "backbone_variant": "d", "backbone_width": 64, "hidden_dim": 256, "ffn_dim": 1024,
    }
    assert cfg.model.params["sampling_points"] == [4, 4, 4] and cfg.model.params["backbone_lr_mult"] == 1.0
    assert cfg.data.input_size == (640, 640) and cfg.data.train_subset is None
    assert cfg.optim == reference.optim == OptimConfig(
        optimizer="adamw", lr=1e-4, batch_size=16, momentum=0.9, weight_decay=1e-4, warmup_steps=2000,
        schedule="constant", epochs=72, grad_clip=0.1, ema=True, ema_decay=0.9999, amp=False,
    )
    assert cfg.eval == reference.eval and (cfg.eval.score_thr, cfg.eval.max_det) == (0.001, 300)
    assert cfg.data == reference.data
    assert cfg.runtime == dataclasses.replace(reference.runtime, output_dir=f"runs/rtdetrv2_{size}_coco")
    with torch.device("meta"):
        models = [build("rtdetrv2", cfg.model.params, classes).model for classes in (80, 1)]
    assert [count(model) for model in models] == [total, one_class]
    assert len(models[0].decoder.layers) == keys["num_decoder_layers"]
    assert type(models[0].backbone.stage1[0]) is (Bottleneck if size == "l" else BasicBlock)


# --- export -----------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["d", "a"])
@pytest.mark.parametrize("size", ["m", "l"])
def test_export(tmp_path, size, variant):
    """The residual branches are switched on: with their initial zero weights the export would not show them."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    params = {
        "backbone_width": 16, "hidden_dim": 64, "ffn_dim": 128, "num_heads": 4, "fusion_blocks": 1, "num_queries": 30,
        **SIZES[size], "backbone_variant": variant,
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
