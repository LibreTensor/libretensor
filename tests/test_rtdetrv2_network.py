"""RT-DETRv2 network."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from libretensor.boxes import cxcywh_to_xyxy
from libretensor.config import OptimConfig
from libretensor.models.rtdetrv2.denoise import attention_mask, build_denoising, slot_layout
from libretensor.models.rtdetrv2.network import (
    NETWORK_DEFAULTS,
    BasicBlock,
    Decoder,
    DeformableAttention,
    MultiHeadAttention,
    Rtdetrv2Net,
    initial_offsets,
    logit,
    make_anchors,
    sample,
    sincos_encoding,
)
from libretensor.training import trainer

SMOKE = {"backbone_width": 32, "hidden_dim": 128, "ffn_dim": 512, "num_queries": 100, "dn_queries": 100}
TINY = {
    "backbone_width": 8, "hidden_dim": 32, "ffn_dim": 48, "num_heads": 4, "fusion_blocks": 1,
    "num_queries": 10, "sampling_points": [2, 3, 1], "dn_queries": 12,
}
PRIOR = -4.595120


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def meta_net(num_classes: int = 80, **params) -> Rtdetrv2Net:
    """Network on the meta device: shapes without memory or initialisation."""
    with torch.device("meta"):
        return Rtdetrv2Net(num_classes, params)


def randomise(module: nn.Module) -> None:
    """Replace the zero weights of the initial state, which would hide most of the wiring."""
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith(("offsets.weight", "weights.weight", "box_head.4.weight")):
                param.normal_(std=0.1)
            elif name.endswith("conv2.norm.weight"):
                param.fill_(1.0)


def tiny_net(seed: int = 0, active: bool = True, num_classes: int = 5, **params) -> Rtdetrv2Net:
    torch.manual_seed(seed)
    net = Rtdetrv2Net(num_classes, {**TINY, **params})
    if active:
        randomise(net)
    return net


def target(boxes: list, labels: list[int]) -> dict:
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }


# Two, three and no ground truths in images of 64 x 96 (H x W).
TARGETS = [
    target([[10, 10, 40, 50], [50, 5, 90, 30]], [1, 4]),
    target([[0, 0, 96, 64], [20, 20, 30, 30], [60, 40, 90, 60]], [0, 2, 3]),
    target([], []),
]


@pytest.fixture()
def images() -> Tensor:
    return torch.randn(3, 3, 64, 96, generator=torch.Generator().manual_seed(1))


# --- configuration, counts and shapes ---------------------------------------------------------


def test_network_defaults():
    assert NETWORK_DEFAULTS == {
        "backbone_depth": 18, "backbone_variant": "d", "backbone_width": 64, "hidden_dim": 256, "ffn_dim": 1024, "num_heads": 8,
        "fusion_blocks": 3, "fusion_expansion": 0.5, "num_decoder_layers": 3, "num_queries": 300,
        "sampling_points": [4, 4, 4], "sampling": "bilinear",
        "dn_queries": 200, "dn_label_noise": 0.5, "dn_box_noise": 1.0,
    }


@pytest.mark.parametrize(
    ("num_classes", "params", "total"),
    [
        (80, {}, 19_675_496),
        (1, {}, 19_614_666),
        (80, {"backbone_variant": "a"}, 19_656_264),
        (80, {"fusion_expansion": 1}, 25_973_096),
        (80, SMOKE, 5_002_168),
        (1, SMOKE, 4_971_674),
    ],
)
def test_total_parameters(num_classes, params, total):
    assert count(meta_net(num_classes, **params)) == total


def test_parameters_per_module():
    net = meta_net()
    backbone, encoder, selection, decoder = net.backbone, net.encoder, net.selection, net.decoder
    assert count(backbone) == 11_195_744
    assert [count(m) for m in backbone.stem] == [928, 9_280, 18_560]
    stages = (backbone.stage1, backbone.stage2, backbone.stage3, backbone.stage4)
    assert [[count(block) for block in stage] for stage in stages] == [
        [73_984, 73_984], [230_144, 295_424], [919_040, 1_180_672], [3_673_088, 4_720_640],
    ]
    assert count(encoder) == 4_965_120
    assert [count(m) for m in (encoder.proj3, encoder.proj4, encoder.proj5)] == [33_280, 66_048, 131_584]
    assert count(encoder.aifi) == 789_760
    assert [count(m) for m in (encoder.lat5, encoder.lat4)] == [66_048] * 2
    assert [count(m) for m in (encoder.td4, encoder.td3, encoder.bu4, encoder.bu5)] == [657_920] * 4
    assert [count(m) for m in (encoder.down3, encoder.down4)] == [590_336] * 2
    assert count(encoder.td4.blocks[0]) == 164_352
    assert count(selection.project) + count(selection.norm) == 66_304
    assert count(selection) == 219_476
    assert (count(selection.cls_head), count(selection.box_head)) == (20_560, 132_612)
    assert count(net.label_table) == 20_480
    assert count(decoder.pos_mlp) == 133_888
    assert [count(layer) for layer in decoder.layers] == [995_872] * 3
    attention = decoder.layers[0].cross_attention
    parts = (attention.offsets, attention.weights, attention.value, attention.out)
    assert [count(m) for m in parts] == [49_344, 24_672, 65_792, 65_792]
    assert (count(decoder.cls_head), count(decoder.box_head)) == (20_560, 132_612)
    assert count(selection) + count(net.label_table) + count(decoder) == 3_514_632


def test_parameters_of_the_other_variants():
    assert count(meta_net(backbone_variant="a").backbone) == 11_176_512
    smoke = meta_net(**SMOKE)
    decoder_side = count(smoke.selection) + count(smoke.label_table) + count(smoke.decoder)
    assert (count(smoke.backbone), count(smoke.encoder), decoder_side) == (2_801_584, 1_245_568, 955_016)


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
def test_evaluation_shapes(size, level_sizes, num_queries, variant):
    net = meta_net(backbone_variant=variant).eval()
    images = torch.empty(2, 3, *size, device="meta")
    features = net.backbone(images)
    widths = (128, 256, 512)
    assert [tuple(f.shape[1:]) for f in features] == [(c, *s) for c, s in zip(widths, level_sizes, strict=True)]
    fused = net.encoder(*features, level_sizes[-1])
    assert [tuple(f.shape[1:]) for f in fused] == [(256, *s) for s in level_sizes]
    raw = net(images)
    assert {k: tuple(v.shape) for k, v in raw.items()} == {
        "logits": (2, num_queries, 80), "boxes": (2, num_queries, 4),
    }


def test_training_shapes_at_full_size():
    """The widths do not enter the output shapes, so a narrow network will do."""
    net = tiny_net(num_classes=80, num_queries=300, dn_queries=200).train()
    targets = [
        {"boxes": torch.tensor([[100.0, 100.0, 300.0, 200.0]]).repeat(n, 1), "labels": torch.zeros(n).long()}
        for n in (3, 7, 0, 12)
    ]
    images = torch.zeros(4, 3, 640, 640)
    with torch.no_grad():
        raw = net(images, targets)
        without = net(images)["train"]
    train = raw["train"]
    assert raw["logits"].shape == (4, 300, 80) and raw["boxes"].shape == (4, 300, 4)
    assert train["size"].tolist() == [640, 640]
    assert train["dec_logits"].shape == (3, 4, 498, 80) and train["dec_boxes"].shape == (3, 4, 498, 4)
    assert train["enc_logits"].shape == (4, 300, 80) and train["enc_boxes"].shape == (4, 300, 4)
    assert train["dn_slots"].tolist() == [198, 196, 0, 192]
    assert train["dn_ignore"].shape == (4, 198) and train["dn_ignore"].dtype == torch.bool
    assert without["dec_logits"].shape == (3, 4, 300, 80)
    assert without["dn_slots"].tolist() == [0] * 4 and without["dn_ignore"].shape == (4, 0)


@pytest.mark.parametrize("shape", [(1, 3, 650, 640), (1, 3, 64, 50), (1, 3, 0, 64), (1, 1, 64, 64), (3, 64, 64)])
@pytest.mark.parametrize("training", [True, False])
def test_invalid_images(shape, training):
    net = meta_net(**TINY).train(training)
    with pytest.raises(ValueError):
        net(torch.empty(shape, device="meta"))


def test_training_needs_more_than_one_value_per_channel():
    net = tiny_net()
    image = torch.randn(1, 3, 32, 32)
    with pytest.raises(ValueError, match="32x32 with batch size 1.*more than one value per channel.*stride 32"):
        net.train()(image)
    with pytest.raises(ValueError, match="more than one value per channel"):
        trainer._check_forward(net, (32, 32), takes_targets=True)
    assert net.eval()(image)["logits"].shape == (1, 10, 5)
    net.train()
    assert net(torch.randn(2, 3, 32, 32))["logits"].shape == (2, 10, 5)
    for size in ((32, 64), (64, 32)):
        trainer._check_forward(net, size, takes_targets=True)


def test_number_of_targets_must_match(images):
    with pytest.raises(ValueError, match="3 images but 2 targets"):
        tiny_net().train()(images, TARGETS[:2])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("backbone_variant", "b"), ("backbone_width", 7), ("backbone_width", 6), ("backbone_width", 9),
        ("backbone_width", 64.0), ("hidden_dim", 4), ("hidden_dim", 34), ("hidden_dim", 36), ("hidden_dim", "256"),
        ("ffn_dim", 0), ("num_heads", 0), ("num_heads", True), ("fusion_blocks", 0),
        ("fusion_expansion", 0), ("fusion_expansion", 1.5), ("fusion_expansion", 0.001),
        ("num_decoder_layers", 0), ("num_queries", 0),
        ("sampling_points", [4, 4]), ("sampling_points", [4, 0, 4]), ("sampling_points", [4, 4.0, 4]),
        ("sampling_points", 4), ("sampling", "nearest"),
        ("dn_queries", -1), ("dn_label_noise", 1.5), ("dn_box_noise", 0), ("dn_box_noise", 1.1),
    ],
)
def test_invalid_parameters(key, value):
    with pytest.raises(ValueError, match=key):
        meta_net(5, **{key: value})


def test_invalid_number_of_classes():
    with pytest.raises(ValueError, match="num_classes"):
        meta_net(0)


# --- positional encoding, inverse sigmoid, anchors --------------------------------------------


def test_positional_encoding():
    small = sincos_encoding(3, 4, 8)
    assert small.shape == (12, 8) and small.dtype == torch.float32
    expected = {
        (0, 0): (0, 0, 1, 1, 0, 0, 1, 1),
        (1, 2): (0.841471, 0.010000, 0.540302, 0.999950, 0.909297, 0.019999, -0.416147, 0.999800),
        (3, 1): (0.141120, 0.029996, -0.989992, 0.999550, 0.841471, 0.010000, 0.540302, 0.999950),
    }
    for (i, j), row in expected.items():
        torch.testing.assert_close(small[j * 4 + i], torch.tensor(row, dtype=torch.float32), atol=1e-5, rtol=0)

    large = sincos_encoding(20, 20, 256)
    channels = [0, 1, 32, 63, 64, 65, 127, 128, 129, 192, 193, 255]
    expected = {
        (0, 0): (0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1),
        (3, 5): (0.141120, 0.517306, 0.029996, 0.000346, -0.989992, -0.855801, 1.000000,
                 -0.958924, -0.927709, 0.283662, -0.373303, 1.000000),
        (19, 19): (0.149877, -0.678236, 0.188859, 0.002194, 0.988705, -0.734845, 0.999998,
                   0.149877, -0.678236, 0.988705, -0.734845, 0.999998),
    }
    for (i, j), row in expected.items():
        torch.testing.assert_close(
            large[j * 20 + i, channels], torch.tensor(row, dtype=torch.float32), atol=1e-5, rtol=0
        )


def test_logit():
    x = [0.0, 0.00625, 0.05, 0.1, 0.2, 0.5, 1.0, -0.5, 1.5]
    y = [-11.512925, -5.068904, -2.944439, -2.197225, -1.386294, 0.0, 11.512925, -11.512925, 11.512925]
    torch.testing.assert_close(logit(torch.tensor(x)), torch.tensor(y), atol=1e-5, rtol=0)
    near = logit(torch.tensor([1e-6, 0.99375]))  # float32 loses accuracy towards 1
    torch.testing.assert_close(near, torch.tensor([-11.512924, 5.068904]), atol=1e-4, rtol=0)
    assert logit(torch.tensor([0.3], dtype=torch.bfloat16)).dtype == torch.float32


def test_anchors():
    square = make_anchors([(80, 80), (40, 40), (20, 20)], (640, 640))
    assert square.shape == (8400, 4) and square.dtype == torch.float32
    wide = make_anchors([(8, 12), (4, 6), (2, 3)], (64, 96))
    assert wide.shape == (126, 4)
    expected = [
        (square, 0, (0.00625, 0.00625, 0.05, 0.05)),
        (square, 79, (0.99375, 0.00625, 0.05, 0.05)),
        (square, 80, (0.00625, 0.01875, 0.05, 0.05)),
        (square, 6399, (0.99375, 0.99375, 0.05, 0.05)),
        (square, 6400, (0.0125, 0.0125, 0.1, 0.1)),
        (square, 7999, (0.9875, 0.9875, 0.1, 0.1)),
        (square, 8000, (0.025, 0.025, 0.2, 0.2)),
        (square, 8399, (0.975, 0.975, 0.2, 0.2)),
        (wide, 0, (0.041667, 0.0625, 0.05, 0.05)),
        (wide, 12, (0.041667, 0.1875, 0.05, 0.05)),
        (wide, 95, (0.958333, 0.9375, 0.05, 0.05)),
        (wide, 96, (0.083333, 0.125, 0.1, 0.1)),
        (wide, 119, (0.916667, 0.875, 0.1, 0.1)),
        (wide, 120, (0.166667, 0.25, 0.2, 0.2)),
        (wide, 125, (0.833333, 0.75, 0.2, 0.2)),
    ]
    for anchors, n, row in expected:
        torch.testing.assert_close(anchors[n], torch.tensor(row), atol=1e-5, rtol=0)
    torch.testing.assert_close(
        logit(square[0]), torch.tensor([-5.068904, -5.068904, -2.944439, -2.944439]), atol=1e-5, rtol=0
    )


# --- sampling and attention -------------------------------------------------------------------

SAMPLES = [
    # location, bilinear, discrete
    ((0.5, 0.5), 6.5, 7),
    ((0.375, 0.5), 6.0, 6),
    ((0.3, 0.6), 6.9, 6),
    ((0.125, 1 / 6), 1.0, 1),
    ((0, 0), 0.25, 1),
    ((0.05, 0.95), 4.095, 9),
    ((1, 1), 3.0, 12),
    ((-0.1, 0.5), 0.5, 5),
    ((1.2, 0.3), 0.0, 4),
    ((0.62, 0.41), 5.9, 7),
    ((0.75, 2 / 3), 9.5, 12),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sampling(dtype):
    grid = torch.arange(1, 13, dtype=dtype).view(1, 1, 3, 4)
    locations, bilinear, discrete = zip(*SAMPLES, strict=True)
    points = torch.tensor(locations, dtype=dtype)[None, None]
    for mode, expected in (("bilinear", bilinear), ("discrete", discrete)):
        out = sample(grid, points, mode)
        assert out.shape == (1, 1, 1, len(SAMPLES))
        torch.testing.assert_close(out[0, 0, 0], torch.tensor(expected, dtype=dtype), atol=1e-5, rtol=0)


def test_discrete_sampling_of_extreme_locations():
    grid = torch.arange(1, 13, dtype=torch.float32).view(1, 1, 3, 4)
    points = torch.tensor([[1e30, 1e30], [-1e30, -1e30], [math.inf, 0.0]])[None, None]
    assert sample(grid, points, "discrete").flatten().tolist() == [12, 1, 4]
    sample(grid, torch.full((1, 1, 1, 2), math.nan), "discrete")  # any cell, but no invalid index


@pytest.mark.parametrize(
    ("offset", "points", "expected"),
    [
        ((1, 0), 4, (0.525, 0.4)),
        ((4, 4), 4, (0.6, 0.45)),
        ((-2, 2), 4, (0.45, 0.425)),
        ((-1, -1), 2, (0.45, 0.375)),
        ((0, -1), 1, (0.5, 0.35)),
        ((-1.5, 2.0), 4, (0.4625, 0.425)),
    ],
)
def test_sampling_locations(offset, points, expected):
    attention = DeformableAttention(8, 2, (3, points, 5), "bilinear")
    with torch.no_grad():
        attention.offsets.weight.zero_()
        attention.offsets.bias.copy_(torch.tensor(offset, dtype=torch.float32).repeat(2 * (8 + points)))
    locations = attention.locations(torch.randn(1, 1, 8), torch.tensor([[[0.5, 0.4, 0.2, 0.1]]]))
    assert locations.shape == (1, 1, 2, 8 + points, 2)
    for point in locations[0, 0, :, 3 : 3 + points].reshape(-1, 2):
        torch.testing.assert_close(point, torch.tensor(expected), atol=1e-5, rtol=0)


def test_initial_offsets():
    directions = torch.tensor(
        [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]], dtype=torch.float32
    )
    ranks = torch.tensor([1, 2, 3, 4] * 3, dtype=torch.float32)
    torch.testing.assert_close(
        initial_offsets(8, (4, 4, 4)), directions[:, None] * ranks[:, None], atol=1e-5, rtol=0
    )
    ranks = torch.tensor([1, 2, 1, 2, 3, 1], dtype=torch.float32)
    torch.testing.assert_close(
        initial_offsets(4, (2, 3, 1)), directions[::2, None] * ranks[:, None], atol=1e-5, rtol=0
    )


def reference_mha(net: MultiHeadAttention, q: Tensor, k: Tensor, v: Tensor, allowed: Tensor | None) -> Tensor:
    width = q.shape[-1] // net.num_heads
    heads = []
    for m in range(net.num_heads):
        part = slice(m * width, (m + 1) * width)
        scores = torch.einsum("bid,bjd->bij", net.query(q)[..., part], net.key(k)[..., part]) / width**0.5
        if allowed is not None:
            scores = torch.where(allowed, scores, -math.inf)
        heads.append(torch.einsum("bij,bjd->bid", scores.softmax(-1), net.value(v)[..., part]))
    return net.out(torch.cat(heads, -1))


@pytest.mark.parametrize("masked", [False, True])
def test_multi_head_attention(masked):
    torch.manual_seed(0)
    net = MultiHeadAttention(12, 3).double()
    q, k, v = torch.randn(3, 2, 5, 12, dtype=torch.float64)
    allowed = (torch.rand(2, 5, 5) > 0.5) | torch.eye(5, dtype=torch.bool) if masked else None
    torch.testing.assert_close(net(q, k, v, allowed), reference_mha(net, q, k, v, allowed))


def cell(level: Tensor, i: int, j: int) -> Tensor | float:
    rows, cols = level.shape[:2]
    return level[j, i] if 0 <= i < cols and 0 <= j < rows else 0.0


def reference_deformable(net: DeformableAttention, x: Tensor, ref: Tensor, memory: Tensor, sizes: list) -> Tensor:
    """Every sampling point on its own."""
    heads, points = net.num_heads, net.points
    width, total = memory.shape[-1] // heads, sum(points)
    values, offsets, weights = net.value(memory), net.offsets(x), net.weights(x)
    out = torch.zeros_like(x)
    for b in range(x.shape[0]):
        levels = [
            part.reshape(*size, -1) for part, size in zip(values[b].split([r * c for r, c in sizes]), sizes)
        ]
        for t in range(x.shape[1]):
            for m in range(heads):
                att = weights[b, t, m * total : (m + 1) * total].softmax(-1)
                p = 0
                for level, (rows, cols), n in zip(levels, sizes, points, strict=True):
                    level = level[..., m * width : (m + 1) * width]
                    for _ in range(n):
                        dx, dy = offsets[b, t, 2 * (m * total + p) :][:2].tolist()
                        cx, cy, w, h = ref[b, t].tolist()
                        loc_x, loc_y = cx + dx * 0.5 / n * w, cy + dy * 0.5 / n * h
                        if net.mode == "discrete":
                            i = min(max(math.floor(loc_x * cols), 0), cols - 1)
                            j = min(max(math.floor(loc_y * rows), 0), rows - 1)
                            value = level[j, i]
                        else:
                            u, v = loc_x * cols - 0.5, loc_y * rows - 0.5
                            i, j = math.floor(u), math.floor(v)
                            a, c = u - i, v - j
                            value = (
                                (1 - c) * (1 - a) * cell(level, i, j) + (1 - c) * a * cell(level, i + 1, j)
                                + c * (1 - a) * cell(level, i, j + 1) + c * a * cell(level, i + 1, j + 1)
                            )
                        out[b, t, m * width : (m + 1) * width] += att[p] * value
                        p += 1
    return net.out(out)


@pytest.mark.parametrize("mode", ["bilinear", "discrete"])
def test_deformable_attention_equals_the_point_by_point_reference(mode):
    torch.manual_seed(0)
    net = DeformableAttention(12, 3, (2, 3, 1), mode)
    with torch.no_grad():
        net.offsets.weight.normal_(std=0.5)
    sizes = [(4, 6), (2, 3), (1, 2)]
    x, memory = torch.randn(2, 5, 12), torch.randn(2, 32, 12)
    ref = torch.rand(2, 5, 4)
    with torch.no_grad():
        out = net(x, ref, memory, sizes)
        torch.testing.assert_close(out, reference_deformable(net, x, ref, memory, sizes), atol=1e-5, rtol=1e-4)


def test_gradient_of_the_sampling():
    torch.manual_seed(0)
    sizes = [(4, 6), (2, 3), (1, 2)]
    for mode in ("bilinear", "discrete"):
        net = DeformableAttention(12, 3, (2, 3, 1), mode)
        memory = torch.randn(1, 32, 12, requires_grad=True)
        net(torch.randn(1, 5, 12), torch.rand(1, 5, 4), memory, sizes).square().sum().backward()
        assert memory.grad.abs().sum() > 0
        assert all(m.weight.grad.abs().sum() > 0 for m in (net.weights, net.value, net.out))
        if mode == "bilinear":
            assert net.offsets.weight.grad.abs().sum() > 0
        else:
            assert net.offsets.weight.grad is None and net.offsets.bias.grad is None


# --- wiring -----------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["d", "a"])
def test_backbone_and_encoder_equal_the_functional_reference(variant):
    net = tiny_net(backbone_variant=variant).double()
    images = torch.randn(2, 3, 64, 96, dtype=torch.float64)
    for module in net.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.momentum = 1.0  # one pass sets the running statistics, so that no signal fades out
    sizes = (2, 3)
    with torch.no_grad():
        net.encoder(*net.backbone(images), sizes)
        net.eval()
        state = net.state_dict()

        def conv(name: str, x: Tensor, act=None, stride: int = 1) -> Tensor:
            weight = state[f"{name}.conv.weight"]
            x = F.conv2d(x, weight, stride=stride, padding=weight.shape[-1] // 2)
            stats = (state[f"{name}.norm.{k}"] for k in ("running_mean", "running_var", "weight", "bias"))
            x = F.batch_norm(x, *stats, eps=1e-5)
            return act(x) if act else x

        def block(name: str, x: Tensor, down: bool) -> Tensor:
            y = conv(f"{name}.conv2", conv(f"{name}.conv1", x, F.relu, 2 if down else 1))
            if down and variant == "d":
                x = conv(f"{name}.shortcut.1", F.avg_pool2d(x, 2))
            elif down:
                x = conv(f"{name}.shortcut", x, stride=2)
            return F.relu(x + y)

        def fusion(name: str, first: Tensor, second: Tensor) -> Tensor:
            x = torch.cat([first, second], 1)
            a = conv(f"{name}.main_entry", x, F.silu)
            a = F.silu(conv(f"{name}.blocks.0.conv3", a) + conv(f"{name}.blocks.0.conv1", a))
            return conv(f"{name}.expand", a + conv(f"{name}.bypass", x, F.silu), F.silu)

        def up(x: Tensor) -> Tensor:
            return x.repeat_interleave(2, 2).repeat_interleave(2, 3)

        if variant == "d":
            x = conv("backbone.stem.0", images, F.relu, 2)
            x = conv("backbone.stem.2", conv("backbone.stem.1", x, F.relu), F.relu)
        else:
            x = conv("backbone.stem", images, F.relu, 2)
        x = F.max_pool2d(x, 3, 2, padding=1)
        features = []
        for stage in (1, 2, 3, 4):
            x = block(f"backbone.stage{stage}.1", block(f"backbone.stage{stage}.0", x, stage > 1), False)
            features.append(x)
        p3, p4, p5 = (conv(f"encoder.proj{k}", f) for k, f in zip((3, 4, 5), features[1:], strict=True))

        aifi = net.encoder.aifi
        t = torch.stack([p5[:, :, j, i] for j in range(2) for i in range(3)], 1)
        q = t + sincos_encoding(2, 3, 32)
        t = aifi.norm1(t + reference_mha(aifi.attention, q, q, t, None))
        t = aifi.norm2(t + aifi.ffn[2](F.relu(aifi.ffn[0](t))))
        f5 = torch.stack([torch.stack([t[:, j * 3 + i] for i in range(3)], -1) for j in range(2)], -2)

        l5 = conv("encoder.lat5", f5, F.silu)
        l4 = conv("encoder.lat4", fusion("encoder.td4", up(l5), p4), F.silu)
        o3 = fusion("encoder.td3", up(l4), p3)
        o4 = fusion("encoder.bu4", conv("encoder.down3", o3, F.silu, 2), l4)
        o5 = fusion("encoder.bu5", conv("encoder.down4", o4, F.silu, 2), l5)

        got = net.encoder(*net.backbone(images), sizes)
        for value, expected in zip(got, (o3, o4, o5), strict=True):
            assert expected.std() > 0.1
            torch.testing.assert_close(value, expected, atol=1e-8, rtol=1e-8)


def mlp(layers: nn.Sequential, x: Tensor) -> Tensor:
    linear = [m for m in layers if isinstance(m, nn.Linear)]
    for layer in linear[:-1]:
        x = F.relu(layer(x))
    return linear[-1](x)


def test_selection_and_decoder_equal_the_reference(images):
    """Whole training forward after the encoder, rebuilt from the sub-modules."""
    net = tiny_net().train()
    sizes = [(8, 12), (4, 6), (2, 3)]
    with torch.no_grad():
        torch.manual_seed(3)
        raw = net(images, TARGETS)
        train = raw["train"]
        torch.manual_seed(3)
        dn = build_denoising(TARGETS, (64, 96), 5, 12, 0.5, 1.0)

        features = net.encoder(*net.backbone(images), sizes[-1])
        memory = torch.cat(
            [torch.stack([f[:, :, j, i] for j in range(r) for i in range(c)], 1)
             for f, (r, c) in zip(features, sizes, strict=True)], 1
        )
        e = net.selection.norm(net.selection.project(memory))
        enc_logits = net.selection.cls_head(e)
        enc_boxes = (mlp(net.selection.box_head, e) + logit(make_anchors(sizes, (64, 96)))).sigmoid()
        content, ref = [], []
        for b in range(3):
            order = sorted(range(126), key=lambda n: -enc_logits[b, n].max().item())[:10]
            torch.testing.assert_close(train["enc_logits"][b], enc_logits[b, order], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(train["enc_boxes"][b], enc_boxes[b, order], atol=1e-5, rtol=0)
            content.append(torch.cat([net.label_table.weight[dn.labels[b]], e[b, order]]))
            ref.append(torch.cat([dn.boxes[b], enc_boxes[b, order]]))
        h, ref = torch.stack(content), torch.stack(ref)
        allowed = attention_mask(dn.layout, 10)
        assert h.shape[1] == 22 and len(net.decoder.layers) == 3
        for index, layer in enumerate(net.decoder.layers):
            pos = mlp(net.decoder.pos_mlp, ref)
            h = layer.norm1(h + reference_mha(layer.self_attention, h + pos, h + pos, h, allowed))
            h = layer.norm2(h + reference_deformable(layer.cross_attention, h + pos, ref, memory, sizes))
            h = layer.norm3(h + mlp(layer.ffn, h))
            ref = (mlp(net.decoder.box_head, h) + logit(ref)).sigmoid()
            torch.testing.assert_close(train["dec_logits"][index], net.decoder.cls_head(h), atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(train["dec_boxes"][index], ref, atol=1e-4, rtol=0)
        assert torch.equal(train["dn_slots"], dn.layout.slots) and torch.equal(train["dn_ignore"], dn.ignore)


def test_heads_and_positional_mlp_are_shared():
    net = tiny_net()
    names = list(net.state_dict())
    for part in ("decoder.cls_head.weight", "decoder.box_head.0.weight", "decoder.pos_mlp.0.weight"):
        assert names.count(part) == 1
    assert not [n for n in names if n.startswith("decoder.layers") and ("head" in n or "pos_mlp" in n)]
    layers = net.decoder.layers
    assert len({id(p) for layer in layers for p in layer.parameters()}) == 3 * len(list(layers[0].parameters()))
    assert {id(p) for p in net.selection.parameters()}.isdisjoint(id(p) for p in net.decoder.parameters())


# --- raw outputs ------------------------------------------------------------------------------


def test_raw_output_contract(images):
    net = tiny_net()
    evaluation = net.eval()(images)
    assert list(evaluation) == ["logits", "boxes"]
    raw = net.train()(images, TARGETS)
    assert list(raw) == ["logits", "boxes", "train"]
    train = raw["train"]
    assert {k: (tuple(v.shape), v.dtype) for k, v in train.items()} == {
        "size": ((2,), torch.float32),
        "dec_logits": ((3, 3, 22, 5), torch.float32),
        "dec_boxes": ((3, 3, 22, 4), torch.float32),
        "enc_logits": ((3, 10, 5), torch.float32),
        "enc_boxes": ((3, 10, 4), torch.float32),
        "dn_slots": ((3,), torch.int64),
        "dn_ignore": ((3, 12), torch.bool),
    }
    assert train["size"].tolist() == [64, 96]
    assert train["dn_slots"].tolist() == [12, 12, 0]
    assert torch.equal(raw["logits"], train["dec_logits"][-1, :, 12:])
    pixels = cxcywh_to_xyxy(train["dec_boxes"][-1, :, 12:]) * torch.tensor([96.0, 64.0, 96.0, 64.0])
    limit = torch.tensor([96.0, 64.0, 96.0, 64.0])
    torch.testing.assert_close(raw["boxes"], pixels.clamp(min=0).minimum(limit))
    assert (pixels < 0).any() or (pixels > limit).any()  # otherwise nothing was clipped


def test_selection_is_sorted_by_score(images):
    scores = tiny_net().train()(images)["train"]["enc_logits"].amax(-1)
    assert (scores.diff(dim=1) <= 0).all()


def test_evaluation_ignores_the_targets(images):
    net = tiny_net().eval()
    state = torch.random.get_rng_state()
    with_targets, without = net(images, TARGETS), net(images)
    assert list(with_targets) == ["logits", "boxes"]
    assert all(torch.equal(with_targets[k], without[k]) for k in without)
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("case", ["no targets", "no queries", "empty images"])
def test_training_without_denoising_queries(images, case, monkeypatch):
    net = tiny_net(dn_queries=0 if case == "no queries" else 12).train()
    masks = []
    forward = net.decoder.forward
    monkeypatch.setattr(net.decoder, "forward", lambda *args: masks.append(args[4]) or forward(*args))
    targets = {"no targets": None, "no queries": TARGETS, "empty images": [target([], [])] * 3}[case]
    train = net(images, targets)["train"]
    assert masks == [None]
    assert train["dec_logits"].shape == (3, 3, 10, 5)
    assert train["dn_slots"].tolist() == [0, 0, 0] and train["dn_slots"].dtype == torch.int64
    assert train["dn_ignore"].shape == (3, 0) and train["dn_ignore"].dtype == torch.bool


# --- independence of the query groups ---------------------------------------------------------


def test_ordinary_queries_do_not_depend_on_the_denoising_queries(images):
    net = tiny_net().train()
    plain = net(images)
    for targets in (TARGETS, [TARGETS[2], TARGETS[0], TARGETS[1]]):
        raw = net(images, targets)
        torch.testing.assert_close(raw["logits"], plain["logits"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(raw["boxes"], plain["boxes"], atol=1e-3, rtol=0)  # pixels
        for key in ("dec_logits", "dec_boxes"):
            torch.testing.assert_close(raw["train"][key][:, :, 12:], plain["train"][key], atol=1e-5, rtol=1e-5)


def test_decoder_isolates_groups_and_padding():
    torch.manual_seed(0)
    decoder = Decoder(32, 48, 4, 3, (2, 3, 1), "bilinear", 5)
    randomise(decoder)
    sizes, num_gt, queries = [(8, 12), (4, 6), (2, 3)], [2, 3, 0], 3
    memory, content, ref = torch.randn(3, 126, 32), torch.randn(3, 11, 32), torch.rand(3, 11, 4)
    allowed = attention_mask(slot_layout(num_gt, 8), queries)

    def same(a: Tensor, b: Tensor) -> None:
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    with torch.no_grad():
        base = decoder(content, ref, memory, sizes, allowed)
        assert all(out.isfinite().all() for out in base)

        def changed(image: int, slots: slice) -> tuple[Tensor, Tensor]:
            c, r = content.clone(), ref.clone()
            c[image, slots], r[image, slots] = torch.randn_like(c[image, slots]), torch.rand_like(r[image, slots])
            return decoder(c, r, memory, sizes, allowed)

        for out, expected in zip(changed(0, slice(4, 8)), base, strict=True):  # second group of image 0
            same(out[:, 0, :4], expected[:, 0, :4])
            same(out[:, 0, 8:], expected[:, 0, 8:])
            assert (out[:, 0, 4:8] - expected[:, 0, 4:8]).abs().max() > 1e-2
        for out, expected in zip(changed(1, slice(6, 8)), base, strict=True):  # padding of image 1
            same(out[:, 1, :6], expected[:, 1, :6])
            same(out[:, 1, 8:], expected[:, 1, 8:])

        for b, n in enumerate(num_gt):  # every image on its own, without padding
            layout = slot_layout([n], 8)
            keep = [*range(int(layout.slots[0])), 8, 9, 10]
            mask = attention_mask(layout, queries)
            alone = decoder(content[b : b + 1, keep], ref[b : b + 1, keep], memory[b : b + 1], sizes, mask)
            for out, expected in zip(alone, base, strict=True):
                same(out[:, 0], expected[:, b, keep])


# --- gradients --------------------------------------------------------------------------------


def has_gradient(module: nn.Module) -> bool:
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_box_gradient_reaches_exactly_the_previous_layer(images):
    net = tiny_net().train()
    deltas, features = [], []

    def record(_module, args, out) -> None:
        features.append(args[0])
        deltas.append(out)

    net.decoder.box_head.register_forward_hook(record)
    train = net(images, TARGETS)["train"]
    boxes, logits = train["dec_boxes"], train["dec_logits"]
    assert len(deltas) == 3
    for i in range(3):
        for j in range(3):
            grad = torch.autograd.grad(boxes[i].sum(), deltas[j], retain_graph=True, allow_unused=True)[0]
            if j in (i, i - 1):  # inverse sigmoid after sigmoid: both offsets simply add up
                torch.testing.assert_close(grad, boxes[i] * (1 - boxes[i]), atol=1e-4, rtol=0)
            else:
                assert grad is None or not grad.any(), (i, j)
            grad = torch.autograd.grad(logits[i].sum(), deltas[j], retain_graph=True, allow_unused=True)[0]
            assert grad is None or not grad.any()
    assert torch.autograd.grad(boxes[1].sum(), features[0], retain_graph=True)[0].abs().sum() > 0


def test_decoder_losses_do_not_reach_the_selection(images):
    net = tiny_net().train()
    train = net(images, TARGETS)["train"]
    (train["dec_logits"].square().sum() + train["dec_boxes"].square().sum()).backward()
    assert all(p.grad is None or not p.grad.any() for p in net.selection.parameters())
    assert has_gradient(net.encoder) and has_gradient(net.backbone)
    assert has_gradient(net.label_table)
    assert all(has_gradient(layer) for layer in net.decoder.layers)
    assert all(layer.cross_attention.offsets.weight.grad.any() for layer in net.decoder.layers)


def test_selection_losses_reach_the_selection_heads_and_the_encoder(images):
    for key in ("enc_logits", "enc_boxes"):
        net = tiny_net().train()
        net(images, TARGETS)["train"][key].square().sum().backward()
        assert has_gradient(net.selection.cls_head) == (key == "enc_logits")
        assert has_gradient(net.selection.box_head) == (key == "enc_boxes")
        assert has_gradient(net.selection.project) and has_gradient(net.encoder) and has_gradient(net.backbone)
        assert not has_gradient(net.decoder) and not has_gradient(net.label_table)


def test_padding_slots_pass_no_gradient_to_the_label_table(images):
    """Losses on the valid slots and the ordinary queries leave the row of a class without valid slots alone."""
    net = tiny_net(dn_label_noise=0.0).train()
    targets = [target([[10, 10, 40, 50]], [1]), target([[10, 10, 40, 50]] * 5, [2] * 5), target([], [])]
    train = net(images, targets)["train"]
    assert train["dn_slots"].tolist() == [12, 10, 0]
    used = torch.arange(22)[None] < train["dn_slots"][:, None]
    used[:, 12:] = True
    train["dec_logits"][:, used].square().sum().backward()
    assert net.label_table.weight.grad.abs().sum(1).gt(0).tolist() == [False, True, True, False, False]


def test_discrete_mode_freezes_the_offsets(images):
    bilinear, net = tiny_net(), tiny_net(sampling="discrete").train()
    assert {k: v.shape for k, v in bilinear.state_dict().items()} == {k: v.shape for k, v in net.state_dict().items()}
    frozen = {n for n, p in net.named_parameters() if not p.requires_grad}
    assert frozen == {f"decoder.layers.{i}.cross_attention.offsets.{k}" for i in range(3) for k in ("weight", "bias")}
    assert all(p.requires_grad for p in bilinear.parameters())
    train = net(images, TARGETS)["train"]
    (train["dec_logits"].square().sum() + train["dec_boxes"].square().sum()).backward()
    for layer in net.decoder.layers:
        attention = layer.cross_attention
        assert attention.offsets.weight.grad is None
        assert all(has_gradient(m) for m in (attention.weights, attention.value, attention.out))


# --- initial state ----------------------------------------------------------------------------


def test_initial_boxes_and_heads(images):
    net = tiny_net(active=False).train()
    torch.manual_seed(7)
    train = net(images, TARGETS)["train"]
    torch.manual_seed(7)
    noised = build_denoising(TARGETS, (64, 96), 5, 12, 0.5, 1.0).boxes
    anchors = make_anchors([(8, 12), (4, 6), (2, 3)], (64, 96))

    with torch.no_grad():
        features = net.encoder(*net.backbone(images), (2, 3))
        memory = torch.cat([f.flatten(2).transpose(1, 2) for f in features], 1)
        scores = net.selection.cls_head(net.selection.norm(net.selection.project(memory))).amax(-1)
    top = scores.topk(10, dim=1).indices
    torch.testing.assert_close(train["enc_boxes"], anchors[top], atol=1e-5, rtol=0)
    for boxes in train["dec_boxes"]:
        torch.testing.assert_close(boxes, torch.cat([noised, train["enc_boxes"]], 1), atol=2e-5, rtol=0)

    for part in (net.selection, net.decoder):
        torch.testing.assert_close(part.cls_head.bias, torch.full((5,), PRIOR), atol=1e-5, rtol=0)
        assert not part.box_head[-1].weight.any() and not part.box_head[-1].bias.any()
    for layer in net.decoder.layers:
        attention = layer.cross_attention
        assert not attention.weights.weight.any() and not attention.weights.bias.any()
        assert not attention.offsets.weight.any()
        torch.testing.assert_close(attention.offsets.bias.view(4, 6, 2), initial_offsets(4, (2, 3, 1)))


@pytest.mark.parametrize("points", [(4, 4, 4), (1, 2, 5)])
def test_initial_sampling_points_lie_in_the_reference_box(points):
    net = Rtdetrv2Net(2, {**TINY, "num_heads": 8, "sampling_points": list(points)})
    ref = torch.tensor([[[0.5, 0.4, 0.2, 0.1]]])
    locations = net.decoder.layers[0].cross_attention.locations(torch.randn(1, 1, 32), ref)
    relative = (locations[0, 0] - ref[0, 0, :2]) / (ref[0, 0, 2:] / 2)
    radius = relative.abs().amax(-1)
    expected = torch.cat([torch.arange(1, n + 1) / n for n in points])
    torch.testing.assert_close(radius, expected.expand(8, -1), atol=1e-5, rtol=0)


def test_initial_distributions():
    torch.manual_seed(0)
    net = Rtdetrv2Net(80, SMOKE)
    zero = {
        *(f"decoder.layers.{i}.cross_attention.{k}" for i in range(3) for k in ("offsets", "weights")),
        "selection.box_head.4", "decoder.box_head.4",
    }
    for name, module in net.named_modules():
        if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
            assert module.eps == 1e-5
            expected = 0.0 if name.startswith("backbone.") and name.endswith("conv2.norm") else 1.0
            assert (module.weight == expected).all() and (module.bias == 0).all(), name
            if isinstance(module, nn.BatchNorm2d):
                assert module.momentum == 0.1 and module.track_running_stats
                assert (module.running_mean == 0).all() and (module.running_var == 1).all()
        elif isinstance(module, nn.Conv2d):
            assert module.bias is None, name
            weight, kernel = module.weight.detach(), module.kernel_size[0]
            if name.startswith("backbone."):
                std = math.sqrt(2 / (kernel**2 * module.out_channels))
                assert weight.abs().max() > 2 * std, name  # not uniform
            else:
                bound = 1 / math.sqrt(kernel**2 * module.in_channels)
                assert weight.abs().max() <= bound, name
                std = bound / math.sqrt(3)
            if weight.numel() >= 2000:
                assert weight.std().item() == pytest.approx(std, rel=0.1), name
        elif isinstance(module, nn.Linear):
            if not name.endswith(("cls_head", "offsets")):
                assert not module.bias.any(), name
            if name not in zero:
                bound = math.sqrt(6 / (module.in_features + module.out_features))
                assert 0.9 * bound < module.weight.abs().max() <= bound, name
                assert module.weight.std().item() == pytest.approx(bound / math.sqrt(3), rel=0.1), name
    assert sum(isinstance(m, BasicBlock) for m in net.modules()) == 8
    table = net.label_table.weight
    assert abs(table.mean().item()) < 0.05 and table.std().item() == pytest.approx(1.0, rel=0.05)


def test_initial_class_probabilities():
    """The bias fixes the median only: the weights are not small."""
    torch.manual_seed(0)
    net = Rtdetrv2Net(80, SMOKE).train()
    with torch.no_grad():
        logits = net(torch.randn(2, 3, 128, 128))["logits"]
    assert logits.sigmoid().median().item() == pytest.approx(0.01, abs=0.004)
    assert logits.std() > 0.5


# --- use by the core --------------------------------------------------------------------------


def test_cached_tensors_are_not_part_of_the_state():
    net = tiny_net().eval()
    before = list(net.state_dict())
    net(torch.zeros(1, 3, 64, 96))
    net(torch.zeros(1, 3, 96, 64))
    assert list(net.state_dict()) == before
    assert {n.rsplit(".", 1)[-1] for n in before} == {
        "weight", "bias", "running_mean", "running_var", "num_batches_tracked",
    }
    assert {n.rsplit(".", 1)[-1] for n, _ in net.named_parameters()} == {"weight", "bias"}


def test_deep_copy_after_a_training_step(images):
    net = tiny_net().train()
    net(images, TARGETS)["train"]["dec_logits"].sum().backward()
    clone = copy.deepcopy(net).eval()
    net.eval()
    with torch.no_grad():
        got, expected = clone(images), net(images)
        assert all(torch.equal(got[k], expected[k]) for k in expected)
        clone.decoder.cls_head.weight.add_(1.0)
        assert torch.equal(net(images)["logits"], expected["logits"])


def test_trainer_forward_check():
    net = tiny_net(active=False, num_classes=1)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    trainer._check_forward(net, (64, 64), takes_targets=True)
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())


@pytest.mark.parametrize("sampling", ["bilinear", "discrete"])
def test_weight_decay_groups(sampling):
    net = tiny_net(sampling=sampling)
    optimizer = trainer.build_optimizer(net, OptimConfig(optimizer="adamw", lr=1e-4, weight_decay=1e-4))
    names = {id(p): n for n, p in net.named_parameters()}
    decay, no_decay = ({names[id(p)] for p in group["params"]} for group in optimizer.param_groups)
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    assert decay | no_decay == trainable and not decay & no_decay
    norms = {
        f"{name}.{k}" for name, m in net.named_modules()
        if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)) for k in ("weight", "bias")
    }
    assert no_decay == {n for n in trainable if n.endswith(".bias")} | norms
    assert "label_table.weight" in decay


@pytest.mark.parametrize("sampling", ["bilinear", "discrete"])
def test_box_arithmetic_stays_in_float32_under_autocast(images, sampling):
    net = tiny_net(active=False, sampling=sampling).train()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):  # not every CPU has a bfloat16 backward
        torch.manual_seed(7)
        raw = net(images, TARGETS)
        points = net.decoder.layers[0].cross_attention.locations(torch.randn(1, 1, 32), torch.rand(1, 1, 4))
    train = raw["train"]
    assert train["dec_logits"].dtype == torch.bfloat16  # autocast was in effect
    assert all(t.dtype == torch.float32 for t in (raw["boxes"], train["dec_boxes"], train["enc_boxes"], points))
    torch.manual_seed(7)
    noised = build_denoising(TARGETS, (64, 96), 5, 12, 0.5, 1.0).boxes
    for boxes in train["dec_boxes"]:
        torch.testing.assert_close(boxes, torch.cat([noised, train["enc_boxes"]], 1), atol=2e-5, rtol=0)
    anchors = make_anchors([(8, 12), (4, 6), (2, 3)], (64, 96))
    assert torch.cdist(train["enc_boxes"].flatten(0, 1).double(), anchors.double()).amin(1).max() < 2e-5
