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
from libretensor.models.detr import MultiHeadAttention, initial_offsets, logit
from libretensor.models.rtdetrv2.denoise import attention_mask, build_denoising, slot_layout
from libretensor.models.rtdetrv2.loss import Rtdetrv2Criterion
from libretensor.models.rtdetrv2.network import (
    NETWORK_DEFAULTS,
    BasicBlock,
    Decoder,
    DeformableAttention,
    Rtdetrv2Net,
    make_anchors,
    sample,
    sincos_encoding,
)
from libretensor.models.rtdetrv2.postprocess import rtdetrv2_postprocess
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
            last_of_a_box_head = "box_head" in name and name.endswith(".4.weight")
            if name.endswith(("offsets.weight", "weights.weight")) or last_of_a_box_head:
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
        "backbone_depth": 18, "backbone_variant": "d", "backbone_width": 64, "encoder_dim": 0, "encoder_ffn_dim": 0,
        "hidden_dim": 256, "ffn_dim": 1024, "num_heads": 8, "fusion_blocks": 3, "fusion_expansion": 0.5,
        "num_decoder_layers": 3, "eval_decoder_layers": 0, "num_queries": 300,
        "sampling_points": [4, 4, 4], "sampling": "bilinear",
        "dn_queries": 200, "dn_label_noise": 0.5, "dn_box_noise": 1.0,
    }


@pytest.mark.parametrize(
    ("num_classes", "params", "total"),
    [
        (80, {}, 20_184_464),
        (1, {}, 20_083_028),
        (81, {}, 20_184_464 + 1_284),  # four class heads of 257 values each and one row of the label table
        (80, {"backbone_variant": "a"}, 20_161_008),
        (80, {"fusion_expansion": 1}, 26_482_064),
        (80, SMOKE, 5_141_024),
        (1, SMOKE, 5_090_148),
        (80, {**SMOKE, "backbone_variant": "a"}, 5_137_232),
    ],
)
def test_total_parameters(num_classes, params, total):
    assert count(meta_net(num_classes, **params)) == total


def test_parameters_per_module():
    net = meta_net()
    backbone, encoder, selection, decoder = net.backbone, net.encoder, net.selection, net.decoder
    assert count(backbone) == 11_199_968
    assert [count(m) for m in backbone.stem] == [928, 9_280, 18_560]
    stages = (backbone.stage1, backbone.stage2, backbone.stage3, backbone.stage4)
    assert [[count(block) for block in stage] for stage in stages] == [
        [78_208, 73_984], [230_144, 295_424], [919_040, 1_180_672], [3_673_088, 4_720_640],
    ]
    assert count(backbone.stage1[0].shortcut) == 4_224  # a projection also where the shape stays
    assert count(encoder) == 4_965_120
    assert [count(m) for m in (encoder.proj3, encoder.proj4, encoder.proj5)] == [33_280, 66_048, 131_584]
    assert count(encoder.aifi) == 789_760
    assert [count(m) for m in (encoder.lat5, encoder.lat4)] == [66_048] * 2
    assert [count(m) for m in (encoder.td4, encoder.td3, encoder.bu4, encoder.bu5)] == [657_920] * 4
    assert [count(m) for m in (encoder.down3, encoder.down4)] == [590_336] * 2
    assert count(encoder.td4.blocks[0]) == 164_352
    assert [count(m) for m in net.dec_proj] == [66_048] * 3
    assert count(selection.project) + count(selection.norm) == 66_304
    assert count(selection) == 219_476
    assert (count(selection.cls_head), count(selection.box_head)) == (20_560, 132_612)
    assert count(net.label_table) == 20_736 and net.label_table.weight.shape == (81, 256)
    assert count(decoder.pos_mlp) == 133_888
    assert [count(layer) for layer in decoder.layers] == [995_872] * 3
    attention = decoder.layers[0].cross_attention
    parts = (attention.offsets, attention.weights, attention.value, attention.out)
    assert [count(m) for m in parts] == [49_344, 24_672, 65_792, 65_792]
    assert [count(m) for m in decoder.cls_heads] == [20_560] * 3
    assert [count(m) for m in decoder.box_heads] == [132_612] * 3
    assert decoder_side(net) == 4_019_376
    assert count(backbone) + count(encoder) + decoder_side(net) == count(net)
    assert attention.num_heads * sum(attention.points) * net.num_queries * len(decoder.layers) == 86_400


def decoder_side(net: Rtdetrv2Net) -> int:
    """Everything after the encoder."""
    return count(net.dec_proj) + count(net.selection) + count(net.label_table) + count(net.decoder)


def test_parameters_of_the_other_variants():
    assert count(meta_net(backbone_variant="a").backbone) == 11_176_512
    smoke = meta_net(**SMOKE)
    assert (count(smoke.backbone), count(smoke.encoder), decoder_side(smoke)) == (2_802_672, 1_245_568, 1_092_784)
    assert count(smoke.dec_proj) == 49_920


def test_count_of_the_evaluation_graph():
    """By convention without the label table and with the pair of heads of the last layer only."""
    net = meta_net()
    unused = count(net.label_table) + sum(count(m) for m in (*net.decoder.cls_heads[:-1], *net.decoder.box_heads[:-1]))
    assert count(net) - unused == 19_857_384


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
        empty = net(images, [{"boxes": torch.zeros(0, 4), "labels": torch.zeros(0).long()}] * 4)["train"]
    train = raw["train"]
    assert raw["logits"].shape == (4, 300, 80) and raw["boxes"].shape == (4, 300, 4)
    assert train["size"].tolist() == [640, 640]
    # The image with twelve objects sets the layout: eight groups of twelve positive and twelve negative slots.
    assert train["dec_logits"].shape == (3, 4, 492, 80) and train["dec_boxes"].shape == (3, 4, 492, 4)
    assert train["enc_logits"].shape == (4, 300, 80) and train["enc_boxes"].shape == (4, 300, 4)
    assert train["dn_groups"].item() == 8 and train["dn_groups"].dtype == torch.int64
    assert without["dec_logits"].shape == (3, 4, 300, 80) and without["dn_groups"].item() == 0
    assert empty["dec_logits"].shape == (3, 4, 302, 80) and empty["dn_groups"].item() == 1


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
        ("hidden_dim", 0), ("encoder_dim", 4), ("encoder_dim", 34), ("encoder_dim", 36), ("encoder_dim", -8),
        ("encoder_dim", 64.0), ("encoder_dim", True), ("encoder_ffn_dim", -1), ("encoder_ffn_dim", 64.0),
        ("ffn_dim", 0), ("num_heads", 0), ("num_heads", True), ("fusion_blocks", 0),
        ("fusion_expansion", 0), ("fusion_expansion", 1.5), ("fusion_expansion", 0.001),
        ("num_decoder_layers", 0), ("num_queries", 0),
        ("eval_decoder_layers", 4), ("eval_decoder_layers", -1), ("eval_decoder_layers", 2.0),
        ("eval_decoder_layers", True),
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


def test_widths_of_the_encoder():
    """Zero stands for the width of the decoder; any other width ends at the projections before the decoder."""
    same = meta_net(5, **TINY)
    assert same.encoder.proj3.conv.out_channels == 32 and same.encoder.aifi.ffn[0].out_features == 48
    assert [tuple(m.conv.weight.shape) for m in same.dec_proj] == [(32, 32, 1, 1)] * 3  # present also at equal widths
    explicit = meta_net(5, **TINY, encoder_dim=32, encoder_ffn_dim=48)
    assert {k: v.shape for k, v in explicit.state_dict().items()} == {k: v.shape for k, v in same.state_dict().items()}

    wide = meta_net(5, **TINY, encoder_dim=40, encoder_ffn_dim=20).eval()
    encoder = wide.encoder
    assert {m.conv.out_channels for m in (encoder.proj3, encoder.proj4, encoder.proj5, encoder.lat5)} == {40}
    assert (encoder.aifi.ffn[0].in_features, encoder.aifi.ffn[0].out_features) == (40, 20)
    assert encoder.td4.main_entry.conv.out_channels == 20  # half of the width of the encoder
    assert [tuple(m.conv.weight.shape) for m in wide.dec_proj] == [(32, 40, 1, 1)] * 3
    assert wide.selection.project.in_features == 32 and wide.decoder.layers[0].ffn[0].out_features == 48
    images = torch.empty(2, 3, 64, 96, device="meta")
    fused = encoder(*wide.backbone(images), (2, 3))
    assert [tuple(f.shape) for f in fused] == [(2, 40, 8, 12), (2, 40, 4, 6), (2, 40, 2, 3)]
    assert wide(images)["logits"].shape == (2, 10, 5)


def test_number_of_decoder_layers_in_evaluation():
    assert meta_net(5, **TINY).decoder.eval_layers == 3  # zero stands for all
    assert meta_net(5, **TINY, eval_decoder_layers=3).decoder.eval_layers == 3
    assert meta_net(5, **TINY, num_decoder_layers=6, eval_decoder_layers=3).decoder.eval_layers == 3
    assert meta_net(5, **TINY, num_decoder_layers=1, eval_decoder_layers=1).decoder.eval_layers == 1
    with pytest.raises(ValueError, match="eval_decoder_layers must be 0 or at most num_decoder_layers = 2, got 3"):
        meta_net(5, **TINY, num_decoder_layers=2, eval_decoder_layers=3)


# --- positional encoding, inverse sigmoid, anchors --------------------------------------------


def test_positional_encoding():
    """The row comes first: sine and cosine of the row index, then of the column index."""
    small = sincos_encoding(3, 4, 8)
    assert small.shape == (12, 8) and small.dtype == torch.float32
    expected = {
        (0, 0): (0, 0, 1, 1, 0, 0, 1, 1),
        (1, 2): (0.909297, 0.019999, -0.416147, 0.999800, 0.841471, 0.010000, 0.540302, 0.999950),
        (3, 1): (0.841471, 0.010000, 0.540302, 0.999950, 0.141120, 0.029996, -0.989992, 0.999550),
    }
    for (i, j), row in expected.items():
        torch.testing.assert_close(small[j * 4 + i], torch.tensor(row, dtype=torch.float32), atol=1e-5, rtol=0)

    large = sincos_encoding(20, 20, 256)
    channels = [0, 1, 32, 63, 64, 65, 127, 128, 129, 192, 193, 255]
    expected = {
        (0, 0): (0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1),
        (3, 5): (-0.958924, -0.927709, 0.049979, 0.000577, 0.283662, -0.373303, 1.000000,
                 0.141120, 0.517306, -0.989992, -0.855801, 1.000000),
        (19, 19): (0.149877, -0.678236, 0.188859, 0.002194, 0.988705, -0.734845, 0.999998,
                   0.149877, -0.678236, 0.988705, -0.734845, 0.999998),
    }
    for (i, j), row in expected.items():
        torch.testing.assert_close(
            large[j * 20 + i, channels], torch.tensor(row, dtype=torch.float32), atol=1e-5, rtol=0
        )

    wide = sincos_encoding(20, 20, 384)  # the width of the encoder of the largest size
    channels = [0, 1, 95, 96, 191, 192, 193, 288, 383]
    expected = {
        (3, 5): (-0.958924, -0.985618, 0.000550, 0.283662, 1.000000, 0.141120, 0.404141, -0.989992, 1.000000),
        (19, 19): (0.149877, -0.999857, 0.002091, 0.988705, 0.999998, 0.149877, -0.999857, 0.988705, 0.999998),
    }
    for (i, j), row in expected.items():
        torch.testing.assert_close(wide[j * 20 + i, channels], torch.tensor(row), atol=1e-5, rtol=0)


def test_positional_encoding_of_a_map_with_unequal_sides():
    encoding = sincos_encoding(5, 7, 16)
    omega = torch.tensor([1.0, 0.1, 0.01, 0.001])
    rows = torch.arange(5).repeat_interleave(7)[:, None] * omega
    cols = torch.arange(7).repeat(5)[:, None] * omega
    expected = torch.cat((rows.sin(), rows.cos(), cols.sin(), cols.cos()), dim=1)
    torch.testing.assert_close(encoding, expected, atol=1e-6, rtol=0)
    assert not torch.allclose(encoding, expected.roll(8, dims=1), atol=1e-3)  # the column-first order


def test_logit():
    x = [0.0, 0.00625, 0.0125, 0.01875, 0.05, 0.1, 0.2, 0.5, 1.0, -0.5, 1.5]
    y = [-11.512925, -5.068904, -4.369448, -3.957634, -2.944439, -2.197225, -1.386294, 0.0, 11.512925,
         -11.512925, 11.512925]
    torch.testing.assert_close(logit(torch.tensor(x)), torch.tensor(y), atol=1e-5, rtol=0)
    near = logit(torch.tensor([1e-6, 0.99375]))  # float32 loses accuracy towards 1
    torch.testing.assert_close(near, torch.tensor([-11.512924, 5.068904]), atol=1e-4, rtol=0)
    assert logit(torch.tensor([0.3], dtype=torch.bfloat16)).dtype == torch.float32
    ends = logit(torch.tensor([0.0, 1.0], dtype=torch.float64)).double().sigmoid()
    torch.testing.assert_close(ends, torch.tensor([0.0000099999, 0.9999900001], dtype=torch.float64), atol=1e-9, rtol=0)


def test_anchors():
    square, square_valid = make_anchors([(80, 80), (40, 40), (20, 20)])
    assert square.shape == (8400, 4) and square.dtype == torch.float32
    assert square_valid.shape == (8400,) and square_valid.dtype == torch.bool
    wide, wide_valid = make_anchors([(8, 12), (4, 6), (2, 3)])
    assert wide.shape == (126, 4) and wide_valid.all()
    expected = [
        (square, 0, (0.00625, 0.00625, 0.05, 0.05), False),
        (square, 79, (0.99375, 0.00625, 0.05, 0.05), False),
        (square, 80, (0.00625, 0.01875, 0.05, 0.05), False),
        (square, 81, (0.01875, 0.01875, 0.05, 0.05), True),
        (square, 6399, (0.99375, 0.99375, 0.05, 0.05), False),
        (square, 6400, (0.0125, 0.0125, 0.1, 0.1), True),
        (square, 7999, (0.9875, 0.9875, 0.1, 0.1), True),
        (square, 8000, (0.025, 0.025, 0.2, 0.2), True),
        (square, 8399, (0.975, 0.975, 0.2, 0.2), True),
        (wide, 0, (0.041667, 0.0625, 0.05, 0.05), True),
        (wide, 12, (0.041667, 0.1875, 0.05, 0.05), True),
        (wide, 95, (0.958333, 0.9375, 0.05, 0.05), True),
        (wide, 96, (0.083333, 0.125, 0.1, 0.1), True),
        (wide, 119, (0.916667, 0.875, 0.1, 0.1), True),
        (wide, 120, (0.166667, 0.25, 0.2, 0.2), True),
        (wide, 125, (0.833333, 0.75, 0.2, 0.2), True),
    ]
    for anchors, n, row, valid in expected:
        torch.testing.assert_close(anchors[n], torch.tensor(row), atol=1e-5, rtol=0)
        assert (square_valid[n].item() if anchors is square else True) is valid
    torch.testing.assert_close(
        logit(square[0]), torch.tensor([-5.068904, -5.068904, -2.944439, -2.944439]), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        logit(square[81]), torch.tensor([-3.957634, -3.957634, -2.944439, -2.944439]), atol=1e-5, rtol=0
    )
    assert square.isfinite().all()  # an invalid anchor keeps its values; nothing is set to infinity


@pytest.mark.parametrize(
    ("size", "invalid", "tokens"),
    [
        ((640, 640), [316, 0, 0], 8400),  # the ring of the 80 x 80 map
        ((480, 640), [276, 0, 0], 6300),
        ((512, 512), [252, 0, 0], 5376),
        ((416, 416), [204, 0, 0], 3549),
        ((320, 320), [0, 0, 0], 2100),  # fewer than 50 cells on every axis
        ((64, 96), [0, 0, 0], 126),
        ((64, 64), [0, 0, 0], 84),
        ((32, 64), [0, 0, 0], 42),
        ((800, 800), [396, 196, 0], 13125),  # 50 cells: the centres of the border cells are exactly 0.01 and 0.99
        ((1280, 1280), [1264, 316, 0], 33600),  # two rings on the finest level
        ((640, 1600), [712, 80, 40], 21000),
    ],
)
def test_number_of_invalid_anchors(size, invalid, tokens):
    level_sizes = [(size[0] // stride, size[1] // stride) for stride in (8, 16, 32)]
    anchors, valid = make_anchors(level_sizes)
    assert len(anchors) == len(valid) == tokens
    per_level = valid.split([rows * cols for rows, cols in level_sizes])
    assert [int((~part).sum()) for part in per_level] == invalid
    # Strictly between 0.01 and 0.99, decided on whole numbers.
    for (rows, cols), part in zip(level_sizes, per_level, strict=True):
        expected = [
            100 * (2 * i + 1) > 2 * cols and 100 * (2 * i + 1) < 198 * cols
            and 100 * (2 * j + 1) > 2 * rows and 100 * (2 * j + 1) < 198 * rows
            for j in range(rows) for i in range(cols)
        ]
        assert part.tolist() == expected


def test_an_anchor_exactly_on_the_limit_is_not_valid():
    valid = make_anchors([(50, 50)])[1].view(50, 50)
    assert not valid[0].any() and not valid[-1].any() and not valid[:, 0].any() and not valid[:, -1].any()
    assert valid[1:-1, 1:-1].all()
    assert make_anchors([(49, 49)])[1].all()
    assert int((~make_anchors([(150, 150)])[1]).sum()) == 150**2 - 146**2  # two cells at either end


# --- sampling and attention -------------------------------------------------------------------

SAMPLES = [
    # location, bilinear, discrete
    ((0.5, 0.5), 6.5, 11),
    ((0.375, 0.5), 6.0, 11),
    ((0.3, 0.6), 6.9, 10),
    ((0.125, 1 / 6), 1.0, 6),  # the centre of the first cell: the discrete rule reads its diagonal neighbour
    ((0, 0), 0.25, 1),
    ((0.05, 0.95), 4.095, 9),
    ((1, 1), 3.0, 12),
    ((-0.1, 0.5), 0.5, 9),
    ((1.2, 0.3), 0.0, 8),
    ((0.62, 0.41), 5.9, 7),
    ((0.75, 2 / 3), 9.5, 12),
    ((0.6, 0.45), 6.3, 7),
    ((0.374, 0.49), 5.876, 6),
    ((-0.5, -0.5), 0.0, 1),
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
    points = torch.tensor([[1e30, 1e30], [-1e30, -1e30], [math.inf, 0.0], [0.0, math.inf]])[None, None]
    assert sample(grid, points, "discrete").flatten().tolist() == [12, 1, 4, 9]


def test_sampling_of_locations_that_are_not_finite_does_not_raise():
    """Discrete: NaN reads the first cell of its axis, an infinity the nearest border cell."""
    grid = torch.arange(1, 13, dtype=torch.float32).view(1, 1, 3, 4)
    nan, inf = math.nan, math.inf
    points = torch.tensor([
        [nan, nan], [nan, 0.5], [0.5, nan], [inf, inf], [-inf, -inf], [inf, -inf], [-inf, inf], [nan, inf],
        [0.5, 0.5],
    ])[None, None]
    assert sample(grid, points, "discrete").flatten().tolist() == [1, 9, 3, 12, 1, 4, 9, 9, 11]
    for dtype in (torch.float32, torch.float64):
        values = sample(grid.to(dtype), points.to(dtype), "discrete")
        assert values.flatten().tolist() == [1, 9, 3, 12, 1, 4, 9, 9, 11]
    bilinear = sample(grid, points, "bilinear").flatten()
    assert bilinear.shape == (9,) and bilinear[8] == 6.5  # whatever it reads elsewhere, it does not raise


def test_discrete_sampling_rounds_to_the_nearest_cell_edge():
    """Along one row: the cell changes in the middle of a cell, not at its edge."""
    grid = torch.arange(1, 5, dtype=torch.float32).view(1, 1, 1, 4)
    xs = torch.tensor([0.0, 0.12, 0.13, 0.37, 0.38, 0.62, 0.63, 0.87, 0.88, 1.0])
    points = torch.stack((xs, torch.zeros_like(xs)), dim=-1)[None, None]
    assert sample(grid, points, "discrete").flatten().tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 4, 4]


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
                            i = min(max(math.floor(loc_x * cols + 0.5), 0), cols - 1)
                            j = min(max(math.floor(loc_y * rows + 0.5), 0), rows - 1)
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

        def block(name: str, x: Tensor, down: bool, first: bool) -> Tensor:
            y = conv(f"{name}.conv2", conv(f"{name}.conv1", x, F.relu, 2 if down else 1))
            if down and variant == "d":
                x = conv(f"{name}.shortcut.1", F.avg_pool2d(x, 2))
            elif down:
                x = conv(f"{name}.shortcut", x, stride=2)
            elif first and variant == "d":  # the first block of the first stage: a projection without pooling
                x = conv(f"{name}.shortcut", x)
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
            x = block(f"backbone.stage{stage}.1", block(f"backbone.stage{stage}.0", x, stage > 1, True), False, False)
            features.append(x)
        p3, p4, p5 = (conv(f"encoder.proj{k}", f) for k, f in zip((3, 4, 5), features[1:], strict=True))

        aifi = net.encoder.aifi
        t = torch.stack([p5[:, :, j, i] for j in range(2) for i in range(3)], 1)
        q = t + sincos_encoding(2, 3, 32).double()
        t = aifi.norm1(t + reference_mha(aifi.attention, q, q, t, None))
        hidden = aifi.ffn[0](t)
        t = aifi.norm2(t + aifi.ffn[2](hidden * 0.5 * (1 + torch.erf(hidden / math.sqrt(2)))))  # exact GELU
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
        features = [proj(f) for proj, f in zip(net.dec_proj, features, strict=True)]
        memory = torch.cat(
            [torch.stack([f[:, :, j, i] for j in range(r) for i in range(c)], 1)
             for f, (r, c) in zip(features, sizes, strict=True)], 1
        )
        anchors, valid = make_anchors(sizes)
        assert valid.all()
        e = net.selection.norm(net.selection.project(memory))
        enc_logits = net.selection.cls_head(e)
        enc_boxes = (mlp(net.selection.box_head, e) + logit(anchors)).sigmoid()
        content, ref = [], []
        for b in range(3):
            order = sorted(range(126), key=lambda n: -enc_logits[b, n].max().item())[:10]
            torch.testing.assert_close(train["enc_logits"][b], enc_logits[b, order], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(train["enc_boxes"][b], enc_boxes[b, order], atol=1e-5, rtol=0)
            content.append(torch.cat([net.label_table.weight[dn.labels[b]], e[b, order]]))
            ref.append(torch.cat([dn.boxes[b], enc_boxes[b, order]]))
        h, ref = torch.stack(content), torch.stack(ref)
        allowed = attention_mask(dn.layout, 10)
        assert allowed.shape == (22, 22) and h.shape[1] == 22 and len(net.decoder.layers) == 3
        decoder = net.decoder
        for index, layer in enumerate(decoder.layers):
            pos = mlp(decoder.pos_mlp, ref)
            h = layer.norm1(h + reference_mha(layer.self_attention, h + pos, h + pos, h, allowed.expand(3, -1, -1)))
            h = layer.norm2(h + reference_deformable(layer.cross_attention, h + pos, ref, memory, sizes))
            h = layer.norm3(h + mlp(layer.ffn, h))
            ref = (mlp(decoder.box_heads[index], h) + logit(ref)).sigmoid()
            torch.testing.assert_close(train["dec_logits"][index], decoder.cls_heads[index](h), atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(train["dec_boxes"][index], ref, atol=1e-4, rtol=0)
        assert train["dn_groups"].item() == dn.layout.groups == 2


def test_memory_is_the_projected_encoder_output(images):
    """Selection and decoder read the output of the projections, not that of the encoder."""
    net = tiny_net().eval()
    with torch.no_grad():
        base = net(images)
        for proj in net.dec_proj:
            proj.norm.weight.mul_(-3.0)
        changed = net(images)
    assert (base["logits"] - changed["logits"]).abs().max() > 1e-3
    for proj in net.dec_proj:
        assert isinstance(proj.act, nn.Identity) and proj.conv.kernel_size == (1, 1) and proj.conv.bias is None


def test_every_decoder_layer_has_its_own_heads():
    net = tiny_net()
    names = list(net.state_dict())
    assert names.count("decoder.pos_mlp.0.weight") == 1  # the positional MLP exists once
    for index in range(3):
        for part in (f"decoder.cls_heads.{index}.weight", f"decoder.box_heads.{index}.0.weight",
                     f"dec_proj.{index}.conv.weight"):
            assert names.count(part) == 1
    parts = {n.split(".")[1] for n in names if n.startswith("decoder.")}
    assert parts == {"pos_mlp", "layers", "cls_heads", "box_heads"}
    assert not [n for n in names if n.startswith("decoder.layers") and ("head" in n or "pos_mlp" in n)]
    assert len(net.decoder.cls_heads) == len(net.decoder.box_heads) == len(net.decoder.layers) == 3
    assert len(net.dec_proj) == 3
    layers = net.decoder.layers
    assert len({id(p) for layer in layers for p in layer.parameters()}) == 3 * len(list(layers[0].parameters()))
    assert len({id(p) for p in net.decoder.parameters()}) == len(list(net.decoder.parameters()))
    assert {id(p) for p in net.selection.parameters()}.isdisjoint(id(p) for p in net.decoder.parameters())
    assert net.label_table.weight.shape == (6, 32) and net.label_table.padding_idx == 5


# --- raw outputs ------------------------------------------------------------------------------


def test_raw_output_contract(images):
    net = tiny_net()
    with torch.no_grad():
        net.decoder.box_heads[-1][-1].bias[2:].fill_(3.0)  # large boxes, so that some leave the image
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
        "dn_groups": ((), torch.int64),
    }
    assert train["size"].tolist() == [64, 96]
    # Three objects at most: two groups of three positive and three negative slots.
    assert train["dn_groups"].item() == 2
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


@pytest.mark.parametrize("case", ["no targets", "no queries"])
def test_training_without_denoising_queries(images, case, monkeypatch):
    net = tiny_net(dn_queries=0 if case == "no queries" else 12).train()
    masks = []
    forward = net.decoder.forward
    monkeypatch.setattr(net.decoder, "forward", lambda *args: masks.append(args[4]) or forward(*args))
    train = net(images, None if case == "no targets" else TARGETS)["train"]
    assert masks == [None]
    assert train["dec_logits"].shape == (3, 3, 10, 5)
    assert train["dn_groups"].item() == 0 and train["dn_groups"].dtype == torch.int64


def test_batch_without_objects_has_one_group_of_two_padding_slots(images, monkeypatch):
    net = tiny_net().train()
    inputs = []
    forward = net.decoder.forward
    monkeypatch.setattr(net.decoder, "forward", lambda *args: inputs.append(args) or forward(*args))
    train = net(images, [target([], [])] * 3)["train"]
    assert train["dec_logits"].shape == (3, 3, 12, 5) and train["dn_groups"].item() == 1
    content, ref, allowed = inputs[0][0], inputs[0][1], inputs[0][4]
    assert not content[:, :2].any()  # the row of the label table that stays zero
    assert allowed.shape == (1, 12, 12) and allowed[0, :2, :2].all() and not allowed[0, 2:, :2].any()
    assert ((ref[:, :2] > 0) & (ref[:, :2] < 1)).all()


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


def test_decoder_isolates_the_groups():
    torch.manual_seed(0)
    decoder = Decoder(32, 48, 4, 3, 3, (2, 3, 1), "bilinear", 5).train()
    randomise(decoder)
    sizes, num_gt, queries = [(8, 12), (4, 6), (2, 3)], [2, 3, 0], 3
    memory, content, ref = torch.randn(3, 126, 32), torch.randn(3, 15, 32), torch.rand(3, 15, 4)
    layout = slot_layout(num_gt, 2, 3)  # two groups of three positive and three negative slots
    assert layout.real.sum(dim=1).tolist() == [8, 12, 0]
    allowed = attention_mask(layout, queries)
    assert allowed.shape == (15, 15)

    def same(a: Tensor, b: Tensor) -> None:
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    with torch.no_grad():
        base = decoder(content, ref, memory, sizes, allowed[None])
        assert all(out.isfinite().all() and out.shape[:3] == (3, 3, 15) for out in base)

        def changed(image: int, slots: slice) -> tuple[Tensor, Tensor]:
            c, r = content.clone(), ref.clone()
            c[image, slots], r[image, slots] = torch.randn_like(c[image, slots]), torch.rand_like(r[image, slots])
            return decoder(c, r, memory, sizes, allowed[None])

        for out, expected in zip(changed(0, slice(6, 12)), base, strict=True):  # second group of image 0
            same(out[:, 0, :6], expected[:, 0, :6])
            same(out[:, 0, 12:], expected[:, 0, 12:])
            same(out[:, 1:], expected[:, 1:])
            assert (out[:, 0, 6:12] - expected[:, 0, 6:12]).abs().max() > 1e-2
        # A padding slot is a query like any other: its own group sees it, nobody else does.
        for out, expected in zip(changed(0, slice(2, 3)), base, strict=True):
            assert (out[:, 0, :2] - expected[:, 0, :2]).abs().max() > 1e-4
            same(out[:, 0, 6:], expected[:, 0, 6:])

        for b in range(3):  # every image on its own, without denoising slots: the ordinary queries are the same
            alone = decoder(content[b : b + 1, 12:], ref[b : b + 1, 12:], memory[b : b + 1], sizes)
            for out, expected in zip(alone, base, strict=True):
                same(out[:, 0], expected[:, b, 12:])


def test_evaluation_runs_the_first_layers_only():
    """The output is that of the layer the model is evaluated at; nothing else of the later layers is used."""
    torch.manual_seed(0)
    decoder = Decoder(32, 48, 4, 6, 3, (2, 3, 1), "bilinear", 5)
    randomise(decoder)
    sizes = [(8, 12), (4, 6), (2, 3)]
    memory, content, ref = torch.randn(2, 126, 32), torch.randn(2, 7, 32), torch.rand(2, 7, 4)
    calls = []
    for index, layer in enumerate(decoder.layers):
        layer.register_forward_hook(lambda *_, index=index: calls.append(index))
    with torch.no_grad():
        training = decoder.train()(content, ref, memory, sizes)
        assert calls == [0, 1, 2, 3, 4, 5] and training[0].shape == (6, 2, 7, 5) and training[1].shape == (6, 2, 7, 4)
        calls.clear()
        logits, boxes = decoder.eval()(content, ref, memory, sizes)
        assert calls == [0, 1, 2] and logits.shape == (1, 2, 7, 5) and boxes.shape == (1, 2, 7, 4)
        torch.testing.assert_close(logits[0], training[0][2], atol=1e-6, rtol=0)
        torch.testing.assert_close(boxes[0], training[1][2], atol=1e-6, rtol=0)

        unused = [*decoder.layers[3:], *decoder.cls_heads[:2], *decoder.cls_heads[3:], *decoder.box_heads[3:]]
        for module in unused:
            for param in module.parameters():
                param.normal_()
        again = decoder(content, ref, memory, sizes)
        assert torch.equal(again[0], logits) and torch.equal(again[1], boxes)
        # The box heads of the two layers before feed the references of the third.
        decoder.box_heads[0][-1].bias.add_(0.5)
        assert not torch.allclose(decoder(content, ref, memory, sizes)[1], boxes, atol=1e-3)

        shallow = Decoder(32, 48, 4, 3, 3, (2, 3, 1), "bilinear", 5).eval()
        state = {k: v for k, v in decoder.state_dict().items() if k.split(".")[1] in "012" or k.startswith("pos_mlp")}
        shallow.load_state_dict(state)
        expected = shallow(content, ref, memory, sizes)
        now = decoder(content, ref, memory, sizes)
        assert torch.equal(now[0], expected[0]) and torch.equal(now[1], expected[1])


def test_model_evaluated_at_an_earlier_layer(images):
    net = tiny_net(num_decoder_layers=4, eval_decoder_layers=2)
    with torch.no_grad():
        raw = net.train()(images)
        evaluation = net.eval()(images)
    assert raw["train"]["dec_logits"].shape == (4, 3, 10, 5)
    assert torch.equal(raw["logits"], raw["train"]["dec_logits"][-1])  # training reports the last layer
    assert evaluation["logits"].shape == (3, 10, 5) and list(evaluation) == ["logits", "boxes"]
    full = tiny_net(num_decoder_layers=4)
    full.load_state_dict(net.state_dict())  # the same state whatever the layer of the evaluation
    with torch.no_grad():
        assert not torch.allclose(full.eval()(images)["logits"], evaluation["logits"], atol=1e-4)


# --- gradients --------------------------------------------------------------------------------


def has_gradient(module: nn.Module) -> bool:
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_box_gradient_reaches_exactly_the_previous_layer(images):
    net = tiny_net().train()
    deltas, features = {}, {}

    def record(index: int):
        def hook(_module, args, out) -> None:
            features[index], deltas[index] = args[0], out
        return hook

    for index, head in enumerate(net.decoder.box_heads):
        head.register_forward_hook(record(index))
    train = net(images, TARGETS)["train"]
    boxes, logits = train["dec_boxes"], train["dec_logits"]
    assert sorted(deltas) == [0, 1, 2]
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


def test_losses_of_a_layer_reach_its_own_heads(images):
    for i in range(3):
        net = tiny_net().train()
        train = net(images, TARGETS)["train"]
        train["dec_logits"][i].square().sum().backward(retain_graph=True)
        assert [has_gradient(head) for head in net.decoder.cls_heads] == [j == i for j in range(3)]
        assert not any(has_gradient(head) for head in net.decoder.box_heads)
        net.zero_grad()
        train["dec_boxes"][i].square().sum().backward()
        assert [has_gradient(head) for head in net.decoder.box_heads] == [j in (i, i - 1) for j in range(3)]
        assert not any(has_gradient(head) for head in net.decoder.cls_heads)


def test_decoder_losses_do_not_reach_the_selection(images):
    net = tiny_net().train()
    train = net(images, TARGETS)["train"]
    (train["dec_logits"].square().sum() + train["dec_boxes"].square().sum()).backward()
    assert all(p.grad is None or not p.grad.any() for p in net.selection.parameters())
    assert has_gradient(net.encoder) and has_gradient(net.backbone) and has_gradient(net.dec_proj)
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
    """The denoising losses reach the rows of the classes that occur, and never the row of the padding slots."""
    net = tiny_net(dn_label_noise=0.0).train()
    targets = [target([[10, 10, 40, 50]], [1]), target([[10, 10, 40, 50]] * 5, [2] * 5), target([], [])]
    train = net(images, targets)["train"]
    assert train["dn_groups"].item() == 1 and train["dec_logits"].shape[2] == 10 + 10
    train["dec_logits"].square().sum().backward()  # every slot, the padding slots included
    grad = net.label_table.weight.grad
    assert grad.shape == (6, 32)
    assert grad.abs().sum(1).gt(0).tolist() == [False, True, True, False, False, False]


def test_padding_row_of_the_label_table_stays_zero(images):
    """Also after steps with weight decay, and in the averaged copy."""
    net = tiny_net(active=False).train()
    assert not net.label_table.weight[5].any() and net.label_table.weight[:5].abs().sum(1).gt(0).all()
    optimizer = trainer.build_optimizer(net, OptimConfig(optimizer="adamw", lr=1e-2, weight_decay=0.1))
    ema = trainer.ModelEMA(net, 0.5)
    before = net.label_table.weight.detach().clone()
    for _ in range(3):
        optimizer.zero_grad()
        train = net(images, TARGETS)["train"]
        (train["dec_logits"].square().sum() + train["dec_boxes"].square().sum()).backward()
        optimizer.step()
        ema.update(net)
    assert not torch.equal(net.label_table.weight[:5], before[:5])
    assert not net.label_table.weight[5].any() and not ema.module.label_table.weight[5].any()
    assert ema.module.label_table.padding_idx == 5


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
    anchors, valid = make_anchors([(8, 12), (4, 6), (2, 3)])

    with torch.no_grad():
        features = net.encoder(*net.backbone(images), (2, 3))
        memory = torch.cat([p(f).flatten(2).transpose(1, 2) for p, f in zip(net.dec_proj, features, strict=True)], 1)
        scores = net.selection.cls_head(net.selection.norm(net.selection.project(memory))).amax(-1)
    top = scores.topk(10, dim=1).indices
    assert valid.all()
    torch.testing.assert_close(train["enc_boxes"], anchors[top], atol=1e-5, rtol=0)
    for boxes in train["dec_boxes"]:
        torch.testing.assert_close(boxes, torch.cat([noised, train["enc_boxes"]], 1), atol=2e-5, rtol=0)

    decoder = net.decoder
    for head in (net.selection.cls_head, *decoder.cls_heads):
        torch.testing.assert_close(head.bias, torch.full((5,), PRIOR), atol=1e-5, rtol=0)
    for head in (net.selection.box_head, *decoder.box_heads):
        assert not head[-1].weight.any() and not head[-1].bias.any()
    for layer in decoder.layers:
        attention = layer.cross_attention
        assert not attention.weights.weight.any() and not attention.weights.bias.any()
        assert not attention.offsets.weight.any()
        torch.testing.assert_close(attention.offsets.bias.view(4, 6, 2), initial_offsets(4, (2, 3, 1)))
    assert not net.label_table.weight[5].any()


def test_decoder_layers_start_as_copies_and_the_heads_do_not():
    net = tiny_net(active=False, num_decoder_layers=4)
    decoder = net.decoder
    first = decoder.layers[0].state_dict()
    assert len(first) == 26 and any(v.abs().sum() > 0 for v in first.values())
    for layer in decoder.layers[1:]:
        assert all(torch.equal(value, first[name]) for name, value in layer.state_dict().items())
        assert all(a is not b for a, b in zip(layer.parameters(), decoder.layers[0].parameters(), strict=True))
    heads = [*decoder.cls_heads, net.selection.cls_head]
    for a in range(len(heads)):
        for b in range(a):
            assert not torch.equal(heads[a].weight, heads[b].weight)
    boxes = [*decoder.box_heads, net.selection.box_head]
    for a in range(len(boxes)):
        for b in range(a):
            for index in (0, 2):
                assert not torch.equal(boxes[a][index].weight, boxes[b][index].weight)
                assert not torch.equal(boxes[a][index].bias, boxes[b][index].bias)


@pytest.mark.parametrize("points", [(4, 4, 4), (1, 2, 5)])
def test_initial_sampling_points_lie_in_the_reference_box(points):
    net = Rtdetrv2Net(2, {**TINY, "num_heads": 8, "sampling_points": list(points)})
    ref = torch.tensor([[[0.5, 0.4, 0.2, 0.1]]])
    locations = net.decoder.layers[0].cross_attention.locations(torch.randn(1, 1, 32), ref)
    relative = (locations[0, 0] - ref[0, 0, :2]) / (ref[0, 0, 2:] / 2)
    radius = relative.abs().amax(-1)
    expected = torch.cat([torch.arange(1, n + 1) / n for n in points])
    torch.testing.assert_close(radius, expected.expand(8, -1), atol=1e-5, rtol=0)


def within(tensor: Tensor, bound: float) -> bool:
    """Uniform in +-bound: no value outside, and the largest ones close to the bound."""
    largest = tensor.abs().max().item()
    return 0.9 * bound < largest <= bound * (1 + 1e-5)


def test_initial_distributions():
    torch.manual_seed(0)
    net = Rtdetrv2Net(80, SMOKE)
    dim, ffn = 128, 512
    xavier = lambda fan_in, fan_out: math.sqrt(6 / (fan_in + fan_out))  # noqa: E731
    default = lambda fan_in: 1 / math.sqrt(fan_in)  # noqa: E731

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
                fan_in = kernel**2 * module.in_channels
                bound = default(fan_in)
                if name.startswith("dec_proj."):
                    bound = xavier(module.in_channels, module.out_channels)
                assert within(weight, bound), name
                std = bound / math.sqrt(3)
            if weight.numel() >= 2000:
                assert weight.std().item() == pytest.approx(std, rel=0.1), name
    # The projection of the first block of the first stage is drawn like every convolution of the backbone.
    projection = net.backbone.stage1[0].shortcut.conv.weight
    assert projection.shape == (32, 32, 1, 1) and projection.std().item() == pytest.approx(0.25, rel=0.1)
    assert sum(isinstance(m, BasicBlock) for m in net.modules()) == 8
    assert [tuple(m.conv.weight.shape) for m in net.dec_proj] == [(dim, dim, 1, 1)] * 3

    attentions = [m for m in net.modules() if isinstance(m, MultiHeadAttention)]
    assert len(attentions) == 1 + 3
    for attention in attentions:  # the bound of one matrix that holds the three maps, not that of each map alone
        for linear in (attention.query, attention.key, attention.value):
            assert within(linear.weight, math.sqrt(6 / (4 * dim))) and not linear.bias.any()
        assert within(attention.out.weight, default(dim)) and not attention.out.bias.any()
        assert linear.weight.abs().max() < 0.75 * xavier(dim, dim)

    encoder_ffn = net.encoder.aifi.ffn
    assert isinstance(encoder_ffn[1], nn.GELU) and encoder_ffn[1].approximate == "none"
    assert within(encoder_ffn[0].weight, default(dim)) and within(encoder_ffn[0].bias, default(dim))
    assert within(encoder_ffn[2].weight, default(ffn)) and within(encoder_ffn[2].bias, default(ffn))

    selection, decoder = net.selection, net.decoder
    assert within(selection.project.weight, xavier(dim, dim)) and within(selection.project.bias, default(dim))
    for head in (selection.cls_head, *decoder.cls_heads):
        assert within(head.weight, default(dim)), "one sixteenth at the full width"
        torch.testing.assert_close(head.bias, torch.full((80,), PRIOR), atol=1e-5, rtol=0)
    for head in (selection.box_head, *decoder.box_heads):
        assert [type(m) for m in head] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
        for index in (0, 2):
            assert within(head[index].weight, default(dim)) and within(head[index].bias, default(dim))
        assert not head[4].weight.any() and not head[4].bias.any()
    first, second = decoder.pos_mlp[0], decoder.pos_mlp[2]
    assert within(first.weight, xavier(4, 2 * dim)) and within(first.bias, 0.5)
    assert within(second.weight, xavier(2 * dim, dim)) and within(second.bias, default(2 * dim))
    for layer in decoder.layers:
        assert isinstance(layer.ffn[1], nn.ReLU)
        assert within(layer.ffn[0].weight, xavier(dim, ffn)) and within(layer.ffn[0].bias, default(dim))
        assert within(layer.ffn[2].weight, xavier(dim, ffn)) and within(layer.ffn[2].bias, default(ffn))
        attention = layer.cross_attention
        assert not attention.offsets.weight.any() and not attention.weights.weight.any()
        assert not attention.weights.bias.any()
        assert torch.equal(attention.offsets.bias, initial_offsets(8, (4, 4, 4)).flatten())
        for linear in (attention.value, attention.out):
            assert within(linear.weight, xavier(dim, dim)) and not linear.bias.any()

    table = net.label_table.weight
    assert table.shape == (81, dim) and not table[80].any()
    assert abs(table[:80].mean().item()) < 0.05 and table[:80].std().item() == pytest.approx(1.0, rel=0.05)


def test_bounds_of_the_initial_values_at_the_full_widths():
    assert math.sqrt(6 / (4 * 256)) == pytest.approx(0.076547, abs=1e-6)
    assert math.sqrt(6 / (4 * 384)) == pytest.approx(0.0625, abs=1e-6)
    assert math.sqrt(6 / (384 + 256)) == pytest.approx(0.096825, abs=1e-6)
    torch.manual_seed(0)
    net = Rtdetrv2Net(80, {"encoder_dim": 384, "encoder_ffn_dim": 2048, "num_decoder_layers": 1, "backbone_width": 8})
    assert within(net.dec_proj[0].conv.weight, 0.096825) and within(net.selection.project.weight, 0.108253)
    assert within(net.encoder.aifi.attention.query.weight, 0.0625)
    assert within(net.encoder.aifi.attention.out.weight, 0.051031)
    assert within(net.encoder.aifi.ffn[0].weight, 0.051031) and within(net.encoder.aifi.ffn[2].weight, 0.022097)
    assert within(net.decoder.layers[0].self_attention.key.weight, 0.076547)
    assert within(net.decoder.layers[0].self_attention.out.weight, 0.0625)
    assert within(net.decoder.cls_heads[0].weight, 0.0625) and within(net.decoder.box_heads[0][0].weight, 0.0625)
    assert within(net.decoder.pos_mlp[0].weight, 0.107833) and within(net.decoder.pos_mlp[2].weight, 0.088388)
    assert within(net.decoder.pos_mlp[0].bias, 0.5) and within(net.decoder.pos_mlp[2].bias, 0.044194)
    assert within(net.decoder.layers[0].ffn[0].weight, 0.068465)
    assert within(net.decoder.layers[0].cross_attention.value.weight, 0.108253)


def test_initial_class_probabilities():
    """The bias fixes the median only: the weights are not small."""
    torch.manual_seed(0)
    net = Rtdetrv2Net(80, SMOKE).train()
    with torch.no_grad():
        logits = net(torch.randn(2, 3, 128, 128))["logits"]
    assert logits.sigmoid().median().item() == pytest.approx(0.01, abs=0.004)
    assert 0.3 < logits.std() < 0.9  # about 0.58: the inputs are normalised and the weights are small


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
        clone.decoder.cls_heads[-1].weight.add_(1.0)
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
    anchors = make_anchors([(8, 12), (4, 6), (2, 3)])[0]
    assert torch.cdist(train["enc_boxes"].flatten(0, 1).double(), anchors.double()).amin(1).max() < 2e-5


# --- tokens without a valid anchor --------------------------------------------------------------


def selection_inputs(net: Rtdetrv2Net, size: tuple[int, int], batch: int = 2) -> tuple[Tensor, Tensor, Tensor]:
    level_sizes = [(size[0] // stride, size[1] // stride) for stride in (8, 16, 32)]
    anchors, valid = make_anchors(level_sizes)
    memory = torch.randn(batch, len(anchors), net.selection.project.in_features)
    return memory, anchors, valid


def test_invalid_tokens_enter_the_selection_as_zeros():
    net = tiny_net(active=False)
    selection = net.selection
    memory, anchors, valid = selection_inputs(net, (416, 416))
    assert int((~valid).sum()) == 204
    with torch.no_grad():
        everything = selection(memory, anchors, valid, len(anchors))
        changed = memory.clone()
        changed[:, ~valid] = torch.randn(2, 204, 32)
        other = selection(changed, anchors, valid, len(anchors))
        assert all(torch.equal(a, b) for a, b in zip(everything, other))

        # All of them share the feature of an all-zero input and with it their logits; their box is all ones.
        shared = selection.norm(selection.project.bias)
        is_shared = (everything.content - shared).abs().amax(-1) < 1e-6
        assert is_shared.sum(dim=1).tolist() == [204, 204]
        assert torch.equal(everything.boxes[is_shared], torch.ones(408, 4))
        torch.testing.assert_close(
            everything.logits[is_shared], selection.cls_head(shared).expand(408, -1), atol=1e-6, rtol=0)
        rest = everything.boxes[~is_shared]
        assert ((rest > 0) & (rest < 1)).all()
        # At the start the box of a valid token is its anchor.
        assert len(rest) == 2 * (3549 - 204)
        for boxes, mine in zip(everything.boxes, is_shared, strict=True):
            nearest = torch.cdist(boxes[~mine].double(), anchors[valid].double()).argmin(dim=1)
            assert nearest.unique().numel() == 3549 - 204  # every valid token once
            torch.testing.assert_close(boxes[~mine], anchors[valid][nearest], atol=1e-5, rtol=0)


def force_invalid_tokens_to_the_top(net: Rtdetrv2Net) -> Tensor:
    """Make the score of a token largest for the feature that all invalid tokens share; returns that feature."""
    selection = net.selection
    with torch.no_grad():
        shared = selection.norm(selection.project.bias)
        selection.cls_head.weight.fill_(-1.0)
        selection.cls_head.weight[0] = shared  # by the Cauchy-Schwarz inequality: features have the same norm
        selection.cls_head.bias.fill_(-50.0)
        selection.cls_head.bias[0] = 0.0
    return shared


def test_identical_queries_from_invalid_tokens():
    """All selected tokens lie on the border of a large input: every query of an image is the same."""
    torch.manual_seed(0)
    net = tiny_net(active=True, num_queries=100, dn_queries=12).train()
    shared = force_invalid_tokens_to_the_top(net)
    images = torch.randn(2, 3, 416, 416)
    targets = [
        target([[40, 40, 200, 300], [250, 100, 400, 180]], [1, 4]),
        target([[10, 20, 120, 90], [200, 200, 320, 400], [300, 30, 380, 110]], [0, 2, 3]),
    ]
    inputs = []
    forward = net.decoder.forward
    net.decoder.forward = lambda *args: inputs.append(args) or forward(*args)

    raw = net(images, targets)
    train = raw["train"]
    content, ref = inputs[0][0], inputs[0][1]
    slots = content.shape[1] - 100
    # The construction worked: the hundred selected tokens carry the shared feature.
    assert (content[:, slots:] - shared).abs().max() < 1e-5
    assert torch.equal(train["enc_boxes"], torch.ones(2, 100, 4)) and torch.equal(ref[:, slots:], torch.ones(2, 100, 4))
    for values in (train["dec_logits"][:, :, slots:], train["dec_boxes"][:, :, slots:], train["enc_logits"]):
        assert (values - values[..., :1, :]).abs().max() < 1e-5
        assert values.isfinite().all()
    assert (raw["boxes"] - raw["boxes"][:, :1]).abs().max() < 1e-3  # pixels

    criterion = Rtdetrv2Criterion(5, {})
    pairs = []
    match = criterion._match
    criterion._match = lambda *args: pairs.append(match(*args)) or pairs[-1]
    losses = criterion(raw, targets)
    assert all(value.isfinite() for value in losses.values()), losses
    matched = pairs[0]
    per_set = torch.stack((matched.set_index, matched.image), dim=1).unique(dim=0, return_counts=True)[1]
    assert per_set.tolist() == [2, 3] * 4  # three decoder layers and the selection, two and three objects
    assert len(torch.stack((matched.set_index, matched.image, matched.query), dim=1).unique(dim=0)) == len(matched.gt)
    losses["loss"].backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    assert not has_gradient(net.selection.box_head)  # a box of all ones passes no gradient
    assert has_gradient(net.selection.cls_head) and has_gradient(net.decoder.box_heads[0])

    net.eval()
    with torch.no_grad():
        evaluation = net(images)
    assert (evaluation["logits"] - evaluation["logits"][:, :1]).abs().max() < 1e-5
    results = rtdetrv2_postprocess(evaluation, 0.001, 0.65, 300)
    assert len(results) == 2 and all(r["boxes"].isfinite().all() and len(r["scores"]) <= 300 for r in results)


# --- state --------------------------------------------------------------------------------------


def test_state_is_finite_and_independent_of_the_input_size(images):
    net = tiny_net().train()
    before = {k: tuple(v.shape) for k, v in net.state_dict().items()}
    net(images, TARGETS)
    net.eval()
    with torch.no_grad():
        first = net(torch.randn(1, 3, 416, 416, generator=torch.Generator().manual_seed(5)))  # with invalid tokens
        wide = net(images)
    state = net.state_dict()
    assert {k: tuple(v.shape) for k, v in state.items()} == before
    assert all(v.isfinite().all() for v in state.values())
    assert not [name for name, _ in net.named_buffers() if name.endswith(("anchors", "valid", "mask"))]
    kinds = {"weight", "bias", "running_mean", "running_var", "num_batches_tracked"}
    assert {n.rsplit(".", 1)[-1] for n in state} == kinds

    fresh = tiny_net(seed=9).eval()  # never saw another size
    fresh.load_state_dict(state)
    with torch.no_grad():
        again = fresh(images)
        assert all(torch.equal(again[k], wide[k]) for k in wide)
        large = fresh(torch.randn(1, 3, 416, 416, generator=torch.Generator().manual_seed(5)))
        assert all(torch.equal(large[k], first[k]) for k in first)


def earlier_state(net: Rtdetrv2Net) -> dict[str, Tensor]:
    """The state an earlier graph of the model had: no projections before the decoder, one pair of heads for all
    decoder layers, a label table without the row of the padding slots, an identity in the first residual block."""
    state = {}
    for name, value in net.state_dict().items():
        part = name.split(".")
        if part[0] == "dec_proj" or name.startswith("backbone.stage1.0.shortcut."):
            continue
        if part[0] == "decoder" and part[1] in ("cls_heads", "box_heads"):
            if part[2] != "0":
                continue
            name = ".".join(("decoder", part[1][:-1], *part[3:]))
        state[name] = value[: net.num_classes] if name == "label_table.weight" else value
    return state


def test_state_of_an_earlier_graph_is_refused():
    net = tiny_net()
    state = earlier_state(net)
    assert "decoder.cls_head.weight" in state and state["label_table.weight"].shape == (5, 32)
    message = (
        "written for an earlier graph of RT-DETRv2.*no projections between the encoder and the decoder"
        ".*one class head and one box head for all 3 decoder layers"
        ".*label table of 5 rows for 5 classes"
        ".*projections before the decoder, one class head and one box head per decoder layer, "
        "a label table with one more row.*neither loaded nor converted; train the model again"
    )
    before = {k: v.clone() for k, v in net.state_dict().items()}
    with pytest.raises(ValueError, match=message):
        net.load_state_dict(state)
    with pytest.raises(ValueError, match=message):
        net.load_state_dict(state, strict=False)  # no way around it
    average = trainer.ModelEMA(net, 0.9999)  # the copy the trainer averages into and evaluates
    assert average.module is not net
    with pytest.raises(ValueError, match=message):
        average.module.load_state_dict(state)
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())

    # The missing projections alone decide; the other two signs are only reported.
    single = tiny_net(num_decoder_layers=1)
    partial = {k: v for k, v in single.state_dict().items() if not k.startswith("dec_proj.")}
    with pytest.raises(ValueError, match="earlier graph") as info:
        single.load_state_dict(partial)
    assert "for all" not in str(info.value) and "label table of" not in str(info.value)
    with pytest.raises(ValueError, match="earlier graph"):
        net.load_state_dict({})


def test_state_for_another_number_of_classes_gets_the_ordinary_error():
    net, fewer = tiny_net(num_classes=5), tiny_net(num_classes=4)
    with pytest.raises(RuntimeError, match="size mismatch for label_table.weight") as info:
        net.load_state_dict(fewer.state_dict())
    assert "earlier graph" not in str(info.value) and not isinstance(info.value, ValueError)
    # Also with the heads of one layer only: the state has the projections, so it is of the present graph.
    state = {k: v for k, v in net.state_dict().items() if not k.startswith("decoder.cls_heads.2")}
    with pytest.raises(RuntimeError, match="Missing key"):
        net.load_state_dict(state)


def test_state_loads_into_a_model_of_the_same_configuration(images):
    source, destination = tiny_net(seed=1).eval(), tiny_net(seed=2).eval()
    with torch.no_grad():
        expected = source(images)
        assert not torch.equal(destination(images)["logits"], expected["logits"])
        result = destination.load_state_dict(source.state_dict())
        assert not result.missing_keys and not result.unexpected_keys
        got = destination(images)
    assert all(torch.equal(got[k], expected[k]) for k in expected)
