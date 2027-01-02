"""D-FINE network: its own building blocks, the decoder's wiring, the initial state and the stored state."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from libretensor.config import OptimConfig
from libretensor.models.detr import ConvBN, MultiHeadAttention, initial_offsets, logit
from libretensor.models.dfine.denoise import attention_mask, build_denoising, slot_layout
from libretensor.models.dfine.network import (
    NETWORK_DEFAULTS,
    Decoder,
    DecoderLayer,
    DeformableAttention,
    DfineNet,
    Gate,
    QualityHead,
    QuerySelection,
    ScalarAffine,
    box_mlp,
    decode,
    decode_corners,
    edge_offsets,
    make_anchors,
    pad_bottom_right,
    sample,
    sincos_encoding,
    weighting_function,
)
from libretensor.training import trainer

pytestmark = pytest.mark.usefixtures("one_thread")

# The unit-test model: 2,349,977 parameters with three classes.
UNIT = {
    "encoder_dim": 64, "hidden_dim": 64, "encoder_ffn_dim": 128, "ffn_dim": 128, "num_heads": 4,
    "gelan_dim": 16, "gelan_depth": 1, "num_decoder_layers": 2, "fdr_bins": 8,
}
TWO_LEVELS = {"feature_levels": 2, "sampling_points": [6, 6]}
PRIOR = -4.595120
ZERO_AT_START = (
    "offsets.weight", "weights.weight", "weights.bias", "box_head.4.weight", "gate.linear.weight", "gate.linear.bias",
)
LOW, HIGH = 1e-5 / (1 + 1e-5), 1 / (1 + 1e-5)  # sigmoid of the clamped logit of 0 and of 1
WF4 = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])
# Edge logits of the decoding example: left, top, right, bottom.
EXAMPLE_LOGITS = torch.tensor([[0.0, 0, 0, 0, 0], [0, 0, 2, 0, 0], [0, 0, 0, 1, 2], [2, 1, 0, 0, 0]])
EXAMPLE_BASE = torch.tensor([0.5, 0.4, 0.2, 0.3])


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def randomise(module: nn.Module) -> None:
    """Replace the zero weights of the initial state, which would hide most of the wiring."""
    with torch.no_grad():
        for name, param in module.named_parameters():
            last_of_head = ("dist_heads" in name and ".4." in name) or ("quality_heads" in name and ".2." in name)
            if name.endswith(ZERO_AT_START) or last_of_head:
                param.normal_(std=0.1)


def unit_net(seed: int = 0, active: bool = True, num_classes: int = 3, **params) -> DfineNet:
    torch.manual_seed(seed)
    net = DfineNet(num_classes, {**UNIT, **params})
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
    target([[10, 10, 40, 50], [50, 5, 90, 30]], [1, 2]),
    target([[0, 0, 96, 64], [20, 20, 30, 30], [60, 40, 90, 60]], [0, 2, 1]),
    target([], []),
]


@pytest.fixture()
def images() -> Tensor:
    return torch.randn(3, 3, 64, 96, generator=torch.Generator().manual_seed(1))


def traced(net: DfineNet, images: Tensor, targets: list[dict] | None = None):
    """Raw output plus the arguments and the output of the decoder and of each of its layers."""
    calls: dict[str, list] = {"decoder": [], "layers": []}
    hooks = [net.decoder.register_forward_hook(lambda m, args, out: calls["decoder"].append((args, out)))]
    for layer in net.decoder.layers:
        hooks.append(layer.register_forward_hook(lambda m, args, out: calls["layers"].append((args, out))))
    try:
        raw = net(images, targets)
    finally:
        for hook in hooks:
            hook.remove()
    return raw, calls["decoder"][0], calls["layers"]


def has_gradient(module: nn.Module) -> bool:
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


# --- configuration ----------------------------------------------------------------------------


def test_network_defaults():
    assert NETWORK_DEFAULTS == {
        "backbone": "b0", "scalar_affine": True, "feature_levels": 3, "encoder_dim": 256, "encoder_ffn_dim": 1024,
        "hidden_dim": 256, "ffn_dim": 1024, "num_heads": 8, "gelan_dim": 64, "gelan_depth": 1,
        "num_decoder_layers": 3, "num_queries": 300, "sampling_points": [3, 6, 3], "sampling": "bilinear",
        "fdr_bins": 32, "fdr_a": 0.5, "fdr_c": 0.25, "dn_queries": 200, "dn_label_noise": 0.5, "dn_box_noise": 1.0,
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("backbone", "b1"), ("backbone", "B0"), ("backbone", 0), ("scalar_affine", 1), ("scalar_affine", "true"),
        ("feature_levels", 1), ("feature_levels", 4), ("feature_levels", 3.0), ("encoder_dim", 250),
        ("encoder_dim", 64.0), ("encoder_dim", 0), ("hidden_dim", 6), ("hidden_dim", 62), ("hidden_dim", "64"),
        ("encoder_ffn_dim", 0),
        ("ffn_dim", 0), ("num_heads", 0), ("num_heads", 2.0), ("gelan_dim", 0), ("gelan_dim", 16.0), ("gelan_depth", 0),
        ("num_decoder_layers", 0), ("num_queries", 0), ("num_queries", True), ("sampling_points", [3, 6]),
        ("sampling_points", [3, 6, 3, 3]), ("sampling_points", [3, 0, 3]), ("sampling_points", [3, 6.0, 3]),
        ("sampling_points", 12), ("sampling", "nearest"), ("fdr_bins", 2), ("fdr_bins", 7), ("fdr_bins", 8.0),
        ("fdr_a", 0), ("fdr_a", "0.5"), ("fdr_a", True), ("fdr_c", -0.25), ("fdr_c", math.inf), ("dn_queries", -1),
        ("dn_queries", 2.0), ("dn_label_noise", 1.5), ("dn_label_noise", "0.5"), ("dn_box_noise", 0),
        ("dn_box_noise", 1.5), ("dn_box_noise", False),
    ],
)
def test_invalid_parameters(key, value):
    with pytest.raises(ValueError, match=f"^{key} must be"):
        DfineNet(3, {**UNIT, key: value})


def test_two_levels_need_their_own_sampling_points():
    with pytest.raises(ValueError, match="^sampling_points must be 2 integers"):
        DfineNet(3, {**UNIT, "feature_levels": 2})
    assert DfineNet(3, {**UNIT, **TWO_LEVELS}).decoder.layers[0].cross_attention.points == (6, 6)


def test_smallest_widths():
    """Any positive multiple of 4 and of the number of heads, also one channel per head."""
    net = DfineNet(2, {**UNIT, "encoder_dim": 4, "hidden_dim": 4, "num_heads": 4, "gelan_dim": 1, "fdr_bins": 4}).eval()
    with torch.no_grad():
        raw = net(torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(0)))
    assert raw["logits"].shape == (1, 84, 2) and raw["boxes"].isfinite().all()
    assert DfineNet(2, {**UNIT, "encoder_dim": 12, "hidden_dim": 4, "num_heads": 1}).selection.project.in_features == 4


def test_float_keys_accept_integers():
    net = DfineNet(3, {**UNIT, "fdr_a": 1, "fdr_c": 1, "dn_label_noise": 1, "dn_box_noise": 1})
    assert net.fdr_a.item() == 1.0 and net.fdr_scale.item() == 1.0


def test_invalid_number_of_classes():
    for value in (0, 2.0, True):
        with pytest.raises(ValueError, match="^num_classes must be"):
            DfineNet(value, UNIT)


# --- weighting function, offsets, decoding ----------------------------------------------------


def test_weighting_function_golden_values():
    expected = [
        -1.000000, -0.500000, -0.447033, -0.397806, -0.352056, -0.309537, -0.270021, -0.233296, -0.199164,
        -0.167442, -0.137961, -0.110562, -0.085098, -0.061433, -0.039438, -0.018997, 0.000000, 0.018997,
        0.039438, 0.061433, 0.085098, 0.110562, 0.137961, 0.167442, 0.199164, 0.233296, 0.270021,
        0.309537, 0.352056, 0.397806, 0.447033, 0.500000, 1.000000,
    ]
    table = weighting_function(32, 0.5, 0.25)
    assert table.dtype == torch.float32 and table.shape == (33,)
    torch.testing.assert_close(table, torch.tensor(expected), atol=1e-6, rtol=0)
    steps = table.diff()
    assert steps[1:-1].min().item() == pytest.approx(0.018997, abs=1e-6)
    assert steps[1:-1].max().item() == pytest.approx(0.052967, abs=1e-6)
    assert steps[1:-1].max() == table[31] - table[30]
    assert steps[0] == steps[-1] == 0.5 and abs(float(table.double().sum())) < 1e-6

    first_half = [
        -1.000000, -0.500000, -0.436412, -0.379294, -0.327987, -0.281900, -0.240502, -0.203316, -0.169913,
        -0.139909, -0.112957, -0.088747, -0.067000, -0.047466, -0.029919, -0.014158, 0.000000,
    ]
    table = weighting_function(32, 0.5, 0.125)
    torch.testing.assert_close(table[:17], torch.tensor(first_half), atol=1e-6, rtol=0)
    assert table.diff()[1:-1].min().item() == pytest.approx(0.014158, abs=1e-6)
    assert table.diff()[1:-1].max().item() == pytest.approx(0.063588, abs=1e-6)

    expected = [-1, -0.5, -0.270021, -0.110562, 0, 0.110562, 0.270021, 0.5, 1]
    torch.testing.assert_close(weighting_function(8, 0.5, 0.25), torch.tensor(expected), atol=1e-6, rtol=0)
    assert torch.equal(weighting_function(4, 0.5, 0.25), WF4)


@pytest.mark.parametrize(
    ("bins", "a", "c"), [(32, 0.5, 0.25), (32, 0.5, 0.125), (8, 0.5, 0.25), (4, 1.5, 0.1), (6, 0.3, 2)]
)
def test_weighting_function_properties(bins, a, c):
    table = weighting_function(bins, a, c).double()
    assert len(table) == bins + 1 and (table.diff() > 0).all()
    torch.testing.assert_close(table.flip(0), -table, atol=1e-6, rtol=0)
    expected = {0: -2 * a, 1: -a, bins // 2: 0.0, bins - 1: a, bins: 2 * a}
    assert {n: table[n].item() for n in expected} == pytest.approx(expected, abs=1e-6)
    if bins > 4:  # the steps grow from the centre outwards
        assert (table[bins // 2 :].diff().diff() > 0).all()


@pytest.mark.parametrize("bins", [0, 2, 3, 5, 33, 8.0, True])
def test_weighting_function_needs_an_even_number_of_bins(bins):
    with pytest.raises(ValueError, match="^fdr_bins must be"):
        weighting_function(bins, 0.5, 0.25)


def test_offsets_and_decoding_golden_values():
    probabilities = EXAMPLE_LOGITS.softmax(-1)
    expected = [
        [0.2, 0.2, 0.2, 0.2, 0.2],
        [0.087804, 0.087804, 0.648786, 0.087804, 0.087804],
        [0.076293, 0.076293, 0.076293, 0.207386, 0.563734],
        [0.563734, 0.207386, 0.076293, 0.076293, 0.076293],
    ]
    torch.testing.assert_close(probabilities, torch.tensor(expected), atol=1e-6, rtol=0)
    offsets = edge_offsets(EXAMPLE_LOGITS, WF4)
    torch.testing.assert_close(offsets, torch.tensor([0, 0, 0.552988, -0.552988]), atol=1e-6, rtol=0)
    corners = decode_corners(EXAMPLE_BASE, offsets)
    torch.testing.assert_close(corners, torch.tensor([0.4, 0.25, 0.710598, 0.384104]), atol=1e-6, rtol=0)
    box = decode(EXAMPLE_BASE, offsets)
    torch.testing.assert_close(box, torch.tensor([0.555299, 0.317052, 0.310598, 0.134104]), atol=1e-6, rtol=0)


def test_decoding_of_extreme_offsets_is_not_clamped():
    inwards = torch.full((4,), -1.0)
    corners = decode_corners(EXAMPLE_BASE, inwards)
    torch.testing.assert_close(corners, torch.tensor([0.6, 0.55, 0.4, 0.25]), atol=1e-6, rtol=0)
    torch.testing.assert_close(decode(EXAMPLE_BASE, inwards), torch.tensor([0.5, 0.4, -0.2, -0.3]), atol=1e-6, rtol=0)
    corners = decode_corners(EXAMPLE_BASE, -inwards)
    torch.testing.assert_close(corners, torch.tensor([0.2, -0.05, 0.8, 0.85]), atol=1e-6, rtol=0)
    torch.testing.assert_close(decode(EXAMPLE_BASE, -inwards), torch.tensor([0.5, 0.4, 0.6, 0.9]), atol=1e-6, rtol=0)
    # All mass on the first or the last bin gives these offsets.
    peaked = torch.full((4, 5), -1e4)
    peaked[:, 0] = 0
    assert torch.equal(edge_offsets(peaked, WF4), inwards) and torch.equal(edge_offsets(peaked.flip(-1), WF4), -inwards)


def test_offset_properties():
    gen = torch.Generator().manual_seed(0)
    table = weighting_function(32, 0.5, 0.25)
    logits = 5 * torch.randn(50, 4, 33, generator=gen)
    offsets = edge_offsets(logits, table)
    assert offsets.shape == (50, 4) and (offsets.abs() <= 1).all() and offsets.abs().max() > 0.1
    assert edge_offsets(torch.zeros(4, 33), table).abs().max() < 1e-7  # uniform distributions
    assert edge_offsets(torch.full((4, 33), 3.5), table).abs().max() < 1e-7
    shift = torch.randn(50, 4, 1, generator=gen)
    torch.testing.assert_close(edge_offsets(logits + shift, table), offsets, atol=1e-5, rtol=0)
    torch.testing.assert_close(QualityHead.features(logits + shift), QualityHead.features(logits), atol=1e-5, rtol=0)
    boxes = torch.rand(50, 4, generator=gen)
    assert torch.equal(decode(boxes, torch.zeros(50, 4)), decode(boxes, torch.zeros(4)))
    torch.testing.assert_close(decode(boxes, torch.zeros(50, 4)), boxes, atol=1e-7, rtol=0)


def test_decoding_with_the_exact_offsets_gives_the_ground_truth():
    gen = torch.Generator().manual_seed(0)
    base = torch.cat((torch.rand(100, 2, generator=gen), 0.05 + 0.5 * torch.rand(100, 2, generator=gen)), -1)
    low = torch.rand(100, 2, generator=gen) * 0.6
    truth = torch.cat((low, low + 0.02 + 0.35 * torch.rand(100, 2, generator=gen)), -1)  # xyxy
    cx, cy, w, h = base.unbind(-1)
    x1, y1, x2, y2 = truth.unbind(-1)
    offsets = torch.stack(((cx - x1) / w - 0.5, (cy - y1) / h - 0.5, (x2 - cx) / w - 0.5, (y2 - cy) / h - 0.5), -1)
    torch.testing.assert_close(decode_corners(base, offsets), truth, atol=1e-6, rtol=0)
    expected = torch.tensor([0.1, -0.1, 0.3, 0.1])
    corners = decode_corners(EXAMPLE_BASE, expected)
    torch.testing.assert_close(corners, torch.tensor([0.38, 0.28, 0.66, 0.58]), atol=1e-6, rtol=0)


# --- positional encoding, anchors -------------------------------------------------------------


def test_positional_encoding_golden_values():
    small = sincos_encoding(3, 4, 8)
    assert small.shape == (12, 8) and small.dtype == torch.float32
    expected = [0.841471, 0.010000, 0.540302, 0.999950, 0.909297, 0.019999, -0.416147, 0.999800]
    torch.testing.assert_close(small[1 * 4 + 2], torch.tensor(expected), atol=1e-6, rtol=0)
    assert small[0].tolist() == [0, 0, 1, 1, 0, 0, 1, 1]
    token = sincos_encoding(20, 20, 256)[3 * 20 + 5]
    expected = {0: 0.141120, 1: 0.517306, 64: -0.989992, 128: -0.958924, 129: -0.927709, 192: 0.283662, 255: 1.0}
    assert {k: token[k].item() for k in expected} == pytest.approx(expected, abs=1e-6)


def test_positional_encoding_has_the_rows_in_its_first_half():
    ours = sincos_encoding(5, 7, 16)
    omega = torch.tensor([1.0, 0.1, 0.01, 0.001])
    rows = torch.arange(5).repeat_interleave(7)[:, None] * omega
    cols = torch.arange(7).repeat(5)[:, None] * omega
    expected = torch.cat((rows.sin(), rows.cos(), cols.sin(), cols.cos()), dim=1)
    torch.testing.assert_close(ours, expected, atol=1e-6, rtol=0)
    # A map with unequal sides tells the two orders apart.
    assert not torch.allclose(ours, expected.roll(8, dims=1), atol=1e-3)


def test_encoder_layer_uses_the_row_first_encoding_and_gelu():
    torch.manual_seed(0)
    net = unit_net().eval()
    layer = net.encoder.aifi
    assert isinstance(layer.ffn[1], nn.GELU) and layer.ffn[1].approximate == "none"
    x = torch.randn(2, 64, 2, 3)
    with torch.no_grad():
        t = x.flatten(2).transpose(1, 2)
        q = t + sincos_encoding(2, 3, 64)
        t = layer.norm1(t + layer.attention(q, q, t))
        hidden = layer.ffn[0](t)
        exact = hidden * 0.5 * (1 + torch.erf(hidden / math.sqrt(2)))
        expected = layer.norm2(t + layer.ffn[2](exact)).transpose(1, 2).unflatten(2, (2, 3))
        torch.testing.assert_close(layer(x, (2, 3)), expected, atol=1e-5, rtol=0)
        layer._encodings = {key: sincos_encoding(2, 3, 64).roll(32, dims=1) for key in layer._encodings}
        assert (layer(x, (2, 3)) - expected).abs().max() > 1e-3  # the other order gives another output


@pytest.mark.parametrize(
    ("size", "strides", "tokens", "invalid"),
    [
        ((640, 640), (8, 16, 32), 8400, [316, 0, 0]),
        ((640, 640), (16, 32), 2000, [0, 0]),
        ((320, 320), (8, 16, 32), 2100, [0, 0, 0]),
        ((64, 64), (8, 16, 32), 84, [0, 0, 0]),
        ((64, 64), (16, 32), 20, [0, 0]),
        ((416, 416), (8, 16, 32), 3549, [204, 0, 0]),
        ((800, 800), (8, 16, 32), 13125, [396, 196, 0]),
    ],
)
def test_anchor_validity_counts(size, strides, tokens, invalid):
    sizes = [(size[0] // s, size[1] // s) for s in strides]
    anchors, valid = make_anchors(sizes)
    assert anchors.shape == (tokens, 4) and valid.shape == (tokens,) and valid.dtype == torch.bool
    per_level = valid.split([rows * cols for rows, cols in sizes])
    assert [int((~level).sum()) for level in per_level] == invalid
    # An invalid token lies on the border ring of its level.
    for level, (rows, cols) in zip(per_level, sizes):
        if not level.all():
            assert level.view(rows, cols)[1:-1, 1:-1].all() and not level.view(rows, cols)[0].any()
            assert not level.view(rows, cols)[:, -1].any()


def test_anchors():
    anchors, valid = make_anchors([(2, 3), (1, 2)])
    expected = [
        [1 / 6, 0.25, 0.05, 0.05], [0.5, 0.25, 0.05, 0.05], [5 / 6, 0.25, 0.05, 0.05],
        [1 / 6, 0.75, 0.05, 0.05], [0.5, 0.75, 0.05, 0.05], [5 / 6, 0.75, 0.05, 0.05],
        [0.25, 0.5, 0.1, 0.1], [0.75, 0.5, 0.1, 0.1],
    ]
    torch.testing.assert_close(anchors, torch.tensor(expected), atol=1e-7, rtol=0)
    assert valid.all() and anchors.dtype == torch.float32
    three = make_anchors([(8, 8), (4, 4), (2, 2)])[0]
    assert three[[0, 64, 80], 2].tolist() == pytest.approx([0.05, 0.1, 0.2])
    # A centre of exactly 0.01 or 0.99 is not valid; the comparison is exact.
    edge = make_anchors([(50, 50)])[1].view(50, 50)
    assert not edge[0].any() and not edge[-1].any() and not edge[:, 0].any() and edge[1:-1, 1:-1].all()
    assert make_anchors([(49, 49)])[1].all()
    values = logit(torch.tensor([0.0125, 0.05, 0.1, 0.2, 1.0]))
    expected = torch.tensor([-4.369448, -2.944439, -2.197225, -1.386294, 11.512925])
    torch.testing.assert_close(values, expected, atol=1e-5, rtol=0)
    assert torch.tensor(11.512925).sigmoid().item() == pytest.approx(0.999990, abs=1e-6)


# --- stem, scalar affine, gate, quality head --------------------------------------------------


def test_stem_padding_and_pooling_golden_values():
    a = torch.tensor([[[[-1.0, 2.0], [3.0, -4.0]]]])
    padded = pad_bottom_right(a)
    assert padded[0, 0].tolist() == [[-1, 2, 0], [3, -4, 0], [0, 0, 0]]
    assert F.max_pool2d(padded, 2, stride=1)[0, 0].tolist() == [[3, 2], [3, 0]]
    conv = ConvBN(1, 1, 2)
    assert conv.conv.padding == (0, 0) and conv(padded).shape == (1, 1, 2, 2)


def test_stem_equals_its_step_by_step_definition():
    torch.manual_seed(0)
    stem = unit_net().backbone.stem.eval()
    with torch.no_grad():
        for unit in stem.children():  # so that the padding matters: values below zero after the ReLU
            unit.affine.bias.fill_(-0.3)
            unit.affine.weight.fill_(1.5)
        x = torch.randn(2, 3, 32, 64)
        a = pad_bottom_right(stem.conv1(x))
        assert a.shape == (2, 16, 17, 33) and (a[..., -1, :] == 0).all() and (a[..., :, -1] == 0).all()
        b1 = stem.conv2a(a)
        b2 = stem.conv2b(pad_bottom_right(b1))
        assert b1.shape == (2, 8, 16, 32) and b2.shape == (2, 16, 16, 32)
        pooled = F.max_pool2d(a, 2, stride=1)
        assert (pooled[..., -1, -1] == 0).any() and (a[..., -2, -2] < 0).any()
        expected = stem.conv4(stem.conv3(torch.cat([pooled, b2], 1)))
        assert expected.shape == (2, 16, 8, 16)
        assert torch.equal(stem(x), expected)
        unit = stem.conv1
        by_hand = 1.5 * F.relu(unit.norm(unit.conv(x))) - 0.3  # convolution, norm, ReLU, then the affine
        assert torch.equal(unit(x), by_hand)


def test_scalar_affine():
    affine = ScalarAffine()
    assert {n: tuple(p.shape) for n, p in affine.named_parameters()} == {"weight": (1,), "bias": (1,)}
    assert affine.weight.item() == 1 and affine.bias.item() == 0
    assert not isinstance(affine, trainer._NORM_TYPES)
    with torch.no_grad():
        affine.weight.fill_(2.0)
        affine.bias.fill_(-1.0)
    x = torch.randn(2, 3, 4, 4)
    assert torch.equal(affine(x), 2 * x - 1)


def test_scalar_affine_at_its_initial_values_changes_nothing(images):
    nets = [unit_net(active=False, scalar_affine=flag).eval() for flag in (True, False)]
    assert count(nets[0]) - count(nets[1]) == 60
    assert sum(isinstance(m, ScalarAffine) for m in nets[0].modules()) == 30
    assert not any(isinstance(m, ScalarAffine) for m in nets[1].modules())
    with torch.no_grad():
        first, second = nets[0](images), nets[1](images)
    assert all(torch.equal(first[k], second[k]) for k in first)


def test_gate_golden_values():
    gate = Gate(2)
    assert count(gate) == 20 and count(Gate(256)) == 262_656
    assert {n for n, _ in gate.named_parameters()} == {"linear.weight", "linear.bias"}
    x1, x2 = torch.tensor([1.0, 2.0]), torch.tensor([3.0, -1.0])
    with torch.no_grad():
        gate.linear.weight.copy_(torch.tensor(
            [[0.5, 0, 0, 0], [0, 0, 0, 1], [0, -1, 0, 0], [0.25, 0.25, 0.25, 0.25]]))
        gate.linear.bias.copy_(torch.tensor([0.0, 0, 1, -0.5]))
        pre_activation = gate.linear(torch.cat([x1, x2]))
        assert pre_activation.tolist() == pytest.approx([0.5, -1, -1, 0.75])
        assert pre_activation.sigmoid().tolist() == pytest.approx([0.622459, 0.268941, 0.268941, 0.679179], abs=1e-6)
        assert gate(x1, x2).tolist() == pytest.approx([1.429284, -0.141296], abs=1e-6)
        gate.linear.weight.zero_()
        gate.linear.bias.zero_()
        assert gate(x1, x2).tolist() == [2.0, 0.5]


def test_quality_head_golden_values():
    features = QualityHead.features(EXAMPLE_LOGITS)
    expected = [
        0.200000, 0.200000, 0.200000, 0.200000, 0.200000,
        0.648786, 0.087804, 0.087804, 0.087804, 0.228049,
        0.563734, 0.207386, 0.076293, 0.076293, 0.230927,
        0.563734, 0.207386, 0.076293, 0.076293, 0.230927,
    ]
    torch.testing.assert_close(features, torch.tensor(expected), atol=1e-6, rtol=0)
    assert features.sum().item() == pytest.approx(4.449513, abs=1e-5)
    head = QualityHead()
    assert count(head) == 1409 and [tuple(m.weight.shape) for m in (head[0], head[2])] == [(64, 20), (1, 64)]
    with torch.no_grad():
        head[0].weight.fill_(0.1)
        head[0].bias.zero_()
        head[2].weight.fill_(0.01)
        head[2].bias.fill_(0.5)
        torch.testing.assert_close(head[1](head[0](features)), torch.full((64,), 0.444951), atol=1e-6, rtol=0)
        quality = head(EXAMPLE_LOGITS)
        assert quality.shape == (1,) and quality.item() == pytest.approx(0.784769, abs=1e-6)
        assert (torch.tensor([-2.3, 0.7]) + quality).tolist() == pytest.approx([-1.515231, 1.484769], abs=1e-6)
        head[0].weight.fill_(-0.1)
        head[0].bias.fill_(0.2)
        assert head(EXAMPLE_LOGITS).item() == 0.5
    uniform = QualityHead.features(torch.zeros(7, 4, 33))
    assert uniform.shape == (7, 20)
    torch.testing.assert_close(uniform, torch.full((7, 20), 1 / 33), atol=1e-7, rtol=0)
    assert 1 / 33 == pytest.approx(0.030303, abs=1e-6)


# --- attention --------------------------------------------------------------------------------


def test_deformable_attention_has_no_projections():
    torch.manual_seed(0)
    ours = DeformableAttention(16, 4, (2, 3), "bilinear")
    assert set(ours.state_dict()) == {"offsets.weight", "offsets.bias", "weights.weight", "weights.bias"}
    assert (ours.offsets.out_features, ours.weights.out_features) == (4 * 5 * 2, 4 * 5)
    full = DeformableAttention(256, 8, (3, 6, 3), "bilinear")
    assert (count(full.offsets), count(full.weights), count(full)) == (49_344, 24_672, 74_016)
    assert count(DeformableAttention(128, 8, (6, 6), "bilinear")) == 37_152

    with torch.no_grad():
        for name, param in ours.named_parameters():
            param.normal_(std=0.3)
        sizes = [(4, 6), (2, 3)]
        query, memory = torch.randn(2, 5, 16), torch.randn(2, 30, 16)
        ref = torch.rand(2, 5, 4)
        ref[0, 0] = torch.tensor([0.5, 1.2, -0.3, 0.0])  # a decoded box may be degenerate or outside the image
        out = ours(query, ref, memory, sizes)
        assert out.shape == (2, 5, 16) and out.isfinite().all()
        # Each head reads its own four channels of the memory at its points and adds them up with its weights.
        locations = ours.locations(query, ref)  # [B, T, M, P, 2]
        weights = ours.weights(query).view(2, 5, 4, 5).softmax(dim=-1)
        expected = torch.zeros(2, 5, 4, 4)
        first_token, first_point = 0, 0
        for (rows, cols), points in zip(sizes, (2, 3)):
            level = memory[:, first_token : first_token + rows * cols].transpose(1, 2).reshape(2, 4, 4, rows, cols)
            for head in range(4):
                grid = 2 * locations[:, :, head, first_point : first_point + points] - 1
                read = F.grid_sample(level[:, head], grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                weight = weights[:, :, head, first_point : first_point + points]
                expected[:, :, head] += (read * weight[:, None]).sum(dim=-1).transpose(1, 2)
            first_token, first_point = first_token + rows * cols, first_point + points
        torch.testing.assert_close(out, expected.flatten(2), atol=1e-6, rtol=0)
        # Head 2 reads the channels 8 to 11 of the memory and writes the same channels.
        changed = memory.clone()
        changed[..., 8:12] += 1.0
        difference = (ours(query, ref, changed, sizes) - out).abs().amax(dim=(0, 1))
        assert (difference[8:12] > 1e-3).all() and difference[:8].max() == 0 and difference[12:].max() == 0


def test_initial_offsets_of_eight_heads_reach_the_border_of_the_unit_square():
    """One direction per head, scaled so that its larger component is 1; the rank of a point within its level."""
    offsets = initial_offsets(8, (3, 6, 3))
    assert offsets.shape == (8, 12, 2)
    directions = torch.tensor(
        [[1.0, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]])
    torch.testing.assert_close(offsets[:, 0], directions, atol=1e-6, rtol=0)
    rank = torch.tensor([1.0, 2, 3, 1, 2, 3, 4, 5, 6, 1, 2, 3])
    torch.testing.assert_close(offsets, directions[:, None] * rank[:, None], atol=1e-5, rtol=0)


@pytest.mark.parametrize("points", [(3, 6, 3), (6, 6)])
def test_initial_sampling_points_lie_in_the_reference_box(points):
    net = unit_net(active=False, **({} if len(points) == 3 else TWO_LEVELS))
    gen = torch.Generator().manual_seed(0)
    ref = torch.rand(2, 9, 4, generator=gen)
    ref[0, 0, 2:] = torch.tensor([-0.2, 0.0])  # for a negative size: between the two edges
    for layer in net.decoder.layers:
        attention = layer.cross_attention
        assert attention.points == points
        locations = attention.locations(torch.randn(2, 9, 64, generator=gen), ref)
        assert locations.shape == (2, 9, 4, 12, 2)
        distance = (locations - ref[:, :, None, None, :2]).abs()
        assert (distance <= ref[:, :, None, None, 2:].abs() / 2 + 1e-6).all()
        assert distance[1].amax() > 0.05  # and the outermost points reach the border
        reach = (distance / ref[:, :, None, None, 2:].abs().clamp(min=1e-9)).amax(dim=(2, 4))[1]
        torch.testing.assert_close(reach.amax(dim=-1), torch.full((9,), 0.5), atol=1e-5, rtol=0)


def test_sampling_weights_are_a_softmax_over_all_points_of_a_head():
    """Constant maps 2 and 10, one point each, weight logits (0, ln 3): 0.25 * 2 + 0.75 * 10 = 8."""
    attention = DeformableAttention(4, 2, (1, 1), "bilinear")
    for p in attention.parameters():
        nn.init.zeros_(p)
    with torch.no_grad():
        attention.weights.bias.copy_(torch.tensor([0.0, math.log(3.0), 5.0, 5.0]))
    sizes = [(4, 4), (2, 2)]
    memory = torch.cat((torch.full((1, 16, 4), 2.0), torch.full((1, 4, 4), 10.0)), dim=1)
    memory[..., 2:] *= -1  # the second head reads the last two channels
    out = attention(torch.zeros(1, 1, 4), torch.tensor([[[0.5, 0.5, 0.2, 0.2]]]), memory, sizes)
    torch.testing.assert_close(out, torch.tensor([[[8.0, 8.0, -6.0, -6.0]]]), rtol=1e-6, atol=0)


def test_sampling_golden_values():
    """A 2 x 2 map: bilinear between the cell centres with zeros outside, or the cell of the point."""
    maps = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    points = torch.tensor([[[[0.25, 0.25], [0.5, 0.5], [0.5, 0.25], [0.0, 0.0], [1.2, 0.75], [0.6, 0.9], [-3.0, 2.0]]]])
    bilinear = sample(maps, points, "bilinear")
    assert bilinear.shape == (1, 1, 1, 7)
    expected = torch.tensor([1.0, 2.5, 1.5, 0.25, 0.4, 2.59, 0.0])
    torch.testing.assert_close(bilinear[0, 0, 0], expected, atol=1e-6, rtol=0)
    discrete = sample(maps, points, "discrete")
    assert discrete[0, 0, 0].tolist() == [1.0, 4.0, 2.0, 1.0, 4.0, 4.0, 3.0]
    assert sample(maps, torch.full((1, 1, 1, 2), math.nan), "discrete").isfinite().all()


def test_box_head_golden_values():
    """Three linear maps with a ReLU after the first two and none after the last."""
    head = box_mlp(2)
    assert [type(m) for m in head] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
    assert [(m.in_features, m.out_features) for m in head if isinstance(m, nn.Linear)] == [(2, 2), (2, 2), (2, 4)]
    with torch.no_grad():
        head[0].weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        head[0].bias.copy_(torch.tensor([0.0, 0.5]))
        head[2].weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))
        head[2].bias.zero_()
        head[4].weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]]))
        head[4].bias.copy_(torch.tensor([0.0, 0.0, 0.0, -2.0]))
    # (2, -3) -> relu(2, -2.5) = (2, 0) -> relu(2, -2) = (2, 0) -> (2, 0, 2, -4)
    assert head(torch.tensor([2.0, -3.0])).tolist() == [2.0, 0.0, 2.0, -4.0]
    # (-1, 1) -> relu(-1, 1.5) = (0, 1.5) -> relu(-1.5, 1.5) = (0, 1.5) -> (0, 1.5, 1.5, -3.5)
    assert head(torch.tensor([-1.0, 1.0])).tolist() == [0.0, 1.5, 1.5, -3.5]
    net = unit_net()
    assert [type(m) for m in net.decoder.box_head] == [type(m) for m in head]
    assert [type(m) for m in net.selection.box_head] == [type(m) for m in head]


def test_inverse_sigmoid_clips_its_input():
    """Inputs outside [0, 1] count as 0 or 1, and the two factors are floored at 1e-5."""
    bound = math.log(1e5)
    values = logit(torch.tensor([1.5, 1.0, -0.5, 0.0, 0.5, 0.25]))
    expected = torch.tensor([bound, bound, -bound, -bound, 0.0, -math.log(3.0)])
    torch.testing.assert_close(values, expected, atol=1e-5, rtol=0)
    assert values.dtype == torch.float32 and logit(torch.tensor([0.3], dtype=torch.float64)).dtype == torch.float32


def _plain_attention(dim: int, heads: int) -> MultiHeadAttention:
    attention = MultiHeadAttention(dim, heads)
    for linear in (attention.query, attention.key, attention.value, attention.out):
        nn.init.eye_(linear.weight)
        nn.init.zeros_(linear.bias)
    return attention


def test_attention_scales_by_the_root_of_the_head_width():
    """One head of width 4, query (2, 0, 0, 0), keys (2, 0, 0, 0) and 0: scores 4 / 2 and 0."""
    attention = _plain_attention(4, 1)
    query = torch.tensor([[[2.0, 0.0, 0.0, 0.0]]])
    keys = torch.tensor([[[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]])
    values = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]])
    weight = 1 / (1 + math.exp(-2.0))
    out = attention(query, keys, values)
    torch.testing.assert_close(out[0, 0], torch.tensor([weight, 1 - weight, 0.0, 0.0]), atol=1e-6, rtol=0)
    # Two heads of width 2: the same scores divided by the root of 2, and each head writes its own channels.
    out = _plain_attention(4, 2)(query, keys, values)
    weight = 1 / (1 + math.exp(-4.0 / math.sqrt(2.0)))
    torch.testing.assert_close(out[0, 0], torch.tensor([weight, 1 - weight, 0.0, 0.0]), atol=1e-6, rtol=0)


def test_a_key_that_is_not_allowed_has_no_weight_at_all():
    attention = _plain_attention(4, 2)
    gen = torch.Generator().manual_seed(0)
    query, keys, values = (torch.randn(1, n, 4, generator=gen) for n in (2, 3, 3))
    allowed = torch.tensor([[[True, False, True], [True, True, True]]])
    out = attention(query, keys, values, allowed)
    changed_keys, changed_values = keys.clone(), values.clone()
    changed_keys[0, 1], changed_values[0, 1] = 50.0, 1e30
    again = attention(query, changed_keys, changed_values, allowed)
    assert torch.equal(again[0, 0], out[0, 0]) and again[0, 0].isfinite().all()
    assert not torch.equal(again[0, 1], out[0, 1])
    two_keys = attention(query[:, :1], keys[:, [0, 2]], values[:, [0, 2]])
    torch.testing.assert_close(out[0, 0], two_keys[0, 0], atol=1e-6, rtol=0)


def test_decoder_layer_joins_the_attentions_through_the_gate():
    torch.manual_seed(0)
    layer = DecoderLayer(16, 24, 4, (2, 3), "bilinear").eval()
    assert [name for name, _ in layer.named_children()] == [
        "self_attention", "norm1", "cross_attention", "gate", "norm2", "ffn", "norm3"]
    assert isinstance(layer.ffn[1], nn.ReLU)
    sizes = [(4, 6), (2, 3)]
    h, pos, memory, ref = torch.randn(2, 5, 16), torch.randn(2, 5, 16), torch.randn(2, 30, 16), torch.rand(2, 5, 4)
    allowed = torch.ones(1, 5, 5, dtype=torch.bool)
    allowed[0, 3:, :2] = False
    with torch.no_grad():
        for param in layer.parameters():
            param.normal_(std=0.3)

        def by_hand() -> Tensor:
            x = h + pos
            first = layer.norm1(h + layer.self_attention(x, x, h, allowed.expand(2, -1, -1)))
            attended = layer.cross_attention(first + pos, ref, memory, sizes)
            gates = layer.gate.linear(torch.cat([first, attended], -1)).sigmoid()
            second = layer.norm2(gates[..., :16] * first + gates[..., 16:] * attended)  # no residual addition
            return layer.norm3((second + layer.ffn(second)).clamp(-65504, 65504))

        torch.testing.assert_close(layer(h, pos, ref, memory, sizes, allowed), by_hand(), atol=1e-6, rtol=0)
        layer.gate.linear.weight.zero_()
        layer.gate.linear.bias.zero_()
        x = h + pos
        first = layer.norm1(h + layer.self_attention(x, x, h))
        second = layer.norm2(0.5 * (first + layer.cross_attention(first + pos, ref, memory, sizes)))
        expected = layer.norm3(second + layer.ffn(second))
        torch.testing.assert_close(layer(h, pos, ref, memory, sizes, None), expected, atol=1e-6, rtol=0)
        # The sum before the last normalisation is clamped to the largest half-precision number.
        layer.ffn[2].bias.fill_(torch.inf)
        out = layer(h, pos, ref, memory, sizes, None)
        torch.testing.assert_close(out, layer.norm3.bias.expand_as(out), atol=1e-6, rtol=0)


# --- query selection --------------------------------------------------------------------------


def make_selection(tokens: int = 12, dim: int = 8, classes: int = 3):
    torch.manual_seed(0)
    selection = QuerySelection(dim, classes)
    with torch.no_grad():
        for param in selection.parameters():
            param.normal_(std=0.5)
    anchors = torch.rand(tokens, 4) * 0.8 + 0.1
    valid = torch.ones(tokens, dtype=torch.bool)
    valid[[2, 5, 6]] = False
    return selection, torch.randn(2, tokens, dim), anchors, valid


def test_selection_zeroes_invalid_tokens_and_gives_them_the_unit_box():
    selection, memory, anchors, valid = make_selection()
    assert count(QuerySelection(256, 80)) == 219_476 and count(QuerySelection(128, 80)) == 60_628
    everything = selection(memory, anchors, valid, 12)
    scores = everything.logits.amax(-1)
    assert (scores.diff(dim=1) <= 0).all()
    assert everything.logits.requires_grad and everything.boxes.requires_grad and not everything.content.requires_grad
    assert everything.boxes.dtype == torch.float32

    # Every invalid token has the feature of an all-zero input, whatever its memory.
    shared = selection.norm(selection.project.bias)
    is_shared = (everything.content - shared).abs().amax(-1) < 1e-6
    assert is_shared.sum(dim=1).tolist() == [3, 3]
    assert torch.equal(everything.boxes[is_shared], torch.ones(6, 4))
    torch.testing.assert_close(
        everything.logits[is_shared], selection.cls_head(shared).expand(6, -1), atol=1e-6, rtol=0)
    assert ((everything.boxes[~is_shared] > 0) & (everything.boxes[~is_shared] < 1)).all()

    changed = memory.clone()
    changed[:, ~valid] = torch.randn(2, 3, 8)
    other = selection(changed, anchors, valid, 12)
    assert all(torch.equal(a, b) for a, b in zip(everything, other))

    # The valid ones are the selection among the valid tokens alone.
    plain = selection(memory[:, valid], anchors[valid], valid[valid], 9)
    for ours, theirs in zip(everything, plain):
        torch.testing.assert_close(ours[~is_shared], theirs.flatten(0, 1), atol=1e-6, rtol=0)


def test_selected_invalid_tokens_pass_no_gradient_to_the_box_head():
    selection, memory, anchors, valid = make_selection()
    memory.requires_grad_(True)
    nothing_valid = torch.zeros_like(valid)
    out = selection(memory, anchors, nothing_valid, 5)
    assert torch.equal(out.boxes, torch.ones(2, 5, 4))
    (out.boxes.sum() + out.logits.sum()).backward()
    assert not has_gradient(selection.box_head) and memory.grad.abs().sum() == 0
    assert selection.project.weight.grad.abs().sum() == 0
    assert all(
        (p.grad.abs().sum() > 0 for p in (selection.project.bias, selection.cls_head.weight, selection.norm.weight))
    )

    selection.zero_grad()
    out = selection(memory, anchors, valid, 12)
    out.boxes.sum().backward()
    assert has_gradient(selection.box_head)
    assert (memory.grad[:, ~valid] == 0).all() and (memory.grad[:, valid].abs().sum(-1) > 0).all()


def test_decoder_reads_the_memory_of_invalid_tokens_unchanged():
    """416 x 416 is the smallest square input with invalid tokens."""
    net = unit_net(num_queries=30).eval()
    seen = {}
    hooks = [
        net.selection.register_forward_hook(lambda m, args, out: seen.update(selection=args)),
        net.decoder.register_forward_hook(lambda m, args, out: seen.update(decoder=args)),
    ]
    with torch.no_grad():
        raw = net(torch.randn(1, 3, 416, 416, generator=torch.Generator().manual_seed(0)))
    for hook in hooks:
        hook.remove()
    memory, anchors, valid, num = seen["selection"]
    assert memory.shape == (1, 3549, 64) and int((~valid).sum()) == 204 and num == 30
    assert seen["decoder"][2] is memory and (memory[0, ~valid].abs().sum(-1) > 0).all()
    assert raw["logits"].shape == (1, 30, 3) and raw["boxes"].isfinite().all()
    assert anchors[~valid][:, :2].min().item() == pytest.approx(0.5 / 52) and anchors[~valid][:, 2].max() == 0.05


# --- decoder ----------------------------------------------------------------------------------


@pytest.mark.parametrize("levels", [3, 2])
@pytest.mark.parametrize("training", [True, False])
def test_decoder_equals_its_step_by_step_definition(images, levels, training):
    net = unit_net(**({} if levels == 3 else TWO_LEVELS)).train(training)
    with torch.no_grad():
        net.decoder.pos_mlp[2].bias[:5].fill_(50.0)  # some positional values beyond the clamp
        torch.manual_seed(3)
        raw, (decoder_args, out), layers = traced(net, images, TARGETS)
        decoder = net.decoder
        content, ref_0, memory, sizes, table, allowed = decoder_args
        assert torch.equal(table, weighting_function(8, 0.5, 0.25)) and len(layers) == 2
        assert sizes == ([(8, 12), (4, 6), (2, 3)] if levels == 3 else [(4, 6), (2, 3)])
        num_queries = sum(rows * cols for rows, cols in sizes)
        assert memory.shape == (3, num_queries, 64) and (allowed is not None) == training

        hidden = [h for _, h in layers]
        pre = (decoder.box_head(hidden[0]) + logit(ref_0)).sigmoid()
        torch.testing.assert_close(out.pre_boxes, pre, atol=1e-6, rtol=0)
        dist = torch.zeros(*ref_0.shape[:2], 4, 9)
        ref = ref_0
        for index, (args, h) in enumerate(layers):
            assert args[0] is (content if index == 0 else hidden[index - 1]) and args[3] is memory
            torch.testing.assert_close(args[2], ref, atol=0, rtol=0)  # the layer's reference box
            position = decoder.pos_mlp(ref)
            assert position.abs().max() > 10 and args[1].abs().max() == 10
            torch.testing.assert_close(args[1], position.clamp(-10, 10), atol=1e-6, rtol=0)
            head_input = h if index == 0 else h + hidden[index - 1]
            dist = dist + decoder.dist_heads[index](head_input).unflatten(-1, (4, 9))
            torch.testing.assert_close(out.dist_logits[index], dist, atol=1e-5, rtol=0)
            box = decode(pre, dist.softmax(-1) @ table)
            torch.testing.assert_close(out.boxes[index], box, atol=1e-6, rtol=0)
            logits = decoder.cls_heads[index](h) + decoder.quality_heads[index](dist)
            if training or index == 1:
                torch.testing.assert_close(out.logits[index if training else 0], logits, atol=1e-5, rtol=0)
            ref = out.boxes[index]
        assert out.logits.shape[0] == (2 if training else 1)
        if training:
            torch.testing.assert_close(out.pre_logits, decoder.cls_heads[0](hidden[0]), atol=1e-6, rtol=0)
            assert (out.logits[0] - out.pre_logits).abs().max() > 1e-3  # the quality term
        else:
            assert out.pre_logits is None
        torch.testing.assert_close(out.corners, decode_corners(pre, dist.softmax(-1) @ table), atol=1e-6, rtol=0)
        # The evaluation output: the last layer's ordinary queries, in pixels, clipped.
        pixels = out.corners[:, -num_queries:] * torch.tensor([96.0, 64, 96, 64])
        clipped = pixels.clamp(min=0).minimum(torch.tensor([96.0, 64, 96, 64]))
        torch.testing.assert_close(raw["boxes"], clipped, atol=1e-4, rtol=0)
        assert torch.equal(raw["logits"], out.logits[-1, :, -num_queries:])


def test_heads_exist_once_per_layer_and_box_head_and_positional_mlp_once():
    net = unit_net(num_decoder_layers=3)
    decoder = net.decoder
    assert [len(m) for m in (decoder.layers, decoder.cls_heads, decoder.dist_heads, decoder.quality_heads)] == [3] * 4
    assert {name for name, _ in decoder.named_children()} == {
        "pos_mlp", "layers", "cls_heads", "dist_heads", "quality_heads", "box_head"}
    assert decoder.dist_heads[0][4].out_features == 4 * 9 and decoder.box_head[4].out_features == 4
    assert [tuple(m.weight.shape) for m in (decoder.pos_mlp[0], decoder.pos_mlp[2])] == [(128, 4), (64, 128)]
    assert all(isinstance(layer.gate, Gate) for layer in decoder.layers)
    assert all(layer.gate.linear.weight.shape == (128, 128) for layer in decoder.layers)
    parameters = [p for p in decoder.parameters()]
    assert len({id(p) for p in parameters}) == len(parameters)
    assert not any("value" in n or ".out." in n for n, _ in decoder.named_parameters() if "cross_attention" in n)


@pytest.mark.parametrize("levels", [3, 2])
def test_raw_output_contract(images, levels):
    net = unit_net(num_queries=15, dn_queries=12, **({} if levels == 3 else TWO_LEVELS)).train()
    raw = net(images, TARGETS)
    assert list(raw) == ["logits", "boxes", "train"]
    train = raw["train"]
    assert list(train) == [
        "size", "dec_logits", "dec_boxes", "enc_logits", "enc_boxes", "pre_logits", "pre_boxes", "dist_logits",
        "dn_groups",
    ]
    slots = 12  # three objects at most: two groups of six slots
    shapes = {
        "size": (2,), "dec_logits": (2, 3, slots + 15, 3), "dec_boxes": (2, 3, slots + 15, 4),
        "enc_logits": (3, 15, 3), "enc_boxes": (3, 15, 4), "pre_logits": (3, slots + 15, 3),
        "pre_boxes": (3, slots + 15, 4), "dist_logits": (2, 3, slots + 15, 4, 9), "dn_groups": (),
    }
    assert {k: tuple(v.shape) for k, v in train.items()} == shapes
    assert train["size"].tolist() == [64, 96] and train["dn_groups"].item() == 2
    assert train["dn_groups"].dtype == torch.int64 and not train["dn_groups"].requires_grad
    assert all(train[k].dtype == torch.float32 for k in shapes if k != "dn_groups")
    for key in ("dec_logits", "dec_boxes", "enc_logits", "enc_boxes", "pre_logits", "pre_boxes", "dist_logits"):
        assert train[key].requires_grad, key
    assert raw["logits"].shape == (3, 15, 3) and raw["boxes"].shape == (3, 15, 4)
    assert torch.equal(raw["logits"], train["dec_logits"][-1, :, slots:])
    x1, y1, x2, y2 = raw["boxes"].unbind(-1)
    assert (x1 >= 0).all() and (y1 >= 0).all() and (x2 <= 96).all() and (y2 <= 64).all()

    net.eval()
    with torch.no_grad():
        evaluated = net(images)
    assert list(evaluated) == ["logits", "boxes"]
    assert evaluated["logits"].shape == (3, 15, 3) and evaluated["boxes"].shape == (3, 15, 4)
    assert all(v.dtype == torch.float32 for v in evaluated.values())


def test_fewer_tokens_than_queries():
    net = unit_net().eval()
    with torch.no_grad():
        assert net(torch.zeros(1, 3, 64, 64))["logits"].shape == (1, 84, 3)
        assert net(torch.zeros(1, 3, 32, 64))["boxes"].shape == (1, 42, 4)
    two = unit_net(**TWO_LEVELS).eval()
    with torch.no_grad():
        assert two(torch.zeros(1, 3, 64, 64))["logits"].shape == (1, 20, 3)


def test_evaluation_boxes_may_be_empty_and_are_clipped():
    net = unit_net(num_queries=10).eval()
    with torch.no_grad():
        for head in net.decoder.dist_heads:  # all mass on the first bin: every edge moves inwards by one box size
            head[4].weight.zero_()
            head[4].bias.copy_(torch.tensor([50.0, *[0.0] * 8]).repeat(4))
        raw = net(torch.randn(2, 3, 64, 64))
    x1, y1, x2, y2 = raw["boxes"].unbind(-1)
    assert (x2 < x1).all() and (y2 < y1).all()
    assert (raw["boxes"] >= 0).all() and (raw["boxes"] <= 64).all()


@pytest.mark.parametrize("shape", [(1, 3, 650, 640), (1, 3, 64, 50), (1, 3, 0, 64), (1, 1, 64, 64), (3, 64, 64)])
@pytest.mark.parametrize("training", [True, False])
def test_invalid_images(shape, training):
    net = unit_net(active=False).train(training)
    with pytest.raises(ValueError, match="multiples of 32|shape"):
        net(torch.zeros(shape))


def test_training_needs_more_than_one_value_per_channel():
    net = unit_net(active=False).train()
    with pytest.raises(ValueError, match="32x32 with batch size 1.*more than one value per channel"):
        net(torch.zeros(1, 3, 32, 32))
    net(torch.zeros(2, 3, 32, 32))
    net(torch.zeros(1, 3, 32, 64))
    net.eval()(torch.zeros(1, 3, 32, 32))


def test_number_of_targets_must_match(images):
    with pytest.raises(ValueError, match="3 images but 2 targets"):
        unit_net(active=False).train()(images, TARGETS[:2])


# --- denoising queries in the network ---------------------------------------------------------


@pytest.mark.parametrize("case", ["no targets", "no queries", "empty images", "evaluation"])
def test_forward_without_denoising_queries(images, case):
    net = unit_net(num_queries=15, dn_queries=0 if case == "no queries" else 12).train(case != "evaluation")
    targets = {"no targets": None, "empty images": [target([], [])] * 3}.get(case, TARGETS)
    raw, (args, _), _ = traced(net, images, targets)
    assert args[0].shape == (3, 15, 64) and args[5] is None
    if case != "evaluation":
        train = raw["train"]
        assert train["dn_groups"].item() == 0 and train["dec_logits"].shape == (2, 3, 15, 3)
        train["dec_logits"].sum().backward()
        assert net.label_table.weight.grad is None


def test_ordinary_queries_do_not_depend_on_the_denoising_queries(images):
    net = unit_net(num_queries=15, dn_queries=12).train()
    with torch.no_grad():
        torch.manual_seed(1)
        first = net(images, TARGETS)["train"]
        torch.manual_seed(2)
        second = net(images, TARGETS)["train"]
        none = net(images, None)["train"]
    for key in ("dec_logits", "dec_boxes", "pre_logits", "pre_boxes", "dist_logits"):
        axis = 2 if first[key].ndim > 3 and key.startswith(("dec", "dist")) else 1
        ordinary = [t[key].narrow(axis, t[key].shape[axis] - 15, 15) for t in (first, second, none)]
        torch.testing.assert_close(ordinary[1], ordinary[0], atol=1e-5, rtol=0)
        torch.testing.assert_close(ordinary[2], ordinary[0], atol=1e-5, rtol=0)
        slots = [t[key].narrow(axis, 0, 12) for t in (first, second)]
        assert (slots[0] - slots[1]).abs().max() > 1e-3
    assert all(torch.equal(first[k], none[k]) for k in ("enc_logits", "enc_boxes"))


def test_decoder_isolates_groups_but_not_the_padding_inside_a_group():
    """Two groups of four slots, then three ordinary queries; the second image has one object."""
    torch.manual_seed(0)
    decoder = Decoder(32, 48, 4, 2, (2, 3, 1), "bilinear", 5, 8)
    randomise(decoder)
    table = weighting_function(8, 0.5, 0.25)
    sizes = [(8, 12), (4, 6), (2, 3)]
    layout = slot_layout([2, 1], 2)
    assert layout.real.tolist() == [[True] * 8, [True, False] * 4]
    memory, content, ref = torch.randn(2, 126, 32), torch.randn(2, 11, 32), torch.rand(2, 11, 4)
    allowed = attention_mask(layout, 3)[None]

    def outputs(c: Tensor, r: Tensor) -> list[Tensor]:
        out = decoder.train()(c, r, memory, sizes, table, allowed)
        return [out.logits, out.boxes, out.dist_logits, out.pre_boxes[None], out.pre_logits[None]]

    def changed(slots: list[int], image: int = 1) -> list[Tensor]:
        c, r = content.clone(), ref.clone()
        c[image, slots], r[image, slots] = torch.randn(len(slots), 32), torch.rand(len(slots), 4)
        return outputs(c, r)

    with torch.no_grad():
        base = outputs(content, ref)
        for out, expected in zip(changed([5]), base, strict=True):  # a padding slot of the second group
            torch.testing.assert_close(out[:, 1, :4], expected[:, 1, :4], atol=1e-5, rtol=0)  # the other group
            torch.testing.assert_close(out[:, 1, 8:], expected[:, 1, 8:], atol=1e-5, rtol=0)  # the ordinary queries
            torch.testing.assert_close(out[:, 0], expected[:, 0], atol=1e-5, rtol=0)  # the other image
            assert (out[:, 1, [4, 6]] - expected[:, 1, [4, 6]]).abs().max() > 1e-3  # the real slots of its group
        for out, expected in zip(changed([0, 1, 2, 3]), base, strict=True):
            torch.testing.assert_close(out[:, 1, 4:], expected[:, 1, 4:], atol=1e-5, rtol=0)
        for out, expected in zip(changed([8, 9, 10]), base, strict=True):  # everyone reads the ordinary queries
            assert ((out[:, 1] - expected[:, 1]).abs().flatten(2).amax(-1) > 1e-4).all()


def test_label_table_gets_gradient_in_its_class_rows_only(images):
    net = unit_net(num_queries=15, dn_queries=12).train()
    assert net.label_table.weight.shape == (4, 64) and net.label_table.padding_idx == 3
    torch.manual_seed(0)
    train = net(images, TARGETS)["train"]
    (train["dec_logits"].sum() + train["dec_boxes"].sum() + train["dist_logits"].sum()).backward()
    gradient = net.label_table.weight.grad
    assert (gradient[3] == 0).all() and (gradient[:3].abs().sum(-1) > 0).all()


# --- gradients --------------------------------------------------------------------------------


def test_distribution_logits_accumulate_in_the_graph(images):
    net = unit_net().train()
    decoder = net.decoder
    train = net(images, TARGETS)["train"]
    train["dist_logits"][0].sum().backward(retain_graph=True)
    assert has_gradient(decoder.dist_heads[0]) and has_gradient(decoder.layers[0]) and has_gradient(net.encoder)
    later = (decoder.dist_heads[1], decoder.layers[1], decoder.cls_heads, decoder.quality_heads, decoder.box_head)
    assert not any(has_gradient(module) for module in later)
    net.zero_grad()
    train["dist_logits"][1].sum().backward()
    assert all(has_gradient(m) for m in (decoder.dist_heads[0], decoder.dist_heads[1], *decoder.layers))
    assert not has_gradient(decoder.box_head) and not has_gradient(net.selection)


def test_distribution_head_reads_the_previous_output_without_gradient():
    torch.manual_seed(0)
    decoder = Decoder(16, 24, 4, 2, (2, 3), "bilinear", 3, 8)
    randomise(decoder)
    sizes = [(4, 6), (2, 3)]
    seen = []
    decoder.dist_heads[1].register_forward_hook(lambda m, args, out: seen.append(args[0]))
    outputs = []
    for layer in decoder.layers:
        layer.register_forward_hook(lambda m, args, out: outputs.append(out))
    table = weighting_function(8, 0.5, 0.25)
    out = decoder.train()(torch.randn(2, 5, 16), torch.rand(2, 5, 4), torch.randn(2, 30, 16), sizes, table)
    torch.testing.assert_close(seen[0], outputs[0] + outputs[1], atol=1e-6, rtol=0)
    # Cut the second layer off the first: what is left of the gradient came through the sum.
    head_output = decoder.dist_heads[1](seen[0]).sum()
    (gradient,) = torch.autograd.grad(head_output, outputs[0], allow_unused=True, retain_graph=True)
    through_layer = torch.autograd.grad(outputs[1].sum(), outputs[0], retain_graph=True)[0]
    assert gradient is not None and through_layer.abs().sum() > 0
    direct = torch.autograd.grad(seen[0].sum(), outputs[0], retain_graph=True)[0]
    torch.testing.assert_close(direct, through_layer, atol=1e-6, rtol=0)  # no term of 1 from the sum itself
    assert out.dist_logits.requires_grad


def test_reference_of_a_later_layer_is_detached(images):
    """The output of the second layer depends on the first layer's box, but passes it no gradient."""
    net = unit_net().train()
    decoder = net.decoder
    outputs = []
    hook = decoder.layers[1].register_forward_hook(lambda module, args, out: outputs.append(out))
    net(images, TARGETS)
    hook.remove()
    outputs[0].sum().backward()
    assert has_gradient(decoder.layers[0]) and has_gradient(decoder.layers[1]) and has_gradient(decoder.pos_mlp)
    for module in (decoder.dist_heads[0], decoder.box_head):
        assert all(p.grad is None or not p.grad.any() for p in module.parameters())
    # The value does depend on them.
    with torch.no_grad():
        torch.manual_seed(0)
        before = net(images, TARGETS)["train"]["dec_logits"][1]
        decoder.dist_heads[0][4].bias.add_(0.5 * torch.randn(36))
        torch.manual_seed(0)
        assert (net(images, TARGETS)["train"]["dec_logits"][1] - before).abs().max() > 1e-3


def test_decoded_boxes_pass_no_gradient_to_the_initial_box(images):
    net = unit_net().train()
    decoder = net.decoder
    train = net(images, TARGETS)["train"]
    train["pre_boxes"].retain_grad()
    train["dec_boxes"].sum().backward(retain_graph=True)
    assert train["pre_boxes"].grad is None or train["pre_boxes"].grad.abs().sum() == 0
    assert not has_gradient(decoder.box_head) and not has_gradient(decoder.cls_heads)
    assert all(has_gradient(m) for m in (*decoder.dist_heads, *decoder.layers, decoder.pos_mlp))
    net.zero_grad()
    train["pre_boxes"].sum().backward(retain_graph=True)
    assert has_gradient(decoder.box_head) and has_gradient(decoder.layers[0])
    assert not any(has_gradient(m) for m in (decoder.layers[1], decoder.dist_heads, decoder.cls_heads))
    # The positional query of the first layer is built from a reference without gradient.
    net.zero_grad()
    train["pre_logits"].sum().backward(retain_graph=True)
    assert has_gradient(decoder.cls_heads[0]) and not has_gradient(decoder.cls_heads[1])
    assert not has_gradient(decoder.quality_heads) and not has_gradient(decoder.dist_heads)


def test_class_logits_reach_the_distribution_heads_through_the_quality_term(images):
    net = unit_net().train()
    decoder = net.decoder
    train = net(images, TARGETS)["train"]
    train["dec_logits"][0].sum().backward(retain_graph=True)
    assert all(has_gradient(m) for m in (decoder.cls_heads[0], decoder.quality_heads[0], decoder.dist_heads[0]))
    assert not any(has_gradient(m) for m in (decoder.cls_heads[1], decoder.quality_heads[1], decoder.dist_heads[1]))
    net.zero_grad()
    train["dec_logits"][1].sum().backward()
    assert all(has_gradient(m) for m in (decoder.cls_heads[1], decoder.quality_heads[1], *decoder.dist_heads))
    assert not has_gradient(decoder.cls_heads[0]) and not has_gradient(decoder.quality_heads[0])


def test_decoder_outputs_do_not_reach_the_selection_heads(images):
    net = unit_net().train()
    train = net(images, TARGETS)["train"]
    decoder_side = ("dec_logits", "dec_boxes", "pre_logits", "pre_boxes", "dist_logits")
    sum(train[k].sum() for k in decoder_side).backward(retain_graph=True)
    assert not has_gradient(net.selection) and has_gradient(net.encoder) and has_gradient(net.backbone)
    net.zero_grad()
    (train["enc_logits"].sum() + train["enc_boxes"].sum()).backward()
    assert has_gradient(net.selection.box_head) and has_gradient(net.selection.cls_head) and has_gradient(net.encoder)
    assert not has_gradient(net.decoder) and net.label_table.weight.grad is None


# --- initial state ----------------------------------------------------------------------------


def test_decoder_layers_start_with_the_values_of_the_first():
    net = unit_net(active=False, num_decoder_layers=3)
    first, *others = net.decoder.layers
    reference = dict(first.named_parameters())
    for layer in others:
        for name, param in layer.named_parameters():
            assert param is not reference[name] and torch.equal(param, reference[name]), name
    for heads in (net.decoder.cls_heads, net.decoder.dist_heads, net.decoder.quality_heads):
        assert not torch.equal(next(heads[0].parameters()), next(heads[1].parameters()))
        assert not torch.equal(next(heads[1].parameters()), next(heads[2].parameters()))


@pytest.mark.parametrize("levels", [3, 2])
def test_initial_boxes_distributions_and_logits(images, levels):
    net = unit_net(active=False, num_queries=15, dn_queries=12, **({} if levels == 3 else TWO_LEVELS)).train()
    torch.manual_seed(5)
    raw, (args, out), layers = traced(net, images, TARGETS)
    train = raw["train"]
    ref_0 = args[1]
    sizes = [(8, 12), (4, 6), (2, 3)][-levels:]
    anchors, valid = make_anchors(sizes)
    assert valid.all()
    # The selection boxes are anchors, the initial boxes the references, the decoded boxes the initial boxes.
    assert torch.cdist(train["enc_boxes"].flatten(0, 1).double(), anchors.double()).amin(1).max() < 1e-6
    torch.testing.assert_close(train["pre_boxes"], ref_0, atol=1e-5, rtol=0)
    assert torch.equal(ref_0[:, 12:], train["enc_boxes"])
    assert (train["dist_logits"] == 0).all()
    for boxes in train["dec_boxes"]:
        torch.testing.assert_close(boxes, train["pre_boxes"], atol=1e-6, rtol=0)
    for layer_args, _ in layers:
        torch.testing.assert_close(layer_args[2], ref_0, atol=1e-5, rtol=0)
    # Every quality term is 0.
    assert torch.equal(train["dec_logits"][0], train["pre_logits"])
    for head in net.decoder.quality_heads:
        assert (head(torch.randn(5, 4, 9)) == 0).all()
    # Every gate value is 0.5.
    for layer in net.decoder.layers:
        assert (layer.gate.linear(torch.randn(3, 128)).sigmoid() == 0.5).all()
    # Class probabilities start near 0.01.
    probabilities = torch.cat([train[k].flatten() for k in ("dec_logits", "enc_logits", "pre_logits")]).sigmoid()
    assert 0.0003 < probabilities.min() and probabilities.max() < 0.15 and 0.007 < probabilities.median() < 0.014


def test_initial_parameters():
    net = unit_net(active=False, num_decoder_layers=3, encoder_dim=128, encoder_ffn_dim=96, ffn_dim=80)
    decoder, selection = net.decoder, net.selection

    def within(tensor: Tensor, bound: float, zero: bool = False) -> bool:
        return bool(tensor.abs().max() <= bound) and bool(tensor.abs().max() > (0 if zero else 0.6 * bound))

    for head in (selection.cls_head, *decoder.cls_heads):
        assert (head.bias == PRIOR_LOGIT_EXACT).all() and within(head.weight, 1 / 8)
    assert PRIOR_LOGIT_EXACT == pytest.approx(PRIOR, abs=1e-6)
    for head in (selection.box_head, decoder.box_head, *decoder.dist_heads):
        assert (head[4].weight == 0).all() and (head[4].bias == 0).all()
        for linear in (head[0], head[2]):
            assert within(linear.weight, 1 / 8) and within(linear.bias, 1 / 8)
    for head in decoder.quality_heads:
        assert (head[2].weight == 0).all() and (head[2].bias == 0).all()
        assert within(head[0].weight, 1 / math.sqrt(20)) and within(head[0].bias, 1 / math.sqrt(20))
        assert 1 / math.sqrt(20) == pytest.approx(0.223607, abs=1e-6)
    assert within(selection.project.weight, math.sqrt(6 / 128)) and within(selection.project.bias, 1 / 8)
    assert within(decoder.pos_mlp[0].weight, math.sqrt(6 / 132)) and within(decoder.pos_mlp[0].bias, 0.5)
    assert within(decoder.pos_mlp[2].weight, math.sqrt(6 / 192)) and within(decoder.pos_mlp[2].bias, 1 / math.sqrt(128))
    for layer in decoder.layers:
        assert within(layer.ffn[0].weight, math.sqrt(6 / 144)) and within(layer.ffn[0].bias, 1 / 8)
        assert within(layer.ffn[2].weight, math.sqrt(6 / 144)) and within(layer.ffn[2].bias, 1 / math.sqrt(80))
        assert (layer.gate.linear.weight == 0).all() and (layer.gate.linear.bias == 0).all()
        attention = layer.cross_attention
        assert (attention.offsets.weight == 0).all() and (attention.weights.weight == 0).all()
        assert (attention.weights.bias == 0).all()
        assert torch.equal(attention.offsets.bias, initial_offsets(4, (3, 6, 3)).flatten())
    encoder_layer = net.encoder.aifi
    for linear, fan_in in ((encoder_layer.ffn[0], 128), (encoder_layer.ffn[2], 96)):
        assert within(linear.weight, 1 / math.sqrt(fan_in)) and within(linear.bias, 1 / math.sqrt(fan_in))
    attentions = [m for m in net.modules() if isinstance(m, MultiHeadAttention)]
    assert len(attentions) == 4
    for attention in attentions:
        dim = attention.out.in_features
        for linear in (attention.query, attention.key, attention.value):
            assert within(linear.weight, math.sqrt(6 / (4 * dim))) and (linear.bias == 0).all()
        assert within(attention.out.weight, 1 / math.sqrt(dim)) and (attention.out.bias == 0).all()
    for module in net.modules():
        if isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
            assert (module.weight == 1).all() and (module.bias == 0).all()
        if isinstance(module, nn.BatchNorm2d):
            assert (module.running_mean == 0).all() and (module.running_var == 1).all()
            assert (module.eps, module.momentum) == (1e-5, 0.1)
        if isinstance(module, ScalarAffine):
            assert module.weight.item() == 1 and module.bias.item() == 0
        if isinstance(module, nn.Conv2d):
            assert module.bias is None
    # Projections between an encoder and a decoder of different width.
    assert len(net.dec_proj) == 3
    for proj in net.dec_proj:
        assert within(proj.conv.weight, math.sqrt(6 / (128 + 64)))
    # The label table: normal rows and a zero row for padding slots.
    table = net.label_table.weight
    assert (table[3] == 0).all() and 0.8 < table[:3].std() < 1.2 and abs(table[:3].mean()) < 0.2
    assert net.fdr_a.item() == 0.5 and net.fdr_scale.item() == 4.0


PRIOR_LOGIT_EXACT = -math.log(99)


def test_initial_ranges_golden_values():
    values = {
        128: (0.108253, 0.088388), 256: (0.076547, 0.062500), 384: (0.062500, 0.051031),
    }
    for dim, (joint, out) in values.items():
        assert math.sqrt(6 / (4 * dim)) == pytest.approx(joint, abs=1e-6)
        assert 1 / math.sqrt(dim) == pytest.approx(out, abs=1e-6)
    net = unit_net(active=False)
    assert net.encoder.aifi.attention.query.weight.abs().max().item() == pytest.approx(math.sqrt(6 / 256), rel=0.01)
    # Width 256 with a feed-forward width of 1024.
    assert math.sqrt(6 / 516) == pytest.approx(0.107833, abs=1e-6)
    assert math.sqrt(6 / 768) == pytest.approx(0.088388, abs=1e-6)
    assert 1 / math.sqrt(512) == pytest.approx(0.044194, abs=1e-6)
    assert math.sqrt(6 / 1280) == pytest.approx(0.068465, abs=1e-6)
    assert (1 / math.sqrt(256), 1 / math.sqrt(1024)) == (0.0625, 0.03125)
    assert math.sqrt(6 / 640) == pytest.approx(0.096825, abs=1e-6)  # projection from width 384 to 256


def test_initial_convolutions():
    net = unit_net(active=False)
    for name, module in net.backbone.named_modules():
        if isinstance(module, nn.Conv2d) and module.weight.numel() > 2000:
            kernel, groups = module.kernel_size[0], module.groups
            expected = math.sqrt(2 / (kernel**2 * module.out_channels / groups))
            assert module.weight.std().item() == pytest.approx(expected, rel=0.1), name
            assert module.weight.abs().max() > 2 * expected  # normal, not uniform
    depthwise = net.backbone.stage4[1].layers[0][1].conv
    assert depthwise.groups == 128 and depthwise.weight.std().item() == pytest.approx(math.sqrt(2 / 25), rel=0.1)
    for name, module in net.encoder.named_modules():
        if isinstance(module, nn.Conv2d):
            bound = 1 / math.sqrt(module.in_channels * module.kernel_size[0] ** 2 / module.groups)
            assert module.weight.abs().max() <= bound, name
            if module.weight.numel() > 500:
                assert module.weight.abs().max() > 0.95 * bound, name
    assert net.encoder.down[0][1].conv.groups == 64  # bound 1 / 3


# --- stored state -----------------------------------------------------------------------------


def test_state_holds_parameters_and_batch_norm_statistics_only():
    net = unit_net().eval()
    before = list(net.state_dict())
    net(torch.zeros(1, 3, 64, 96))
    net(torch.zeros(1, 3, 96, 64))
    net.train()(torch.zeros(2, 3, 64, 64), [TARGETS[0], TARGETS[2]])
    state = net.state_dict()
    assert list(state) == before
    parameters = {n for n, _ in net.named_parameters()}
    statistics = {
        f"{name}.{key}" for name, module in net.named_modules() if isinstance(module, nn.BatchNorm2d)
        for key in ("running_mean", "running_var", "num_batches_tracked")
    }
    assert set(state) == parameters | statistics and not parameters & statistics
    assert {n.rsplit(".", 1)[-1] for n in parameters} == {"weight", "bias", "fdr_a", "fdr_scale"}
    assert all(v.isfinite().all() for v in state.values())
    assert "table" not in state and not any(key in name for name in state for key in ("anchor", "valid", "encoding"))
    assert not any(name.endswith(".scale") for name in state)
    assert {n for n, _ in net.named_buffers()} - set(state) == {
        "table", *(f"decoder.layers.{i}.cross_attention.scale" for i in range(2))}
    assert state["label_table.weight"].shape == (4, 64)
    # The state of a model holds all heads, also those that evaluation does not use.
    assert {"decoder.cls_heads.0.weight", "decoder.quality_heads.0.0.weight", "decoder.dist_heads.1.4.bias"} <= set(
        state
    )


def test_stored_constants_are_parameters_without_gradient():
    net = unit_net(fdr_c=0.125)
    assert isinstance(net.fdr_a, nn.Parameter) and isinstance(net.fdr_scale, nn.Parameter)
    assert not net.fdr_a.requires_grad and not net.fdr_scale.requires_grad
    assert net.fdr_a.dtype == torch.float32 and net.fdr_a.shape == net.fdr_scale.shape == (1,)
    assert (net.fdr_a.item(), net.fdr_scale.item()) == (0.5, 8.0)
    frozen = [n for n, p in net.named_parameters() if not p.requires_grad]
    assert frozen == ["fdr_a", "fdr_scale"]
    assert count(net) - sum(p.numel() for p in net.parameters() if p.requires_grad) == 2


def test_forward_does_not_read_the_stored_constants(images):
    net = unit_net().eval()
    with torch.no_grad():
        expected = net(images)
        net.fdr_a.fill_(0.503)
        net.fdr_scale.fill_(123.0)
        assert all(torch.equal(v, expected[k]) for k, v in net(images).items())
    # The table follows the configuration.
    assert torch.equal(unit_net(fdr_c=0.125).table, weighting_function(8, 0.5, 0.125))
    assert torch.equal(net.table, weighting_function(8, 0.5, 0.25))


def test_loading_checks_the_stored_constants():
    net = unit_net()
    state = {k: v.clone() for k, v in net.state_dict().items()}
    other = unit_net(seed=1)
    other.load_state_dict(state)
    assert all(torch.equal(v, state[k]) for k, v in other.state_dict().items())

    # A deviation by rounding is accepted, and the loaded values are kept as they are.
    state["fdr_a"] = torch.tensor([0.5 * 1.009])
    state["fdr_scale"] = torch.tensor([4.0 * 0.991])
    other.load_state_dict(state)
    assert torch.equal(other.fdr_a, state["fdr_a"]) and torch.equal(other.fdr_scale, state["fdr_scale"])

    for name, value in (("fdr_a", 0.5 * 1.011), ("fdr_a", 0.25), ("fdr_scale", 8.0), ("fdr_scale", 4.0 * 0.989),
                        ("fdr_scale", math.nan)):
        wrong = {**net.state_dict(), name: torch.tensor([value])}
        before = {k: v.clone() for k, v in other.state_dict().items()}
        with pytest.raises(ValueError, match=f"{name} = .*configuration gives"):
            other.load_state_dict(wrong)
        assert all(torch.equal(v, before[k]) for k, v in other.state_dict().items())  # nothing was loaded
    with pytest.raises(ValueError, match="fdr_scale = 8"):
        net.load_state_dict(unit_net(fdr_c=0.125).state_dict())
    with pytest.raises(RuntimeError, match="Missing key"):
        net.load_state_dict({k: v for k, v in state.items() if k != "fdr_a"})


def test_evaluation_uses_neither_the_earlier_heads_nor_the_label_table(images):
    net = unit_net().eval()
    with torch.no_grad():
        expected = net(images)
        for module in (net.decoder.cls_heads[0], net.decoder.quality_heads[0], net.label_table):
            for param in module.parameters():
                param.add_(1.0)
        assert all(torch.equal(v, expected[k]) for k, v in net(images).items())
        net.decoder.quality_heads[1][2].bias.add_(0.5)
        torch.testing.assert_close(net(images)["logits"], expected["logits"] + 0.5, atol=1e-5, rtol=0)
        net.decoder.dist_heads[0][4].bias.add_(torch.randn(36))
        assert not torch.equal(net(images)["boxes"], expected["boxes"])


def test_evaluation_ignores_the_targets(images):
    net = unit_net().eval()
    with torch.no_grad():
        expected = net(images)
        assert all(torch.equal(v, expected[k]) for k, v in net(images, TARGETS).items())


# --- use by the core --------------------------------------------------------------------------


def test_deep_copy_after_a_training_step(images):
    net = unit_net().train()
    net(images, TARGETS)["train"]["dec_logits"].sum().backward()
    clone = copy.deepcopy(net).eval()
    net.eval()
    with torch.no_grad():
        got, expected = clone(images), net(images)
        assert all(torch.equal(got[k], expected[k]) for k in expected)
        clone.decoder.cls_heads[-1].weight.add_(1.0)
        assert torch.equal(net(images)["logits"], expected["logits"])


@pytest.mark.parametrize("levels", [3, 2])
def test_trainer_forward_check(levels):
    net = unit_net(active=False, num_classes=1, **({} if levels == 3 else TWO_LEVELS))
    before = {k: v.clone() for k, v in net.state_dict().items()}
    calls = []
    hook = net.decoder.register_forward_hook(lambda m, args, out: calls.append(args[1].shape[1]))
    trainer._check_forward(net, (64, 64), takes_targets=True)
    hook.remove()
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())
    with pytest.raises(ValueError, match="32x32"):
        trainer._check_forward(net, (32, 32), takes_targets=True)
    # One image with one object: 100 groups of two slots, more slots than ordinary queries.
    tokens = 84 if levels == 3 else 20
    torch.manual_seed(0)
    raw = net.train()(torch.zeros(1, 3, 64, 64), [target([[16, 16, 48, 48]], [0])])
    assert raw["train"]["dn_groups"].item() == 100 and raw["train"]["dec_logits"].shape == (2, 1, 200 + tokens, 1)
    assert calls == [tokens, 200 + tokens]  # the evaluation forward, then the training forward of the check


@pytest.mark.parametrize("sampling", ["bilinear", "discrete"])
def test_weight_decay_groups(sampling):
    net = unit_net(sampling=sampling)
    optimizer = trainer.build_optimizer(net, OptimConfig(optimizer="adamw", lr=1e-4, weight_decay=1e-4))
    names = {id(p): n for n, p in net.named_parameters()}
    decay, no_decay = ({names[id(p)] for p in group["params"]} for group in optimizer.param_groups)
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    frozen = set(names.values()) - trainable
    offsets = {n for n in names.values() if ".offsets." in n}
    assert frozen == {"fdr_a", "fdr_scale"} | (offsets if sampling == "discrete" else set())
    assert decay | no_decay == trainable and not decay & no_decay
    norms = {
        f"{name}.{k}" for name, m in net.named_modules()
        if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)) for k in ("weight", "bias")
    }
    assert no_decay == {n for n in trainable if n.endswith(".bias")} | norms
    assert "label_table.weight" in decay
    affine = {n for n in trainable if ".affine." in n}
    assert len(affine) == 60 and {n for n in affine if n.endswith(".weight")} <= decay
    assert {n for n in affine if n.endswith(".bias")} <= no_decay
    biases = ("gate.linear.bias", "dist_heads.0.4.bias", "quality_heads.1.2.bias", "cls_heads.0.bias")
    assert all(any(n.endswith(b) for n in no_decay) for b in biases)


def test_box_arithmetic_stays_in_float32_under_autocast(images):
    net = unit_net(active=False, num_queries=15, dn_queries=12).train()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):  # not every CPU has a bfloat16 backward
        torch.manual_seed(7)
        raw = net(images, TARGETS)
        points = net.decoder.layers[0].cross_attention.locations(torch.randn(1, 1, 64), torch.rand(1, 1, 4))
    train = raw["train"]
    assert train["pre_logits"].dtype == torch.bfloat16  # autocast was in effect
    keys = ("dec_boxes", "enc_boxes", "pre_boxes", "dist_logits")
    assert all(t.dtype == torch.float32 for t in (raw["boxes"], points, *(train[k] for k in keys)))
    torch.manual_seed(7)
    noised = build_denoising(TARGETS, (64, 96), 3, 12, 0.5, 1.0).boxes
    for boxes in train["dec_boxes"]:
        torch.testing.assert_close(boxes, torch.cat([noised, train["enc_boxes"]], 1), atol=2e-5, rtol=0)
