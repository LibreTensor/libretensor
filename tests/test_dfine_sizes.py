"""D-FINE sizes N, S, M, L and X: the HGNetv2 backbones, the parameter counts of every part, the shapes."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from libretensor.models.dfine.network import (
    HGNETS,
    Backbone,
    ConvBN,
    CspPath,
    DfineNet,
    GelanFusion,
    HgBlock,
    HgUnit,
    HybridEncoder,
    ScalarAffine,
    dist_mlp,
)
from libretensor.models.rtdetrv2.network import RepBlock

pytestmark = pytest.mark.usefixtures("one_thread")

SIZE_N = {
    "feature_levels": 2, "encoder_dim": 128, "encoder_ffn_dim": 512, "hidden_dim": 128, "ffn_dim": 512,
    "gelan_dim": 21, "gelan_depth": 2, "sampling_points": [6, 6],
}
SIZE_S: dict = {}
SIZE_M = {"backbone": "b2", "gelan_dim": 128, "gelan_depth": 2, "num_decoder_layers": 4}
SIZE_L = {"backbone": "b4", "scalar_affine": False, "gelan_dim": 128, "gelan_depth": 3, "num_decoder_layers": 6}
SIZE_X = {
    "backbone": "b5", "scalar_affine": False, "encoder_dim": 384, "encoder_ffn_dim": 2048, "gelan_dim": 192,
    "gelan_depth": 3, "num_decoder_layers": 6, "fdr_c": 0.125,
}
SIZES = {"n": SIZE_N, "s": SIZE_S, "m": SIZE_M, "l": SIZE_L, "x": SIZE_X}
SMOKE = {
    "encoder_dim": 128, "hidden_dim": 128, "encoder_ffn_dim": 512, "ffn_dim": 512, "gelan_dim": 32,
    "num_queries": 100, "dn_queries": 100,
}
UNIT = {
    "encoder_dim": 64, "hidden_dim": 64, "encoder_ffn_dim": 128, "ffn_dim": 128, "num_heads": 4,
    "gelan_dim": 16, "gelan_depth": 1, "num_decoder_layers": 2, "fdr_bins": 8,
}
TWO_LEVELS = {"feature_levels": 2, "sampling_points": [6, 6]}

# Per size, 80 classes: the rows of the count table, top to bottom.
PARTS = {
    #     backbone    encoder     to decoder  selection  labels  pos_mlp  layers     cls      dist     qual   box
    "n": (1_850_396, 703_824, 0, 60_628, 10_368, 34_176, 904_416, 30_960, 150_156, 4_227, 33_540),
    "s": (1_850_396, 4_021_504, 0, 219_476, 20_736, 133_888, 3_380_832, 61_680, 496_524, 4_227, 132_612),
    "m": (6_026_626, 7_799_040, 0, 219_476, 20_736, 133_888, 4_507_776, 82_240, 662_032, 5_636, 132_612),
    "l": (13_553_376, 9_343_232, 0, 219_476, 20_736, 133_888, 6_761_664, 123_360, 993_048, 8_454, 132_612),
    "x": (33_325_760, 20_700_032, 296_448, 219_476, 20_736, 133_888, 6_761_664, 123_360, 993_048, 8_454, 132_612),
}
DECODER_SIDE = {"n": 1_228_471, "s": 4_449_975, "m": 5_764_396, "l": 8_393_238, "x": 8_689_686}
TOTAL = {"n": 3_782_693, "s": 10_321_877, "m": 19_590_064, "l": 31_289_848, "x": 62_715_480}
TRAINED = {"n": 3_782_563, "s": 10_321_619, "m": 19_589_806, "l": 31_289_590, "x": 62_715_222}
ONE_CLASS = {"n": 3_731_817, "s": 10_220_441, "m": 19_468_325, "l": 31_127_503, "x": 62_553_135}
NO_LABEL_TABLE = {"n": 3_772_325, "s": 10_301_141, "m": 19_569_328, "l": 31_269_112, "x": 62_694_744}
EVALUATION = {"n": 3_748_867, "s": 10_257_203, "m": 19_503_421, "l": 31_159_267, "x": 62_584_899}
PER_CLASS = {"n": 644, "s": 1_284, "m": 1_541, "l": 2_055, "x": 2_055}

# Backbone without scalar affines: stem and the four stages; number of scalar affines; batch-norm weights and biases.
BACKBONES = {
    "b0": ((6_464, 11_296, 91_776, 639_616, 1_101_184), 30, 12_272),
    "b2": ((14_320, 49_696, 309_920, 2_660_736, 2_991_872), 41, 26_696),
    "b4": ((25_248, 155_072, 840_704, 5_812_608, 6_719_744), 53, 45_696),
    "b5": ((25_792, 259_200, 3_038_592, 11_974_656, 18_027_520), 85, 93_920),
}
BACKBONE_TOTAL = {  # without and with scalar affines
    "b0": (1_850_336, 1_850_396), "b2": (6_026_544, 6_026_626), "b4": (13_553_376, 13_553_482),
    "b5": (33_325_760, 33_325_930),
}
WITH_AFFINE = {
    "b0": (6_474, 11_306, 91_786, 639_636, 1_101_194), "b2": (14_330, 49_708, 309_932, 2_660_772, 2_991_884),
}
# The blocks of every stage, without scalar affines.
BLOCKS = {
    "b0": ([11_296], [91_072], [277_440, 359_360], [1_095_552]),
    "b2": ([49_696], [308_864], [754_432, 951_040, 951_040], [2_983_424]),
    "b4": ([155_072], [839_296], [1_695_360, 2_055_808, 2_055_808], [6_708_480]),
    "b5": ([259_200], [1_248_256, 1_788_928], [2_079_232, *[2_472_448] * 4], [8_221_696, 9_794_560]),
}
STAGES = {  # c_in, c_mid, c_out, blocks, down-sampling, light, kernel, layers
    "b0": [(16, 16, 64, 1, False, False, 3, 3), (64, 32, 256, 1, True, False, 3, 3),
           (256, 64, 512, 2, True, True, 5, 3), (512, 128, 1024, 1, True, True, 5, 3)],
    "b2": [(32, 32, 96, 1, False, False, 3, 4), (96, 64, 384, 1, True, False, 3, 4),
           (384, 128, 768, 3, True, True, 5, 4), (768, 256, 1536, 1, True, True, 5, 4)],
    "b4": [(48, 48, 128, 1, False, False, 3, 6), (128, 96, 512, 1, True, False, 3, 6),
           (512, 192, 1024, 3, True, True, 5, 6), (1024, 384, 2048, 1, True, True, 5, 6)],
    "b5": [(64, 64, 128, 1, False, False, 3, 6), (128, 128, 512, 2, True, False, 3, 6),
           (512, 256, 1024, 5, True, True, 5, 6), (1024, 512, 2048, 2, True, True, 5, 6)],
}


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def meta(module_type, *args, **kwargs):
    """Module on the meta device: shapes without memory or initialisation."""
    with torch.device("meta"):
        return module_type(*args, **kwargs)


def meta_net(num_classes: int = 80, **params) -> DfineNet:
    return meta(DfineNet, num_classes, params)


def parts(net: DfineNet) -> tuple[int, ...]:
    decoder = net.decoder
    modules = (
        net.backbone, net.encoder, net.dec_proj, net.selection, net.label_table, decoder.pos_mlp, decoder.layers,
        decoder.cls_heads, decoder.dist_heads, decoder.quality_heads, decoder.box_head,
    )
    return tuple(count(module) for module in modules)


# --- building blocks --------------------------------------------------------------------------


def test_conv_bn_padding_and_groups():
    for kernel, padding in ((1, 0), (2, 0), (3, 1), (5, 2)):
        unit = ConvBN(8, 8, kernel)
        assert unit.conv.padding == (padding, padding) and unit.conv.bias is None
        assert count(unit) == kernel**2 * 64 + 16
    depthwise = ConvBN(8, 8, 5, 2, nn.SiLU, groups=8)
    assert count(depthwise) == 25 * 8 + 16 and isinstance(depthwise.act, nn.SiLU)
    assert [name for name, _ in depthwise.named_children()] == ["conv", "norm", "act"]
    assert depthwise(torch.zeros(2, 8, 6, 10)).shape == (2, 8, 3, 5)


def test_hg_unit():
    plain = HgUnit(4, 6, 3)
    assert [type(m) for m in plain] == [nn.Conv2d, nn.BatchNorm2d, nn.ReLU] and count(plain) == 9 * 24 + 12
    with_affine = HgUnit(4, 6, 3, affine=True)
    assert [type(m) for m in with_affine] == [nn.Conv2d, nn.BatchNorm2d, nn.ReLU, ScalarAffine]
    assert count(with_affine) == count(plain) + 2
    # A unit without activation never has a scalar affine.
    linear = HgUnit(4, 6, 1, relu=False, affine=True)
    assert [type(m) for m in linear] == [nn.Conv2d, nn.BatchNorm2d, nn.Identity] and count(linear) == 24 + 12
    assert count(HgUnit(6, 6, 5, groups=6)) == 25 * 6 + 12


@pytest.mark.parametrize("light", [False, True])
@pytest.mark.parametrize("residual", [False, True])
def test_hg_block_equals_its_step_by_step_definition(light, residual):
    torch.manual_seed(0)
    c_in = 12 if residual else 6
    block = HgBlock(c_in, 4, 12, 3, 5 if light else 3, light, residual, affine=True).eval()
    with torch.no_grad():
        for module in block.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.running_mean.normal_()
                module.running_var.uniform_(0.5, 2)
            if isinstance(module, ScalarAffine):
                module.weight.uniform_(0.5, 1.5)
                module.bias.normal_(std=0.2)
        x = torch.randn(2, c_in, 7, 9)
        outputs = [x]
        for layer in block.layers:
            if light:
                assert [type(m) for m in layer[0]] == [nn.Conv2d, nn.BatchNorm2d, nn.Identity]
                assert layer[0].conv.kernel_size == (1, 1) and layer[1].conv.groups == 4
                assert layer[1].conv.kernel_size == (5, 5) and isinstance(layer[1].affine, ScalarAffine)
                outputs.append(layer[1](layer[0](outputs[-1])))
            else:
                assert layer.conv.kernel_size == (3, 3) and layer.conv.groups == 1
                outputs.append(layer(outputs[-1]))
        assert [o.shape[1] for o in outputs] == [c_in, 4, 4, 4]
        joined = torch.cat(outputs, 1)  # the block input first
        assert block.squeeze.conv.weight.shape == (6, c_in + 12, 1, 1)
        assert block.expand.conv.weight.shape == (12, 6, 1, 1)
        y = block.expand(block.squeeze(joined))
        assert isinstance(block.squeeze.act, nn.ReLU) and isinstance(block.expand.act, nn.ReLU)
        expected = y + x if residual else y  # nothing follows the addition
        assert torch.equal(block(x), expected)
        if residual:
            assert (block(x) < 0).any()


@pytest.mark.parametrize("variant", list(HGNETS))
def test_backbone_stages(variant):
    backbone = meta(Backbone, variant, False)
    (mid, out), stages = HGNETS[variant]
    assert (mid, out) == {"b0": (16, 16), "b2": (24, 32), "b4": (32, 48), "b5": (32, 64)}[variant]
    stem = backbone.stem
    shapes = [tuple(u.conv.weight.shape) for u in (stem.conv1, stem.conv2a, stem.conv2b, stem.conv3, stem.conv4)]
    half = mid // 2
    assert shapes == [(mid, 3, 3, 3), (half, mid, 2, 2), (mid, half, 2, 2), (mid, 2 * mid, 3, 3), (out, mid, 1, 1)]
    assert [u.conv.stride[0] for u in stem.children()] == [2, 1, 1, 2, 1]
    assert backbone.channels == tuple(row[2] for row in STAGES[variant][1:])
    for stage, row, expected_blocks in zip(
        (backbone.stage1, backbone.stage2, backbone.stage3, backbone.stage4), STAGES[variant], BLOCKS[variant]
    ):
        c_in, c_mid, c_out, blocks, down, light, kernel, layers = row
        modules = list(stage)
        if down:  # depthwise, stride 2, no activation
            unit = modules.pop(0)
            assert isinstance(unit, HgUnit) and isinstance(unit.act, nn.Identity) and not hasattr(unit, "affine")
            assert unit.conv.weight.shape == (c_in, 1, 3, 3) and unit.conv.stride == (2, 2) and unit.conv.groups == c_in
            assert count(unit) == 11 * c_in
        assert len(modules) == blocks and all(isinstance(m, HgBlock) for m in modules)
        assert [count(m) for m in modules] == expected_blocks
        for index, block in enumerate(modules):
            assert block.residual == (index > 0) and len(block.layers) == layers
            first = block.layers[0][0] if light else block.layers[0]
            assert first.conv.in_channels == (c_in if index == 0 else c_out)
            depthwise = block.layers[-1][1] if light else block.layers[-1]
            assert depthwise.conv.kernel_size == (kernel, kernel) and depthwise.conv.out_channels == c_mid
            assert depthwise.conv.groups == (c_mid if light else 1)
            assert block.expand.conv.out_channels == c_out and block.squeeze.conv.out_channels == c_out // 2
            assert block.squeeze.conv.in_channels == first.conv.in_channels + layers * c_mid


@pytest.mark.parametrize("variant", list(HGNETS))
def test_backbone_parameters(variant):
    per_part, affines, norm_parameters = BACKBONES[variant]
    plain, with_affine = meta(Backbone, variant, False), meta(Backbone, variant, True)

    def split(backbone: Backbone) -> tuple[int, ...]:
        modules = (backbone.stem, backbone.stage1, backbone.stage2, backbone.stage3, backbone.stage4)
        return tuple(count(m) for m in modules)

    assert split(plain) == per_part
    assert (count(plain), count(with_affine)) == BACKBONE_TOTAL[variant]
    assert sum(isinstance(m, ScalarAffine) for m in with_affine.modules()) == affines
    assert count(with_affine) - count(plain) == 2 * affines
    assert not any(isinstance(m, ScalarAffine) for m in plain.modules())
    norms = [m for m in plain.modules() if isinstance(m, nn.BatchNorm2d)]
    assert sum(count(m) for m in norms) == norm_parameters
    assert count(with_affine.stem) == count(plain.stem) + 10
    if variant in WITH_AFFINE:
        assert split(with_affine) == WITH_AFFINE[variant]
    assert all(m.bias is None for m in plain.modules() if isinstance(m, nn.Conv2d))


def test_backbone_b0_in_detail():
    backbone = meta(Backbone, "b0", False)
    stem = backbone.stem
    assert [count(u) for u in stem.children()] == [464, 528, 544, 4_640, 288]
    convolutions = [m for m in backbone.modules() if isinstance(m, nn.Conv2d)]
    norms = [m for m in backbone.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(convolutions) == len(norms) == 42
    assert sum(m.weight.numel() for m in convolutions) == 1_838_064
    block = backbone.stage1[0]
    assert [count(layer) for layer in block.layers] == [2_336] * 3
    assert (count(block.squeeze), count(block.expand)) == (2_112, 2_176)
    assert count(backbone.stage2[0]) == 704 and count(backbone.stage3[0]) == 2_816
    assert count(backbone.stage4[0]) == 5_632
    block = backbone.stage2[1]
    assert [count(layer) for layer in block.layers] == [18_496, 9_280, 9_280]
    assert (count(block.squeeze), count(block.expand)) == (20_736, 33_280)
    def per_unit(block: HgBlock) -> list[list[int]]:
        return [[count(unit) for unit in layer] for layer in block.layers]

    first, second = backbone.stage3[1], backbone.stage3[2]
    assert per_unit(first) == [[16_512, 1_728], [4_224, 1_728], [4_224, 1_728]]
    assert (count(first.squeeze), count(first.expand)) == (115_200, 132_096)
    assert per_unit(second) == [[32_896, 1_728], [4_224, 1_728], [4_224, 1_728]]
    assert (count(second.squeeze), count(second.expand)) == (180_736, 132_096)
    block = backbone.stage4[1]
    assert per_unit(block) == [[65_792, 3_456], [16_640, 3_456], [16_640, 3_456]]
    assert (count(block.squeeze), count(block.expand)) == (459_776, 526_336)


@pytest.mark.parametrize(
    ("dim", "hidden", "depth", "expected"),
    [
        (128, 21, 2, (66_048, 14_448, 4_011, 9_954, 4_011, 38_400, 136_872)),
        (256, 64, 1, (263_168, 74_240, 36_992, 49_664, 36_992, 164_352, 625_408)),
        (256, 128, 2, (263_168, 394_752, 147_712, 361_984, 147_712, 197_120, 1_512_448)),
        (256, 128, 3, (263_168, 559_104, 147_712, 526_336, 147_712, 197_120, 1_841_152)),
        (384, 192, 3, (591_360, 1_256_448, 332_160, 1_182_720, 332_160, 443_136, 4_137_984)),
        (256, 256, 3, (263_168, 2_101_248, 590_336, 2_101_248, 590_336, 262_656, 5_908_992)),
        (128, 32, 1, (None, None, None, None, None, None, 157_056)),
        (64, 16, 1, (None, None, None, None, None, None, 39_616)),
    ],
)
def test_fusion_block_parameters(dim, hidden, depth, expected):
    fusion = meta(GelanFusion, dim, hidden, depth)
    modules = (fusion.entry, fusion.stage1[0], fusion.stage1[1], fusion.stage2[0], fusion.stage2[1], fusion.out, fusion)
    got = tuple(count(m) for m in modules)
    assert all(g == e for g, e in zip(got, expected) if e is not None)
    assert fusion.entry.conv.weight.shape == (2 * dim, 2 * dim, 1, 1)  # the width is not reduced
    assert fusion.out.conv.weight.shape == (dim, 2 * dim + 2 * hidden, 1, 1)
    for path, c_in in ((fusion.stage1[0], dim), (fusion.stage2[0], hidden)):
        assert isinstance(path, CspPath) and path.bypass.conv.weight.shape == (hidden, c_in, 1, 1)
        assert path.main[0].conv.weight.shape == (hidden, c_in, 1, 1)  # both 1x1 units exist also for equal widths
        assert len(path.main) == 1 + depth and all(isinstance(m, RepBlock) for m in path.main[1:])
    assert all(isinstance(m.act, nn.SiLU) for m in (fusion.entry, fusion.stage1[1], fusion.stage2[1], fusion.out))


def test_fusion_block_equals_its_step_by_step_definition():
    torch.manual_seed(0)
    fusion = GelanFusion(8, 6, 2).eval()
    with torch.no_grad():
        for module in fusion.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.running_mean.normal_()
                module.running_var.uniform_(0.5, 2)
        first, second = torch.randn(2, 8, 5, 7), torch.randn(2, 8, 5, 7)

        def path(module: CspPath, y: torch.Tensor) -> torch.Tensor:
            a = module.main[0](y)
            for block in module.main[1:]:
                a = torch.nn.functional.silu(block.conv3(a) + block.conv1(a))
            return a + module.bypass(y)

        t = fusion.entry(torch.cat([first, second], 1))
        p1, p2 = t[:, :8], t[:, 8:]
        s1 = fusion.stage1[1](path(fusion.stage1[0], p2))
        s2 = fusion.stage2[1](path(fusion.stage2[0], s1))
        expected = fusion.out(torch.cat([p1, p2, s1, s2], 1))
        torch.testing.assert_close(fusion(first, second), expected, atol=1e-6, rtol=0)
        assert not torch.equal(fusion(first, second), fusion(second, first))


@pytest.mark.parametrize("levels", [3, 2])
def test_encoder_equals_its_step_by_step_definition(levels):
    torch.manual_seed(0)
    channels = (12, 20, 28)[-levels:]
    encoder = HybridEncoder(channels, 16, 24, 4, 6, 1).eval()
    assert (len(encoder.proj), len(encoder.lateral), len(encoder.down)) == (levels, levels - 1, levels - 1)
    assert len(encoder.top_down) == len(encoder.bottom_up) == levels - 1
    for unit in (*encoder.proj, *encoder.lateral):  # no activation
        assert isinstance(unit.act, nn.Identity) and unit.conv.kernel_size == (1, 1)
    for down in encoder.down:
        assert isinstance(down[0].act, nn.Identity) and isinstance(down[1].act, nn.Identity)
        assert down[0].conv.kernel_size == (1, 1) and down[1].conv.groups == 16 and down[1].conv.stride == (2, 2)
    with torch.no_grad():
        for module in encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.running_mean.normal_()
                module.running_var.uniform_(0.5, 2)
        sizes = [(8, 12), (4, 6), (2, 3)][-levels:]
        features = tuple(torch.randn(2, c, *size) for c, size in zip(channels, sizes))
        outputs = encoder(features, sizes[-1])
        assert [tuple(o.shape) for o in outputs] == [(2, 16, *size) for size in sizes]

        def up(x):
            return x.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)

        if levels == 3:
            p3, p4, p5 = (proj(x) for proj, x in zip(encoder.proj, features))
            l5 = encoder.lateral[0](encoder.aifi(p5, sizes[-1]))
            l4 = encoder.lateral[1](encoder.top_down[0](up(l5), p4))
            o3 = encoder.top_down[1](up(l4), p3)
            o4 = encoder.bottom_up[0](encoder.down[0](o3), l4)
            o5 = encoder.bottom_up[1](encoder.down[1](o4), l5)
            expected = [o3, o4, o5]
        else:
            p4, p5 = (proj(x) for proj, x in zip(encoder.proj, features))
            l5 = encoder.lateral[0](encoder.aifi(p5, sizes[-1]))
            o4 = encoder.top_down[0](up(l5), p4)
            o5 = encoder.bottom_up[0](encoder.down[0](o4), l5)
            expected = [o4, o5]
        for got, wanted in zip(outputs, expected, strict=True):
            torch.testing.assert_close(got, wanted, atol=1e-6, rtol=0)


# --- counts -----------------------------------------------------------------------------------


@pytest.mark.parametrize("size", list(SIZES))
def test_parameters_per_part(size):
    net = meta_net(**SIZES[size])
    assert parts(net) == PARTS[size]
    assert sum(PARTS[size][2:]) == DECODER_SIDE[size]  # with the projections to the decoder width
    assert count(net) == sum(PARTS[size]) + 2 == TOTAL[size]
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == TOTAL[size] - 2
    dim = net.label_table.embedding_dim
    assert TOTAL[size] - dim - 2 == TRAINED[size]  # without the zero row of the label table and the two constants
    assert count(net) - count(net.label_table) == NO_LABEL_TABLE[size]
    decoder = net.decoder
    unused = count(net.label_table) + count(decoder.cls_heads[:-1]) + count(decoder.quality_heads[:-1])
    assert count(net) - unused == EVALUATION[size]
    assert count(meta_net(1, **SIZES[size])) == ONE_CLASS[size]
    assert TOTAL[size] - ONE_CLASS[size] == 79 * PER_CLASS[size]
    assert count(meta_net(81, **SIZES[size])) - TOTAL[size] == PER_CLASS[size]


@pytest.mark.parametrize(
    ("size", "widths", "expected"),
    [
        ("n", (512, 1024), (197_120, 198_272, 16_640, 18_048, 273_744, 703_824)),
        ("s", (256, 512, 1024), (460_288, 789_760, 132_096, 137_728, 2_501_632, 4_021_504)),
        ("m", (384, 768, 1536), (689_664, 789_760, 132_096, 137_728, 6_049_792, 7_799_040)),
        ("l", (512, 1024, 2048), (919_040, 789_760, 132_096, 137_728, 7_364_608, 9_343_232)),
        ("x", (512, 1024, 2048), (1_378_560, 2_168_192, 296_448, 304_896, 16_551_936, 20_700_032)),
    ],
)
def test_encoder_parameters(size, widths, expected):
    net = meta_net(**SIZES[size])
    encoder = net.encoder
    assert tuple(p.conv.in_channels for p in encoder.proj) == widths == net.backbone.channels[-len(widths):]
    fusion = count(encoder.top_down) + count(encoder.bottom_up)
    single = tuple(count(m) for m in (encoder.proj, encoder.aifi, encoder.lateral, encoder.down))
    got = (*single, fusion, count(encoder))
    assert got == expected
    assert len(encoder.top_down) + len(encoder.bottom_up) == 2 * (len(widths) - 1)


def test_parameters_of_the_parts_of_size_s():
    net = meta_net()
    encoder, decoder = net.encoder, net.decoder
    assert [count(p) for p in encoder.proj] == [66_048, 131_584, 262_656]
    assert [count(m) for m in encoder.lateral] == [66_048] * 2 and [count(m) for m in encoder.down] == [68_864] * 2
    assert [count(m) for m in (*encoder.top_down, *encoder.bottom_up)] == [625_408] * 4
    layer = decoder.layers[0]
    got = [count(m) for m in (layer.self_attention, layer.cross_attention, layer.gate, layer.ffn)]
    assert got == [263_168, 74_016, 262_656, 525_568]
    assert sum(count(m) for m in (layer.norm1, layer.norm2, layer.norm3)) == 1_536 and count(layer) == 1_126_944
    assert [count(m) for m in decoder.cls_heads] == [20_560] * 3
    assert [count(m) for m in decoder.dist_heads] == [165_508] * 3
    assert [count(m) for m in decoder.quality_heads] == [1_409] * 3
    assert decoder.dist_heads[0][4].weight.shape == (132, 256) and layer.gate.linear.weight.shape == (512, 512)
    attention = layer.cross_attention
    assert attention.offsets.weight.shape == (192, 256) and attention.weights.weight.shape == (96, 256)
    names = ["offsets.weight", "offsets.bias", "weights.weight", "weights.bias"]
    assert [name for name, _ in attention.named_parameters()] == names
    assert net.label_table.weight.shape == (81, 256) and len(net.dec_proj) == 0
    assert sum(isinstance(m, ScalarAffine) for m in net.modules()) == 30
    assert count(dist_mlp(256, 32)) == 165_508 and count(dist_mlp(128, 32)) == 50_052


def test_parameters_of_the_parts_of_size_n_and_x():
    net = meta_net(**SIZE_N)
    layer = net.decoder.layers[0]
    got = [count(m) for m in (layer.self_attention, layer.cross_attention, layer.gate, layer.ffn)]
    assert got == [66_048, 37_152, 65_792, 131_712] and count(layer) == 301_472
    assert [count(m) for m in (net.decoder.cls_heads[0], net.decoder.dist_heads[0], net.decoder.quality_heads[0])] == [
        10_320, 50_052, 1_409]
    assert net.label_table.weight.shape == (81, 128) and layer.cross_attention.points == (6, 6)
    encoder = net.encoder
    assert len(encoder.lateral) == len(encoder.down) == len(encoder.top_down) == len(encoder.bottom_up) == 1
    assert count(net.encoder.top_down[0]) == 136_872

    net = meta_net(**SIZE_X)
    assert [count(p) for p in net.dec_proj] == [98_816] * 3
    assert all(p.conv.weight.shape == (256, 384, 1, 1) and isinstance(p.act, nn.Identity) for p in net.dec_proj)
    assert count(net.decoder.layers[0]) == 1_126_944 and net.selection.project.in_features == 256
    assert net.encoder.aifi.ffn[0].out_features == 2048 and net.decoder.layers[0].ffn[0].out_features == 1024
    assert (net.fdr_a.shape, net.fdr_scale.shape) == ((1,), (1,))


def test_parameters_of_the_smoke_model():
    net = meta_net(**SMOKE)
    assert count(net) == 4_204_885 == 1_850_396 + 1_126_016 + 1_228_471 + 2 and count(meta_net(1, **SMOKE)) == 4_154_009
    encoder, decoder = net.encoder, net.decoder
    got = (count(encoder.proj), count(encoder.aifi), count(encoder.lateral), count(encoder.down), count(encoder))
    assert got == (230_144, 198_272, 33_280, 36_096, 1_126_016)
    assert [count(m) for m in (*encoder.top_down, *encoder.bottom_up)] == [157_056] * 4
    layer = decoder.layers[0]
    got = [count(m) for m in (layer.self_attention, layer.cross_attention, layer.gate, layer.ffn)]
    assert got == [66_048, 37_152, 65_792, 131_712] and count(layer) == 301_472
    assert sum(count(m) for m in (layer.norm1, layer.norm2, layer.norm3)) == 768
    got = parts(net)[3:]
    assert got == (60_628, 10_368, 34_176, 3 * 301_472, 30_960, 150_156, 4_227, 33_540) and sum(got) == 1_228_471


@pytest.mark.parametrize("levels", [3, 2])
def test_parameters_of_the_unit_test_model(levels):
    net = meta_net(3, **UNIT, **({} if levels == 3 else TWO_LEVELS))
    encoder, decoder = net.encoder, net.decoder
    assert count(net) == (2_349_977 if levels == 3 else 2_245_081)
    assert count(net.backbone) == 1_850_396 and count(encoder) == (325_312 if levels == 3 else 220_416)
    got = (count(encoder.proj), count(encoder.aifi), count(encoder.lateral), count(encoder.down))
    assert got == ((115_072, 33_472, 8_448, 9_856) if levels == 3 else (98_560, 33_472, 4_224, 4_928))
    fusion = [count(m) for m in (*encoder.top_down, *encoder.bottom_up)]
    assert fusion == [39_616] * (4 if levels == 3 else 2)
    assert sum(parts(net)[3:]) == 174_267
    assert [count(m) for m in decoder.layers] == [59_472] * 2 and [count(m) for m in decoder.dist_heads] == [10_660] * 2
    assert [count(m) for m in decoder.cls_heads] == [195] * 2
    assert [count(m) for m in decoder.quality_heads] == [1_409] * 2
    assert (count(decoder.box_head), count(net.selection), count(net.label_table), count(decoder.pos_mlp)) == (
        8_580, 13_063, 256, 8_896)
    assert net.label_table.weight.shape == (4, 64)


# --- shapes -----------------------------------------------------------------------------------


def record_shapes(net: DfineNet) -> dict[str, tuple]:
    shapes: dict[str, tuple] = {}
    backbone = net.backbone
    named = {"stem": backbone.stem, "stage1": backbone.stage1, "stage2": backbone.stage2, "stage3": backbone.stage3,
             "stage4": backbone.stage4, "aifi": net.encoder.aifi}
    for name, module in named.items():
        module.register_forward_hook(lambda m, args, out, name=name: shapes.update({name: tuple(out.shape[1:])}))
    net.encoder.register_forward_hook(lambda m, args, out: shapes.update(encoder=[tuple(o.shape[1:]) for o in out]))
    net.decoder.register_forward_hook(lambda m, args, out: shapes.update(
        memory=tuple(args[2].shape), queries=args[0].shape[1], mask=None if args[5] is None else tuple(args[5].shape)))
    return shapes


def test_shapes_of_size_s_at_full_size():
    torch.manual_seed(0)
    net = DfineNet(80).train()
    shapes = record_shapes(net)
    boxes = torch.tensor([[40.0 * k, 30.0 * k, 40.0 * k + 100, 30.0 * k + 150] for k in range(7)])
    targets = [
        {"boxes": boxes[:3], "labels": torch.tensor([0, 5, 79])},
        {"boxes": boxes, "labels": torch.arange(7)},
    ]
    with torch.no_grad():
        raw = net(torch.randn(2, 3, 640, 640), targets)
    assert {k: shapes[k] for k in ("stem", "stage1", "stage2", "stage3", "stage4")} == {
        "stem": (16, 160, 160), "stage1": (64, 160, 160), "stage2": (256, 80, 80), "stage3": (512, 40, 40),
        "stage4": (1024, 20, 20),
    }
    assert shapes["aifi"] == (256, 20, 20) and shapes["encoder"] == [(256, 80, 80), (256, 40, 40), (256, 20, 20)]
    # Seven objects at most: 100 // 7 = 14 groups of 14 slots.
    assert shapes["memory"] == (2, 8400, 256) and shapes["queries"] == 496 and shapes["mask"] == (1, 496, 496)
    train = raw["train"]
    assert {k: tuple(v.shape) for k, v in train.items()} == {
        "size": (2,), "dec_logits": (3, 2, 496, 80), "dec_boxes": (3, 2, 496, 4), "enc_logits": (2, 300, 80),
        "enc_boxes": (2, 300, 4), "pre_logits": (2, 496, 80), "pre_boxes": (2, 496, 4),
        "dist_logits": (3, 2, 496, 4, 33), "dn_groups": (),
    }
    assert train["dn_groups"].item() == 14 and train["size"].tolist() == [640, 640]
    assert raw["logits"].shape == (2, 300, 80) and raw["boxes"].shape == (2, 300, 4)
    assert all(v.isfinite().all() for v in train.values())
    # The padding slots of the first image have a zero content, hence the reference of an all-zero box.
    padding = (train["pre_boxes"][0, :196] - 1e-5).abs().amax(-1) < 1e-6
    assert int(padding.sum()) == 112 and not ((train["pre_boxes"][1, :196] - 1e-5).abs().amax(-1) < 1e-6).any()
    net.eval()
    with torch.no_grad():
        raw = net(torch.randn(1, 3, 640, 640))
    assert {k: tuple(v.shape) for k, v in raw.items()} == {"logits": (1, 300, 80), "boxes": (1, 300, 4)}
    assert shapes["queries"] == 300 and shapes["mask"] is None


def test_shapes_of_size_n_at_full_size():
    torch.manual_seed(0)
    net = DfineNet(80, SIZE_N).eval()
    shapes = record_shapes(net)
    with torch.no_grad():
        raw = net(torch.randn(1, 3, 640, 640))
    assert shapes["stage2"] == (256, 80, 80)  # still computed: the next stage needs it
    assert (shapes["stage3"], shapes["stage4"]) == ((512, 40, 40), (1024, 20, 20))
    assert shapes["aifi"] == (128, 20, 20) and shapes["encoder"] == [(128, 40, 40), (128, 20, 20)]
    assert shapes["memory"] == (1, 2000, 128) and shapes["queries"] == 300
    assert raw["logits"].shape == (1, 300, 80) and raw["boxes"].shape == (1, 300, 4)
    net.train()
    with torch.no_grad():
        train = net(torch.randn(2, 3, 64, 64), None)["train"]
    assert train["dist_logits"].shape == (3, 2, 20, 4, 33) and train["dec_logits"].shape == (3, 2, 20, 80)


@pytest.mark.parametrize("size", ["m", "l", "x"])
def test_shapes_of_the_larger_sizes(size):
    torch.manual_seed(0)
    net = DfineNet(80, {**SIZES[size], "num_queries": 50}).train()
    shapes = record_shapes(net)
    widths = {"m": (384, 768, 1536), "l": (512, 1024, 2048), "x": (512, 1024, 2048)}[size]
    encoder_dim, layers = (384, 6) if size == "x" else (256, 4 if size == "m" else 6)
    target = {"boxes": torch.tensor([[8.0, 8, 40, 56]]), "labels": torch.tensor([3])}
    with torch.no_grad():
        train = net(torch.randn(2, 3, 64, 64), [target, target])["train"]
    assert (shapes["stage2"], shapes["stage3"], shapes["stage4"]) == tuple(
        (w, 64 // s, 64 // s) for w, s in zip(widths, (8, 16, 32)))
    assert shapes["encoder"] == [(encoder_dim, 8, 8), (encoder_dim, 4, 4), (encoder_dim, 2, 2)]
    assert shapes["memory"] == (2, 84, 256) and shapes["queries"] == 250
    assert train["dist_logits"].shape == (layers, 2, 250, 4, 33) and train["dec_logits"].shape == (layers, 2, 250, 80)
    assert all(v.isfinite().all() for v in train.values())
