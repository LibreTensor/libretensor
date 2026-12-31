"""RTMDet network."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from libretensor.models.rtmdet.network import (
    NETWORK_DEFAULTS,
    ChannelGate,
    LkBlock,
    RtmdetNet,
)

TINY = {"depth_factor": 1 / 6, "width_factor": 0.375}
SMOKE = {"depth_factor": 1 / 6, "width_factor": 0.25}
NARROW = {"depth_factor": 1 / 3, "width_factor": 0.25}  # 1, 2, 2 and 1 blocks: tells the stages apart


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def meta_net(num_classes: int, depth: float, width: float) -> RtmdetNet:
    """Network on the meta device: shapes without memory or initialisation."""
    with torch.device("meta"):
        return RtmdetNet(num_classes, depth, width)


@pytest.fixture()
def smoke_net() -> RtmdetNet:
    torch.manual_seed(0)
    return RtmdetNet(80, **SMOKE)


@pytest.fixture()
def narrow_net() -> RtmdetNet:
    torch.manual_seed(0)
    return RtmdetNet(5, **NARROW)


def test_network_defaults():
    assert NETWORK_DEFAULTS == TINY


# The paper reports 8.54 M (S) and 50.92 M (L) parameters without channel attention, 8.89 M and 52.32 M with it.
VARIANTS = [
    # depth, width, parameters, parameters without gates, conv MACs at 640x640 in G
    (1 / 6, 0.25, 2_190_180, None, None),
    (1 / 6, 0.375, 4_896_168, 4_699_608, 8.036),
    (1 / 3, 0.50, 8_886_924, 8_537_804, 14.761),
    (2 / 3, 0.75, 24_709_188, None, 39.066),
    (1.0, 1.00, 52_315_804, 50_921_244, 79.899),
    (4 / 3, 1.25, 94_855_572, None, 141.190),
]


@pytest.mark.parametrize(("depth", "width", "total", "without_gates", "giga_macs"), VARIANTS)
def test_totals_of_all_variants(depth, width, total, without_gates, giga_macs):
    net = meta_net(80, depth, width)
    assert count(net) == total
    if without_gates is not None:
        gates = [m for m in net.modules() if isinstance(m, ChannelGate)]
        assert total - sum(map(count, gates)) == without_gates
    if giga_macs is not None:
        macs = []
        for module in net.modules():
            if isinstance(module, nn.Conv2d):
                module.register_forward_hook(
                    lambda module, _inputs, out: macs.append(module.weight.numel() * out.shape[2] * out.shape[3])
                )
        net(torch.zeros(1, 3, 640, 640, device="meta"))
        assert round(sum(macs) / 1e9, 3) == giga_macs


def test_total_with_one_class():
    assert count(meta_net(1, 1 / 6, 0.375)) == 4_873_179
    assert count(meta_net(1, 1 / 6, 0.25)) == 2_174_775


def test_large_variant_matches_the_ablations_of_the_paper():
    """Channel attention adds 1.38 M parameters; a head without any sharing gives 57.03 M in total."""
    large = meta_net(80, 1.0, 1.0)
    assert sum(count(m) for m in large.modules() if isinstance(m, ChannelGate)) == 1_394_560
    blocks = {name: m for name, m in large.named_modules() if isinstance(m, LkBlock)}
    widths = {part: sum(m.depthwise.conv.out_channels for n, m in blocks.items() if n.startswith(part))
              for part in ("backbone.", "neck.")}
    assert widths == {"backbone.": 4_032, "neck.": 3_456}
    shared = count(large.head.cls_convs) + count(large.head.reg_convs)
    assert 52_315_804 + 2 * shared == 57_034_396


TINY_LAYERS = {
    # name: (output shape at 640x640, parameters)
    "backbone.stem.0": ((12, 320, 320), 348),
    "backbone.stem.1": ((12, 320, 320), 1_320),
    "backbone.stem.2": ((24, 320, 320), 2_640),
    "backbone.stage2.down": ((48, 160, 160), 10_464),
    "backbone.stage2.csp": ((48, 160, 160), 13_656),
    "backbone.stage3.down": ((96, 80, 80), 41_664),
    "backbone.stage3.csp": ((96, 80, 80), 52_656),
    "backbone.stage4.down": ((192, 40, 40), 166_272),
    "backbone.stage4.csp": ((192, 40, 40), 206_688),
    "backbone.stage5.down": ((384, 20, 20), 664_320),
    "backbone.stage5.spp": ((384, 20, 20), 369_792),
    "backbone.stage5.csp": ((384, 20, 20), 818_880),
    "neck.lat5": ((192, 20, 20), 74_112),
    "neck.td4": ((192, 40, 40), 206_496),
    "neck.lat4": ((96, 40, 40), 18_624),
    "neck.td3": ((96, 80, 80), 52_560),
    "neck.down3": ((96, 40, 40), 83_136),
    "neck.bu4": ((192, 40, 40), 169_632),
    "neck.down4": ((192, 20, 20), 332_160),
    "neck.bu5": ((384, 20, 20), 671_040),
    "neck.out3": ((96, 80, 80), 83_136),
    "neck.out4": ((96, 40, 40), 166_080),
    "neck.out5": ((96, 20, 20), 331_968),
}


def test_tiny_layer_table():
    """Order of execution, output shape and parameter count of every layer."""
    tiny = meta_net(80, 1 / 6, 0.375)
    executed = []
    for name in TINY_LAYERS:
        tiny.get_submodule(name).register_forward_hook(
            lambda module, _inputs, out, name=name: executed.append((name, tuple(out.shape[1:]), count(module)))
        )
    tiny(torch.zeros(1, 3, 640, 640, device="meta"))
    expected = [(name, shape, params) for name, (shape, params) in TINY_LAYERS.items()]
    assert executed[:12] == expected[:12]
    assert sorted(executed) == sorted(expected)
    assert [count(m) for m in (tiny.backbone, tiny.neck, tiny.head)] == [2_348_700, 2_188_944, 358_524]
    levels = tiny.head.levels
    assert count(tiny.head.cls_convs) + count(tiny.head.reg_convs) == 331_776
    assert sum(count(m) for level in levels for m in (level.cls_norms, level.reg_norms)) == 2_304
    assert sum(count(level.cls_pred) for level in levels) == 23_280
    assert sum(count(level.reg_pred) for level in levels) == 1_164


@pytest.mark.parametrize(
    ("variant", "size", "grids"),
    [
        (TINY, (640, 640), [(80, 80), (40, 40), (20, 20)]),
        (TINY, (480, 640), [(60, 80), (30, 40), (15, 20)]),
        (TINY, (320, 320), [(40, 40), (20, 20), (10, 10)]),
        (SMOKE, (320, 320), [(40, 40), (20, 20), (10, 10)]),
        (SMOKE, (32, 64), [(4, 8), (2, 4), (1, 2)]),
    ],
)
def test_output_shapes_and_finiteness(variant, size, grids):
    torch.manual_seed(0)
    net = RtmdetNet(80, **variant).eval()
    with torch.no_grad():
        raw = net(torch.randn(1, 3, *size))
    assert isinstance(raw, tuple)
    assert [tuple(out.shape) for out in raw] == [(1, 84, h, w) for h, w in grids]
    assert all(torch.isfinite(out).all() for out in raw)


def test_same_structure_in_train_and_eval(smoke_net):
    images = torch.randn(2, 3, 64, 96)
    train_raw = smoke_net.train()(images)
    eval_raw = smoke_net.eval()(images)
    assert type(train_raw) is type(eval_raw) is tuple
    assert [(o.shape, o.dtype) for o in train_raw] == [(o.shape, o.dtype) for o in eval_raw]
    assert all(torch.isfinite(o).all() for o in (*train_raw, *eval_raw))


def test_gradient_reaches_every_parameter(smoke_net):
    raw = smoke_net.train()(torch.randn(2, 3, 64, 64))
    sum(out.square().mean() for out in raw).backward()
    assert smoke_net.backbone.stem[0].conv.weight.grad.abs().sum() > 0
    for name, parameter in smoke_net.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_channel_order_is_box_then_classes(smoke_net):
    """With zero prediction weights every output channel equals the bias of its layer."""
    with torch.no_grad():
        for index, level in enumerate(smoke_net.head.levels):
            nn.init.zeros_(level.reg_pred.weight)
            nn.init.zeros_(level.cls_pred.weight)
            level.reg_pred.bias.copy_(1000.0 * index + torch.arange(4.0))
            level.cls_pred.bias.copy_(1000.0 * index + torch.arange(100.0, 180.0))
        for index, out in enumerate(smoke_net.eval()(torch.randn(1, 3, 64, 64))):
            expected = 1000.0 * index + torch.cat([torch.arange(4.0), torch.arange(100.0, 180.0)])
            assert torch.equal(out, expected.view(1, -1, 1, 1).expand_as(out))


def test_invalid_images_raise(smoke_net):
    for shape, message in (((3, 64, 64), r"\[B, 3, H, W\]"), ((1, 3, 64, 48), "multiples of 32")):
        with pytest.raises(ValueError, match=message):
            smoke_net(torch.zeros(shape))


@pytest.mark.parametrize(
    ("arguments", "key"),
    [
        ((0, 1 / 6, 0.25), "num_classes"),
        ((2.0, 1 / 6, 0.25), "num_classes"),
        ((True, 1 / 6, 0.25), "num_classes"),
        ((80, 0.0, 0.25), "depth_factor"),
        ((80, "0.5", 0.25), "depth_factor"),
        ((80, 1 / 6, -1.0), "width_factor"),
        ((80, 1 / 6, math.nan), "width_factor"),
    ],
)
def test_invalid_arguments_raise(arguments, key):
    with pytest.raises(ValueError, match=f"^{key} must be"):
        RtmdetNet(*arguments)


def test_block_convolutions(narrow_net):
    """3x3 plain, 5x5 depth-wise, 1x1, all at the hidden width and size-preserving."""
    blocks = [m for m in narrow_net.modules() if isinstance(m, LkBlock)]
    assert len(blocks) == (1 + 2 + 2 + 1) + 4
    for block in blocks:
        order = []
        handles = [
            m.register_forward_hook(lambda module, _inputs, _out: order.append(module))
            for m in block.modules() if isinstance(m, nn.Conv2d)
        ]
        h = block.conv.conv.in_channels
        out = block(torch.randn(2, h, 7, 7))
        for handle in handles:
            handle.remove()
        assert out.shape == (2, h, 7, 7)
        assert [(c.kernel_size, c.padding, c.groups) for c in order] == [
            ((3, 3), (1, 1), 1), ((5, 5), (2, 2), h), ((1, 1), (0, 0), 1),
        ]
        assert all(c.in_channels == c.out_channels == h for c in order)
    depthwise = [m for m in narrow_net.modules() if isinstance(m, nn.Conv2d) and m.groups > 1]
    assert len(depthwise) == len(blocks)


def test_shortcuts_in_the_backbone_only(narrow_net):
    has_shortcut = {}
    for name, block in narrow_net.named_modules():
        if not isinstance(block, LkBlock):
            continue
        # With a zero last convolution the residual path is silu(BN(0)) = 0: what remains is the shortcut.
        nn.init.zeros_(block.pointwise.conv.weight)
        x = torch.randn(1, block.conv.conv.in_channels, 4, 4)
        with torch.no_grad():
            y = block.eval()(x)
        assert torch.equal(y, x) or torch.equal(y, torch.zeros_like(x)), name
        has_shortcut[name] = torch.equal(y, x)
    assert sum(has_shortcut.values()) == 1 + 2 + 2 + 1
    assert len(has_shortcut) == 6 + 4
    for name, value in has_shortcut.items():
        assert value is name.startswith("backbone."), name


def test_gates_sit_between_concatenation_and_fusion_of_backbone_stages(smoke_net):
    """Four gates, each on [main, bypass] before the 1x1 fusion."""
    gates = {name for name, m in smoke_net.named_modules() if isinstance(m, ChannelGate)}
    assert gates == {f"backbone.stage{i}.csp.gate" for i in (2, 3, 4, 5)}
    for name in gates:
        stage = smoke_net.get_submodule(name.removesuffix(".gate"))
        seen = {}
        for part in ("blocks", "bypass", "gate", "fuse"):
            stage.get_submodule(part).register_forward_hook(
                lambda _module, inputs, out, part=part: seen.update({part: (inputs[0], out)})
            )
        with torch.no_grad():
            out = stage(torch.randn(2, stage.main_entry.conv.in_channels, 6, 6))
        assert torch.equal(seen["gate"][0], torch.cat([seen["blocks"][1], seen["bypass"][1]], 1))
        assert torch.equal(seen["fuse"][0], seen["gate"][1])
        assert not torch.equal(seen["gate"][0], seen["gate"][1])
        assert torch.equal(out, seen["fuse"][1])


def test_channel_gate_values():
    """g = sigmoid(W mean(x) + b) with a W that mixes the channels."""
    gate = ChannelGate(2)
    assert count(gate) == 2 * 2 + 2
    with torch.no_grad():
        gate.conv.weight.copy_(torch.tensor([[0.0, 1.0], [2.0, 0.0]]).view(2, 2, 1, 1))
        gate.conv.bias.copy_(torch.tensor([0.0, 1.0]))
        x = torch.tensor([[[[0.0, 2.0]], [[1.0, 5.0]]]])  # channel means 1 and 3
        out = gate(x)
    g0, g1 = 1 / (1 + math.exp(-3.0)), 1 / (1 + math.exp(-3.0))  # 0 + 1*3 and 1 + 2*1
    torch.testing.assert_close(out, torch.tensor([[[[0.0, 2 * g0]], [[g1, 5 * g1]]]]))


def test_head_shares_convolutions_but_not_norms_or_predictions(smoke_net):
    head, hc = smoke_net.head, 64
    calls = []
    for module in head.modules():
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d)):
            module.register_forward_hook(lambda module, _inputs, _out: calls.append(module))
    smoke_net(torch.randn(2, 3, 64, 64))
    used = {id(m): m for m in calls}.values()
    times = {id(m): sum(c is m for c in calls) for m in used}
    shared = [m for m in used if times[id(m)] == 3]
    separate = [m for m in used if times[id(m)] == 1]
    assert len(shared) + len(separate) == len(used)
    assert [tuple(m.weight.shape) for m in shared] == [(hc, hc, 3, 3)] * 4
    assert sum(isinstance(m, nn.BatchNorm2d) for m in separate) == 12
    assert sorted(tuple(m.weight.shape) for m in separate if isinstance(m, nn.Conv2d)) == (
        [(4, hc, 1, 1)] * 3 + [(80, hc, 1, 1)] * 3
    )
    # Different modules must also hold different tensors, each registered and saved once.
    weights = [m.weight for m in used]
    assert len({id(w) for w in weights}) == len({w.data_ptr() for w in weights}) == 4 + 12 + 6
    assert len(list(head.parameters())) == len(list(head.named_parameters(remove_duplicate=False)))
    saved = [t for t in head.state_dict().values() if tuple(t.shape) == (hc, hc, 3, 3)]
    assert len(saved) == 4


@pytest.mark.parametrize("level", [0, 1, 2])
@pytest.mark.parametrize("branch", ["reg", "cls"])
def test_head_output_depends_on_its_own_branch_and_level_only(smoke_net, branch, level):
    out = smoke_net(torch.randn(2, 3, 64, 64))[level]
    channels = {"reg": slice(0, 4), "cls": slice(4, None)}[branch]
    out[:, channels].square().sum().backward()
    reached = {
        name for name, p in smoke_net.head.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0
    }
    expected = {f"{branch}_convs.{i}.weight" for i in (0, 1)}
    for kind in ("weight", "bias"):
        expected |= {f"levels.{level}.{branch}_norms.{i}.{kind}" for i in (0, 1)}
        expected.add(f"levels.{level}.{branch}_pred.{kind}")
    assert reached == expected


def reference_forward(net: RtmdetNet, images: torch.Tensor) -> list[torch.Tensor]:
    """The network written out as plain functions; only the weights come from ``net`` (eval mode)."""
    state = net.state_dict()

    def norm_act(name, x):
        mean, var, gain, bias = (
            state[f"{name}.{key}"].view(1, -1, 1, 1) for key in ("running_mean", "running_var", "weight", "bias")
        )
        x = (x - mean) / (var + 1e-3).sqrt() * gain + bias
        return x * x.sigmoid()

    def conv(name, x, k, stride=1, groups=1):
        x = F.conv2d(x, state[f"{name}.conv.weight"], stride=stride, padding=(k - 1) // 2, groups=groups)
        return norm_act(f"{name}.norm", x)

    def csp(name, x, repeats, shortcut, gate):
        a = conv(f"{name}.main_entry", x, 1)
        for n in range(repeats):
            block = f"{name}.blocks.{n}"
            y = conv(f"{block}.conv", a, 3)
            y = conv(f"{block}.depthwise", y, 5, groups=y.shape[1])
            y = conv(f"{block}.pointwise", y, 1)
            a = a + y if shortcut else y
        y = torch.cat([a, conv(f"{name}.bypass", x, 1)], 1)
        if gate:
            z = y.flatten(2).sum(2) / (y.shape[2] * y.shape[3])
            g = (z @ state[f"{name}.gate.conv.weight"].flatten(1).T + state[f"{name}.gate.conv.bias"]).sigmoid()
            y = y * g[:, :, None, None]
        return conv(f"{name}.fuse", y, 1)

    def upsample(x):
        return x.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)

    x = conv("backbone.stem.0", images, 3, 2)
    x = conv("backbone.stem.1", x, 3)
    x = conv("backbone.stem.2", x, 3)
    x = csp("backbone.stage2.csp", conv("backbone.stage2.down", x, 3, 2), 1, True, True)
    f3 = csp("backbone.stage3.csp", conv("backbone.stage3.down", x, 3, 2), 2, True, True)
    f4 = csp("backbone.stage4.csp", conv("backbone.stage4.down", f3, 3, 2), 2, True, True)
    z = conv("backbone.stage5.spp.reduce", conv("backbone.stage5.down", f4, 3, 2), 1)
    pools = [F.max_pool2d(z, k, 1, p) for k, p in ((5, 2), (9, 4), (13, 6))]
    f5 = csp("backbone.stage5.csp", conv("backbone.stage5.spp.expand", torch.cat([z, *pools], 1), 1), 1, True, True)

    l5 = conv("neck.lat5", f5, 1)
    l4 = conv("neck.lat4", csp("neck.td4", torch.cat([upsample(l5), f4], 1), 1, False, False), 1)
    n3 = csp("neck.td3", torch.cat([upsample(l4), f3], 1), 1, False, False)
    n4 = csp("neck.bu4", torch.cat([conv("neck.down3", n3, 3, 2), l4], 1), 1, False, False)
    n5 = csp("neck.bu5", torch.cat([conv("neck.down4", n4, 3, 2), l5], 1), 1, False, False)
    pyramid = [conv("neck.out3", n3, 3), conv("neck.out4", n4, 3), conv("neck.out5", n5, 3)]

    raw = []
    for level, p in enumerate(pyramid):
        own = f"head.levels.{level}"
        parts = []
        for branch in ("reg", "cls"):
            x = p
            for i in (0, 1):
                x = F.conv2d(x, state[f"head.{branch}_convs.{i}.weight"], padding=1)
                x = norm_act(f"{own}.{branch}_norms.{i}", x)
            parts.append(F.conv2d(x, state[f"{own}.{branch}_pred.weight"], state[f"{own}.{branch}_pred.bias"]))
        raw.append(torch.cat(parts, 1))
    return raw


def test_forward_equals_the_functional_reference(narrow_net):
    """Covers wiring, concatenation order, activation and upsampling."""
    narrow_net.double()  # rounding differences would otherwise need a loose tolerance
    images = torch.randn(2, 3, 64, 96, dtype=torch.float64)
    for module in narrow_net.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.momentum = 1.0  # one pass sets the running statistics, so that no signal fades out
    with torch.no_grad():
        narrow_net.train()(images)
        narrow_net.eval()
        for level in narrow_net.head.levels:  # weights of 0.01 would hide differences behind the bias
            level.reg_pred.weight.mul_(100)
            level.cls_pred.weight.mul_(100)
        for got, expected in zip(narrow_net(images), reference_forward(narrow_net, images), strict=True):
            assert expected.std() > 0.1
            torch.testing.assert_close(got, expected, atol=1e-8, rtol=1e-8)


def test_initial_prediction_layers(smoke_net):
    levels = smoke_net.head.levels
    for level in levels:
        assert torch.allclose(level.cls_pred.bias, torch.full((80,), -math.log(99)), atol=1e-5)  # probability 0.01
        assert level.reg_pred.bias.tolist() == [0.5, 0.5, 0.0, 0.0]
    for name in ("reg_pred", "cls_pred"):
        weights = torch.cat([getattr(level, name).weight.flatten() for level in levels])
        assert abs(weights.mean().item()) < 0.002, name
        assert weights.std().item() == pytest.approx(0.01, rel=0.15), name


def test_normalisation_layers_and_conv_bias(smoke_net):
    norms = [m for m in smoke_net.modules() if isinstance(m, nn.BatchNorm2d)]
    assert norms
    for norm in norms:
        assert (norm.eps, norm.momentum) == (1e-3, 0.03)
        assert (norm.weight == 1).all() and (norm.bias == 0).all()
        assert (norm.running_mean == 0).all() and (norm.running_var == 1).all()
    with_bias = {n for n, m in smoke_net.named_modules() if isinstance(m, nn.Conv2d) and m.bias is not None}
    assert with_bias == (
        {f"head.levels.{i}.{p}_pred" for i in range(3) for p in ("reg", "cls")}
        | {f"backbone.stage{i}.csp.gate.conv" for i in (2, 3, 4, 5)}
    )


def test_other_convolutions_keep_the_pytorch_default(smoke_net):
    """Kaiming-uniform with a = sqrt(5) is uniform on +-1/sqrt(fan_in), hence std = 1/sqrt(3 fan_in)."""
    for name, module in smoke_net.named_modules():
        if not isinstance(module, nn.Conv2d) or name.endswith("_pred"):
            continue
        weight = module.weight.detach()
        bound = weight[0].numel() ** -0.5
        assert weight.abs().max() <= bound, name
        if weight.numel() >= 1000:
            assert weight.std().item() == pytest.approx(bound / math.sqrt(3), rel=0.1), name
