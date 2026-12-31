"""YOLOX network."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from libretensor.models.yolox.network import NETWORK_DEFAULTS, ResUnit, YoloxNet

SMOKE = {"depth_factor": 1 / 3, "width_factor": 0.25}
SMALL = {"depth_factor": 1 / 3, "width_factor": 0.5}


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def meta_net(num_classes: int, depth: float, width: float) -> YoloxNet:
    """Parameter shapes only: no memory, no initialisation cost."""
    with torch.device("meta"):
        return YoloxNet(num_classes, depth, width)


@pytest.fixture()
def smoke_net() -> YoloxNet:
    torch.manual_seed(0)
    return YoloxNet(80, **SMOKE)


def test_network_defaults():
    assert NETWORK_DEFAULTS == SMALL


@pytest.mark.parametrize(
    ("depth", "width", "expected"),
    [
        (1 / 3, 0.25, 2_255_759),
        (1 / 3, 0.50, 8_965_663),
        (0.33, 0.50, 8_965_663),
        (2 / 3, 0.75, 25_322_607),
        (1.0, 1.00, 54_203_711),
        (4 / 3, 1.25, 99_064_975),
    ],
)
def test_total_parameter_counts(depth, width, expected):
    assert count(meta_net(80, depth, width)) == expected


def test_partial_parameter_counts():
    small = meta_net(80, 1 / 3, 0.5)
    backbone = small.backbone
    assert [count(m) for m in (backbone.stem, backbone.stage2, backbone.stage3)] == [928, 37_376, 230_912]
    assert [count(m) for m in (backbone.stage4, backbone.stage5, backbone.spp)] == [920_576, 2_363_392, 656_896]
    neck = small.neck
    assert [count(m) for m in (neck.lat5, neck.td4, neck.lat4, neck.td3)] == [131_584, 361_984, 33_024, 90_880]
    assert [count(m) for m in (neck.down3, neck.bu4, neck.down4, neck.bu5)] == [147_712, 296_448, 590_336, 1_182_720]
    assert [count(m) for m in small.head] == [618_453, 634_837, 667_605]
    assert [count(m) for m in (backbone, neck, small.head)] == [4_210_080, 2_834_688, 1_920_895]

    smoke = meta_net(80, 1 / 3, 0.25)
    assert [count(m) for m in (smoke.backbone, smoke.neck, smoke.head)] == [1_055_440, 710_784, 489_535]
    assert count(meta_net(1, 1 / 3, 0.5)) == 8_935_090


@pytest.mark.parametrize(
    ("variant", "size", "grids"),
    [
        (SMALL, (640, 640), [(80, 80), (40, 40), (20, 20)]),
        (SMALL, (480, 640), [(60, 80), (30, 40), (15, 20)]),
        (SMOKE, (320, 320), [(40, 40), (20, 20), (10, 10)]),
        (SMOKE, (32, 64), [(4, 8), (2, 4), (1, 2)]),
    ],
)
def test_output_shapes_and_finiteness(variant, size, grids):
    torch.manual_seed(0)
    net = YoloxNet(80, **variant).eval()
    with torch.no_grad():
        raw = net(torch.randn(1, 3, *size))
    assert isinstance(raw, tuple)
    assert [tuple(out.shape) for out in raw] == [(1, 85, h, w) for h, w in grids]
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
    assert smoke_net.backbone.stem.conv.weight.grad.abs().sum() > 0
    for name, parameter in smoke_net.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_shortcuts_in_the_backbone_only(smoke_net):
    units = {name: m for name, m in smoke_net.named_modules() if isinstance(m, ResUnit)}
    has_shortcut = {}
    for name, unit in units.items():
        # With a zero last convolution the residual path is silu(BN(0)) = 0: what remains is the shortcut.
        nn.init.zeros_(unit.conv2.conv.weight)
        x = torch.randn(1, unit.conv1.conv.in_channels, 4, 4)
        with torch.no_grad():
            y = unit.eval()(x)
        assert torch.equal(y, x) or torch.equal(y, torch.zeros_like(x)), name
        has_shortcut[name] = torch.equal(y, x)
    assert sum(has_shortcut.values()) == 1 + 3 + 3 + 1  # stages 2 to 5 at depth factor 1/3
    assert len(has_shortcut) == 8 + 4                   # one each in td4, td3, bu4 and bu5
    for name, value in has_shortcut.items():
        assert value is name.startswith("backbone."), name


@pytest.mark.parametrize("channels, used, unused", [
    (slice(0, 4), "reg_branch", "cls_branch"),
    (slice(4, 5), "reg_branch", "cls_branch"),
    (slice(5, None), "cls_branch", "reg_branch"),
], ids=["box", "objectness", "class"])
def test_head_outputs_depend_on_their_own_branch_only(smoke_net, channels, used, unused):
    raw = smoke_net(torch.randn(2, 3, 64, 64))
    for index, (level, out) in enumerate(zip(smoke_net.head, raw, strict=True)):
        smoke_net.zero_grad(set_to_none=True)
        out[:, channels].square().sum().backward(retain_graph=True)
        for unit in getattr(level, used):
            assert unit.conv.weight.grad.abs().sum() > 0, index
        for unit in getattr(level, unused):
            grad = unit.conv.weight.grad
            assert grad is None or not grad.any(), index


def reference_forward(net: YoloxNet, images: torch.Tensor) -> list[torch.Tensor]:
    """The network in eval mode written out as plain functions; only the weights come from ``net``."""
    state = net.state_dict()

    def conv(name, x, stride=1):
        weight = state[f"{name}.conv.weight"]
        x = F.conv2d(x, weight, stride=stride, padding=(weight.shape[-1] - 1) // 2)
        mean, var, gain, bias = (
            state[f"{name}.norm.{key}"].view(1, -1, 1, 1) for key in ("running_mean", "running_var", "weight", "bias")
        )
        x = (x - mean) / (var + 1e-3).sqrt() * gain + bias
        return x * x.sigmoid()

    def csp(name, x, repeats, shortcut):
        a = conv(f"{name}.main_entry", x)
        for n in range(repeats):
            y = conv(f"{name}.blocks.{n}.conv2", conv(f"{name}.blocks.{n}.conv1", a))
            a = a + y if shortcut else y
        return conv(f"{name}.transition", torch.cat([a, conv(f"{name}.bypass", x)], 1))

    def upsample(x):
        return x.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)

    x = conv("backbone.stem", images, 2)
    features = []
    for stage, repeats in ((2, 1), (3, 3), (4, 3), (5, 1)):
        x = csp(f"backbone.stage{stage}.1", conv(f"backbone.stage{stage}.0", x, 2), repeats, True)
        features.append(x)
    _, f3, f4, x = features
    z = conv("backbone.spp.reduce", x)
    pools = [F.max_pool2d(z, k, 1, p) for k, p in ((5, 2), (9, 4), (13, 6))]
    f5 = conv("backbone.spp.expand", torch.cat([z, *pools], 1))

    l5 = conv("neck.lat5", f5)
    l4 = conv("neck.lat4", csp("neck.td4", torch.cat([upsample(l5), f4], 1), 1, False))
    p3 = csp("neck.td3", torch.cat([upsample(l4), f3], 1), 1, False)
    p4 = csp("neck.bu4", torch.cat([conv("neck.down3", p3, 2), l4], 1), 1, False)
    p5 = csp("neck.bu5", torch.cat([conv("neck.down4", p4, 2), l5], 1), 1, False)

    raw = []
    for level, p in enumerate((p3, p4, p5)):
        head = f"head.{level}"

        def pred(name, x):
            return F.conv2d(x, state[f"{head}.{name}.weight"], state[f"{head}.{name}.bias"])

        t = conv(f"{head}.reduce", p)
        fc = conv(f"{head}.cls_branch.1", conv(f"{head}.cls_branch.0", t))
        fr = conv(f"{head}.reg_branch.1", conv(f"{head}.reg_branch.0", t))
        raw.append(torch.cat([pred("reg_pred", fr), pred("obj_pred", fr), pred("cls_pred", fc)], 1))
    return raw


def test_forward_equals_functional_reference(smoke_net):
    smoke_net.double()  # rounding differences would otherwise need a loose tolerance
    images = torch.randn(2, 3, 64, 96, dtype=torch.float64)
    for module in smoke_net.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.momentum = 1.0  # one pass sets the running statistics, so that no signal fades out
    with torch.no_grad():
        smoke_net.train()(images)
        smoke_net.eval()
        for level in smoke_net.head:  # weights of 0.01 would hide differences behind the bias
            for layer in (level.reg_pred, level.obj_pred, level.cls_pred):
                layer.weight.mul_(100)
        for got, expected in zip(smoke_net(images), reference_forward(smoke_net, images), strict=True):
            assert expected.std() > 0.1
            torch.testing.assert_close(got, expected, atol=1e-8, rtol=1e-8)


def test_initial_prediction_layers(smoke_net):
    for level in smoke_net.head:
        prior = torch.tensor(-4.595120)  # logit of 0.01
        assert torch.allclose(level.obj_pred.bias, prior.expand(1), atol=1e-5)
        assert torch.allclose(level.cls_pred.bias, prior.expand(80), atol=1e-5)
        assert level.reg_pred.bias.tolist() == [0.5, 0.5, 0.0, 0.0]
    for name in ("reg_pred", "obj_pred", "cls_pred"):
        weights = torch.cat([getattr(level, name).weight.flatten() for level in smoke_net.head])
        assert abs(weights.mean().item()) < 0.003, name
        assert weights.std().item() == pytest.approx(0.01, rel=0.25), name


def test_normalisation_layers_and_conv_bias(smoke_net):
    norms = [m for m in smoke_net.modules() if isinstance(m, nn.BatchNorm2d)]
    assert norms
    for norm in norms:
        assert (norm.eps, norm.momentum) == (1e-3, 0.03)
        assert (norm.weight == 1).all() and (norm.bias == 0).all()
        assert (norm.running_mean == 0).all() and (norm.running_var == 1).all()
    with_bias = {n for n, m in smoke_net.named_modules() if isinstance(m, nn.Conv2d) and m.bias is not None}
    assert with_bias == {f"head.{i}.{p}_pred" for i in range(3) for p in ("reg", "obj", "cls")}


def test_channel_order_is_box_objectness_classes(smoke_net):
    """With zero prediction weights every output channel equals the bias of its layer."""
    for level in smoke_net.head:
        for layer, value in ((level.reg_pred, None), (level.obj_pred, 7.0), (level.cls_pred, None)):
            nn.init.zeros_(layer.weight)
            if value is not None:
                nn.init.constant_(layer.bias, value)
        with torch.no_grad():
            level.reg_pred.bias.copy_(torch.arange(4.0))
            level.cls_pred.bias.copy_(torch.arange(100.0, 180.0))
    expected = torch.cat([torch.arange(4.0), torch.tensor([7.0]), torch.arange(100.0, 180.0)])
    with torch.no_grad():
        for out in smoke_net.eval()(torch.randn(1, 3, 64, 64)):
            assert torch.equal(out, expected.view(1, -1, 1, 1).expand_as(out))


def test_eval_forward_is_deterministic(smoke_net):
    images = torch.randn(1, 3, 96, 64)
    smoke_net.eval()
    with torch.no_grad():
        first, second = smoke_net(images), smoke_net(images)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def test_invalid_images_raise(smoke_net):
    for shape, message in (((3, 64, 64), r"\[B, 3, H, W\]"), ((1, 3, 64, 48), "multiples of 32")):
        with pytest.raises(ValueError, match=message):
            smoke_net(torch.zeros(shape))


@pytest.mark.parametrize(
    ("arguments", "key"),
    [
        ((0, 1 / 3, 0.25), "num_classes"),
        ((2.0, 1 / 3, 0.25), "num_classes"),
        ((True, 1 / 3, 0.25), "num_classes"),
        ((80, 0.0, 0.25), "depth_factor"),
        ((80, "0.5", 0.25), "depth_factor"),
        ((80, 1 / 3, -1.0), "width_factor"),
        ((80, 1 / 3, math.nan), "width_factor"),
    ],
)
def test_invalid_arguments_raise(arguments, key):
    with pytest.raises(ValueError, match=f"^{key} must be"):
        YoloxNet(*arguments)
