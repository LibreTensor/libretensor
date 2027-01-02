"""D-FINE network, criterion and postprocessing together: real raw outputs in the real loss."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from helpers import make_target
from libretensor.boxes import xyxy_to_cxcywh
from libretensor.config import OptimConfig
from libretensor.models.dfine.assign import iou_and_giou, to_corners
from libretensor.models.dfine.denoise import group_count, slot_layout
from libretensor.models.dfine.network import DfineNet, make_anchors
from libretensor.models.registry import build
from libretensor.training import trainer

pytestmark = pytest.mark.usefixtures("one_thread")

SIZE = (64, 96)  # not square: swapped axes would show
NUM_CLASSES = 5
QUERIES, DN_QUERIES, LAYERS = 10, 12, 3
UNIT = {
    "encoder_dim": 64, "hidden_dim": 64, "encoder_ffn_dim": 128, "ffn_dim": 128, "num_heads": 4, "gelan_dim": 16,
    "gelan_depth": 1, "num_decoder_layers": LAYERS, "fdr_bins": 8, "num_queries": QUERIES, "dn_queries": DN_QUERIES,
}
TWO_LEVELS = {"feature_levels": 2, "sampling_points": [6, 6]}
PARTS = (
    "loss_vfl", "loss_l1", "loss_giou", "loss_fgl", "loss_aux", "loss_pre", "loss_enc", "loss_ddf", "loss_dn",
)
ZERO_AT_START = (
    "offsets.weight", "weights.weight", "weights.bias", "box_head.4.weight", "gate.linear.weight", "gate.linear.bias",
)
CONSTANTS = {"fdr_a", "fdr_scale"}


def make_targets() -> list[dict]:
    """2, 0, 1 (the full image), 5 and 8 objects; one group of 16 slots."""
    grid = [(12 * k, 6 * k, 12 * k + 11, 6 * k + 20) for k in range(7)]
    return [
        make_target([(10, 10, 40, 50), (50, 5, 90, 30)], [1, 4], SIZE),
        make_target([], [], SIZE),
        make_target([(0, 0, 96, 64)], [2], SIZE),
        make_target(grid[:5], [0, 1, 2, 1, 0], SIZE),
        make_target([*grid, (30, 2, 90, 9)], [0, 1, 2, 3, 4, 0, 1, 2], SIZE),
    ]


def make_family(active=True, num_classes=NUM_CLASSES, **params):
    torch.manual_seed(0)
    family = build("dfine", {**UNIT, **params}, num_classes)
    if active:  # the zero weights of the initial state block the gradient to the layers before them
        with torch.no_grad():
            for name, param in family.model.named_parameters():
                last_of_head = ("dist_heads" in name and ".4." in name) or ("quality_heads" in name and ".2." in name)
                if name.endswith(ZERO_AT_START) or last_of_head:
                    param.normal_(std=0.1)
    return family


def make_images(count: int) -> torch.Tensor:
    return torch.randn(count, 3, *SIZE, generator=torch.Generator().manual_seed(1))


def run(family, targets, withhold=False, seed=3):
    """Raw output and losses of one training forward; ``withhold`` keeps the targets from the model."""
    torch.manual_seed(seed)
    raw = family.model.train()(make_images(len(targets)), None if withhold else targets)
    return raw, family.criterion(raw, targets)


def without_gradient(model) -> set[str]:
    """Names of the parameters without gradient.

    The shift of a scalar affine is left out: before a convolution and a batch normalisation it
    cancels, so its gradient is rounding noise and sometimes exactly zero.
    """
    return {
        n for n, p in model.named_parameters()
        if (p.grad is None or not p.grad.any()) and not n.endswith(".affine.bias")
    }


# --- loss and gradients -------------------------------------------------------------------------


@pytest.mark.parametrize("levels", [3, 2])
def test_mixed_batch_gives_a_finite_loss_and_gradient_everywhere(levels):
    family, targets = make_family(**({} if levels == 3 else TWO_LEVELS)), make_targets()
    raw, losses = run(family, targets)
    train = raw["train"]
    assert train["dn_groups"].item() == 1 and train["dec_logits"].shape == (LAYERS, 5, 16 + QUERIES, NUM_CLASSES)
    assert train["dist_logits"].shape == (LAYERS, 5, 16 + QUERIES, 4, 9)
    assert list(losses) == [
        "loss", *PARTS, "num_gt", "num_union", "num_nan", "iou_pre", "iou_last", "iou_dn_pre", "iou_dn_last"]
    assert all(v.ndim == 0 and v.isfinite() for v in losses.values())
    assert losses["loss"].requires_grad and not any(v.requires_grad for k, v in losses.items() if k != "loss")
    assert all(losses[k] > 0 for k in PARTS)
    assert losses["num_gt"] == 16 and 16 <= losses["num_union"] <= 4 * QUERIES and losses["num_nan"] == 0
    torch.testing.assert_close(losses["loss"].detach(), sum(losses[k] for k in PARTS))
    losses["loss"].backward()
    assert without_gradient(family.model) == CONSTANTS
    assert family.model.fdr_a.grad is None and family.model.fdr_scale.grad is None
    assert all(p.grad.isfinite().all() for p in family.model.parameters() if p.requires_grad)
    assert (family.model.label_table.weight.grad[NUM_CLASSES] == 0).all()
    assert (family.model.label_table.weight.grad[:NUM_CLASSES].abs().sum(-1) > 0).all()


@pytest.mark.parametrize("case", ["no targets given", "no denoising", "no objects", "discrete"])
def test_parameters_without_gradient(case):
    params = {"no denoising": {"dn_queries": 0}, "discrete": {"sampling": "discrete"}}.get(case, {})
    family = make_family(**params)
    targets = [make_target([], [], SIZE)] * 3 if case == "no objects" else make_targets()
    raw, losses = run(family, targets, withhold=case == "no targets given")
    losses["loss"].backward()
    names = {n for n, _ in family.model.named_parameters()}
    boxes = {n for n in names if ".box_head." in n}
    expected = CONSTANTS | {
        "no targets given": {"label_table.weight"},
        "no denoising": {"label_table.weight"},
        "no objects": {"label_table.weight"} | boxes,  # nothing supervises a box
        "discrete": {n for n in names if ".offsets." in n},
    }[case]
    assert without_gradient(family.model) == expected
    if case != "discrete":
        assert losses["loss_dn"] == 0 and raw["train"]["dn_groups"].item() == 0
        assert raw["train"]["dec_logits"].shape[2] == QUERIES
    if case == "no objects":
        assert losses["num_gt"] == 0 and losses["num_union"] == 0 and losses["loss"] > 0
        assert all(losses[k] == 0 for k in ("loss_l1", "loss_giou", "loss_fgl"))
        assert losses["loss_ddf"] > 0  # every query is unmatched and weighted by its confidence


def test_initial_state_in_the_criterion():
    """Equal distributions in every layer: no distillation; the boxes of all layers are the initial boxes."""
    family, targets = make_family(active=False), make_targets()
    raw, losses = run(family, targets)
    assert losses["loss_ddf"].item() == 0 and losses["num_nan"] == 0
    assert all(losses[k] > 0 for k in PARTS if k != "loss_ddf")
    losses["loss"].backward()
    decoder = family.model.decoder
    for head in (*decoder.dist_heads, *decoder.quality_heads):
        last = list(head.parameters())[-2:]
        assert all(p.grad.abs().sum() > 0 for p in last)  # the zero layers learn first
    # The fine-grained term of uniform distributions: the cross-entropy is four times the logarithm of nine bins.
    train = raw["train"]
    assert (train["dist_logits"] == 0).all()
    torch.testing.assert_close(train["dec_boxes"][0], train["pre_boxes"], atol=1e-6, rtol=0)


def test_fine_grained_term_of_the_first_step():
    """Uniform distributions of 33 bins: four times their logarithm, weighted by the IoU of the union pairs."""
    family, targets = make_family(active=False, fdr_bins=32), make_targets()
    raw, losses = run(family, targets, withhold=True)
    train = raw["train"]
    logits = torch.cat((train["dec_logits"], train["pre_logits"][None], train["enc_logits"][None])).detach()
    boxes = torch.cat((train["dec_boxes"], train["pre_boxes"][None], train["enc_boxes"][None])).detach()
    scale = torch.tensor([SIZE[1], SIZE[0], SIZE[1], SIZE[0]])
    corners = torch.cat([t["boxes"] for t in targets]) / scale
    labels = torch.cat([t["labels"] for t in targets])
    num_gt = [len(t["labels"]) for t in targets]
    _, union = family.criterion._match(logits, boxes, xyxy_to_cxcywh(corners), labels, num_gt)
    iou, _ = iou_and_giou(to_corners(train["pre_boxes"].detach()[union.image, union.query]), corners[union.gt])
    assert len(iou) == losses["num_union"].item() and 0.15 * 4 * math.log(33) == pytest.approx(2.097905, abs=1e-6)
    assert losses["loss_fgl"].item() == pytest.approx(2.097905 * iou.mean().item(), rel=1e-4)
    assert losses["loss_ddf"].item() == 0
    assert torch.equal(train["dec_logits"][0], train["pre_logits"])
    for layer_boxes in train["dec_boxes"]:
        torch.testing.assert_close(layer_boxes, train["pre_boxes"], atol=1e-6, rtol=0)


def test_ordinary_losses_do_not_depend_on_the_denoising_queries():
    family, targets = make_family(), make_targets()
    _, with_dn = run(family, targets)
    _, without = run(family, targets, withhold=True)
    assert with_dn["loss_dn"] > 0 and without["loss_dn"] == 0
    for key in (*PARTS[:-1], "num_union"):
        torch.testing.assert_close(without[key], with_dn[key], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("dn_queries", [1, 8, 12, 200])
@pytest.mark.parametrize("num_gt", [[3, 7, 0, 12], [1], [150, 2], [0, 5], [33, 101]])
def test_model_and_criterion_agree_on_the_slot_layout(num_gt, dn_queries, monkeypatch):
    """The criterion rebuilds the layout from the targets and the number of groups alone."""
    family = make_family(active=False, dn_queries=dn_queries)
    targets = [
        make_target(
            [(1 + k % 40, 2 + k // 40, 40 + k % 50, 30 + k // 5) for k in range(count)],
            [k % 5 for k in range(count)], SIZE,
        )
        for count in num_gt
    ]
    seen = {}
    forward = type(family.model.decoder).forward

    def skip(self, content, ref, memory, level_sizes, table, allowed=None):
        seen["width"] = content.shape[1]
        raise StopIteration

    monkeypatch.setattr(type(family.model.decoder), "forward", skip)
    with pytest.raises(StopIteration):
        family.model.train()(make_images(len(num_gt)), targets)
    monkeypatch.setattr(type(family.model.decoder), "forward", forward)
    groups = group_count(max(num_gt), dn_queries)
    slots = seen["width"] - QUERIES
    assert slots == 2 * max(num_gt) * groups
    positives, is_positive = family.criterion._denoising_pairs(num_gt, torch.tensor(groups), slots, torch.device("cpu"))
    layout = slot_layout(num_gt, groups)
    assert torch.equal(is_positive, layout.real & ~layout.negative)
    assert len(positives.image) == sum(num_gt) * groups
    assert positives.gt.max().item() == sum(num_gt) - 1 and torch.bincount(positives.gt).eq(groups).all()


def box_part_of_the_denoising_loss(box_noise: float) -> float:
    """Loss of the slots with doubled box weights minus that with the plain ones, without the distribution terms."""
    values = []
    for scale in (1.0, 2.0):
        params = {"dn_box_noise": box_noise, "dn_label_noise": 0.0, "loss_fgl": 0.0, "loss_ddf": 0.0,
                  "loss_l1": 5.0 * scale, "loss_giou": 2.0 * scale}
        family = make_family(active=False, **params)
        _, losses = run(family, make_targets())
        values.append(losses["loss_dn"].item())
    return values[1] - values[0]


def test_denoising_boxes_with_little_noise_have_little_box_loss():
    """At the start every layer returns the noised box itself."""
    assert box_part_of_the_denoising_loss(1e-4) < 0.01
    assert box_part_of_the_denoising_loss(1.0) > 1.0


def test_more_objects_than_queries():
    family = make_family(num_queries=3, dn_queries=4)
    targets = make_targets()
    raw, losses = run(family, targets)
    assert raw["train"]["dn_groups"].item() == 1 and raw["train"]["dec_logits"].shape[2] == 16 + 3
    assert losses["num_gt"] == 16 and losses["num_union"] <= 4 * 3 and losses["loss"].isfinite()
    losses["loss"].backward()
    assert all(p.grad.isfinite().all() for p in family.model.parameters() if p.requires_grad)


def test_single_class():
    family = make_family(num_classes=1)
    targets = [make_target([(10, 10, 40, 50)], [0], SIZE), make_target([], [], SIZE)]
    raw, losses = run(family, targets)
    assert raw["train"]["dec_logits"].shape[-1] == 1 and family.model.label_table.weight.shape == (2, 64)
    assert losses["loss"].isfinite() and losses["loss_dn"] > 0
    losses["loss"].backward()
    assert without_gradient(family.model) == CONSTANTS


def test_invalid_tokens_are_ordinary_queries_in_the_loss():
    """At 416 x 416 the border ring of the finest level is invalid; a selected one has the box (1, 1, 1, 1)."""
    size = (416, 416)
    family = make_family(num_queries=3549)  # every token is selected
    targets = [make_target([(100, 100, 300, 350), (0, 0, 416, 416)], [1, 0], size)]
    torch.manual_seed(0)
    raw = family.model.train()(torch.randn(1, 3, *size, generator=torch.Generator().manual_seed(1)), targets)
    train = raw["train"]
    is_unit = (train["enc_boxes"] == 1).all(-1)
    assert int(is_unit.sum()) == 204 == int((~make_anchors([(52, 52), (26, 26), (13, 13)])[1]).sum())
    slots = train["dec_logits"].shape[2] - 3549
    initial = train["pre_boxes"][:, slots:][is_unit]
    torch.testing.assert_close(initial, torch.full((204, 4), 1 / (1 + 1e-5)), atol=1e-4, rtol=0)
    same = train["enc_logits"][is_unit]
    assert (same == same[0]).all()
    losses = family.criterion(raw, targets)
    assert losses["loss"].isfinite() and losses["num_nan"] == 0
    losses["loss"].backward()
    assert all(p.grad.isfinite().all() for p in family.model.parameters() if p.requires_grad)


# --- zero row, stored constants -----------------------------------------------------------------


def test_zero_row_and_constants_through_optimiser_steps_and_weight_averaging():
    family, targets = make_family(), make_targets()
    model = family.model
    optimizer = trainer.build_optimizer(model, OptimConfig(optimizer="adamw", lr=1e-2, weight_decay=0.1))
    ema = trainer.ModelEMA(model, 0.9)
    before = model.label_table.weight.detach().clone()
    for step in range(4):
        raw, losses = run(family, targets, seed=step)
        optimizer.zero_grad()
        losses["loss"].backward()
        optimizer.step()
        ema.update(model)
        for net in (model, ema.module):
            table = net.label_table.weight
            assert (table[NUM_CLASSES] == 0).all() and not table[NUM_CLASSES].any()
            assert net.fdr_a.item() == pytest.approx(0.5, rel=1e-6)
            assert net.fdr_scale.item() == pytest.approx(4.0, rel=1e-6)
    assert model.fdr_a.item() == 0.5 and model.fdr_scale.item() == 4.0
    assert (model.label_table.weight[:NUM_CLASSES] != before[:NUM_CLASSES]).any(dim=1).all()  # the class rows do learn
    averaged = ema.module.label_table.weight[:NUM_CLASSES]
    assert (averaged != before[:NUM_CLASSES]).any() and (averaged != model.label_table.weight[:NUM_CLASSES]).any()
    # The averaged copy loads into a new model, and the check of the constants accepts it.
    fresh = build("dfine", UNIT, NUM_CLASSES).model
    fresh.load_state_dict(ema.module.state_dict())
    assert not any(p.requires_grad for p in ema.module.parameters())
    assert [n for n, p in fresh.named_parameters() if not p.requires_grad] == ["fdr_a", "fdr_scale"]


def test_state_of_another_weighting_function_is_rejected():
    model = make_family(active=False).model
    for params, name in (({"fdr_a": 0.25}, "fdr_a"), ({"fdr_c": 0.125}, "fdr_scale")):
        other = make_family(active=False, **params).model
        with pytest.raises(ValueError, match=f"{name} = "):
            model.load_state_dict(other.state_dict())
    other = copy.deepcopy(model)
    other.load_state_dict(model.state_dict())
    assert isinstance(other, DfineNet)


# --- evaluation ---------------------------------------------------------------------------------


def test_evaluation_output_is_independent_of_the_targets_and_feeds_the_postprocess():
    family, targets = make_family(), make_targets()
    model = family.model.eval()
    images = make_images(len(targets))
    with torch.no_grad():
        raw = model(images)
        with_targets = model(images, targets)
    assert list(raw) == ["logits", "boxes"] and all(torch.equal(raw[k], with_targets[k]) for k in raw)
    assert raw["logits"].shape == (5, QUERIES, NUM_CLASSES) and raw["boxes"].shape == (5, QUERIES, 4)
    results = family.postprocess(raw, 0.0, 0.65, 7)
    assert len(results) == 5
    for result in results:
        assert len(result["scores"]) <= 7 and (result["scores"].diff() <= 0).all()
        x1, y1, x2, y2 = result["boxes"].unbind(-1)
        assert (x1 < x2).all() and (y1 < y2).all() and (x1 >= 0).all() and (x2 <= 96).all() and (y2 <= 64).all()


def test_evaluation_output_depends_on_the_network_keys_only():
    images = make_images(2)
    outputs = []
    other = {"loss_fgl": 1.0, "loss_ddf": 0.5, "distill_temperature": 2.0, "cost_l1": 1.0, "dn_queries": 0,
             "dn_label_noise": 0.1, "dn_box_noise": 0.4, "final_epochs": 0, "flip_prob": 0.0}
    for params in ({}, other):
        family = make_family(**params)
        with torch.no_grad():
            outputs.append(family.model.eval()(images))
    assert all(torch.equal(outputs[0][k], outputs[1][k]) for k in outputs[0])
    # The weighting function is part of the model.
    with torch.no_grad():
        changed = make_family(fdr_c=0.125).model.eval()(images)
    assert not torch.equal(changed["boxes"], outputs[0]["boxes"])
