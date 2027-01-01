"""RT-DETRv2 network, criterion and postprocessing together: real raw outputs in the real loss."""

from __future__ import annotations

import pytest
import torch

from helpers import make_target
from libretensor.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh
from libretensor.models.registry import build
from libretensor.models.rtdetrv2 import network
from libretensor.models.rtdetrv2.denoise import slot_layout
from libretensor.models.rtdetrv2.loss import denoising_layout

pytestmark = pytest.mark.usefixtures("one_thread")

SIZE = (64, 96)  # not square: swapped axes would show
NUM_CLASSES = 5
QUERIES, DN_QUERIES, LAYERS = 10, 12, 3
TINY = {
    "backbone_width": 8, "hidden_dim": 32, "ffn_dim": 48, "num_heads": 4, "fusion_blocks": 1,
    "num_decoder_layers": LAYERS, "num_queries": QUERIES, "sampling_points": [2, 3, 1], "dn_queries": DN_QUERIES,
}
ORDINARY = ("loss_vfl", "loss_l1", "loss_giou", "loss_aux", "loss_enc")
PARTS = (*ORDINARY, "loss_dn")


def make_targets() -> list[dict]:
    """2, 0, 1 (the full image), 5 and 8 objects: 12, 0, 12, 10 and 16 valid denoising slots."""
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
    family = build("rtdetrv2", {**TINY, **params}, num_classes)
    if active:  # the zero weights of the initial state block the gradient to the layers before them
        with torch.no_grad():
            for name, param in family.model.named_parameters():
                if name.endswith(("offsets.weight", "weights.weight", "box_head.4.weight")):
                    param.normal_(std=0.1)
                elif name.endswith("conv2.norm.weight"):
                    param.fill_(1.0)
    return family


def make_images(count: int) -> torch.Tensor:
    return torch.randn(count, 3, *SIZE, generator=torch.Generator().manual_seed(1))


def run(family, targets, withhold=False, seed=3):
    """Raw output and losses of one training forward; ``withhold`` keeps the targets from the model."""
    torch.manual_seed(seed)
    raw = family.model.train()(make_images(len(targets)), None if withhold else targets)
    return raw, family.criterion(raw, targets)


def normalised(target: dict) -> torch.Tensor:
    return target["boxes"] / torch.tensor([SIZE[1], SIZE[0], SIZE[1], SIZE[0]])


def without_gradient(model) -> set[str]:
    return {n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()}


# --- loss and gradients -------------------------------------------------------------------------


def test_mixed_batch_gives_a_finite_loss_and_gradient_everywhere():
    family, targets = make_family(), make_targets()
    raw, losses = run(family, targets)
    assert raw["train"]["dn_slots"].tolist() == [12, 0, 12, 10, 16]
    assert raw["train"]["dec_logits"].shape == (LAYERS, 5, 16 + QUERIES, NUM_CLASSES)
    assert all(v.ndim == 0 and v.isfinite() for v in losses.values())
    assert losses["loss"].requires_grad and not any(losses[k].requires_grad for k in (*PARTS, "num_gt"))
    assert all(losses[k] > 0 for k in PARTS) and losses["num_gt"] == 16
    torch.testing.assert_close(losses["loss"].detach(), sum(losses[k] for k in PARTS))
    losses["loss"].backward()
    assert without_gradient(family.model) == set()
    assert all(p.grad.isfinite().all() for p in family.model.parameters())


@pytest.mark.parametrize("case", ["no targets given", "no denoising", "no objects", "discrete"])
def test_parameters_without_gradient(case):
    params = {"no denoising": {"dn_queries": 0}, "discrete": {"sampling": "discrete"}}.get(case, {})
    family = make_family(**params)
    targets = [make_target([], [], SIZE)] * 3 if case == "no objects" else make_targets()
    raw, losses = run(family, targets, withhold=case == "no targets given")
    losses["loss"].backward()
    names = {n for n, _ in family.model.named_parameters()}
    boxes = {n for n in names if ".box_head." in n}
    expected = {
        "no targets given": {"label_table.weight"},
        "no denoising": {"label_table.weight"},
        "no objects": {"label_table.weight"} | boxes,  # nothing supervises a box
        "discrete": {n for n in names if ".offsets." in n},
    }[case]
    assert expected and without_gradient(family.model) == expected
    if case != "discrete":
        assert losses["loss_dn"] == 0 and raw["train"]["dn_slots"].tolist() == [0] * len(targets)
        assert raw["train"]["dn_ignore"].shape == (len(targets), 0)
    if case == "no objects":
        assert losses["num_gt"] == 0 and losses["loss"] > 0
        assert all(losses[k] == 0 for k in ("loss_l1", "loss_giou"))


def test_output_gradients_reach_exactly_the_slots_in_use():
    family, targets = make_family(), make_targets()
    raw, _ = run(family, targets)
    train = raw["train"]
    for key in ("dec_logits", "dec_boxes", "enc_logits", "enc_boxes"):
        train[key].retain_grad()
    family.criterion(raw, targets)["loss"].backward()

    layout = slot_layout([len(t["labels"]) for t in targets], DN_QUERIES)
    ignore = train["dn_ignore"]
    assert ignore.any(dim=1).tolist() == [False, False, True, False, False]  # the full-image object only
    width = ignore.shape[1]
    logits, boxes = train["dec_logits"].grad.ne(0), train["dec_boxes"].grad.ne(0).any(-1)
    used = layout.valid & ~ignore
    assert torch.equal(logits[:, :, :width], used[None, ..., None].expand_as(logits[:, :, :width]))
    positive = layout.valid & ~layout.negative
    assert torch.equal(boxes[:, :, :width], positive[None].expand(LAYERS, -1, -1))

    # Every ordinary query has a class loss; as many of them as there are objects have a box loss.
    counts = torch.tensor([len(t["labels"]) for t in targets])
    assert logits[:, :, width:].all() and train["enc_logits"].grad.ne(0).all()
    assert torch.equal(boxes[:, :, width:].sum(-1), counts.expand(LAYERS, -1))
    assert torch.equal(train["enc_boxes"].grad.ne(0).any(-1).sum(-1), counts)


def test_contents_of_padding_slots_change_neither_loss_nor_gradient(monkeypatch):
    targets = make_targets()

    def losses_and_gradients():
        family = make_family()
        _, losses = run(family, targets)
        losses["loss"].backward()
        return losses, {n: p.grad for n, p in family.model.named_parameters()}

    losses, grads = losses_and_gradients()
    original = network.build_denoising

    def other_padding(*args):
        queries = original(*args)
        padding = ~queries.layout.valid
        assert padding.any()
        labels, boxes = queries.labels.clone(), queries.boxes.clone()
        labels[padding], boxes[padding] = 3, torch.tensor([0.2, 0.7, 0.9, 0.1])
        return queries._replace(labels=labels, boxes=boxes)

    monkeypatch.setattr(network, "build_denoising", other_padding)
    changed_losses, changed_grads = losses_and_gradients()
    for key in losses:
        torch.testing.assert_close(changed_losses[key], losses[key], atol=1e-5, rtol=1e-5)
    for name in grads:
        torch.testing.assert_close(changed_grads[name], grads[name], atol=1e-5, rtol=1e-4, msg=name)


def test_ordinary_losses_do_not_depend_on_the_denoising_queries():
    family, targets = make_family(), make_targets()
    results = [run(family, targets, seed=1)[1], run(family, targets, seed=2)[1], run(family, targets, withhold=True)[1]]
    assert results[0]["loss_dn"] != results[1]["loss_dn"] and results[2]["loss_dn"] == 0
    for other in results[1:]:
        for key in ORDINARY:
            torch.testing.assert_close(other[key], results[0][key], atol=1e-4, rtol=1e-4)


def test_more_objects_than_queries():
    family, targets = make_family(num_queries=2, dn_queries=4), make_targets()
    raw, losses = run(family, targets)
    assert raw["train"]["dn_slots"].tolist() == [4, 0, 4, 10, 16]
    losses["loss"].backward()
    assert losses["loss"].isfinite() and without_gradient(family.model) == set()


def test_single_class():
    targets = [{**t, "labels": torch.zeros_like(t["labels"])} for t in make_targets()]
    family = make_family(num_classes=1)
    _, losses = run(family, targets)
    losses["loss"].backward()
    assert losses["loss"].isfinite() and without_gradient(family.model) == set()


def test_half_precision_network_output_in_the_criterion():
    family, targets = make_family(active=False), make_targets()
    with torch.no_grad():
        _, reference = run(family, targets)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            raw, losses = run(family, targets)
    assert raw["train"]["dec_logits"].dtype == torch.bfloat16
    assert all(v.dtype == torch.float32 and v.isfinite() for v in losses.values())
    # Not the matching, which may change with the rounded logits: the denoising part has none.
    torch.testing.assert_close(losses["loss_dn"], reference["loss_dn"], rtol=0.1, atol=0)


# --- the two halves agree on slots and boxes ----------------------------------------------------


@pytest.mark.parametrize("dn_queries", [1, 8, 12, 200])
@pytest.mark.parametrize("num_gt", [[3, 7, 0, 12], [1], [150, 2], [0, 5], [33, 101]])
def test_model_and_criterion_agree_on_the_slot_layout(num_gt, dn_queries):
    layout = slot_layout(num_gt, dn_queries)
    width = layout.valid.shape[1]
    ignore = torch.zeros(len(num_gt), width, dtype=torch.bool)
    positives, use, count = denoising_layout(num_gt, layout.slots, ignore, width)
    assert torch.equal(use, layout.valid)
    positive = layout.valid & ~layout.negative
    image, slot = positive.nonzero(as_tuple=True)
    first = torch.tensor([0, *num_gt]).cumsum(0)[image]
    expected = torch.stack((image, slot, first + layout.gt_index[image, slot]), dim=1)
    assert torch.equal(positives, expected)
    assert count == len(expected) == int(layout.slots.sum()) // 2


def test_criterion_assigns_the_noised_boxes_to_their_ground_truths():
    """In the initial state the predicted boxes of the denoising slots are the noised boxes."""
    family, targets = make_family(active=False, dn_queries=200), make_targets()
    raw, _ = run(family, targets)
    train = raw["train"]
    width = train["dn_ignore"].shape[1]
    num_gt = [len(t["labels"]) for t in targets]
    positives, use, _ = denoising_layout(num_gt, train["dn_slots"], train["dn_ignore"], width)
    truth = torch.cat([normalised(t) for t in targets])
    first = [sum(num_gt[:b]) for b in range(len(num_gt))]
    noised = cxcywh_to_xyxy(train["dec_boxes"][0, :, :width].detach())
    is_positive = torch.zeros_like(use)
    for image, slot, gt in positives.tolist():
        is_positive[image, slot] = True
        unit = (truth[gt, 2:] - truth[gt, :2]).repeat(2) / 2
        assert ((noised[image, slot] - truth[gt]).abs() < unit + 1e-4).all()
    for image, slot in (use & ~is_positive).nonzero().tolist():
        gt = first[image] + slot % num_gt[image]
        unit = (truth[gt, 2:] - truth[gt, :2]).repeat(2) / 2
        assert ((noised[image, slot] - truth[gt]).abs() > unit - 1e-4).any()


def test_denoising_boxes_without_noise_have_no_box_loss():
    """Model and criterion normalise by the same (height, width) and use the same order of ground truths."""
    weights = {"loss_class": 1e-9, "loss_l1": 1.0, "loss_giou": 1.0}
    family = make_family(active=False, dn_box_noise=1e-5, **weights)
    _, losses = run(family, make_targets())
    assert losses["loss_dn"] < 1e-2
    assert losses["loss_enc"] > 0.1  # the same weights on boxes that are not right


def test_perfect_output_has_no_loss():
    family, targets = make_family(), make_targets()[:1]
    raw, losses = run(family, targets, withhold=True)
    assert losses["loss"] > 1
    boxes, labels, train = xyxy_to_cxcywh(normalised(targets[0])), targets[0]["labels"], raw["train"]
    with torch.no_grad():
        for part in ("dec", "enc"):
            train[f"{part}_logits"].fill_(-20.0)
            train[f"{part}_logits"][..., [3, 7], labels] = 20.0
            train[f"{part}_boxes"][..., [3, 7], :] = boxes
    assert family.criterion(raw, targets)["loss"] < 1e-3


# --- evaluation ---------------------------------------------------------------------------------


def test_evaluation_output_is_independent_of_the_targets_and_feeds_the_postprocess():
    family, targets = make_family(), make_targets()
    run(family, targets)  # running statistics other than the initial ones
    model = family.model.eval()
    images = make_images(5)
    with torch.no_grad():
        raw, with_targets, again = model(images), model(images, targets), model(images, targets[::-1])
        alone = model(images[2:3])
    assert list(raw) == list(with_targets) == ["logits", "boxes"]
    for other in (with_targets, again):
        assert all(torch.equal(raw[k], other[k]) for k in raw)
    torch.testing.assert_close(alone["boxes"][0], raw["boxes"][2], atol=1e-3, rtol=0)

    detections = family.postprocess(raw, 0.001, 0.5, 20)
    assert len(detections) == 5
    for d in detections:
        assert 0 < len(d["scores"]) <= 20 and (d["scores"].diff() <= 0).all()
        x1, y1, x2, y2 = d["boxes"].unbind(1)
        assert (x1 >= 0).all() and (y1 >= 0).all() and (x2 <= SIZE[1]).all() and (y2 <= SIZE[0]).all()
        assert (x2 > x1).all() and (y2 > y1).all()
    with pytest.raises(ValueError, match="training mode"):
        family.criterion(raw, targets)
