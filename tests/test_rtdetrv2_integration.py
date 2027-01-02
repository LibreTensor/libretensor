"""RT-DETRv2 network, criterion and postprocessing together: real raw outputs in the real loss."""

from __future__ import annotations

import pytest
import torch

from helpers import make_target
from libretensor.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh
from libretensor.models.registry import build
from libretensor.models.rtdetrv2.assign import iou_and_giou
from libretensor.models.rtdetrv2 import network
from libretensor.models.rtdetrv2.denoise import layout_counts, slot_layout
from libretensor.models.rtdetrv2.loss import denoising_positives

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
NUM_GT = [2, 0, 1, 5, 8]
WIDTH = 16  # denoising slots of a batch whose fullest image has 8 objects: one group of 8 positives and 8 negatives
TRAIN_KEYS = ["size", "dec_logits", "dec_boxes", "enc_logits", "enc_boxes", "dn_groups"]


def make_targets() -> list[dict]:
    """2, 0, 1 (the full image), 5 and 8 objects: 4, 0, 2, 10 and 16 of the 16 denoising slots are not padding."""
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
                last_of_box_head = ("box_head." in name or "box_heads." in name) and name.endswith(".4.weight")
                if name.endswith(("offsets.weight", "weights.weight")) or last_of_box_head:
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
    train = raw["train"]
    assert list(raw) == ["logits", "boxes", "train"] and list(train) == TRAIN_KEYS
    assert train["dn_groups"].dtype == torch.int64 and train["dn_groups"].shape == () and train["dn_groups"] == 1
    assert train["dec_logits"].shape == (LAYERS, 5, WIDTH + QUERIES, NUM_CLASSES)
    assert train["dec_boxes"].shape == (LAYERS, 5, WIDTH + QUERIES, 4)
    assert train["enc_logits"].shape == (5, QUERIES, NUM_CLASSES) and train["size"].tolist() == list(SIZE)
    # The outputs are those of the last layer, without the denoising slots.
    assert torch.equal(raw["logits"], train["dec_logits"][-1, :, WIDTH:])
    assert all(v.ndim == 0 and v.isfinite() for v in losses.values())
    assert losses["loss"].requires_grad and not any(losses[k].requires_grad for k in (*PARTS, "num_gt"))
    assert all(losses[k] > 0 for k in PARTS) and losses["num_gt"] == 16
    torch.testing.assert_close(losses["loss"].detach(), sum(losses[k] for k in PARTS))
    losses["loss"].backward()
    assert without_gradient(family.model) == set()
    assert all(p.grad.isfinite().all() for p in family.model.parameters())
    assert not family.model.label_table.weight.grad[NUM_CLASSES].any()  # the row of the padding slots


@pytest.mark.parametrize("case", ["no targets given", "no denoising", "no objects", "discrete"])
def test_parameters_without_gradient(case):
    params = {"no denoising": {"dn_queries": 0}, "discrete": {"sampling": "discrete"}}.get(case, {})
    family = make_family(**params)
    targets = [make_target([], [], SIZE)] * 3 if case == "no objects" else make_targets()
    raw, losses = run(family, targets, withhold=case == "no targets given")
    losses["loss"].backward()
    names = {n for n, _ in family.model.named_parameters()}
    boxes = {n for n in names if ".box_head." in n or ".box_heads." in n}
    assert len(boxes) == (1 + LAYERS) * 6
    expected = {
        "no targets given": {"label_table.weight"},
        "no denoising": {"label_table.weight"},
        "no objects": {"label_table.weight"} | boxes,  # nothing supervises a box; only the padding row is read
        "discrete": {n for n in names if ".offsets." in n},
    }[case]
    assert expected and without_gradient(family.model) == expected
    train = raw["train"]
    if case in ("no targets given", "no denoising"):
        assert losses["loss_dn"] == 0 and train["dn_groups"] == 0
        assert train["dec_logits"].shape[2] == QUERIES
    if case == "no objects":
        # One group of one positive and one negative slot, both padding, which are trained as background.
        assert train["dn_groups"] == 1 and train["dec_logits"].shape[2] == 2 + QUERIES
        assert losses["num_gt"] == 0 and losses["loss"] > 0 and losses["loss_dn"] > 0
        assert all(losses[k] == 0 for k in ("loss_l1", "loss_giou"))


def test_output_gradients_reach_exactly_the_slots_in_use():
    family, targets = make_family(), make_targets()
    raw, _ = run(family, targets)
    train = raw["train"]
    for key in ("dec_logits", "dec_boxes", "enc_logits", "enc_boxes"):
        train[key].retain_grad()
    family.criterion(raw, targets)["loss"].backward()

    layout = slot_layout(NUM_GT, *layout_counts(NUM_GT, DN_QUERIES))
    assert layout.real.shape == (5, WIDTH) and layout.real.sum(dim=1).tolist() == [4, 0, 2, 10, 16]
    logits, boxes = train["dec_logits"].grad.ne(0), train["dec_boxes"].grad.ne(0).any(-1)
    # Every logit of every denoising slot is in the class loss: positives, negatives and padding.
    assert logits[:, :, :WIDTH].all()
    positive = layout.real & ~layout.negative
    assert torch.equal(boxes[:, :, :WIDTH], positive[None].expand(LAYERS, -1, -1))

    # Every ordinary query has a class loss; as many of them as there are objects have a box loss. The logit
    # of a matched pair whose boxes do not overlap has neither a target nor a weight, and no other is without.
    counts = torch.tensor(NUM_GT)
    set_logits = torch.cat((train["dec_logits"][:, :, WIDTH:], train["enc_logits"][None])).detach()
    set_boxes = torch.cat((train["dec_boxes"][:, :, WIDTH:], train["enc_boxes"][None])).detach()
    scale = torch.tensor([SIZE[1], SIZE[0], SIZE[1], SIZE[0]])
    gt_boxes = xyxy_to_cxcywh(torch.cat([t["boxes"] for t in targets])) / scale
    gt_labels = torch.cat([t["labels"] for t in targets])
    pairs = family.criterion._match(set_logits, set_boxes, gt_boxes, gt_labels, NUM_GT)
    matched = set_boxes[pairs.set_index, pairs.image, pairs.query]
    iou, _ = iou_and_giou(cxcywh_to_xyxy(matched), cxcywh_to_xyxy(gt_boxes[pairs.gt]))
    without = torch.zeros_like(set_logits, dtype=torch.bool)
    without[pairs.set_index, pairs.image, pairs.query, gt_labels[pairs.gt]] = iou == 0
    assert len(iou) == (LAYERS + 1) * sum(NUM_GT) and (iou == 0).any() and (iou > 0).any()
    grads = torch.cat((logits[:, :, WIDTH:], train["enc_logits"].grad.ne(0)[None]))
    assert torch.equal(~grads, without)
    assert torch.equal(boxes[:, :, WIDTH:].sum(-1), counts.expand(LAYERS, -1))
    assert torch.equal(train["enc_boxes"].grad.ne(0).any(-1).sum(-1), counts)


def test_padding_slots_are_queries_that_are_trained_as_background(monkeypatch):
    targets = make_targets()
    seen = []
    original = network.build_denoising
    monkeypatch.setattr(network, "build_denoising", lambda *args: (seen.append(original(*args)), seen[-1])[1])
    family = make_family()
    raw, losses = run(family, targets)
    (queries,) = seen
    padding = ~queries.layout.real
    assert padding.sum(dim=1).tolist() == [12, 16, 14, 6, 0]
    # Their class is the extra row of the label table, which is zero; their box is as small as a box can be.
    assert (queries.labels[padding] == NUM_CLASSES).all() and (queries.labels[~padding] < NUM_CLASSES).all()
    assert not family.model.label_table.weight[NUM_CLASSES].any()
    torch.testing.assert_close(queries.boxes[padding], torch.full((48, 4), 1e-5), atol=1e-9, rtol=1e-4)

    # Lower logits of the padding slots lower the denoising loss and nothing else.
    train = raw["train"]
    with torch.no_grad():
        train["dec_logits"][:, :, :WIDTH][:, padding] -= 5.0
    quieter = family.criterion(raw, targets)
    assert quieter["loss_dn"] < losses["loss_dn"]
    for key in ORDINARY:
        assert torch.equal(quieter[key], losses[key])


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
    assert raw["train"]["dn_groups"] == 1 and raw["train"]["dec_logits"].shape[2] == WIDTH + 2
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
    groups, per_kind = layout_counts(num_gt, dn_queries)
    assert per_kind == max(num_gt) and groups == max(1, dn_queries // (2 * max(num_gt)))
    layout = slot_layout(num_gt, groups, per_kind)
    width = layout.real.shape[1]
    assert width == 2 * per_kind * groups
    positives, count = denoising_positives(num_gt, torch.tensor(groups), width)
    assert count == groups
    positive = layout.real & ~layout.negative
    image, slot = positive.nonzero(as_tuple=True)
    first = torch.tensor([0, *num_gt]).cumsum(0)[image]
    expected = torch.stack((image, slot, first + layout.gt_index[slot]), dim=1)
    assert torch.equal(positives, expected)
    assert len(expected) == sum(num_gt) * groups == int(layout.real.sum()) // 2


def test_criterion_rejects_a_layout_that_does_not_fit_the_targets():
    family, targets = make_family(), make_targets()
    raw, _ = run(family, targets)
    train = raw["train"]
    for groups, message in ((3, "16 denoising slots cannot be 3 groups"), (0, "cannot be 0 groups"),
                            (2, "8 ground truths.*only 4 positive slots")):
        with pytest.raises(ValueError, match=message):
            family.criterion({"train": {**train, "dn_groups": torch.tensor(groups)}}, targets)
    for value in (torch.tensor(1.0), torch.tensor([1]), torch.tensor(True), None):
        with pytest.raises(ValueError, match="dn_groups must be an integer scalar tensor"):
            family.criterion({"train": {**train, "dn_groups": value}}, targets)


def test_criterion_assigns_the_noised_boxes_to_their_ground_truths():
    """In the initial state the predicted boxes of the denoising slots are the noised boxes."""
    family, targets = make_family(active=False, dn_queries=200), make_targets()
    raw, _ = run(family, targets)
    train = raw["train"]
    assert train["dn_groups"] == 12  # 200 slots for 2 * 8 per group
    width = train["dec_logits"].shape[2] - QUERIES
    assert width == 192
    positives, _ = denoising_positives(NUM_GT, train["dn_groups"], width)
    assert len(positives) == 16 * 12
    truth = torch.cat([normalised(t) for t in targets])
    noised = cxcywh_to_xyxy(train["dec_boxes"][0, :, :width].detach())
    for image, slot, gt in positives.tolist():
        assert sum(NUM_GT[:image]) <= gt < sum(NUM_GT[: image + 1])
        unit = (truth[gt, 2:] - truth[gt, :2]).repeat(2) / 2
        assert ((noised[image, slot] - truth[gt]).abs() < unit + 1e-4).all()
    # A slot that is padding has a box of almost no size.
    layout = slot_layout(NUM_GT, 12, 8)
    sizes = train["dec_boxes"][0, :, :width, 2:].detach()
    assert (sizes[~layout.real] < 2e-5).all() and (sizes[layout.real & ~layout.negative] > 1e-3).all()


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


def test_evaluation_stops_after_the_configured_decoder_layer():
    targets = make_targets()
    full, same, early = (make_family(eval_decoder_layers=count) for count in (0, LAYERS, 1))
    run(full, targets)
    for other in (same, early):
        other.model.load_state_dict(full.model.state_dict())  # the key does not change the state
    images = make_images(5)
    with torch.no_grad():
        outputs = [family.model.eval()(images) for family in (full, same, early)]
        assert all(torch.equal(outputs[0][k], outputs[1][k]) for k in ("logits", "boxes"))
        assert not torch.allclose(outputs[0]["logits"], outputs[2]["logits"], atol=1e-3)
        # The later layers and their heads do not run: their weights do not matter.
        decoder = early.model.decoder
        for module in (*decoder.layers[1:], *decoder.cls_heads[1:], *decoder.box_heads[1:]):
            for param in module.parameters():
                param.normal_()
        again = early.model(images)
        assert all(torch.equal(outputs[2][k], again[k]) for k in ("logits", "boxes"))
        # ... while the first head pair is the one that gives the output.
        decoder.cls_heads[0].bias += 1.0
        assert not torch.equal(early.model(images)["logits"], again["logits"])
    # In training every layer runs, and the outputs are those of the last one.
    raw, losses = run(early, targets)
    assert raw["train"]["dec_logits"].shape[0] == LAYERS and losses["loss"].isfinite()
    assert torch.equal(raw["logits"], raw["train"]["dec_logits"][-1, :, WIDTH:])
