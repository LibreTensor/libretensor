"""Training loop: schedule, optimizer, EMA, clipping, skipped updates, checkpoints, output directory."""

from __future__ import annotations

import dataclasses
import json

import pytest
import torch

from libretensor.config import Config, load_config
from libretensor.training import trainer
from libretensor.training.checkpoint import load_checkpoint, read_checkpoint
from libretensor.training.trainer import lr_at_step, train


def _with(cfg: Config, **sections) -> Config:
    return dataclasses.replace(cfg, **{k: dataclasses.replace(getattr(cfg, k), **v) for k, v in sections.items()})


def _clone(state):
    return {k: v.detach().clone() for k, v in state.items()}


@pytest.fixture()
def snapshots(monkeypatch):
    """Model state seen by the criterion's ``on_step`` hook, i.e. before iteration 0, 1, 2, ..."""
    states = []
    real_build = trainer.build

    def spying_build(*args):
        family = real_build(*args)
        original = family.criterion.on_step

        def on_step(step, total_steps):
            original(step, total_steps)
            states.append(_clone(family.model.state_dict()))

        family.criterion.on_step = on_step
        return family

    monkeypatch.setattr(trainer, "build", spying_build)
    return states


def _expected_ema(states, decay, skipped=()):
    """Reference average; ``states[k]`` is the model before iteration k, ``states[-1]`` the final one."""
    average, n = _clone(states[0]), 0
    for iteration, state in enumerate(states[1:]):
        if iteration in skipped:
            continue
        n += 1
        d = min(decay, (1 + n) / (10 + n))
        for key, value in state.items():
            average[key] = d * average[key] + (1 - d) * value if value.is_floating_point() else value.clone()
    return average


def _assert_same(actual, expected):
    assert set(actual) == set(expected)
    for key in expected:
        assert torch.allclose(actual[key].double(), expected[key].double(), rtol=1e-5, atol=1e-6), key


@pytest.mark.parametrize(
    "optim, expected",  # 3 epochs of 3 steps, 2 warm-up steps, peak 0.05, minimum 0.05 * 0.05 = 0.0025
    [
        # cosine over steps 2..6: 0.0025 + 0.0475 * cos^2(pi / 8 * (step - 2))
        ({"final_constant_epochs": 1}, [0.025, 0.05, 0.05, 0.0430438, 0.02625, 0.0094562, *[0.0025] * 3]),
        # cosine over steps 6..8
        ({"flat_epochs": 2}, [0.025, *[0.05] * 6, 0.02625, 0.0025]),
    ],
)
def test_schedule_epochs_are_converted_to_steps(toy_config_file, coco_dirs, optim, expected):
    train(_with(load_config(toy_config_file), optim=optim, runtime={"eval_interval": 0}))
    lines = (coco_dirs["root"] / "run" / "log.jsonl").read_text().splitlines()
    assert [json.loads(line)["lr"] for line in lines] == pytest.approx(expected, abs=1e-7)


def test_adamw_uses_momentum_as_beta1(toy_config_file, coco_dirs):
    cfg = load_config(toy_config_file)
    train(_with(cfg, optim={"optimizer": "adamw", "momentum": 0.85, "epochs": 1}, runtime={"eval_interval": 0}))
    groups = read_checkpoint(coco_dirs["root"] / "run" / "last.pt")["optimizer_state"]["param_groups"]
    assert [(tuple(g["betas"]), g["eps"]) for g in groups] == [((0.85, 0.999), 1e-8)] * 2


def test_training_is_reproducible(toy_config_file, coco_dirs):
    states = []
    for name in ("a", "b"):
        out_dir = coco_dirs["root"] / name
        train(_with(load_config(toy_config_file), runtime={"output_dir": str(out_dir)}))
        states.append(read_checkpoint(out_dir / "last.pt")["model_state"])
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])


def test_progress_reports_every_logged_step_and_evaluation(toy_config_file, coco_dirs):
    lines = []
    train(load_config(toy_config_file), progress=lines.append)
    records = [json.loads(line) for line in (coco_dirs["root"] / "run" / "log.jsonl").read_text().splitlines()]
    assert len(lines) == len(records)
    for line, record in zip(lines, records, strict=True):
        assert line.startswith(f"epoch {record['epoch'] + 1}/")
        assert ("AP " in line) == ("eval" in record)
        assert ("loss " in line) == ("loss" in record)


def test_non_finite_loss_raises(toy_config_file):
    with pytest.raises(FloatingPointError, match="non-finite loss at step 0"):
        train(_with(load_config(toy_config_file), model={"params": {"nan_loss": True}}))


def test_ema_is_updated_every_step_and_is_what_gets_evaluated_and_saved(toy_config_file, coco_dirs, snapshots, monkeypatch):
    evaluated = []
    real_evaluate = trainer.evaluate

    def spying_evaluate(model, *args, **kwargs):
        evaluated.append(_clone(model.state_dict()))
        return real_evaluate(model, *args, **kwargs)

    monkeypatch.setattr(trainer, "evaluate", spying_evaluate)
    cfg = load_config(toy_config_file)
    train(cfg)
    last = read_checkpoint(coco_dirs["root"] / "run" / "last.pt")

    expected = _expected_ema([*snapshots, last["model_state"]], cfg.optim.ema_decay)
    _assert_same(last["ema_state"], expected)
    head = "head.weight"
    assert (last["ema_state"][head] - last["model_state"][head]).abs().max() > 1e-4  # the test can tell them apart
    assert (last["ema_state"][head] - snapshots[0][head]).abs().max() > 1e-4

    assert len(evaluated) == 3
    _assert_same(evaluated[-1], last["ema_state"])
    family, _, _ = load_checkpoint(coco_dirs["root"] / "run" / "last.pt")  # used by eval, predict and export
    _assert_same(family.model.state_dict(), last["ema_state"])


@pytest.mark.parametrize("grad_clip", [0.01, 0.0])
def test_grad_clip_bounds_the_update(toy_config_file, coco_dirs, snapshots, grad_clip):
    cfg = _with(load_config(toy_config_file), runtime={"eval_interval": 0},
                optim={"grad_clip": grad_clip, "momentum": 0.0, "weight_decay": 0.0})
    train(cfg)
    run = coco_dirs["root"] / "run"
    states = [*snapshots, read_checkpoint(run / "last.pt")["model_state"]]
    lrs = [json.loads(line)["lr"] for line in (run / "log.jsonl").read_text().splitlines()]
    trainable = [k for k in states[0] if "running" not in k and "num_batches" not in k]
    for before, after, lr in zip(states[:-1], states[1:], lrs, strict=True):
        grad_norm = sum(float(((after[k] - before[k]).double() ** 2).sum()) for k in trainable) ** 0.5 / lr
        if grad_clip:
            assert grad_norm == pytest.approx(grad_clip, rel=0.02)
        else:
            assert grad_norm > 0.05  # without clipping the gradients are clearly larger


def test_skipped_amp_update_leaves_ema_untouched_and_lr_on_the_iteration_index(
    toy_config_file, coco_dirs, snapshots, monkeypatch
):
    real_scaler = torch.amp.GradScaler
    monkeypatch.setattr(torch.amp, "GradScaler", lambda device, enabled: real_scaler("cpu", enabled=True, init_scale=8.0))
    skipped = (0, 4)
    cfg = load_config(toy_config_file)
    cfg = _with(cfg, runtime={"eval_interval": 0}, model={"params": {**cfg.model.params, "inf_grad_steps": list(skipped)}})
    train(cfg)
    run = coco_dirs["root"] / "run"
    last = read_checkpoint(run / "last.pt")
    states = [*snapshots, last["model_state"]]
    unchanged = [k for k in range(9) if torch.equal(states[k]["head.weight"], states[k + 1]["head.weight"])]
    assert tuple(unchanged) == skipped  # the scaler really skipped exactly these updates
    _assert_same(last["ema_state"], _expected_ema(states, cfg.optim.ema_decay, skipped))
    lrs = [json.loads(line)["lr"] for line in (run / "log.jsonl").read_text().splitlines()]
    assert lrs == [lr_at_step(s, cfg.optim.lr, 9, 2, cfg.optim.min_lr_ratio) for s in range(9)]


def test_failing_evaluation_does_not_lose_the_epoch(toy_config_file, coco_dirs, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(trainer, "evaluate", broken)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        train(_with(load_config(toy_config_file), runtime={"eval_interval": 2}))
    assert read_checkpoint(coco_dirs["root"] / "run" / "last.pt")["epoch"] == 2


@pytest.mark.parametrize("artefact", ["log.jsonl", "last.pt", "best.pt", "meta.json"])
def test_used_output_directory_is_refused(toy_config_file, coco_dirs, artefact):
    run = coco_dirs["root"] / "run"
    run.mkdir()
    (run / artefact).write_text("old")
    with pytest.raises(FileExistsError, match=artefact):
        train(load_config(toy_config_file))
    assert [p.name for p in run.iterdir()] == [artefact] and (run / artefact).read_text() == "old"


def test_overwrite_removes_the_earlier_run_only(toy_config_file, coco_dirs):
    run = coco_dirs["root"] / "run"
    run.mkdir()
    for name in ("log.jsonl", "last.pt", "best.pt", "meta.json", "subset_val.json", "notes.txt"):
        (run / name).write_text("old")
    cfg = _with(load_config(toy_config_file), runtime={"eval_interval": 0})

    broken = _with(cfg, model={"family": "no_such_family"})
    with pytest.raises(KeyError):
        train(broken, overwrite=True)
    assert (run / "last.pt").read_text() == "old"  # nothing is deleted when the new run cannot start

    train(cfg, overwrite=True)
    assert sorted(p.name for p in run.iterdir()) == ["config.toml", "last.pt", "log.jsonl", "meta.json", "notes.txt"]
    steps = [json.loads(line)["step"] for line in (run / "log.jsonl").read_text().splitlines()]
    assert steps == list(range(1, 10))


def test_unusable_input_size_touches_nothing(toy_config_file, coco_dirs):
    # 66 passes the config checks and the model build; only a forward pass rejects it
    run = coco_dirs["root"] / "run"
    train(_with(load_config(toy_config_file), optim={"epochs": 1}))
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    assert {"config.toml", "log.jsonl", "last.pt", "best.pt", "meta.json"} <= set(before)

    broken = _with(load_config(toy_config_file), data={"input_size": (64, 66)})
    with pytest.raises(ValueError, match="32"):
        train(broken, overwrite=True)
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before

    fresh = coco_dirs["root"] / "fresh"
    with pytest.raises(ValueError, match="32"):
        train(_with(broken, runtime={"output_dir": str(fresh)}))
    assert not fresh.exists()


def test_forward_check_leaves_the_model_unchanged():
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    before = _clone(model.state_dict())
    trainer._check_forward(model, (8, 12))
    assert all(m.training for m in model.modules())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_forward_check_runs_the_training_forward_on_a_copy():
    from toy_family import EVENTS, ToyModel

    model = ToyModel(num_classes=2, num_boxes=4, width=8)
    before = _clone(model.state_dict())
    EVENTS.clear()
    trainer._check_forward(model, (32, 64), takes_targets=True)
    assert EVENTS == [("model_targets", [1])]
    assert all(m.training for m in model.modules())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_model_receives_the_targets_in_training_only(toy_config_file, coco_dirs):
    from toy_family import EVENTS

    cfg = load_config(toy_config_file)
    EVENTS.clear()
    train(cfg)
    assert not [e for e in EVENTS if e[0] == "model_targets"]

    EVENTS.clear()
    train(_with(cfg, model={"params": {**cfg.model.params, "takes_targets": True}}), overwrite=True)
    calls = [e[1] for e in EVENTS if e[0] == "model_targets"]
    assert len(calls) == 1 + 9 and calls[0] == [1]  # the forward check, then one call per training step


def test_failing_training_forward_touches_nothing(toy_config_file, coco_dirs):
    run = coco_dirs["root"] / "run"
    run.mkdir()
    (run / "last.pt").write_text("old")
    cfg = load_config(toy_config_file)
    broken = _with(cfg, model={"params": {**cfg.model.params, "takes_targets": True, "fail_on_targets": True}})
    with pytest.raises(RuntimeError, match="training forward failed"):
        train(broken, overwrite=True)
    assert (run / "last.pt").read_text() == "old"


def test_failed_setup_leaves_no_run_directory(toy_config_file, coco_dirs):
    with pytest.raises(KeyError):
        train(_with(load_config(toy_config_file), model={"family": "no_such_family"}))
    assert not (coco_dirs["root"] / "run").exists()


def _state(run_dir):
    return read_checkpoint(run_dir / "last.pt")["model_state"]


def test_batch_transform_sees_every_training_batch_first(toy_config_file, coco_dirs):
    """Before the step hook of the criterion and before the model; once per training step and nowhere else."""
    from toy_family import EVENTS

    cfg = load_config(toy_config_file)
    params = {**cfg.model.params, "takes_targets": True, "batch_transform": "noise"}
    EVENTS.clear()
    train(_with(cfg, model={"params": params}))
    assert [e for e in EVENTS if e[0] == "batch_epoch"] == [("batch_epoch", epoch, 3) for epoch in range(3)]
    batches = [e for e in EVENTS if e[0] == "batch"]
    assert len(batches) == 9  # not in the forward check and not in the three evaluations
    assert all(shape == (2, 3, 64, 64) and device == "cpu" for _, shape, device, _ in batches)
    assert any(count > 1 for *_, counts in batches for count in counts)

    order = ("batch_epoch", "transform_epoch", "batch", "criterion_step", "model_targets")
    kinds = [e[0] for e in EVENTS if e[0] in order]
    assert kinds[0] == "model_targets"  # the forward check
    epoch = ["transform_epoch", "batch_epoch", *["batch", "criterion_step", "model_targets"] * 3]
    assert kinds[1:] == epoch * 3
    # The model gets what the transform returned: at most one box per image.
    seen = [e[1] for e in EVENTS if e[0] == "model_targets"][1:]
    assert seen == [[min(count, 1) for count in counts] for *_, counts in batches]


def test_batch_transform_changes_the_run_only_if_it_changes_the_batch(toy_config_file, coco_dirs):
    cfg = load_config(toy_config_file)
    root = coco_dirs["root"]
    for name, extra in (("none", {}), ("same", {"batch_transform": "record"}), ("noise", {"batch_transform": "noise"})):
        train(_with(cfg, model={"params": {**cfg.model.params, **extra}}, runtime={"output_dir": str(root / name)}))
    none, same, noise = (_state(root / name) for name in ("none", "same", "noise"))
    assert all(torch.equal(same[key], value) for key, value in none.items())
    assert any(not torch.equal(noise[key], value) for key, value in none.items())
    records = [json.loads(line) for line in (root / "same" / "log.jsonl").read_text().splitlines()]
    reference = [json.loads(line) for line in (root / "none" / "log.jsonl").read_text().splitlines()]
    assert [r.get("loss") for r in records] == [r.get("loss") for r in reference]


def test_families_without_a_batch_transform():
    from libretensor.models.registry import Family, build

    assert Family(model=None, criterion=None, postprocess=None).train_batch_transform is None
    for name in ("toy", "yolox", "rtmdet"):
        assert build(name, {}, 3).train_batch_transform is None
