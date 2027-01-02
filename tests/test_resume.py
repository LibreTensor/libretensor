"""Resuming an interrupted run from its last completed epoch."""

from __future__ import annotations

import dataclasses
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from helpers import Interrupted
from helpers import interrupt as _interrupt
from libretensor.cli import main
from libretensor.config import Config, load_config
from libretensor.data.coco import make_subset, write_subset
from libretensor.training import trainer
from libretensor.training.checkpoint import read_checkpoint
from libretensor.training.trainer import ResumeError, train


def _with(cfg: Config, **sections) -> Config:
    return dataclasses.replace(cfg, **{k: dataclasses.replace(getattr(cfg, k), **v) for k, v in sections.items()})


def _config(toy_config_file, out_dir, **sections) -> Config:
    runtime = {"output_dir": str(out_dir), **sections.pop("runtime", {})}
    return _with(load_config(toy_config_file), runtime=runtime, **sections)


def _records(out_dir):
    records = [json.loads(line) for line in (out_dir / "log.jsonl").read_text().splitlines()]
    for record in records:
        record.pop("images_per_s", None)
    return records


def _assert_same_run(resumed_dir, reference_dir):
    resumed, reference = read_checkpoint(resumed_dir / "last.pt"), read_checkpoint(reference_dir / "last.pt")
    assert (resumed["epoch"], resumed["step"]) == (reference["epoch"], reference["step"])
    for part in ("model_state", "ema_state"):
        assert all(torch.equal(resumed[part][k], reference[part][k]) for k in reference[part]), part
    buffers = [[s["momentum_buffer"] for s in c["optimizer_state"]["state"].values()] for c in (resumed, reference)]
    assert all(torch.equal(a, b) for a, b in zip(*buffers, strict=True))
    for key in ("ema_updates", "updates_applied", "best_ap", "metrics", "last_loss", "evaluated", "data"):
        assert resumed["train_state"][key] == reference["train_state"][key], key
    calls = [int(c["train_state"]["criterion_state"]["calls"]) for c in (resumed, reference)]
    assert calls == [reference["step"]] * 2  # the criterion's own state: one call per step
    assert _records(resumed_dir) == _records(reference_dir)
    best = [read_checkpoint(d / "best.pt") for d in (resumed_dir, reference_dir)]
    assert best[0]["epoch"] == best[1]["epoch"]
    assert all(torch.equal(best[0]["ema_state"][k], best[1]["ema_state"][k]) for k in best[1]["ema_state"])


# The toy run has 3 epochs of 3 steps, with an evaluation after each.
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize(
    "interruption, epochs_kept",
    [
        ({"at_step": 3}, 1),        # right after the first epoch and its evaluation
        ({"at_step": 4}, 1),        # in the middle of the second epoch: that epoch is repeated
        ({"at_step": 8}, 2),
        ({"at_evaluation": 2}, 2),  # last.pt of the second epoch exists, its evaluation does not
        ({"at_evaluation": 3}, 3),  # every epoch is trained; only the last evaluation is missing
        ({"at_second_save_of_epoch": 2}, 2),  # evaluated and logged, but last.pt does not say so yet
    ],
)
def test_resumed_run_equals_the_uninterrupted_one(
    toy_config_file, coco_dirs, monkeypatch, workers, interruption, epochs_kept
):
    reference_dir, out_dir = coco_dirs["root"] / "reference", coco_dirs["root"] / "resumed"
    reference = train(_config(toy_config_file, reference_dir, data={"workers": workers}))

    cfg = _config(toy_config_file, out_dir, data={"workers": workers})
    with monkeypatch.context() as patch:
        _interrupt(patch, **interruption)
        with pytest.raises(Interrupted):
            train(cfg)
    assert read_checkpoint(out_dir / "last.pt")["epoch"] == epochs_kept
    assert json.loads((out_dir / "meta.json").read_text())["ended"] is None

    summary = train(cfg, resume=True)
    assert summary["start_epoch"] == epochs_kept
    for key in ("steps", "epochs", "final_loss", "metrics", "best_ap"):
        assert summary[key] == reference[key], key
    _assert_same_run(out_dir, reference_dir)
    final = read_checkpoint(out_dir / "last.pt")["train_state"]
    assert final["evaluated"] is True and final["best_ap"] == summary["best_ap"] and final["metrics"] == summary["metrics"]
    assert json.loads((out_dir / "meta.json").read_text())["ended"] is not None


def test_run_can_be_resumed_more_than_once(toy_config_file, coco_dirs, monkeypatch):
    reference_dir, out_dir = coco_dirs["root"] / "reference", coco_dirs["root"] / "resumed"
    train(_config(toy_config_file, reference_dir))
    cfg = _config(toy_config_file, out_dir)
    for resume, at_step in ((False, 4), (True, 7)):
        with monkeypatch.context() as patch:
            _interrupt(patch, at_step=at_step)
            with pytest.raises(Interrupted):
                train(cfg, resume=resume)
    train(cfg, resume=True)
    _assert_same_run(out_dir, reference_dir)

    meta = json.loads((out_dir / "meta.json").read_text())
    assert [entry["epoch"] for entry in meta["resumed"]] == [1, 2]
    assert set(meta["resumed"][0]) >= {"at", "git_commit", "torch", "device_name"}
    assert meta["ended"] is not None and meta["duration_s"] > 0
    assert "resumed" not in json.loads((reference_dir / "meta.json").read_text())


def test_resume_accepts_a_change_of_machine_settings(toy_config_file, coco_dirs, monkeypatch):
    out_dir = coco_dirs["root"] / "run"
    with monkeypatch.context() as patch:
        _interrupt(patch, at_step=4)
        with pytest.raises(Interrupted):
            train(_config(toy_config_file, out_dir))
    summary = train(_config(toy_config_file, out_dir, data={"workers": 1}, runtime={"log_interval": 2}), resume=True)
    assert summary["steps"] == 9 and summary["start_epoch"] == 1
    steps = [r["step"] for r in _records(out_dir) if "loss" in r]
    assert steps == [1, 2, 3, 4, 6, 8, 9]  # every step of the first epoch, then every second one and the last


@pytest.mark.parametrize(
    "change, message",
    [
        ({"optim": {"lr": 0.01}}, r"optim\.lr: run 0\.05, config 0\.01"),
        ({"optim": {"epochs": 5}}, r"optim\.epochs"),
        ({"model": {"params": {"num_boxes": 4, "width": 16, "custom_transform": True}}}, r"model\.params"),
        ({"runtime": {"seed": 8}}, r"runtime\.seed"),
        ({"runtime": {"eval_interval": 2}}, r"runtime\.eval_interval"),
        ({"data": {"input_size": (96, 96)}}, r"data\.input_size"),
        ({"data": {"train_subset": "subset.json"}}, r"data\.train_subset"),
        ({"eval": {"max_det": 7}}, r"eval\.max_det"),
    ],
)
def test_resume_refuses_another_config_and_touches_nothing(toy_config_file, coco_dirs, monkeypatch, change, message):
    out_dir = coco_dirs["root"] / "run"
    with monkeypatch.context() as patch:
        _interrupt(patch, at_step=4)
        with pytest.raises(Interrupted):
            train(_config(toy_config_file, out_dir))
    before = {path.name: path.read_bytes() for path in out_dir.iterdir()}
    with pytest.raises(ResumeError, match=message):
        train(_config(toy_config_file, out_dir, **change), resume=True)
    assert {path.name: path.read_bytes() for path in out_dir.iterdir()} == before


def _without_stored_key(out_dir, section, key):
    """Rewrite ``last.pt`` as a run would have written it before the key existed."""
    checkpoint = read_checkpoint(out_dir / "last.pt")
    assert key in checkpoint["meta"]["config"][section]
    del checkpoint["meta"]["config"][section][key]
    torch.save(checkpoint, out_dir / "last.pt")


def test_resume_reads_a_key_that_the_run_did_not_have_as_its_default(toy_config_file, coco_dirs, monkeypatch):
    reference_dir, out_dir = coco_dirs["root"] / "reference", coco_dirs["root"] / "resumed"
    train(_config(toy_config_file, reference_dir))
    _interrupted_run(toy_config_file, out_dir, monkeypatch)
    _without_stored_key(out_dir, "optim", "warmup_shape")
    before = _files(out_dir)
    # The default is what the run trained with; another value is another config.
    with pytest.raises(ResumeError, match=r"optim\.warmup_shape: run 'linear', config 'quadratic'"):
        train(_config(toy_config_file, out_dir, optim={"warmup_shape": "quadratic"}), resume=True)
    assert _files(out_dir) == before
    summary = train(_config(toy_config_file, out_dir), resume=True)
    assert summary["start_epoch"] == 1 and summary["steps"] == 9
    _assert_same_run(out_dir, reference_dir)


def test_config_comparison_of_a_resumed_run():
    current = Config().to_dict()
    assert trainer._config_differences(current, current) == []
    older = {section: dict(values) for section, values in current.items()}
    del older["optim"]["warmup_shape"], older["optim"]["flat_epochs"], older["eval"]
    assert trainer._config_differences(older, current) == []
    changed = {**current, "optim": {**current["optim"], "warmup_shape": "quadratic", "flat_epochs": 2}}
    assert trainer._config_differences(older, changed) == [
        "  optim.flat_epochs: run 0, config 2", "  optim.warmup_shape: run 'linear', config 'quadratic'"]
    # A stored value still counts, and so does a key that the stored config has and this one lacks.
    assert trainer._config_differences(changed, current) == [
        "  optim.flat_epochs: run 2, config 0", "  optim.warmup_shape: run 'quadratic', config 'linear'"]
    unknown = {**current, "optim": {**current["optim"], "gone": 1}}
    assert trainer._config_differences(unknown, current) == ["  optim.gone: run 1, config None"]
    free = {**current, "data": {**current["data"], "workers": 9}, "runtime": {**current["runtime"], "device": "x"}}
    assert trainer._config_differences(current, free) == []


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("at_step", [3, 4, 8])
def test_resumed_run_with_a_batch_transform_equals_the_uninterrupted_one(
    toy_config_file, coco_dirs, monkeypatch, workers, at_step
):
    """The transform draws from the global generator in every step, and the model sees what it returns."""
    reference_dir, out_dir = coco_dirs["root"] / "reference", coco_dirs["root"] / "resumed"
    base = load_config(toy_config_file)
    model = {"params": {**base.model.params, "batch_transform": "noise", "takes_targets": True}}
    plain = train(_config(toy_config_file, coco_dirs["root"] / "plain", data={"workers": workers}))
    reference = train(_config(toy_config_file, reference_dir, data={"workers": workers}, model=model))
    assert reference["final_loss"] != plain["final_loss"]  # the transform does change the run
    cfg = _config(toy_config_file, out_dir, data={"workers": workers}, model=model)
    with monkeypatch.context() as patch:
        _interrupt(patch, at_step=at_step)
        with pytest.raises(Interrupted):
            train(cfg)
    summary = train(cfg, resume=True)
    assert summary["start_epoch"] == at_step // 3
    for key in ("steps", "final_loss", "metrics", "best_ap"):
        assert summary[key] == reference[key], key
    _assert_same_run(out_dir, reference_dir)


def test_resume_refuses_what_it_cannot_continue(toy_config_file, coco_dirs, monkeypatch):
    out_dir = coco_dirs["root"] / "run"
    cfg = _config(toy_config_file, out_dir)
    with pytest.raises(FileNotFoundError, match="nothing to resume"):
        train(cfg, resume=True)
    assert not out_dir.exists()

    with monkeypatch.context() as patch:  # interrupted in the first epoch: no checkpoint yet
        _interrupt(patch, at_step=1)
        with pytest.raises(Interrupted):
            train(cfg)
    with pytest.raises(FileNotFoundError, match="nothing to resume"):
        train(cfg, resume=True)

    with pytest.raises(ResumeError, match="exclude each other"):
        train(cfg, resume=True, overwrite=True)

    train(cfg, overwrite=True)
    with pytest.raises(ResumeError, match=r"complete \(3 of 3 epochs\)"):
        train(cfg, resume=True)

    checkpoint = read_checkpoint(out_dir / "last.pt")
    checkpoint.update(train_state=None, epoch=2, step=6)  # as written without a training state
    torch.save(checkpoint, out_dir / "last.pt")
    with pytest.raises(ResumeError, match="holds no training state"):
        train(cfg, resume=True)


def _interrupted_run(toy_config_file, out_dir, monkeypatch, **sections):
    with monkeypatch.context() as patch:
        _interrupt(patch, at_step=4)
        with pytest.raises(Interrupted):
            train(_config(toy_config_file, out_dir, **sections))
    return {path.name: path.read_bytes() for path in out_dir.iterdir()}


def _files(out_dir):
    return {path.name: path.read_bytes() for path in out_dir.iterdir()}


def test_resume_refuses_other_images(toy_config_file, coco_dirs, monkeypatch):
    out_dir = coco_dirs["root"] / "run"
    before = _interrupted_run(toy_config_file, out_dir, monkeypatch)
    # another data set with the same classes and the same number of images
    other = {"train_ann": str(coco_dirs["val_ann"]), "train_images": str(coco_dirs["val_images"])}
    with pytest.raises(ResumeError, match="the training images differ"):
        train(_config(toy_config_file, out_dir, data=other), resume=True)
    # validation data that the run had is gone, or differs
    with pytest.raises(ResumeError, match="the validation images differ"):
        train(_config(toy_config_file, out_dir, data={"val_ann": None, "val_images": None}), resume=True)
    other = {"val_ann": str(coco_dirs["train_ann"]), "val_images": str(coco_dirs["train_images"])}
    with pytest.raises(ResumeError, match="the validation images differ"):
        train(_config(toy_config_file, out_dir, data=other), resume=True)
    assert _files(out_dir) == before


def test_resume_refuses_a_changed_subset_file(toy_config_file, coco_dirs, monkeypatch):
    out_dir, subset = coco_dirs["root"] / "run", coco_dirs["root"] / "subset.json"
    write_subset(make_subset(coco_dirs["train_ann"], 4, 1), subset)
    before = _interrupted_run(toy_config_file, out_dir, monkeypatch, data={"train_subset": str(subset)})
    write_subset(make_subset(coco_dirs["train_ann"], 4, 2), subset)  # same path, same count, other images
    with pytest.raises(ResumeError, match="the training images differ"):
        train(_config(toy_config_file, out_dir, data={"train_subset": str(subset)}), resume=True)
    assert _files(out_dir) == before


def test_resume_refuses_other_classes(toy_config_file, coco_dirs, monkeypatch):
    out_dir = coco_dirs["root"] / "run"
    before = _interrupted_run(toy_config_file, out_dir, monkeypatch)
    annotations = json.loads(coco_dirs["train_ann"].read_text())
    annotations["categories"][0]["name"] += "-renamed"
    renamed = coco_dirs["root"] / "renamed.json"
    renamed.write_text(json.dumps(annotations))
    with pytest.raises(ResumeError, match="the classes of the training data differ"):
        train(_config(toy_config_file, out_dir, data={"train_ann": str(renamed)}), resume=True)
    assert _files(out_dir) == before


def test_resume_refuses_another_epoch_length_and_another_precision(toy_config_file, coco_dirs, monkeypatch):
    out_dir = coco_dirs["root"] / "run"
    _interrupted_run(toy_config_file, out_dir, monkeypatch)
    original = read_checkpoint(out_dir / "last.pt")

    torch.save({**original, "step": 2}, out_dir / "last.pt")  # an epoch of the run had another number of steps
    with pytest.raises(ResumeError, match="the training data or the batch size changed"):
        train(_config(toy_config_file, out_dir), resume=True)

    torch.save({**original, "meta": {**original["meta"], "amp": True}}, out_dir / "last.pt")
    with pytest.raises(ResumeError, match="mixed precision was on in the run and would be off on cpu"):
        train(_config(toy_config_file, out_dir), resume=True)


def test_resume_survives_damaged_records(toy_config_file, coco_dirs, monkeypatch):
    reference_dir, out_dir = coco_dirs["root"] / "reference", coco_dirs["root"] / "resumed"
    train(_config(toy_config_file, reference_dir))
    _interrupted_run(toy_config_file, out_dir, monkeypatch)
    (out_dir / "meta.json").write_text('{"seed": 7, "star')  # cut off while being written
    with open(out_dir / "log.jsonl", "a") as log:
        log.write('{"step": 4, "epo')  # a record cut off by the interruption
    train(_config(toy_config_file, out_dir), resume=True)
    _assert_same_run(out_dir, reference_dir)
    meta, reference = (json.loads((d / "meta.json").read_text()) for d in (out_dir, reference_dir))
    assert [entry["epoch"] for entry in meta.pop("resumed")] == [1]
    assert set(meta) == set(reference) and meta["seed"] == 7 and meta["ended"] is not None


def test_resume_refuses_a_checkpoint_without_the_image_fingerprint(toy_config_file, coco_dirs, monkeypatch):
    out_dir = coco_dirs["root"] / "run"
    _interrupted_run(toy_config_file, out_dir, monkeypatch)
    checkpoint = read_checkpoint(out_dir / "last.pt")
    del checkpoint["train_state"]["data"]
    torch.save(checkpoint, out_dir / "last.pt")
    with pytest.raises(ResumeError, match="does not say which images"):
        train(_config(toy_config_file, out_dir), resume=True)


def test_metrics_of_an_earlier_evaluation_are_kept(toy_config_file, coco_dirs, monkeypatch):
    out_dir = coco_dirs["root"] / "run"
    cfg = _config(toy_config_file, out_dir, optim={"epochs": 4}, runtime={"eval_interval": 2})
    for resume, at_step in ((False, 7), (True, 10)):  # in the third epoch, then in the fourth
        with monkeypatch.context() as patch:
            _interrupt(patch, at_step=at_step)
            with pytest.raises(Interrupted):
                train(cfg, resume=resume)
    checkpoint = read_checkpoint(out_dir / "last.pt")  # end of the third epoch, which has no evaluation
    evaluations = [r["eval"] for r in _records(out_dir) if "eval" in r]
    assert checkpoint["epoch"] == 3 and len(evaluations) == 1
    assert checkpoint["train_state"]["metrics"] == evaluations[0]
    assert checkpoint["train_state"]["best_ap"] == evaluations[0]["AP"]


def test_cli_resume(toy_config_file, coco_dirs, monkeypatch, capsys):
    arguments = ["train", "--config", str(toy_config_file)]
    with pytest.raises(SystemExit, match="nothing to resume"):
        main([*arguments, "--resume"])
    with pytest.raises(SystemExit, match="exclude each other"):
        main([*arguments, "--resume", "--overwrite"])
    with monkeypatch.context() as patch:
        _interrupt(patch, at_step=4)
        with pytest.raises(Interrupted):
            main(arguments)
    capsys.readouterr()
    assert main([*arguments, "--resume"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["steps"] == 9 and summary["start_epoch"] == 1
    with pytest.raises(SystemExit, match="is complete"):
        main([*arguments, "--resume"])


def test_cli_resume_reports_other_errors_in_full(toy_config_file, coco_dirs, monkeypatch):
    arguments = ["train", "--config", str(toy_config_file)]
    with monkeypatch.context() as patch:
        _interrupt(patch, at_step=4)
        with pytest.raises(Interrupted):
            main(arguments)

    def broken(*args, **kwargs):
        raise ValueError("a failure inside the run")

    monkeypatch.setattr(trainer, "evaluate", broken)
    with pytest.raises(ValueError, match="a failure inside the run"):  # not turned into a one-line exit
        main([*arguments, "--resume"])


def test_random_generators_survive_a_checkpoint(tmp_path):
    def draw(generator):
        return (
            random.random(),
            float(np.random.standard_normal()),  # the value cached by the draw before the checkpoint
            float(torch.rand(())),
            float(torch.rand((), generator=generator)),
        )

    generator, device = torch.Generator().manual_seed(3), torch.device("cpu")
    trainer.seed_everything(5)
    np.random.standard_normal()  # leaves a cached second value in the NumPy state
    torch.save({"rng": trainer._rng_state(generator, device)}, tmp_path / "rng.pt")
    expected = draw(generator)

    trainer.seed_everything(6)
    generator.manual_seed(4)
    assert draw(generator) != expected
    state = torch.load(tmp_path / "rng.pt", weights_only=True)["rng"]
    trainer._restore_rng(state, generator, device)
    assert draw(generator) == expected


def test_duration_covers_every_part_of_the_run(toy_config_file, coco_dirs, monkeypatch):
    out_dir = coco_dirs["root"] / "run"
    cfg = _config(toy_config_file, out_dir)
    with monkeypatch.context() as patch:
        _interrupt(patch, at_step=4)
        with pytest.raises(Interrupted):
            train(cfg)
    checkpoint = read_checkpoint(out_dir / "last.pt")
    assert 0 < checkpoint["train_state"]["elapsed_s"] < 1000
    checkpoint["train_state"]["elapsed_s"] = 1000.0
    torch.save(checkpoint, out_dir / "last.pt")
    train(cfg, resume=True)
    assert 1000 < json.loads((out_dir / "meta.json").read_text())["duration_s"] < 2000
    assert 1000 < read_checkpoint(out_dir / "last.pt")["train_state"]["elapsed_s"] < 2000


@pytest.mark.parametrize("name", ["yolox", "rtmdet", "rtdetrv2", "dfine"])
def test_model_families_resume_to_the_same_weights(coco_dirs, monkeypatch, name, workers=2):
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / f"{name}_smoke_overfit.toml")
    data = dataclasses.replace(
        cfg.data, input_size=(64, 64), workers=workers, train_subset=None, val_subset=None,
        **{k: str(coco_dirs[k]) for k in ("train_ann", "train_images", "val_ann", "val_images")},
    )
    optim = dataclasses.replace(cfg.optim, epochs=3, batch_size=2, warmup_steps=2, warmup_epochs=0, flat_epochs=0,
                                final_constant_epochs=0)
    model = dataclasses.replace(cfg.model, params={**cfg.model.params, "final_epochs": 1})
    states = {}
    for run in ("reference", "resumed"):
        runtime = dataclasses.replace(cfg.runtime, device="cpu", eval_interval=1, output_dir=str(coco_dirs["root"] / run))
        run_cfg = dataclasses.replace(cfg, data=data, optim=optim, model=model, runtime=runtime)
        if run == "resumed":
            with monkeypatch.context() as patch:
                _interrupt(patch, at_step=5)
                with pytest.raises(Interrupted):
                    train(run_cfg)
            assert train(run_cfg, resume=True)["start_epoch"] == 1
        else:
            train(run_cfg)
        states[run] = read_checkpoint(coco_dirs["root"] / run / "last.pt")
    assert states["resumed"]["step"] == states["reference"]["step"] == 9
    for part in ("model_state", "ema_state"):
        for key, value in states["reference"][part].items():
            assert torch.equal(states["resumed"][part][key], value), (part, key)


def test_data_fingerprint_tells_images_and_their_order_apart():
    def fingerprint(train_ids, val_ids=None):
        datasets = [None if ids is None else SimpleNamespace(image_ids=ids) for ids in (train_ids, val_ids)]
        return trainer._data_fingerprint(*datasets)

    assert fingerprint([1, 2, 3]) == fingerprint([1, 2, 3]) and fingerprint([1, 2, 3])["val"] is None
    assert fingerprint([1, 2, 3])["train"] != fingerprint([3, 2, 1])["train"]  # the loader shuffles positions
    assert fingerprint([1, 23])["train"] != fingerprint([12, 3])["train"]
    assert fingerprint([1], [2])["val"] != fingerprint([1], [3])["val"]
