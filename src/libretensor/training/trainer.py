"""Family-independent training loop: schedule, EMA, logging, evaluation, checkpoints."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import random
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import libretensor
from libretensor.config import Config, OptimConfig, dump_config
from libretensor.data.coco import CocoDetection, load_subset
from libretensor.data.collate import collate, ensure_open_file_headroom, targets_to_device
from libretensor.data.transforms import default_eval_transform, default_train_transform
from libretensor.evaluation.coco_eval import evaluate
from libretensor.models.registry import build
from libretensor.training.checkpoint import read_checkpoint, save_checkpoint

_NORM_TYPES = (nn.modules.batchnorm._NormBase, nn.GroupNorm, nn.LayerNorm)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (all devices)."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def _seed_worker(worker_id: int) -> None:
    # torch seeds itself and ``random`` per worker; derive the NumPy seed from it.
    np.random.seed(torch.initial_seed() % 2**32)


def lr_at_step(
    step: int,
    base_lr: float,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
    schedule: str = "cosine",
    final_constant_steps: int = 0,
    flat_steps: int = 0,
    warmup_shape: str = "linear",
) -> float:
    """Learning rate used for optimizer step ``step`` (0-based).

    Linear warm-up ``base_lr * (step + 1) / warmup_steps``, then ``base_lr`` until
    step ``flat_steps`` (counted from step 0), then half a cosine down to
    ``base_lr * min_lr_ratio`` at the last step. With ``final_constant_steps`` the
    cosine ends that many steps before the end of the run and the lr stays at the
    minimum. ``schedule="constant"`` keeps ``base_lr`` after the warm-up.
    ``warmup_shape="quadratic"`` makes the warm-up ``base_lr * ((step + 1) / warmup_steps) ** 2``.
    """
    if step < warmup_steps:
        if warmup_shape == "quadratic":
            return base_lr * ((step + 1) / warmup_steps) ** 2
        return base_lr * (step + 1) / warmup_steps
    if schedule == "constant":
        return base_lr
    cosine_end = total_steps - final_constant_steps if final_constant_steps > 0 else total_steps - 1
    if final_constant_steps > 0 and step >= cosine_end:
        return base_lr * min_lr_ratio
    cosine_start = max(warmup_steps, flat_steps)
    if step < cosine_start:
        return base_lr
    span = max(cosine_end - cosine_start, 1)
    progress = min((step - cosine_start) / span, 1.0)
    min_lr = base_lr * min_lr_ratio
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model: nn.Module, cfg: OptimConfig) -> torch.optim.Optimizer:
    """SGD or AdamW; normalisation layers and biases (group 1) get no weight decay."""
    no_decay_ids = {id(p) for m in model.modules() if isinstance(m, _NORM_TYPES) for p in m.parameters(recurse=False)}
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in no_decay_ids or name.rsplit(".", 1)[-1] == "bias":
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.nesterov)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.momentum, 0.999))
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


class ModelEMA:
    """Exponential moving average of a model's weights.

    ``module`` is an eval-mode copy whose floating-point state follows
    ``ema = d * ema + (1 - d) * model`` with ``d = min(decay, (1 + n) / (10 + n))``
    after ``n`` updates, so that the random initialisation fades quickly.
    Non-float buffers are copied.
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.module = copy.deepcopy(model).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        source = model.state_dict()
        for name, value in self.module.state_dict().items():
            if value.dtype.is_floating_point:
                value.mul_(d).add_(source[name], alpha=1 - d)
            else:
                value.copy_(source[name])


def _notify(obj: Any, hook: str, *args: Any) -> None:
    """Call ``obj.<hook>(*args)`` if it exists."""
    if hasattr(obj, hook):
        getattr(obj, hook)(*args)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _environment(device: torch.device) -> dict[str, Any]:
    cuda = device.type == "cuda"
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),  # a plain str, not a TorchVersion, for the checkpoint
        "cuda": torch.version.cuda if cuda else None,
        "package": libretensor.__version__,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if cuda else (platform.processor() or platform.machine()),
    }


_RUN_ARTEFACTS = ("log.jsonl", "last.pt", "best.pt", "meta.json")  # their presence marks a used directory
_SUBSET_COPIES = {"train": "subset_train.json", "val": "subset_val.json"}
# A resumed run may change these: where the data and the run are, and how the machine is used.
_FREE_ON_RESUME = {
    "data": ("train_ann", "train_images", "val_ann", "val_images", "workers"),
    "runtime": ("device", "output_dir", "log_interval"),
}


class ResumeError(ValueError):
    """The run in the output directory cannot be continued with this config, data or machine."""


def _data_fingerprint(train_set: CocoDetection, val_set: CocoDetection | None) -> dict[str, Any]:
    """Which images a run trains and evaluates on, in order; independent of where the files are."""

    def digest(dataset: CocoDetection | None) -> str | None:
        if dataset is None:
            return None
        return hashlib.sha256(",".join(str(i) for i in dataset.image_ids).encode()).hexdigest()

    return {"train": digest(train_set), "val": digest(val_set)}


def _write_json(path: Path, content: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _rng_state(loader_generator: torch.Generator, device: torch.device) -> dict[str, Any]:
    """State of every random generator the loop draws from, as tensors and plain values."""
    version, internal, gauss = random.getstate()
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": [version, list(internal), gauss],
        "numpy": [name, keys.tolist(), int(pos), int(has_gauss), float(cached)],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "loader": loader_generator.get_state(),
    }


def _restore_rng(state: dict[str, Any], loader_generator: torch.Generator, device: torch.device) -> None:
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["cuda"])
        else:
            warnings.warn(
                "the number of CUDA devices differs from that of the run; the state of their random generators "
                "is not restored",
                stacklevel=3,
            )
    loader_generator.set_state(state["loader"])


def _config_differences(stored: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Settings in which a resumed run may not differ from the run it continues.

    A key that the stored config lacks counts as its default, so that a run started before
    the key existed can be continued. This does not cover the keys inside ``model.params``,
    whose defaults only the family knows: a key added there is reported as a difference.
    """
    defaults = Config().to_dict()
    lines = []
    for section in sorted(set(stored) | set(current)):
        old, new = {**defaults.get(section, {}), **stored.get(section, {})}, current.get(section, {})
        for key in sorted(set(old) | set(new)):
            if key in _FREE_ON_RESUME.get(section, ()) or old.get(key) == new.get(key):
                continue
            lines.append(f"  {section}.{key}: run {old.get(key)!r}, config {new.get(key)!r}")
    return lines


def _keep_log_up_to(path: Path, step: int, evaluated: bool) -> None:
    """Drop the log records written after the checkpoint that a run resumes from."""
    kept = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue  # a line cut off by the interruption
            if record["step"] < step or (record["step"] == step and (evaluated or "eval" not in record)):
                kept.append(line + "\n")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(kept), encoding="utf-8")
    tmp.replace(path)


@torch.no_grad()
def _check_forward(model: nn.Module, input_size: tuple[int, int], takes_targets: bool = False) -> None:
    """Let ``model`` reject an unsupported ``input_size``; eval mode keeps its buffers unchanged.

    A model that takes the targets also runs its training forward once, on a copy
    (the call would update normalisation statistics), with one box in the centre.
    """
    images = torch.zeros(1, 3, *input_size)
    model.eval()
    model(images)
    model.train()
    if takes_targets:
        height, width = input_size
        box = torch.tensor([[width / 4, height / 4, 3 * width / 4, 3 * height / 4]])
        target = {"boxes": box, "labels": torch.zeros(1, dtype=torch.int64)}
        copy.deepcopy(model)(images, [target])


def _check_output_dir(out_dir: Path) -> None:
    found = [name for name in _RUN_ARTEFACTS if (out_dir / name).exists()]
    if found:
        raise FileExistsError(
            f"output directory {out_dir} already contains a run ({', '.join(found)}); "
            "choose another directory or pass --overwrite (train(..., overwrite=True)) to delete that run"
        )


def train(
    cfg: Config,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Train the family named in ``cfg`` and return a summary.

    Writes into ``cfg.runtime.output_dir``: ``config.toml`` (resolved config),
    copies of the subset files, ``meta.json``, ``log.jsonl``, ``last.pt`` and,
    when evaluation runs, ``best.pt`` (highest AP). The returned dict has
    ``output_dir``, ``steps``, ``epochs``, ``final_loss``, ``metrics`` (last
    evaluation or ``None``), ``best_ap`` and ``start_epoch`` (0 unless resumed).

    ``progress``, when given, is called with one line of text per logged step
    and per evaluation.

    A directory that already holds a run raises ``FileExistsError`` unless
    ``overwrite`` is true. That run's files are then deleted, but only once data
    and model are set up and the model accepts the configured input size.

    ``resume`` continues the run in that directory from its ``last.pt``, i.e. from
    the end of the last completed epoch: weights, optimizer, EMA, gradient scaler,
    best AP and the random generators are restored, and an evaluation that the
    interruption prevented is run first. The config must be the one the run was
    started with, except for the data paths, ``data.workers``, ``runtime.device``,
    ``runtime.output_dir`` and ``runtime.log_interval``, and the images, the
    classes and the use of mixed precision must be those of the run; anything else
    raises ``ResumeError`` (a ``ValueError``) before a file is touched. Without a
    ``last.pt``, which is first written at the end of the first epoch, it raises
    ``FileNotFoundError``. The work of the interrupted epoch is repeated.
    ``meta.json`` lists every resumption under ``resumed``.
    """
    data, optim = cfg.data, cfg.optim
    if not data.train_ann or not data.train_images:
        raise ValueError("data.train_ann and data.train_images are required for training")
    started, start_time = _now(), time.time()
    seed_everything(cfg.runtime.seed)
    device = torch.device(cfg.runtime.device)
    out_dir = Path(cfg.runtime.output_dir)
    if resume and overwrite:
        raise ResumeError("resume and overwrite exclude each other")
    previous = None
    if resume:
        if not (out_dir / "last.pt").exists():
            raise FileNotFoundError(
                f"nothing to resume in {out_dir}: there is no last.pt, which is first written at the end of the "
                "first epoch; start the run again (with overwrite if the directory holds its remains)"
            )
        previous = read_checkpoint(out_dir / "last.pt")
        state = previous.get("train_state")
        if state is None:
            raise ResumeError(f"{out_dir / 'last.pt'} holds no training state and cannot be resumed")
        differences = _config_differences(previous["meta"]["config"], cfg.to_dict())
        if differences:
            raise ResumeError("the config differs from the one the run was started with\n" + "\n".join(differences))
        if previous["epoch"] >= optim.epochs and state["evaluated"]:
            raise ResumeError(f"the run in {out_dir} is complete ({previous['epoch']} of {optim.epochs} epochs)")
    elif not overwrite:
        _check_output_dir(out_dir)

    subsets: dict[str, Any] = {}
    subset_bytes: dict[str, bytes] = {}
    for split, subset_file in (("train", data.train_subset), ("val", data.val_subset)):
        if subset_file:
            subset_bytes[split] = Path(subset_file).read_bytes()
            info = load_subset(subset_file)
            subsets[split] = {k: info[k] for k in ("source", "seed", "count")}

    train_set = CocoDetection(data.train_ann, data.train_images, subset_file=data.train_subset)
    class_map = train_set.class_map
    if previous is not None and previous["class_map"] != class_map.to_dict():
        raise ResumeError("the classes of the training data differ from those of the run")
    family = build(cfg.model.family, cfg.model.params, class_map.num_classes)
    train_transform = (family.train_transform or default_train_transform)(data)
    train_set.transform = train_transform
    _notify(train_transform, "bind", train_set)
    batch_transform = family.train_batch_transform

    val_set = None
    if data.val_ann and data.val_images and cfg.runtime.eval_interval > 0:
        val_set = CocoDetection(
            data.val_ann, data.val_images, class_map, data.val_subset, default_eval_transform(data)
        )

    fingerprint = _data_fingerprint(train_set, val_set)
    use_amp = optim.amp and device.type == "cuda"
    if previous is not None:
        stored = previous["train_state"].get("data")
        if stored is None:
            raise ResumeError(f"{out_dir / 'last.pt'} does not say which images the run used and cannot be resumed")
        for split, what in (("train", "training"), ("val", "validation")):
            if stored[split] != fingerprint[split]:
                raise ResumeError(f"the {what} images differ from those of the run")
        if previous["meta"]["amp"] != use_amp:
            raise ResumeError(
                f"mixed precision was {'on' if previous['meta']['amp'] else 'off'} in the run and would be "
                f"{'on' if use_amp else 'off'} on {device}"
            )

    _check_forward(family.model, data.input_size, family.model_takes_targets)  # before anything is deleted or created
    model, criterion = family.model.to(device), family.criterion.to(device)
    optimizer = build_optimizer(model, optim)
    ema = ModelEMA(model, optim.ema_decay) if optim.ema else None
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    updates_applied = 0  # the scaler skips optimizer.step() when gradients are not finite

    def count_update(*_: Any) -> None:
        nonlocal updates_applied
        updates_applied += 1

    optimizer.register_step_post_hook(count_update)

    if data.workers > 0:
        ensure_open_file_headroom()
    loader_generator = torch.Generator().manual_seed(cfg.runtime.seed)
    # The workers start anew in every epoch and so see the phase that on_epoch_start gave the transform:
    # persistent workers must stay off.
    loader = DataLoader(
        train_set,
        batch_size=optim.batch_size,
        shuffle=True,
        drop_last=len(train_set) >= optim.batch_size,
        num_workers=data.workers,
        collate_fn=collate,
        generator=loader_generator,
        worker_init_fn=_seed_worker,
        pin_memory=device.type == "cuda",
    )
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * optim.epochs
    warmup_steps = min(optim.warmup_steps or round(optim.warmup_epochs * steps_per_epoch), total_steps)
    final_constant_steps = min(optim.final_constant_epochs * steps_per_epoch, total_steps)
    flat_steps = optim.flat_epochs * steps_per_epoch

    start_epoch, step, best_ap, metrics, last_loss, elapsed_before = 0, 0, -1.0, None, float("nan"), 0.0
    pending_evaluation = False
    if previous is not None:
        state = previous["train_state"]
        start_epoch, step = previous["epoch"], previous["step"]
        if step != start_epoch * steps_per_epoch:
            raise ResumeError(
                f"the run made {step} steps in {start_epoch} epochs, but an epoch now has {steps_per_epoch} steps; "
                "the training data or the batch size changed"
            )
        model.load_state_dict(previous["model_state"])
        criterion.load_state_dict(state["criterion_state"])
        optimizer.load_state_dict(previous["optimizer_state"])
        if ema:
            ema.module.load_state_dict(previous["ema_state"])
            ema.updates = state["ema_updates"]
        if use_amp:
            scaler.load_state_dict(state["scaler_state"])
        updates_applied = state["updates_applied"]
        best_ap, metrics, last_loss = state["best_ap"], state["metrics"], state["last_loss"]
        elapsed_before, pending_evaluation = state["elapsed_s"], not state["evaluated"]
        rng_state = state["rng"]
        previous = {"meta": previous["meta"]}  # the weights are loaded; do not hold a second copy during the run

    out_dir.mkdir(parents=True, exist_ok=True)
    if previous is not None:
        try:
            meta: dict[str, Any] = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {k: v for k, v in previous["meta"].items() if k != "config"}
        meta.update(ended=None, duration_s=None)
        meta.setdefault("resumed", []).append(
            {"at": started, "epoch": start_epoch, "git_commit": _git_commit(), "amp": use_amp, **_environment(device)}
        )
        _keep_log_up_to(out_dir / "log.jsonl", step, not pending_evaluation)
    else:
        if overwrite:
            for name in (*_RUN_ARTEFACTS, *_SUBSET_COPIES.values()):
                (out_dir / name).unlink(missing_ok=True)
        dump_config(cfg, out_dir / "config.toml")
        for split, content in subset_bytes.items():
            (out_dir / _SUBSET_COPIES[split]).write_bytes(content)
        meta = {
            "seed": cfg.runtime.seed,
            "started": started,
            "ended": None,
            "duration_s": None,
            "git_commit": _git_commit(),
            "amp": use_amp,
            "subsets": subsets,
            **_environment(device),
        }
    _write_json(out_dir / "meta.json", meta)
    checkpoint_meta = {**meta, "config": cfg.to_dict()}

    def save(name: str, epochs_done: int, evaluated: bool) -> None:
        train_state = {
            "ema_updates": ema.updates if ema else 0,
            "scaler_state": scaler.state_dict(),
            "criterion_state": criterion.state_dict(),
            "updates_applied": updates_applied,
            "best_ap": best_ap,
            "metrics": metrics,
            "last_loss": last_loss,
            "elapsed_s": elapsed_before + time.time() - start_time,
            "evaluated": evaluated,  # false: the evaluation due after this epoch has not finished
            "data": fingerprint,
            "rng": _rng_state(loader_generator, device),
        }
        save_checkpoint(
            out_dir / name,
            family=cfg.model.family,
            model_cfg=cfg.model.params,
            class_map=class_map,
            model=model,
            ema_model=ema.module if ema else None,
            optimizer=optimizer,
            step=step,
            epoch=epochs_done,
            meta=checkpoint_meta,
            train_state=train_state,
        )

    report = progress or (lambda line: None)
    with open(out_dir / "log.jsonl", "a" if previous is not None else "w", encoding="utf-8") as log:

        def write_log(record: dict[str, Any]) -> None:
            log.write(json.dumps(record) + "\n")
            log.flush()

        def end_epoch(epochs_done: int, saved: bool = False) -> None:
            """Save ``last.pt``, evaluate when due, and save again with the result."""
            nonlocal best_ap, metrics
            due = val_set is not None and (
                epochs_done % cfg.runtime.eval_interval == 0 or epochs_done == optim.epochs
            )
            if not saved:
                save("last.pt", epochs_done, not due)  # first, so that a failing evaluation does not lose the epoch
            if not due:
                return
            metrics = evaluate(
                ema.module if ema else model,
                family.postprocess,
                val_set,
                class_map,
                device,
                batch_size=optim.batch_size,
                workers=data.workers,
                score_thr=cfg.eval.score_thr,
                nms_iou=cfg.eval.nms_iou,
                max_det=cfg.eval.max_det,
            )
            write_log({"step": step, "epoch": epochs_done - 1, "eval": metrics})
            report(
                f"epoch {epochs_done}/{optim.epochs}  "
                f"AP {metrics['AP']:.3f}  AP50 {metrics['AP50']:.3f}  AP75 {metrics['AP75']:.3f}"
            )
            if metrics["AP"] > best_ap:
                best_ap = metrics["AP"]
                save("best.pt", epochs_done, True)
            save("last.pt", epochs_done, True)

        if previous is not None:
            _restore_rng(rng_state, loader_generator, device)
            if pending_evaluation:
                end_epoch(start_epoch, saved=True)

        for epoch in range(start_epoch, optim.epochs):
            _notify(criterion, "on_epoch_start", epoch, optim.epochs)
            _notify(train_transform, "on_epoch_start", epoch, optim.epochs)
            _notify(batch_transform, "on_epoch_start", epoch, optim.epochs)
            model.train()
            criterion.train()
            tick, images_seen = time.time(), 0
            for images, targets in loader:
                if batch_transform is not None:
                    images, targets = batch_transform(images, targets)
                lr = lr_at_step(
                    step, optim.lr, total_steps, warmup_steps, optim.min_lr_ratio, optim.schedule,
                    final_constant_steps, flat_steps, optim.warmup_shape,
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                _notify(criterion, "on_step", step, total_steps)
                images = images.to(device, non_blocking=True)
                targets = targets_to_device(targets, device)

                with torch.amp.autocast(device.type, enabled=use_amp):
                    raw = model(images, targets) if family.model_takes_targets else model(images)
                    losses = criterion(raw, targets)
                loss = losses["loss"]
                if not torch.isfinite(loss):
                    values = {k: float(v.detach()) for k, v in losses.items()}
                    raise FloatingPointError(f"non-finite loss at step {step} (epoch {epoch}): {values}")

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if optim.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), optim.grad_clip)
                updates_before = updates_applied
                scaler.step(optimizer)
                scaler.update()
                if ema and updates_applied > updates_before:
                    ema.update(model)

                step += 1
                images_seen += images.shape[0]
                last_loss = float(loss.detach())
                if step % cfg.runtime.log_interval == 0 or step == total_steps:
                    elapsed = max(time.time() - tick, 1e-9)
                    write_log(
                        {
                            "step": step,
                            "epoch": epoch,
                            "lr": lr,
                            **{k: float(v.detach()) for k, v in losses.items()},
                            "images_per_s": images_seen / elapsed,
                        }
                    )
                    report(
                        f"epoch {epoch + 1}/{optim.epochs}  step {step}/{total_steps}  loss {last_loss:.4f}  "
                        f"lr {lr:.2e}  {images_seen / elapsed:.0f} img/s"
                    )
                    tick, images_seen = time.time(), 0

            end_epoch(epoch + 1)

    meta["ended"] = _now()
    meta["duration_s"] = round(elapsed_before + time.time() - start_time, 3)
    _write_json(out_dir / "meta.json", meta)
    return {
        "output_dir": str(out_dir),
        "steps": step,
        "epochs": optim.epochs,
        "final_loss": last_loss,
        "metrics": metrics,
        "best_ap": best_ap if metrics is not None else None,
        "start_epoch": start_epoch,
    }
