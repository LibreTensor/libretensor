"""Family-independent training loop: schedule, EMA, logging, evaluation, checkpoints."""

from __future__ import annotations

import copy
import json
import math
import platform
import random
import subprocess
import time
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
from libretensor.training.checkpoint import save_checkpoint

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
) -> float:
    """Learning rate used for optimizer step ``step`` (0-based).

    Linear warm-up ``base_lr * (step + 1) / warmup_steps``, then ``base_lr`` until
    step ``flat_steps`` (counted from step 0), then half a cosine down to
    ``base_lr * min_lr_ratio`` at the last step. With ``final_constant_steps`` the
    cosine ends that many steps before the end of the run and the lr stays at the
    minimum. ``schedule="constant"`` keeps ``base_lr`` after the warm-up.
    """
    if step < warmup_steps:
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


def train(cfg: Config, overwrite: bool = False, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Train the family named in ``cfg`` and return a summary.

    Writes into ``cfg.runtime.output_dir``: ``config.toml`` (resolved config),
    copies of the subset files, ``meta.json``, ``log.jsonl``, ``last.pt`` and,
    when evaluation runs, ``best.pt`` (highest AP). The returned dict has
    ``output_dir``, ``steps``, ``epochs``, ``final_loss``, ``metrics`` (last
    evaluation or ``None``) and ``best_ap``.

    ``progress``, when given, is called with one line of text per logged step
    and per evaluation.

    A directory that already holds a run raises ``FileExistsError`` unless
    ``overwrite`` is true. That run's files are then deleted, but only once data
    and model are set up and the model accepts the configured input size.
    """
    data, optim = cfg.data, cfg.optim
    if not data.train_ann or not data.train_images:
        raise ValueError("data.train_ann and data.train_images are required for training")
    started, start_time = _now(), time.time()
    seed_everything(cfg.runtime.seed)
    device = torch.device(cfg.runtime.device)
    out_dir = Path(cfg.runtime.output_dir)
    if not overwrite:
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
    family = build(cfg.model.family, cfg.model.params, class_map.num_classes)
    train_transform = (family.train_transform or default_train_transform)(data)
    train_set.transform = train_transform
    _notify(train_transform, "bind", train_set)

    val_set = None
    if data.val_ann and data.val_images and cfg.runtime.eval_interval > 0:
        val_set = CocoDetection(
            data.val_ann, data.val_images, class_map, data.val_subset, default_eval_transform(data)
        )

    _check_forward(family.model, data.input_size, family.model_takes_targets)  # before anything is deleted or created
    model, criterion = family.model.to(device), family.criterion.to(device)
    optimizer = build_optimizer(model, optim)
    ema = ModelEMA(model, optim.ema_decay) if optim.ema else None
    use_amp = optim.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    updates_applied = 0  # the scaler skips optimizer.step() when gradients are not finite

    def count_update(*_: Any) -> None:
        nonlocal updates_applied
        updates_applied += 1

    optimizer.register_step_post_hook(count_update)

    if data.workers > 0:
        ensure_open_file_headroom()
    loader = DataLoader(
        train_set,
        batch_size=optim.batch_size,
        shuffle=True,
        drop_last=len(train_set) >= optim.batch_size,
        num_workers=data.workers,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(cfg.runtime.seed),
        worker_init_fn=_seed_worker,
        pin_memory=device.type == "cuda",
    )
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * optim.epochs
    warmup_steps = min(optim.warmup_steps or round(optim.warmup_epochs * steps_per_epoch), total_steps)
    final_constant_steps = min(optim.final_constant_epochs * steps_per_epoch, total_steps)
    flat_steps = optim.flat_epochs * steps_per_epoch

    out_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for name in (*_RUN_ARTEFACTS, *_SUBSET_COPIES.values()):
            (out_dir / name).unlink(missing_ok=True)
    dump_config(cfg, out_dir / "config.toml")
    for split, content in subset_bytes.items():
        (out_dir / _SUBSET_COPIES[split]).write_bytes(content)

    meta: dict[str, Any] = {
        "seed": cfg.runtime.seed,
        "started": started,
        "ended": None,
        "duration_s": None,
        "git_commit": _git_commit(),
        "amp": use_amp,
        "subsets": subsets,
        **_environment(device),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    checkpoint_meta = {**meta, "config": cfg.to_dict()}

    def save(name: str, epochs_done: int, step: int) -> None:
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
        )

    step, best_ap, metrics, last_loss = 0, -1.0, None, float("nan")
    report = progress or (lambda line: None)
    with open(out_dir / "log.jsonl", "w", encoding="utf-8") as log:

        def write_log(record: dict[str, Any]) -> None:
            log.write(json.dumps(record) + "\n")
            log.flush()

        for epoch in range(optim.epochs):
            _notify(criterion, "on_epoch_start", epoch, optim.epochs)
            _notify(train_transform, "on_epoch_start", epoch, optim.epochs)
            model.train()
            criterion.train()
            tick, images_seen = time.time(), 0
            for images, targets in loader:
                lr = lr_at_step(
                    step, optim.lr, total_steps, warmup_steps, optim.min_lr_ratio, optim.schedule,
                    final_constant_steps, flat_steps,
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

            epochs_done = epoch + 1
            is_last = epochs_done == optim.epochs
            save("last.pt", epochs_done, step)  # first, so that a failing evaluation does not lose it
            if val_set is not None and (epochs_done % cfg.runtime.eval_interval == 0 or is_last):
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
                write_log({"step": step, "epoch": epoch, "eval": metrics})
                report(
                    f"epoch {epoch + 1}/{optim.epochs}  "
                    f"AP {metrics['AP']:.3f}  AP50 {metrics['AP50']:.3f}  AP75 {metrics['AP75']:.3f}"
                )
                if metrics["AP"] > best_ap:
                    best_ap = metrics["AP"]
                    save("best.pt", epochs_done, step)

    meta["ended"] = _now()
    meta["duration_s"] = round(time.time() - start_time, 3)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "output_dir": str(out_dir),
        "steps": step,
        "epochs": optim.epochs,
        "final_loss": last_loss,
        "metrics": metrics,
        "best_ap": best_ap if metrics is not None else None,
    }
