"""Command line interface."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="libretensor")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make-subset", help="write a deterministic image subset file")
    p.add_argument("--ann", required=True, help="COCO instances JSON")
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True, help="subset JSON to write")

    p = sub.add_parser("train", help="train a model from a config")
    p.add_argument("--config", required=True)
    p.add_argument("--device", help="override runtime.device, e.g. cuda or cpu")
    p.add_argument("--out", help="override runtime.output_dir")
    p.add_argument("--overwrite", action="store_true", help="delete an earlier run found in the output directory")
    p.add_argument("--resume", action="store_true",
                   help="continue the interrupted run in the output directory from its last completed epoch")

    p = sub.add_parser("eval", help="COCO bbox evaluation of a checkpoint on the config's validation data")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--device", help="override runtime.device")

    p = sub.add_parser("predict", help="detect objects in image files")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True, nargs="+")
    p.add_argument("--out", help="write the JSON here instead of printing it")
    p.add_argument("--device", default="cpu")
    p.add_argument("--score-thr", type=float, help="minimum score (default 0.25)")
    p.add_argument("--nms-iou", type=float,
                   help="IoU above which NMS removes a box (default 0.45); no effect for models without NMS")
    p.add_argument("--max-det", type=int, help="maximum detections per image (default 100)")

    p = sub.add_parser("export-onnx", help="export raw model outputs to ONNX and check parity")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tolerance", type=float, default=1e-3,
                   help="fail if an output of onnxruntime and of PyTorch differs by more than this plus 1e-5 times "
                        "the largest absolute value of that output (default %(default)s)")
    return parser


def _check_preprocessing(config_data: Any, checkpoint_data: Any) -> None:
    """Exit with a message if the config's preprocessing differs from the checkpoint's."""
    differences = [
        f"  data.{key}: config {list(getattr(config_data, key))}, checkpoint {list(getattr(checkpoint_data, key))}"
        for key in ("input_size", "mean", "std")
        if getattr(config_data, key) != getattr(checkpoint_data, key)
    ]
    if differences:
        raise SystemExit("error: the config disagrees with the checkpoint's preprocessing\n" + "\n".join(differences))


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    if args.command == "make-subset":
        from libretensor.data.coco import make_subset, write_subset

        write_subset(make_subset(args.ann, args.count, args.seed), args.out)
        print(f"wrote {args.count} image ids to {args.out}")

    elif args.command == "train":
        from libretensor.config import load_config
        from libretensor.training.trainer import ResumeError, train

        cfg = load_config(args.config)
        overrides = {k: v for k, v in (("device", args.device), ("output_dir", args.out)) if v}
        cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, **overrides))
        if args.resume and args.overwrite:
            raise SystemExit("error: --resume and --overwrite exclude each other")
        expected = (FileExistsError, FileNotFoundError, ResumeError) if args.resume else (FileExistsError,)
        try:
            summary = train(
                cfg,
                overwrite=args.overwrite,
                progress=lambda line: print(line, file=sys.stderr, flush=True),
                resume=args.resume,
            )
        except expected as exc:
            raise SystemExit(f"error: {exc}") from None
        print(json.dumps(summary, indent=2))

    elif args.command == "eval":
        import torch

        from libretensor.config import load_config
        from libretensor.data.coco import CocoDetection
        from libretensor.data.transforms import default_eval_transform
        from libretensor.evaluation.coco_eval import evaluate
        from libretensor.inference import checkpoint_config
        from libretensor.training.checkpoint import load_checkpoint

        cfg = load_config(args.config)
        if not cfg.data.val_ann or not cfg.data.val_images:
            raise SystemExit("the config has no data.val_ann / data.val_images")
        device = torch.device(args.device or cfg.runtime.device)
        family, class_map, checkpoint = load_checkpoint(args.checkpoint, device)
        preprocessing = checkpoint_config(checkpoint).data
        _check_preprocessing(cfg.data, preprocessing)
        dataset = CocoDetection(
            cfg.data.val_ann, cfg.data.val_images, class_map, cfg.data.val_subset, default_eval_transform(preprocessing)
        )
        metrics = evaluate(
            family.model, family.postprocess, dataset, class_map, device,
            batch_size=cfg.optim.batch_size, workers=cfg.data.workers,
            score_thr=cfg.eval.score_thr, nms_iou=cfg.eval.nms_iou, max_det=cfg.eval.max_det,
        )
        print(json.dumps({"images": len(dataset), "metrics": metrics}, indent=2))

    elif args.command == "predict":
        from libretensor.inference import Predictor

        options = {"score_thr": args.score_thr, "nms_iou": args.nms_iou, "max_det": args.max_det}
        options = {k: v for k, v in options.items() if v is not None}
        text = json.dumps(Predictor(args.checkpoint, args.device).predict(args.image, **options), indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)

    elif args.command == "export-onnx":
        from libretensor import export

        report = export.export_onnx(args.checkpoint, args.out)
        print(json.dumps(report, indent=2))
        failures = export.parity_failures(report, args.tolerance)
        if failures:
            hint = ""
            if "reordered_rows" in report:
                hint = (
                    "\nThis model selects its best candidates: a near-tie at the limit of that selection can make the "
                    "two runtimes pick different ones, which fails this check as well."
                )
            outputs = ", ".join(f"output_{i} differs by {d:g} (tolerance {t:g})" for i, d, t in failures)
            print(
                f"error: ONNX parity check failed: max_abs_diff {report['max_abs_diff']:g} exceeds the tolerance "
                f"{args.tolerance:g} + {export.RELATIVE_TOLERANCE:g} * the largest value of an output: {outputs}; "
                f"do not use {report['path']}{hint}",
                file=sys.stderr,
            )
            return 1

    return 0
