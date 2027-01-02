# LibreTensor

Object detection in PyTorch: training, evaluation, inference and ONNX export
behind one small command-line tool. Apache-2.0, no pretrained weights required.

**Status: early alpha.** Five detectors are implemented. Config keys and the
checkpoint format may still change.

| Model | Paper | Status |
|---|---|---|
| YOLOX | [arXiv 2107.08430](https://arxiv.org/abs/2107.08430) | implemented (S, M, L, X) |
| RTMDet | [arXiv 2212.07784](https://arxiv.org/abs/2212.07784) | implemented (Tiny, S, M, L, X; boxes only) |
| RT-DETRv2 | [arXiv 2407.17140](https://arxiv.org/abs/2407.17140) | implemented (S, M, M*, L, X) |
| D-FINE | [arXiv 2410.13842](https://arxiv.org/abs/2410.13842) | implemented (N, S, M, L, X) |
| DEIM | [arXiv 2412.04234](https://arxiv.org/abs/2412.04234) | implemented on D-FINE (N, S, M, L, X) |

## Install

Python 3.11+ and PyTorch 2.5+ (install the build for your platform first).
The configs and tests are part of the repository, so work from a clone:

```sh
git clone https://github.com/LibreTensor/libretensor
cd libretensor
pip install -e ".[dev,onnx]"
```

## Quick start

The smoke configs need only the validation part of COCO 2017:
`data/coco/annotations/instances_val2017.json` and `data/coco/val2017/`
(a symlink to an existing copy is fine).

```sh
# train a small model on 256 images and evaluate on the same images (a sanity check)
python -m libretensor train --config configs/yolox_smoke_overfit.toml

python -m libretensor eval --checkpoint runs/yolox_smoke_overfit/best.pt \
    --config configs/yolox_smoke_overfit.toml

python -m libretensor predict --checkpoint runs/yolox_smoke_overfit/best.pt \
    --image photo.jpg

python -m libretensor export-onnx --checkpoint runs/yolox_smoke_overfit/best.pt \
    --out model.onnx
```

Replace `yolox` with `rtmdet`, `rtdetrv2`, `dfine` or `deim` for the other
models. The configs use `device = "cuda"`; add `--device cpu` to run without a
GPU (slow). Training prints its progress to stderr and writes `log.jsonl` to
the run directory.

A run interrupted after its first epoch continues from its last completed
epoch when the same command is given `--resume`; the epoch that was interrupted
is repeated. The config, the images and the use of mixed precision must be
those of the run.

The `configs/*_coco.toml` files are full-COCO recipes that follow the papers
where the papers are specific, one for each size in the table above. None of
them has been trained to the end. The sizes other than YOLOX-S and RTMDet-Tiny
have only been checked to build with the expected number of parameters, to
train for a few epochs on a small subset and to export; the larger YOLOX and
RTMDet sizes, D-FINE-M, L and X and DEIM-M, L and X need a smaller batch size
to fit a 32 GB GPU, which their configs set; the header of each of these
configs gives the memory measured.

## Your own data

Any dataset in COCO detection format works: point `train_ann`, `train_images`,
`val_ann` and `val_images` in the `[data]` section of a config at your files.
The classes are read from the annotation file. `python -m libretensor
make-subset` writes a reproducible list of image ids for quick experiments;
the list in `configs/subsets/` was made with it.

## What to expect

All models train from random initialisation, and the evidence so far is thin:

- The smoke configs of YOLOX, RTMDet and RT-DETRv2 overfit their 256 training
  images (AP above 0.7 on those images after 300 epochs). That shows the
  pipeline works and nothing more.
- A 40-epoch run on 4,000 COCO training images reached AP 0.06 (YOLOX-S) and
  0.05 (RTMDet-Tiny) on 500 validation images.
- For RT-DETRv2 the smoke config is the only run with a meaningful result so
  far; there is no measurement on images it was not trained on.
- The D-FINE smoke config reached AP 0.57 on its 256 training images after
  300 epochs, still rising, and that of DEIM 0.51. There is no measurement of
  either on images it was not trained on.

Nobody has reproduced the accuracy reported in the papers with this code, so
do not assume it. There are no benchmark numbers and no released weights.

Known gaps: single GPU only, fixed input size during training.
RT-DETRv2 checkpoints written before its network was revised cannot be loaded;
loading one fails with a message that says so.
The ONNX export is experimental: for YOLOX and RTMDet it contains the network
without box decoding and NMS; for RT-DETRv2, D-FINE and DEIM, which need no
NMS, it contains class logits and boxes in input pixels. The order of its
queries carries no meaning, so the parity check of `export-onnx` first matches
them by value. The check allows each output a difference of 0.001 plus 0.00005
of its largest value, because boxes are in pixels.

## Tests

```sh
python -m pytest
```

The tests need no dataset.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). COCO has its own
terms; no dataset files are distributed here. This project is not affiliated
with the authors of the papers above.
