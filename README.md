# LibreTensor

Object detection in PyTorch: training, evaluation, inference and ONNX export
behind one small command-line tool. Apache-2.0, no pretrained weights required.

**Status: early alpha.** Two detectors are implemented. Config keys and the
checkpoint format may still change.

| Model | Paper | Status |
|---|---|---|
| YOLOX | [arXiv 2107.08430](https://arxiv.org/abs/2107.08430) | implemented |
| RTMDet | [arXiv 2212.07784](https://arxiv.org/abs/2212.07784) | implemented (boxes only) |
| RT-DETRv2 | [arXiv 2407.17140](https://arxiv.org/abs/2407.17140) | planned |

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

Replace `yolox` with `rtmdet` for the other model. The configs use
`device = "cuda"`; add `--device cpu` to run without a GPU (slow). Training
prints its progress to stderr and writes `log.jsonl` to the run directory.

`configs/yolox_s_coco.toml` and `configs/rtmdet_tiny_coco.toml` are full-COCO
recipes that follow the papers where the papers are specific. They have not
been trained yet.

## Your own data

Any dataset in COCO detection format works: point `train_ann`, `train_images`,
`val_ann` and `val_images` in the `[data]` section of a config at your files.
The classes are read from the annotation file. `python -m libretensor
make-subset` writes a reproducible list of image ids for quick experiments;
the list in `configs/subsets/` was made with it.

## What to expect

Both models train from random initialisation, and the evidence so far is thin:

- The smoke configs overfit their 256 training images (AP above 0.7 on those
  images after 300 epochs). That shows the pipeline works and nothing more.
- A 40-epoch run on 4,000 COCO training images reached AP 0.06 (YOLOX-S) and
  0.05 (RTMDet-Tiny) on 500 validation images.

Nobody has reproduced the accuracy reported in the papers with this code, so
do not assume it. There are no benchmark numbers and no released weights.

Known gaps: single GPU only, no resume, fixed input size during training.
The ONNX export is experimental: it contains the network without box decoding
and NMS.

## Tests

```sh
python -m pytest
```

The tests need no dataset.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). COCO has its own
terms; no dataset files are distributed here. This project is not affiliated
with the authors of the papers above.
