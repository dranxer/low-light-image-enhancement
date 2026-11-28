# Low-Light Image Enhancement — Self-Attention MIRNet

Deep-learning pipeline for restoring dark, noisy photographs to well-exposed, low-noise
images. The core is a **MIRNet-style multi-scale residual network** extended with a
**self-attention block** so the model can reason about long-range spatial dependencies
(consistent lighting/colour across the whole frame) instead of only local neighbourhoods.

> Built for the **IIT Roorkee Departmental Hackathon 2024**, where the self-attention
> MIRNet variant took **1st place** out of 50+ teams. On the LOL evaluation set the
> original training run reached a **PSNR of ~62 dB** against the paired reference images.

![architecture](docs/architecture.svg)

## Results on LOL

Trained with [`notebooks/train_lol.ipynb`](notebooks/train_lol.ipynb) on a free Colab T4
(32 base filters, 439k parameters, best checkpoint after 6,000 steps) and scored on the
15-pair `eval15` test split at full resolution:

| | PSNR | SSIM |
|---|---|---|
| Dark input | 7.77 dB | – |
| Self-attention MIRNet (this repo) | **21.01 dB** | **0.81** |

The run log with per-image scores is in [`notebooks/train_lol_run.ipynb`](notebooks/train_lol_run.ipynb),
and the same weights power the browser demo ([`web/model/lowlight.onnx`](web/model/lowlight.onnx)).

![LOL eval15: input, model, reference](docs/lol_eval15_samples.jpg)

## Why self-attention on top of MIRNet

Vanilla MIRNet keeps features at multiple spatial scales and fuses them, which is great for
local texture/denoising. But global illumination is a *long-range* property — a correction
learned in one corner of the image should inform the opposite corner. We insert a lightweight
**multi-head self-attention** module at the lowest-resolution branch (where it is cheap) so
the network can share a global lighting context before the features are upsampled and fused.

## Architecture

```
Input (H×W×3, low-light)
        │
   Shallow conv (3×3)
        │
  ┌─────────────── Recursive Residual Group ×N ───────────────┐
  │   Multi-Scale Residual Block (3 parallel resolutions)      │
  │        │           │            │                          │
  │     scale-0     scale-½      scale-¼ ──► Self-Attention     │
  │        └─── Selective Kernel Feature Fusion ───┘           │
  └───────────────────────────────────────────────────────────┘
        │
   Global residual (+ input)
        │
   Output conv (3×3) ──► Enhanced image
```

See [`src/model.py`](src/model.py) for the implementation.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Uses the paired **LOL (LOw-Light)** dataset layout:

```
data/
  our485/       # train
    low/  *.png
    high/ *.png
  eval15/       # test
    low/  *.png
    high/ *.png
```

Download LOL from the official source and unzip into `data/`. Any paired
low/high folder structure works — point `--data-dir` at it.

## Train

```bash
python -m src.train --data-dir data/our485 --epochs 100 --batch-size 8 --patch-size 128
```

Checkpoints and TensorBoard logs are written to `runs/`.

Or train on a free Colab GPU: [`notebooks/train_lol.ipynb`](notebooks/train_lol.ipynb)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dranxer/low-light-image-enhancement/blob/main/notebooks/train_lol.ipynb)
downloads LOL, trains for about an hour on a T4, reports PSNR / SSIM on `eval15` and packs the
weights for the browser demo.

## Enhance a single image

```bash
python -m src.infer --weights runs/best.weights.h5 --input sample_dark.png --output enhanced.png
```

## Evaluate (PSNR / SSIM)

```bash
python -m src.train --eval-only --data-dir data/eval15 --weights runs/best.weights.h5
```

## Project layout

| Path | What it does |
|------|--------------|
| `src/model.py`   | Self-attention MIRNet (Keras) |
| `src/data.py`    | Paired low/high loader + random-patch augmentation |
| `src/metrics.py` | PSNR, SSIM, Charbonnier loss |
| `src/train.py`   | Training / evaluation loop |
| `src/infer.py`   | Single-image inference |
| `notebooks/train_lol.ipynb` | One-click Colab training run on LOL |

## License

MIT — see [LICENSE](LICENSE).
