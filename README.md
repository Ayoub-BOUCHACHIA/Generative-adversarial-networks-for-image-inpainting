# Generative Adversarial Networks for Image Inpainting

Image inpainting (image completion) using a U-Net generator and a PatchGAN discriminator trained with a combined L1 reconstruction and adversarial loss on the CelebA dataset.

- **Documentation (GitHub Pages)**: https://ayoub-bouchachia.github.io/Generative-adversarial-networks-for-image-inpainting/
- **Pretrained Model (Hugging Face)**: https://huggingface.co/aybch/gan-image-inpainting-celeba
- **Contributing Guide**: [CONTRIBUTING.md](CONTRIBUTING.md)

## Architecture Overview

- **Generator (`build_unet_generator`)**: Encoder-decoder U-Net with skip connections and bilinear `UpSampling2D + Conv2D` blocks to avoid checkerboard artifacts. Takes a 4-channel input (masked RGB image + binary mask) and composites the prediction with the original known pixels so unmasked regions remain intact.
- **Discriminator (`build_patchgan_discriminator`)**: PatchGAN discriminator producing a spatial realism map, trained with `BinaryCrossentropy(from_logits=True)`.
- **Optimization**: Synchronized `GradientTape` training step using `Adam(lr=2e-4, beta_1=0.5)` and weighted `L1 + adversarial` generator loss.

## Project Structure

```text
.
├── src/
│   └── inpainting/
│       ├── __init__.py
│       ├── config.py        # TrainingConfig dataclass
│       ├── data.py          # Dataset loading, shuffling, and random mask generation
│       ├── models.py        # U-Net generator, PatchGAN discriminator, InpaintingGAN
│       └── train.py         # CLI training entry point
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Download and split the [CelebA](http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) dataset into `data/train/` (80%) and `data/test/` (20%) in one command (uses `kagglehub`, no API key required for public datasets):

```bash
python scripts/download_dataset.py
```

Resulting layout:

```text
data/
├── train/
└── test/
```

## Usage

Train the model from the repository root:

```bash
PYTHONPATH=src python -m inpainting.train \
  --train-dir data/train \
  --test-dir data/test \
  --checkpoint-dir checkpoints \
  --epochs 50 \
  --batch-size 64 \
  --image-size 128
```

To resume training from saved weights:

```bash
PYTHONPATH=src python -m inpainting.train --resume
```

## Development

Install development tools (`pytest`, `ruff`, `pre-commit`) and enable git hooks:

```bash
pip install -r requirements-dev.txt
pre-commit install
```

Run linting and unit tests locally:

```bash
ruff check src scripts tests
PYTHONPATH=src pytest -v
```
