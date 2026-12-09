# Training and Evaluation

## 1. Running Training (`src/inpainting/train.py`)

```bash
PYTHONPATH=src python -m inpainting.train \
  --train-dir data/train \
  --test-dir data/test \
  --checkpoint-dir checkpoints \
  --epochs 10 \
  --batch-size 128 \
  --image-size 128 \
  --mixed-precision
```

Key CLI options:
- `--mixed-precision`: enables `mixed_float16` policy for faster GPU throughput while keeping output layers and losses in `float32`.
- `--max-samples`: caps the number of training images per epoch for fast experimentation (default `0` = use all images).
- `--resume`: reloads `generator.weights.h5` and `discriminator.weights.h5` from `--checkpoint-dir` before continuing training.

### Apple Silicon (macOS Metal GPU)

For GPU acceleration on Apple Silicon Macs, use Python 3.11 with compatible TensorFlow and Metal versions:

```bash
conda create -n inpainting python=3.11 -y
conda activate inpainting
pip install -r requirements.txt
pip install tensorflow==2.18.0 tensorflow-metal==1.2.0
```

Verify GPU detection:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

## 2. Quantitative Evaluation (`src/inpainting/evaluate.py`)

Computes `PSNR`, `SSIM`, and `masked_l1` on `data/test`, saves `metrics.json`, and enforces an optional `--min-psnr` quality gate:

```bash
PYTHONPATH=src python -m inpainting.evaluate \
  --test-dir data/test \
  --checkpoint-dir checkpoints \
  --max-samples 500 \
  --min-psnr 22.0 \
  --output-json metrics.json
```

## 3. Model Analysis Notebook (`Inpaintng_Training.ipynb`)

The repository includes an analysis notebook covering:
- Generator and discriminator architecture summaries and parameter counts
- Per-layer kernel weight statistics (`mean`, `std`, `min`, `max`) and histograms
- Test-set `PSNR`, `SSIM`, `masked_l1`, `d_loss`, and `g_adv_loss` distributions
- Visual 4-column comparison: Original, Masked Input, Inpainted Output, and Absolute Error Heatmap
