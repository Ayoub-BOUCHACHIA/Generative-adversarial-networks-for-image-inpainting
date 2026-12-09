"""Unit tests for model evaluation metrics."""

from pathlib import Path

import numpy as np
from PIL import Image

from inpainting.config import TrainingConfig
from inpainting.evaluate import evaluate
from inpainting.models import InpaintingGAN


def test_evaluate_returns_valid_metrics(tmp_path: Path) -> None:
    test_dir = tmp_path / "test_imgs"
    ckpt_dir = tmp_path / "checkpoints"
    test_dir.mkdir()

    rng = np.random.default_rng(7)
    for i in range(4):
        arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(test_dir / f"sample_{i}.jpg")

    config = TrainingConfig(
        image_size=(64, 64), batch_size=2, checkpoint_dir=str(ckpt_dir)
    )
    gan = InpaintingGAN(config)
    gan.save_weights(str(ckpt_dir))

    metrics = evaluate(
        test_dir=str(test_dir),
        checkpoint_dir=str(ckpt_dir),
        image_size=64,
        max_samples=4,
    )
    assert metrics["num_samples"] == 4.0
    assert np.isfinite(metrics["psnr"])
    assert -1.0 <= metrics["ssim"] <= 1.0
    assert metrics["masked_l1"] >= 0.0
