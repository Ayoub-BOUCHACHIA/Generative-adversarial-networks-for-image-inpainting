"""Unit tests for dataset loading, masking, and tf.data pipeline."""

from pathlib import Path

import numpy as np
from PIL import Image

from inpainting.config import TrainingConfig
from inpainting.data import (
    apply_mask,
    build_tf_dataset,
    generate_random_mask,
    list_image_paths,
)


def _create_dummy_images(directory: Path, count: int = 4) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(count):
        arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(directory / f"img_{i:03d}.jpg")
    return list_image_paths(str(directory))


def test_generate_random_mask_and_apply() -> None:
    rng = np.random.default_rng(42)
    mask = generate_random_mask(64, 64, 0.2, 0.3, rng)
    assert mask.shape == (64, 64, 1)
    assert set(np.unique(mask)).issubset({0.0, 1.0})
    assert mask.sum() > 0

    img = np.zeros((64, 64, 3), dtype=np.float32)
    masked = apply_mask(img, mask)
    assert masked.shape == (64, 64, 3)
    assert np.all(masked[mask[..., 0] == 1.0] == 1.0)
    assert np.all(masked[mask[..., 0] == 0.0] == 0.0)


def test_build_tf_dataset(tmp_path: Path) -> None:
    paths = _create_dummy_images(tmp_path / "imgs", count=4)
    config = TrainingConfig(image_size=(64, 64), batch_size=2)

    ds = build_tf_dataset(paths, config, shuffle=True)
    batches = list(ds)
    assert len(batches) == 2

    masked_batch, masks, real_batch = batches[0]
    assert masked_batch.shape == (2, 64, 64, 3)
    assert masks.shape == (2, 64, 64, 1)
    assert real_batch.shape == (2, 64, 64, 3)
    assert float(real_batch.numpy().min()) >= 0.0
    assert float(real_batch.numpy().max()) <= 1.0
