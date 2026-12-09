"""Dataset loading and random mask generation utilities."""

import os
from typing import Iterator, List, Tuple

import numpy as np
from PIL import Image

from .config import TrainingConfig

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")


def list_image_paths(directory: str) -> List[str]:
    """Return sorted list of image file paths in a directory."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Dataset directory not found: {directory}")

    paths = [
        os.path.join(directory, fname)
        for fname in sorted(os.listdir(directory))
        if fname.lower().endswith(VALID_EXTENSIONS)
    ]
    if not paths:
        raise ValueError(f"No images found in directory: {directory}")
    return paths


def load_image(path: str, image_size: Tuple[int, int]) -> np.ndarray:
    """Load an RGB image, resize it, and normalize pixels to [0, 1]."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize((image_size[1], image_size[0]), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0


def generate_random_mask(
    height: int,
    width: int,
    min_ratio: float,
    max_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a binary mask of shape (H, W, 1) with 1s in the missing region."""
    min_h, max_h = max(1, int(height * min_ratio)), max(2, int(height * max_ratio))
    min_w, max_w = max(1, int(width * min_ratio)), max(2, int(width * max_ratio))

    mask_h = int(rng.integers(min_h, max_h + 1))
    mask_w = int(rng.integers(min_w, max_w + 1))

    top = int(rng.integers(0, height - mask_h + 1))
    left = int(rng.integers(0, width - mask_w + 1))

    mask = np.zeros((height, width, 1), dtype=np.float32)
    mask[top : top + mask_h, left : left + mask_w, :] = 1.0
    return mask


def apply_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill masked region with white (1.0) pixels."""
    return image * (1.0 - mask) + mask


def batch_generator(
    image_paths: List[str],
    config: TrainingConfig,
    shuffle: bool = True,
    rng: np.random.Generator | None = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (masked_images, masks, real_images) batches."""
    if rng is None:
        rng = np.random.default_rng(config.seed)

    indices = np.arange(len(image_paths))
    if shuffle:
        rng.shuffle(indices)

    height, width = config.image_size
    for start in range(0, len(indices), config.batch_size):
        batch_idx = indices[start : start + config.batch_size]
        if len(batch_idx) < config.batch_size:
            continue

        real_batch = np.stack(
            [load_image(image_paths[i], config.image_size) for i in batch_idx], axis=0
        )
        masks = np.stack(
            [
                generate_random_mask(
                    height, width, config.mask_min_ratio, config.mask_max_ratio, rng
                )
                for _ in range(len(batch_idx))
            ],
            axis=0,
        )
        masked_batch = apply_mask(real_batch, masks)
        yield masked_batch, masks, real_batch
