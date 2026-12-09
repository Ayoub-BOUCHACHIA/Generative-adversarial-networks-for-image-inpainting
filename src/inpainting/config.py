"""Configuration dataclasses for training and inference."""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class TrainingConfig:
    """Hyperparameters and directory paths for GAN image inpainting."""

    train_dir: str = "data/train"
    test_dir: str = "data/test"
    checkpoint_dir: str = "checkpoints"

    image_size: Tuple[int, int] = (128, 128)
    channels: int = 3

    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 2e-4
    beta_1: float = 0.5
    beta_2: float = 0.999

    l1_weight: float = 100.0
    adv_weight: float = 1.0

    mask_min_ratio: float = 0.16
    mask_max_ratio: float = 0.30

    seed: int = 42

    @property
    def image_shape(self) -> Tuple[int, int, int]:
        return (self.image_size[0], self.image_size[1], self.channels)
