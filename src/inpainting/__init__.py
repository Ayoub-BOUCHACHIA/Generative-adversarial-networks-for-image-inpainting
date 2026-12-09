"""GAN-based image inpainting package."""

from .config import TrainingConfig
from .models import InpaintingGAN

__all__ = ["TrainingConfig", "InpaintingGAN"]
