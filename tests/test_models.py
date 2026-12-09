"""Unit and smoke tests for the U-Net generator, PatchGAN discriminator, and trainer."""

import numpy as np
import tensorflow as tf

from inpainting.config import TrainingConfig
from inpainting.models import (
    InpaintingGAN,
    build_patchgan_discriminator,
    build_unet_generator,
)


def test_unet_generator_shape_and_mask_preservation() -> None:
    image_shape = (64, 64, 3)
    gen = build_unet_generator(image_shape)

    rng = np.random.default_rng(0)
    real = rng.uniform(0.0, 1.0, size=(2, 64, 64, 3)).astype(np.float32)
    mask = np.zeros((2, 64, 64, 1), dtype=np.float32)
    mask[:, 16:32, 16:32, :] = 1.0
    masked = real * (1.0 - mask) + mask

    output = gen([masked, mask], training=False).numpy()
    assert output.shape == (2, 64, 64, 3)
    assert np.all(np.isfinite(output))

    # Pixels outside the mask must be preserved verbatim.
    unmasked_region = mask == 0.0
    np.testing.assert_allclose(
        output[np.broadcast_to(unmasked_region, output.shape)],
        masked[np.broadcast_to(unmasked_region, masked.shape)],
        atol=1e-6,
    )


def test_patchgan_discriminator_shape() -> None:
    disc = build_patchgan_discriminator((64, 64, 3))
    dummy = tf.zeros((2, 64, 64, 3), dtype=tf.float32)
    logits = disc(dummy, training=False)
    assert logits.shape[0] == 2
    assert logits.shape[-1] == 1


def test_train_step_and_weight_persistence(tmp_path) -> None:
    config = TrainingConfig(
        image_size=(64, 64),
        batch_size=2,
        checkpoint_dir=str(tmp_path),
    )
    gan = InpaintingGAN(config)

    real = tf.random.uniform((2, 64, 64, 3), dtype=tf.float32)
    mask = tf.zeros((2, 64, 64, 1), dtype=tf.float32)
    masked = real * (1.0 - mask) + mask

    metrics = gan.train_step(masked, mask, real)
    for key in ("d_loss", "g_total_loss", "g_l1_loss", "g_adv_loss"):
        assert key in metrics
        assert np.isfinite(float(metrics[key]))

    gan.save_weights(str(tmp_path))
    gan.load_weights(str(tmp_path))
