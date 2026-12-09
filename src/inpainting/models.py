"""U-Net generator, PatchGAN discriminator, and combined InpaintingGAN model."""

import os

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .config import TrainingConfig


def _encoder_block(x: tf.Tensor, filters: int, use_bn: bool = True) -> tf.Tensor:
    x = layers.Conv2D(
        filters, kernel_size=4, strides=2, padding="same", use_bias=not use_bn
    )(x)
    if use_bn:
        x = layers.BatchNormalization()(x)
    return layers.LeakyReLU(negative_slope=0.2)(x)


def _decoder_block(
    x: tf.Tensor, skip: tf.Tensor, filters: int, dropout_rate: float = 0.0
) -> tf.Tensor:
    x = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)
    x = layers.Conv2D(
        filters, kernel_size=3, strides=1, padding="same", use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate)(x)
    return layers.Concatenate()([x, skip])


def build_unet_generator(image_shape: tuple[int, int, int]) -> keras.Model:
    """Build a U-Net generator taking (masked_image, mask) and outputting a completed image."""
    masked_img = layers.Input(shape=image_shape, name="masked_image")
    mask = layers.Input(shape=(image_shape[0], image_shape[1], 1), name="mask")

    x = layers.Concatenate(axis=-1)([masked_img, mask])

    e1 = _encoder_block(x, 64, use_bn=False)
    e2 = _encoder_block(e1, 128)
    e3 = _encoder_block(e2, 256)
    e4 = _encoder_block(e3, 512)
    bottleneck = _encoder_block(e4, 512)

    d4 = _decoder_block(bottleneck, e4, 512, dropout_rate=0.3)
    d3 = _decoder_block(d4, e3, 256)
    d2 = _decoder_block(d3, e2, 128)
    d1 = _decoder_block(d2, e1, 64)

    out = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(d1)
    out = layers.Conv2D(image_shape[2], kernel_size=3, strides=1, padding="same")(out)
    raw_pred = layers.Activation("sigmoid", dtype="float32")(out)

    # Preserve known pixels outside the mask verbatim.
    masked_f32 = keras.ops.cast(masked_img, "float32")
    mask_f32 = keras.ops.cast(mask, "float32")
    completed = masked_f32 * (1.0 - mask_f32) + raw_pred * mask_f32
    return keras.Model(
        inputs=[masked_img, mask], outputs=completed, name="unet_generator"
    )


def build_patchgan_discriminator(image_shape: tuple[int, int, int]) -> keras.Model:
    """Build a PatchGAN discriminator outputting a spatial realism map."""
    img_input = layers.Input(shape=image_shape, name="image")

    x = _encoder_block(img_input, 64, use_bn=False)
    x = _encoder_block(x, 128)
    x = _encoder_block(x, 256)
    x = layers.Conv2D(512, kernel_size=4, strides=1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.2)(x)

    patch_logits = layers.Conv2D(
        1, kernel_size=4, strides=1, padding="same", dtype="float32"
    )(x)
    return keras.Model(
        inputs=img_input, outputs=patch_logits, name="patchgan_discriminator"
    )


class InpaintingGAN:
    """Trainer wrapping the U-Net generator and PatchGAN discriminator."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.generator = build_unet_generator(config.image_shape)
        self.discriminator = build_patchgan_discriminator(config.image_shape)

        self.g_optimizer = keras.optimizers.Adam(
            learning_rate=config.learning_rate,
            beta_1=config.beta_1,
            beta_2=config.beta_2,
        )
        self.d_optimizer = keras.optimizers.Adam(
            learning_rate=config.learning_rate,
            beta_1=config.beta_1,
            beta_2=config.beta_2,
        )
        self.bce = keras.losses.BinaryCrossentropy(from_logits=True)

    @tf.function
    def train_step(
        self,
        masked_images: tf.Tensor,
        masks: tf.Tensor,
        real_images: tf.Tensor,
    ) -> dict[str, tf.Tensor]:
        """Run one synchronized discriminator and generator update."""
        with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
            fake_images = self.generator([masked_images, masks], training=True)

            real_logits = self.discriminator(real_images, training=True)
            fake_logits = self.discriminator(fake_images, training=True)

            d_loss_real = self.bce(tf.ones_like(real_logits), real_logits)
            d_loss_fake = self.bce(tf.zeros_like(fake_logits), fake_logits)
            d_loss = 0.5 * (d_loss_real + d_loss_fake)

            g_adv_loss = self.bce(tf.ones_like(fake_logits), fake_logits)
            mask_f32 = tf.cast(masks, tf.float32)
            channels = tf.cast(tf.shape(real_images)[-1], tf.float32)
            g_l1_loss = tf.reduce_sum(tf.abs(real_images - fake_images) * mask_f32) / (
                tf.reduce_sum(mask_f32) * channels + 1e-6
            )
            g_total_loss = (
                self.config.l1_weight * g_l1_loss + self.config.adv_weight * g_adv_loss
            )

        d_grads = d_tape.gradient(d_loss, self.discriminator.trainable_variables)
        self.d_optimizer.apply_gradients(
            zip(d_grads, self.discriminator.trainable_variables)
        )

        g_grads = g_tape.gradient(g_total_loss, self.generator.trainable_variables)
        self.g_optimizer.apply_gradients(
            zip(g_grads, self.generator.trainable_variables)
        )

        return {
            "d_loss": d_loss,
            "g_total_loss": g_total_loss,
            "g_l1_loss": g_l1_loss,
            "g_adv_loss": g_adv_loss,
        }

    def save_weights(self, checkpoint_dir: str | None = None) -> None:
        """Save generator and discriminator weights separately while keeping shared state."""
        target_dir = checkpoint_dir or self.config.checkpoint_dir
        os.makedirs(target_dir, exist_ok=True)
        self.generator.save_weights(os.path.join(target_dir, "generator.weights.h5"))
        self.discriminator.save_weights(
            os.path.join(target_dir, "discriminator.weights.h5")
        )

    def load_weights(self, checkpoint_dir: str | None = None) -> None:
        """Load generator and discriminator weights from disk."""
        target_dir = checkpoint_dir or self.config.checkpoint_dir
        self.generator.load_weights(os.path.join(target_dir, "generator.weights.h5"))
        self.discriminator.load_weights(
            os.path.join(target_dir, "discriminator.weights.h5")
        )
