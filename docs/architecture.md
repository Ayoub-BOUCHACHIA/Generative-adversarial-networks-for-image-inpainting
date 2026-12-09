# Model Architecture

The inpainting system is implemented in `src/inpainting/models.py` using TensorFlow / Keras 3.

![U-Net Generator and PatchGAN Discriminator Architecture](assets/architecture.jpg)

## 1. U-Net Generator (`build_unet_generator`)

The generator takes two inputs:
- `masked_image`: RGB tensor of shape `(H, W, 3)` normalized to `[0, 1]`, with the missing region filled with `1.0`.
- `mask`: binary tensor of shape `(H, W, 1)` where `1.0` marks missing pixels and `0.0` marks known pixels.

### Structure
- **Input concatenation**: concatenates `masked_image` and `mask` along the channel axis -> `(H, W, 4)`.
- **Encoder (5 downsampling blocks)**: `Conv2D(kernel=4, strides=2, padding="same")` + `BatchNormalization` (skipped on layer 1) + `LeakyReLU(negative_slope=0.2)` with filter progression `64 -> 128 -> 256 -> 512 -> 512`.
- **Decoder (4 upsampling blocks with skip connections)**: `UpSampling2D(interpolation="bilinear")` + `Conv2D(kernel=3, strides=1)` + `BatchNormalization` + `ReLU` + `Concatenate` with the corresponding encoder feature map. Using bilinear upsampling followed by convolution avoids the checkerboard artifacts commonly produced by `Conv2DTranspose`.
- **Output head**: `UpSampling2D` + `Conv2D(3, kernel=3)` + `Activation("sigmoid", dtype="float32")`.

### Masked Output Composition

```python
completed = masked_f32 * (1.0 - mask_f32) + raw_pred * mask_f32
```

Pixels outside the mask are preserved verbatim from the input image. The generator focuses 100% of its capacity on reconstructing the missing region.

## 2. PatchGAN Discriminator (`build_patchgan_discriminator`)

Instead of a single global scalar output, the discriminator outputs a spatial grid of logits (`(H/8, W/8, 1)`) judging local texture realism across patches:
- Downsampling blocks: `64 -> 128 -> 256` (`Conv2D` stride 2, `LeakyReLU(0.2)`).
- Refinement block: `512` filters (`stride=1`) + `BatchNormalization` + `LeakyReLU(0.2)`.
- Output logits: `Conv2D(1, kernel=4, strides=1, dtype="float32")`.

## 3. Loss Functions and Optimization (`InpaintingGAN`)

Training runs in a single synchronized `@tf.function` `train_step` using two separate `tf.GradientTape` contexts and `Adam(lr=2e-4, beta_1=0.5, beta_2=0.999)`:

- **Discriminator loss**:
  `d_loss = 0.5 * (BCE(1, D(real)) + BCE(0, D(fake)))`
- **Generator adversarial loss**:
  `g_adv_loss = BCE(1, D(fake))`
- **Masked L1 reconstruction loss**:
  Computed and normalized strictly over masked pixels so unmasked zero-error pixels do not dilute the gradient:
  `g_l1_loss = sum(|real - fake| * mask) / (sum(mask) * channels + 1e-6)`
- **Total generator loss**:
  `g_total_loss = l1_weight * g_l1_loss + adv_weight * g_adv_loss` (default `l1_weight = 10.0`, `adv_weight = 1.0`).
