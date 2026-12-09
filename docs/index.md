# GAN Image Inpainting

Documentation for the U-Net + PatchGAN image inpainting project on CelebA.

## Links

- [GitHub Repository](https://github.com/Ayoub-BOUCHACHIA/Generative-adversarial-networks-for-image-inpainting)
- [Docker Package (GHCR)](https://github.com/Ayoub-BOUCHACHIA/Generative-adversarial-networks-for-image-inpainting/pkgs/container/generative-adversarial-networks-for-image-inpainting)
- [Hugging Face Model](https://huggingface.co/aybch/gan-image-inpainting-celeba)

## Architecture

- **Generator**: U-Net with skip connections, bilinear `UpSampling2D + Conv2D` blocks, and masked output composition (pixels outside the mask are preserved verbatim).
- **Discriminator**: PatchGAN outputting a spatial realism map.
- **Training**: Synchronized `tf.GradientTape` step with `Adam(lr=2e-4, beta_1=0.5)` and masked `L1 + adversarial` loss.

## Quick Start

```bash
pip install -r requirements.txt
python scripts/download_dataset.py

PYTHONPATH=src python -m inpainting.train \
  --train-dir data/train \
  --test-dir data/test \
  --checkpoint-dir checkpoints \
  --epochs 10 \
  --batch-size 128 \
  --image-size 128 \
  --mixed-precision
```
