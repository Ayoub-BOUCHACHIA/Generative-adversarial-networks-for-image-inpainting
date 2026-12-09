"""Upload trained inpainting weights, config, sample grid, and Model Card to Hugging Face Hub."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from inpainting.config import TrainingConfig
from inpainting.data import (
    apply_mask,
    generate_random_mask,
    list_image_paths,
    load_image,
)
from inpainting.models import build_unet_generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Push trained U-Net inpainting weights and Model Card to Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Target Hugging Face repo ID (e.g. username/gan-image-inpainting-celeba).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory containing generator.weights.h5.",
    )
    parser.add_argument(
        "--test-dir",
        type=str,
        default="data/test",
        help="Optional test images directory used to generate a sample_inpainting.png preview.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Square image resolution used during training.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create a private Hugging Face repository.",
    )
    return parser.parse_args()


def generate_sample_grid(
    weights_path: Path,
    test_dir: str,
    image_size: int,
    output_path: Path,
    num_samples: int = 4,
) -> bool:
    """Generate a side-by-side Original / Masked / Inpainted preview image."""
    if not Path(test_dir).is_dir():
        return False

    paths = list_image_paths(test_dir)[:num_samples]
    if not paths:
        return False

    config = TrainingConfig(image_size=(image_size, image_size))
    generator = build_unet_generator(config.image_shape)
    generator.load_weights(str(weights_path))

    rng = np.random.default_rng(42)
    reals = np.stack([load_image(p, config.image_size) for p in paths], axis=0)
    masks = np.stack(
        [
            generate_random_mask(
                image_size,
                image_size,
                config.mask_min_ratio,
                config.mask_max_ratio,
                rng,
            )
            for _ in paths
        ],
        axis=0,
    )
    masked = apply_mask(reals, masks)
    preds = generator.predict([masked, masks], verbose=0)

    fig, axes = plt.subplots(len(paths), 3, figsize=(9, 3 * len(paths)))
    if len(paths) == 1:
        axes = np.expand_dims(axes, axis=0)

    titles = ["Original", "Masked Input", "Inpainted Output"]
    for row in range(len(paths)):
        for col, img in enumerate((reals[row], masked[row], preds[row])):
            axes[row, col].imshow(np.clip(img, 0.0, 1.0))
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(titles[col])

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def build_model_card(repo_id: str, image_size: int, has_sample: bool) -> str:
    sample_section = (
        "\n## Sample Results\n\n![Inpainting Sample](sample_inpainting.png)\n"
        if has_sample
        else ""
    )
    return f"""---
tags:
  - image-inpainting
  - gan
  - unet
  - patchgan
  - celeba
  - tensorflow
  - keras
library_name: keras
---

# GAN Image Inpainting (U-Net + PatchGAN)

U-Net generator trained with a PatchGAN discriminator and combined `L1 + adversarial` loss on CelebA (`{image_size}x{image_size}`).
{sample_section}
## Model Details

- **Architecture**: U-Net generator with skip connections, bilinear `UpSampling2D + Conv2D` blocks, and masked output composition (preserving known pixels outside the mask).
- **Input**: 4-channel tensor (`masked_image` RGB in `[0, 1]` + binary `mask` where `1` indicates missing pixels).
- **Output**: Completed RGB image in `[0, 1]` of shape `({image_size}, {image_size}, 3)`.
- **Source Code**: [Generative-adversarial-networks-for-image-inpainting](https://github.com/Ayoub-BOUCHACHIA/Generative-adversarial-networks-for-image-inpainting)

## Usage

```python
from huggingface_hub import hf_hub_download
from inpainting.models import build_unet_generator

weights_path = hf_hub_download(repo_id="{repo_id}", filename="generator.weights.h5")
generator = build_unet_generator(({image_size}, {image_size}, 3))
generator.load_weights(weights_path)
```
"""


def main() -> None:
    args = parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print(
            "Error: 'huggingface_hub' is not installed. Run: pip install huggingface_hub",
            file=sys.stderr,
        )
        sys.exit(1)

    weights_path = Path(args.checkpoint_dir) / "generator.weights.h5"
    if not weights_path.exists():
        print(f"Error: Generator weights not found at {weights_path}", file=sys.stderr)
        sys.exit(1)

    with tempfile.TemporaryDirectory() as tmp_dir:
        staging = Path(tmp_dir)

        (staging / "generator.weights.h5").write_bytes(weights_path.read_bytes())

        config_data = {
            "architecture": "unet_generator",
            "image_size": [args.image_size, args.image_size],
            "channels": 3,
            "input_format": "masked_rgb_and_binary_mask",
        }
        (staging / "config.json").write_text(json.dumps(config_data, indent=2) + "\n")

        has_sample = generate_sample_grid(
            weights_path,
            args.test_dir,
            args.image_size,
            staging / "sample_inpainting.png",
        )
        (staging / "README.md").write_text(
            build_model_card(args.repo_id, args.image_size, has_sample)
        )

        api = HfApi()
        api.create_repo(
            repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True
        )
        api.upload_folder(
            folder_path=str(staging),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload trained U-Net inpainting generator weights and Model Card",
        )

    print(f"Model published to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
