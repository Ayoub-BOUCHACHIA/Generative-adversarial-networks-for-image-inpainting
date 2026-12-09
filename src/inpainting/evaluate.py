"""Evaluate trained inpainting generator on test images (PSNR, SSIM, masked L1)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import TrainingConfig
from .data import apply_mask, generate_random_mask, list_image_paths, load_image
from .models import build_unet_generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained inpainting generator."
    )
    parser.add_argument(
        "--test-dir", type=str, default="data/test", help="Path to test images."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Checkpoint directory.",
    )
    parser.add_argument(
        "--image-size", type=int, default=128, help="Square image resolution."
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=500,
        help="Number of test images to evaluate.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="metrics.json",
        help="Path to save metrics JSON.",
    )
    parser.add_argument(
        "--min-psnr",
        type=float,
        default=0.0,
        help="Minimum PSNR quality gate (exits non-zero if below threshold).",
    )
    return parser.parse_args()


def evaluate(
    test_dir: str,
    checkpoint_dir: str,
    image_size: int = 128,
    max_samples: int = 500,
) -> dict[str, float]:
    weights_path = Path(checkpoint_dir) / "generator.weights.h5"
    if not weights_path.exists():
        raise FileNotFoundError(f"Generator weights not found: {weights_path}")

    paths = list_image_paths(test_dir)[:max_samples]
    config = TrainingConfig(image_size=(image_size, image_size))
    generator = build_unet_generator(config.image_shape)
    generator.load_weights(str(weights_path))

    rng = np.random.default_rng(config.seed)
    psnr_scores: list[float] = []
    ssim_scores: list[float] = []
    masked_l1_scores: list[float] = []

    batch_size = 32
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        reals = np.stack(
            [load_image(p, config.image_size) for p in batch_paths], axis=0
        )
        masks = np.stack(
            [
                generate_random_mask(
                    image_size,
                    image_size,
                    config.mask_min_ratio,
                    config.mask_max_ratio,
                    rng,
                )
                for _ in batch_paths
            ],
            axis=0,
        )
        masked = apply_mask(reals, masks)
        preds = np.clip(generator.predict([masked, masks], verbose=0), 0.0, 1.0)

        reals_tf = tf.convert_to_tensor(reals, dtype=tf.float32)
        preds_tf = tf.convert_to_tensor(preds, dtype=tf.float32)
        masks_tf = tf.convert_to_tensor(masks, dtype=tf.float32)

        psnr_scores.extend(
            tf.image.psnr(reals_tf, preds_tf, max_val=1.0).numpy().tolist()
        )
        ssim_scores.extend(
            tf.image.ssim(reals_tf, preds_tf, max_val=1.0).numpy().tolist()
        )

        l1_val = float(
            tf.reduce_sum(tf.abs(reals_tf - preds_tf) * masks_tf)
            / (tf.reduce_sum(masks_tf) * 3.0 + 1e-6)
        )
        masked_l1_scores.append(l1_val)

    return {
        "num_samples": float(len(paths)),
        "psnr": float(np.mean(psnr_scores)),
        "ssim": float(np.mean(ssim_scores)),
        "masked_l1": float(np.mean(masked_l1_scores)),
    }


def main() -> None:
    args = parse_args()
    metrics = evaluate(
        test_dir=args.test_dir,
        checkpoint_dir=args.checkpoint_dir,
        image_size=args.image_size,
        max_samples=args.max_samples,
    )

    Path(args.output_json).write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))

    if args.min_psnr > 0.0 and metrics["psnr"] < args.min_psnr:
        print(
            f"Quality gate failed: PSNR {metrics['psnr']:.2f} < {args.min_psnr:.2f}",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
