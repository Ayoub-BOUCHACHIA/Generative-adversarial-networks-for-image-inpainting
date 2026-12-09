"""CLI entry point for training the image inpainting GAN."""

import argparse
import os

from tensorflow import keras
from tqdm import tqdm

from .config import TrainingConfig
from .data import build_tf_dataset, list_image_paths
from .models import InpaintingGAN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the GAN image inpainting model."
    )
    parser.add_argument(
        "--train-dir", type=str, default="data/train", help="Path to training images."
    )
    parser.add_argument(
        "--test-dir", type=str, default="data/test", help="Path to validation images."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Checkpoint output directory.",
    )
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs."
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Square image resolution (power of 2).",
    )
    parser.add_argument("--lr", type=float, default=2e-4, help="Adam learning rate.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional cap on training images per epoch (0 = use all).",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Enable mixed_float16 precision for faster GPU training.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing weights in checkpoint-dir.",
    )
    return parser.parse_args()


def train(config: TrainingConfig, resume: bool = False, max_samples: int = 0) -> None:
    train_paths = list_image_paths(config.train_dir)
    if max_samples > 0:
        train_paths = train_paths[:max_samples]

    model = InpaintingGAN(config)

    if resume and os.path.exists(
        os.path.join(config.checkpoint_dir, "generator.weights.h5")
    ):
        model.load_weights(config.checkpoint_dir)
        print(f"Resumed weights from {config.checkpoint_dir}")

    dataset = build_tf_dataset(train_paths, config, shuffle=True)
    steps_per_epoch = len(train_paths) // config.batch_size

    for epoch in range(1, config.epochs + 1):
        d_sum, g_sum, l1_sum = 0.0, 0.0, 0.0
        progress = tqdm(
            dataset,
            total=steps_per_epoch,
            desc=f"Epoch {epoch}/{config.epochs}",
        )

        for step, (masked_batch, masks, real_batch) in enumerate(progress, start=1):
            metrics = model.train_step(masked_batch, masks, real_batch)
            d_sum += float(metrics["d_loss"])
            g_sum += float(metrics["g_total_loss"])
            l1_sum += float(metrics["g_l1_loss"])

            if step % 10 == 0 or step == steps_per_epoch:
                progress.set_postfix(
                    d_loss=f"{d_sum / step:.4f}",
                    g_loss=f"{g_sum / step:.4f}",
                    l1=f"{l1_sum / step:.4f}",
                )

        model.save_weights(config.checkpoint_dir)


def main() -> None:
    args = parse_args()
    if args.mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")

    config = TrainingConfig(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=(args.image_size, args.image_size),
        learning_rate=args.lr,
    )
    train(config, resume=args.resume, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
