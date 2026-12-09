"""CLI entry point for training the image inpainting GAN."""

import argparse
import os

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from .config import TrainingConfig
from .data import batch_generator, list_image_paths
from .models import InpaintingGAN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the GAN image inpainting model.")
    parser.add_argument("--train-dir", type=str, default="data/train", help="Path to training images.")
    parser.add_argument("--test-dir", type=str, default="data/test", help="Path to validation images.")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Checkpoint output directory.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--image-size", type=int, default=128, help="Square image resolution (power of 2).")
    parser.add_argument("--lr", type=float, default=2e-4, help="Adam learning rate.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing weights in checkpoint-dir.")
    return parser.parse_args()


def train(config: TrainingConfig, resume: bool = False) -> None:
    train_paths = list_image_paths(config.train_dir)
    model = InpaintingGAN(config)

    if resume and os.path.exists(os.path.join(config.checkpoint_dir, "generator.weights.h5")):
        model.load_weights(config.checkpoint_dir)
        print(f"Resumed weights from {config.checkpoint_dir}")

    rng = np.random.default_rng(config.seed)
    steps_per_epoch = len(train_paths) // config.batch_size

    for epoch in range(1, config.epochs + 1):
        d_losses, g_losses, l1_losses = [], [], []
        progress = tqdm(
            batch_generator(train_paths, config, shuffle=True, rng=rng),
            total=steps_per_epoch,
            desc=f"Epoch {epoch}/{config.epochs}",
        )

        for masked_batch, masks, real_batch in progress:
            metrics = model.train_step(
                tf.convert_to_tensor(masked_batch),
                tf.convert_to_tensor(masks),
                tf.convert_to_tensor(real_batch),
            )
            d_losses.append(float(metrics["d_loss"]))
            g_losses.append(float(metrics["g_total_loss"]))
            l1_losses.append(float(metrics["g_l1_loss"]))

            progress.set_postfix(
                d_loss=f"{np.mean(d_losses):.4f}",
                g_loss=f"{np.mean(g_losses):.4f}",
                l1=f"{np.mean(l1_losses):.4f}",
            )

        model.save_weights(config.checkpoint_dir)


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=(args.image_size, args.image_size),
        learning_rate=args.lr,
    )
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
