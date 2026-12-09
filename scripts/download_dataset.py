"""One-shot script to download and split the CelebA dataset into train/test folders."""

import argparse
import shutil
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download CelebA via kagglehub and split into data/train and data/test."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="ahmedshawaf/celeba",
        help="Kaggle dataset slug (default: ahmedshawaf/celeba).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data",
        help="Target base directory for train/ and test/ folders.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of images allocated to train/ (default: 0.8).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import kagglehub
    except ImportError:
        print(
            "Error: 'kagglehub' is not installed. Run: pip install -r requirements.txt",
            file=sys.stderr,
        )
        sys.exit(1)

    output_dir = Path(args.output_dir)
    train_dir = output_dir / "train"
    test_dir = output_dir / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.dataset} via kagglehub...")
    dataset_path = Path(kagglehub.dataset_download(args.dataset))
    print(f"Downloaded to: {dataset_path}")

    images = sorted(
        p
        for p in dataset_path.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        print(f"Error: No images found in {dataset_path}", file=sys.stderr)
        sys.exit(1)

    split_idx = int(len(images) * args.train_ratio)
    train_images = images[:split_idx]
    test_images = images[split_idx:]

    print(
        f"Copying {len(train_images)} images to {train_dir} "
        f"and {len(test_images)} images to {test_dir}..."
    )
    for img_path in train_images:
        shutil.copy2(img_path, train_dir / img_path.name)
    for img_path in test_images:
        shutil.copy2(img_path, test_dir / img_path.name)

    print("Dataset ready.")


if __name__ == "__main__":
    main()
