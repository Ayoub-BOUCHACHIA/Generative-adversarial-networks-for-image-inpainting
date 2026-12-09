# Data Pipeline

Dataset ingestion and preprocessing are handled by `scripts/download_dataset.py` and `src/inpainting/data.py`.

## 1. One-Shot Dataset Download (`scripts/download_dataset.py`)

Downloads the CelebA dataset via `kagglehub` (no Kaggle API key required for public datasets) and splits images into `data/train/` (80%) and `data/test/` (20%):

```bash
python scripts/download_dataset.py
```

Optional flags:
- `--dataset`: Kaggle dataset slug (default: `ahmedshawaf/celeba`)
- `--output-dir`: target base folder (default: `data`)
- `--train-ratio`: train split fraction (default: `0.8`)

## 2. Parallel TensorFlow Pipeline (`build_tf_dataset`)

To eliminate CPU/PIL bottlenecks during GPU training, `build_tf_dataset` runs end-to-end in native TensorFlow ops:
1. `tf.data.Dataset.from_tensor_slices(image_paths)`
2. Per-epoch shuffling (`buffer_size = min(len(paths), 10000)`, `reshuffle_each_iteration=True`)
3. Parallel decoding and resizing (`tf.io.read_file`, `tf.io.decode_image`, `tf.image.resize` to `image_size`, normalized to `[0, 1]`)
4. Vectorized random rectangular mask generation (`mask_min_ratio=0.16` to `mask_max_ratio=0.30`)
5. `.batch(batch_size, drop_remainder=True)` and `.prefetch(tf.data.AUTOTUNE)`

## 3. Configuration (`src/inpainting/config.py`)

All hyperparameters and paths are centralized in the `TrainingConfig` dataclass:

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `image_size` | `(128, 128)` | Square input/output resolution (power of 2 for U-Net) |
| `batch_size` | `64` | Samples per training step |
| `learning_rate` | `2e-4` | Adam learning rate |
| `beta_1` | `0.5` | Adam momentum (stabilizes GAN training) |
| `l1_weight` | `10.0` | Weight on masked L1 loss |
| `adv_weight` | `1.0` | Weight on PatchGAN adversarial loss |
| `mask_min_ratio` / `mask_max_ratio` | `0.16` / `0.30` | Random rectangular mask size bounds |
