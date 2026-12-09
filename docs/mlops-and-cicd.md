# MLOps and CI/CD

The repository implements a complete MLOps lifecycle using GitHub Actions, Docker, pre-commit, and Hugging Face Hub.

## Workflows Overview

| Workflow | Trigger | Purpose |
| :--- | :--- | :--- |
| `.github/workflows/ci.yml` | Pull Request & push to `master` | Runs `ruff` lint, `pytest` unit/smoke tests, and Docker build validation |
| `.github/workflows/pr-description.yml` | Pull Request opened | Auto-populates PR description with commits and modified files if left empty |
| `.github/workflows/publish.yml` | Push to `master`, Release, Manual | Builds and pushes Docker image to GitHub Container Registry (`ghcr.io`) |
| `.github/workflows/train.yml` | Manual (`workflow_dispatch`) | Continuous Training pipeline (train -> evaluate PSNR gate -> push to Hugging Face) |
| `.github/workflows/pages.yml` | Push to `master`, Manual | Converts all `docs/*.md` files to HTML and deploys GitHub Pages |

## Local Development and Pre-Commit

Install dev dependencies (`pytest`, `ruff`, `pre-commit`) and enable hooks:

```bash
pip install -r requirements-dev.txt
pre-commit install
```

Run checks locally:

```bash
ruff check src scripts tests
PYTHONPATH=src pytest -v
```

## Model Registry (Hugging Face Hub)

Trained generator weights (`generator.weights.h5`), `config.json`, a visual before/after grid (`sample_inpainting.png`), and a Model Card (`README.md`) are published with:

```bash
pip install huggingface_hub
hf auth login

PYTHONPATH=src python scripts/push_to_hub.py \
  --repo-id aybch/gan-image-inpainting-celeba \
  --checkpoint-dir checkpoints \
  --test-dir data/test \
  --image-size 128
```

## Dependency Automation

`.github/dependabot.yml` checks weekly for updates to Python packages (`requirements.txt`) and GitHub Actions versions.
