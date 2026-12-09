# Contributing

Thank you for your interest in contributing to **Generative Adversarial Networks for Image Inpainting**.

## Getting Started

1. Fork the repository and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/Generative-adversarial-networks-for-image-inpainting.git
   cd Generative-adversarial-networks-for-image-inpainting
   ```
2. Create a Python 3.11 virtual environment and install development dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements-dev.txt
   pre-commit install
   ```

## Development Workflow

1. Create a feature or fix branch from `master`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
2. Make your changes and add or update unit tests in `tests/`.
3. Run linting and tests locally before opening a Pull Request:
   ```bash
   ruff check src scripts tests
   PYTHONPATH=src pytest -v
   ```
4. Keep commits small and use Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `ci:`, `chore:`).

## Pull Requests

- Target the `master` branch.
- Ensure all CI checks (`lint`, `test`, `docker-check`) pass.
- Update documentation in `docs/` or `README.md` when adding new features or CLI flags.
