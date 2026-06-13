"""One-shot bootstrap: generate dataset, then train + evaluate models.

Run from the project root:
    python scripts/seed.py
"""
import sys
from pathlib import Path

# Allow running as a standalone script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recommender.data_generator import GeneratorConfig, generate_all  # noqa: E402
from recommender.train import train_and_evaluate  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def main():
    print("==> Generating synthetic dataset ...")
    generate_all(GeneratorConfig(out_dir=DATA_DIR))

    print("==> Training and evaluating recommendation models ...")
    train_and_evaluate(DATA_DIR, MODELS_DIR)

    print("\nDone. Start the app with:  python run.py")


if __name__ == "__main__":
    main()
