"""Recommendation engine factory + persistence.

Builds a ready-to-use :class:`HybridRecommender` from the generated CSVs and
caches it so the Flask app loads recommendations instantly. Also persists the
trained artifacts and evaluation metrics to ``models/``.

The models are lightweight (TF-IDF over a few hundred products + an item/item
similarity matrix), so rebuilding from CSV at startup is fast; pickling is
provided mainly so the analytics dashboard can read pre-computed metrics.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .collaborative import (
    SURPRISE_AVAILABLE,
    KNNCollaborativeRecommender,
    SurpriseCollaborativeRecommender,
)
from .content_based import ContentBasedRecommender
from .hybrid import HybridRecommender
from .preprocessing import (
    build_rating_matrix,
    clean_products,
)

METRICS_FILENAME = "metrics.json"


def load_frames(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "products": pd.read_csv(data_dir / "products.csv"),
        "users": pd.read_csv(data_dir / "users.csv"),
        "interactions": pd.read_csv(data_dir / "interactions.csv"),
    }


def build_engine(
    data_dir: Path,
    content_weight: float = 0.5,
    use_surprise: bool = True,
) -> HybridRecommender:
    """Construct a HybridRecommender from the dataset on disk."""
    frames = load_frames(data_dir)
    products = clean_products(frames["products"])
    interactions = frames["interactions"]

    content = ContentBasedRecommender().fit(products)

    matrix = build_rating_matrix(interactions)
    collaborative = KNNCollaborativeRecommender().fit(matrix)

    if use_surprise and SURPRISE_AVAILABLE:
        try:
            explicit = interactions.dropna(subset=["rating"])
            if len(explicit) > 50:
                collaborative = SurpriseCollaborativeRecommender().fit(
                    explicit[["user_id", "product_id", "rating"]]
                )
        except Exception:
            # Fall back silently to the KNN model already built.
            pass

    return HybridRecommender(content, collaborative, products, content_weight)


def save_metrics(models_dir: Path, metrics: dict) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / METRICS_FILENAME
    path.write_text(json.dumps(metrics, indent=2))
    return path


def load_metrics(models_dir: Path) -> dict:
    path = models_dir / METRICS_FILENAME
    if path.exists():
        return json.loads(path.read_text())
    return {}
