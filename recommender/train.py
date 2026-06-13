"""Model training + evaluation entry point.

Loads the generated dataset, trains the collaborative model, evaluates it
offline (RMSE/MAE/Precision@K/Recall@K/NDCG/coverage), and writes the metrics
to ``models/metrics.json`` for the analytics dashboard.

Run with: ``python -m recommender.train``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .collaborative import (
    SURPRISE_AVAILABLE,
    KNNCollaborativeRecommender,
    SurpriseCollaborativeRecommender,
)
from .engine import load_frames, save_metrics
from .evaluate import evaluate_ranking, evaluate_rating_accuracy
from .preprocessing import build_rating_matrix, clean_products


def train_and_evaluate(data_dir: Path, models_dir: Path, k: int = 10) -> dict:
    frames = load_frames(data_dir)
    products = clean_products(frames["products"])
    interactions = frames["interactions"]

    explicit = interactions.dropna(subset=["rating"]).copy()
    explicit["rating"] = explicit["rating"].astype(float)

    # Hold out 20% of explicit ratings for evaluation.
    from .preprocessing import train_test_split_interactions

    train_ratings, test_ratings = train_test_split_interactions(explicit, test_frac=0.2)

    # Build the user/item matrix from training interactions only: drop the
    # held-out (user, product) rating pairs so they remain *recommendable*
    # during ranking evaluation (otherwise they are treated as "already seen"
    # and never surfaced, which would zero out Precision@K / Recall@K).
    test_pairs = set(
        zip(test_ratings["user_id"].astype(int), test_ratings["product_id"].astype(int))
    )
    pair_idx = list(
        zip(interactions["user_id"].astype(int), interactions["product_id"].astype(int))
    )
    keep_mask = [pair not in test_pairs for pair in pair_idx]
    train_interactions = interactions[keep_mask]
    train_matrix = build_rating_matrix(train_interactions)

    knn = KNNCollaborativeRecommender().fit(train_matrix)

    models = {"knn": knn}
    if SURPRISE_AVAILABLE and len(train_ratings) > 50:
        try:
            models["svd"] = SurpriseCollaborativeRecommender().fit(
                train_ratings[["user_id", "product_id", "rating"]]
            )
        except Exception as exc:  # pragma: no cover
            print(f"[train] Surprise training failed, skipping: {exc}")

    n_catalog = len(products)
    report: dict = {
        "surprise_available": SURPRISE_AVAILABLE,
        "n_products": n_catalog,
        "n_users": int(frames["users"].shape[0]),
        "n_interactions": int(interactions.shape[0]),
        "n_test_ratings": int(len(test_ratings)),
        "models": {},
    }

    for name, model in models.items():
        acc = evaluate_rating_accuracy(model, test_ratings)
        rank = evaluate_ranking(model, test_ratings, k=k, n_catalog=n_catalog)
        report["models"][name] = {**acc, **rank}
        print(f"[train] {name}: {json.dumps({**acc, **rank}, indent=2)}")

    # Pick the primary model (lowest RMSE) for the dashboard headline metrics.
    if report["models"]:
        primary = min(report["models"], key=lambda m: report["models"][m]["rmse"])
        report["primary_model"] = primary
        report["headline"] = report["models"][primary]

    save_metrics(models_dir, report)
    print(f"[train] Saved metrics -> {models_dir / 'metrics.json'}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate recommenders")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()
    train_and_evaluate(Path(args.data_dir), Path(args.models_dir), k=args.k)


if __name__ == "__main__":
    main()
