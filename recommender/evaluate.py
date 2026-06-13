"""Offline evaluation metrics for the recommendation models.

Implements the standard recommender metrics surfaced on the analytics
dashboard:

* RMSE / MAE        - rating-prediction accuracy
* Precision@K       - fraction of recommended items that are relevant
* Recall@K          - fraction of relevant items that are recommended
* Coverage / NDCG@K - catalog coverage and ranking quality
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def rmse(y_true: list[float], y_pred: list[float]) -> float:
    if not y_true:
        return 0.0
    a, b = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(y_true: list[float], y_pred: list[float]) -> float:
    if not y_true:
        return 0.0
    a, b = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(a - b)))


def precision_recall_at_k(
    recommended: list[int], relevant: set[int], k: int
) -> tuple[float, float]:
    if k <= 0:
        return 0.0, 0.0
    topk = recommended[:k]
    if not topk:
        return 0.0, 0.0
    hits = sum(1 for pid in topk if pid in relevant)
    precision = hits / len(topk)
    recall = hits / len(relevant) if relevant else 0.0
    return precision, recall


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    dcg = 0.0
    for i, pid in enumerate(recommended[:k]):
        if pid in relevant:
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_rating_accuracy(model, test_ratings: pd.DataFrame) -> dict[str, float]:
    """Compute RMSE/MAE of ``model.predict`` over a held-out test set."""
    y_true, y_pred = [], []
    for row in test_ratings.itertuples():
        y_true.append(float(row.rating))
        y_pred.append(float(model.predict(int(row.user_id), int(row.product_id))))
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred), "n": len(y_true)}


def evaluate_ranking(
    model,
    test_ratings: pd.DataFrame,
    k: int = 10,
    relevant_threshold: float = 4.0,
    n_catalog: int | None = None,
) -> dict[str, float]:
    """Compute Precision@K / Recall@K / NDCG@K / coverage over test users."""
    relevant_by_user: dict[int, set[int]] = {}
    for row in test_ratings.itertuples():
        if float(row.rating) >= relevant_threshold:
            relevant_by_user.setdefault(int(row.user_id), set()).add(int(row.product_id))

    precisions, recalls, ndcgs = [], [], []
    recommended_items: set[int] = set()

    for user_id, relevant in relevant_by_user.items():
        if not hasattr(model, "recommend"):
            break
        recs = [pid for pid, _ in model.recommend(user_id, top_k=k)]
        recommended_items.update(recs)
        p, r = precision_recall_at_k(recs, relevant, k)
        precisions.append(p)
        recalls.append(r)
        ndcgs.append(ndcg_at_k(recs, relevant, k))

    coverage = (len(recommended_items) / n_catalog) if n_catalog else 0.0
    return {
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "coverage": coverage,
        "n_users": len(precisions),
    }
