"""Collaborative filtering.

Two interchangeable strategies:

* :class:`KNNCollaborativeRecommender` - item-item and user-user KNN over the
  user/item matrix using scikit-learn (always available).
* :class:`SurpriseCollaborativeRecommender` - SVD matrix factorisation via the
  ``scikit-surprise`` package, used automatically when it is installed.

Both expose ``predict(user_id, product_id)`` and ``recommend(user_id, k)`` so
the hybrid model can use either transparently.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

try:  # Optional dependency.
    from surprise import SVD, Dataset, Reader

    SURPRISE_AVAILABLE = True
except Exception:  # pragma: no cover - depends on environment
    SURPRISE_AVAILABLE = False


class KNNCollaborativeRecommender:
    """Memory-based collaborative filtering with cosine KNN.

    Stores the user/item matrix and computes item-item similarity. Predicts a
    user's rating for an item from the user's ratings on its nearest-neighbour
    items, and produces "users who bought this also bought" lists.
    """

    def __init__(self, k_neighbors: int = 20):
        self.k_neighbors = k_neighbors
        self.matrix: pd.DataFrame | None = None
        self.item_similarity: np.ndarray | None = None
        self.user_ids: list[int] = []
        self.item_ids: list[int] = []
        self._user_idx: dict[int, int] = {}
        self._item_idx: dict[int, int] = {}
        self._global_mean: float = 0.0

    def fit(self, matrix: pd.DataFrame):
        self.matrix = matrix
        self.user_ids = list(matrix.index)
        self.item_ids = list(matrix.columns)
        self._user_idx = {u: i for i, u in enumerate(self.user_ids)}
        self._item_idx = {p: i for i, p in enumerate(self.item_ids)}

        values = matrix.to_numpy(dtype=float)
        nonzero = values[values > 0]
        self._global_mean = float(nonzero.mean()) if nonzero.size else 0.0

        # Item-item cosine similarity (columns are items).
        self.item_similarity = cosine_similarity(values.T)
        np.fill_diagonal(self.item_similarity, 0.0)
        return self

    def predict(self, user_id: int, product_id: int) -> float:
        """Predict the rating ``user_id`` would give ``product_id``."""
        if self.matrix is None:
            return self._global_mean
        ui = self._user_idx.get(user_id)
        ii = self._item_idx.get(product_id)
        if ui is None or ii is None:
            return self._global_mean

        user_ratings = self.matrix.to_numpy(dtype=float)[ui]
        sims = self.item_similarity[ii]
        rated_mask = user_ratings > 0
        if not rated_mask.any():
            return self._global_mean

        sims_rated = sims[rated_mask]
        ratings_rated = user_ratings[rated_mask]
        if sims_rated.sum() <= 0:
            return float(ratings_rated.mean())

        # Weight by the top-k most similar rated items.
        top = np.argsort(sims_rated)[::-1][: self.k_neighbors]
        denom = np.abs(sims_rated[top]).sum()
        if denom <= 0:
            return float(ratings_rated.mean())
        return float((sims_rated[top] * ratings_rated[top]).sum() / denom)

    def recommend(self, user_id: int, top_k: int = 10) -> list[tuple[int, float]]:
        """Recommend unseen items for ``user_id`` ranked by predicted score."""
        ui = self._user_idx.get(user_id)
        if ui is None:
            return []
        user_ratings = self.matrix.to_numpy(dtype=float)[ui]
        unseen = [p for p, idx in self._item_idx.items() if user_ratings[idx] == 0]
        scored = [(p, self.predict(user_id, p)) for p in unseen]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def also_bought(self, product_id: int, top_k: int = 10) -> list[tuple[int, float]]:
        """"Users who bought this also bought" via item-item similarity."""
        ii = self._item_idx.get(product_id)
        if ii is None:
            return []
        sims = self.item_similarity[ii]
        order = np.argsort(sims)[::-1][:top_k]
        return [(self.item_ids[j], float(sims[j])) for j in order if sims[j] > 0]


class SurpriseCollaborativeRecommender:
    """SVD matrix-factorisation collaborative filtering (optional)."""

    def __init__(self, n_factors: int = 50, n_epochs: int = 20, seed: int = 42):
        if not SURPRISE_AVAILABLE:
            raise RuntimeError("scikit-surprise is not installed")
        self.algo = SVD(n_factors=n_factors, n_epochs=n_epochs, random_state=seed)
        self.item_ids: list[int] = []
        self._global_mean: float = 0.0
        self._seen: dict[int, set[int]] = {}

    def fit(self, ratings_long: pd.DataFrame):
        """Fit on a long-format frame with user_id/product_id/rating columns."""
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            ratings_long[["user_id", "product_id", "rating"]], reader
        )
        trainset = data.build_full_trainset()
        self.algo.fit(trainset)
        self._global_mean = trainset.global_mean
        self.item_ids = sorted(ratings_long["product_id"].unique().tolist())
        self._seen = (
            ratings_long.groupby("user_id")["product_id"].apply(set).to_dict()
        )
        return self

    def predict(self, user_id: int, product_id: int) -> float:
        return float(self.algo.predict(user_id, product_id).est)

    def recommend(self, user_id: int, top_k: int = 10) -> list[tuple[int, float]]:
        seen = self._seen.get(user_id, set())
        scored = [
            (p, self.predict(user_id, p)) for p in self.item_ids if p not in seen
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
