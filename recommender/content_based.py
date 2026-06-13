"""Content-based filtering using TF-IDF + cosine similarity.

Builds a TF-IDF representation of each product's text features and computes
pairwise cosine similarity. Powers:

* "Because you liked this product" / similar-item recommendations
* cold-start recommendations for new users (no interaction history)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """Recommend products similar to a given product or set of products."""

    def __init__(self, max_features: int = 5000, ngram_range: tuple = (1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=1,
        )
        self.tfidf_matrix = None
        self.similarity = None
        self.product_ids: list[int] = []
        self._id_to_idx: dict[int, int] = {}

    def fit(self, products: pd.DataFrame, text_col: str = "text_features"):
        """Fit TF-IDF on the product corpus and precompute similarities."""
        corpus = products[text_col].fillna("").tolist()
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        self.similarity = cosine_similarity(self.tfidf_matrix, dense_output=True)
        self.product_ids = products["product_id"].tolist()
        self._id_to_idx = {pid: i for i, pid in enumerate(self.product_ids)}
        return self

    def similar_to_product(self, product_id: int, top_k: int = 10) -> list[tuple[int, float]]:
        """Return ``top_k`` products most similar to ``product_id``."""
        idx = self._id_to_idx.get(product_id)
        if idx is None:
            return []
        scores = self.similarity[idx]
        order = np.argsort(scores)[::-1]
        results = []
        for j in order:
            if j == idx:
                continue
            results.append((self.product_ids[j], float(scores[j])))
            if len(results) >= top_k:
                break
        return results

    def recommend_for_profile(
        self, liked_product_ids: list[int], top_k: int = 10
    ) -> list[tuple[int, float]]:
        """Aggregate similarity across a user's liked products into a profile."""
        idxs = [self._id_to_idx[p] for p in liked_product_ids if p in self._id_to_idx]
        if not idxs:
            return []
        profile = self.similarity[idxs].mean(axis=0)
        liked = set(idxs)
        order = np.argsort(profile)[::-1]
        results = []
        for j in order:
            if j in liked:
                continue
            results.append((self.product_ids[j], float(profile[j])))
            if len(results) >= top_k:
                break
        return results
