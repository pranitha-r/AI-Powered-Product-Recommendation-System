"""Hybrid recommendation model.

Combines content-based and collaborative scores into a single ranking using a
weighted blend. Also centralises the higher-level product recommendation
surfaces consumed by the web app:

* personalized feed for a user
* "because you liked X"
* "users who bought this also bought"
* trending / top-rated fallbacks (cold start)

Each recommendation carries a human-readable ``reason`` for the explanation UI.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .content_based import ContentBasedRecommender


@dataclass
class Recommendation:
    product_id: int
    score: float
    reason: str

    def as_dict(self) -> dict:
        return {"product_id": self.product_id, "score": round(self.score, 4), "reason": self.reason}


def _minmax(scores: dict[int, float]) -> dict[int, float]:
    """Scale a {id: score} mapping into [0, 1] for fair blending."""
    if not scores:
        return {}
    vals = np.array(list(scores.values()), dtype=float)
    lo, hi = vals.min(), vals.max()
    if hi - lo < 1e-9:
        return {k: 0.5 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


class HybridRecommender:
    def __init__(
        self,
        content: ContentBasedRecommender,
        collaborative,
        products: pd.DataFrame,
        content_weight: float = 0.5,
    ):
        self.content = content
        self.collab = collaborative
        self.products = products.set_index("product_id", drop=False)
        self.content_weight = content_weight

    # ------------------------------------------------------------------ #
    # Fallbacks / cold start
    # ------------------------------------------------------------------ #
    def trending(self, top_k: int = 10, exclude: set[int] | None = None) -> list[Recommendation]:
        exclude = exclude or set()
        df = self.products[~self.products["product_id"].isin(exclude)]
        ranked = df.sort_values(["popularity", "num_reviews"], ascending=False)
        return [
            Recommendation(int(r.product_id), float(r.popularity), "Trending now")
            for r in ranked.head(top_k).itertuples()
        ]

    def top_rated(self, top_k: int = 10) -> list[Recommendation]:
        ranked = self.products.sort_values("avg_rating", ascending=False)
        return [
            Recommendation(int(r.product_id), float(r.avg_rating), "Top rated")
            for r in ranked.head(top_k).itertuples()
        ]

    # ------------------------------------------------------------------ #
    # Core surfaces
    # ------------------------------------------------------------------ #
    def similar_products(self, product_id: int, top_k: int = 10) -> list[Recommendation]:
        name = self._name(product_id)
        sims = self.content.similar_to_product(product_id, top_k=top_k)
        return [
            Recommendation(pid, score, f"Because you liked {name}")
            for pid, score in sims
        ]

    def also_bought(self, product_id: int, top_k: int = 10) -> list[Recommendation]:
        recs = []
        if hasattr(self.collab, "also_bought"):
            recs = self.collab.also_bought(product_id, top_k=top_k)
        if not recs:  # fall back to content similarity
            recs = self.content.similar_to_product(product_id, top_k=top_k)
        return [
            Recommendation(pid, score, "Customers who bought this also bought")
            for pid, score in recs
        ]

    def personalized(
        self,
        user_id: int | None,
        liked_product_ids: list[int],
        top_k: int = 10,
    ) -> list[Recommendation]:
        """Blended personalized feed for a user.

        Falls back to trending for users with no history (cold start).
        """
        exclude = set(liked_product_ids)

        content_scores: dict[int, float] = {}
        if liked_product_ids:
            for pid, sc in self.content.recommend_for_profile(
                liked_product_ids, top_k=top_k * 3
            ):
                content_scores[pid] = sc

        collab_scores: dict[int, float] = {}
        if user_id is not None and hasattr(self.collab, "recommend"):
            for pid, sc in self.collab.recommend(user_id, top_k=top_k * 3):
                collab_scores[pid] = sc

        if not content_scores and not collab_scores:
            return self.trending(top_k=top_k, exclude=exclude)

        cnorm = _minmax(content_scores)
        knorm = _minmax(collab_scores)
        w = self.content_weight

        blended: dict[int, float] = {}
        reasons: dict[int, str] = {}
        for pid in set(cnorm) | set(knorm):
            if pid in exclude:
                continue
            c = cnorm.get(pid, 0.0)
            k = knorm.get(pid, 0.0)
            blended[pid] = w * c + (1 - w) * k
            if c > 0 and k > 0:
                reasons[pid] = "Recommended for you (content + collaborative)"
            elif c > 0:
                reasons[pid] = "Similar to products you liked"
            else:
                reasons[pid] = "Popular with shoppers like you"

        ranked = sorted(blended.items(), key=lambda x: x[1], reverse=True)[:top_k]
        out = [Recommendation(pid, sc, reasons[pid]) for pid, sc in ranked]
        if len(out) < top_k:  # top up with trending
            have = {r.product_id for r in out} | exclude
            out.extend(self.trending(top_k=top_k - len(out), exclude=have))
        return out

    # ------------------------------------------------------------------ #
    def _name(self, product_id: int) -> str:
        try:
            return str(self.products.loc[product_id, "name"])
        except KeyError:
            return "this product"
