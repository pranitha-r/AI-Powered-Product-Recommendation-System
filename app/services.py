"""Application services: DB seeding + recommendation orchestration.

* :func:`seed_database` populates the SQLite DB from the generated CSVs the
  first time the app runs (idempotent).
* :class:`RecommendationService` wraps the :class:`HybridRecommender`, bridging
  database product/user ids to engine recommendations and hydrating results
  into full ``Product`` rows with explanation reasons.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from recommender.engine import build_engine, load_metrics

from .extensions import db
from .models import Interaction, Product, User

# Implicit-feedback weights used to derive a user's "liked" products.
LIKE_WEIGHT = {"view": 1.0, "cart": 2.0, "purchase": 4.0, "rating": 0.0}


def seed_database(app) -> None:
    """Create tables and load catalog/users/interactions from CSV (idempotent)."""
    data_dir: Path = app.config["DATA_DIR"]
    with app.app_context():
        db.create_all()
        if Product.query.first() is not None:
            return  # already seeded

        products = pd.read_csv(data_dir / "products.csv")
        users = pd.read_csv(data_dir / "users.csv")
        interactions = pd.read_csv(data_dir / "interactions.csv")

        # Re-derive engineered popularity so DB matches the engine.
        from recommender.preprocessing import clean_products

        products = clean_products(products)

        for r in products.itertuples():
            db.session.add(
                Product(
                    id=int(r.product_id),
                    name=r.name,
                    category=r.category,
                    brand=r.brand,
                    price=float(r.price),
                    avg_rating=float(r.avg_rating),
                    num_reviews=int(r.num_reviews),
                    popularity=float(r.popularity),
                    description=r.description,
                    tags=r.tags,
                    image_seed=int(r.image_seed),
                )
            )

        # Seed synthetic users with a shared demo password.
        for r in users.itertuples():
            u = User(
                id=int(r.user_id),
                username=r.username,
                email=r.email,
                full_name=r.full_name,
            )
            u.set_password("demo1234")
            db.session.add(u)

        db.session.flush()

        for r in interactions.itertuples():
            rating = getattr(r, "rating")
            db.session.add(
                Interaction(
                    user_id=int(r.user_id),
                    product_id=int(r.product_id),
                    event_type=r.event_type,
                    rating=float(rating) if pd.notna(rating) else None,
                )
            )

        db.session.commit()
        app.logger.info("Database seeded from CSV dataset.")


class RecommendationService:
    """Singleton-ish wrapper around the hybrid recommendation engine."""

    def __init__(self):
        self.engine = None
        self.metrics: dict = {}

    def init_app(self, app) -> None:
        data_dir: Path = app.config["DATA_DIR"]
        weight = app.config.get("HYBRID_CONTENT_WEIGHT", 0.5)
        self.engine = build_engine(data_dir, content_weight=weight)
        self.metrics = load_metrics(app.config["MODELS_DIR"])
        app.logger.info("Recommendation engine ready.")

    # ------------------------------------------------------------------ #
    def _hydrate(self, recs) -> list[dict]:
        """Turn engine Recommendation objects into product dicts + reasons."""
        ids = [r.product_id for r in recs]
        if not ids:
            return []
        products = {p.id: p for p in Product.query.filter(Product.id.in_(ids)).all()}
        out = []
        for r in recs:
            p = products.get(r.product_id)
            if not p:
                continue
            d = p.to_dict()
            d["reason"] = r.reason
            d["score"] = round(r.score, 4)
            out.append(d)
        return out

    def liked_product_ids(self, user_id: int, limit: int = 50) -> list[int]:
        """Infer the products a user likes from their interaction history."""
        rows = (
            Interaction.query.filter_by(user_id=user_id)
            .order_by(Interaction.created_at.desc())
            .limit(500)
            .all()
        )
        scores: dict[int, float] = {}
        for it in rows:
            w = LIKE_WEIGHT.get(it.event_type, 0.0)
            if it.event_type == "rating" and it.rating:
                w = max(0.0, it.rating - 3.0)  # 4-5 stars => positive signal
            scores[it.product_id] = scores.get(it.product_id, 0.0) + w
        liked = [pid for pid, s in sorted(scores.items(), key=lambda x: -x[1]) if s > 0]
        return liked[:limit]

    # ------------------------------------------------------------------ #
    def personalized(self, user_id: int, top_k: int = 10) -> list[dict]:
        liked = self.liked_product_ids(user_id)
        recs = self.engine.personalized(user_id, liked, top_k=top_k)
        return self._hydrate(recs)

    def similar(self, product_id: int, top_k: int = 10) -> list[dict]:
        return self._hydrate(self.engine.similar_products(product_id, top_k=top_k))

    def also_bought(self, product_id: int, top_k: int = 10) -> list[dict]:
        return self._hydrate(self.engine.also_bought(product_id, top_k=top_k))

    def trending(self, top_k: int = 12) -> list[dict]:
        return self._hydrate(self.engine.trending(top_k=top_k))

    def top_rated(self, top_k: int = 12) -> list[dict]:
        return self._hydrate(self.engine.top_rated(top_k=top_k))


# Shared instance imported by the app factory and blueprints.
recommendation_service = RecommendationService()
