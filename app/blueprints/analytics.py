"""Analytics dashboard blueprint.

Surfaces user-behaviour analytics and offline model-evaluation metrics
(Precision@K, Recall@K, RMSE, MAE, coverage) as both an HTML dashboard and a
JSON feed consumed by Chart.js.
"""
from __future__ import annotations

from flask import Blueprint, jsonify, render_template
from sqlalchemy import func

from ..extensions import db
from ..models import Interaction, Product, SearchHistory
from ..services import recommendation_service

analytics_bp = Blueprint("analytics", __name__, url_prefix="/analytics")


def _most_viewed(limit: int = 10):
    rows = (
        db.session.query(
            Product, func.count(Interaction.id).label("views")
        )
        .join(Interaction, Interaction.product_id == Product.id)
        .filter(Interaction.event_type == "view")
        .group_by(Product.id)
        .order_by(func.count(Interaction.id).desc())
        .limit(limit)
        .all()
    )
    return [{"name": p.name, "value": int(v)} for p, v in rows]


def _top_rated(limit: int = 10):
    rows = (
        Product.query.order_by(Product.avg_rating.desc(), Product.num_reviews.desc())
        .limit(limit)
        .all()
    )
    return [{"name": p.name, "value": round(p.avg_rating, 2)} for p in rows]


def _event_distribution():
    rows = (
        db.session.query(Interaction.event_type, func.count(Interaction.id))
        .group_by(Interaction.event_type)
        .all()
    )
    return {etype: int(count) for etype, count in rows}


def _category_popularity():
    rows = (
        db.session.query(Product.category, func.sum(Product.num_reviews))
        .group_by(Product.category)
        .all()
    )
    return [{"name": c, "value": int(v or 0)} for c, v in rows]


@analytics_bp.route("/")
def dashboard():
    metrics = recommendation_service.metrics
    summary = {
        "products": Product.query.count(),
        "interactions": Interaction.query.count(),
        "users": db.session.query(Interaction.user_id).distinct().count(),
        "searches": SearchHistory.query.count(),
    }
    return render_template("dashboard.html", metrics=metrics, summary=summary)


@analytics_bp.route("/data")
def data():
    """JSON feed for the dashboard charts."""
    metrics = recommendation_service.metrics
    headline = metrics.get("headline", {})
    return jsonify(
        {
            "most_viewed": _most_viewed(),
            "top_rated": _top_rated(),
            "event_distribution": _event_distribution(),
            "category_popularity": _category_popularity(),
            "model_metrics": {
                "rmse": headline.get("rmse"),
                "mae": headline.get("mae"),
                "precision@10": headline.get("precision@10"),
                "recall@10": headline.get("recall@10"),
                "ndcg@10": headline.get("ndcg@10"),
                "coverage": headline.get("coverage"),
            },
            "all_models": metrics.get("models", {}),
            "primary_model": metrics.get("primary_model"),
        }
    )
