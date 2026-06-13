"""JSON API blueprint.

Powers the interactive front-end widgets: recommendation carousels, voice/text
search autocomplete, AI summaries, and wishlist toggles.
"""
from __future__ import annotations

from flask import Blueprint, jsonify, request
from flask_login import current_user, login_required
from sqlalchemy import or_

from ..ai_summary import summarize_product
from ..models import Product
from ..services import recommendation_service

api_bp = Blueprint("api", __name__, url_prefix="/api")


@api_bp.route("/health")
def health():
    return jsonify({"status": "ok"})


@api_bp.route("/recommendations/personalized")
@login_required
def personalized():
    k = request.args.get("k", 10, type=int)
    return jsonify({"results": recommendation_service.personalized(current_user.id, top_k=k)})


@api_bp.route("/recommendations/similar/<int:product_id>")
def similar(product_id: int):
    k = request.args.get("k", 8, type=int)
    return jsonify({"results": recommendation_service.similar(product_id, top_k=k)})


@api_bp.route("/recommendations/also-bought/<int:product_id>")
def also_bought(product_id: int):
    k = request.args.get("k", 8, type=int)
    return jsonify({"results": recommendation_service.also_bought(product_id, top_k=k)})


@api_bp.route("/recommendations/trending")
def trending():
    k = request.args.get("k", 12, type=int)
    return jsonify({"results": recommendation_service.trending(top_k=k)})


@api_bp.route("/search")
def search():
    """Lightweight search endpoint for voice/typeahead (returns JSON)."""
    q = (request.args.get("q") or "").strip()
    limit = request.args.get("limit", 8, type=int)
    if not q:
        return jsonify({"query": q, "results": []})
    like = f"%{q}%"
    rows = (
        Product.query.filter(
            or_(
                Product.name.ilike(like),
                Product.brand.ilike(like),
                Product.tags.ilike(like),
                Product.category.ilike(like),
            )
        )
        .order_by(Product.popularity.desc())
        .limit(limit)
        .all()
    )
    return jsonify({"query": q, "results": [p.to_dict() for p in rows]})


@api_bp.route("/product/<int:product_id>/summary")
def product_summary(product_id: int):
    product = Product.query.get_or_404(product_id)
    pdict = product.to_dict()
    return jsonify({"summary": summarize_product(pdict)})
