"""Main blueprint: landing page, catalog, product detail, wishlist, compare."""
from __future__ import annotations

from flask import (
    Blueprint,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_login import current_user, login_required
from sqlalchemy import or_

from ..ai_summary import summarize_product
from ..extensions import db
from ..models import Interaction, Product, SearchHistory, WishlistItem
from ..services import recommendation_service

main_bp = Blueprint("main", __name__)

RECENTLY_VIEWED_KEY = "recently_viewed"
MAX_RECENTLY_VIEWED = 8


def _record_event(product_id: int, event_type: str, rating: float | None = None) -> None:
    """Persist an interaction for logged-in users (powers personalisation)."""
    if not current_user.is_authenticated:
        return
    db.session.add(
        Interaction(
            user_id=current_user.id,
            product_id=product_id,
            event_type=event_type,
            rating=rating,
        )
    )
    db.session.commit()


def _push_recently_viewed(product_id: int) -> None:
    rv = session.get(RECENTLY_VIEWED_KEY, [])
    rv = [p for p in rv if p != product_id]
    rv.insert(0, product_id)
    session[RECENTLY_VIEWED_KEY] = rv[:MAX_RECENTLY_VIEWED]


@main_bp.route("/")
def index():
    """Public landing page."""
    if current_user.is_authenticated:
        return redirect(url_for("main.home"))
    trending = recommendation_service.trending(top_k=8)
    top_rated = recommendation_service.top_rated(top_k=8)
    categories = [c[0] for c in db.session.query(Product.category).distinct().all()]
    stats = {
        "products": Product.query.count(),
        "users": db.session.query(Interaction.user_id).distinct().count(),
        "interactions": Interaction.query.count(),
    }
    return render_template(
        "index.html",
        trending=trending,
        top_rated=top_rated,
        categories=categories,
        stats=stats,
    )


@main_bp.route("/home")
@login_required
def home():
    """Personalised home feed."""
    personalized = recommendation_service.personalized(current_user.id, top_k=12)
    trending = recommendation_service.trending(top_k=12)
    rv_ids = session.get(RECENTLY_VIEWED_KEY, [])
    recently_viewed = []
    if rv_ids:
        prods = {p.id: p for p in Product.query.filter(Product.id.in_(rv_ids)).all()}
        recently_viewed = [prods[i].to_dict() for i in rv_ids if i in prods]
    return render_template(
        "home.html",
        personalized=personalized,
        trending=trending,
        recently_viewed=recently_viewed,
    )


@main_bp.route("/products")
def products():
    """Catalog with search, category/brand/price filters, sorting, pagination."""
    page = request.args.get("page", 1, type=int)
    q = (request.args.get("q") or "").strip()
    category = request.args.get("category") or ""
    brand = request.args.get("brand") or ""
    sort = request.args.get("sort") or "popularity"
    min_price = request.args.get("min_price", type=float)
    max_price = request.args.get("max_price", type=float)

    query = Product.query
    if q:
        like = f"%{q}%"
        query = query.filter(
            or_(
                Product.name.ilike(like),
                Product.description.ilike(like),
                Product.tags.ilike(like),
                Product.brand.ilike(like),
            )
        )
        if current_user.is_authenticated:
            db.session.add(SearchHistory(user_id=current_user.id, term=q))
            db.session.commit()
    if category:
        query = query.filter(Product.category == category)
    if brand:
        query = query.filter(Product.brand == brand)
    if min_price is not None:
        query = query.filter(Product.price >= min_price)
    if max_price is not None:
        query = query.filter(Product.price <= max_price)

    sort_map = {
        "popularity": Product.popularity.desc(),
        "rating": Product.avg_rating.desc(),
        "price_asc": Product.price.asc(),
        "price_desc": Product.price.desc(),
        "name": Product.name.asc(),
    }
    query = query.order_by(sort_map.get(sort, Product.popularity.desc()))

    pagination = query.paginate(page=page, per_page=12, error_out=False)
    categories = [c[0] for c in db.session.query(Product.category).distinct().all()]
    brands = [b[0] for b in db.session.query(Product.brand).distinct().order_by(Product.brand).all()]

    return render_template(
        "products.html",
        pagination=pagination,
        products=pagination.items,
        categories=categories,
        brands=brands,
        filters={
            "q": q,
            "category": category,
            "brand": brand,
            "sort": sort,
            "min_price": min_price,
            "max_price": max_price,
        },
    )


@main_bp.route("/product/<int:product_id>")
def product_detail(product_id: int):
    product = Product.query.get_or_404(product_id)
    _record_event(product_id, "view")
    _push_recently_viewed(product_id)

    pdict = product.to_dict()
    summary = summarize_product(pdict)
    similar = recommendation_service.similar(product_id, top_k=8)
    also_bought = recommendation_service.also_bought(product_id, top_k=8)

    in_wishlist = False
    if current_user.is_authenticated:
        in_wishlist = (
            WishlistItem.query.filter_by(
                user_id=current_user.id, product_id=product_id
            ).first()
            is not None
        )

    return render_template(
        "product_detail.html",
        product=product,
        summary=summary,
        similar=similar,
        also_bought=also_bought,
        in_wishlist=in_wishlist,
    )


@main_bp.route("/product/<int:product_id>/rate", methods=["POST"])
@login_required
def rate_product(product_id: int):
    Product.query.get_or_404(product_id)
    rating = request.form.get("rating", type=float)
    if rating is None or not (1 <= rating <= 5):
        flash("Rating must be between 1 and 5.", "danger")
    else:
        _record_event(product_id, "rating", rating=rating)
        flash("Thanks for rating!", "success")
    return redirect(url_for("main.product_detail", product_id=product_id))


# --------------------------------------------------------------------- #
# Wishlist
# --------------------------------------------------------------------- #
@main_bp.route("/wishlist")
@login_required
def wishlist():
    items = (
        WishlistItem.query.filter_by(user_id=current_user.id)
        .order_by(WishlistItem.created_at.desc())
        .all()
    )
    products = [it.product.to_dict() for it in items if it.product]
    return render_template("wishlist.html", products=products)


@main_bp.route("/wishlist/toggle/<int:product_id>", methods=["POST"])
@login_required
def toggle_wishlist(product_id: int):
    Product.query.get_or_404(product_id)
    item = WishlistItem.query.filter_by(
        user_id=current_user.id, product_id=product_id
    ).first()
    if item:
        db.session.delete(item)
        added = False
    else:
        db.session.add(WishlistItem(user_id=current_user.id, product_id=product_id))
        added = True
    db.session.commit()

    if request.accept_mimetypes.accept_json and not request.accept_mimetypes.accept_html:
        return {"added": added}
    flash("Added to wishlist." if added else "Removed from wishlist.", "info")
    return redirect(request.referrer or url_for("main.wishlist"))


# --------------------------------------------------------------------- #
# Compare
# --------------------------------------------------------------------- #
@main_bp.route("/compare")
def compare():
    ids = request.args.getlist("id", type=int)[:4]
    products = (
        Product.query.filter(Product.id.in_(ids)).all() if ids else []
    )
    return render_template("compare.html", products=products)
