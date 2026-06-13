"""SQLAlchemy ORM models.

The relational layer stores everything the recommendation engine needs to
personalise the experience: users, the product catalog, and the full event
stream (views, cart, purchases, ratings, wishlist, search history).
"""
from __future__ import annotations

from datetime import datetime

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from .extensions import db


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    full_name = db.Column(db.String(120))
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    interactions = db.relationship("Interaction", backref="user", lazy="dynamic")
    wishlist_items = db.relationship("WishlistItem", backref="user", lazy="dynamic")
    searches = db.relationship("SearchHistory", backref="user", lazy="dynamic")

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<User {self.username}>"


class Product(db.Model):
    __tablename__ = "products"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(200), nullable=False, index=True)
    category = db.Column(db.String(80), index=True)
    brand = db.Column(db.String(80), index=True)
    price = db.Column(db.Float, default=0.0)
    avg_rating = db.Column(db.Float, default=0.0)
    num_reviews = db.Column(db.Integer, default=0)
    popularity = db.Column(db.Float, default=0.0, index=True)
    description = db.Column(db.Text, default="")
    tags = db.Column(db.String(255), default="")
    image_seed = db.Column(db.Integer, default=0)

    @property
    def image_url(self) -> str:
        """Deterministic placeholder image (works offline-ish via picsum)."""
        return f"https://picsum.photos/seed/prod{self.image_seed}/600/600"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "brand": self.brand,
            "price": self.price,
            "avg_rating": self.avg_rating,
            "num_reviews": self.num_reviews,
            "popularity": round(self.popularity or 0.0, 3),
            "description": self.description,
            "tags": self.tags,
            "image_url": self.image_url,
        }


class Interaction(db.Model):
    """A single user/product event used for analytics and CF training."""

    __tablename__ = "interactions"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), index=True)
    product_id = db.Column(db.Integer, db.ForeignKey("products.id"), index=True)
    event_type = db.Column(db.String(20), index=True)  # view|cart|purchase|rating
    rating = db.Column(db.Float, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    product = db.relationship("Product")


class WishlistItem(db.Model):
    __tablename__ = "wishlist_items"
    __table_args__ = (db.UniqueConstraint("user_id", "product_id", name="uq_wishlist"),)

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), index=True)
    product_id = db.Column(db.Integer, db.ForeignKey("products.id"), index=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    product = db.relationship("Product")


class SearchHistory(db.Model):
    __tablename__ = "search_history"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), index=True)
    # DB column stays "query"; the Python attribute is renamed to avoid
    # shadowing Flask-SQLAlchemy's ``Model.query`` accessor.
    term = db.Column("query", db.String(200))
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
