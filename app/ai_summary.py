"""Lightweight AI-style product summary + recommendation explanations.

Generates concise, human-readable product blurbs and "why recommended"
explanations without requiring an external LLM (so the app runs fully
offline). If an ``OPENAI_API_KEY`` is configured the hook is easy to extend,
but the default is a deterministic extractive/templated generator.
"""
from __future__ import annotations

import re

_POSITIVE = [
    "Shoppers love the build quality and value.",
    "A standout pick in its category.",
    "Highly rated for everyday reliability.",
    "Great balance of features and price.",
]


def summarize_product(product: dict) -> str:
    """Produce a short marketing-style summary from product metadata."""
    name = product.get("name", "This product")
    category = product.get("category", "")
    rating = product.get("avg_rating", 0) or 0
    reviews = product.get("num_reviews", 0) or 0
    tags = product.get("tags", "") or ""
    price = product.get("price", 0) or 0

    highlights = [t.strip() for t in re.split(r"[,;]", tags) if t.strip()][:3]
    highlight_str = ", ".join(highlights) if highlights else "premium features"

    sentiment = _POSITIVE[(int(rating * 10) + reviews) % len(_POSITIVE)]

    stars = f"{rating:.1f}/5"
    return (
        f"{name} is a {category.lower()} pick featuring {highlight_str}. "
        f"Rated {stars} across {reviews:,} reviews at ${price:,.2f}. {sentiment}"
    )


def explain_recommendation(reason: str, product: dict) -> str:
    """Expand a short reason code into a friendly explanation sentence."""
    name = product.get("name", "this item")
    base = reason or "Recommended for you"
    return f"{base} — we think you'll like {name} based on your activity."
