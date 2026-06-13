"""Data cleaning, missing-value handling, and feature engineering.

This module turns the raw generated CSVs into model-ready structures:

* ``clean_products``      - normalise types, fill missing values, derive features
* ``build_text_corpus``   - combine name/brand/category/description/tags
* ``preprocess_text``     - lightweight NLP normalisation for TF-IDF
* ``build_rating_matrix`` - explicit + implicit user/item interaction matrix
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Implicit-feedback weights: how strongly each event implies preference.
EVENT_SCORE = {"view": 1.0, "cart": 2.0, "purchase": 4.0, "rating": 0.0}

_TOKEN_RE = re.compile(r"[^a-z0-9\s]")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "with", "of", "to", "in", "on",
    "this", "that", "your", "you", "is", "it", "as", "by", "at", "from",
}


def preprocess_text(text: str) -> str:
    """Lowercase, strip punctuation, and remove stopwords for TF-IDF."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _TOKEN_RE.sub(" ", text)
    tokens = [t for t in text.split() if t and t not in _STOPWORDS]
    return " ".join(tokens)


def clean_products(products: pd.DataFrame) -> pd.DataFrame:
    """Clean the product catalog and engineer derived features."""
    df = products.copy()

    # --- Missing value handling -------------------------------------------
    df["description"] = df["description"].fillna("")
    df["tags"] = df["tags"].fillna("")
    df["brand"] = df["brand"].fillna("Generic")
    df["category"] = df["category"].fillna("Uncategorized")

    # Numeric coercion + imputation with sensible defaults.
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["price"] = df["price"].fillna(df["price"].median())
    df["avg_rating"] = pd.to_numeric(df["avg_rating"], errors="coerce").fillna(3.5)
    df["num_reviews"] = (
        pd.to_numeric(df["num_reviews"], errors="coerce").fillna(0).astype(int)
    )

    # --- Feature engineering ----------------------------------------------
    # Bayesian-style popularity score that balances rating and review volume.
    global_mean = df["avg_rating"].mean()
    m = df["num_reviews"].quantile(0.6)  # confidence threshold
    v = df["num_reviews"]
    r = df["avg_rating"]
    df["popularity"] = (v / (v + m)) * r + (m / (v + m)) * global_mean

    # Price bucket as a categorical feature.
    df["price_bucket"] = pd.cut(
        df["price"],
        bins=[-np.inf, 25, 100, 300, np.inf],
        labels=["budget", "mid", "premium", "luxury"],
    ).astype(str)

    df["text_features"] = build_text_corpus(df)
    return df


def build_text_corpus(products: pd.DataFrame) -> pd.Series:
    """Combine textual fields into a single preprocessed corpus column."""
    combined = (
        products["name"].fillna("") + " "
        + products["brand"].fillna("") + " "
        + products["category"].fillna("") + " "
        + products["description"].fillna("") + " "
        + products["tags"].fillna("")
    )
    return combined.map(preprocess_text)


def build_rating_matrix(interactions: pd.DataFrame) -> pd.DataFrame:
    """Build a user x item matrix blending explicit and implicit feedback.

    Explicit ratings (1-5) take priority. When a user only interacted
    implicitly (view/cart/purchase), we synthesise a pseudo-rating from the
    summed event weights, clipped to the 1-5 range.
    """
    df = interactions.copy()
    df["rating"] = pd.to_numeric(df.get("rating"), errors="coerce")

    explicit = (
        df.dropna(subset=["rating"])
        .groupby(["user_id", "product_id"])["rating"]
        .mean()
    )

    implicit_src = df[df["rating"].isna()].copy()
    implicit_src["score"] = implicit_src["event_type"].map(EVENT_SCORE).fillna(0.0)
    implicit = implicit_src.groupby(["user_id", "product_id"])["score"].sum()
    # Map summed implicit weight onto a 1-5 pseudo-rating.
    implicit = (1 + 4 * (implicit / (implicit + 4))).clip(1, 5)

    combined = explicit.combine_first(implicit)
    matrix = combined.unstack(fill_value=0.0)
    matrix.index.name = "user_id"
    matrix.columns.name = "product_id"
    return matrix


def train_test_split_interactions(
    ratings: pd.DataFrame, test_frac: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-out split on explicit ratings for offline evaluation."""
    rated = ratings.dropna(subset=["rating"]).copy()
    rng = np.random.default_rng(seed)
    mask = rng.random(len(rated)) < test_frac
    return rated[~mask].reset_index(drop=True), rated[mask].reset_index(drop=True)
