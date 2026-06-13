"""Recommendation engine package.

Public surface:

* :class:`~recommender.content_based.ContentBasedRecommender`
* :class:`~recommender.collaborative.KNNCollaborativeRecommender`
* :class:`~recommender.hybrid.HybridRecommender`
* :func:`~recommender.engine.build_engine`
"""
from .content_based import ContentBasedRecommender
from .collaborative import KNNCollaborativeRecommender
from .hybrid import HybridRecommender, Recommendation
from .engine import build_engine, load_metrics

__all__ = [
    "ContentBasedRecommender",
    "KNNCollaborativeRecommender",
    "HybridRecommender",
    "Recommendation",
    "build_engine",
    "load_metrics",
]
