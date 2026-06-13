"""Unit tests for the recommendation engine and ML pipeline."""
import pytest

from recommender.content_based import ContentBasedRecommender
from recommender.collaborative import KNNCollaborativeRecommender
from recommender.data_generator import GeneratorConfig, generate_all
from recommender.evaluate import precision_recall_at_k, rmse, mae, ndcg_at_k
from recommender.hybrid import HybridRecommender
from recommender.preprocessing import (
    build_rating_matrix,
    clean_products,
    preprocess_text,
)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    cfg = GeneratorConfig(n_products=60, n_users=80, n_interactions=1500, out_dir=out)
    return generate_all(cfg)


def test_preprocess_text_removes_stopwords_and_punct():
    assert preprocess_text("The Amazing, Wireless Headphones!") == "amazing wireless headphones"
    assert preprocess_text(None) == ""


def test_clean_products_adds_features(dataset):
    cleaned = clean_products(dataset["products"])
    assert "popularity" in cleaned.columns
    assert "text_features" in cleaned.columns
    assert cleaned["price"].isna().sum() == 0
    assert (cleaned["popularity"] > 0).all()


def test_content_based_similarity(dataset):
    cleaned = clean_products(dataset["products"])
    cb = ContentBasedRecommender().fit(cleaned)
    pid = int(cleaned.iloc[0]["product_id"])
    recs = cb.similar_to_product(pid, top_k=5)
    assert len(recs) == 5
    assert all(r[0] != pid for r in recs)
    # scores should be sorted descending
    scores = [s for _, s in recs]
    assert scores == sorted(scores, reverse=True)


def test_collaborative_predict_and_recommend(dataset):
    matrix = build_rating_matrix(dataset["interactions"])
    knn = KNNCollaborativeRecommender().fit(matrix)
    user = int(matrix.index[0])
    pred = knn.predict(user, int(matrix.columns[0]))
    assert 0 <= pred <= 5
    recs = knn.recommend(user, top_k=5)
    assert len(recs) <= 5


def test_hybrid_personalized_and_fallback(dataset):
    cleaned = clean_products(dataset["products"])
    cb = ContentBasedRecommender().fit(cleaned)
    matrix = build_rating_matrix(dataset["interactions"])
    knn = KNNCollaborativeRecommender().fit(matrix)
    hybrid = HybridRecommender(cb, knn, cleaned)

    # Cold-start user (no history) -> trending fallback.
    cold = hybrid.personalized(user_id=999999, liked_product_ids=[], top_k=5)
    assert len(cold) == 5

    liked = [int(cleaned.iloc[0]["product_id"])]
    warm = hybrid.personalized(user_id=int(matrix.index[0]), liked_product_ids=liked, top_k=5)
    assert len(warm) == 5
    assert all(r.product_id not in liked for r in warm)


def test_metrics():
    assert rmse([3, 4], [3, 4]) == 0.0
    assert mae([3, 5], [4, 4]) == 1.0
    p, r = precision_recall_at_k([1, 2, 3], {2, 3, 9}, k=3)
    assert pytest.approx(p) == 2 / 3
    assert pytest.approx(r) == 2 / 3
    assert ndcg_at_k([2, 1, 3], {2}, k=3) == 1.0
