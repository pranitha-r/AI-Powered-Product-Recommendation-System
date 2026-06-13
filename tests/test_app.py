"""Smoke + integration tests for the Flask app."""
import pytest

from app import bootstrap, create_app
from app.models import Product


@pytest.fixture()
def app(tmp_path):
    # Build a tiny dataset into a temp data dir so the app can seed.
    from recommender.data_generator import GeneratorConfig, generate_all
    from recommender.train import train_and_evaluate

    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    generate_all(GeneratorConfig(n_products=40, n_users=50, n_interactions=800, out_dir=data_dir))
    train_and_evaluate(data_dir, models_dir)

    app = create_app(
        "development",
        config_overrides={
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'test.db'}",
            "DATA_DIR": data_dir,
            "MODELS_DIR": models_dir,
            "WTF_CSRF_ENABLED": False,
        },
    )
    # create_app has no side effects; bootstrap seeds + loads the engine
    # against the temp config set above.
    bootstrap(app)
    return app


@pytest.fixture()
def client(app):
    return app.test_client()


def test_landing_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"NovaCart" in resp.data


def test_catalog_and_search(client):
    assert client.get("/products").status_code == 200
    assert client.get("/products?q=wireless").status_code == 200


def test_product_detail(client, app):
    with app.app_context():
        pid = Product.query.first().id
    resp = client.get(f"/product/{pid}")
    assert resp.status_code == 200


def test_api_endpoints(client, app):
    assert client.get("/api/health").get_json()["status"] == "ok"
    with app.app_context():
        pid = Product.query.first().id
    assert "results" in client.get(f"/api/recommendations/similar/{pid}").get_json()
    assert "results" in client.get("/api/recommendations/trending").get_json()
    assert "results" in client.get("/api/search?q=a").get_json()


def test_analytics(client):
    assert client.get("/analytics/").status_code == 200
    payload = client.get("/analytics/data").get_json()
    assert "model_metrics" in payload


def test_register_login_flow(client):
    resp = client.post(
        "/register",
        data={"username": "tester1", "email": "tester1@example.com", "full_name": "Test", "password": "secret123"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    client.get("/logout", follow_redirects=True)
    resp = client.post(
        "/login",
        data={"identifier": "tester1", "password": "secret123"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    # Personalized feed now reachable.
    assert client.get("/home").status_code == 200
