"""Application configuration.

Configuration is environment-driven so the same codebase runs in
development, testing, and production without changes. Override any value
with an environment variable (see ``.env.example``).
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"


class Config:
    """Base configuration shared by every environment."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "change-me-in-production")

    # SQLite by default; point DATABASE_URL at Postgres/MySQL in production.
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", f"sqlite:///{DATA_DIR / 'app.db'}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Filesystem locations for generated artifacts.
    DATA_DIR = DATA_DIR
    MODELS_DIR = MODELS_DIR

    # Recommendation tuning knobs.
    TOP_K = int(os.environ.get("TOP_K", 10))
    HYBRID_CONTENT_WEIGHT = float(os.environ.get("HYBRID_CONTENT_WEIGHT", 0.5))

    # Session / security hardening.
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_HTTPONLY = True


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "0") == "1"


class TestingConfig(Config):
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    WTF_CSRF_ENABLED = False


config_by_name = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
    "default": DevelopmentConfig,
}


def get_config(name: str | None = None):
    """Resolve a config class by name, falling back to the FLASK_ENV var."""
    name = name or os.environ.get("FLASK_ENV", "default")
    return config_by_name.get(name, DevelopmentConfig)
