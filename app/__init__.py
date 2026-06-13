"""Flask application factory.

Wires together configuration, extensions, blueprints, the recommendation
engine, error handlers, and template context. Import :func:`create_app` from
``run.py`` or a WSGI server.
"""
from __future__ import annotations

from flask import Flask, render_template

from config import get_config

from .extensions import db, login_manager


def create_app(
    config_name: str | None = None, config_overrides: dict | None = None
) -> Flask:
    app = Flask(__name__, template_folder="../templates", static_folder="../static")
    app.config.from_object(get_config(config_name))
    # Apply overrides *before* extensions bind to config (Flask-SQLAlchemy
    # captures SQLALCHEMY_DATABASE_URI at init_app time).
    if config_overrides:
        app.config.update(config_overrides)

    # Ensure data/model directories exist.
    app.config["DATA_DIR"].mkdir(parents=True, exist_ok=True)
    app.config["MODELS_DIR"].mkdir(parents=True, exist_ok=True)

    db.init_app(app)
    login_manager.init_app(app)

    from .models import User  # noqa: WPS433 (local import avoids circular dep)

    @login_manager.user_loader
    def load_user(user_id: str):
        return db.session.get(User, int(user_id))

    _register_blueprints(app)
    _register_error_handlers(app)
    _register_context(app)

    return app


def bootstrap(app: Flask) -> Flask:
    """Seed the database from CSVs and load the recommendation engine.

    Kept separate from :func:`create_app` so constructing the app has no
    side effects (important for tests, which configure a temp data dir before
    bootstrapping). Call this once at process start (see ``run.py``).
    """
    from .services import recommendation_service, seed_database

    seed_database(app)
    with app.app_context():
        recommendation_service.init_app(app)
    return app


def _register_blueprints(app: Flask) -> None:
    from .blueprints.analytics import analytics_bp
    from .blueprints.api import api_bp
    from .blueprints.auth import auth_bp
    from .blueprints.main import main_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(api_bp)
    app.register_blueprint(analytics_bp)


def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(404)
    def not_found(_e):
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def server_error(_e):  # pragma: no cover
        db.session.rollback()
        return render_template("errors/500.html"), 500


def _register_context(app: Flask) -> None:
    from .models import WishlistItem
    from flask_login import current_user

    @app.context_processor
    def inject_globals():
        wishlist_count = 0
        if current_user.is_authenticated:
            wishlist_count = WishlistItem.query.filter_by(
                user_id=current_user.id
            ).count()
        return {"wishlist_count": wishlist_count, "app_name": "NovaCart"}
