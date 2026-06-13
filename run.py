"""Development entry point.

Usage:
    python run.py

For production, use gunicorn:
    gunicorn "run:app" --bind 0.0.0.0:8000
"""
import os

from app import bootstrap, create_app

app = bootstrap(create_app())

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=app.config.get("DEBUG", True))
