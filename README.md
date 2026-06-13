# NovaCart — AI-Powered Product Recommendation System

A production-ready, Amazon-inspired e-commerce recommendation platform that
showcases end-to-end **Machine Learning Engineering**: data generation, a full
preprocessing/feature-engineering pipeline, three recommendation models
(content-based, collaborative, hybrid), offline evaluation
(Precision@K, Recall@K, RMSE, MAE, NDCG, coverage), and a premium glassmorphism
front-end with an interactive analytics dashboard.

> Stack: **Python · Flask · SQLAlchemy · SQLite · Pandas · NumPy · scikit-learn ·
> scikit-surprise · Bootstrap 5 · Chart.js · HTML5/CSS3/JS**

---

## Table of Contents
1. [Features](#features)
2. [Architecture](#architecture)
3. [Project structure](#project-structure)
4. [Quick start](#quick-start)
5. [The recommendation engine](#the-recommendation-engine)
6. [ML pipeline & evaluation](#ml-pipeline--evaluation)
7. [Configuration](#configuration)
8. [Testing](#testing)
9. [Deployment](#deployment)
10. [Resume talking points](#resume-talking-points)

---

## Features

### User & catalog
- User **registration, login, sessions** (Flask-Login, hashed passwords)
- Personalized profile with activity & behaviour KPIs
- Dynamic **product catalog** with categories, full-text search, multi-facet
  filtering (category / brand / price), sorting, and pagination
- Rich **product detail** pages with ratings, AI summaries and related items

### Recommendation engine
- **Content-based filtering** — TF-IDF + cosine similarity over product text
- **Collaborative filtering** — user/item matrix with item-item **KNN**, plus
  **SVD matrix factorization** (scikit-surprise) when available
- **Hybrid model** — weighted blend of content + collaborative signals
- Personalized "For You" feed, **"Because you liked this"**, and
  **"Customers who bought this also bought"**
- Every recommendation ships with a human-readable **explanation**

### Analytics dashboard
- User-behaviour analytics: most viewed, top rated, event distribution,
  category popularity
- Model performance: **Precision@K, Recall@K, RMSE, MAE, NDCG@K, coverage**
- Interactive **Chart.js** visualizations + animated stat counters

### UI / UX
- **Glassmorphism** design with an animated aurora background
- **Dark / light** theme toggle (persisted)
- Animated product cards, hover tilt, scroll reveals, **skeleton loaders**,
  loading animations, interactive recommendation **carousels**
- Fully **responsive** (mobile / tablet / desktop)

### Advanced
- **Voice search** (Web Speech API) + typeahead suggestions
- **AI-generated product summaries**
- **Wishlist**, **product comparison**, **recently viewed**, trending section
- **Search history** tracking

---

## Architecture

```
                ┌──────────────────────────────────────────────┐
   Browser ───► │ Flask app (app factory)                      │
                │  blueprints: main · auth · api · analytics    │
                │      │                 │                      │
                │      ▼                 ▼                      │
                │  SQLAlchemy ORM    RecommendationService      │
                │  (SQLite)              │                      │
                └───────────────────────┼──────────────────────┘
                                        ▼
                          recommender/ (pure-Python package)
                  data_generator → preprocessing → models → evaluate
                  ContentBased · KNN/SVD Collaborative · Hybrid
```

- The **`recommender/`** package is framework-agnostic and unit-tested in
  isolation; the Flask app consumes it via a thin `RecommendationService`.
- Data flows: `data_generator` writes CSVs → `preprocessing` cleans & engineers
  features → models train → `RecommendationService` serves hydrated results.

---

## Project structure

```
ai-product-recommender/
├── app/                        # Flask application
│   ├── __init__.py             # create_app() factory
│   ├── extensions.py           # db, login_manager singletons
│   ├── models.py               # User, Product, Interaction, Wishlist, SearchHistory
│   ├── services.py             # DB seeding + RecommendationService
│   ├── ai_summary.py           # AI-style summaries & explanations
│   └── blueprints/
│       ├── main.py             # landing, catalog, product, wishlist, compare
│       ├── auth.py             # register, login, logout, profile
│       ├── api.py              # JSON API (recommendations, search, summaries)
│       └── analytics.py        # dashboard + chart data feed
├── recommender/                # ML engine (pure Python)
│   ├── data_generator.py       # synthetic Amazon-style dataset
│   ├── preprocessing.py        # cleaning, missing values, feature engineering
│   ├── content_based.py        # TF-IDF + cosine similarity
│   ├── collaborative.py        # item-item KNN + SVD (Surprise)
│   ├── hybrid.py               # weighted hybrid ranking
│   ├── evaluate.py             # Precision@K, Recall@K, RMSE, MAE, NDCG
│   ├── train.py                # train + evaluate entry point
│   └── engine.py               # build/persist engine, load metrics
├── templates/                  # Jinja2 templates (glassmorphism UI)
├── static/css/style.css        # design system + animations
├── static/js/{main,charts}.js  # interactions + Chart.js dashboard
├── scripts/seed.py             # one-shot: generate data + train
├── tests/                      # pytest unit + integration tests
├── config.py                   # env-driven configuration
├── run.py                      # dev entry point
├── Procfile                    # gunicorn process definition
└── requirements.txt
```

---

## Quick start

Requires **Python 3.10+**.

```bash
# 1. Clone & enter
cd ai-product-recommender

# 2. Create a virtualenv & install deps
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Generate the dataset + train & evaluate the models
python scripts/seed.py

# 4. Run the app
python run.py
# open http://localhost:5000
```

On first launch the app seeds the SQLite database from the generated CSVs. The
synthetic users share the demo password **`demo1234`** (e.g. log in with any
seeded username), or register a fresh account to build your own feed.

> `scikit-surprise` is optional. If it fails to compile on your platform, the
> app automatically falls back to the scikit-learn KNN collaborative model —
> everything still works.

---

## The recommendation engine

| Model | Technique | Powers |
|-------|-----------|--------|
| Content-based | `TfidfVectorizer` (1–2 grams) + cosine similarity over `name + brand + category + description + tags` | "Because you liked this", cold-start |
| Collaborative (KNN) | Item-item cosine similarity over a blended explicit/implicit user-item matrix | "Also bought", personalized ranking |
| Collaborative (SVD) | Matrix factorization via `scikit-surprise` | Rating prediction (best RMSE/MAE) |
| Hybrid | Min-max normalized **weighted blend** (`HYBRID_CONTENT_WEIGHT`) of content + collaborative scores | Personalized "For You" feed |

Implicit feedback (view / cart / purchase) is converted into pseudo-ratings so
users with no explicit ratings still get meaningful recommendations.

---

## ML pipeline & evaluation

The pipeline (`recommender/preprocessing.py`) performs:
- **Data cleaning** & type coercion
- **Missing-value handling** (median/default imputation)
- **Feature engineering** — a Bayesian-style popularity score, price buckets,
  and a combined text-feature corpus
- **Text preprocessing** — lowercasing, punctuation stripping, stopword removal

Models are evaluated offline on a held-out 20% of explicit ratings
(`recommender/evaluate.py`). Example metrics from a seeded run (synthetic data,
`python scripts/seed.py`):

| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | Coverage |
|-------|-------:|------:|---------------:|------------:|----------:|---------:|
| KNN (item-item) | 1.67 | 1.54 | 0.047 | 0.208 | 0.110 | 1.00 |
| SVD (matrix fact.) | **0.83** | **0.67** | 0.012 | 0.045 | 0.028 | 0.44 |

Metrics are written to `models/metrics.json` and rendered live on the analytics
dashboard. (Exact numbers vary slightly with the dataset size knobs in
`GeneratorConfig`.)

---

## Configuration

All configuration is environment-driven (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `FLASK_ENV` | `development` | `development` / `production` / `testing` |
| `SECRET_KEY` | dev placeholder | **Set a strong value in production** |
| `DATABASE_URL` | `sqlite:///data/app.db` | Any SQLAlchemy URL (Postgres, etc.) |
| `TOP_K` | `10` | Default recommendation list size |
| `HYBRID_CONTENT_WEIGHT` | `0.5` | Content vs collaborative blend weight |
| `PORT` | `5000` | Dev server port |

---

## Testing

```bash
pip install pytest
pytest
```

The suite covers the ML pipeline (preprocessing, content-based, collaborative,
hybrid, metrics) and the Flask app (auth flow, catalog, product detail, API,
analytics) end-to-end against a temporary database.

```bash
# Lint
pip install ruff
ruff check .
```

---

## Deployment

The app ships with a `Procfile` for any Procfile-based host
(Render, Railway, Heroku, etc.):

```
web: gunicorn "run:app" --bind 0.0.0.0:${PORT:-8000} --workers 2 --timeout 120
release: python scripts/seed.py
```

**Generic production steps**

```bash
pip install -r requirements.txt
export FLASK_ENV=production
export SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python scripts/seed.py            # generate data + train models
gunicorn "run:app" --bind 0.0.0.0:8000 --workers 2
```

For a persistent / multi-instance deployment, point `DATABASE_URL` at a managed
database (e.g. Postgres) instead of SQLite.

**Docker** (optional):

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python scripts/seed.py
EXPOSE 8000
CMD ["gunicorn", "run:app", "--bind", "0.0.0.0:8000", "--workers", "2"]
```

---

## Resume talking points

- Built an **end-to-end recommender system** combining content-based (TF-IDF),
  collaborative (KNN + SVD matrix factorization), and a **hybrid** ranking model.
- Engineered a reproducible **ML pipeline**: data cleaning, missing-value
  handling, feature engineering, and text preprocessing.
- Implemented rigorous **offline evaluation** (Precision@K, Recall@K, RMSE,
  MAE, NDCG@K, coverage) with a proper train/test split and leakage-safe matrix
  construction.
- Delivered a **full-stack** Flask application with authentication, a REST-ish
  JSON API, and an interactive Chart.js **analytics dashboard**.
- Applied clean, **modular software design** (app factory + blueprints, a
  framework-agnostic ML package, unit + integration tests).

---

## License

Released under the MIT License — free to use for learning and portfolios.
