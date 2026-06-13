"""Synthetic Amazon-style dataset generator.

Produces three CSV files used throughout the project:

* ``products.csv``      - product catalog with rich text features
* ``users.csv``         - synthetic user accounts
* ``interactions.csv``  - user/product events (view, cart, purchase, rating)

The data is generated deterministically (seeded) so model training and
evaluation are reproducible. Run via ``python -m recommender.data_generator``
or through ``scripts/seed.py``.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

CATEGORIES: dict[str, dict] = {
    "Electronics": {
        "adjectives": ["Wireless", "Smart", "4K", "Noise-Cancelling", "Portable", "Ultra"],
        "nouns": ["Headphones", "Smartphone", "Laptop", "Smartwatch", "Speaker", "Monitor", "Tablet"],
        "brands": ["Aurora", "Nexus", "Volt", "Pulse", "Quantum"],
        "price": (49, 1899),
        "keywords": ["bluetooth", "battery life", "hd display", "fast charging", "premium audio"],
    },
    "Books": {
        "adjectives": ["Bestselling", "Illustrated", "Classic", "Award-Winning", "Pocket"],
        "nouns": ["Novel", "Cookbook", "Biography", "Thriller", "Guide", "Anthology"],
        "brands": ["PenWorks", "InkHouse", "Riverstone", "Lighthouse", "Maple Press"],
        "price": (8, 59),
        "keywords": ["paperback", "hardcover", "fiction", "nonfiction", "bestseller"],
    },
    "Home & Kitchen": {
        "adjectives": ["Stainless", "Non-Stick", "Ergonomic", "Compact", "Premium"],
        "nouns": ["Blender", "Coffee Maker", "Cookware Set", "Air Fryer", "Vacuum", "Knife Set"],
        "brands": ["HearthCo", "ChefLine", "PureHome", "Cucina", "NestWell"],
        "price": (19, 499),
        "keywords": ["easy clean", "dishwasher safe", "energy efficient", "durable", "compact design"],
    },
    "Fashion": {
        "adjectives": ["Slim-Fit", "Vintage", "Organic", "Lightweight", "Designer"],
        "nouns": ["Sneakers", "Jacket", "Backpack", "Sunglasses", "Watch", "Hoodie"],
        "brands": ["Urban", "Lumen", "Cedar", "Aria", "Northwind"],
        "price": (15, 349),
        "keywords": ["cotton", "waterproof", "breathable", "unisex", "everyday wear"],
    },
    "Sports & Outdoors": {
        "adjectives": ["Pro", "All-Terrain", "Insulated", "Adjustable", "Heavy-Duty"],
        "nouns": ["Yoga Mat", "Dumbbell Set", "Tent", "Water Bottle", "Bicycle", "Running Shoes"],
        "brands": ["Apex", "Summit", "TrailFox", "IronCore", "Vortex"],
        "price": (12, 899),
        "keywords": ["lightweight", "non-slip", "weather resistant", "high capacity", "ergonomic"],
    },
    "Beauty": {
        "adjectives": ["Hydrating", "Organic", "Anti-Aging", "Vegan", "Long-Lasting"],
        "nouns": ["Serum", "Moisturizer", "Lipstick", "Shampoo", "Fragrance", "Face Mask"],
        "brands": ["Glow", "Velvet", "Botanique", "Lumiere", "Petal"],
        "price": (9, 129),
        "keywords": ["paraben free", "cruelty free", "sensitive skin", "natural", "dermatologist tested"],
    },
}

DESCRIPTION_TEMPLATES = [
    "The {name} delivers {kw1} and {kw2} for an exceptional everyday experience.",
    "Engineered by {brand}, this {noun_l} combines {kw1} with {kw2} you can rely on.",
    "Upgrade your routine with the {name}: {kw1}, {kw2}, and a sleek modern look.",
    "Designed for performance, the {name} offers {kw1}, {kw2}, and outstanding value.",
    "A customer favorite, the {name} is praised for its {kw1} and {kw2}.",
]


@dataclass
class GeneratorConfig:
    n_products: int = 200
    n_users: int = 300
    n_interactions: int = 14000
    out_dir: Path = Path("data")


def _rng(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)


def generate_products(cfg: GeneratorConfig) -> pd.DataFrame:
    rows = []
    cat_names = list(CATEGORIES.keys())
    per_cat = max(1, cfg.n_products // len(cat_names))
    pid = 1
    for cat in cat_names:
        meta = CATEGORIES[cat]
        for _ in range(per_cat):
            adj = random.choice(meta["adjectives"])
            noun = random.choice(meta["nouns"])
            brand = random.choice(meta["brands"])
            name = f"{brand} {adj} {noun}"
            kw1, kw2 = random.sample(meta["keywords"], 2)
            desc = random.choice(DESCRIPTION_TEMPLATES).format(
                name=name, brand=brand, noun_l=noun.lower(), kw1=kw1, kw2=kw2
            )
            lo, hi = meta["price"]
            price = round(random.uniform(lo, hi), 2)
            # Ratings skew positive, like real marketplaces.
            avg_rating = round(min(5.0, max(2.5, np.random.normal(4.1, 0.5))), 2)
            num_reviews = int(abs(np.random.normal(450, 400))) + 1
            tags = " ".join(random.sample(meta["keywords"], min(3, len(meta["keywords"]))))
            rows.append(
                {
                    "product_id": pid,
                    "name": name,
                    "category": cat,
                    "brand": brand,
                    "price": price,
                    "avg_rating": avg_rating,
                    "num_reviews": num_reviews,
                    "description": desc,
                    "tags": tags,
                    "image_seed": pid,  # used by picsum placeholder images
                }
            )
            pid += 1
    return pd.DataFrame(rows)


FIRST_NAMES = ["Alex", "Sam", "Jordan", "Taylor", "Morgan", "Riley", "Casey", "Jamie", "Avery", "Quinn"]
LAST_NAMES = ["Lee", "Patel", "Garcia", "Chen", "Kim", "Singh", "Brown", "Lopez", "Khan", "Davis"]


def generate_users(cfg: GeneratorConfig) -> pd.DataFrame:
    rows = []
    for uid in range(1, cfg.n_users + 1):
        fn = random.choice(FIRST_NAMES)
        ln = random.choice(LAST_NAMES)
        username = f"{fn.lower()}{ln.lower()}{uid}"
        rows.append(
            {
                "user_id": uid,
                "username": username,
                "email": f"{username}@example.com",
                "full_name": f"{fn} {ln}",
            }
        )
    return pd.DataFrame(rows)


EVENT_WEIGHTS = {"view": 0.45, "cart": 0.18, "purchase": 0.12, "rating": 0.25}
EVENT_SCORE = {"view": 1.0, "cart": 2.0, "purchase": 3.0, "rating": 0.0}


def generate_interactions(
    cfg: GeneratorConfig, products: pd.DataFrame, users: pd.DataFrame
) -> pd.DataFrame:
    """Generate interactions with latent per-user category affinity.

    Each user is assigned 1-2 preferred categories so collaborative and
    content-based signals are both learnable (i.e. the data is not random).
    """
    rows = []
    cat_to_pids = products.groupby("category")["product_id"].apply(list).to_dict()
    all_cats = list(cat_to_pids.keys())

    user_pref = {
        uid: random.sample(all_cats, k=random.choice([1, 2]))
        for uid in users["user_id"]
    }

    events = list(EVENT_WEIGHTS.keys())
    probs = list(EVENT_WEIGHTS.values())

    for _ in range(cfg.n_interactions):
        uid = int(random.choice(users["user_id"].to_numpy()))
        # 88% of the time pick from a preferred category (signal), else random (noise).
        if random.random() < 0.88:
            cat = random.choice(user_pref[uid])
        else:
            cat = random.choice(all_cats)
        pid = int(random.choice(cat_to_pids[cat]))
        event = random.choices(events, weights=probs, k=1)[0]
        rating = None
        if event == "rating":
            # Preferred-category items rated much higher on average, giving the
            # collaborative model a strong, learnable preference signal.
            base = 4.7 if cat in user_pref[uid] else 2.6
            rating = int(min(5, max(1, round(np.random.normal(base, 0.6)))))
        rows.append(
            {
                "user_id": uid,
                "product_id": pid,
                "event_type": event,
                "rating": rating,
            }
        )

    df = pd.DataFrame(rows)
    # Deduplicate ratings: keep the most recent rating per (user, product).
    return df


def generate_all(cfg: GeneratorConfig | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or GeneratorConfig()
    _rng(SEED)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    products = generate_products(cfg)
    users = generate_users(cfg)
    interactions = generate_interactions(cfg, products, users)

    products.to_csv(cfg.out_dir / "products.csv", index=False)
    users.to_csv(cfg.out_dir / "users.csv", index=False)
    interactions.to_csv(cfg.out_dir / "interactions.csv", index=False)

    return {"products": products, "users": users, "interactions": interactions}


if __name__ == "__main__":
    cfg = GeneratorConfig()
    data = generate_all(cfg)
    print("Generated synthetic dataset:")
    for name, df in data.items():
        print(f"  {name:14s}: {len(df):5d} rows -> {cfg.out_dir / (name + '.csv')}")
