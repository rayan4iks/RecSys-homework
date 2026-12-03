"""Offline evaluation of all models -> results/evaluation_metrics_all_models.csv"""
import argparse

import _path  # noqa: F401
from app.config import Settings
from recsys.content_based import ContentBasedRecommender
from recsys.data import Dataset, load_movielens
from recsys.evaluation import evaluate_models, leave_last_out
from recsys.hybrid import HybridRecommender
from recsys.item_cf import ItemBasedCF
from recsys.popularity import PopularityRecommender
from recsys.two_tower import TwoTowerRecommender

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--users", type=int, default=1000, help="number of sampled test users")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(_path.ROOT / "results" / "evaluation_metrics_all_models.csv"))
    a = ap.parse_args()

    data_dir = Settings(data_dir=a.data_dir).resolve_data_dir()
    print("Data:", data_dir)
    movies, ratings = load_movielens(data_dir)
    train, test = leave_last_out(ratings, n_users=a.users, seed=a.seed)
    ds = Dataset(movies, train)
    print(f"train ratings: {len(ds.ratings)}, test users: {len(test)}")

    pop = PopularityRecommender().fit(ds)
    content = ContentBasedRecommender().fit(ds)
    cf = ItemBasedCF().fit(ds)
    hybrid = HybridRecommender(cf, content, pop).fit(ds)
    two = TwoTowerRecommender(epochs=a.epochs, verbose=True).fit(ds)

    table = evaluate_models(
        {"popularity": pop, "content": content, "item_cf": cf, "hybrid": hybrid, "two_tower": two},
        ds, test, fallback=pop, k=a.k)
    print(table.round(4).to_string(index=False))
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)
    print("Saved", a.out)
