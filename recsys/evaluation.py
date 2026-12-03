"""Offline hold-out evaluation (leave-last-out) and ranking metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Recommender
from .data import Dataset


def precision_recall_ndcg(recommended: list[int], relevant: set[int], k: int = 10):
    """Precision@k, Recall@k, NDCG@k for one user (binary relevance)."""
    top = recommended[:k]
    hits = [1.0 if i in relevant else 0.0 for i in top]
    precision = sum(hits) / k
    recall = sum(hits) / len(relevant) if relevant else 0.0
    dcg = sum(h / np.log2(pos + 2) for pos, h in enumerate(hits))
    ideal = sum(1.0 / np.log2(pos + 2) for pos in range(min(len(relevant), k)))
    return precision, recall, (dcg / ideal if ideal > 0 else 0.0)


def leave_last_out(ratings: pd.DataFrame, n_users: int = 1000, seed: int = 42, min_ratings: int = 5,
                   relevant_only: bool = True, threshold: float = 4.0):
    """Remove the latest rating of sampled users from training and keep it as the test item.

    The latest rating of every sampled user is always removed from the training data.
    With ``relevant_only`` (default, same rule as the Task 1 ``main.py``) only users whose
    held-out rating is >= ``threshold`` ("liked") are kept as test users.
    """
    r = ratings.sort_values(["userId", "timestamp"], kind="stable")
    counts = r.groupby("userId").size()
    eligible = counts[counts >= min_ratings].index.to_numpy()
    rng = np.random.default_rng(seed)
    sample = rng.choice(eligible, size=min(n_users, len(eligible)), replace=False)
    last = r[r["userId"].isin(sample)].groupby("userId").tail(1)
    train = r.drop(index=last.index)
    kept = last[last["rating"] >= threshold] if relevant_only else last
    test = {int(u): int(m) for u, m in zip(kept["userId"], kept["movieId"])}
    return train, test


def evaluate_models(models: dict[str, Recommender], ds: Dataset, test: dict[int, int],
                    fallback: Recommender, k: int = 10) -> pd.DataFrame:
    """Evaluate each model; users without liked history get the popularity fallback."""
    rows = []
    for name, model in models.items():
        p_sum = r_sum = n_sum = 0.0
        recommended_all: set[int] = set()
        n_fallback = 0
        for uid, movie_id in test.items():
            target = ds.id2idx[movie_id]
            history = ds.user_history(uid)
            seen = ds.seen_items(uid)
            if history or model is fallback:
                recs = model.recommend(history, n=k, exclude=seen)
                if not history:
                    n_fallback += 1
            else:
                recs = fallback.recommend(history, n=k, exclude=seen)
                n_fallback += 1
            ids = [i for i, _ in recs]
            recommended_all.update(ids)
            p, r, n = precision_recall_ndcg(ids, {target}, k)
            p_sum += p
            r_sum += r
            n_sum += n
        m = max(len(test), 1)
        rows.append({
            "model": name,
            f"precision@{k}": p_sum / m,
            f"recall@{k}": r_sum / m,
            f"ndcg@{k}": n_sum / m,
            "catalog_coverage": len(recommended_all) / ds.n_items,
            "fallback_share": n_fallback / m,
            "n_users": len(test),
        })
    return pd.DataFrame(rows)
