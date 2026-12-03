"""Popularity baseline with a Bayesian weighted rating."""
from __future__ import annotations

import numpy as np

from .base import Recommender
from .data import Dataset


class PopularityRecommender(Recommender):
    """score = v/(v+m) * R + m/(v+m) * C   (IMDB-style weighted rating).

    v = number of ratings of the movie, R = its mean rating, C = global mean,
    m = a quantile of the rating counts (movies with few votes are pulled to C).
    """

    name = "popularity"

    def __init__(self, quantile: float = 0.8):
        self.quantile = quantile
        self.scores: np.ndarray | None = None

    def fit(self, ds: Dataset) -> "PopularityRecommender":
        counts = ds.item_counts().astype(np.float64)
        sums = np.bincount(ds._items, weights=ds._vals, minlength=ds.n_items)
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        c_global = float(ds._vals.mean()) if len(ds._vals) else 0.0
        rated = counts[counts > 0]
        m = float(np.quantile(rated, self.quantile)) if len(rated) else 1.0
        self.counts = counts
        self.scores = (counts / (counts + m)) * means + (m / (counts + m)) * c_global
        self.is_fitted = True
        return self

    def score(self, history: dict[int, float] | None = None) -> np.ndarray:
        return self.scores.copy()
