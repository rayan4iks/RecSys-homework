"""Hybrid recommender: weighted blend of normalised CF, content and popularity scores."""
from __future__ import annotations

import numpy as np

from .base import Recommender
from .data import Dataset


def _normalise(s: np.ndarray) -> np.ndarray:
    lo, hi = float(s.min()), float(s.max())
    return (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s, dtype=np.float64)


class HybridRecommender(Recommender):
    name = "hybrid"

    def __init__(self, cf: Recommender, content: Recommender, popularity: Recommender,
                 weights: tuple[float, float, float] = (0.6, 0.3, 0.1)):
        self.parts = (cf, content, popularity)
        self.weights = weights

    def fit(self, ds: Dataset) -> "HybridRecommender":
        for p in self.parts:
            if not p.is_fitted:
                p.fit(ds)
        self.is_fitted = True
        return self

    def score(self, history: dict[int, float]) -> np.ndarray:
        total = 0.0
        for w, part in zip(self.weights, self.parts):
            total = total + w * _normalise(np.asarray(part.score(history), dtype=np.float64))
        return total
