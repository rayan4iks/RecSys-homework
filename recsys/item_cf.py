"""Item-based collaborative filtering (cosine similarity between rating columns)."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .base import Recommender
from .data import Dataset


class ItemBasedCF(Recommender):
    name = "item_cf"

    def __init__(self, shrinkage: float = 10.0):
        # similarity is multiplied by co/(co+shrinkage): pairs rated together by few users are damped
        self.shrinkage = shrinkage

    def fit(self, ds: Dataset) -> "ItemBasedCF":
        x = ds.interaction_matrix()
        norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=0)).ravel())
        inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
        xn = x @ sparse.diags(inv.astype(np.float32))
        sim = (xn.T @ xn).toarray().astype(np.float32)
        b = x.copy()
        b.data[:] = 1.0
        co = (b.T @ b).toarray().astype(np.float32)
        sim *= co / (co + self.shrinkage)
        np.fill_diagonal(sim, 0.0)
        self.sim = sim
        self.is_fitted = True
        return self

    def score(self, history: dict[int, float]) -> np.ndarray:
        if not history:
            return np.zeros(self.sim.shape[0])
        idx = np.fromiter(history.keys(), dtype=np.int64)
        w = np.fromiter(history.values(), dtype=np.float32)
        return (self.sim[idx].T @ w).astype(np.float64)  # sim is symmetric

    def similar_items(self, item_idx: int) -> np.ndarray:
        return self.sim[item_idx].astype(np.float64)
