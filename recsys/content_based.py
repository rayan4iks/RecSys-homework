"""Content-based recommender: TF-IDF over genres + cosine similarity."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .base import Recommender
from .data import Dataset


class ContentBasedRecommender(Recommender):
    name = "content"

    def __init__(self, tie_breaker: float = 1e-4):
        # Genres alone give many identical scores, so a tiny popularity term breaks ties.
        self.tie_breaker = tie_breaker

    def fit(self, ds: Dataset) -> "ContentBasedRecommender":
        vec = TfidfVectorizer(token_pattern=r"[^|]+", lowercase=False, norm="l2")
        self.tfidf = vec.fit_transform(ds.movies["genres"].astype(str)).tocsr()
        logc = np.log1p(ds.item_counts().astype(np.float64))
        self._tie = logc / logc.max() if logc.max() > 0 else logc
        self.is_fitted = True
        return self

    def score(self, history: dict[int, float]) -> np.ndarray:
        if not history:
            return np.zeros(self.tfidf.shape[0])
        idx = np.fromiter(history.keys(), dtype=np.int64)
        w = np.fromiter(history.values(), dtype=np.float64)
        profile = np.asarray(self.tfidf[idx].multiply(w[:, None]).sum(axis=0)).ravel()
        norm = np.linalg.norm(profile)
        if norm == 0:
            return np.zeros(self.tfidf.shape[0])
        sims = self.tfidf @ (profile / norm)
        return np.asarray(sims).ravel() + self.tie_breaker * self._tie

    def similar_items(self, item_idx: int) -> np.ndarray:
        sims = self.tfidf @ self.tfidf[item_idx].T
        return np.asarray(sims.todense()).ravel() + self.tie_breaker * self._tie
