"""Common interface for all recommenders."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

import numpy as np

from .data import Dataset


def top_n(scores: np.ndarray, n: int) -> list[tuple[int, float]]:
    """Return the ``n`` best (item_index, score) pairs, ignoring -inf entries."""
    n = max(0, min(n, len(scores)))
    if n == 0:
        return []
    idx = np.argpartition(-scores, n - 1)[:n]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(int(i), float(scores[i])) for i in idx if np.isfinite(scores[i])]


class Recommender(ABC):
    """A recommender scores every item given a user's *history*.

    ``history`` maps item index -> rating for the items the user liked, ordered
    from oldest to newest. Because models only need this dict, the very same
    code serves known users (history read from the data) and brand-new users
    (history supplied in an API request).
    """

    name = "base"
    is_fitted = False

    @abstractmethod
    def fit(self, ds: Dataset) -> "Recommender":
        ...

    @abstractmethod
    def score(self, history: dict[int, float]) -> np.ndarray:
        """Return an array of shape (n_items,) with a relevance score per item."""

    def recommend(self, history: dict[int, float], n: int = 10,
                  exclude: Iterable[int] | None = None) -> list[tuple[int, float]]:
        scores = np.array(self.score(history), dtype=np.float64)
        if exclude:
            scores[np.fromiter(exclude, dtype=np.int64)] = -np.inf
        return top_n(scores, n)
