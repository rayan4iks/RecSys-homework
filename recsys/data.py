"""Data loading utilities: MovieLens 1M loader, dataset wrapper, synthetic demo data."""
from __future__ import annotations

import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
LIKE_THRESHOLD = 4.0  # a rating >= 4 means "the user liked the movie"


def download_movielens_1m(dest: str | Path = "data") -> Path:
    """Download and unpack MovieLens 1M into ``dest/ml-1m``. Returns that folder."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "ml-1m"
    if (target / "ratings.dat").exists():
        return target
    zip_path = dest / "ml-1m.zip"
    print(f"Downloading {ML1M_URL} ...")
    urllib.request.urlretrieve(ML1M_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    zip_path.unlink(missing_ok=True)
    return target


def ensure_movielens_1m(data_root: str | Path) -> Path | None:
    """Return ``data_root/ml-1m``; unpack ``data_root/ml-1m.zip`` first if needed (no download)."""
    root = Path(data_root)
    target = root / "ml-1m"
    if (target / "ratings.dat").exists():
        return target
    zip_path = root / "ml-1m.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(root)
        if (target / "ratings.dat").exists():
            return target
    return None


def load_movielens(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read ``movies.dat`` and ``ratings.dat`` (MovieLens 1M format, '::' separated)."""
    d = Path(data_dir)
    movies = pd.read_csv(
        d / "movies.dat", sep="::", engine="python", encoding="latin-1",
        names=["movieId", "title", "genres"],
    )
    # ratings never contain ':' inside fields, so the fast C parser can be used
    ratings = pd.read_csv(
        d / "ratings.dat", sep=":", header=None, usecols=[0, 2, 4, 6],
        names=["userId", "movieId", "rating", "timestamp"],
    )
    return movies, ratings


@dataclass
class _Span:
    start: int
    stop: int


class Dataset:
    """Movies + ratings with a dense item index (0..n_items-1) used by all models."""

    def __init__(self, movies: pd.DataFrame, ratings: pd.DataFrame):
        self.movies = movies.reset_index(drop=True)
        self.movie_ids = self.movies["movieId"].to_numpy()
        self.id2idx = {int(m): i for i, m in enumerate(self.movie_ids)}
        self.genres = [str(g).split("|") for g in self.movies["genres"]]
        self.all_genres = sorted({g for gs in self.genres for g in gs})

        r = ratings[ratings["movieId"].isin(self.id2idx)].copy()
        r["item"] = r["movieId"].map(self.id2idx).astype(np.int64)
        r = r.sort_values(["userId", "timestamp"], kind="stable").reset_index(drop=True)
        self.ratings = r

        self._users = r["userId"].to_numpy()
        self._items = r["item"].to_numpy()
        self._vals = r["rating"].to_numpy(dtype=np.float64)
        self._spans: dict[int, _Span] = {}
        if len(r):
            bounds = np.flatnonzero(np.diff(self._users)) + 1
            starts = np.concatenate([[0], bounds])
            stops = np.concatenate([bounds, [len(r)]])
            for s, e in zip(starts, stops):
                self._spans[int(self._users[s])] = _Span(int(s), int(e))

    # ------------------------------------------------------------------ basics
    @property
    def n_items(self) -> int:
        return len(self.movies)

    @property
    def user_ids(self) -> list[int]:
        return list(self._spans)

    def has_user(self, user_id: int) -> bool:
        return int(user_id) in self._spans

    def iter_users(self):
        """Yield ``(user_id, items, ratings)`` with interactions ordered by time."""
        for uid, sp in self._spans.items():
            yield uid, self._items[sp.start:sp.stop], self._vals[sp.start:sp.stop]

    def seen_items(self, user_id: int) -> set[int]:
        sp = self._spans.get(int(user_id))
        return set() if sp is None else set(self._items[sp.start:sp.stop].tolist())

    def user_history(self, user_id: int, threshold: float = LIKE_THRESHOLD) -> dict[int, float]:
        """Liked items (item index -> rating) ordered from oldest to newest."""
        sp = self._spans.get(int(user_id))
        if sp is None:
            return {}
        items = self._items[sp.start:sp.stop]
        vals = self._vals[sp.start:sp.stop]
        keep = vals >= threshold
        return {int(i): float(v) for i, v in zip(items[keep], vals[keep])}

    # ------------------------------------------------------------- matrices
    def interaction_matrix(self) -> sparse.csr_matrix:
        """Sparse users x items matrix of explicit ratings."""
        uidx = {u: k for k, u in enumerate(self._spans)}
        rows = np.fromiter((uidx[u] for u in self._users), dtype=np.int64, count=len(self._users))
        return sparse.csr_matrix(
            (self._vals.astype(np.float32), (rows, self._items)),
            shape=(len(uidx), self.n_items),
        )

    def item_counts(self) -> np.ndarray:
        return np.bincount(self._items, minlength=self.n_items)

    def movie_info(self, idx: int) -> dict:
        row = self.movies.iloc[int(idx)]
        return {
            "movie_id": int(row["movieId"]),
            "title": str(row["title"]),
            "genres": self.genres[int(idx)],
        }


# ---------------------------------------------------------------- synthetic data
_SYNTH_GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Drama",
                 "Fantasy", "Horror", "Musical", "Romance", "Sci-Fi", "Thriller"]


def make_synthetic(n_users: int = 300, n_items: int = 250, seed: int = 0):
    """Small synthetic dataset with taste clusters. Used for demos and tests only."""
    rng = np.random.default_rng(seed)
    n_clusters = 5
    cluster_genres = [set(rng.choice(_SYNTH_GENRES, size=3, replace=False)) for _ in range(n_clusters)]

    item_genres = []
    for _ in range(n_items):
        k = int(rng.integers(1, 4))
        item_genres.append(list(rng.choice(_SYNTH_GENRES, size=k, replace=False)))
    movies = pd.DataFrame({
        "movieId": np.arange(1, n_items + 1),
        "title": [f"Synthetic Movie {i + 1} ({1980 + i % 40})" for i in range(n_items)],
        "genres": ["|".join(g) for g in item_genres],
    })
    popularity = rng.pareto(1.5, n_items) + 1.0
    popularity /= popularity.sum()

    rows = []
    for uid in range(1, n_users + 1):
        prefs = cluster_genres[int(rng.integers(n_clusters))]
        match = np.array([np.mean([g in prefs for g in gs]) for gs in item_genres])
        p = popularity * (1.0 + 4.0 * match)
        p /= p.sum()
        n_r = int(rng.integers(25, 80))
        items = rng.choice(n_items, size=n_r, replace=False, p=p)
        base_ts = int(rng.integers(9_00_000_000, 9_50_000_000))
        ts = np.sort(rng.integers(0, 30_000_000, size=n_r)) + base_ts
        for it, t in zip(items, ts):
            rating = int(np.clip(round(2.8 + 1.8 * match[it] + rng.normal(0, 0.7)), 1, 5))
            rows.append((uid, int(it) + 1, rating, int(t)))
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    return movies, ratings


def write_movielens_format(movies: pd.DataFrame, ratings: pd.DataFrame, out_dir: str | Path) -> Path:
    """Write data in MovieLens-1M ``.dat`` format so the normal loader can read it."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "movies.dat", "w", encoding="latin-1") as f:
        for r in movies.itertuples(index=False):
            f.write(f"{r.movieId}::{r.title}::{r.genres}\n")
    with open(out / "ratings.dat", "w", encoding="latin-1") as f:
        for r in ratings.itertuples(index=False):
            f.write(f"{r.userId}::{r.movieId}::{r.rating}::{r.timestamp}\n")
    return out
