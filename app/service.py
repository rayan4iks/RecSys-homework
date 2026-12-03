"""Application service: owns the dataset and fitted models, converts ids <-> indices."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from recsys.base import top_n
from recsys.content_based import ContentBasedRecommender
from recsys.data import Dataset, load_movielens
from recsys.hybrid import HybridRecommender
from recsys.item_cf import ItemBasedCF
from recsys.popularity import PopularityRecommender
from recsys.two_tower import TwoTowerRecommender

from .config import Settings

log = logging.getLogger("recsys.service")

MODEL_NAMES = ("popularity", "content", "item_cf", "hybrid", "two_tower")


class UnknownUserError(LookupError):
    pass


class UnknownMovieError(LookupError):
    pass


class RecommenderService:
    def __init__(self, ds: Dataset, models: dict, data_source: str = "unknown"):
        self.ds = ds
        self.data_source = data_source
        self.models = models
        self.fallback = models["popularity"]

    # ------------------------------------------------------------------ build
    @classmethod
    def load(cls, settings: Settings | None = None) -> "RecommenderService":
        settings = settings or Settings.from_env()
        data_dir = settings.resolve_data_dir()
        log.info("Loading data from %s", data_dir)
        movies, ratings = load_movielens(data_dir)
        ds = Dataset(movies, ratings)
        return cls.from_dataset(ds, settings, data_source=Path(data_dir).name)

    @classmethod
    def from_dataset(cls, ds: Dataset, settings: Settings | None = None,
                     data_source: str = "unknown") -> "RecommenderService":
        settings = settings or Settings()
        pop = PopularityRecommender().fit(ds)
        content = ContentBasedRecommender().fit(ds)
        cf = ItemBasedCF().fit(ds)
        hybrid = HybridRecommender(cf, content, pop).fit(ds)
        two_tower = cls._load_or_train_two_tower(ds, settings)
        models = {"popularity": pop, "content": content, "item_cf": cf,
                  "hybrid": hybrid, "two_tower": two_tower}
        return cls(ds, models, data_source)

    @staticmethod
    def _load_or_train_two_tower(ds: Dataset, settings: Settings) -> TwoTowerRecommender:
        path = Path(settings.model_dir) / "two_tower.npz"
        try:
            model = TwoTowerRecommender.load(path, ds)
            log.info("Loaded two-tower model from %s", path)
            return model
        except (FileNotFoundError, ValueError, KeyError):
            log.warning("No usable saved two-tower model at %s - training (%d epochs). "
                        "Run `python scripts/train.py` once to avoid this delay.",
                        path, settings.two_tower_epochs)
            model = TwoTowerRecommender(epochs=settings.two_tower_epochs).fit(ds)
            try:
                model.save(path)
            except OSError:
                log.warning("Could not save the model to %s", path)
            return model

    # ---------------------------------------------------------------- helpers
    def _idx(self, movie_id: int) -> int:
        try:
            return self.ds.id2idx[int(movie_id)]
        except KeyError:
            raise UnknownMovieError(f"Unknown movie id: {movie_id}") from None

    def _format(self, recs: list[tuple[int, float]]) -> list[dict]:
        return [{**self.ds.movie_info(i), "score": float(s)} for i, s in recs]

    def health(self) -> dict:
        return {"status": "ok", "dataset": self.data_source, "n_movies": self.ds.n_items, "n_users": len(self.ds.user_ids),
                "n_ratings": int(len(self.ds.ratings)), "models": list(MODEL_NAMES)}

    def get_movie(self, movie_id: int) -> dict:
        return self.ds.movie_info(self._idx(movie_id))

    def search_movies(self, query: str, limit: int = 10) -> list[dict]:
        mask = self.ds.movies["title"].str.contains(query, case=False, regex=False)
        return [self.ds.movie_info(i) for i in np.flatnonzero(mask.to_numpy())[:limit]]

    # ------------------------------------------------------------- recommend
    def recommend(self, model: str, n: int = 10, user_id: int | None = None,
                  liked_movie_ids: list[int] | None = None,
                  exclude_movie_ids: list[int] | None = None) -> dict:
        history: dict[int, float] = {}
        seen: set[int] = set()
        if user_id is not None:
            if not self.ds.has_user(user_id):
                raise UnknownUserError(f"Unknown user id: {user_id}")
            history = dict(self.ds.user_history(user_id))
            seen |= self.ds.seen_items(user_id)
        for mid in liked_movie_ids or []:
            idx = self._idx(mid)
            history.pop(idx, None)
            history[idx] = 5.0  # explicit "like" from the request, treated as the newest
            seen.add(idx)
        for mid in exclude_movie_ids or []:
            seen.add(self._idx(mid))

        used = model
        fallback = False
        if model != "popularity" and not history:
            used, fallback = "popularity", True  # cold start: nothing to personalise on
        recs = self.models[used].recommend(history, n=n, exclude=seen)
        return {"model": used, "requested_model": model, "user_id": user_id,
                "fallback_used": fallback, "count": len(recs), "recommendations": self._format(recs)}

    def popular(self, n: int = 10, genre: str | None = None) -> dict:
        scores = self.fallback.score({}).astype(np.float64)
        if genre:
            mask = np.array([genre.lower() in (g.lower() for g in gs) for gs in self.ds.genres])
            if not mask.any():
                raise UnknownMovieError(f"No movies with genre: {genre}")
            scores[~mask] = -np.inf
        recs = top_n(scores, n)
        return {"model": "popularity", "requested_model": "popularity", "user_id": None,
                "fallback_used": False, "count": len(recs), "recommendations": self._format(recs)}

    def similar(self, movie_id: int, model: str = "item_cf", n: int = 10) -> dict:
        idx = self._idx(movie_id)
        scores = np.array(self.models[model].similar_items(idx), dtype=np.float64)
        scores[idx] = -np.inf
        recs = top_n(scores, n)
        return {"model": model, "requested_model": model, "user_id": None,
                "fallback_used": False, "count": len(recs), "recommendations": self._format(recs)}
