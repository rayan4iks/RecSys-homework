"""FastAPI application exposing the movie recommenders."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request

from .config import Settings
from .monitoring import StatsCollector
from .schemas import (HealthResponse, ModelName, Movie, RecommendationResponse,
                      RecommendRequest, SimilarModelName)
from .service import RecommenderService, UnknownMovieError, UnknownUserError

logging.basicConfig(level=logging.INFO)

DESCRIPTION = """
Movie recommendation service built on MovieLens 1M.

Models: `popularity`, `content` (genre TF-IDF), `item_cf` (item-based collaborative filtering),
`hybrid`, and `two_tower` (neural retrieval model). New users can be served by sending
`liked_movie_ids`; if there is no history at all, the service falls back to popularity.
"""


def get_service(request: Request) -> RecommenderService:
    return request.app.state.service


def get_stats(request: Request) -> StatsCollector:
    return request.app.state.stats


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = RecommenderService.load(settings)
        app.state.stats = StatsCollector()
        yield

    app = FastAPI(title="Movie Recommender API", version="1.0.0",
                  description=DESCRIPTION, lifespan=lifespan)

    @app.middleware("http")
    async def add_process_time(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
        return response

    @app.get("/", include_in_schema=False)
    def root():
        return {"service": "Movie Recommender API", "docs": "/docs", "health": "/health"}

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(service: RecommenderService = Depends(get_service)):
        return service.health()

    @app.get("/stats", tags=["system"])
    def stats(collector: StatsCollector = Depends(get_stats)):
        """Request counts, latency percentiles and fallback rate per model."""
        return collector.snapshot()

    @app.get("/movies", response_model=list[Movie], tags=["movies"])
    def search_movies(query: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=50),
                      service: RecommenderService = Depends(get_service)):
        return service.search_movies(query, limit)

    @app.get("/movies/{movie_id}", response_model=Movie, tags=["movies"])
    def get_movie(movie_id: int, service: RecommenderService = Depends(get_service)):
        try:
            return service.get_movie(movie_id)
        except UnknownMovieError as e:
            raise HTTPException(status_code=404, detail=str(e))

    def _timed(collector: StatsCollector, model: str, fn):
        start = time.perf_counter()
        try:
            result = fn()
        except UnknownUserError as e:
            collector.record_error()
            raise HTTPException(status_code=404, detail=str(e))
        except UnknownMovieError as e:
            collector.record_error()
            raise HTTPException(status_code=422, detail=str(e))
        collector.record(model, (time.perf_counter() - start) * 1000, result["fallback_used"])
        return result

    @app.get("/recommend/popular", response_model=RecommendationResponse, tags=["recommendations"])
    def recommend_popular(n: int = Query(10, ge=1, le=50), genre: str | None = None,
                          service: RecommenderService = Depends(get_service),
                          collector: StatsCollector = Depends(get_stats)):
        return _timed(collector, "popularity", lambda: service.popular(n, genre))

    @app.get("/recommend/user/{user_id}", response_model=RecommendationResponse,
             tags=["recommendations"])
    def recommend_for_user(user_id: int, model: ModelName = ModelName.hybrid,
                           n: int = Query(10, ge=1, le=50),
                           service: RecommenderService = Depends(get_service),
                           collector: StatsCollector = Depends(get_stats)):
        return _timed(collector, model.value,
                      lambda: service.recommend(model.value, n=n, user_id=user_id))

    @app.post("/recommend", response_model=RecommendationResponse, tags=["recommendations"])
    def recommend(body: RecommendRequest,
                  service: RecommenderService = Depends(get_service),
                  collector: StatsCollector = Depends(get_stats)):
        return _timed(collector, body.model.value, lambda: service.recommend(
            body.model.value, n=body.n, user_id=body.user_id,
            liked_movie_ids=body.liked_movie_ids, exclude_movie_ids=body.exclude_movie_ids))

    @app.get("/similar/{movie_id}", response_model=RecommendationResponse, tags=["recommendations"])
    def similar_movies(movie_id: int, model: SimilarModelName = SimilarModelName.item_cf,
                       n: int = Query(10, ge=1, le=50),
                       service: RecommenderService = Depends(get_service)):
        try:
            return service.similar(movie_id, model.value, n)
        except UnknownMovieError as e:
            raise HTTPException(status_code=404, detail=str(e))

    return app


app = create_app()
