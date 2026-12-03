"""Pydantic request/response models for the API."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ModelName(str, Enum):
    popularity = "popularity"
    content = "content"
    item_cf = "item_cf"
    hybrid = "hybrid"
    two_tower = "two_tower"


class SimilarModelName(str, Enum):
    content = "content"
    item_cf = "item_cf"
    two_tower = "two_tower"


class Movie(BaseModel):
    movie_id: int
    title: str
    genres: list[str]


class RecommendedMovie(Movie):
    score: float


class RecommendationResponse(BaseModel):
    model: str = Field(description="Model that produced the list")
    requested_model: str
    user_id: int | None = None
    fallback_used: bool = Field(description="True if the popularity fallback replaced the requested model")
    count: int
    recommendations: list[RecommendedMovie]


class RecommendRequest(BaseModel):
    """Recommendations for a known user and/or for a new user described by liked movies."""

    model_config = ConfigDict(json_schema_extra={
        "example": {"model": "two_tower", "n": 5, "liked_movie_ids": [1, 2, 3]}
    })

    model: ModelName = ModelName.hybrid
    n: int = Field(10, ge=1, le=50, description="Number of movies to return")
    user_id: int | None = Field(None, ge=1, description="Existing user (history read from the data)")
    liked_movie_ids: list[int] = Field(default_factory=list, max_length=200,
                                       description="Movies a (new) user likes, oldest first")
    exclude_movie_ids: list[int] = Field(default_factory=list, max_length=500)

    @field_validator("liked_movie_ids", "exclude_movie_ids")
    @classmethod
    def _dedupe(cls, v: list[int]) -> list[int]:
        return list(dict.fromkeys(v))  # keeps order, drops duplicates


class HealthResponse(BaseModel):
    status: str
    dataset: str = Field(description="Folder name of the dataset being served (ml-1m or sample)")
    n_movies: int
    n_users: int
    n_ratings: int
    models: list[str]
