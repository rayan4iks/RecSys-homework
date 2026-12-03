import pytest

from app.config import Settings
from app.service import RecommenderService, UnknownMovieError, UnknownUserError


@pytest.fixture(scope="module")
def service(ds, tmp_path_factory):
    settings = Settings(model_dir=tmp_path_factory.mktemp("models"), two_tower_epochs=2)
    return RecommenderService.from_dataset(ds, settings)


def test_known_user_recommendations_exclude_seen(service, ds):
    uid = ds.user_ids[0]
    out = service.recommend("item_cf", n=5, user_id=uid)
    seen_ids = {int(ds.movie_ids[i]) for i in ds.seen_items(uid)}
    assert out["count"] == 5 and not out["fallback_used"]
    assert not {r["movie_id"] for r in out["recommendations"]} & seen_ids


def test_new_user_with_likes(service):
    out = service.recommend("two_tower", n=5, liked_movie_ids=[1, 2, 3])
    ids = {r["movie_id"] for r in out["recommendations"]}
    assert out["model"] == "two_tower" and not ids & {1, 2, 3}


def test_cold_start_falls_back_to_popularity(service):
    out = service.recommend("hybrid", n=5)
    assert out["fallback_used"] and out["model"] == "popularity"


def test_errors(service):
    with pytest.raises(UnknownUserError):
        service.recommend("hybrid", user_id=10**9)
    with pytest.raises(UnknownMovieError):
        service.recommend("hybrid", liked_movie_ids=[10**9])


def test_popular_genre_filter(service, ds):
    genre = ds.genres[0][0]
    out = service.popular(n=5, genre=genre)
    assert all(genre in r["genres"] for r in out["recommendations"])


def test_similar_excludes_query_movie(service):
    for model in ("item_cf", "content", "two_tower"):
        out = service.similar(1, model, n=5)
        assert 1 not in {r["movie_id"] for r in out["recommendations"]}
