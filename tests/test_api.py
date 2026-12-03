"""HTTP-level tests of the FastAPI app (uses the synthetic dataset, no download needed)."""
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture(scope="module")
def client(data_dir, tmp_path_factory):
    settings = Settings(data_dir=data_dir, model_dir=tmp_path_factory.mktemp("models"),
                        two_tower_epochs=2)
    with TestClient(create_app(settings)) as c:  # `with` runs the startup (model loading)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["n_movies"] == 150
    assert "two_tower" in body["models"]


def test_process_time_header(client):
    assert float(client.get("/health").headers["X-Process-Time-ms"]) >= 0


def test_popular(client):
    r = client.get("/recommend/popular", params={"n": 5})
    assert r.status_code == 200
    assert len(r.json()["recommendations"]) == 5


def test_popular_unknown_genre_is_422(client):
    assert client.get("/recommend/popular", params={"genre": "NoSuchGenre"}).status_code == 422


@pytest.mark.parametrize("model", ["popularity", "content", "item_cf", "hybrid", "two_tower"])
def test_recommend_for_known_user(client, model):
    r = client.get("/recommend/user/1", params={"model": model, "n": 7})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 7 and body["model"] == model and body["user_id"] == 1
    first = body["recommendations"][0]
    assert {"movie_id", "title", "genres", "score"} <= first.keys()


def test_unknown_user_is_404(client):
    assert client.get("/recommend/user/999999").status_code == 404


def test_invalid_model_is_422(client):
    assert client.get("/recommend/user/1", params={"model": "magic"}).status_code == 422


def test_post_recommend_new_user(client):
    r = client.post("/recommend", json={"model": "two_tower", "n": 5, "liked_movie_ids": [1, 2, 3]})
    assert r.status_code == 200
    ids = {m["movie_id"] for m in r.json()["recommendations"]}
    assert not ids & {1, 2, 3}


def test_post_recommend_cold_start_fallback(client):
    r = client.post("/recommend", json={"model": "item_cf"})
    assert r.status_code == 200
    assert r.json()["fallback_used"] is True and r.json()["model"] == "popularity"


def test_post_recommend_validation(client):
    assert client.post("/recommend", json={"n": 0}).status_code == 422
    assert client.post("/recommend", json={"n": 500}).status_code == 422
    assert client.post("/recommend", json={"liked_movie_ids": ["abc"]}).status_code == 422
    assert client.post("/recommend", json={"liked_movie_ids": [999999]}).status_code == 422


def test_similar_and_movie_lookup(client):
    r = client.get("/similar/1", params={"model": "content", "n": 4})
    assert r.status_code == 200 and r.json()["count"] == 4
    assert client.get("/similar/999999").status_code == 404
    assert client.get("/movies/1").status_code == 200
    assert client.get("/movies/999999").status_code == 404
    assert client.get("/movies", params={"query": "Synthetic", "limit": 3}).status_code == 200


def test_stats_counts_requests(client):
    client.get("/recommend/user/2", params={"model": "hybrid"})
    body = client.get("/stats").json()
    assert body["total_recommendation_requests"] >= 1
    assert "hybrid" in body["models"] and "latency_ms_p95" in body["models"]["hybrid"]
