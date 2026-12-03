import numpy as np
import pytest

from recsys.content_based import ContentBasedRecommender
from recsys.data import Dataset
from recsys.hybrid import HybridRecommender
from recsys.item_cf import ItemBasedCF
from recsys.popularity import PopularityRecommender
from recsys.two_tower import TwoTowerRecommender

import pandas as pd


@pytest.fixture(scope="module")
def fitted(ds):
    pop = PopularityRecommender().fit(ds)
    content = ContentBasedRecommender().fit(ds)
    cf = ItemBasedCF().fit(ds)
    hybrid = HybridRecommender(cf, content, pop).fit(ds)
    two = TwoTowerRecommender(dim=8, epochs=3, batch_size=128).fit(ds)
    return {"popularity": pop, "content": content, "item_cf": cf, "hybrid": hybrid, "two_tower": two}


def test_bayesian_popularity_penalises_few_votes():
    movies = pd.DataFrame({"movieId": [1, 2, 3], "title": ["A", "B", "C"],
                           "genres": ["Drama", "Drama", "Drama"]})
    rows = [(1, 1, 5, 1)]                                   # A: a single 5-star vote
    rows += [(u, 2, 4, 1) for u in range(2, 52)]            # B: fifty 4-star votes
    rows += [(u, 3, 2, 1) for u in range(2, 52)]            # C: fifty 2-star votes
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    pop = PopularityRecommender().fit(Dataset(movies, ratings))
    assert pop.scores[1] > pop.scores[0] > pop.scores[2]    # B > A (few votes) > C


@pytest.mark.parametrize("name", ["popularity", "content", "item_cf", "hybrid", "two_tower"])
def test_recommend_shape_and_exclusion(fitted, ds, name):
    uid = ds.user_ids[3]
    history, seen = ds.user_history(uid), ds.seen_items(uid)
    recs = fitted[name].recommend(history, n=10, exclude=seen)
    ids = [i for i, _ in recs]
    assert len(ids) == 10 and len(set(ids)) == 10
    assert not set(ids) & seen
    scores = [s for _, s in recs]
    assert scores == sorted(scores, reverse=True)


def test_content_model_prefers_same_genre(fitted, ds):
    idx = next(i for i, g in enumerate(ds.genres) if len(g) == 1)
    genre = ds.genres[idx][0]
    recs = fitted["content"].recommend({idx: 5.0}, n=5, exclude={idx})
    assert all(genre in ds.genres[i] for i, _ in recs)


def test_item_cf_similarity_is_symmetric_without_self_links(fitted):
    s = fitted["item_cf"].sim
    assert np.allclose(s, s.T, atol=1e-5)
    assert np.allclose(np.diag(s), 0.0)


def test_empty_history_gives_zero_scores_for_personalised_models(fitted, ds):
    for name in ("content", "item_cf", "two_tower"):
        assert not fitted[name].score({}).any()


def test_two_tower_gradients_match_finite_differences(ds):
    model = TwoTowerRecommender(dim=5, max_history=3, dtype=np.float64, seed=1)
    model._setup(ds)
    rng = np.random.default_rng(0)
    hist = rng.integers(0, ds.n_items + 1, (6, 3))
    items = rng.integers(0, ds.n_items, 6)
    items[1] = items[0]  # duplicate target in the batch must be masked consistently
    _, grads = model.loss_and_grads(hist, items)
    for key, param in model.params.items():
        flat = param.reshape(-1)
        for j in rng.choice(flat.size, 5, replace=False):
            if key == "Eh" and j // param.shape[1] == model.pad:
                continue
            old, eps = flat[j], 1e-6
            flat[j] = old + eps
            lp, _ = model.loss_and_grads(hist, items)
            flat[j] = old - eps
            lm, _ = model.loss_and_grads(hist, items)
            flat[j] = old
            numeric = (lp - lm) / (2 * eps)
            assert np.isclose(numeric, grads[key].reshape(-1)[j], rtol=1e-4, atol=1e-7), key


def test_two_tower_training_reduces_loss(ds):
    model = TwoTowerRecommender(dim=8, epochs=6, batch_size=128, seed=0).fit(ds)
    assert model.loss_history[-1] < model.loss_history[0]


def test_two_tower_save_load_roundtrip(fitted, ds, tmp_path):
    model = fitted["two_tower"]
    path = tmp_path / "tt.npz"
    model.save(path)
    loaded = TwoTowerRecommender.load(path, ds)
    hist = ds.user_history(ds.user_ids[0])
    assert np.allclose(model.score(hist), loaded.score(hist), atol=1e-5)


def test_two_tower_load_rejects_other_dataset(fitted, ds, tmp_path):
    path = tmp_path / "tt.npz"
    fitted["two_tower"].save(path)
    small = Dataset(ds.movies.iloc[:10], ds.ratings[["userId", "movieId", "rating", "timestamp"]])
    with pytest.raises(ValueError):
        TwoTowerRecommender.load(path, small)
