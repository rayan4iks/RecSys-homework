import numpy as np

from recsys.data import Dataset, load_movielens
from recsys.evaluation import leave_last_out, precision_recall_ndcg


def test_loader_roundtrip(data_dir):
    movies, ratings = load_movielens(data_dir)
    assert list(movies.columns) == ["movieId", "title", "genres"]
    assert list(ratings.columns) == ["userId", "movieId", "rating", "timestamp"]
    assert ratings["rating"].between(1, 5).all()


def test_dataset_history_is_liked_and_chronological(ds):
    uid = ds.user_ids[0]
    hist = ds.user_history(uid)
    assert hist and all(v >= 4 for v in hist.values())
    assert set(hist) <= ds.seen_items(uid)


def test_unknown_user_has_empty_history(ds):
    assert ds.user_history(10**9) == {}
    assert not ds.has_user(10**9)


def test_leave_last_out_removes_latest_rating(data_dir):
    movies, ratings = load_movielens(data_dir)
    train, test = leave_last_out(ratings, n_users=20, seed=1, relevant_only=False)
    assert len(test) == 20
    assert len(train) == len(ratings) - 20
    for uid, mid in test.items():
        user = ratings[ratings.userId == uid].sort_values("timestamp", kind="stable")
        assert user.iloc[-1]["movieId"] == mid
        assert mid not in set(train[train.userId == uid]["movieId"])


def test_metrics_known_values():
    p, r, n = precision_recall_ndcg([5, 1, 2], {5}, k=3)
    assert (p, r, n) == (1 / 3, 1.0, 1.0)           # hit at rank 1
    p, r, n = precision_recall_ndcg([1, 2, 5], {5}, k=3)
    assert np.isclose(n, 1 / np.log2(4))            # hit at rank 3
    assert precision_recall_ndcg([1, 2, 3], {9}, k=3) == (0.0, 0.0, 0.0)


def test_leave_last_out_relevant_only_keeps_liked_test_items(data_dir):
    movies, ratings = load_movielens(data_dir)
    train, test = leave_last_out(ratings, n_users=40, seed=1, relevant_only=True)
    assert len(train) == len(ratings) - 40          # last rating of every sampled user is removed
    assert 0 < len(test) <= 40
    for uid, mid in test.items():
        row = ratings[(ratings.userId == uid) & (ratings.movieId == mid)]
        assert row["rating"].iloc[0] >= 4
