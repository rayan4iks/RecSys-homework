"""Shared fixtures: a small synthetic dataset so tests need no download."""
import pytest

from recsys.data import Dataset, load_movielens, make_synthetic, write_movielens_format


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    movies, ratings = make_synthetic(n_users=120, n_items=150, seed=7)
    return write_movielens_format(movies, ratings, tmp_path_factory.mktemp("ml"))


@pytest.fixture(scope="session")
def ds(data_dir):
    return Dataset(*load_movielens(data_dir))
