"""Download MovieLens 1M into data/ml-1m (needs internet, ~6 MB)."""
import _path  # noqa: F401
from recsys.data import download_movielens_1m

if __name__ == "__main__":
    print("Dataset ready in", download_movielens_1m(_path.ROOT / "data"))
