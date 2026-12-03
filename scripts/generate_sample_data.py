"""Create the tiny synthetic demo dataset in data/sample (MovieLens-1M file format)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recsys.data import make_synthetic, write_movielens_format  # noqa: E402

if __name__ == "__main__":
    movies, ratings = make_synthetic(n_users=300, n_items=250, seed=0)
    out = write_movielens_format(movies, ratings, Path(__file__).resolve().parent.parent / "data" / "sample")
    print(f"Wrote {len(movies)} movies and {len(ratings)} ratings to {out}")
