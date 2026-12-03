"""Train the two-tower model on the full dataset and save it to models/two_tower.npz."""
import argparse
import time

import _path  # noqa: F401
from app.config import Settings
from recsys.data import Dataset, load_movielens
from recsys.two_tower import TwoTowerRecommender

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--logq", type=float, default=0.5, help="popularity (logQ) correction strength, 0..1")
    ap.add_argument("--out", default=str(_path.ROOT / "models" / "two_tower.npz"))
    a = ap.parse_args()

    settings = Settings(data_dir=a.data_dir)
    data_dir = settings.resolve_data_dir()
    print("Data:", data_dir)
    ds = Dataset(*load_movielens(data_dir))
    t = time.time()
    model = TwoTowerRecommender(dim=a.dim, epochs=a.epochs, lr=a.lr, temperature=a.temperature,
                                logq_correction=a.logq, verbose=True).fit(ds)
    model.save(a.out)
    print(f"Saved {a.out} (trained in {time.time() - t:.0f}s)")
