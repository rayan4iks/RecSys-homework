"""Runtime settings (can be overridden with environment variables)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from recsys.data import ensure_movielens_1m

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    data_dir: Path | None = None          # RECSYS_DATA_DIR
    model_dir: Path = ROOT / "models"     # RECSYS_MODEL_DIR
    two_tower_epochs: int = 10            # RECSYS_EPOCHS (used only if no saved model exists)

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        if os.getenv("RECSYS_DATA_DIR"):
            s.data_dir = Path(os.environ["RECSYS_DATA_DIR"])
        if os.getenv("RECSYS_MODEL_DIR"):
            s.model_dir = Path(os.environ["RECSYS_MODEL_DIR"])
        if os.getenv("RECSYS_EPOCHS"):
            s.two_tower_epochs = int(os.environ["RECSYS_EPOCHS"])
        return s

    def resolve_data_dir(self) -> Path:
        """Explicit dir > real MovieLens 1M > bundled synthetic demo data."""
        if self.data_dir is not None:
            return Path(self.data_dir)
        real = ensure_movielens_1m(ROOT / "data")   # also unpacks data/ml-1m.zip if it is there
        if real is not None:
            return real
        sample = ROOT / "data" / "sample"
        if (sample / "ratings.dat").exists():
            return sample
        raise FileNotFoundError(
            "No dataset found. Put ml-1m.zip into the data/ folder, run "
            "`python scripts/download_data.py` or `python scripts/generate_sample_data.py`."
        )
