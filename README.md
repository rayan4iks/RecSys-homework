# Movie Recommendation System

Course project for Software Engineering / Recommender Systems (MovieLens 1M).

* **Task 1** - popularity baseline, content-based and item-based collaborative filtering, offline evaluation (`main.py`).
* **Task 2** - a modern **Two-Tower** neural recommender, a **FastAPI** service for all models, **pytest** tests and
  a **GitHub Actions** pipeline.

Full write-up: [REPORT.md](REPORT.md).

## Dataset

MovieLens 1M from GroupLens: 1,000,209 ratings from 6,040 users on 3,883 movies (ratings are integers 1-5).
Source: https://grouplens.org/datasets/movielens/1m/

Put `ml-1m.zip` into `data/`. It is unpacked automatically to `data/ml-1m/` (by `main.py` and by the API/scripts).
Without internet access to the file you can run `python scripts/download_data.py`. If no real data is found, the
project falls back to a tiny **synthetic** demo dataset in `data/sample/` (titles "Synthetic Movie N") - it exists only
so that the tests and a first start work out of the box.

## Models

| name | idea |
|---|---|
| `popularity` | Bayesian weighted rating (fallback for new users) |
| `content` | TF-IDF of genres + cosine similarity to the user's liked movies |
| `item_cf` | cosine similarity between movie rating vectors (with shrinkage) |
| `hybrid` | blend of normalised item_cf, content and popularity scores |
| `two_tower` | user tower (history -> vector) and item tower (id + genres -> vector); trained with in-batch sampled softmax; pure NumPy |

## Installation (PyCharm / terminal)

Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
```

## Running

| what | command | Windows shortcut |
|---|---|---|
| Task 1 script (3 models, prints recommendations, writes `results/evaluation_metrics.csv`) | `python main.py` | `run_project.bat` |
| train the Two-Tower model (~90 s, saves `models/two_tower.npz`) | `python scripts/train.py` | |
| evaluate all 5 models (writes `results/evaluation_metrics_all_models.csv`) | `python scripts/evaluate.py --users 1000` | `run_evaluation.bat` |
| start the API (docs at http://127.0.0.1:8000/docs) | `python -m uvicorn app.main:app --reload` | `run_api.bat` |
| run the tests | `python -m pytest -v` | `run_tests.bat` |

`main.py` takes no command-line arguments (the old `--user/--top-k` flags from the first README never existed).

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | status, served dataset, size, models |
| GET | `/stats` | request counts, p50/p95 latency, fallback rate per model |
| GET | `/movies?query=toy` | title search |
| GET | `/movies/{movie_id}` | movie details |
| GET | `/recommend/popular?n=10&genre=Comedy` | popularity baseline |
| GET | `/recommend/user/{user_id}?model=two_tower&n=10` | recommendations for an existing user |
| POST | `/recommend` | new user: `{"model":"two_tower","n":5,"liked_movie_ids":[1,2,3]}` |
| GET | `/similar/{movie_id}?model=item_cf&n=10` | "you may also like" for a movie |

`model` is one of `popularity`, `content`, `item_cf`, `hybrid`, `two_tower`. A user without history receives
popularity results and `fallback_used: true`. Errors: 404 unknown user/movie id in the path, 422 invalid input.

```bash
curl "http://127.0.0.1:8000/recommend/user/1?model=two_tower&n=5"
curl -X POST http://127.0.0.1:8000/recommend -H "Content-Type: application/json" -d "{\"model\":\"hybrid\",\"n\":5,\"liked_movie_ids\":[1,2,3]}"
```

If `models/two_tower.npz` is missing, the API trains the model at start-up (about 90 s on MovieLens 1M).

Environment variables: `RECSYS_DATA_DIR`, `RECSYS_MODEL_DIR`, `RECSYS_EPOCHS`.

## Tests and CI

`python -m pytest` runs about 40 tests on a small synthetic dataset (no download, a few seconds): data loading,
metric formulas, every model, a numerical **gradient check** of the two-tower backpropagation, model save/load, the
service layer and all HTTP endpoints including validation errors.
`.github/workflows/tests.yml` runs the tests on every push and pull request (Python 3.10, 3.11, 3.12).

## Project structure

```text
RecSys-homework/
├── main.py                  # Task 1 script (unchanged)
├── recsys/                  # models, evaluation, data utils (reusable classes)
│   ├── popularity.py  content_based.py  item_cf.py  hybrid.py  two_tower.py
│   └── evaluation.py  data.py  base.py
├── app/                     # FastAPI: main.py, schemas.py, service.py, monitoring.py, config.py
├── scripts/                 # train.py, evaluate.py, download_data.py, generate_sample_data.py
├── tests/                   # pytest tests (data, models, service, API)
├── data/                    # ml-1m.zip (not in git), ml-1m/ (not in git), sample/ (synthetic demo data)
├── models/                  # two_tower.npz (not in git)
├── results/                 # CSV results
├── .github/workflows/tests.yml
├── requirements.txt  requirements-dev.txt  pytest.ini
├── run_project.bat  run_api.bat  run_tests.bat  run_evaluation.bat
├── README.md  REPORT.md
```
