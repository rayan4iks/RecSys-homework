# Movie Recommendation System

Course project for Software Engineering / Recommender Systems.

## Dataset

MovieLens 1M from GroupLens: 1,000,209 ratings from 6,040 users on 3,706 movies. Dataset source:
https://grouplens.org/datasets/movielens/1m/

The project automatically downloads `ml-1m.zip` on the first run. If automatic download is unavailable, download the archive manually and place it in `data/`, then extract it so that `data/ml-1m/ratings.dat` and `data/ml-1m/movies.dat` exist.

## Implemented approaches

1. Popularity-based baseline with Bayesian-style weighting.
2. Content-based recommendation using TF-IDF on movie genres and cosine similarity.
3. Item-based collaborative filtering using cosine similarity between movie rating vectors.

## Installation in PyCharm

1. Open this folder as a project.
2. Create a Python 3.10+ virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run `main.py`.

Example:

```bash
python main.py --user 1 --top-k 10
```

For a faster demo without evaluation:

```bash
python main.py --user 1 --skip-evaluation
```

For evaluation on 500 users:

```bash
python main.py --max-users 500
```

## Output

The program prints recommendations for three methods and writes offline evaluation metrics to:

`results/evaluation_metrics.csv`

Metrics:
- Precision@10
- Recall@10
- NDCG@10

## Project structure

```text
recsys_project/
├── main.py
├── requirements.txt
├── README.md
├── REPORT.md
├── data/
│   └── ml-1m/          # dataset appears here after download/extraction
└── results/
    └── evaluation_metrics.csv
```
