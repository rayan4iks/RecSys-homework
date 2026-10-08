import os
import zipfile
import math
import time
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ZIP_PATH = os.path.join(DATA_DIR, "ml-1m.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "ml-1m")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

TOP_K = 10
MIN_RATINGS = 100
RELEVANT_RATING = 4.0
EVAL_USERS = 200


def prepare_dataset():
    if not os.path.exists(ZIP_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {ZIP_PATH}\n"
            "Place ml-1m.zip inside the data folder."
        )
    ratings_file = os.path.join(EXTRACT_DIR, "ratings.dat")
    movies_file = os.path.join(EXTRACT_DIR, "movies.dat")
    if not os.path.exists(ratings_file) or not os.path.exists(movies_file):
        print("Extracting MovieLens 1M dataset...")
        os.makedirs(EXTRACT_DIR, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as z:
            z.extractall(DATA_DIR)
        print("Dataset extracted successfully.")
    else:
        print("Dataset is already extracted.")
    return ratings_file, movies_file


def load_data():
    ratings_file, movies_file = prepare_dataset()
    print("Loading dataset...")
    ratings = pd.read_csv(
        ratings_file, sep="::", engine="python",
        names=["userId", "movieId", "rating", "timestamp"],
        encoding="latin-1"
    )
    movies = pd.read_csv(
        movies_file, sep="::", engine="python",
        names=["movieId", "title", "genres"],
        encoding="latin-1"
    )
    print(f"Users: {ratings.userId.nunique():,}")
    print(f"Movies: {movies.movieId.nunique():,}")
    print(f"Ratings: {len(ratings):,}")
    return ratings, movies


def popularity_recommender(ratings, movies, min_ratings=100, top_n=10):
    stats = ratings.groupby("movieId").agg(
        rating_count=("rating", "count"),
        average_rating=("rating", "mean")
    ).reset_index()
    stats = stats[stats.rating_count >= min_ratings].copy()
    # Bayesian-style weighted rating prevents tiny samples from dominating.
    C = ratings.rating.mean()
    m = min_ratings
    stats["weighted_rating"] = (
        (stats.rating_count / (stats.rating_count + m)) * stats.average_rating
        + (m / (stats.rating_count + m)) * C
    )
    out = stats.sort_values(
        ["weighted_rating", "rating_count"], ascending=[False, False]
    ).head(top_n).merge(movies, on="movieId")
    return out[["movieId", "title", "genres", "average_rating",
                "rating_count", "weighted_rating"]]


def build_content_model(movies):
    movies = movies.copy().reset_index(drop=True)
    movies["content"] = (
        movies["genres"].fillna("").str.replace("|", " ", regex=False)
        + " " + movies["title"].fillna("").str.replace(r"\(\d{4}\)", "", regex=True)
    )
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(movies["content"])
    return movies, vectorizer, matrix


def content_based_recommender(movie_title, movies, content_matrix, top_n=10):
    matches = movies[movies.title.str.lower() == movie_title.lower()]
    if matches.empty:
        matches = movies[movies.title.str.lower().str.contains(
            movie_title.lower(), regex=False, na=False
        )]
    if matches.empty:
        return pd.DataFrame()
    idx = matches.index[0]
    scores = cosine_similarity(content_matrix[idx], content_matrix).ravel()
    order = np.argsort(scores)[::-1]
    indices = [i for i in order if i != idx][:top_n]
    result = movies.iloc[indices].copy()
    result["similarity"] = scores[indices]
    return result[["movieId", "title", "genres", "similarity"]]


def build_item_model(ratings):
    print("Building item-based collaborative filtering model...")
    matrix = ratings.pivot_table(
        index="userId", columns="movieId", values="rating", fill_value=0
    )
    similarity = cosine_similarity(matrix.T)
    return matrix, pd.DataFrame(
        similarity, index=matrix.columns, columns=matrix.columns
    )


def collaborative_recommender(user_id, user_movie_matrix, item_similarity, movies, top_n=10):
    if user_id not in user_movie_matrix.index:
        return pd.DataFrame()
    user_vector = user_movie_matrix.loc[user_id].to_numpy(dtype=float)
    similarity_matrix = item_similarity.to_numpy(dtype=float)
    scores = user_vector @ similarity_matrix
    rated_mask = user_vector > 0
    scores[rated_mask] = -np.inf
    top_indices = np.argsort(scores)[::-1][:top_n]
    movie_ids = user_movie_matrix.columns.to_numpy()[top_indices]
    score_values = scores[top_indices]
    result = movies[movies.movieId.isin(movie_ids)].copy()
    score_map = dict(zip(movie_ids, score_values))
    result["recommendation_score"] = result.movieId.map(score_map)
    return result.sort_values("recommendation_score", ascending=False)[
        ["movieId", "title", "genres", "recommendation_score"]
    ]

def leave_one_out_split(ratings, eval_users=1000):
    ratings = ratings.sort_values(["userId", "timestamp"])
    eligible = ratings.groupby("userId").size()
    eligible = eligible[eligible >= 5].index
    selected = list(eligible[:eval_users])
    test_idx = ratings[ratings.userId.isin(selected)].groupby("userId").tail(1).index
    test = ratings.loc[test_idx]
    train = ratings.drop(test_idx)
    return train, test, selected


def recommend_popularity_ids(train, k=10):
    return popularity_recommender(train, pd.DataFrame({
        "movieId": train.movieId.unique(),
        "title": "", "genres": ""
    }), MIN_RATINGS, k).movieId.tolist()


def recommend_content_for_user(user_id, train, movies, content_movies, content_matrix, k=10):
    history = train[
        (train.userId == user_id) &
        (train.rating >= RELEVANT_RATING)
    ]

    if history.empty:
        return []

    id_to_idx = pd.Series(content_movies.index, index=content_movies.movieId)

    valid = history[history.movieId.isin(id_to_idx.index)].copy()

    if valid.empty:
        return []

    indices = valid.movieId.map(id_to_idx).to_numpy()
    weights = valid.rating.to_numpy(dtype=float)

    # Build the user's content profile.
    # Convert the result to a regular NumPy array because
    # sklearn no longer accepts numpy.matrix.
    profile = content_matrix[indices].multiply(weights[:, None]).sum(axis=0)
    profile = np.asarray(profile)

    scores = cosine_similarity(profile, content_matrix).ravel()

    rated_ids = set(train.loc[train.userId == user_id, "movieId"])

    candidate_indices = np.argsort(scores)[::-1]

    recs = []

    for idx in candidate_indices:
        movie_id = content_movies.iloc[idx].movieId

        if movie_id not in rated_ids:
            recs.append(movie_id)

        if len(recs) == k:
            break

    return recs


def recommend_collab_for_user(user_id, matrix, similarity, movies, k=10):
    result = collaborative_recommender(user_id, matrix, similarity, movies, k)
    return result.movieId.tolist() if not result.empty else []



def metrics_at_k(recs, relevant, k=10):
    recs = recs[:k]
    relevant = set(relevant)
    hits = sum(1 for x in recs if x in relevant)
    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(recs) if x in relevant)
    ideal = min(len(relevant), k)
    idcg = sum(1 / math.log2(i + 2) for i in range(ideal))
    ndcg = dcg / idcg if idcg else 0.0
    return precision, recall, ndcg


def evaluate_models(train, test, movies, selected_users):
    pop_ids = recommend_popularity_ids(train, TOP_K)
    content_movies, _, content_matrix = build_content_model(movies)
    item_matrix, item_sim = build_item_model(train)

    rows_by_model = {
        "Popularity": [],
        "Content-Based": [],
        "Item-Based Collaborative": []
    }

    for n, user_id in enumerate(selected_users, 1):
        relevant = test[
            (test.userId == user_id) &
            (test.rating >= RELEVANT_RATING)
        ].movieId.tolist()
        if not relevant:
            continue

        content_ids = recommend_content_for_user(
            user_id, train, movies, content_movies, content_matrix, TOP_K
        )
        collab_ids = recommend_collab_for_user(
            user_id, item_matrix, item_sim, movies, TOP_K
        )

        rows_by_model["Popularity"].append(
            (pop_ids, relevant)
        )
        rows_by_model["Content-Based"].append(
            (content_ids, relevant)
        )
        rows_by_model["Item-Based Collaborative"].append(
            (collab_ids, relevant)
        )

        if n % 100 == 0:
            print(f"Evaluated {n}/{len(selected_users)} users...")

    rows = []
    for model, pairs in rows_by_model.items():
        values = [metrics_at_k(recs, rel, TOP_K) for recs, rel in pairs]
        rows.append({
            "model": model,
            "precision@10": np.mean([x[0] for x in values]) if values else 0,
            "recall@10": np.mean([x[1] for x in values]) if values else 0,
            "ndcg@10": np.mean([x[2] for x in values]) if values else 0,
            "evaluated_users": len(values)
        })
    return pd.DataFrame(rows)


def save_results(popularity, content, collaborative, metrics):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    popularity.to_csv(os.path.join(RESULTS_DIR, "popularity_recommendations.csv"), index=False)
    content.to_csv(os.path.join(RESULTS_DIR, "content_based_recommendations.csv"), index=False)
    collaborative.to_csv(os.path.join(RESULTS_DIR, "collaborative_recommendations.csv"), index=False)
    metrics.to_csv(os.path.join(RESULTS_DIR, "evaluation_metrics.csv"), index=False)


def main():
    start = time.time()
    print("=" * 65)
    print("MOVIELENS RECOMMENDER SYSTEM")
    print("=" * 65)

    ratings, movies = load_data()

    print("\n1. POPULARITY-BASED RECOMMENDER")
    popularity = popularity_recommender(ratings, movies, MIN_RATINGS, TOP_K)
    print(popularity[["title", "genres", "average_rating", "rating_count"]].to_string(index=False))

    print("\n2. CONTENT-BASED RECOMMENDER")
    content_movies, _, content_matrix = build_content_model(movies)
    content = content_based_recommender("Toy Story (1995)", content_movies, content_matrix, TOP_K)
    print(content.to_string(index=False))

    print("\n3. ITEM-BASED COLLABORATIVE FILTERING")
    item_matrix, item_sim = build_item_model(ratings)
    collaborative = collaborative_recommender(1, item_matrix, item_sim, movies, TOP_K)
    print(collaborative.to_string(index=False))

    print("\n4. OFFLINE EVALUATION")
    print(f"Using {EVAL_USERS} users with at least 5 ratings.")
    train, test, selected_users = leave_one_out_split(ratings, EVAL_USERS)
    print(f"Training ratings: {len(train):,}")
    print(f"Test ratings: {len(test):,}")
    metrics = evaluate_models(train, test, movies, selected_users)
    print("\nEvaluation results:")
    print(metrics.to_string(index=False))

    save_results(popularity, content, collaborative, metrics)

    print("\n5. PRODUCTION / BUSINESS METRICS TO MONITOR")
    print("- CTR: recommendation click-through rate")
    print("- Conversion rate: recommendation -> target action")
    print("- Watch time / session duration")
    print("- Retention")
    print("- Revenue or average order value")
    print("- Latency (p95/p99)")
    print("- Coverage and diversity")
    print("- Data drift and model performance drift")

    print("\nResults saved to:", RESULTS_DIR)
    print(f"Runtime: {time.time() - start:.1f} seconds")
    print("\nPROJECT FINISHED SUCCESSFULLY")


if __name__ == "__main__":
    main()
