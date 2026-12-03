# Movie Recommendation System: Project Report

## 1. Introduction

A recommender system is an AI/ML-based software component that predicts which items may be relevant to a user and presents personalized recommendations. This project implements a movie recommendation service and compares four families of approaches: a popularity baseline, a content-based recommender, an item-based collaborative filtering recommender (plus a hybrid of them), and a modern Two-Tower neural retrieval model. All models are exposed through a FastAPI service with automated tests and CI.

The business objective is to improve content discovery and user engagement while keeping recommendation quality, response time, and operational complexity under control.

## 2. Dataset

The project uses the MovieLens 1M dataset provided by GroupLens. It contains approximately one million movie ratings from about six thousand users and about four thousand movies. Ratings are integers from 1 to 5 stars. A rating of 4 or more is treated as "liked".

The dataset contains the following fields used by this project:
- `userId` — anonymized user identifier;
- `movieId` — movie identifier;
- `rating` — explicit user rating;
- `genres` — movie genre information used by the content-based model.

Source: https://grouplens.org/datasets/movielens/1m/

## 3. Implemented Recommendation Approaches

### 3.1 Popularity-based baseline

The baseline recommends movies with the strongest combination of average rating and number of ratings. A Bayesian-style weighted score is used so that a movie with only a few ratings cannot dominate the list because of an unusually high average rating.

Business use cases:
- recommendations for anonymous/new users;
- fallback when personalization is unavailable;
- cold-start scenarios.

### 3.2 Content-based recommender

The content-based model represents each movie by its genres. Genres are converted into TF-IDF vectors and cosine similarity is used to estimate how similar two movies are.

For a user, highly rated movies form a preference profile. The system scores unseen movies according to their similarity to the user's liked movies.

Advantages:
- interpretable recommendations;
- does not require many users;
- can recommend new movies when metadata is available.

Limitations:
- recommendations may be too similar to previous choices;
- quality depends strongly on metadata;
- limited ability to discover completely different content.

### 3.3 Item-based collaborative filtering

The collaborative model uses the user-item rating matrix. Each movie is represented by the ratings it received from users. Cosine similarity is then calculated between movie vectors.

If a user likes one movie, similar movies that were liked by similar users can be recommended.

Advantages:
- uses actual user behavior;
- can discover relationships not visible in movie metadata;
- recommendations become more personalized as interaction data grows.

Limitations:
- cold start for new movies/users;
- sparse user-item matrix;
- computational and storage requirements increase with scale.

### 3.4 Modern approach: Two-Tower retrieval model

Large platforms (YouTube, Pinterest, TikTok) generate candidates with a **Two-Tower** model: one neural network ("tower") encodes the user, another encodes the item, and relevance is the dot product of the two vectors. Item vectors are pre-computed, so serving a request means one user-tower pass plus a (approximate) nearest-neighbour lookup. This is the standard first stage of a "candidate generation -> ranking" pipeline.

Implementation (`recsys/two_tower.py`, pure NumPy with hand-written backpropagation, so no PyTorch/TensorFlow installation is needed):

- **User tower:** mean of the embeddings of the user's last 20 liked movies -> dense layer -> L2 normalisation. The user has no ID embedding, so a brand-new user can be served immediately from a few liked movies (this addresses user cold start without retraining).
- **Item tower:** movie-ID embedding + mean genre embedding -> dense layer -> L2 normalisation. The genre part gives new movies a meaningful vector (partial item cold start).
- **Training:** for every liked movie in a user's chronological history, the previous liked movies are the input and that movie is the target. Loss is **in-batch sampled softmax** (other targets in the batch are negatives, temperature 0.2, Adam). An optional **logQ correction** (Yi et al., 2019) reduces the popularity bias that in-batch negatives introduce.
- **Verification:** the analytic gradients are checked against finite differences in the unit tests.

Advantages: scales to millions of items with ANN search, fast inference, handles new users from a short history, easy to add more features to the towers. Limitations: needs more data and tuning than item-CF, hard to explain, the plain dot-product ignores user-item feature interactions (which is why a ranking model usually follows), and a shallow tower on ML-1M is not expected to dominate a well-tuned item-CF.

## 4. Problems, Features and Limitations

### 4.1 Cold start

**Problem:** A new user has no ratings, so collaborative filtering cannot infer preferences.

**Possible solution:** Ask the user to select several favorite genres or rate several movies during onboarding. A popularity-based model can also be used as a fallback.

**Drawback:** Additional onboarding steps may increase user friction and early churn.

**Best practice:** Use a hybrid cold-start strategy: popularity/trending recommendations initially, optional preference collection, and rapid personalization as soon as interaction data appears.

### 4.2 New-item cold start

**Problem:** A new movie has no historical ratings and therefore cannot be recommended by collaborative filtering.

**Solution:** Use content metadata such as genres, tags, cast, director, or description.

**Drawback:** Metadata-based recommendations may be less personalized than behavior-based recommendations.

### 4.3 Data sparsity

**Problem:** Most users interact with only a small fraction of all available movies, so the user-item matrix contains many missing values.

**Solution:** Use item-based methods, matrix factorization, implicit feedback, or hybrid models.

**Drawback:** More advanced models require additional computation, tuning, and monitoring.

### 4.4 Popularity bias

**Problem:** Popular movies receive more recommendations, which can create a feedback loop: popular items become even more popular.

**Solution:** Add diversification and controlled exploration.

**Drawback:** Less popular recommendations can have lower short-term CTR.

### 4.5 Filter bubble

**Problem:** If the system only recommends content similar to previous choices, users may receive a narrow range of content.

**Solution:** Add a controlled exploration component and diversify recommendation lists.

**Drawback:** Exploration can temporarily reduce immediate relevance.

### 4.6 Privacy and ethical considerations

Recommendation systems can rely on detailed behavioral data such as viewing history, clicks, ratings, and purchases. The system should minimize unnecessary data collection, protect stored data, provide appropriate access controls, and apply filtering/business rules to sensitive recommendations.

A safety filter can reduce harmful or inappropriate recommendations, but overly aggressive filtering may also reduce recommendation quality.

### 4.7 Two-Tower specific problems

**Sampling bias of in-batch negatives.** Popular movies appear in batches more often, so they are punished as negatives more often than rare ones. *Solution:* logQ correction (implemented, `logq_correction` parameter). *Drawback:* too strong a correction hurts accuracy on popular items; the strength has to be tuned (0.5 by default here).

**Stale item vectors.** Item embeddings are pre-computed. *Solution:* recompute on a schedule (user vectors are computed live from the history). *Drawback:* new movies are invisible between recomputations and retraining costs compute.

**Offline/online mismatch and explainability.** The model is a black box compared with "same genre" or "users also liked". *Solution:* keep content/CF models as explainable blocks (`/similar`) and A/B test. *Drawback:* more models to maintain.

**Exact search does not scale.** The service uses an exact dot product, which is perfectly fine for ~4k movies. *Solution for millions of items:* ANN index (FAISS, ScaNN, HNSW). *Drawback:* approximate recall and extra infrastructure.

## 5. Production Problems

### 5.1 Latency

Calculating similarities against thousands or millions of items for every request can make the user experience slow.

**Solution:** Precompute item similarities and candidate recommendations offline. Store top-N candidates in a fast serving layer and perform only lightweight ranking online.

**Drawback:** Precomputed recommendations can become stale.

### 5.2 Scalability

As the number of users and items grows, the user-item matrix and similarity calculations become more expensive.

**Solution:** Use sparse matrices, approximate nearest-neighbor search, distributed computation, candidate generation followed by ranking, and caching.

**Drawback:** The architecture becomes more complex and expensive to operate.

### 5.3 Data drift

User preferences and content popularity change over time.

**Solution:** Monitor recommendation quality and periodically retrain/recompute models, giving recent interactions appropriate weight.

**Drawback:** More frequent retraining consumes computational resources.

### 5.4 Failure and fallback behavior

A recommender service can fail independently of the main application.

**Solution:** Always maintain a simple fallback such as popularity/trending recommendations.

**Drawback:** Fallback recommendations are less personalized.

### 5.5 API-specific production issues

**Slow start-up.** The service fits popularity/content/item-CF and loads the two-tower model when it starts. *Solution:* train the two-tower offline (`scripts/train.py`) and load the saved `models/two_tower.npz`; keep the app instance warm. *Drawback:* an extra offline step and an artifact that must be versioned together with the data (the loader refuses a model trained on a different catalogue).

**Invalid input.** Unknown users/movies, wrong types, absurd `n`. *Solution:* pydantic validation (422), explicit 404 for unknown users, bounded `n` and list sizes. *Drawback:* strict validation must be kept in sync with clients.

**Blocking CPU work.** Scoring is CPU-bound. *Solution:* endpoints are plain `def` functions, so FastAPI runs them in a thread pool; run several uvicorn workers/containers behind a load balancer. *Drawback:* every worker holds its own copy of the models in memory.

**Observability.** `/stats` and the `X-Process-Time-ms` header expose request counts, p50/p95 latency and fallback rate per model, which is the minimum needed to detect regressions. *Drawback:* in-memory counters reset on restart; production would export them to Prometheus/Grafana.

![Stats](docs/screenshots/12_stats.png)


## 6. Evaluation

The project performs an offline hold-out evaluation. For sampled users, the latest rating is removed from the training set and treated as a test item; users whose latest rating is below 4 stars are skipped, because that movie is not a relevant item. The recommender must try to place that item in the top-10 list.

### ML metrics

**Precision@10** measures the proportion of the top-10 recommendations that are relevant.

**Recall@10** measures how much of the relevant test content is retrieved in the top-10 list.

**NDCG@10** gives more weight to relevant items appearing near the top of the recommendation list.

Run `python scripts/evaluate.py` to generate the metrics of all five models in `results/evaluation_metrics_all_models.csv` (the Task 1 script `main.py` keeps writing its own `results/evaluation_metrics.csv`). 1000 users with at least 5 ratings are sampled (seed 42); users whose latest rating is below 4 stars are skipped, so **602 users** were evaluated. Users without liked history would receive the popularity fallback (share reported as `fallback_share`, 0 here). With one held-out item per user, Recall@10 equals the hit rate.

**Results (MovieLens 1M, 602 evaluated users, k = 10):**

| model | Precision@10 | Recall@10 | NDCG@10 | catalog coverage |
|---|---|---|---|---|
| popularity | 0.0032 | 0.0316 | 0.0170 | 1.8% |
| content (genres) | 0.0015 | 0.0150 | 0.0074 | 20.2% |
| item_cf | 0.0100 | 0.0997 | 0.0499 | 6.6% |
| hybrid (0.6 CF + 0.3 content + 0.1 popularity) | 0.0071 | 0.0714 | 0.0412 | 11.2% |
| **two_tower** | **0.0143** | **0.1429** | **0.0704** | **40.6%** |

![Metrics](docs/screenshots/15_metrics.png)

A second random sample of users (seed 7, 598 users) gives the same ranking of models (Recall@10: two_tower 0.139 > item_cf 0.090 > hybrid 0.065 > popularity 0.020 ~ content 0.018), so the ordering is not an accident of one sample.

**Interpretation.**

- The Two-Tower model is the best on every ranking metric and also recommends the widest part of the catalogue (40.6% of all movies appear in somebody's top-10, against 1.8% for popularity), i.e. it is less affected by popularity bias. The logQ correction contributes to this.
- Item-based CF is the strongest classic method. Popularity and content-only are weak for a hold-out of a single "next" movie, which is expected: popularity is not personalised, and genres alone are a coarse signal.
- The simple hybrid is *worse* than item-CF here: the content component is weak and the blend weights were set by hand, not tuned. A tuned or learned blend (or a ranking model on top) would be the next step; this is an honest limitation of the current hybrid.
- Caveats: one held-out item per user is a noisy, strict test (the true next movie is only one of many good ones), so absolute values are small and only the relative comparison is meaningful. The hyper-parameters of the Two-Tower model (dimension 32, temperature 0.2, 10 epochs) were not tuned.
- The Task 1 script `main.py` reports lower numbers (e.g. item-CF Recall@10 = 0.062 on 113 users) because it evaluates only the first 200 users by id, uses a title-based TF-IDF for the content model and a different item-CF variant (no shrinkage). Both use the same leave-last-out protocol with relevant = held-out rating >= 4, but the numbers of the two scripts should not be mixed in one table.

**Serving latency** (in-process, a list of 10 for known users, 200 users, MovieLens 1M, CPU only), p50 / p95: popularity 0.4 / 0.5 ms, content 0.8 / 1.1 ms, two_tower 0.4 / 0.6 ms, item_cf 1.1 / 4.1 ms, hybrid 1.5 / 4.8 ms. Start-up of the service (loading data, fitting the classic models, loading the saved two-tower model) takes about 2.5 seconds; training the two-tower model (10 epochs) takes about 90 seconds once.

**Example (real output).** A new user who liked *Toy Story*, *Aladdin* and *The Lion King* receives from `two_tower`: Antz, Mulan, Hercules, Beauty and the Beast, Tarzan. For the known user 1 (animation/musicals fan) `two_tower` returns The Lion King, Peter Pan, Sleeping Beauty, 101 Dalmatians, The Little Mermaid, while `item_cf` returns more mainstream hits (The Empire Strikes Back, Raiders of the Lost Ark, ...). With no history at all the service returns the most popular movies and sets `fallback_used: true`.

A tiny synthetic dataset (`data/sample`) is bundled only so that the code and the automated tests run without the real data; metrics measured on it say nothing about real-world quality.

## 7. Business Metrics

A production business would also monitor:

- CTR of recommendation blocks;
- conversion rate;
- watch time/session duration;
- repeat visits and retention;
- revenue or purchases where applicable;
- diversity and catalog coverage;
- recommendation latency and error rate.

A model can have good offline ML metrics and still fail to improve business results. Therefore offline evaluation should be complemented with online A/B testing.

## 8. A/B Testing

A possible experiment is:

**Control group:** popularity-based recommendations.

**Treatment group:** personalized collaborative/content-based recommendations.

The experiment should compare CTR, engagement, conversion, retention, latency, and guardrail metrics such as error rate and diversity.

## 9. Expected Business Results

The business would expect personalized recommendations to increase user engagement and help users discover relevant movies faster. A successful model should improve recommendation quality without causing unacceptable latency, privacy risks, or excessive operational cost.

Actual business impact cannot be inferred from offline metrics alone. It must be validated through production monitoring and controlled experiments.

## 10. REST API (FastAPI)

`app/main.py` exposes all models. Request and response bodies are described by pydantic models (`app/schemas.py`), the interactive documentation is generated automatically at `/docs`. Business logic lives in `app/service.py` (the HTTP layer only translates errors: unknown user -> 404, unknown movie / invalid body -> 422).

![Swagger UI](docs/screenshots/01_swagger.png)
![Swagger UI](docs/screenshots/01.2_swagger.png)

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /stats` | liveness, dataset size, latency percentiles and fallback rate |
| `GET /movies`, `GET /movies/{id}` | search / details |
| `GET /recommend/popular` | baseline, optional genre filter |
| `GET /recommend/user/{id}?model=` | recommendations for an existing user |
| `POST /recommend` | new user described by `liked_movie_ids` (cold-start friendly) |
| `GET /similar/{id}?model=` | similar movies (content / item_cf / two_tower) |

![Health](docs/screenshots/02_health.png)
![Popular](docs/screenshots/03_popular.png)
![Item](docs/screenshots/04_item_cf.png)
![Two](docs/screenshots/05_two_tower.png)
![Similar](docs/screenshots/06_similar.png)
![Search](docs/screenshots/07_search.png)
![New](docs/screenshots/08_post_new_user.png)
![New](docs/screenshots/08.2_post_new_user.png)
![Cold](docs/screenshots/09_cold_start.png)
![Cold](docs/screenshots/09.2_cold_start.png)
![404](docs/screenshots/10_error_404.png)
![422](docs/screenshots/11_error_422.png)
![Stats](docs/screenshots/12_stats.png)

Design decisions: all personalised models share one interface (`score(history)`), so existing and brand-new users go through the same code path; a user without history automatically receives popularity results with `fallback_used: true`; dependencies are listed in `requirements.txt`.

## 11. Testing and continuous integration

Tests are written with **pytest** and FastAPI's `TestClient` (`tests/`). They use a small synthetic dataset generated on the fly, so they need no download and run in seconds:

- `test_data.py` – loader, chronological liked-history, leave-last-out split, metric formulas;
- `test_models.py` – Bayesian popularity, genre consistency of the content model, symmetry of item-CF similarity, exclusion of seen items, **finite-difference gradient check** of the two-tower, loss decreases, save/load;
- `test_service.py` – known users, new users, cold-start fallback, error handling;
- `test_api.py` – every endpoint, status codes (200/404/422), response schema, validation, latency header, `/stats`.

`.github/workflows/tests.yml` (GitHub Actions) installs `requirements-dev.txt` and runs `pytest` on every push and pull request for Python 3.10, 3.11 and 3.12, so a broken commit is visible immediately.

![Test](docs/screenshots/13_pytest.png)

## 12. Workflow, challenges and team

**Workflow:** data loading and EDA -> baselines -> content/CF/hybrid -> offline evaluation -> Two-Tower research and implementation -> service layer -> FastAPI -> tests -> CI.

**Challenges and how they were solved:**

- *No deep-learning framework needed:* the two-tower was written in NumPy with manual gradients; correctness is guaranteed by a numerical gradient test.
- *Duplicate movies in an in-batch softmax* would be treated as false negatives; they are masked.
- *Cold start in the API:* the user tower depends only on history, so `POST /recommend` serves unseen users; with no history at all the service falls back to popularity.
- *Tests must not depend on a 6 MB download:* a synthetic data generator in the MovieLens file format lets the normal loader be tested.
- *Ties in the content model* (many movies share the same genres): a tiny popularity term is used as a tie-breaker.

**Team and task split** (fill in):

| Member | Responsibility |
|---|---|
| | models / research |
| | FastAPI service |
| | tests and CI |
| | report |

**Repository:** `<insert link to the GitHub repository here>` https://github.com/rayan4iks/RecSys-homework

## 13. Conclusion

The project demonstrates four levels of recommendation logic. Popularity is simple and robust as a fallback. Content-based filtering provides explainable recommendations and works well when item metadata is available. Item-based collaborative filtering uses real user behavior and can provide stronger personalization, but it is more sensitive to cold-start and data-sparsity problems.

The Two-Tower model adds a scalable, modern candidate-generation approach that serves new users from a short history. A production system would therefore benefit from a hybrid architecture: simple fallback recommendations for cold-start and failures, content-based candidates for new items, collaborative candidates for personalization, and a final ranking/diversification layer.
