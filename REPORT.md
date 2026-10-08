# Movie Recommendation System: Project Report

## 1. Introduction

A recommender system is an AI/ML-based software component that predicts which items may be relevant to a user and presents personalized recommendations. This project implements a movie recommendation service and compares three approaches: a popularity baseline, a content-based recommender, and an item-based collaborative filtering recommender.

The business objective is to improve content discovery and user engagement while keeping recommendation quality, response time, and operational complexity under control.

## 2. Dataset

The project uses the MovieLens 1M dataset provided by GroupLens. It contains approximately one million movie ratings from about six thousand users and about four thousand movies. Ratings range from 0.5 to 5.0 stars.

The dataset contains three important fields used by this project:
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

## 6. Evaluation

The project performs an offline hold-out evaluation. For sampled users, the latest rating is removed from the training set and treated as a test item. The recommender must try to place that item in the top-10 list.

### ML metrics

**Precision@10** measures the proportion of the top-10 recommendations that are relevant.

**Recall@10** measures how much of the relevant test content is retrieved in the top-10 list.

**NDCG@10** gives more weight to relevant items appearing near the top of the recommendation list.

Run the project to generate the actual metrics in `results/evaluation_metrics.csv`.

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

## 10. Conclusion

The project demonstrates three levels of recommendation logic. Popularity is simple and robust as a fallback. Content-based filtering provides explainable recommendations and works well when item metadata is available. Item-based collaborative filtering uses real user behavior and can provide stronger personalization, but it is more sensitive to cold-start and data-sparsity problems.

A production system would therefore benefit from a hybrid architecture: simple fallback recommendations for cold-start and failures, content-based candidates for new items, collaborative candidates for personalization, and a final ranking/diversification layer.
