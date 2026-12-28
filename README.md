# Anomaly_Detection_Academic_Project_TMP
Unsupervised detection of outlier TripAdvisor reviewers using Isolation Forest and DBSCAN on the average ratings of 980 users for museums, parks, restaurants and nightlife. DBSCAN flags 60 users (6.1%), while Isolation Forest isolates the most extreme 1% and 0.5%. Includes anomaly profiling, visualizations and stability checks.
# Identifying Outlier Reviewers on TripAdvisor

An unsupervised anomaly detection project that finds users whose rating behaviour deviates significantly from the majority. It is implemented in two ways, using Isolation Forest and DBSCAN, on multi-dimensional category ratings.

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Dataset](#dataset)
3. [Tech Stack](#tech-stack)
4. [Repository Contents](#repository-contents)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Implementation 1: Isolation Forest](#implementation-1-isolation-forest)
7. [Implementation 2: DBSCAN](#implementation-2-dbscan)
8. [Comparison of the Two Approaches](#comparison-of-the-two-approaches)
9. [Key Insights and Outcome](#key-insights-and-outcome)
10. [Recommendations](#recommendations)
11. [Limitations and Next Steps](#limitations-and-next-steps)

## Problem Statement

User-generated reviews directly influence consumer trust, platform credibility and venue visibility. Online travel platforms struggle to differentiate between genuine mainstream reviewers and non-standard users, who may be fraudulent spammers, extremely biased raters or hyper-niche reviewers.

The objective is to apply unsupervised learning to category ratings and flag anomalous user profiles without labelled ground-truth data. This supports a move from manual review audits to automated risk scoring, content moderation and fraud detection workflows.

## Dataset

The data is read from `tripadvisor_reviews.csv`. It has 980 users, 5 columns and no missing values.

| Column | Description |
| --- | --- |
| `user_id` | Unique identifier of the user |
| `avg_museum_rating` | User's average rating for museums |
| `avg_park_rating` | User's average rating for parks |
| `avg_restaurant_rating` | User's average rating for restaurants |
| `avg_nightlife_rating` | User's average rating for nightlife venues |

Each row is one user. Ratings range from 1.00 to 4.64; the scale is not documented, but it is likely 1 to 5.

## Tech Stack

- Language: Python
- Data analysis: pandas, NumPy
- Visualization: Matplotlib, Seaborn
- Modeling: scikit-learn (`IsolationForest`, `DBSCAN`, `LocalOutlierFactor`, `NearestNeighbors`)
- Preprocessing and projection: `StandardScaler`, PCA, t-SNE

## Repository Contents

| Notebook | Contents |
| --- | --- |
| Isolation Forest notebook | Tree-based anomaly detection, contamination tuning, score analysis, profiling and live inference |
| DBSCAN notebook | Density-based anomaly detection, parameter selection, evaluation and anomaly profiling |

## Exploratory Data Analysis

| Category | Mean | Median | Maximum | Users rating 3 or above |
| --- | --- | --- | --- | --- |
| Museums | 1.89 | 1.83 | 4.22 | 1.02% |
| Parks | 2.35 | 2.28 | 4.64 | 8.27% |
| Restaurants | 2.01 | 1.82 | 4.62 | 14.90% |
| Nightlife | 1.53 | 1.50 | 4.44 | 0.92% |

- All four distributions are right-skewed: most users give low averages and a small group rates much higher.
- Nightlife is the most concentrated and most skewed (skew 5.26), so high nightlife ratings are rare.
- Restaurants have the widest spread, so a high restaurant rating is fairly ordinary.
- The categories are nearly independent. The strongest correlation is between museums and parks, at only -0.19.

## Implementation 1: Isolation Forest

Isolation Forest is an ensemble of random trees. Anomalies are few and different, so they are isolated with fewer random splits than normal points. The contamination parameter sets the expected share of outliers.

The model is trained on the four rating columns without scaling, at two contamination levels.

| Contamination | Users flagged |
| --- | --- |
| 1% | 10 |
| 0.5% | 5 |

### Users flagged at 0.5%

| User | Museums | Parks | Restaurants | Nightlife | Anomaly score |
| --- | --- | --- | --- | --- | --- |
| User 667 | 2.95 | 2.52 | 2.94 | 4.44 | -0.0664 |
| User 248 | 2.50 | 2.96 | 3.08 | 3.73 | -0.0406 |
| User 916 | 1.70 | 2.80 | 4.62 | 2.37 | -0.0173 |
| User 602 | 2.15 | 1.80 | 1.26 | 4.10 | -0.0057 |
| User 423 | 1.51 | 3.92 | 1.16 | 2.58 | -0.0004 |

A lower score means a more anomalous profile.

### Normal and anomalous users (0.5%)

| Category | Normal users | Anomalous users |
| --- | --- | --- |
| Museums | 1.89 | 2.16 |
| Parks | 2.35 | 2.80 |
| Restaurants | 2.01 | 2.61 |
| Nightlife | 1.52 | 3.44 |

Nightlife is the clearest difference, with anomalous users averaging about 126% higher than normal users.

### Diagnostics and live inference

The notebook plots the distribution of anomaly scores, shows the flagged users in a t-SNE projection, and provides `predict_user_anomaly` to test new rating profiles.

| Profile (museum, park, restaurant, nightlife) | Score | Result |
| --- | --- | --- |
| 1.8, 2.2, 1.9, 1.5 | 0.2700 | Normal |
| 2.0, 3.5, 2.0, 4.3 | -0.0344 | Anomalous |

## Implementation 2: DBSCAN

DBSCAN groups closely packed points into clusters and labels points in low-density regions as noise. These noise points are treated as anomalies.

### Parameter selection

A baseline search on unscaled data was rejected: restaurant ratings dominated the distance calculation, and the silhouette score treated noise as a cluster. The final model therefore uses:

| Setting | Value | Reason |
| --- | --- | --- |
| Scaling | `StandardScaler` | DBSCAN is distance-based |
| `min_samples` | 8 | Twice the number of features |
| `eps` | 1.0 | Rounded from the knee of the k-distance plot (about 0.94) |

The model finds a single dense cluster and flags 60 of 980 users (6.1%). The flagged share depends on the parameter settings, so it is a modelling choice.

### Evaluation

There are no true labels, so accuracy cannot be measured. The model is checked as follows.

| Check | Result |
| --- | --- |
| Stability on 100 random 90% samples | 59 of 60 anomalies flagged in at least 90% of resamples |
| Agreement with Isolation Forest | 45 of 60 shared |
| Agreement with Local Outlier Factor | 37 of 60 shared |
| Flagged by all three methods | 24 users |
| Injected artificial extreme profiles | 100% caught |

The injected profiles are deliberately extreme, so this does not show that subtle anomalies would be found.

### Anomaly types

| Type | Users |
| --- | --- |
| One very high category | 41 |
| High in several categories | 9 |
| Unusual combination | 5 |
| Unusually low | 3 |
| Mixed extremes | 2 |

- All 27 users at least 2 standard deviations above average on nightlife are flagged.
- Only 5 of the 39 users who are similarly high on restaurants are flagged.

Each flagged user is given a severity score (distance to the nearest core point) and a reason. The results are visualized with PCA and pair plots and saved to `flagged_users.csv`.

## Comparison of the Two Approaches

| Aspect | Isolation Forest | DBSCAN |
| --- | --- | --- |
| Principle | Ease of isolation by random splits | Low local density |
| Scaling | Not applied | Required and applied |
| Main setting | Contamination | `eps` and `min_samples` |
| Users flagged | 10 (1%) or 5 (0.5%) | 60 (6.1%) |
| Output | Anomaly score and flag | Noise label, severity and reason |
| Best suited for | A short list of the most extreme profiles | A wider, explained review queue |

The two methods support each other: Users 667, 602, 248 and 423, flagged by Isolation Forest at 0.5%, also appear among the 15 most severe DBSCAN anomalies.

## Key Insights and Outcome

Outcome: two working detectors that flag unusual reviewer profiles without labelled data.

- High nightlife ratings are the strongest warning sign in both implementations.
- High restaurant ratings are mostly normal behaviour.
- Most DBSCAN anomalies are very high in only one category, which looks more like niche preference than across-the-board inflation.
- An anomaly is not automatically a fake review.

## Recommendations

| Group | Suggested action |
| --- | --- |
| Flagged by all three detectors | Review manually first |
| High in several categories or mixed extremes | Check account activity and review history |
| One very high category | Treat as a niche interest and consider targeted recommendations |
| Unusually low | Check for a poor experience or a harsh rating style |

The contamination level can be adjusted to match the capacity of the manual review team.

## Limitations and Next Steps

Limitations:

- The data has no review count, text or timestamps, so an average from one review looks the same as one from a hundred.
- There are no labels, so precision and recall on real anomalies are unknown.
- The Isolation Forest models set no random seed, so results may differ between runs.

Next steps:

- Add review counts, dates and text.
- Label a sample of flagged users to measure precision.
