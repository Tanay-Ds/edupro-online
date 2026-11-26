import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances

from .config import CLUSTERED_USERS_FILE, COURSES_FILE, TRANSACTIONS_FILE
from .data_loader import load_raw_data
from .recommender import HybridCourseRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def evaluate_segmentation_quality(clustered_df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, float]:
    """
    Computes mathematical cluster validation metrics:
    - Silhouette Score: Quality of cluster separation (-1 to 1)
    - Davies-Bouldin Index: Ratio of within-cluster distance to between-cluster distance (lower is better)
    - Mean Intra-Cluster Distance: Cohesion within clusters
    - Inter-Cluster Centroid Separation: Distinctness between personas
    """
    X = clustered_df[feature_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    labels = clustered_df["cluster_label"].values

    sil_score = silhouette_score(X_scaled, labels)
    db_index = davies_bouldin_score(X_scaled, labels)

    # Compute mean intra-cluster distance
    intra_distances = []
    centroids = []
    for c_id in np.unique(labels):
        cluster_pts = X_scaled[labels == c_id]
        centroid = cluster_pts.mean(axis=0)
        centroids.append(centroid)
        dist_to_center = euclidean_distances(cluster_pts, centroid.reshape(1, -1))
        intra_distances.append(dist_to_center.mean())

    mean_intra_dist = float(np.mean(intra_distances))
    
    # Compute centroid inter-cluster separation
    centroid_dist_matrix = euclidean_distances(centroids, centroids)
    # Mask diagonal
    np.fill_diagonal(centroid_dist_matrix, np.nan)
    mean_inter_dist = float(np.nanmean(centroid_dist_matrix))

    metrics = {
        "silhouette_score": round(float(sil_score), 4),
        "davies_bouldin_index": round(float(db_index), 4),
        "mean_intra_cluster_distance": round(mean_intra_dist, 4),
        "mean_inter_cluster_distance": round(mean_inter_dist, 4),
        "separation_ratio": round(mean_inter_dist / max(mean_intra_dist, 1e-6), 4)
    }

    logger.info(f"Segmentation Quality Metrics: {metrics}")
    return metrics


def evaluate_recommendation_performance(recommender: HybridCourseRecommender, sample_size: int = 100) -> Dict[str, Any]:
    """
    Evaluates ranking against each sampled learner's latest previously unseen enrollment.
    Cluster assignments remain fixed from the supplied clustered learner table.
    """
    users = recommender.clustered_users_df["UserID"].dropna().unique()
    if len(users) > sample_size:
        rng = np.random.default_rng(42)
        users = rng.choice(users, sample_size, replace=False)

    original_transactions = recommender.txns_df
    sampled_transactions = original_transactions[
        original_transactions["UserID"].isin(users)
    ].dropna(subset=["TransactionDate"]).sort_values("TransactionDate")
    held_out = sampled_transactions.groupby("UserID", sort=False).tail(1)
    held_out_ids = set(held_out["TransactionID"])
    training_transactions = original_transactions[
        ~original_transactions["TransactionID"].isin(held_out_ids)
    ]

    previously_seen = {
        user_id: set(group["CourseID"])
        for user_id, group in training_transactions.groupby("UserID")
    }
    relevant_by_user = {
        row["UserID"]: row["CourseID"]
        for _, row in held_out.iterrows()
        if row["CourseID"] not in previously_seen.get(row["UserID"], set())
    }

    recommended_courses_pool = set()
    hits = 0
    evaluated_users = 0
    top_ratings = []
    try:
        recommender.txns_df = training_transactions
        recommender._build_cluster_affinity_matrix()
        for user_id, relevant_course in relevant_by_user.items():
            recs = recommender.recommend(
                user_id=user_id, top_n=5, exclude_enrolled=True
            )
            if recs.empty:
                continue

            evaluated_users += 1
            recommended_ids = set(recs["CourseID"])
            hits += int(relevant_course in recommended_ids)
            recommended_courses_pool.update(recommended_ids)
            top_ratings.extend(recs["CourseRating"].tolist())
    finally:
        recommender.txns_df = original_transactions
        recommender._build_cluster_affinity_matrix()

    total_catalog_courses = len(recommender.courses_df)
    coverage = len(recommended_courses_pool) / max(total_catalog_courses, 1)
    hit_rate = hits / max(evaluated_users, 1)
    precision_at_5 = hits / max(evaluated_users * 5, 1)
    avg_rec_rating = float(np.mean(top_ratings)) if top_ratings else 0.0
    baseline_rating = float(recommender.courses_df["CourseRating"].mean())
    quality_lift_pct = (
        ((avg_rec_rating - baseline_rating) / baseline_rating) * 100
        if baseline_rating else 0.0
    )

    metrics = {
        "evaluated_users": evaluated_users,
        "precision_at_5_pct": round(precision_at_5 * 100, 2),
        "recall_at_5_pct": round(hit_rate * 100, 2),
        "hit_rate_at_5_pct": round(hit_rate * 100, 2),
        "catalog_coverage_pct": round(coverage * 100, 2),
        "mean_recommended_course_rating": round(avg_rec_rating, 2),
        "baseline_catalog_rating": round(baseline_rating, 2),
        "rating_quality_lift_pct": round(float(quality_lift_pct), 2),
    }

    logger.info(f"Recommendation Performance Metrics: {metrics}")
    return metrics


if __name__ == "__main__":
    recommender = HybridCourseRecommender()
    metrics = evaluate_recommendation_performance(recommender)
    print("Recommendation Evaluation Metrics:")
    print(metrics)
