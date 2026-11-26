import unittest
from types import SimpleNamespace

import pandas as pd

from src.evaluation import evaluate_recommendation_performance
from src.recommender import _course_teacher_ratings


class CourseTeacherRatingTests(unittest.TestCase):
    def test_ratings_follow_transaction_course_teacher_relationship(self):
        courses = pd.DataFrame({"CourseID": ["C1", "C2"]})
        transactions = pd.DataFrame(
            {
                "CourseID": ["C1", "C1", "C2"],
                "TeacherID": ["T1", "T2", "T2"],
            }
        )
        teachers = pd.DataFrame(
            {"TeacherID": ["T1", "T2"], "TeacherRating": [3.0, 5.0]}
        )

        ratings = _course_teacher_ratings(courses, transactions, teachers)

        self.assertEqual(ratings.tolist(), [4.0, 5.0])


class RecommendationEvaluationTests(unittest.TestCase):
    def test_temporal_holdout_metrics_and_restores_training_data(self):
        transactions = pd.DataFrame(
            {
                "TransactionID": ["t1", "t2", "t3", "t4"],
                "UserID": ["U1", "U1", "U2", "U2"],
                "CourseID": ["C1", "C2", "C2", "C3"],
                "TransactionDate": pd.to_datetime(
                    ["2025-01-01", "2025-01-02", "2025-01-01", "2025-01-03"]
                ),
            }
        )
        recommender = SimpleNamespace(
            clustered_users_df=pd.DataFrame({"UserID": ["U1", "U2"]}),
            txns_df=transactions,
            courses_df=pd.DataFrame(
                {
                    "CourseID": ["C1", "C2", "C3"],
                    "CourseRating": [3.0, 4.0, 5.0],
                }
            ),
            _build_cluster_affinity_matrix=lambda: None,
        )

        def recommend(user_id, top_n, exclude_enrolled):
            courses = ["C2"] if user_id == "U1" else ["C1"]
            return pd.DataFrame(
                {
                    "CourseID": courses,
                    "CourseRating": [4.0 if courses[0] == "C2" else 3.0],
                }
            )

        recommender.recommend = recommend
        metrics = evaluate_recommendation_performance(recommender)

        self.assertEqual(metrics["evaluated_users"], 2)
        self.assertEqual(metrics["hit_rate_at_5_pct"], 50.0)
        self.assertEqual(metrics["precision_at_5_pct"], 10.0)
        self.assertEqual(len(recommender.txns_df), 4)


if __name__ == "__main__":
    unittest.main()
