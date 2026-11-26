import unittest

import pandas as pd
from sqlalchemy import create_engine, insert

from src.database import (
    _normalize_database_url,
    load_database_data,
    users_table,
)


class DatabaseConnectionTests(unittest.TestCase):
    def test_normalizes_render_postgres_urls_for_psycopg(self):
        self.assertEqual(
            _normalize_database_url("postgres://user:pass@host/db"),
            "postgresql+psycopg://user:pass@host/db",
        )
        self.assertEqual(
            _normalize_database_url("postgresql://user:pass@host/db"),
            "postgresql+psycopg://user:pass@host/db",
        )

    def test_empty_database_is_seeded_once_from_csv_data(self):
        engine = create_engine("sqlite:///:memory:")
        csv_frames = (
            pd.DataFrame(
                [
                    {
                        "CourseID": "C1",
                        "CourseName": "Course",
                        "CourseCategory": "Programming",
                        "CourseType": "Free",
                        "CourseLevel": "Beginner",
                        "CoursePrice": 0.0,
                        "CourseDuration": 1.0,
                        "CourseRating": 4.0,
                    }
                ]
            ),
            pd.DataFrame(
                [
                    {
                        "UserID": "U1",
                        "UserName": "Learner",
                        "Age": 20.0,
                        "Gender": "Unknown",
                        "Email": "learner@example.test",
                    }
                ]
            ),
            pd.DataFrame(
                [
                    {
                        "TransactionID": "T1",
                        "UserID": "U1",
                        "CourseID": "C1",
                        "TransactionDate": pd.Timestamp("2025-01-01 10:30:00"),
                        "Amount": 0.0,
                        "PaymentMethod": "Card",
                        "TeacherID": "TC1",
                    }
                ]
            ),
            pd.DataFrame(
                [
                    {
                        "TeacherID": "TC1",
                        "TeacherName": "Teacher",
                        "Age": 35.0,
                        "Gender": "Unknown",
                        "Expertise": "Programming",
                        "YearsOfExperience": 5.0,
                        "TeacherRating": 4.5,
                    }
                ]
            ),
        )

        loaded_frames = load_database_data(engine, lambda: csv_frames)
        second_load = load_database_data(
            engine, lambda: self.fail("Existing database data must not be reseeded")
        )

        self.assertEqual([len(frame) for frame in loaded_frames], [1, 1, 1, 1])
        self.assertEqual(second_load[0]["CourseID"].tolist(), ["C1"])
        engine.dispose()

    def test_partially_populated_database_fails_clearly(self):
        engine = create_engine("sqlite:///:memory:")

        from src.database import metadata

        metadata.create_all(engine)
        with engine.begin() as connection:
            connection.execute(
                insert(users_table).values(UserID="U1", UserName="Learner")
            )

        with self.assertRaisesRegex(RuntimeError, "partial EduPro dataset"):
            load_database_data(
                engine, lambda: self.fail("Partial databases must not be seeded")
            )

        engine.dispose()


if __name__ == "__main__":
    unittest.main()
