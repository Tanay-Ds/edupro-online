import logging
from typing import Dict, Tuple
import pandas as pd
from .config import COURSES_FILE, USERS_FILE, TRANSACTIONS_FILE, TEACHERS_FILE
from .database import get_database_engine, load_database_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_raw_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads datasets from PostgreSQL when configured, otherwise from CSV files.
    """
    logger.info("Loading EduPro datasets...")

    def load_csv_data():
        return (
            pd.read_csv(COURSES_FILE),
            pd.read_csv(USERS_FILE),
            pd.read_csv(TRANSACTIONS_FILE),
            pd.read_csv(TEACHERS_FILE),
        )

    engine = get_database_engine()
    if engine is None:
        courses_df, users_df, transactions_df, teachers_df = load_csv_data()
    else:
        courses_df, users_df, transactions_df, teachers_df = load_database_data(
            engine, lambda: _normalize_raw_data(*load_csv_data())
        )

    return _normalize_raw_data(
        courses_df, users_df, transactions_df, teachers_df
    )


def _normalize_raw_data(
    courses_df: pd.DataFrame,
    users_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    teachers_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply the shared type conversions to CSV- and database-backed data."""
    courses_df["CourseID"] = courses_df["CourseID"].astype(str).str.strip()
    courses_df["CourseName"] = courses_df["CourseName"].astype(str).str.strip()
    courses_df["CourseCategory"] = courses_df["CourseCategory"].astype(str).str.strip()
    courses_df["CourseType"] = courses_df["CourseType"].astype(str).str.strip()
    courses_df["CourseLevel"] = courses_df["CourseLevel"].astype(str).str.strip()
    courses_df["CoursePrice"] = pd.to_numeric(courses_df["CoursePrice"], errors="coerce").fillna(0.0)
    courses_df["CourseDuration"] = pd.to_numeric(courses_df["CourseDuration"], errors="coerce").fillna(0.0)
    courses_df["CourseRating"] = pd.to_numeric(courses_df["CourseRating"], errors="coerce").fillna(0.0)

    users_df["UserID"] = users_df["UserID"].astype(str).str.strip()
    users_df["UserName"] = users_df["UserName"].astype(str).str.strip()
    users_df["Age"] = pd.to_numeric(users_df["Age"], errors="coerce")
    users_df["Gender"] = users_df["Gender"].astype(str).str.strip()
    users_df["Email"] = users_df["Email"].astype(str).str.strip()

    teachers_df["TeacherID"] = teachers_df["TeacherID"].astype(str).str.strip()
    teachers_df["TeacherName"] = teachers_df["TeacherName"].astype(str).str.strip()
    teachers_df["Age"] = pd.to_numeric(teachers_df["Age"], errors="coerce")
    teachers_df["Gender"] = teachers_df["Gender"].astype(str).str.strip()
    teachers_df["Expertise"] = teachers_df["Expertise"].astype(str).str.strip()
    teachers_df["YearsOfExperience"] = pd.to_numeric(teachers_df["YearsOfExperience"], errors="coerce").fillna(0)
    teachers_df["TeacherRating"] = pd.to_numeric(teachers_df["TeacherRating"], errors="coerce").fillna(0.0)

    transactions_df["TransactionID"] = transactions_df["TransactionID"].astype(str).str.strip()
    transactions_df["UserID"] = transactions_df["UserID"].astype(str).str.strip()
    transactions_df["CourseID"] = transactions_df["CourseID"].astype(str).str.strip()
    transactions_df["TeacherID"] = transactions_df["TeacherID"].astype(str).str.strip()
    transactions_df["PaymentMethod"] = transactions_df["PaymentMethod"].astype(str).str.strip()
    transactions_df["Amount"] = pd.to_numeric(transactions_df["Amount"], errors="coerce").fillna(0.0)
    
    # Accept both the bundled day-first CSV strings and database date values.
    transactions_df["TransactionDate"] = pd.to_datetime(
        transactions_df["TransactionDate"], dayfirst=True, errors="coerce"
    )

    logger.info(
        f"Datasets loaded successfully: Users ({len(users_df)}), "
        f"Courses ({len(courses_df)}), Transactions ({len(transactions_df)}), "
        f"Teachers ({len(teachers_df)})"
    )

    return courses_df, users_df, transactions_df, teachers_df


def get_merged_transaction_details() -> pd.DataFrame:
    """
    Enriches transactions with course, user, and teacher metadata for modeling and EDA.
    """
    courses_df, users_df, transactions_df, teachers_df = load_raw_data()

    merged = transactions_df.merge(users_df, on="UserID", how="left", suffixes=("", "_user"))
    merged = merged.merge(courses_df, on="CourseID", how="left", suffixes=("", "_course"))
    merged = merged.merge(teachers_df, on="TeacherID", how="left", suffixes=("", "_teacher"))

    return merged


if __name__ == "__main__":
    courses, users, txns, teachers = load_raw_data()
    print(f"Courses: {courses.shape}")
    print(f"Users: {users.shape}")
    print(f"Transactions: {txns.shape}")
    print(f"Teachers: {teachers.shape}")
