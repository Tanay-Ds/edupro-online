import logging
import os
from functools import lru_cache
from typing import Callable, Tuple

import pandas as pd
from sqlalchemy import (
    Column,
    Date,
    Float,
    ForeignKey,
    Index,
    MetaData,
    String,
    Table,
    create_engine,
    func,
    select,
    text,
)
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

metadata = MetaData()

users_table = Table(
    "users",
    metadata,
    Column("UserID", String(32), primary_key=True),
    Column("UserName", String(255), nullable=False),
    Column("Age", Float),
    Column("Gender", String(64)),
    Column("Email", String(255)),
)

courses_table = Table(
    "courses",
    metadata,
    Column("CourseID", String(32), primary_key=True),
    Column("CourseName", String(255), nullable=False),
    Column("CourseCategory", String(255)),
    Column("CourseType", String(64)),
    Column("CourseLevel", String(64)),
    Column("CoursePrice", Float),
    Column("CourseDuration", Float),
    Column("CourseRating", Float),
)

teachers_table = Table(
    "teachers",
    metadata,
    Column("TeacherID", String(32), primary_key=True),
    Column("TeacherName", String(255), nullable=False),
    Column("Age", Float),
    Column("Gender", String(64)),
    Column("Expertise", String(255)),
    Column("YearsOfExperience", Float),
    Column("TeacherRating", Float),
)

transactions_table = Table(
    "transactions",
    metadata,
    Column("TransactionID", String(32), primary_key=True),
    Column("UserID", String(32), ForeignKey("users.UserID"), nullable=False),
    Column("CourseID", String(32), ForeignKey("courses.CourseID"), nullable=False),
    Column("TransactionDate", Date),
    Column("Amount", Float),
    Column("PaymentMethod", String(128)),
    Column("TeacherID", String(32), ForeignKey("teachers.TeacherID"), nullable=False),
)
Index("transactions_user_id_idx", transactions_table.c.UserID)
Index("transactions_course_id_idx", transactions_table.c.CourseID)
Index("transactions_date_idx", transactions_table.c.TransactionDate)

_TABLES = {
    "users": users_table,
    "courses": courses_table,
    "teachers": teachers_table,
    "transactions": transactions_table,
}
_SEED_ORDER = ("users", "courses", "teachers", "transactions")
_POSTGRES_SEED_LOCK_ID = 584392710


def _normalize_database_url(database_url: str) -> str:
    if database_url.startswith("postgres://"):
        return "postgresql+psycopg://" + database_url[len("postgres://"):]
    if database_url.startswith("postgresql://"):
        return "postgresql+psycopg://" + database_url[len("postgresql://"):]
    return database_url


@lru_cache(maxsize=1)
def get_database_engine() -> Engine | None:
    """Create a pooled PostgreSQL engine when DATABASE_URL is configured."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        return None
    return create_engine(
        _normalize_database_url(database_url),
        pool_pre_ping=True,
    )


def _row_counts(connection) -> dict[str, int]:
    return {
        table_name: connection.scalar(
            select(func.count()).select_from(table)
        )
        for table_name, table in _TABLES.items()
    }


def _seed_database(
    engine: Engine,
    csv_data_loader: Callable[[], Tuple[pd.DataFrame, ...]],
) -> None:
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:lock_id)"),
                {"lock_id": _POSTGRES_SEED_LOCK_ID},
            )

        counts = _row_counts(connection)
        if all(counts.values()):
            return
        if any(counts.values()):
            raise RuntimeError(
                "The database contains a partial EduPro dataset. "
                "Complete or clear the four tables before retrying."
            )

        courses_df, users_df, transactions_df, teachers_df = csv_data_loader()
        transactions_df = transactions_df.copy()
        transactions_df["TransactionDate"] = pd.to_datetime(
            transactions_df["TransactionDate"], errors="coerce"
        ).dt.date
        frames = {
            "users": users_df,
            "courses": courses_df,
            "teachers": teachers_df,
            "transactions": transactions_df,
        }
        for table_name in _SEED_ORDER:
            frames[table_name].to_sql(
                table_name,
                connection,
                if_exists="append",
                index=False,
                chunksize=500,
                method="multi",
            )

    logger.info("Seeded the empty database from the bundled CSV datasets.")


def load_database_data(
    engine: Engine,
    csv_data_loader: Callable[[], Tuple[pd.DataFrame, ...]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ensure the database is initialized, then return tables in loader API order."""
    metadata.create_all(engine)
    with engine.connect() as connection:
        counts = _row_counts(connection)

    if not all(counts.values()):
        _seed_database(engine, csv_data_loader)

    with engine.connect() as connection:
        return (
            pd.read_sql(select(courses_table), connection),
            pd.read_sql(select(users_table), connection),
            pd.read_sql(select(transactions_table), connection),
            pd.read_sql(select(teachers_table), connection),
        )
