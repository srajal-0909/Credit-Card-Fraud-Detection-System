import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import DB_PATH, FEATURE_SQL, SCHEMA_SQL


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(conn: sqlite3.Connection, schema_path: Path = SCHEMA_SQL) -> None:
    """Create tables and indexes from schema.sql."""
    sql = schema_path.read_text(encoding="utf-8")
    conn.executescript(sql)
    conn.commit()


def load_feature_dataframe(
    db_path: Path = DB_PATH,
    feature_sql_path: Path = FEATURE_SQL,
) -> pd.DataFrame:
    """Run the feature extraction query and return transactions ordered chronologically."""
    query = feature_sql_path.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn)
    return df


def run_sql_script_sections(
    db_path: Path = DB_PATH,
    sql_path: Path = None,
) -> list[tuple[str, pd.DataFrame]]:
    """Execute semicolon-separated SELECT statements and return results."""
    raw = sql_path.read_text(encoding="utf-8")
    statements = [stmt.strip() for stmt in raw.split(";") if stmt.strip()]
    results: list[tuple[str, pd.DataFrame]] = []
    with get_connection(db_path) as conn:
        for stmt in statements:
            lines = [ln for ln in stmt.splitlines() if ln.strip()]
            title = lines[0].lstrip("- ").strip() if lines and lines[0].startswith("--") else "Query"
            df = pd.read_sql_query(stmt, conn)
            results.append((title, df))
    return results


def insert_dataframe(
    conn: sqlite3.Connection,
    table_name: str,
    df: pd.DataFrame,
    chunksize: int = 5000,
) -> None:
    """Bulk-insert a DataFrame into an existing SQLite table."""
    df.to_sql(table_name, conn, if_exists="append", index=False, chunksize=chunksize)
