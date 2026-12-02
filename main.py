import argparse

from src.config import DB_PATH, EDA_SQL
from src.db import run_sql_script_sections
from src.generate_data import build_database
from src.predict import main as predict_main
from src.train import run_training


def run_eda() -> None:
    sections = run_sql_script_sections(db_path=DB_PATH, sql_path=EDA_SQL)
    for title, df in sections:
        print(f"\n=== {title} ===")
        print(df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Credit Card Fraud Detection System CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init-db", help="Generate synthetic data and populate SQLite DB.")
    subparsers.add_parser("eda", help="Run exploratory SQL queries on the database.")
    subparsers.add_parser("train", help="Run 5-fold CV training, threshold tuning, and evaluation.")
    subparsers.add_parser("run-all", help="Build DB, run EDA, and train/evaluate all models.")

    args, remaining = parser.parse_known_args()
    if args.command == "init-db":
        stats = build_database()
        print(
            f"Built {stats['db_path']} ({stats['transactions']} rows, "
            f"{stats['fraud_count']} fraud = {stats['fraud_rate_pct']}%)"
        )
    elif args.command == "eda":
        run_eda()
    elif args.command == "train":
        run_training()
    elif args.command == "run-all":
        stats = build_database()
        print(
            f"Built {stats['db_path']} ({stats['transactions']} rows, "
            f"{stats['fraud_count']} fraud = {stats['fraud_rate_pct']}%)"
        )
        run_eda()
        run_training()


if __name__ == "__main__":
    main()
