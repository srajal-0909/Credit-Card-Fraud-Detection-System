import sqlite3

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.db import load_feature_dataframe
from src.features import build_preprocessor, prepare_feature_matrix
from src.generate_data import build_database


def test_sql_window_features_no_future_leakage(tmp_path):
    db_file = tmp_path / "mini.db"
    stats = build_database(
        db_path=db_file,
        n_cardholders=40,
        n_merchants=15,
        n_transactions=800,
        seed=7,
    )
    assert stats["transactions"] == 800

    df = load_feature_dataframe(db_path=db_file)
    assert len(df) == 800
    assert df["unix_time"].is_monotonic_increasing

    # First transaction per cardholder must have seconds_since_prev_txn == -1 and txns_last_1h == 0
    first_txns = df.groupby("cardholder_id", as_index=False).first()
    assert (first_txns["seconds_since_prev_txn"] == -1).all()
    assert (first_txns["txns_last_1h"] == 0).all()

    # Check SQLite integrity
    with sqlite3.connect(str(db_file)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        assert count == 800


def test_preprocessor_and_model_fit(tmp_path):
    db_file = tmp_path / "mini_fit.db"
    build_database(
        db_path=db_file,
        n_cardholders=60,
        n_merchants=20,
        n_transactions=1200,
        seed=11,
    )
    df = load_feature_dataframe(db_path=db_file)
    X, y = prepare_feature_matrix(df)

    pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor(scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    pipe.fit(X.iloc[:900], y.iloc[:900])
    probs = pipe.predict_proba(X.iloc[900:])[:, 1]
    assert probs.shape == (300,)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
