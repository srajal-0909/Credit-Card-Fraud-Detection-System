import numpy as np
import pandas as pd

from src.features import MODEL_FEATURES, engineer_features, prepare_feature_matrix
from src.train import chronological_split


def _sample_sql_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "transaction_id": 1,
                "cardholder_id": 10,
                "merchant_id": 5,
                "txn_timestamp": "2025-01-05 02:15:00",
                "unix_time": 1736043300,
                "amount": 250.0,
                "is_card_present": 0,
                "distance_from_home": 420.5,
                "cardholder_age": 34,
                "account_age_days": 900,
                "credit_limit": 8000.0,
                "avg_monthly_spend": 1800.0,
                "is_cross_border": 1,
                "merchant_category": "electronics",
                "is_online": 1,
                "seconds_since_prev_txn": -1,
                "prev_amount": 250.0,
                "card_rolling_avg_amt": 60.0,
                "txns_last_1h": 0,
                "txns_last_24h": 0,
                "spend_last_24h": 0.0,
                "is_fraud": 1,
            },
            {
                "transaction_id": 2,
                "cardholder_id": 10,
                "merchant_id": 2,
                "txn_timestamp": "2025-01-05 14:30:00",
                "unix_time": 1736087400,
                "amount": 42.5,
                "is_card_present": 1,
                "distance_from_home": 3.1,
                "cardholder_age": 34,
                "account_age_days": 900,
                "credit_limit": 8000.0,
                "avg_monthly_spend": 1800.0,
                "is_cross_border": 0,
                "merchant_category": "grocery",
                "is_online": 0,
                "seconds_since_prev_txn": 120,
                "prev_amount": 250.0,
                "card_rolling_avg_amt": 150.0,
                "txns_last_1h": 1,
                "txns_last_24h": 1,
                "spend_last_24h": 250.0,
                "is_fraud": 0,
            },
        ]
    )


def test_engineer_features_columns_and_values():
    df = _sample_sql_df()
    X, y = prepare_feature_matrix(df)

    assert list(X.columns) == MODEL_FEATURES
    assert len(y) == 2
    assert not X.isna().any().any()

    eng = engineer_features(df)
    assert eng.loc[0, "is_first_txn"] == 1
    assert eng.loc[0, "is_night"] == 1
    assert eng.loc[0, "cnp_cross_border"] == 1
    assert eng.loc[0, "night_high_amt"] == 1
    assert np.isfinite(eng.loc[0, "log_seconds_since_prev"])

    assert eng.loc[1, "is_first_txn"] == 0
    assert eng.loc[1, "is_rapid_repeat_5m"] == 1
    assert eng.loc[1, "is_night"] == 0
    assert eng.loc[1, "cnp_cross_border"] == 0


def test_chronological_split_sizes_and_order():
    df = pd.DataFrame({"a": np.arange(100)})
    y = pd.Series(np.zeros(100, dtype=int))
    X_tr, X_te, y_tr, y_te = chronological_split(df, y, test_size=0.2)

    assert len(X_tr) == 80
    assert len(X_te) == 20
    assert X_tr["a"].max() < X_te["a"].min()
    assert len(y_tr) == 80 and len(y_te) == 20
