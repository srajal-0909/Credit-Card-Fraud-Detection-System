import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "distance_from_home",
    "log_distance",
    "is_card_present",
    "is_online",
    "is_cross_border",
    "cardholder_age",
    "account_age_days",
    "credit_limit",
    "avg_monthly_spend",
    "txns_last_1h",
    "txns_last_24h",
    "spend_last_24h",
    "amount_to_rolling_avg",
    "amount_to_credit_limit",
    "amount_to_monthly_spend",
    "spend_24h_to_limit",
    "amount_delta_prev",
    "amount_ratio_prev",
    "is_first_txn",
    "is_rapid_repeat_5m",
    "log_seconds_since_prev",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_night",
    "cnp_cross_border",
    "night_high_amt",
]

CATEGORICAL_FEATURES = ["merchant_category"]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "is_fraud"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create row-level temporal, monetary ratio, and velocity features from the
    SQL-extracted transaction DataFrame. All transformations depend only on the
    current row and past-looking SQL window columns (no future leakage).
    """
    out = df.copy()

    dt = pd.to_datetime(out["txn_timestamp"], utc=True)
    hour = dt.dt.hour
    dow = dt.dt.dayofweek

    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["is_weekend"] = (dow >= 5).astype(int)
    out["is_night"] = hour.between(0, 5).astype(int)

    out["log_amount"] = np.log1p(np.maximum(out["amount"], 0.0))
    out["log_distance"] = np.log1p(np.maximum(out["distance_from_home"], 0.0))

    rolling_avg = np.maximum(out["card_rolling_avg_amt"], 1.0)
    credit_limit = np.maximum(out["credit_limit"], 1.0)
    monthly_spend = np.maximum(out["avg_monthly_spend"], 1.0)
    prev_amt = np.maximum(out["prev_amount"], 1.0)

    out["amount_to_rolling_avg"] = out["amount"] / rolling_avg
    out["amount_to_credit_limit"] = out["amount"] / credit_limit
    out["amount_to_monthly_spend"] = out["amount"] / monthly_spend
    out["spend_24h_to_limit"] = out["spend_last_24h"] / credit_limit
    out["amount_delta_prev"] = out["amount"] - out["prev_amount"]
    out["amount_ratio_prev"] = out["amount"] / prev_amt

    sec_prev = out["seconds_since_prev_txn"]
    out["is_first_txn"] = (sec_prev < 0).astype(int)
    out["is_rapid_repeat_5m"] = ((sec_prev >= 0) & (sec_prev <= 300)).astype(int)
    out["log_seconds_since_prev"] = np.where(
        sec_prev < 0, np.log1p(86400.0), np.log1p(np.maximum(sec_prev, 0.0))
    )

    out["cnp_cross_border"] = (1 - out["is_card_present"]) * out["is_cross_border"]
    out["night_high_amt"] = out["is_night"] * (out["amount_to_rolling_avg"] > 2.5).astype(int)

    return out


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """
    Build a ColumnTransformer that fits strictly on training folds.
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(steps=num_steps)
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return engineered feature matrix X and binary target y."""
    engineered = engineer_features(df)
    X = engineered[MODEL_FEATURES].copy()
    y = engineered[TARGET_COL].astype(int).copy()
    return X, y
