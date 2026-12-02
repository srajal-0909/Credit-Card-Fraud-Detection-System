import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import BEST_MODEL_PATH, DB_PATH, MODEL_METADATA_PATH
from src.db import load_feature_dataframe
from src.features import MODEL_FEATURES, engineer_features


def load_artifacts(
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> tuple[object, dict]:
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Trained model artifacts not found at {model_path}. Run training first."
        )
    model = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def score_transactions(
    feature_df: pd.DataFrame,
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    threshold_override: float | None = None,
) -> pd.DataFrame:
    """
    Score transactions extracted from feature_query.sql (or matching DataFrame schema).
    Returns transaction identifiers, fraud probability, binary prediction, and risk tier.
    """
    model, metadata = load_artifacts(model_path=model_path, metadata_path=metadata_path)
    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(metadata["decision_threshold"])
    )

    engineered = engineer_features(feature_df)
    X = engineered[MODEL_FEATURES]
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    cols_to_keep = [
        c
        for c in [
            "transaction_id",
            "cardholder_id",
            "merchant_id",
            "txn_timestamp",
            "amount",
            "merchant_category",
            "is_card_present",
            "is_cross_border",
            "txns_last_1h",
            "is_fraud",
        ]
        if c in engineered.columns
    ]
    result = engineered[cols_to_keep].copy()
    result["fraud_probability"] = probs.round(6)
    result["predicted_fraud"] = preds
    result["threshold_used"] = threshold
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Score transactions with trained fraud model.")
    parser.add_argument("--last-n", type=int, default=500, help="Score the most recent N rows.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional probability cutoff.")
    parser.add_argument("--output", type=Path, default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    df = load_feature_dataframe(db_path=DB_PATH)
    if args.last_n > 0:
        df = df.tail(args.last_n).reset_index(drop=True)

    scored = score_transactions(df, threshold_override=args.threshold)
    flagged = scored[scored["predicted_fraud"] == 1].sort_values(
        "fraud_probability", ascending=False
    )

    print(
        f"Scored {len(scored)} transactions | "
        f"Flagged: {len(flagged)} ({100.0 * len(flagged) / max(1, len(scored)):.2f}%)"
    )
    if not flagged.empty:
        print("\nTop flagged transactions:")
        print(flagged.head(15).to_string(index=False))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(args.output, index=False)
        print(f"\nSaved scored output to {args.output}")


if __name__ == "__main__":
    main()
