import json
from dataclasses import dataclass
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline as SkPipeline
from xgboost import XGBClassifier

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    DB_PATH,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
)
from src.db import load_feature_dataframe
from src.evaluate import (
    compute_metrics,
    find_optimal_threshold,
    plot_confusion_matrices,
    plot_feature_importance,
    plot_pr_curves,
    plot_roc_curves,
    plot_threshold_sweep,
    save_evaluation_reports,
)
from src.features import MODEL_FEATURES, build_preprocessor, prepare_feature_matrix


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    imbalance_strategy: str
    builder: Callable[[float], object]


def _make_model_specs() -> list[ModelSpec]:
    def lr_baseline(_: float):
        return SkPipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        C=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    def lr_balanced(_: float):
        return SkPipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        C=1.0,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    def lr_smote(_: float):
        return ImbPipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=True)),
                ("smote", SMOTE(sampling_strategy=0.25, random_state=RANDOM_STATE)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        C=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    def rf_balanced(_: float):
        return SkPipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=180,
                        max_depth=14,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    def rf_smote(_: float):
        return ImbPipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                ("smote", SMOTE(sampling_strategy=0.25, random_state=RANDOM_STATE)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=180,
                        max_depth=14,
                        min_samples_leaf=3,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    def xgb_baseline(_: float):
        return SkPipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=260,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        eval_metric="logloss",
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    def xgb_weighted(pos_weight: float):
        return SkPipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=260,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        scale_pos_weight=pos_weight,
                        eval_metric="logloss",
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    def xgb_smote(_: float):
        return ImbPipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                ("smote", SMOTE(sampling_strategy=0.25, random_state=RANDOM_STATE)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=260,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        eval_metric="logloss",
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    return [
        ModelSpec("LogReg (Baseline)", "LogisticRegression", "None", lr_baseline),
        ModelSpec("LogReg (Class Weight)", "LogisticRegression", "class_weight=balanced", lr_balanced),
        ModelSpec("LogReg (SMOTE)", "LogisticRegression", "SMOTE(0.25)", lr_smote),
        ModelSpec("RandomForest (Class Weight)", "RandomForest", "balanced_subsample", rf_balanced),
        ModelSpec("RandomForest (SMOTE)", "RandomForest", "SMOTE(0.25)", rf_smote),
        ModelSpec("XGBoost (Baseline)", "XGBoost", "None", xgb_baseline),
        ModelSpec("XGBoost (Weighted)", "XGBoost", "scale_pos_weight", xgb_weighted),
        ModelSpec("XGBoost (SMOTE)", "XGBoost", "SMOTE(0.25)", xgb_smote),
    ]


def chronological_split(
    X: pd.DataFrame, y: pd.Series, test_size: float = TEST_SIZE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split chronologically (assuming rows are ordered by unix_time ascending)
    so the test set simulates future unseen transactions.
    """
    split_idx = int(len(X) * (1.0 - test_size))
    return (
        X.iloc[:split_idx].reset_index(drop=True),
        X.iloc[split_idx:].reset_index(drop=True),
        y.iloc[:split_idx].reset_index(drop=True),
        y.iloc[split_idx:].reset_index(drop=True),
    )


def _extract_feature_importances(fitted_pipeline) -> tuple[list[str], np.ndarray]:
    prep = fitted_pipeline.named_steps["prep"]
    clf = fitted_pipeline.named_steps["clf"]
    feature_names = list(prep.get_feature_names_out())

    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        importances = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        importances = np.zeros(len(feature_names), dtype=float)

    return feature_names, importances


def run_training(db_path=DB_PATH) -> dict:
    raw_df = load_feature_dataframe(db_path=db_path)
    X, y = prepare_feature_matrix(raw_df)
    X_train, X_test, y_train, y_test = chronological_split(X, y, test_size=TEST_SIZE)

    print(
        f"Loaded {len(X)} transactions | "
        f"Train: {len(X_train)} ({int(y_train.sum())} fraud, {y_train.mean():.3%}) | "
        f"Test: {len(X_test)} ({int(y_test.sum())} fraud, {y_test.mean():.3%})"
    )

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    specs = _make_model_specs()

    cv_rows = []
    test_rows = []
    test_probs_by_model: dict[str, np.ndarray] = {}
    test_preds_by_model: dict[str, np.ndarray] = {}
    fitted_models: dict[str, object] = {}
    oof_sweeps: dict[str, tuple[float, pd.DataFrame]] = {}

    y_train_arr = y_train.to_numpy()
    y_test_arr = y_test.to_numpy()

    for spec in specs:
        oof_probs = np.zeros(len(X_train), dtype=float)
        fold_metrics = []

        for train_idx, val_idx in skf.split(X_train, y_train_arr):
            X_tr = X_train.iloc[train_idx]
            y_tr = y_train_arr[train_idx]
            X_va = X_train.iloc[val_idx]
            y_va = y_train_arr[val_idx]

            neg_count = float((y_tr == 0).sum())
            pos_count = max(1.0, float((y_tr == 1).sum()))
            pos_weight = neg_count / pos_count

            pipe = spec.builder(pos_weight)
            pipe.fit(X_tr, y_tr)

            val_probs = pipe.predict_proba(X_va)[:, 1]
            oof_probs[val_idx] = val_probs
            fold_metrics.append(compute_metrics(y_va, val_probs, threshold=0.5))

        fold_df = pd.DataFrame(fold_metrics)
        best_thr, sweep_df = find_optimal_threshold(y_train_arr, oof_probs, metric="f1")
        oof_tuned = compute_metrics(y_train_arr, oof_probs, threshold=best_thr)
        oof_sweeps[spec.name] = (best_thr, sweep_df)

        cv_rows.append(
            {
                "model": spec.name,
                "family": spec.family,
                "imbalance_strategy": spec.imbalance_strategy,
                "cv_precision_mean": round(fold_df["precision"].mean(), 4),
                "cv_precision_std": round(fold_df["precision"].std(ddof=1), 4),
                "cv_recall_mean": round(fold_df["recall"].mean(), 4),
                "cv_recall_std": round(fold_df["recall"].std(ddof=1), 4),
                "cv_f1_mean": round(fold_df["f1"].mean(), 4),
                "cv_f1_std": round(fold_df["f1"].std(ddof=1), 4),
                "cv_roc_auc_mean": round(fold_df["roc_auc"].mean(), 4),
                "cv_roc_auc_std": round(fold_df["roc_auc"].std(ddof=1), 4),
                "cv_pr_auc_mean": round(fold_df["pr_auc"].mean(), 4),
                "oof_tuned_threshold": round(best_thr, 2),
                "oof_tuned_precision": round(oof_tuned["precision"], 4),
                "oof_tuned_recall": round(oof_tuned["recall"], 4),
                "oof_tuned_f1": round(oof_tuned["f1"], 4),
            }
        )

        # Fit on full training split and evaluate on untouched chronological test set
        full_neg = float((y_train_arr == 0).sum())
        full_pos = max(1.0, float((y_train_arr == 1).sum()))
        full_pipe = spec.builder(full_neg / full_pos)
        full_pipe.fit(X_train, y_train_arr)

        test_prob = full_pipe.predict_proba(X_test)[:, 1]
        default_metrics = compute_metrics(y_test_arr, test_prob, threshold=0.5)
        tuned_metrics = compute_metrics(y_test_arr, test_prob, threshold=best_thr)

        test_probs_by_model[spec.name] = test_prob
        test_preds_by_model[spec.name] = (test_prob >= best_thr).astype(int)
        fitted_models[spec.name] = full_pipe

        test_rows.append(
            {
                "model": spec.name,
                "family": spec.family,
                "imbalance_strategy": spec.imbalance_strategy,
                "threshold": round(best_thr, 2),
                "precision": round(tuned_metrics["precision"], 4),
                "recall": round(tuned_metrics["recall"], 4),
                "f1": round(tuned_metrics["f1"], 4),
                "roc_auc": round(tuned_metrics["roc_auc"], 4),
                "pr_auc": round(tuned_metrics["pr_auc"], 4),
                "default_0.5_f1": round(default_metrics["f1"], 4),
                "tp": tuned_metrics["tp"],
                "fp": tuned_metrics["fp"],
                "fn": tuned_metrics["fn"],
                "tn": tuned_metrics["tn"],
            }
        )
        print(
            f"  {spec.name:<28} | CV ROC-AUC={fold_df['roc_auc'].mean():.4f} | "
            f"OOF thr={best_thr:.2f} | Test P={tuned_metrics['precision']:.3f} "
            f"R={tuned_metrics['recall']:.3f} F1={tuned_metrics['f1']:.3f} "
            f"ROC-AUC={tuned_metrics['roc_auc']:.4f}"
        )

    cv_summary = pd.DataFrame(cv_rows).sort_values("oof_tuned_f1", ascending=False).reset_index(drop=True)
    test_summary = pd.DataFrame(test_rows).sort_values("f1", ascending=False).reset_index(drop=True)

    # Select best model strictly from cross-validation (OOF F1, tie-broken by CV PR-AUC)
    best_row = cv_summary.sort_values(
        ["oof_tuned_f1", "cv_pr_auc_mean"], ascending=[False, False]
    ).iloc[0]
    best_name = str(best_row["model"])
    best_threshold = float(best_row["oof_tuned_threshold"])
    best_model = fitted_models[best_name]
    best_test_row = test_summary[test_summary["model"] == best_name].iloc[0].to_dict()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, BEST_MODEL_PATH)

    metadata = {
        "model_name": best_name,
        "decision_threshold": best_threshold,
        "feature_columns": MODEL_FEATURES,
        "cv_folds": CV_FOLDS,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "cv_oof_f1": float(best_row["oof_tuned_f1"]),
        "cv_roc_auc": float(best_row["cv_roc_auc_mean"]),
        "cv_pr_auc": float(best_row["cv_pr_auc_mean"]),
        "test_metrics": best_test_row,
    }
    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    save_evaluation_reports(cv_summary, test_summary, metadata, reports_dir=REPORTS_DIR)

    # Generate diagnostic plots (keep ROC/PR clean with top representative models + all confusion matrices)
    plot_roc_curves(y_test_arr, test_probs_by_model, out_path=FIGURES_DIR / "roc_curves.png")
    plot_pr_curves(y_test_arr, test_probs_by_model, out_path=FIGURES_DIR / "pr_curves.png")
    plot_confusion_matrices(
        y_test_arr, test_preds_by_model, out_path=FIGURES_DIR / "confusion_matrices.png"
    )
    _, best_sweep_df = oof_sweeps[best_name]
    plot_threshold_sweep(
        best_sweep_df,
        best_threshold,
        best_name,
        out_path=FIGURES_DIR / "threshold_tuning.png",
    )
    feat_names, importances = _extract_feature_importances(best_model)
    plot_feature_importance(
        feat_names,
        importances,
        best_name,
        top_n=15,
        out_path=FIGURES_DIR / "feature_importance.png",
    )

    print(f"\nSelected best model (by CV OOF F1): {best_name} @ threshold={best_threshold:.2f}")
    print(f"Saved model to {BEST_MODEL_PATH}")
    return metadata


if __name__ == "__main__":
    run_training()
