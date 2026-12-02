import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import FIGURES_DIR, REPORTS_DIR


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute classification metrics at a specific probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1",
    min_precision: float = 0.0,
) -> tuple[float, pd.DataFrame]:
    """
    Sweep candidate thresholds on out-of-fold probabilities to select an operating
    threshold without peeking at the held-out test set.
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    rows = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        rows.append(
            {
                "threshold": round(float(thr), 4),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "alerts": int(y_pred.sum()),
            }
        )

    sweep_df = pd.DataFrame(rows)
    eligible = sweep_df[sweep_df["precision"] >= min_precision]
    if eligible.empty:
        eligible = sweep_df

    best_idx = eligible[metric].idxmax()
    best_thr = float(eligible.loc[best_idx, "threshold"])
    return best_thr, sweep_df


def plot_roc_curves(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    out_path: Path = FIGURES_DIR / "roc_curves.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1.0, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Test Set ROC Curves")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_pr_curves(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    out_path: Path = FIGURES_DIR / "pr_curves.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    baseline = float(np.mean(y_true))
    for name, probs in model_probs.items():
        precision, recall, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax.plot(recall, precision, linewidth=1.8, label=f"{name} (AP = {ap:.4f})")

    ax.axhline(
        baseline,
        linestyle="--",
        color="#666666",
        linewidth=1.0,
        label=f"Baseline prevalence ({baseline:.4f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Test Set Precision-Recall Curves")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_confusion_matrices(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    out_path: Path = FIGURES_DIR / "confusion_matrices.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_models = len(predictions)
    cols = min(3, n_models)
    rows = int(np.ceil(n_models / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.8 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (name, y_pred) in zip(axes_flat, predictions.items()):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Legit (0)", "Fraud (1)"],
            yticklabels=["Legit (0)", "Fraud (1)"],
        )
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    for ax in axes_flat[len(predictions) :]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_threshold_sweep(
    sweep_df: pd.DataFrame,
    chosen_threshold: float,
    model_name: str,
    out_path: Path = FIGURES_DIR / "threshold_tuning.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    ax.plot(sweep_df["threshold"], sweep_df["precision"], label="Precision", linewidth=1.8)
    ax.plot(sweep_df["threshold"], sweep_df["recall"], label="Recall", linewidth=1.8)
    ax.plot(sweep_df["threshold"], sweep_df["f1"], label="F1 Score", linewidth=2.0)
    ax.axvline(
        chosen_threshold,
        color="#333333",
        linestyle="--",
        linewidth=1.2,
        label=f"Selected threshold = {chosen_threshold:.2f}",
    )

    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Out-of-Fold Threshold Trade-off ({model_name})")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="best", frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    model_name: str,
    top_n: int = 15,
    out_path: Path = FIGURES_DIR / "feature_importance.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    order = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(7.8, 5.4))

    ax.barh(np.array(feature_names)[order], importances[order], color="#2c5f8a")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Features ({model_name})")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_evaluation_reports(
    cv_summary: pd.DataFrame,
    test_summary: pd.DataFrame,
    best_model_info: dict,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    cv_summary.to_csv(reports_dir / "cv_results.csv", index=False)
    test_summary.to_csv(reports_dir / "test_results.csv", index=False)
    with open(reports_dir / "best_model_summary.json", "w", encoding="utf-8") as f:
        json.dump(best_model_info, f, indent=2)
