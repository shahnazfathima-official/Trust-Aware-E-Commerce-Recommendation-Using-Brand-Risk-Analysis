# ============================================================
# review-authenticity/src/metrics.py
# Shared Stage 4 evaluation helpers: classification metrics,
# calibration error, threshold tuning, and experiment logging.
# ============================================================

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402

LOG_COLUMNS = [
    "experiment",
    "stage",
    "model",
    "dataset",
    "split",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
    "ece",
    "brier",
    "notes",
]


def expected_calibration_error(y_true, y_prob, n_bins: int = None) -> float:
    n_bins = n_bins or cfg.ECE_NUM_BINS
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        n = mask.sum()
        if n == 0:
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        ece += (n / len(y_true)) * abs(acc - conf)
    return float(ece)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "ece": round(float(expected_calibration_error(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def find_best_threshold(y_true, y_prob, metric: str = "f1") -> tuple[float, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    best_thr, best_score = 0.5, -1.0
    for thr in np.linspace(0.02, 0.98, 97):
        y_pred = (y_prob >= thr).astype(int)
        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        else:
            score = accuracy_score(y_true, y_pred)
        if score > best_score:
            best_score, best_thr = float(score), float(round(thr, 3))
    return best_thr, float(round(best_score, 4))


def append_experiment_log(row: dict) -> None:
    log_path = cfg.WORKSPACE_ROOT / "phase2_eval" / "reports" / "experiment_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_df = pd.read_csv(log_path)
        if list(log_df.columns) != LOG_COLUMNS:
            log_df = pd.DataFrame(columns=LOG_COLUMNS)
    else:
        log_df = pd.DataFrame(columns=LOG_COLUMNS)
    same = (
        (log_df["experiment"] == row["experiment"])
        & (log_df["stage"] == row["stage"])
        & (log_df["model"] == row["model"])
    )
    log_df = log_df.loc[~same]
    log_df = pd.concat([log_df, pd.DataFrame([row], columns=LOG_COLUMNS)], ignore_index=True)
    log_df.to_csv(log_path, index=False)
