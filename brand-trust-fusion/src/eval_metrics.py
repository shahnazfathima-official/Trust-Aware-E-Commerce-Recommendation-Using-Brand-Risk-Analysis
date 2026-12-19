# ============================================================
# brand-trust-fusion/src/eval_metrics.py
# Shared Stage 6-8 evaluation helpers for Model 1 (brand trust):
# calibration metrics, risk-level metrics, rank correlation and
# shared experiment-log appends (same schema as Experiment 1 log).
# ============================================================

from __future__ import annotations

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

ECE_NUM_BINS = 10


def expected_calibration_error(y_true, y_prob, n_bins: int = ECE_NUM_BINS) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_true)
    if n_total == 0:
        return float("nan")
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        n = int(mask.sum())
        if n == 0:
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        ece += (n / n_total) * abs(acc - conf)
    return float(ece)


def compute_brand_metrics(y_true, risk_score, threshold: float) -> dict:
    """Binary elevated-risk metrics using risk_score >= threshold as positive."""
    y_true = np.asarray(y_true, dtype=int)
    risk_score = np.asarray(risk_score, dtype=float)
    y_pred = (risk_score >= threshold).astype(int)
    if len(np.unique(y_true)) < 2:
        roc = float("nan")
        pr = float("nan")
    else:
        roc = float(roc_auc_score(y_true, risk_score))
        pr = float(average_precision_score(y_true, risk_score))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(pr, 4) if np.isfinite(pr) else None,
        "roc_auc": round(roc, 4) if np.isfinite(roc) else None,
        "ece": round(float(expected_calibration_error(y_true, risk_score)), 4),
        "brier": round(float(brier_score_loss(y_true, risk_score)), 4),
    }


def spearman_corr(x, y) -> float:
    """Rank correlation without a SciPy dependency."""
    a = pd.Series(np.asarray(x, dtype=float)).rank(method="average").to_numpy()
    b = pd.Series(np.asarray(y, dtype=float)).rank(method="average").to_numpy()
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def append_experiment_log(row: dict) -> None:
    log_path = cfg.EXPERIMENT_LOG_PATH
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_df = pd.read_csv(log_path)
        if list(log_df.columns) != LOG_COLUMNS:
            # Align to the canonical schema if columns only differ by extras
            for col in LOG_COLUMNS:
                if col not in log_df.columns:
                    log_df[col] = None
            log_df = log_df[LOG_COLUMNS]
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
