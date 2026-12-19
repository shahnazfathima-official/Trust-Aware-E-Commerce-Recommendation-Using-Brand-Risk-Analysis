# ============================================================
# brand-trust-fusion/src/reliability.py
# Stage 6 - Evidence reliability estimators for Model 1.
#
# C_m = N_m / (N_m + k_m) * Q_m  for m in
#       {review, sentiment, behavior, reputation}.
# Missing sources receive reliability 0 and are excluded from the
# fusion weights (never imputed with a default signal value).
# ============================================================

from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg

SOURCE_NAMES = list(cfg.SOURCE_NAMES)  # [review, sentiment, behavior, reputation]


def smoothed_reliability(n, quality, k: float) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    quality = np.asarray(quality, dtype=float)
    n = np.where(np.isfinite(n) & (n > 0), n, 0.0)
    quality = np.clip(np.where(np.isfinite(quality), quality, 0.0), 0.0, 1.0)
    ratio = np.where(n > 0, n / (n + float(k)), 0.0)
    return np.clip(ratio * quality, 0.0, 1.0)


def compute_reliabilities(df: pd.DataFrame, k: dict | None = None) -> pd.DataFrame:
    """Add source reliabilities and coverage/confidence to a staged brand frame.

    Expected columns:
      has_review_source / has_sentiment_source / has_behavior_source / has_reputation_source (bool)
      n_reviews, evidence_quality_q, pos_ratio, neg_ratio, neu_ratio,
      total_events
    """
    k = dict(k or cfg.RELIABILITY_SMOOTHING_K)
    out = df.copy()
    n = len(out)

    def _col(name: str, default: float = 0.0) -> np.ndarray:
        if name in out.columns:
            return pd.to_numeric(out[name], errors="coerce").to_numpy(dtype=float)
        return np.full(n, default, dtype=float)

    n_reviews = np.where(np.isfinite(_col("n_reviews")), np.maximum(_col("n_reviews"), 0.0), 0.0)
    total_events = np.where(np.isfinite(_col("total_events")), np.maximum(_col("total_events"), 0.0), 0.0)

    has_review = out["has_review_source"].to_numpy(dtype=bool)
    has_sentiment = out["has_sentiment_source"].to_numpy(dtype=bool)
    has_behavior = out["has_behavior_source"].to_numpy(dtype=bool)
    has_reputation = out["has_reputation_source"].to_numpy(dtype=bool)

    # N and Q per source
    out["N_review"] = np.where(has_review, n_reviews, 0.0)
    out["Q_review"] = np.where(
        has_review, np.clip(_col("evidence_quality_q"), 0.0, 1.0), 0.0
    )
    out["C_review"] = smoothed_reliability(out["N_review"], out["Q_review"], k["review"])

    label_coverage = np.clip(_col("pos_ratio") + _col("neg_ratio") + _col("neu_ratio"), 0.0, 1.0)
    out["N_sentiment"] = np.where(has_sentiment, n_reviews * np.maximum(label_coverage, 0.0), 0.0)
    out["Q_sentiment"] = np.where(has_sentiment, label_coverage, 0.0)
    out["C_sentiment"] = smoothed_reliability(out["N_sentiment"], out["Q_sentiment"], k["sentiment"])

    out["N_behavior"] = np.where(has_behavior, total_events, 0.0)
    # Phase I trust rows are already restricted to sufficient-evidence brands.
    out["Q_behavior"] = np.where(has_behavior, 1.0, 0.0)
    out["C_behavior"] = smoothed_reliability(out["N_behavior"], out["Q_behavior"], k["behavior"])

    out["N_reputation"] = np.where(has_reputation, n_reviews, 0.0)
    out["Q_reputation"] = np.where(has_reputation, 1.0, 0.0)
    out["C_reputation"] = smoothed_reliability(
        out["N_reputation"], out["Q_reputation"], k["reputation"]
    )

    # Evidence coverage = fraction of the four sources that are available.
    avail = np.column_stack([has_review, has_sentiment, has_behavior, has_reputation]).astype(float)
    out["evidence_coverage"] = avail.mean(axis=1)

    # Confidence = mean reliability across all four sources: drops as any
    # source is missing or sparse, independently of the trust score itself.
    c_cols = ["C_review", "C_sentiment", "C_behavior", "C_reputation"]
    out["confidence"] = np.clip(out[c_cols].to_numpy(dtype=float).mean(axis=1), 0.0, 1.0)
    out["low_confidence"] = out["confidence"] < float(cfg.MIN_CONFIDENCE_THRESHOLD)
    return out
