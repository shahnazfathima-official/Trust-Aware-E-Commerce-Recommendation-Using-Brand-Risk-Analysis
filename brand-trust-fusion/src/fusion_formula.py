# ============================================================
# brand-trust-fusion/src/fusion_formula.py
# Stage 6 - Model 1 explainable formula-based brand trust fusion
#
# Signals (all normalized to 0-1, risk-oriented components):
#   R = review authenticity risk (Stage 5 confidence-weighted)
#   1-S = sentiment risk, S = (avg_sentiment + 1) / 2
#   B = Phase I behavioral suspiciousness (risk)
#   1-P = reputation risk, P = (rating_mean - 1) / 4
#
# Reliability-aware weights:
#   w_i = C_i * exp(z_i) / sum_j C_j * exp(z_j)
# Trust:
#   trust = 1 - sum_i w_i * risk_i   (0-1; equivalent to T/100 in plan)
# Confidence:
#   mean(C_review, C_sentiment, C_behavior, C_reputation)
#
# Brands with no behavioral record and no matched review evidence are
# preserved as explicit standard safety fallback rows, never imputed
# as trusted or suspicious.
# ============================================================

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from eval_metrics import append_experiment_log, compute_brand_metrics, spearman_corr  # noqa: E402
from reliability import SOURCE_NAMES, compute_reliabilities  # noqa: E402

C_SOURCE_COLS = ["C_review", "C_sentiment", "C_behavior", "C_reputation"]


def _r(v, ndigits: int = 4):
    """Round a scalar to JSON-safe float or None."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return round(f, ndigits)


def _is_finite(arr) -> np.ndarray:
    return np.isfinite(np.asarray(arr, dtype=float))


def _dist(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return {"n": 0, "mean": None, "median": None, "q10": None, "q90": None, "min": None, "max": None}
    return {
        "n": int(len(s)),
        "mean": _r(s.mean()),
        "median": _r(s.median()),
        "q10": _r(s.quantile(0.10)),
        "q90": _r(s.quantile(0.90)),
        "min": _r(s.min()),
        "max": _r(s.max()),
    }


def build_master() -> pd.DataFrame:
    matching = pd.read_csv(cfg.BRAND_MATCHING_PATH)
    evidence = pd.read_csv(cfg.BRAND_REVIEW_EVIDENCE_PATH)
    trust = pd.read_csv(cfg.PHASE1_TRUST_DATASET_PATH)
    brand_feat = pd.read_csv(cfg.PHASE1_BRAND_FEATURES_PATH)

    matching["rees46_brand"] = matching["rees46_brand"].astype(str).str.strip()
    trust["brand_l"] = trust["brand"].astype(str).str.strip().str.lower()
    trust = trust.drop_duplicates("brand_l").set_index("brand_l")
    brand_feat["brand_l"] = brand_feat["brand"].astype(str).str.strip().str.lower()
    brand_feat = brand_feat.drop_duplicates("brand_l").set_index("brand_l")
    evidence["brand_norm"] = evidence["brand_norm"].astype(str).str.strip()
    evidence = evidence.drop_duplicates("brand_norm").set_index("brand_norm")

    brands = sorted(set(matching["rees46_brand"]) | set(trust.index))
    df = pd.DataFrame({"brand": brands})

    # Brand matching / review evidence join
    m_idx = matching.drop_duplicates("rees46_brand").set_index("rees46_brand")
    df["match_method"] = df["brand"].map(m_idx["match_method"]).fillna("not_in_matching")
    df["match_confidence_raw"] = pd.to_numeric(
        df["brand"].map(m_idx["match_confidence"]), errors="coerce"
    )
    ev_numeric = [
        "match_confidence", "n_reviews", "n_with_image", "review_risk_avg", "review_risk_weighted",
        "pct_high_risk_reviews", "pos_ratio", "neg_ratio", "neu_ratio", "avg_sentiment",
        "rating_mean", "rating_var", "pct_1star", "pct_5star", "review_burst_score",
        "review_similarity_avg", "verified_purchase_ratio", "reviewer_concentration",
        "evidence_quality_q", "data_completeness",
    ]
    for c in ev_numeric:
        df[c] = pd.to_numeric(df["brand"].map(evidence[c]), errors="coerce") if c in evidence.columns else np.nan
    df["match_status_ev"] = df["brand"].map(evidence["match_status"])
    df["match_status"] = df["match_status_ev"].fillna("not_in_matching")

    # Phase I behavioral trust join
    df["has_phase1"] = df["brand"].isin(trust.index)
    for src, dst in [
        ("suspiciousness_score", "phase1_suspiciousness_score"),
        ("trust_score", "phase1_trust_score"),
        ("risk_level", "phase1_risk_level"),
        ("trust_category", "phase1_trust_category"),
        ("analyzed_categories", "phase1_analyzed_categories"),
        ("anomalous_categories", "phase1_anomalous_categories"),
    ]:
        df[dst] = df["brand"].map(trust[src])
    df["total_events"] = pd.to_numeric(df["brand"].map(brand_feat["total_events"]), errors="coerce")
    df["unique_sessions"] = pd.to_numeric(df["brand"].map(brand_feat["unique_sessions"]), errors="coerce")
    if (df.loc[df["has_phase1"], "total_events"].isna()).any():
        missing = df.loc[df["has_phase1"] & df["total_events"].isna(), "brand"].tolist()
        raise RuntimeError(f"Phase I trust brands missing total_events: {missing[:5]}")

    return df


def main() -> None:
    t0 = time.time()
    print("[stage6] building brand master table (union of brand_matching + Phase I trust brands) ...", flush=True)
    df = build_master()
    n_brands = len(df)
    n_reviews = pd.to_numeric(df["n_reviews"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    matched = df["match_status"].eq("matched").to_numpy()
    has_reviews = matched & (n_reviews > 0)

    # ---------------- Signals ----------------
    # Review risk: confidence-weighted Stage 5 aggregate; explicit fallback to
    # simple average when confidence-weighted is undefined (total confidence 0).
    rr_weighted = pd.to_numeric(df["review_risk_weighted"], errors="coerce").to_numpy(dtype=float)
    rr_avg = pd.to_numeric(df["review_risk_avg"], errors="coerce").to_numpy(dtype=float)
    review_risk = np.where(np.isfinite(rr_weighted), rr_weighted, rr_avg)
    review_risk = np.clip(review_risk, 0.0, 1.0)

    avg_sent = pd.to_numeric(df["avg_sentiment"], errors="coerce").to_numpy(dtype=float)
    sentiment_pos = np.clip((avg_sent + 1.0) / 2.0, 0.0, 1.0)
    sentiment_risk = np.where(np.isfinite(sentiment_pos), 1.0 - sentiment_pos, np.nan)

    behavior_risk = pd.to_numeric(df["phase1_suspiciousness_score"], errors="coerce").to_numpy(dtype=float)
    behavior_risk = np.clip(behavior_risk, 0.0, 1.0)

    rating_mean = pd.to_numeric(df["rating_mean"], errors="coerce").to_numpy(dtype=float)
    reputation_pos = np.clip((rating_mean - 1.0) / 4.0, 0.0, 1.0)
    reputation_risk = np.where(np.isfinite(reputation_pos), 1.0 - reputation_pos, np.nan)

    # ---------------- Source availability ----------------
    label_cov = (
        pd.to_numeric(df["pos_ratio"], errors="coerce").fillna(0.0)
        + pd.to_numeric(df["neg_ratio"], errors="coerce").fillna(0.0)
        + pd.to_numeric(df["neu_ratio"], errors="coerce").fillna(0.0)
    ).to_numpy(dtype=float)
    has_review_source = has_reviews & _is_finite(review_risk)
    has_sentiment_source = has_reviews & _is_finite(avg_sent) & (label_cov > 0)
    has_behavior_source = df["has_phase1"].to_numpy(dtype=bool) & _is_finite(behavior_risk)
    has_reputation_source = has_reviews & _is_finite(rating_mean)

    df["has_review_source"] = has_review_source
    df["has_sentiment_source"] = has_sentiment_source
    df["has_behavior_source"] = has_behavior_source
    df["has_reputation_source"] = has_reputation_source
    df["review_risk"] = np.where(has_review_source, review_risk, np.nan)
    df["sentiment_risk"] = np.where(has_sentiment_source, sentiment_risk, np.nan)
    df["behavior_risk"] = np.where(has_behavior_source, behavior_risk, np.nan)
    df["reputation_risk"] = np.where(has_reputation_source, reputation_risk, np.nan)

    # ---------------- Reliabilities & weights ----------------
    rel = compute_reliabilities(df)
    C = rel[C_SOURCE_COLS].to_numpy(dtype=float)
    z = np.asarray(cfg.SOURCE_IMPORTANCE_Z, dtype=float)
    if z.shape != (4,):
        raise ValueError("SOURCE_IMPORTANCE_Z must have 4 entries")
    raw = C * np.exp(z)[None, :]
    sum_raw = raw.sum(axis=1)
    scored_mask = sum_raw > 1e-12
    weights = np.zeros_like(raw)
    weights[scored_mask] = raw[scored_mask] / sum_raw[scored_mask, None]

    # risk components in SOURCE_NAMES order: [review, sentiment, behavior, reputation]
    risk_stack = np.column_stack(
        [
            rel["review_risk"].to_numpy(dtype=float),
            rel["sentiment_risk"].to_numpy(dtype=float),
            rel["behavior_risk"].to_numpy(dtype=float),
            rel["reputation_risk"].to_numpy(dtype=float),
        ]
    )
    risk_filled = np.where(np.isfinite(risk_stack), risk_stack, 0.0)
    weighted_risk = (weights * risk_filled).sum(axis=1)
    trust_formula = np.clip(1.0 - weighted_risk, 0.0, 1.0)

    # ---------------- Fallback & final scoring ----------------
    FALLBACK_TRUST = 0.75
    FALLBACK_SUSP = 0.25
    FALLBACK_RISK = "Medium"
    FALLBACK_CATEGORY = "Insufficient Evidence"
    FALLBACK_PENALTY = 0.75

    trust = np.where(scored_mask, trust_formula, FALLBACK_TRUST)
    # Round first so risk_level, suspiciousness and saved trust use the same values.
    trust = np.round(trust, 4)
    suspiciousness = np.round(1.0 - trust, 4)
    confidence = np.where(scored_mask, np.round(rel["confidence"].to_numpy(dtype=float), 4), 0.0)
    evidence_coverage = np.where(
        scored_mask, np.round(rel["evidence_coverage"].to_numpy(dtype=float), 4), 0.0
    )

    low_thr = float(cfg.TRUST_HIGH_RISK_THRESHOLD)   # 0.33 -> High risk if trust <= 0.33
    high_thr = float(cfg.TRUST_LOW_RISK_THRESHOLD)   # 0.67 -> Low risk if trust > 0.67
    risk_level = np.empty(n_brands, dtype=object)
    trust_category = np.empty(n_brands, dtype=object)
    for i in range(n_brands):
        if not scored_mask[i]:
            risk_level[i] = FALLBACK_RISK
            trust_category[i] = FALLBACK_CATEGORY
        elif trust[i] > high_thr:
            risk_level[i] = "Low"
            trust_category[i] = "High Trust"
        elif trust[i] <= low_thr:
            risk_level[i] = "High"
            trust_category[i] = "Low Trust"
        else:
            risk_level[i] = "Medium"
            trust_category[i] = "Medium Trust"
    penalty = np.array([float(cfg.RISK_PENALTIES.get(str(r), 0.75)) for r in risk_level], dtype=float)

    scoring_status = np.where(scored_mask, "phase2_scored", "fallback")

    # Accepted-match confidence: only accepted matched brands carry match confidence;
    # others have no accepted Amazon brand link -> 0.0 (no silent suggestion fusion).
    match_conf = np.where(
        matched & _is_finite(pd.to_numeric(df["match_confidence"], errors="coerce").to_numpy(dtype=float)),
        pd.to_numeric(df["match_confidence"], errors="coerce").to_numpy(dtype=float),
        0.0,
    )
    match_conf = np.round(np.clip(match_conf, 0.0, 1.0), 4)

    has_behavior_arr = has_behavior_source
    group = np.empty(n_brands, dtype=object)
    for i in range(n_brands):
        if not scored_mask[i]:
            group[i] = "fallback"
        elif has_behavior_arr[i] and has_reviews[i]:
            group[i] = "behavior_and_review"
        elif has_behavior_arr[i]:
            group[i] = "behavior_only"
        else:
            group[i] = "review_only"

    # ---------------- Component JSON + explanation ----------------
    component_json_list = []
    explanations = []
    for i in range(n_brands):
        if not scored_mask[i]:
            comp = {
                "model_version": cfg.MODEL_VERSION,
                "fallback": True,
                "group": "fallback",
                "match_status": str(df["match_status"].iloc[i]),
                "source_order": SOURCE_NAMES,
                "z": [float(v) for v in z],
                "signals": {},
                "reliability": {},
                "weights": {},
                "available": {
                    "review": False,
                    "sentiment": False,
                    "behavior": False,
                    "reputation": False,
                },
                "counts": {"n_reviews": 0, "n_with_image": 0, "n_behavior_events": 0},
                "confidence_formula": "mean(C_review,C_sentiment,C_behavior,C_reputation)",
                "trust_scale": "0-1",
                "reason": "No Phase I behavioral record and no matched Amazon review evidence",
            }
            component_json_list.append(json.dumps(comp, allow_nan=False))
            explanations.append(
                "Insufficient evidence: no Phase I behavioral record and no matched Amazon review "
                "evidence; standard safety fallback applied (trust=0.750, penalty=0.750)."
            )
            continue

        avail = {
            "review": bool(has_review_source[i]),
            "sentiment": bool(has_sentiment_source[i]),
            "behavior": bool(has_behavior_source[i]),
            "reputation": bool(has_reputation_source[i]),
        }
        w_i = weights[i]
        risk_i = risk_stack[i]
        dominant_idx = int(np.argmax(w_i))
        dominant = SOURCE_NAMES[dominant_idx]
        comp = {
            "model_version": cfg.MODEL_VERSION,
            "fallback": False,
            "group": str(group[i]),
            "match_status": str(df["match_status"].iloc[i]),
            "source_order": SOURCE_NAMES,
            "z": [float(v) for v in z],
            "signals": {
                "review_risk": _r(risk_i[0]),
                "sentiment_risk": _r(risk_i[1]),
                "sentiment_positivity": _r(sentiment_pos[i]),
                "behavior_risk": _r(risk_i[2]),
                "reputation_risk": _r(risk_i[3]),
                "reputation_positivity": _r(reputation_pos[i]),
                "weighted_risk": _r(weighted_risk[i]),
            },
            "reliability": {
                "C_review": _r(C[i, 0]), "C_sentiment": _r(C[i, 1]),
                "C_behavior": _r(C[i, 2]), "C_reputation": _r(C[i, 3]),
                "N_review": _r(rel["N_review"].iloc[i], 2), "Q_review": _r(rel["Q_review"].iloc[i]),
                "N_sentiment": _r(rel["N_sentiment"].iloc[i], 2), "Q_sentiment": _r(rel["Q_sentiment"].iloc[i]),
                "N_behavior": _r(rel["N_behavior"].iloc[i], 2), "Q_behavior": _r(rel["Q_behavior"].iloc[i]),
                "N_reputation": _r(rel["N_reputation"].iloc[i], 2), "Q_reputation": _r(rel["Q_reputation"].iloc[i]),
            },
            "weights": {name: _r(w_i[k]) for k, name in enumerate(SOURCE_NAMES)},
            "available": avail,
            "counts": {
                "n_reviews": int(n_reviews[i]),
                "n_with_image": int(
                    0 if not np.isfinite(pd.to_numeric(df["n_with_image"].iloc[i], errors="coerce"))
                    else pd.to_numeric(df["n_with_image"].iloc[i], errors="coerce")
                ),
                "n_behavior_events": int(rel["N_behavior"].iloc[i]),
            },
            "review_evidence": {
                "evidence_quality_q": _r(df["evidence_quality_q"].iloc[i]),
                "data_completeness": _r(df["data_completeness"].iloc[i]),
                "review_risk_weighted": _r(df["review_risk_weighted"].iloc[i]),
                "review_risk_avg": _r(df["review_risk_avg"].iloc[i]),
                "pct_high_risk_reviews": _r(df["pct_high_risk_reviews"].iloc[i]),
                "review_burst_score": _r(df["review_burst_score"].iloc[i]),
                "review_similarity_avg": _r(df["review_similarity_avg"].iloc[i]),
                "verified_purchase_ratio": _r(df["verified_purchase_ratio"].iloc[i]),
                "reviewer_concentration": _r(df["reviewer_concentration"].iloc[i]),
            },
            "confidence": _r(confidence[i]),
            "evidence_coverage": _r(evidence_coverage[i]),
            "low_confidence": bool(confidence[i] < float(cfg.MIN_CONFIDENCE_THRESHOLD)),
            "dominant_source": dominant,
            "confidence_formula": "mean(C_review,C_sentiment,C_behavior,C_reputation)",
            "trust_scale": "0-1",
        }
        component_json_list.append(json.dumps(comp, allow_nan=False))

        def _fmt(v):
            return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{float(v):.3f}"

        explanations.append(
            f"Phase II trust {trust[i]:.3f} ({risk_level[i]} risk, confidence {confidence[i]:.2f}, "
            f"{int(round(evidence_coverage[i]*4))}/4 sources): weighted risk {weighted_risk[i]:.3f} led by "
            f"{dominant} (w={w_i[dominant_idx]:.2f}); review={_fmt(risk_i[0])}, sentiment={_fmt(risk_i[1])}, "
            f"behavior={_fmt(risk_i[2])}, reputation={_fmt(risk_i[3])}."
        )

    out = pd.DataFrame(
        {
            "brand": df["brand"].to_numpy(),
            "trust_score": trust,
            "confidence": confidence,
            "risk_level": risk_level,
            "penalty_multiplier": penalty,
            "suspiciousness_score": suspiciousness,
            "trust_category": trust_category,
            "scoring_status": scoring_status,
            "review_risk": np.round(df["review_risk"].to_numpy(dtype=float), 4),
            "sentiment_risk": np.round(df["sentiment_risk"].to_numpy(dtype=float), 4),
            "behavior_risk": np.round(df["behavior_risk"].to_numpy(dtype=float), 4),
            "reputation_risk": np.round(df["reputation_risk"].to_numpy(dtype=float), 4),
            "evidence_coverage": evidence_coverage,
            "match_confidence": match_conf,
            "explanation": explanations,
            "component_json": component_json_list,
        }
    )
    out = out[cfg.BRAND_TRUST_PHASE2_COLUMNS]
    out.to_csv(cfg.BRAND_TRUST_PHASE2_PATH, index=False)
    print(f"[stage6] wrote {cfg.BRAND_TRUST_PHASE2_PATH} ({len(out):,} rows x {len(out.columns)} cols)", flush=True)

    # ---------------- Formula parameters artifact ----------------
    params = {
        "model_version": cfg.MODEL_VERSION,
        "source_order": SOURCE_NAMES,
        "z": [float(v) for v in z],
        "reliability_smoothing_k": cfg.RELIABILITY_SMOOTHING_K,
        "weights_formula": "w_i = C_i * exp(z_i) / sum_j C_j * exp(z_j)",
        "trust_formula": "trust = 1 - sum_i w_i * risk_i ; risks=[review_risk, 1-sentiment_positivity, behavior_risk, 1-reputation_positivity]",
        "trust_scale": "0-1 (equivalent to plan T_b/100)",
        "confidence_formula": "mean(C_review, C_sentiment, C_behavior, C_reputation)",
        "evidence_coverage_formula": "available_sources / 4",
        "thresholds": {
            "trust_high_risk_le": low_thr,
            "trust_low_risk_gt": high_thr,
        },
        "risk_penalties": cfg.RISK_PENALTIES,
        "fallback": {
            "trust_score": FALLBACK_TRUST,
            "suspiciousness_score": FALLBACK_SUSP,
            "risk_level": FALLBACK_RISK,
            "trust_category": FALLBACK_CATEGORY,
            "penalty_multiplier": FALLBACK_PENALTY,
        },
        "signal_definitions": {
            "review_risk": "Stage 5 brand_review_evidence.review_risk_weighted; fallback to review_risk_avg when weighted is NaN due to zero confidence",
            "sentiment_positivity": "clip((avg_sentiment + 1)/2, 0, 1); sentiment_risk = 1 - positivity",
            "behavior_risk": "Phase I final_brand_trust_dataset.suspiciousness_score",
            "reputation_positivity": "clip((rating_mean - 1)/4, 0, 1); reputation_risk = 1 - positivity",
            "N_behavior": "Phase I brand_features.total_events; Q_behavior=1.0 for scored Phase I rows",
            "N_review": "n_reviews; Q_review=evidence_quality_q",
            "N_sentiment": "n_reviews * sentiment label coverage; Q_sentiment=label coverage",
            "N_reputation": "n_reviews; Q_reputation=1.0 when rating_mean present",
        },
    }
    cfg.FORMULA_FUSION_CONFIG_PATH.write_text(json.dumps(params, indent=2), encoding="utf-8")

    # ---------------- Experiment 2 (Stage 6 partial) ----------------
    # Evaluation subset: brands with BOTH Phase I behavioral record and matched
    # Stage-5 review evidence (n=66). Proxy target: Phase I elevated behavioral
    # risk (Phase I risk_level in {Medium, High}, i.e. trust <= 0.67). This is an
    # agreement benchmark, not independent ground truth.
    ev_mask = df["has_phase1"].to_numpy(dtype=bool) & has_reviews
    eval_df = df.loc[ev_mask].copy()
    eval_out = out.loc[ev_mask].copy()
    y_elev = (eval_df["phase1_risk_level"].astype(str) != "Low").astype(int).to_numpy()
    risk_thr = 1.0 - high_thr  # 0.33 risk threshold corresponds to trust < 0.67
    eval_notes = (
        f"n={len(eval_df)} brands with both Phase I behavior and matched review evidence; "
        f"proxy target=Phase I elevated behavioral risk (trust<=0.67), {int(y_elev.sum())} positive; "
        f"threshold risk>={risk_thr:.2f}; ceiling: behavior-derived target is not independent ground truth."
    )

    variant_specs = [
        (
            "Rating_Only_BrandScore",
            1.0 - eval_out["reputation_risk"].to_numpy(dtype=float),
            "rating_mean normalized reputation risk (single source; evidence coverage=0.25; not confidence-aware)",
        ),
        (
            "Sentiment_Only_BrandScore",
            eval_out["sentiment_risk"].to_numpy(dtype=float),
            "avg_sentiment normalized sentiment risk (single source; evidence coverage=0.25; not confidence-aware)",
        ),
        (
            "Phase1_Behavioural_Trust",
            eval_out["behavior_risk"].to_numpy(dtype=float),
            "Phase I suspiciousness_score risk (behavioral only; evidence coverage=0.25)",
        ),
        (
            "Formula_ConfidenceAware_Fusion_v1",
            1.0 - eval_out["trust_score"].to_numpy(dtype=float),
            "Reliability-weighted formula fusion of review/sentiment/behavior/reputation risks; confidence=mean(C); z=[0,0,0,0]",
        ),
    ]
    eval_rows = []
    for model_name, risk_score, desc in variant_specs:
        metrics = compute_brand_metrics(y_elev, risk_score, threshold=risk_thr)
        trust_variant = 1.0 - risk_score
        rho_phase1 = spearman_corr(
            trust_variant, eval_df["phase1_trust_score"].astype(float).to_numpy()
        )
        if model_name == "Formula_ConfidenceAware_Fusion_v1":
            mean_conf = float(eval_out["confidence"].mean())
            mean_cov = float(eval_out["evidence_coverage"].mean())
        else:
            mean_conf = None
            mean_cov = 0.25
        notes = (
            f"{desc}. {eval_notes} Spearman(trust, Phase I trust)={rho_phase1:.4f}; "
            f"mean evidence_coverage={mean_cov:.3f}"
            + (f"; mean confidence={mean_conf:.3f}" if mean_conf is not None else "; confidence=n/a (single-source baseline)")
            + f"; trust mean/median={trust_variant.mean():.3f}/{np.median(trust_variant):.3f}"
        )
        row = {
            "experiment": "Experiment2_BrandTrust",
            "stage": "Stage6_FormulaFusion",
            "model": model_name,
            "dataset": "Phase1_Overlap_BrandTrust_66",
            "split": "66 brands with Phase I behavioral record + matched Stage-5 review evidence; target=Phase I elevated behavioral risk (trust<=0.67)",
            **metrics,
            "notes": notes,
        }
        eval_rows.append({**{k: metrics[k] for k in ("accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc", "ece", "brier")}, "model": model_name, "spearman_vs_phase1_trust": round(rho_phase1, 4), "mean_evidence_coverage": round(mean_cov, 4), "mean_confidence": None if mean_conf is None else round(mean_conf, 4), "mean_trust": round(float(trust_variant.mean()), 4), "median_trust": round(float(np.median(trust_variant)), 4)})
        append_experiment_log(row)
    pd.DataFrame(eval_rows).to_csv(cfg.REPORTS_DIR / "stage6_experiment2_rows.csv", index=False)
    print("[stage6] logged 4 Experiment 2 (Stage 6) rows to experiment_log.csv", flush=True)

    # ---------------- Validation & gate checks ----------------
    checks = {}
    checks["schema_exact"] = bool(list(out.columns) == cfg.BRAND_TRUST_PHASE2_COLUMNS)
    checks["row_count"] = int(len(out))
    checks["unique_brands"] = bool(out["brand"].nunique() == len(out))
    checks["phase1_brands_covered"] = int(df["has_phase1"].sum())
    checks["matched_review_brands_covered"] = int(matched.sum())
    checks["all_phase1_brands_present"] = bool(
        out["brand"].isin(df.loc[df["has_phase1"], "brand"]).sum() == checks["phase1_brands_covered"] == 765
    )
    status_counts = out["scoring_status"].value_counts().to_dict()
    checks["scoring_status_counts"] = {str(k): int(v) for k, v in status_counts.items()}
    checks["phase2_scored_count"] = int((out["scoring_status"] == "phase2_scored").sum())
    checks["fallback_count"] = int((out["scoring_status"] == "fallback").sum())
    checks["scored_equals_expected_union"] = bool(
        checks["phase2_scored_count"]
        == int((rel["has_behavior_source"] | rel["has_review_source"]).sum())
    )

    scored_out = out[out["scoring_status"] == "phase2_scored"]
    fallback_out = out[out["scoring_status"] == "fallback"]
    checks["trust_in_0_1"] = bool(
        out["trust_score"].between(0, 1).all() and np.isfinite(out["trust_score"]).all()
    )
    checks["confidence_in_0_1"] = bool(
        out["confidence"].between(0, 1).all() and np.isfinite(out["confidence"]).all()
    )
    checks["no_missing_core_fields"] = bool(
        out[["brand", "trust_score", "confidence", "risk_level", "penalty_multiplier",
             "suspiciousness_score", "trust_category", "scoring_status", "evidence_coverage",
             "explanation", "component_json"]].notna().all().all()
    )
    checks["trust_confidence_distinct"] = bool(
        float(np.std(out["confidence"])) > 0
        and abs(float(np.corrcoef(out["trust_score"], out["confidence"])[0, 1])) < 0.999
    )
    checks["trust_confidence_corr"] = round(
        float(np.corrcoef(out["trust_score"], out["confidence"])[0, 1]), 4
    )
    checks["risk_level_counts"] = out["risk_level"].value_counts().to_dict()
    checks["trust_category_counts"] = out["trust_category"].value_counts().to_dict()
    checks["penalty_matches_risk_level"] = bool(
        all(abs(p - float(cfg.RISK_PENALTIES.get(r, 0.75))) < 1e-9
            for p, r in zip(out["penalty_multiplier"], out["risk_level"]))
    )
    checks["risk_thresholds_consistent"] = bool(
        ((scored_out["trust_score"] > high_thr) == (scored_out["risk_level"] == "Low")).all()
        and ((scored_out["trust_score"] <= low_thr) == (scored_out["risk_level"] == "High")).all()
    )
    checks["suspiciousness_equals_1_minus_trust"] = bool(
        (np.abs(out["suspiciousness_score"] - (1.0 - out["trust_score"])) < 1e-6).all()
    )
    checks["component_json_parses"] = bool(
        all(isinstance(json.loads(s), dict) for s in out["component_json"])
    )

    # Group-level confidence / trust summary
    group_summary = {}
    for g, idx in pd.Series(group).groupby(group).groups.items():
        idx = np.array(list(idx))
        sub = out.iloc[idx]
        group_summary[str(g)] = {
            "n_brands": int(len(sub)),
            "trust": _dist(sub["trust_score"]),
            "confidence": _dist(sub["confidence"]),
            "evidence_coverage": _dist(sub["evidence_coverage"]),
            "mean_review_risk": _r(np.nanmean(out["review_risk"].to_numpy(dtype=float)[idx])) if np.isfinite(out["review_risk"].to_numpy(dtype=float)[idx]).any() else None,
            "mean_sentiment_risk": _r(np.nanmean(out["sentiment_risk"].to_numpy(dtype=float)[idx])) if np.isfinite(out["sentiment_risk"].to_numpy(dtype=float)[idx]).any() else None,
            "mean_behavior_risk": _r(np.nanmean(out["behavior_risk"].to_numpy(dtype=float)[idx])) if np.isfinite(out["behavior_risk"].to_numpy(dtype=float)[idx]).any() else None,
            "mean_reputation_risk": _r(np.nanmean(out["reputation_risk"].to_numpy(dtype=float)[idx])) if np.isfinite(out["reputation_risk"].to_numpy(dtype=float)[idx]).any() else None,
            "risk_level_counts": sub["risk_level"].value_counts().to_dict(),
            "low_confidence_pct": round(float((sub["confidence"] < cfg.MIN_CONFIDENCE_THRESHOLD).mean() * 100), 2),
        }
    conf_full = float(group_summary["behavior_and_review"]["confidence"]["mean"])
    conf_behavior = float(group_summary["behavior_only"]["confidence"]["mean"])
    conf_review = float(group_summary["review_only"]["confidence"]["mean"])
    conf_fallback = float(group_summary["fallback"]["confidence"]["mean"])
    checks["confidence_full_evidence"] = round(conf_full, 4)
    checks["confidence_behavior_only"] = round(conf_behavior, 4)
    checks["confidence_review_only"] = round(conf_review, 4)
    checks["confidence_fallback"] = round(conf_fallback, 4)
    checks["confidence_drops_for_low_evidence"] = bool(
        conf_full > conf_behavior > conf_fallback
        and conf_full > conf_review > conf_fallback
        and conf_fallback == 0.0
    )
    checks["fallback_preserved"] = bool(
        len(fallback_out) > 0
        and (fallback_out["trust_score"] == FALLBACK_TRUST).all()
        and (fallback_out["suspiciousness_score"] == FALLBACK_SUSP).all()
        and (fallback_out["risk_level"] == FALLBACK_RISK).all()
        and (fallback_out["penalty_multiplier"] == FALLBACK_PENALTY).all()
        and (fallback_out["trust_category"] == FALLBACK_CATEGORY).all()
        and (fallback_out["confidence"] == 0.0).all()
        and (fallback_out["evidence_coverage"] == 0.0).all()
    )
    checks["fallback_core_signals_nan"] = bool(
        fallback_out[["review_risk", "sentiment_risk", "behavior_risk", "reputation_risk"]].isna().all().all()
    )
    # Behavior-only scored brands (no matched review evidence) keep Phase I trust exactly.
    beh_only_mask = (group == "behavior_only")
    if beh_only_mask.any():
        diff = np.abs(
            out.loc[beh_only_mask, "trust_score"].to_numpy(dtype=float)
            - pd.to_numeric(df.loc[beh_only_mask, "phase1_trust_score"], errors="coerce").to_numpy(dtype=float)
        )
        checks["behavior_only_trust_matches_phase1_max_abs_diff"] = round(float(np.nanmax(diff)), 6)
        checks["behavior_only_trust_preserved"] = bool(np.nanmax(diff) <= 1e-4)
    else:
        checks["behavior_only_trust_preserved"] = True

    hard_keys = [
        "schema_exact", "unique_brands", "all_phase1_brands_present", "scored_equals_expected_union",
        "trust_in_0_1", "confidence_in_0_1", "no_missing_core_fields", "trust_confidence_distinct",
        "penalty_matches_risk_level", "risk_thresholds_consistent",
        "suspiciousness_equals_1_minus_trust", "component_json_parses",
        "confidence_drops_for_low_evidence", "fallback_preserved", "fallback_core_signals_nan",
        "behavior_only_trust_preserved",
    ]
    failed = [k for k in hard_keys if not checks.get(k, False)]
    checks["gate_pass"] = len(failed) == 0
    checks["failed_checks"] = failed
    print(f"[stage6] gate_pass={checks['gate_pass']} failed={failed}", flush=True)

    # ---------------- Reports ----------------
    summary = {
        "output_path": str(cfg.BRAND_TRUST_PHASE2_PATH),
        "model_version": cfg.MODEL_VERSION,
        "rows": int(len(out)),
        "scoring_status_counts": checks["scoring_status_counts"],
        "risk_level_counts": checks["risk_level_counts"],
        "scored_risk_level_counts": scored_out["risk_level"].value_counts().to_dict(),
        "fallback_risk_level_counts": fallback_out["risk_level"].value_counts().to_dict(),
        "trust_distribution_all": _dist(out["trust_score"]),
        "trust_distribution_scored": _dist(scored_out["trust_score"]),
        "confidence_distribution_all": _dist(out["confidence"]),
        "confidence_distribution_scored": _dist(scored_out["confidence"]),
        "evidence_coverage_distribution_scored": _dist(scored_out["evidence_coverage"]),
        "group_summary": group_summary,
        "signal_distributions_scored": {
            "review_risk": _dist(scored_out["review_risk"]),
            "sentiment_risk": _dist(scored_out["sentiment_risk"]),
            "behavior_risk": _dist(scored_out["behavior_risk"]),
            "reputation_risk": _dist(scored_out["reputation_risk"]),
        },
        "experiment2_stage6_rows": eval_rows,
        "experiment2_protocol": {
            "eval_subset": "66 brands with both Phase I behavioral record and matched Stage-5 review evidence",
            "target": "Phase I elevated behavioral risk (Phase I risk_level Medium/High = trust <= 0.67), 6 positives",
            "threshold": risk_thr,
            "caveat": "No independent Phase II brand-trust ground truth exists. This is agreement with Phase I behavioral risk; behavioral/formula variants include Phase I signal, so it is not an independent validation.",
        },
        "formula_params_path": str(cfg.FORMULA_FUSION_CONFIG_PATH),
        "validation": checks,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (cfg.REPORTS_DIR / "stage6_formula_fusion_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    n_matching = int((df["match_method"] != "not_in_matching").sum())
    n_phase1 = int(df["has_phase1"].sum())
    n_phase1_not_matching = n_phase1 - int((df["has_phase1"] & (df["match_method"] != "not_in_matching")).sum())
    lines = [
        "# Stage 6 - Model 1: Confidence-Aware Brand Trust Fusion (Formula v1)",
        "",
        f"- Output: `{cfg.BRAND_TRUST_PHASE2_PATH}`",
        f"- Rows: **{len(out):,}** brands (union of {n_matching:,} `brand_matching.csv` brands and {n_phase1:,} Phase I trust brands; {n_phase1_not_matching} Phase I brands are not in Brand Matching)",
        f"- Schema: frozen 16-column `BRAND_TRUST_PHASE2_COLUMNS` (exact order)",
        f"- `phase2_scored`: **{checks['phase2_scored_count']:,}**; `fallback`: **{checks['fallback_count']:,}**",
        f"- Risk levels (all rows): {checks['risk_level_counts']}; phase2_scored only: {summary['scored_risk_level_counts']}; fallback rows: {summary['fallback_risk_level_counts']}",
        f"- Trust categories: {checks['trust_category_counts']}",
        f"- Model parameters: `{cfg.FORMULA_FUSION_CONFIG_PATH}`",
        "",
        "## Formula",
        "",
        "- Signals (risk-oriented, 0-1, higher = riskier): `R = review_risk`, `1-S = 1 - (avg_sentiment+1)/2`, `B = Phase I suspiciousness_score`, `1-P = 1 - (rating_mean-1)/4`.",
        f"- Weight: `w_i = C_i * exp(z_i) / sum_j C_j * exp(z_j)` with `z = {cfg.SOURCE_IMPORTANCE_Z}` (source order: {', '.join(SOURCE_NAMES)}).",
        "- Trust: `trust = 1 - sum_i w_i * risk_i` stored on 0-1 (equivalent to plan's `T/100`).",
        "- Reliability: `C_m = N_m/(N_m+k_m) * Q_m` with `k = " + json.dumps(cfg.RELIABILITY_SMOOTHING_K) + "`; `N_review=n_reviews, Q_review=evidence_quality_q`; `N_sentiment=n_reviews*label_coverage, Q_sentiment=label_coverage`; `N_behavior=Phase I total_events, Q_behavior=1`; `N_reputation=n_reviews, Q_reputation=1`.",
        "- Confidence: equal-source mean `mean(C_review, C_sentiment, C_behavior, C_reputation)` (distinct from trust; drops when sources are missing or sparse).",
        "- Evidence coverage: fraction of the 4 sources available.",
        f"- Risk thresholds: trust > {high_thr} -> Low risk / High Trust (penalty {cfg.RISK_PENALTIES['Low']}); trust <= {low_thr} -> High risk / Low Trust (penalty {cfg.RISK_PENALTIES['High']}); otherwise Medium risk / Medium Trust (penalty {cfg.RISK_PENALTIES['Medium']}).",
        f"- Fallback (no behavioral record AND no matched review evidence): trust={FALLBACK_TRUST}, suspiciousness={FALLBACK_SUSP}, risk={FALLBACK_RISK}, penalty={FALLBACK_PENALTY}, category={FALLBACK_CATEGORY!r}, confidence=0, signals=NaN.",
        "",
        "## Evidence groups (confidence-awareness gate)",
        "",
        "| Group | Brands | Mean trust | Mean confidence | Mean coverage | Low-confidence % | Risk levels |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for g in ["behavior_and_review", "behavior_only", "review_only", "fallback"]:
        if g not in group_summary:
            continue
        gs = group_summary[g]
        lines.append(
            f"| {g} | {gs['n_brands']:,} | {gs['trust']['mean']} | {gs['confidence']['mean']} | "
            f"{gs['evidence_coverage']['mean']} | {gs['low_confidence_pct']} | {gs['risk_level_counts']} |"
        )
    lines += [
        "",
        f"- Confidence ordering full-evidence ({conf_full}) > behavior-only ({conf_behavior}) > fallback ({conf_fallback}); full > review-only ({conf_review}); **{'PASS' if checks['confidence_drops_for_low_evidence'] else 'FAIL'}**.",
        f"- Behavior-only scored brands keep Phase I trust exactly (max abs diff {checks.get('behavior_only_trust_matches_phase1_max_abs_diff')}).",
        f"- Trust vs confidence correlation across all rows: {checks['trust_confidence_corr']} (distinct columns).",
        "",
        "## Trust distributions (phase2_scored)",
        "",
        "| Distribution | Mean | Median | q10 | q90 | Min | Max |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| trust_score | {summary['trust_distribution_scored']['mean']} | {summary['trust_distribution_scored']['median']} | {summary['trust_distribution_scored']['q10']} | {summary['trust_distribution_scored']['q90']} | {summary['trust_distribution_scored']['min']} | {summary['trust_distribution_scored']['max']} |",
        f"| confidence | {summary['confidence_distribution_scored']['mean']} | {summary['confidence_distribution_scored']['median']} | {summary['confidence_distribution_scored']['q10']} | {summary['confidence_distribution_scored']['q90']} | {summary['confidence_distribution_scored']['min']} | {summary['confidence_distribution_scored']['max']} |",
        f"| evidence_coverage | {summary['evidence_coverage_distribution_scored']['mean']} | {summary['evidence_coverage_distribution_scored']['median']} | {summary['evidence_coverage_distribution_scored']['q10']} | {summary['evidence_coverage_distribution_scored']['q90']} | {summary['evidence_coverage_distribution_scored']['min']} | {summary['evidence_coverage_distribution_scored']['max']} |",
        "",
        "## Experiment 2 (Stage 6 rows)",
        "",
        "Evaluation subset: 66 brands with both Phase I behavioral record and matched review evidence. Proxy target: Phase I elevated behavioral risk (trust <= 0.67; 6 positives). Threshold: risk >= 0.33.",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier | Spearman vs Phase I trust | Mean coverage | Mean confidence |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in eval_rows:
        mc = "n/a" if r["mean_confidence"] is None else r["mean_confidence"]
        lines.append(
            f"| {r['model']} | {r['accuracy']} | {r['precision']} | {r['recall']} | {r['f1']} | "
            f"{r['pr_auc']} | {r['roc_auc']} | {r['ece']} | {r['brier']} | "
            f"{r['spearman_vs_phase1_trust']} | {r['mean_evidence_coverage']} | {mc} |"
        )
    lines += [
        "",
        "Notes: no independent brand-trust ground truth exists; this is an agreement benchmark with Phase I behavioral risk, not independent validation (behavior/formula variants include the Phase I signal). Calibration of risk scores is measured against the binary elevated-risk proxy.",
        "",
        "## Gate verification",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    for k, v in checks.items():
        if k in ("risk_level_counts", "trust_category_counts", "scoring_status_counts"):
            continue
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "**Gate summary:** trust and confidence are separate columns with distinct distributions; confidence drops monotonically with missing evidence; fallback brands preserved with standard safety values; Phase I-only (behavior-only) brands retain their Phase I trust with low confidence. "
        f"Overall: **{'PASS' if checks['gate_pass'] else 'FAIL'}**.",
        "",
        f"Elapsed: {time.time()-t0:.1f}s",
    ]
    (cfg.REPORTS_DIR / "stage6_formula_fusion_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[stage6] wrote reports; done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
