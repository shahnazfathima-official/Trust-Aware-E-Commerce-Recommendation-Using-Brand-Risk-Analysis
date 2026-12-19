# ============================================================
# brand-trust-fusion/src/fusion_lgbm.py
# Stage 7 - Learned brand-trust fusion (LightGBM + isotonic calibration)
#
# Target (weakly supervised, documented limitation):
#   Phase I elevated behavioral risk band, i.e. Phase I risk_level in
#   {Medium, High} (trust_score <= 0.67). This is an agreement proxy,
#   not independent ground truth. Phase I suspiciousness is also a
#   model feature (as required by the Stage 7 feature specification),
#   so learned-vs-formula gains are not independent validation.
#
# Validation:
#   Stratified 5-fold OOF predictions (each fold is calibrated internally
#   with CalibratedClassifierCV/isotonic), so reported OOF metrics are not
#   in-sample for the evaluated brands.
# ============================================================

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from eval_metrics import compute_brand_metrics, spearman_corr  # noqa: E402

STAGE6_PATH = cfg.BRAND_TRUST_PHASE2_PATH
OOF_PATH = cfg.PROCESSED_DATA_DIR / "stage7_learned_oof.csv"
SCORED_PRED_PATH = cfg.PROCESSED_DATA_DIR / "stage7_learned_scored.csv"

FEATURE_COLUMNS = [
    "review_risk",
    "sentiment_risk",
    "behavior_risk",
    "reputation_risk",
    "confidence",
    "evidence_coverage",
    "match_confidence",
    "C_review",
    "C_sentiment",
    "C_behavior",
    "C_reputation",
    "N_review_log",
    "N_sentiment_log",
    "N_behavior_log",
    "N_reputation_log",
    "n_reviews_log",
    "n_with_image_log",
    "evidence_quality_q",
    "data_completeness",
    "pct_high_risk_reviews",
    "has_review",
    "has_sentiment",
    "has_behavior",
    "has_reputation",
]


def _safe_float(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f if np.isfinite(f) else np.nan


def _parse_component(js: str) -> dict:
    try:
        d = json.loads(js)
    except Exception:
        return {}
    rel = d.get("reliability") or {}
    counts = d.get("counts") or {}
    rev = d.get("review_evidence") or {}
    avail = d.get("available") or {}
    return {
        "C_review": _safe_float(rel.get("C_review")),
        "C_sentiment": _safe_float(rel.get("C_sentiment")),
        "C_behavior": _safe_float(rel.get("C_behavior")),
        "C_reputation": _safe_float(rel.get("C_reputation")),
        "N_review": _safe_float(rel.get("N_review")),
        "N_sentiment": _safe_float(rel.get("N_sentiment")),
        "N_behavior": _safe_float(rel.get("N_behavior")),
        "N_reputation": _safe_float(rel.get("N_reputation")),
        "n_reviews": _safe_float(counts.get("n_reviews")),
        "n_with_image": _safe_float(counts.get("n_with_image")),
        "evidence_quality_q": _safe_float(rev.get("evidence_quality_q")),
        "data_completeness": _safe_float(rev.get("data_completeness")),
        "pct_high_risk_reviews": _safe_float(rev.get("pct_high_risk_reviews")),
        "has_review": float(bool(avail.get("review", False))),
        "has_sentiment": float(bool(avail.get("sentiment", False))),
        "has_behavior": float(bool(avail.get("behavior", False))),
        "has_reputation": float(bool(avail.get("reputation", False))),
    }


def build_stage7_frame() -> pd.DataFrame:
    base = pd.read_csv(STAGE6_PATH)
    base["brand"] = base["brand"].astype(str).str.strip().str.lower()
    parsed = pd.DataFrame([_parse_component(x) for x in base["component_json"]], index=base.index)
    df = pd.concat([base, parsed], axis=1)

    trust = pd.read_csv(cfg.PHASE1_TRUST_DATASET_PATH)
    trust["brand_l"] = trust["brand"].astype(str).str.strip().str.lower()
    trust = trust.drop_duplicates("brand_l").set_index("brand_l")
    df["has_phase1"] = df["brand"].isin(trust.index)
    df["phase1_risk_level"] = df["brand"].map(trust["risk_level"])
    df["phase1_trust_score"] = pd.to_numeric(df["brand"].map(trust["trust_score"]), errors="coerce")
    df["phase1_suspiciousness"] = pd.to_numeric(
        df["brand"].map(trust["suspiciousness_score"]), errors="coerce"
    )

    for c in [
        "review_risk", "sentiment_risk", "behavior_risk", "reputation_risk",
        "confidence", "evidence_coverage", "match_confidence",
    ]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["N_review_log"] = np.log1p(df["N_review"].clip(lower=0))
    df["N_sentiment_log"] = np.log1p(df["N_sentiment"].clip(lower=0))
    df["N_behavior_log"] = np.log1p(df["N_behavior"].clip(lower=0))
    df["N_reputation_log"] = np.log1p(df["N_reputation"].clip(lower=0))
    df["n_reviews_log"] = np.log1p(df["n_reviews"].clip(lower=0))
    df["n_with_image_log"] = np.log1p(df["n_with_image"].clip(lower=0))

    # Target: Phase I elevated behavioral risk (Medium/High)
    df["y_elevated"] = np.where(
        df["has_phase1"],
        (df["phase1_risk_level"].astype(str) != "Low").astype(int),
        np.nan,
    )
    # Evidence group for reporting
    df["group"] = np.where(
        ~df["has_phase1"] & (df["has_review"] > 0), "review_only",
        np.where(df["has_phase1"] & (df["has_review"] > 0), "behavior_and_review",
                 np.where(df["has_phase1"], "behavior_only", "fallback"))
    )
    return df


def _make_classifier(scale_pos_weight: float) -> CalibratedClassifierCV:
    params = dict(cfg.LGBM_PARAMS)
    params.update(
        objective="binary",
        verbosity=-1,
        n_jobs=4,
        scale_pos_weight=float(scale_pos_weight),
    )
    return CalibratedClassifierCV(
        estimator=LGBMClassifier(**params),
        method="isotonic",
        cv=5,
    )


def main() -> None:
    t0 = time.time()
    print("[stage7] loading Stage 6 output and building learned-fusion features ...", flush=True)
    df = build_stage7_frame()
    train = df[df["has_phase1"]].copy().reset_index(drop=True)
    X = train[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = train["y_elevated"].to_numpy(dtype=int)
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)
    print(
        f"[stage7] training rows={len(train):,} (elevated risk {n_pos}, low {n_neg}); "
        f"features={len(FEATURE_COLUMNS)}; scale_pos_weight={scale_pos_weight:.2f}",
        flush=True,
    )

    # Stratified OOF with internal isotonic calibration in every fold.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.RANDOM_STATE)
    oof = np.full(len(train), np.nan, dtype=float)
    fold_rows = []
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        clf = _make_classifier(scale_pos_weight)
        clf.fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
        m = compute_brand_metrics(y[va], oof[va], threshold=0.33)
        fold_rows.append({"fold": fold, "n_val": int(len(va)), "n_pos": int(y[va].sum()), **m})
        print(
            f"[stage7] fold {fold}: n={len(va)} pos={int(y[va].sum())} "
            f"PR-AUC={m['pr_auc']} ROC-AUC={m['roc_auc']} F1={m['f1']} ECE={m['ece']}",
            flush=True,
        )
    if not np.isfinite(oof).all():
        raise RuntimeError("OOF predictions contain NaN")

    oof_metrics = compute_brand_metrics(y, oof, threshold=0.33)
    oof_rho = spearman_corr(oof, train["phase1_suspiciousness"].to_numpy(dtype=float))
    print(f"[stage7] OOF all-765 metrics: {oof_metrics}; Spearman vs Phase I suspiciousness={oof_rho:.4f}")

    # Use the same 6-decimal rounding as the OOF artifact so report values match ablation.py.
    oof_r = np.round(oof, 6)
    formula_risk_all = 1.0 - train["trust_score"].to_numpy(dtype=float)
    cmp_rho_all = spearman_corr(oof_r, formula_risk_all)
    cmp_spearman_overlap_subset = {
        "all_765": round(float(cmp_rho_all), 4),
    }
    overlap_mask = (train["group"] == "behavior_and_review").to_numpy()
    overlap_learned_metrics = compute_brand_metrics(
        y[overlap_mask], oof_r[overlap_mask], threshold=0.33
    )
    overlap_formula_metrics = compute_brand_metrics(
        y[overlap_mask], formula_risk_all[overlap_mask], threshold=0.33
    )
    overlap_rho = spearman_corr(oof_r[overlap_mask], formula_risk_all[overlap_mask])
    cmp_spearman_overlap_subset["behavior_and_review_66"] = round(float(overlap_rho), 4)
    degenerate_share = float(np.mean((oof_r <= 1e-6) | (oof_r >= 1 - 1e-6)))
    print(
        f"[stage7] learned-vs-formula Spearman all-765={cmp_rho_all:.4f}, "
        f"overlap-66={overlap_rho:.4f}; OOF degenerate (<=1e-6 or >=1-1e-6) share={degenerate_share:.3f}",
        flush=True,
    )

    # Final calibrated model on all 765 Phase I brands.
    final_model = _make_classifier(scale_pos_weight)
    final_model.fit(X, y)
    # Feature importance: mean gain importance across the internal CV estimators.
    importances = np.mean(
        [c.estimator.feature_importances_ for c in final_model.calibrated_classifiers_],
        axis=0,
    )
    feat_imp = sorted(
        (
            {"feature": f, "gain_importance": float(round(v, 4))}
            for f, v in zip(FEATURE_COLUMNS, importances)
        ),
        key=lambda d: d["gain_importance"],
        reverse=True,
    )
    bundle = {
        "model": final_model,
        "feature_names": FEATURE_COLUMNS,
        "feature_importance": feat_imp,
        "target": "Phase I elevated behavioral risk (risk_level Medium/High; trust<=0.67)",
        "target_type": "weakly supervised agreement proxy (not independent ground truth)",
        "train_rows": int(len(train)),
        "train_positives": int(n_pos),
        "scale_pos_weight": float(scale_pos_weight),
        "calibration": "isotonic embedded in CalibratedClassifierCV(cv=5)",
        "oof_metrics": oof_metrics,
        "oof_spearman_vs_phase1_suspiciousness": round(float(oof_rho), 4),
        "learned_vs_formula_spearman": cmp_spearman_overlap_subset,
        "oof_degenerate_prediction_share": round(degenerate_share, 4),
        "overlap_66_learned_metrics": overlap_learned_metrics,
        "overlap_66_formula_metrics": overlap_formula_metrics,
        "model_version": cfg.MODEL_VERSION,
        "notes": (
            "Phase I suspiciousness is included as a required feature and the weak target is its "
            "thresholded risk band (Medium/High), so near-perfect OOF agreement is expected by "
            "construction and is NOT independent validation. Use for ablation/agreement comparison "
            "only; formula fusion remains the explainable, non-circular deployment candidate."
        ),
    }
    joblib.dump(bundle, cfg.LGBM_FUSION_MODEL_PATH)
    print(f"[stage7] saved {cfg.LGBM_FUSION_MODEL_PATH}", flush=True)

    # OOF artifact for ablation
    oof_out = train[
        [
            "brand", "group", "phase1_risk_level", "phase1_trust_score", "phase1_suspiciousness",
            "y_elevated", "review_risk", "sentiment_risk", "behavior_risk", "reputation_risk",
            "confidence", "evidence_coverage", "C_review", "C_sentiment", "C_behavior",
            "C_reputation", "match_confidence",
        ]
    ].copy()
    oof_out["learned_risk_oof"] = np.round(oof, 6)
    oof_out["formula_risk"] = np.round(1.0 - train["trust_score"].to_numpy(dtype=float), 6)
    oof_out.to_csv(OOF_PATH, index=False)

    # Final learned scores for all scored brands (not used to overwrite the frozen
    # formula table unless the learned approach is selected by ablation.py).
    scored = df[df["scoring_status"] == "phase2_scored"].copy()
    Xs = scored[FEATURE_COLUMNS].to_numpy(dtype=float)
    learned_risk = final_model.predict_proba(Xs)[:, 1]
    scored_out = scored[
        ["brand", "group", "confidence", "evidence_coverage", "match_confidence"]
    ].copy()
    scored_out["learned_risk"] = np.round(learned_risk, 6)
    scored_out["formula_risk"] = np.round(1.0 - scored["trust_score"].to_numpy(dtype=float), 6)
    scored_out.to_csv(SCORED_PRED_PATH, index=False)

    report = {
        "model_path": str(cfg.LGBM_FUSION_MODEL_PATH),
        "target": bundle["target"],
        "target_type": bundle["target_type"],
        "train_rows": int(len(train)),
        "train_positives": int(n_pos),
        "feature_columns": FEATURE_COLUMNS,
        "folds": fold_rows,
        "oof_metrics": oof_metrics,
        "oof_spearman_vs_phase1_suspiciousness": round(float(oof_rho), 4),
        "learned_vs_formula_spearman": cmp_spearman_overlap_subset,
        "oof_degenerate_prediction_share": round(degenerate_share, 4),
        "overlap_66_learned_metrics": overlap_learned_metrics,
        "overlap_66_formula_metrics": overlap_formula_metrics,
        "feature_importance": feat_imp[:12],
        "calibration": bundle["calibration"],
        "oof_path": str(OOF_PATH),
        "scored_predictions_path": str(SCORED_PRED_PATH),
        "caveat": bundle["notes"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    (cfg.REPORTS_DIR / "stage7_learned_fusion_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    lines = [
        "# Stage 7 - Learned Brand-Trust Fusion (LightGBM + Isotonic)",
        "",
        f"- Model: `{cfg.LGBM_FUSION_MODEL_PATH}`",
        f"- Training rows: **{len(train):,}** Phase I brands ({n_pos} elevated-risk positives, {n_neg} low-risk)",
        f"- Features: {len(FEATURE_COLUMNS)} (review/sentiment/behavior/reputation risks, reliabilities, coverage/confidence, counts, match confidence)",
        f"- Calibration: {bundle['calibration']}",
        f"- Scale pos weight: {scale_pos_weight:.2f}",
        "",
        "## Target (weakly supervised, documented limitation)",
        f"- {bundle['target']}",
        "- This is an **agreement proxy**, not independent brand-trust ground truth. Phase I suspiciousness is both a required feature and the source of the target (risk_level is the 0.33/0.67 threshold on suspiciousness/trust), so the near-perfect OOF agreement is **expected by construction** and is not independent validation.",
        f"- OOF prediction degeneracy: {degenerate_share*100:.1f}% of OOF risk scores are <=1e-6 or >=1-1e-6 (isotonic calibration collapses the scale on this near-separable weak label), unlike the graded formula risk.",
        "",
        "## OOF performance (all 765 Phase I brands)",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for k, v in oof_metrics.items():
        lines.append(f"| {k} | {v} |")
    lines += [
        f"| Spearman vs Phase I suspiciousness | {round(float(oof_rho), 4)} |",
        "",
        "## Learned vs formula comparison",
        "",
        "| Comparison | Value |",
        "|---|---:|",
        f"| Spearman(learned OOF risk, formula risk), all 765 | {cmp_spearman_overlap_subset['all_765']} |",
        f"| Spearman(learned OOF risk, formula risk), 66-brand overlap | {cmp_spearman_overlap_subset['behavior_and_review_66']} |",
        f"| OOF degenerate prediction share | {degenerate_share:.4f} |",
        "",
        "| 66-brand overlap (6 elevated-risk positives) | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| Learned LightGBM (OOF) | " + " | ".join(str(overlap_learned_metrics[k]) for k in ("accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc", "ece", "brier")) + " |",
        "| Formula fusion v1 | " + " | ".join(str(overlap_formula_metrics[k]) for k in ("accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc", "ece", "brier")) + " |",
        "",
        "## Top feature importances (mean gain across calibrated CV estimators)",
        "",
        "| Feature | Gain importance |",
        "|---|---:|",
    ]
    for fi in feat_imp[:12]:
        lines.append(f"| {fi['feature']} | {fi['gain_importance']} |")
    lines += [
        "",
        "## Fold details",
        "",
        "| Fold | n | positives | PR-AUC | ROC-AUC | F1 | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in fold_rows:
        lines.append(
            f"| {r['fold']} | {r['n_val']} | {r['n_pos']} | {r['pr_auc']} | {r['roc_auc']} | {r['f1']} | {r['ece']} |"
        )
    lines += [
        "",
        "Artifacts: `data/processed/stage7_learned_oof.csv` (OOF predictions) and "
        "`data/processed/stage7_learned_scored.csv` (final predictions for scored brands).",
        "",
        f"Elapsed: {time.time()-t0:.1f}s",
    ]
    (cfg.REPORTS_DIR / "stage7_learned_fusion_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[stage7] wrote learned-fusion reports; done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
