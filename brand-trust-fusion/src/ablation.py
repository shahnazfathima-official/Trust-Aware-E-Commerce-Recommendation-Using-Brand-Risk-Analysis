# ============================================================
# brand-trust-fusion/src/ablation.py
# Stage 7 - Brand-level ablation (Experiment 2) + model selection
#
# Produces the full Experiment 2 comparison on the 66-brand
# Phase I x Stage-5 overlap subset:
#   1. Rating-only brand score
#   2. Sentiment-only brand score
#   3. Phase I behavioural score
#   4. Review authenticity + sentiment fusion
#   5. Behaviour + review evidence fusion (review + sentiment + behavior)
#   6. Formula confidence-aware fusion (Stage 6, selected)
#   7. Learned LightGBM fusion (Stage 7, OOF predictions)
#
# Metrics: accuracy, precision, recall, F1, PR-AUC, ROC-AUC, ECE,
# Brier, Spearman vs Phase I trust, evidence coverage, confidence and
# trust distribution descriptors.
#
# Also writes:
#   - plots under reports/plots/
#   - Experiment 2 table CSV + report (MD/JSON)
#   - 7 rows appended to phase2_eval/reports/experiment_log.csv
#   - models/fusion_selection.json documenting the selected approach
#   - gate verification (stage7_gate.json)
# ============================================================

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
import fusion_lgbm as fg  # noqa: E402
from eval_metrics import (  # noqa: E402
    append_experiment_log,
    compute_brand_metrics,
    spearman_corr,
)

PLOTS_DIR = cfg.REPORTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

OOF_PATH = cfg.PROCESSED_DATA_DIR / "stage7_learned_oof.csv"
LEARNED_SCORED_PATH = cfg.PROCESSED_DATA_DIR / "stage7_learned_scored.csv"

RISK_THRESHOLD = 0.33  # risk >= 0.33 <=> trust <= 0.67 (Phase I Medium/High)
EXP2_MODEL_ORDER = [
    "Rating_Only_BrandScore",
    "Sentiment_Only_BrandScore",
    "Phase1_Behavioural_Trust",
    "Review_Sentiment_Fusion",
    "Behaviour_Review_Fusion",
    "Formula_ConfidenceAware_Fusion_v1",
    "Learned_LightGBM_Fusion_v1",
]

# Evidence source order used throughout Stage 6/7
SRC_ORDER = ["review", "sentiment", "behavior", "reputation"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _subset_fusion(
    risk_mat: np.ndarray,
    rel_mat: np.ndarray,
    avail_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reliability-weighted fusion over a subset of evidence sources.

    risk_mat / rel_mat / avail_mat: (n_brands, n_sources) aligned arrays.
    Returns (risk, confidence) where:
      risk = sum(C_i * risk_i) / sum(C_i) over available sources with C_i > 0
      confidence = mean(C_i) over the included subset of sources (all sources
                   in the matrix, missing included sources count as C=0)
    """
    risk_mat = np.asarray(risk_mat, dtype=float)
    rel_mat = np.asarray(rel_mat, dtype=float)
    avail_mat = np.asarray(avail_mat, dtype=bool)
    valid = avail_mat & np.isfinite(risk_mat) & np.isfinite(rel_mat)
    weights = np.where(valid, np.maximum(rel_mat, 0.0), 0.0)
    wsum = weights.sum(axis=1)
    wrisk = np.where(valid, risk_mat, 0.0)
    risk = np.where(wsum > 0, (weights * wrisk).sum(axis=1) / np.where(wsum > 0, wsum, 1.0), np.nan)
    confidence = np.nanmean(np.where(np.isfinite(rel_mat), np.maximum(rel_mat, 0.0), 0.0), axis=1)
    return risk, confidence


def build_base() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Stage 6 frozen table, parse component_json, join Phase I info."""
    base = pd.read_csv(cfg.BRAND_TRUST_PHASE2_PATH)
    base["brand"] = base["brand"].astype(str).str.strip().str.lower()
    parsed = pd.DataFrame(
        [fg._parse_component(x) for x in base["component_json"]], index=base.index
    )
    for c in parsed.columns:
        base[c] = parsed[c]
    group_vals = []
    for js in base["component_json"]:
        try:
            group_vals.append(json.loads(js).get("group"))
        except Exception:
            group_vals.append(None)
    base["group"] = group_vals
    # Materialise numeric risk/confidence columns used by Stage 6
    for c in [
        "trust_score",
        "confidence",
        "review_risk",
        "sentiment_risk",
        "behavior_risk",
        "reputation_risk",
        "evidence_coverage",
        "match_confidence",
    ]:
        base[c] = pd.to_numeric(base[c], errors="coerce")

    trust = pd.read_csv(cfg.PHASE1_TRUST_DATASET_PATH)
    trust["brand_l"] = trust["brand"].astype(str).str.strip().str.lower()
    trust = trust.drop_duplicates("brand_l").set_index("brand_l")
    base["has_phase1"] = base["brand"].isin(trust.index)
    base["phase1_risk_level"] = base["brand"].map(trust["risk_level"])
    base["phase1_trust_score"] = pd.to_numeric(
        base["brand"].map(trust["trust_score"]), errors="coerce"
    )
    base["phase1_suspiciousness_score"] = pd.to_numeric(
        base["brand"].map(trust["suspiciousness_score"]), errors="coerce"
    )
    return base, trust


def evaluate_variants(base: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Compute Experiment 2 table on the 66-brand overlap subset."""
    ov = base.loc[base["group"] == "behavior_and_review"].copy().reset_index(drop=True)
    if len(ov) != 66:
        raise RuntimeError(f"Expected 66 behavior_and_review brands, found {len(ov)}")
    if ov["has_phase1"].sum() != 66:
        raise RuntimeError("Overlap brands missing Phase I trust rows")

    y_elev = (ov["phase1_risk_level"].astype(str) != "Low").astype(int).to_numpy()
    n_pos = int(y_elev.sum())
    if n_pos != 6:
        raise RuntimeError(f"Expected 6 elevated-risk positives in overlap, found {n_pos}")

    # Learn OOF predictions joined by brand
    oof = pd.read_csv(OOF_PATH)
    oof["brand"] = oof["brand"].astype(str).str.strip().str.lower()
    oof_map = oof.drop_duplicates("brand").set_index("brand")["learned_risk_oof"]
    ov["learned_risk_oof"] = pd.to_numeric(ov["brand"].map(oof_map), errors="coerce")
    if ov["learned_risk_oof"].isna().any():
        missing = ov.loc[ov["learned_risk_oof"].isna(), "brand"].tolist()
        raise RuntimeError(f"Missing learned OOF predictions for overlap brands: {missing[:5]}")

    n = len(ov)
    risks = {
        "review": ov["review_risk"].to_numpy(dtype=float),
        "sentiment": ov["sentiment_risk"].to_numpy(dtype=float),
        "behavior": ov["behavior_risk"].to_numpy(dtype=float),
        "reputation": ov["reputation_risk"].to_numpy(dtype=float),
    }
    rels = {
        "review": ov["C_review"].to_numpy(dtype=float),
        "sentiment": ov["C_sentiment"].to_numpy(dtype=float),
        "behavior": ov["C_behavior"].to_numpy(dtype=float),
        "reputation": ov["C_reputation"].to_numpy(dtype=float),
    }
    avails = {
        "review": ov["has_review"].to_numpy(dtype=float) > 0.5,
        "sentiment": ov["has_sentiment"].to_numpy(dtype=float) > 0.5,
        "behavior": ov["has_behavior"].to_numpy(dtype=float) > 0.5,
        "reputation": ov["has_reputation"].to_numpy(dtype=float) > 0.5,
    }
    avail_all = np.column_stack([avails[s] for s in SRC_ORDER])

    def mat(srcs):
        return (
            np.column_stack([risks[s] for s in srcs]),
            np.column_stack([rels[s] for s in srcs]),
            np.column_stack([avails[s] for s in srcs]),
        )

    rs_risk, rs_conf = _subset_fusion(*mat(["review", "sentiment"]))
    br_risk, br_conf = _subset_fusion(*mat(["review", "sentiment", "behavior"]))

    formula_risk = 1.0 - ov["trust_score"].to_numpy(dtype=float)
    learned_risk = ov["learned_risk_oof"].to_numpy(dtype=float)

    cov_single = np.full(n, 0.25)
    cov_rs = np.column_stack([avails["review"], avails["sentiment"]]).sum(axis=1) / 4.0
    cov_br = (
        np.column_stack([avails["review"], avails["sentiment"], avails["behavior"]]).sum(axis=1)
        / 4.0
    )

    variants = [
        {
            "model": "Rating_Only_BrandScore",
            "risk": risks["reputation"],
            "confidence": None,
            "coverage": cov_single,
            "uses_behavior": False,
            "uses_review": False,
            "uses_rating": True,
            "is_confidence_aware": False,
            "desc": (
                "rating_mean normalized reputation risk (risk=reputation_risk, high risk = low "
                "rating; single source; coverage=0.25; not confidence-aware). Supersedes the Stage 6 "
                "partial row whose rating risk direction was inverted (1-reputation_risk)."
            ),
        },
        {
            "model": "Sentiment_Only_BrandScore",
            "risk": risks["sentiment"],
            "confidence": None,
            "coverage": cov_single,
            "uses_behavior": False,
            "uses_review": True,
            "uses_rating": False,
            "is_confidence_aware": False,
            "desc": (
                "avg_sentiment normalized sentiment risk (1 - positivity; single source; "
                "coverage=0.25; not confidence-aware)"
            ),
        },
        {
            "model": "Phase1_Behavioural_Trust",
            "risk": risks["behavior"],
            "confidence": None,
            "coverage": cov_single,
            "uses_behavior": True,
            "uses_review": False,
            "uses_rating": False,
            "is_confidence_aware": False,
            "desc": "Phase I suspiciousness_score risk (behavioral only; coverage=0.25; not confidence-aware)",
        },
        {
            "model": "Review_Sentiment_Fusion",
            "risk": rs_risk,
            "confidence": rs_conf,
            "coverage": cov_rs,
            "uses_behavior": False,
            "uses_review": True,
            "uses_rating": False,
            "is_confidence_aware": True,
            "desc": (
                "reliability-weighted fusion of review authenticity risk + sentiment risk only "
                "(z=0, weights proportional to C); confidence=mean(C_review,C_sentiment); "
                "coverage = available review-side sources / 4"
            ),
        },
        {
            "model": "Behaviour_Review_Fusion",
            "risk": br_risk,
            "confidence": br_conf,
            "coverage": cov_br,
            "uses_behavior": True,
            "uses_review": True,
            "uses_rating": False,
            "is_confidence_aware": True,
            "desc": (
                "reliability-weighted fusion of review authenticity + sentiment + Phase I "
                "behavioural risk (all sources except rating/reputation; z=0, weights proportional "
                "to C); confidence=mean(C_review,C_sentiment,C_behavior); coverage = available "
                "sources / 4"
            ),
        },
        {
            "model": "Formula_ConfidenceAware_Fusion_v1",
            "risk": formula_risk,
            "confidence": ov["confidence"].to_numpy(dtype=float),
            "coverage": ov["evidence_coverage"].to_numpy(dtype=float),
            "uses_behavior": True,
            "uses_review": True,
            "uses_rating": True,
            "is_confidence_aware": True,
            "desc": (
                "Stage 6 reliability-weighted formula fusion of review/sentiment/behavior/"
                "reputation risks; confidence=mean(C); z=[0,0,0,0] (SELECTED DEPLOYMENT MODEL)"
            ),
        },
        {
            "model": "Learned_LightGBM_Fusion_v1",
            "risk": learned_risk,
            "confidence": ov["confidence"].to_numpy(dtype=float),
            "coverage": ov["evidence_coverage"].to_numpy(dtype=float),
            "uses_behavior": True,
            "uses_review": True,
            "uses_rating": True,
            "is_confidence_aware": True,
            "desc": (
                "LightGBM (24 features incl. Phase I suspiciousness/behavior risk) + isotonic "
                "calibration; 5-fold stratified OOF risk scores; weakly supervised target = "
                "Phase I elevated behavioral risk (Medium/High). CIRCULAR AGREEMENT DIAGNOSTIC: "
                "target risk_level is the 0.33/0.67 threshold on Phase I suspiciousness, which is "
                "also a required feature; not independent validation. Confidence shown is the "
                "input evidence confidence (the model also consumes it as a feature)."
            ),
        },
    ]

    eval_notes = (
        f"n={n} brands with both Phase I behavior and matched review evidence; "
        f"proxy target=Phase I elevated behavioral risk (trust<=0.67), {n_pos} positives; "
        f"risk threshold>={RISK_THRESHOLD:.2f}; no independent brand-trust ground truth exists."
    )

    rows = []
    curves = {"y_true": y_elev, "models": {}}
    for v in variants:
        risk = np.asarray(v["risk"], dtype=float)
        if not np.isfinite(risk).all():
            raise RuntimeError(f"Non-finite risk in variant {v['model']}")
        metrics = compute_brand_metrics(y_elev, risk, threshold=RISK_THRESHOLD)
        trust = 1.0 - risk
        rho_trust = spearman_corr(trust, ov["phase1_trust_score"].to_numpy(dtype=float))
        rho_susp = spearman_corr(risk, ov["phase1_suspiciousness_score"].to_numpy(dtype=float))
        cov_mean = float(np.nanmean(v["coverage"]))
        conf_mean = None if v["confidence"] is None else float(np.nanmean(v["confidence"]))
        notes = (
            f"{v['desc']}. {eval_notes} Spearman(trust, Phase I trust)={rho_trust:.4f}; "
            f"mean evidence_coverage={cov_mean:.3f}"
            + (
                f"; mean confidence={conf_mean:.3f}"
                if conf_mean is not None
                else "; confidence=n/a (single-source baseline)"
            )
            + f"; trust mean/median={trust.mean():.3f}/{np.median(trust):.3f}"
        )
        rows.append(
            {
                "model": v["model"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
                "ece": metrics["ece"],
                "brier": metrics["brier"],
                "spearman_vs_phase1_trust": round(float(rho_trust), 4),
                "spearman_risk_vs_phase1_suspiciousness": round(float(rho_susp), 4),
                "mean_evidence_coverage": round(cov_mean, 4),
                "mean_confidence": None if conf_mean is None else round(conf_mean, 4),
                "mean_trust": round(float(trust.mean()), 4),
                "median_trust": round(float(np.median(trust)), 4),
                "trust_min": round(float(trust.min()), 4),
                "trust_max": round(float(trust.max()), 4),
                "n_eval": n,
                "n_positive": n_pos,
                "threshold": RISK_THRESHOLD,
                "uses_behavior": v["uses_behavior"],
                "uses_review": v["uses_review"],
                "uses_rating": v["uses_rating"],
                "is_confidence_aware": v["is_confidence_aware"],
                "description": v["desc"],
            }
        )

        # Log to shared experiment_log (canonical 14-col schema)
        log_row = {
            "experiment": "Experiment2_BrandTrust",
            "stage": "Stage7_Ablation",
            "model": v["model"],
            "dataset": "Phase1_Overlap_BrandTrust_66",
            "split": (
                "66 brands with Phase I behavioral record + matched Stage-5 review evidence; "
                "target=Phase I elevated behavioral risk (trust<=0.67)"
            ),
            **{k: metrics[k] for k in ("accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc", "ece", "brier")},
            "notes": notes,
        }
        append_experiment_log(log_row)

        # Curve data for plots
        curves["models"][v["model"]] = {
            "risk": risk.tolist(),
            "trust": trust.tolist(),
        }

    table = pd.DataFrame(rows)
    # Ensure exact requested order
    table["_order"] = table["model"].map({m: i for i, m in enumerate(EXP2_MODEL_ORDER)})
    table = table.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    # ---- Supplementary all-765 comparison (formula vs learned vs Phase I) ----
    all765 = pd.read_csv(OOF_PATH)
    all765["brand"] = all765["brand"].astype(str).str.strip().str.lower()
    y_all = all765["y_elevated"].astype(int).to_numpy()
    rows_all = []
    specs_765 = [
        ("Phase1_Behavioural_Trust", all765["behavior_risk"].to_numpy(dtype=float), 0.25),
        ("Formula_ConfidenceAware_Fusion_v1", all765["formula_risk"].to_numpy(dtype=float), all765["evidence_coverage"].astype(float).to_numpy()),
        ("Learned_LightGBM_Fusion_v1", all765["learned_risk_oof"].to_numpy(dtype=float), all765["evidence_coverage"].astype(float).to_numpy()),
    ]
    for name, risk, cov in specs_765:
        m = compute_brand_metrics(y_all, risk, threshold=RISK_THRESHOLD)
        trust = 1.0 - risk
        rows_all.append(
            {
                "model": name,
                **m,
                "spearman_vs_phase1_trust": round(float(spearman_corr(trust, all765["phase1_trust_score"].astype(float).to_numpy())), 4),
                "spearman_risk_vs_phase1_suspiciousness": round(float(spearman_corr(risk, all765["phase1_suspiciousness"].astype(float).to_numpy())), 4),
                "mean_evidence_coverage": round(float(np.nanmean(cov)), 4),
                "mean_trust": round(float(trust.mean()), 4),
                "median_trust": round(float(np.median(trust)), 4),
                "n_eval": int(len(all765)),
                "n_positive": int(y_all.sum()),
                "threshold": RISK_THRESHOLD,
            }
        )
    all765_table = pd.DataFrame(rows_all)

    # Learned vs formula comparison descriptors (for report/gate)
    diff = np.abs(all765["learned_risk_oof"].to_numpy(dtype=float) - all765["formula_risk"].to_numpy(dtype=float))
    oof_vals = all765["learned_risk_oof"].to_numpy(dtype=float)
    learned_info = {
        "n_train": int(len(all765)),
        "n_positive": int(y_all.sum()),
        "spearman_learned_vs_formula_all765": round(float(spearman_corr(oof_vals, all765["formula_risk"].astype(float).to_numpy())), 4),
        "spearman_learned_vs_formula_overlap66": round(
            float(
                spearman_corr(
                    ov["learned_risk_oof"].to_numpy(dtype=float),
                    formula_risk,
                )
            ),
            4,
        ),
        "mean_abs_diff_learned_vs_formula_all765": round(float(diff.mean()), 4),
        "median_abs_diff_learned_vs_formula_all765": round(float(np.median(diff)), 4),
        "oof_degenerate_share": round(float(np.mean((oof_vals <= 1e-6) | (oof_vals >= 1 - 1e-6))), 4),
        "formula_risk_std": round(float(np.std(all765["formula_risk"].astype(float))), 4),
        "learned_risk_std": round(float(np.std(oof_vals)), 4),
    }

    return table, {"ov": ov, "curves": curves, "learned_info": learned_info, "all765": all765_table}, all765_table


# ------------------------------------------------------------
# Plots
# ------------------------------------------------------------

def _short_names(names):
    mapping = {
        "Rating_Only_BrandScore": "Rating only",
        "Sentiment_Only_BrandScore": "Sentiment only",
        "Phase1_Behavioural_Trust": "Phase I behaviour",
        "Review_Sentiment_Fusion": "Review+sentiment",
        "Behaviour_Review_Fusion": "Behaviour+review",
        "Formula_ConfidenceAware_Fusion_v1": "Formula fusion",
        "Learned_LightGBM_Fusion_v1": "Learned LGBM",
    }
    return [mapping.get(n, n) for n in names]


def make_plots(table: pd.DataFrame, ctx: dict) -> list[str]:
    plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
    paths = []
    colors = plt.cm.tab10(np.linspace(0, 1, len(EXP2_MODEL_ORDER)))
    order = table["model"].tolist()
    short = _short_names(order)
    y_true = np.asarray(ctx["curves"]["y_true"], dtype=int)

    # 1) Metrics bar chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(order))
    w = 0.26
    ax = axes[0]
    for i, metric in enumerate(["pr_auc", "roc_auc", "f1"]):
        ax.bar(x + (i - 1) * w, table[metric].fillna(0).astype(float), width=w, label=metric.upper())
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (66 brands, 6 positives)")
    ax.set_title("Experiment 2 - discrimination and F1")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    for i, metric in enumerate(["ece", "brier"]):
        ax.bar(x + (i - 0.5) * 0.35, table[metric].fillna(0).astype(float), width=0.35, label=metric.upper())
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=25, ha="right")
    ax.set_ylabel("Error (lower is better)")
    ax.set_title("Experiment 2 - calibration error vs elevated-risk proxy")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = PLOTS_DIR / "stage7_exp2_metrics.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p))

    # 2) ROC + PR curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for i, name in enumerate(order):
        risk = np.asarray(ctx["curves"]["models"][name]["risk"], dtype=float)
        fpr, tpr, _ = roc_curve(y_true, risk)
        axes[0].plot(fpr, tpr, label=short[i], color=colors[i], lw=1.8)
        prec, rec, _ = precision_recall_curve(y_true, risk)
        axes[1].plot(rec, prec, label=short[i], color=colors[i], lw=1.8)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves - 66-brand overlap (6 positives)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curves - 66-brand overlap")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    p = PLOTS_DIR / "stage7_exp2_roc_pr.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p))

    # 3) Trust distribution by model on the 66 overlap
    fig, ax = plt.subplots(figsize=(12, 4.8))
    trusts = [1.0 - np.asarray(ctx["curves"]["models"][n]["risk"], dtype=float) for n in order]
    bp = ax.boxplot(trusts, patch_artist=True, widths=0.55, showmeans=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax.set_xticks(np.arange(1, len(order) + 1))
    ax.set_xticklabels(short, rotation=20, ha="right")
    ax.set_ylabel("Trust score (1 - risk)")
    ax.set_ylim(-0.03, 1.03)
    ax.axhline(0.67, color="green", ls="--", lw=1, alpha=0.6)
    ax.axhline(0.33, color="red", ls="--", lw=1, alpha=0.6)
    ax.set_title("Trust distribution by model (66-brand overlap; dashed = Phase I 0.67/0.33 thresholds)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = PLOTS_DIR / "stage7_exp2_trust_distribution.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p))

    # 4) Calibration reliability diagrams for selected variants
    sel = [
        "Phase1_Behavioural_Trust",
        "Review_Sentiment_Fusion",
        "Formula_ConfidenceAware_Fusion_v1",
        "Learned_LightGBM_Fusion_v1",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, name in zip(axes.ravel(), sel):
        risk = np.asarray(ctx["curves"]["models"][name]["risk"], dtype=float)
        try:
            prob_pred, prob_true = calibration_curve(
                y_true, risk, n_bins=5, strategy="quantile"
            )
            ax.plot(prob_pred, prob_true, "o-", lw=1.8)
        except Exception as exc:  # pragma: no cover
            ax.text(0.5, 0.5, f"n/a ({exc})", ha="center", va="center")
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(_short_names([name])[0])
        ax.set_xlabel("Mean predicted risk")
        ax.set_ylabel("Observed elevated-risk rate")
        ax.grid(alpha=0.3)
    fig.suptitle("Reliability diagrams (quantile bins, 66-brand overlap, 6 positives)", y=1.01)
    fig.tight_layout()
    p = PLOTS_DIR / "stage7_exp2_calibration.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p))

    # 5) Overall trust vs confidence + group summary (all scored brands, Stage 6 output)
    base, _ = build_base()
    scored = base[base["scoring_status"] == "phase2_scored"].copy()
    groups = ["behavior_and_review", "behavior_only", "review_only", "fallback"]
    gcolors = {"behavior_and_review": "#1f77b4", "behavior_only": "#2ca02c", "review_only": "#ff7f0e", "fallback": "#7f7f7f"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    for g in ["behavior_and_review", "behavior_only", "review_only"]:
        sub = scored[scored["group"] == g]
        ax.scatter(
            sub["confidence"], sub["trust_score"], s=22, alpha=0.55,
            color=gcolors[g], label=f"{g} (n={len(sub)})", edgecolor="none",
        )
    ax.set_xlabel("Confidence (mean source reliability)")
    ax.set_ylabel("Trust score")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Formula fusion: trust vs confidence (868 scored brands)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axes[1]
    gdf = base.groupby("group").agg(
        n=("brand", "size"),
        mean_trust=("trust_score", "mean"),
        mean_conf=("confidence", "mean"),
        mean_cov=("evidence_coverage", "mean"),
    ).reindex(groups)
    xx = np.arange(len(groups))
    ax.bar(xx - 0.2, gdf["mean_trust"], width=0.4, label="mean trust")
    ax.bar(xx + 0.2, gdf["mean_conf"], width=0.4, label="mean confidence")
    ax.plot(xx, gdf["mean_cov"], "k^--", label="mean coverage")
    for i, g in enumerate(groups):
        ax.text(i, 0.02, f"n={int(gdf.loc[g, 'n'])}", ha="center", fontsize=8)
    ax.set_xticks(xx)
    ax.set_xticklabels(groups, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Trust, confidence and evidence coverage by evidence group")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = PLOTS_DIR / "stage7_trust_confidence_overview.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p))

    # 6) Learned vs formula risk (all 765 Phase I brands, OOF)
    all765 = pd.read_csv(OOF_PATH)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    yv = all765["y_elevated"].astype(int).to_numpy()
    jitter = (np.random.RandomState(42).rand(len(all765)) - 0.5) * 0.025
    ax.scatter(
        all765.loc[yv == 0, "formula_risk"], all765.loc[yv == 0, "learned_risk_oof"] + jitter[yv == 0],
        s=14, alpha=0.4, label="Low (Phase I)", color="#2ca02c", edgecolor="none",
    )
    ax.scatter(
        all765.loc[yv == 1, "formula_risk"], all765.loc[yv == 1, "learned_risk_oof"] + jitter[yv == 1],
        s=26, alpha=0.8, label="Elevated (Medium/High)", color="#d62728", edgecolor="none",
    )
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("Formula risk (1 - trust)")
    ax.set_ylabel("Learned LightGBM OOF risk (jittered)")
    ax.set_title("Learned vs formula risk (765 Phase I brands; circular weak label)")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = PLOTS_DIR / "stage7_learned_vs_formula.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p))

    # 7) Feature importance
    bundle = joblib.load(cfg.LGBM_FUSION_MODEL_PATH)
    fi = bundle.get("feature_importance", [])[:12][::-1]
    if fi:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        names = [d["feature"] for d in fi]
        vals = [d["gain_importance"] for d in fi]
        ax.barh(names, vals, color="#4c72b0")
        ax.set_xlabel("Mean gain importance across calibrated CV estimators")
        ax.set_title("Learned fusion - top 12 feature importances")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        p = PLOTS_DIR / "stage7_feature_importance.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(p))

    return paths


def main() -> None:
    t0 = time.time()
    sha_before = _sha256(cfg.BRAND_TRUST_PHASE2_PATH)
    print("[stage7-ablation] loading Stage 6 output, Phase I trust, and Stage 7 OOF predictions ...", flush=True)
    base, _ = build_base()
    table, ctx, all765_table = evaluate_variants(base)
    print(table[["model", "accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc", "ece", "brier"]].to_string(index=False), flush=True)

    # Save tables
    exp2_csv = cfg.REPORTS_DIR / "stage7_experiment2_table.csv"
    table.to_csv(exp2_csv, index=False)
    all765_csv = cfg.REPORTS_DIR / "stage7_supplementary_all765.csv"
    all765_table.to_csv(all765_csv, index=False)

    print("[stage7-ablation] generating plots ...", flush=True)
    plot_paths = make_plots(table, ctx)
    print(f"[stage7-ablation] wrote {len(plot_paths)} plots to {PLOTS_DIR}", flush=True)

    # Model selection record
    selected = "Formula_ConfidenceAware_Fusion_v1"
    selection = {
        "stage": "Stage 7",
        "decided_on": date.today().isoformat(),
        "selected_approach": selected,
        "model_version": cfg.MODEL_VERSION,
        "selected_parameters_path": str(cfg.FORMULA_FUSION_CONFIG_PATH),
        "output_table_path": str(cfg.BRAND_TRUST_PHASE2_PATH),
        "frozen_schema": cfg.BRAND_TRUST_PHASE2_COLUMNS,
        "learned_variant": {
            "model_path": str(cfg.LGBM_FUSION_MODEL_PATH),
            "oof_predictions_path": str(OOF_PATH),
            "final_predictions_path": str(LEARNED_SCORED_PATH),
            "role": "ablation / agreement diagnostic only; not deployed",
        },
        "rationale": [
            "Formula fusion is transparent and decomposes trust into per-source risk contributions, source reliabilities, weights, coverage and confidence (component_json + human-readable explanation), which the backend adapter (Stage 9) and dashboard (Stage 11) need.",
            "Learned LightGBM fusion reaches near-perfect OOF agreement with the proxy target by construction: the weak label is the Phase I risk band (thresholds 0.33/0.67 on Phase I suspiciousness/trust) while Phase I behavior risk/suspiciousness is a required input feature. This is circular target leakage and not evidence of superior generalization.",
            "Isotonic-calibrated learned probabilities collapse onto near-binary values on this near-separable weak label (large share of OOF scores at 0 or 1), making the learned risk scale unsuitable as a graded brand-trust score; the formula yields continuous, interpretable scores.",
            "No independent brand-level authenticity/trust ground truth exists. The formula's fixed, documented weighting (source reliability proportional weighting, z=[0,0,0,0]) and confidence/coverage semantics are defensible without a supervised brand label; learned fusion cannot be independently validated.",
            "The formula preserves Phase I trust for behavior-only brands and explicit fallback semantics; the frozen 16-column brand_trust_phase2.csv schema is retained unchanged.",
        ],
        "learned_vs_formula": ctx["learned_info"],
        "stage7_experiment2_table": str(exp2_csv),
        "stage7_report_md": str(cfg.REPORTS_DIR / "stage7_ablation_report.md"),
        "stage7_report_json": str(cfg.REPORTS_DIR / "stage7_ablation_report.json"),
    }
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    selection_path = cfg.MODELS_DIR / "fusion_selection.json"
    selection_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")

    # Gate checks
    sha_after = _sha256(cfg.BRAND_TRUST_PHASE2_PATH)
    saved = pd.read_csv(cfg.BRAND_TRUST_PHASE2_PATH)
    formula_row = table.loc[table["model"] == selected].iloc[0].to_dict()
    learned_row = table.loc[table["model"] == "Learned_LightGBM_Fusion_v1"].iloc[0].to_dict()

    checks = {
        "experiment2_row_count": int(len(table)),
        "experiment2_models_complete": bool(table["model"].tolist() == EXP2_MODEL_ORDER),
        "experiment2_eval_n": int(table["n_eval"].iloc[0]),
        "experiment2_positives": int(table["n_positive"].iloc[0]),
        "formula_row_present": selected in table["model"].tolist(),
        "learned_row_present": "Learned_LightGBM_Fusion_v1" in table["model"].tolist(),
        "learned_oof_overlap_complete": bool(len(ctx["ov"]) == 66 and ctx["ov"]["learned_risk_oof"].notna().all()),
        "formula_vs_learned_comparison_complete": bool(
            formula_row["roc_auc"] is not None
            and learned_row["roc_auc"] is not None
            and "spearman_learned_vs_formula_overlap66" in ctx["learned_info"]
        ),
        "selection_documented": bool(selection_path.exists() and selection["selected_approach"] == selected),
        "brand_trust_phase2_schema_frozen": bool(list(saved.columns) == cfg.BRAND_TRUST_PHASE2_COLUMNS),
        "brand_trust_phase2_row_count": int(len(saved)),
        "brand_trust_phase2_unique_brands": bool(saved["brand"].nunique() == len(saved)),
        "brand_trust_phase2_unchanged_by_stage7": bool(sha_before == sha_after),
        "experiment_log_updated": bool(cfg.EXPERIMENT_LOG_PATH.exists()),
        "plots_generated": int(len(plot_paths)),
        "plots_exist": bool(all(Path(p).exists() for p in plot_paths)),
    }
    required = [
        "experiment2_models_complete",
        "formula_row_present",
        "learned_row_present",
        "learned_oof_overlap_complete",
        "formula_vs_learned_comparison_complete",
        "selection_documented",
        "brand_trust_phase2_schema_frozen",
        "brand_trust_phase2_unique_brands",
        "brand_trust_phase2_unchanged_by_stage7",
        "plots_exist",
    ]
    checks["gate_pass"] = bool(all(bool(checks[k]) for k in required))
    checks["failed_checks"] = [k for k in required if not bool(checks[k])]

    # JSON report
    report = {
        "stage": "Stage 7 - Learned fusion + brand-level ablation (Experiment 2)",
        "evaluation_protocol": {
            "primary_subset": "66 brands with both Phase I behavioral record and matched Stage-5 review evidence (n=66; 6 positives)",
            "proxy_target": "Phase I elevated behavioral risk: risk_level in {Medium, High} <=> trust_score <= 0.67 (6 positives)",
            "threshold": RISK_THRESHOLD,
            "caveat": (
                "No independent brand-trust ground truth exists. This is an agreement benchmark against "
                "a behavioral proxy; the Phase I and behavior-containing variants include the proxy signal. "
                "The learned model's target is a thresholded version of a required feature, so its near-perfect "
                "agreement is circular and is not independent validation."
            ),
        },
        "experiment2_table": table.to_dict(orient="records"),
        "experiment2_table_path": str(exp2_csv),
        "supplementary_all765_table": all765_table.to_dict(orient="records"),
        "supplementary_all765_path": str(all765_csv),
        "learned_vs_formula": ctx["learned_info"],
        "selected_approach": selected,
        "selection_path": str(selection_path),
        "learned_model_path": str(cfg.LGBM_FUSION_MODEL_PATH),
        "plots": plot_paths,
        "gate_checks": checks,
        "elapsed_s": round(time.time() - t0, 1),
    }
    report_json_path = cfg.REPORTS_DIR / "stage7_ablation_report.json"
    report_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (cfg.REPORTS_DIR / "stage7_gate.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        "# Stage 7 - Learned Fusion + Brand-Level Ablation (Experiment 2)",
        "",
        f"- Experiment 2 table: `{exp2_csv}`",
        f"- Supplementary all-765 table: `{all765_csv}`",
        f"- Learned model: `{cfg.LGBM_FUSION_MODEL_PATH}`",
        f"- Learned OOF predictions: `{OOF_PATH}`",
        f"- Selection record: `{selection_path}`",
        f"- Selected deployment approach: **{selected}** (`{cfg.BRAND_TRUST_PHASE2_PATH}`, schema unchanged)",
        "",
        "## Evaluation protocol",
        "",
        "- Primary subset: **66 brands** with both a Phase I behavioral record and matched Stage-5 review evidence (same subset as Stage 6).",
        "- Proxy target: **Phase I elevated behavioral risk** (`risk_level` in {Medium, High}, i.e. `trust_score <= 0.67`; **6 positives** of 66).",
        "- Decision threshold: `risk >= 0.33` (equivalent to `trust <= 0.67`).",
        "- No independent brand-trust ground truth exists; this is an **agreement benchmark**. Variants containing Phase I behavior include the proxy signal, and the learned model's weak label is a thresholded version of a required input feature. Metrics are not independent validation.",
        "",
        "## Experiment 2 - full comparison table",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier | Spearman vs Phase I trust | Mean coverage | Mean confidence | Mean trust | Median trust |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in table.iterrows():
        conf_s = "n/a" if pd.isna(r["mean_confidence"]) else f"{r['mean_confidence']:.4f}"
        lines.append(
            f"| {r['model']} | {r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1']:.4f} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | {r['ece']:.4f} | "
            f"{r['brier']:.4f} | {r['spearman_vs_phase1_trust']:.4f} | "
            f"{r['mean_evidence_coverage']:.4f} | {conf_s} | {r['mean_trust']:.4f} | {r['median_trust']:.4f} |"
        )
    lines += [
        "",
        "### Variant definitions",
        "",
        "- **Rating-only**: `risk = reputation_risk = 1 - (rating_mean-1)/4` (corrected risk direction; the Stage 6 partial row accidentally used `1 - reputation_risk`). Single source, coverage 0.25, no confidence.",
        "- **Sentiment-only**: `risk = sentiment_risk = 1 - (avg_sentiment+1)/2`. Single source, coverage 0.25, no confidence.",
        "- **Phase I behavioural**: `risk = behavior_risk = Phase I suspiciousness_score`. Single source, coverage 0.25, no confidence.",
        "- **Review+sentiment fusion**: reliability-weighted (`z=0`, weights proportional to source reliability `C`) fusion of review authenticity and sentiment risk only; confidence = mean(C_review, C_sentiment); coverage = available review-side sources / 4.",
        "- **Behaviour+review fusion**: reliability-weighted fusion of review authenticity + sentiment + Phase I behavioral risk (all sources except rating/reputation); confidence = mean(C_review, C_sentiment, C_behavior); coverage = available sources / 4.",
        "- **Formula fusion v1 (selected)**: full four-source reliability-weighted fusion (Stage 6), confidence = mean(C_review, C_sentiment, C_behavior, C_reputation), coverage = available sources / 4.",
        "- **Learned LightGBM v1**: 24 features (review/sentiment/behavior/reputation risks, source reliabilities, coverage/confidence, log counts, evidence quality/completeness, high-risk review share, availability flags, match confidence); LightGBM (300 trees, lr 0.05, 15 leaves) with isotonic calibration, `scale_pos_weight=12.91`; 5-fold stratified OOF predictions on 765 Phase I brands; weak target = Phase I elevated behavioral risk (55 positives / 765).",
        "",
        "Notes:",
        "- Stage 6 partial rows in `experiment_log.csv` are retained as history; Stage 7's full table supersedes them under `Stage7_Ablation`. The rating-only risk direction is corrected here (Stage 6 used `1 - reputation_risk`).",
        "- All 7 Stage 7 rows were appended to `phase2_eval/reports/experiment_log.csv`.",
        "",
        "## Learned vs formula comparison (765 Phase I brands, OOF)",
        "",
        "| Descriptor | Value |",
        "|---|---:|",
        f"| Learned OOF target positives / rows | {ctx['learned_info']['n_positive']} / {ctx['learned_info']['n_train']} |",
        f"| Spearman(learned OOF risk, formula risk) - all 765 | {ctx['learned_info']['spearman_learned_vs_formula_all765']} |",
        f"| Spearman(learned OOF risk, formula risk) - 66 overlap | {ctx['learned_info']['spearman_learned_vs_formula_overlap66']} |",
        f"| Mean abs diff learned vs formula risk - all 765 | {ctx['learned_info']['mean_abs_diff_learned_vs_formula_all765']} |",
        f"| Median abs diff learned vs formula risk - all 765 | {ctx['learned_info']['median_abs_diff_learned_vs_formula_all765']} |",
        f"| OOF degenerate share (<=1e-6 or >=1-1e-6) | {ctx['learned_info']['oof_degenerate_share']} |",
        f"| Formula risk std / Learned risk std | {ctx['learned_info']['formula_risk_std']} / {ctx['learned_info']['learned_risk_std']} |",
        "",
        "Supplementary all-765 agreement table (target: Phase I elevated risk, 55 positives):",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier | Spearman vs Phase I trust | Mean coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in all765_table.iterrows():
        lines.append(
            f"| {r['model']} | {r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1']:.4f} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | {r['ece']:.4f} | "
            f"{r['brier']:.4f} | {r['spearman_vs_phase1_trust']:.4f} | {r['mean_evidence_coverage']:.4f} |"
        )
    lines += [
        "",
        "**Why the learned metrics are not a win:** the weak target `risk_level` is by construction the 0.33/0.67 threshold on Phase I `suspiciousness_score`, which is also a required feature (`behavior_risk`, plus reliabilities derived from Phase I events). The LightGBM OOF near-perfect agreement is therefore target leakage/circularity, not generalization. Isotonic calibration additionally collapses most OOF risks to 0/1 on this near-separable label, whereas the formula produces graded risks.",
        "",
        "## Chosen approach and rationale",
        "",
        f"**Selected: {selected}** (frozen 16-column `brand_trust_phase2.csv` retained unchanged; learned outputs stored separately for ablation).",
        "",
    ]
    for reason in selection["rationale"]:
        lines.append(f"- {reason}")
    lines += [
        "",
        "## Plots",
        "",
    ]
    for p in plot_paths:
        lines.append(f"- `{p}`")
    lines += [
        "",
        "## Gate verification (Stage 7)",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    for k, v in checks.items():
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        f"**Gate summary:** {'PASS' if checks['gate_pass'] else 'FAIL'} - formula vs learned comparison complete; formula fusion selected with documented explainability/leakage/granularity rationale; `brand_trust_phase2.csv` schema frozen (16 columns) and unchanged.",
        "",
        f"Elapsed: {time.time() - t0:.1f}s",
    ]
    report_md_path = cfg.REPORTS_DIR / "stage7_ablation_report.md"
    report_md_path.write_text("\n".join(lines), encoding="utf-8")

    print(
        f"[stage7-ablation] gate_pass={checks['gate_pass']} failed={checks['failed_checks']}; "
        f"wrote {report_md_path} and {report_json_path}; elapsed {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
