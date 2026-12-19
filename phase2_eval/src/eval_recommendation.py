# ============================================================
# phase2_eval/src/eval_recommendation.py
# Stage 11 - Experiment 4: Recommendation Performance Evaluation
#
# Evaluates four trust variants on the frozen Phase I benchmark
# candidate pool (1,000 sessions / 29,566 candidates) using the
# unchanged Phase I ranking formula:
#
#   V1  Phase I baseline (behavioural trust)
#   V2  Phase I + review-based trust (behaviour + sentiment + reputation)
#   V3  Phase I + multimodal authenticity (+ review_risk)
#   V4  Phase I + full confidence-aware brand trust (frozen Stage 6 formula)
#
# Relevance and risk are reported separately. No Phase I model code or
# cached Phase I artifact is modified by this script.
# ============================================================

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recommendation.config import ALPHA, BETA, DEFAULT_K, RISK_PENALTIES
from recommendation.ranking import (
    compute_baseline_scores,
    compute_trust_aware_scores,
    extract_topk_recommendations,
)
from recommendation.evaluation import evaluate_topk_session_metrics

CANDIDATES_PATH = REPO_ROOT / "recommendation" / "data" / "recommendation_candidates.csv"
CATALOG_PATH = REPO_ROOT / "recommendation" / "data" / "product_catalog.csv"
PHASE1_COMPARISON_PATH = REPO_ROOT / "recommendation" / "data" / "model_comparison_table.csv"
PHASE1_TOPK_PATH = REPO_ROOT / "recommendation" / "data" / "topk_recommendations_trust_aware.csv"
PHASE2_TRUST_PATH = REPO_ROOT / "brand-trust-fusion" / "data" / "processed" / "brand_trust_phase2.csv"
PHASE2_EVIDENCE_PATH = REPO_ROOT / "brand-trust-fusion" / "data" / "processed" / "brand_review_evidence.csv"
PHASE2_MATCHING_PATH = REPO_ROOT / "brand-trust-fusion" / "data" / "processed" / "brand_matching.csv"
REPORTS_DIR = REPO_ROOT / "phase2_eval" / "reports"

TABLE_PATH = REPORTS_DIR / "experiment4_table.csv"
REPORT_JSON_PATH = REPORTS_DIR / "experiment4_report.json"
REPORT_MD_PATH = REPORTS_DIR / "experiment4_report.md"
VARIANT_BRANDS_PATH = REPORTS_DIR / "experiment4_variant_brand_scores.csv"
TOP10_EXPOSURE_PATH = REPORTS_DIR / "experiment4_topk_exposure.csv"
FIG_RELEVANCE_PATH = REPORTS_DIR / "experiment4_relevance.png"
FIG_RISK_PATH = REPORTS_DIR / "experiment4_risk_exposure.png"
FIG_TRUST_PATH = REPORTS_DIR / "experiment4_trust_distribution.png"

K = DEFAULT_K
PHASE1_NDCG10 = 0.6078
PHASE1_NDCG10_EXACT = 0.6077958563883006
RISK_THRESHOLDS = {"trust_high_risk_le": 0.33, "trust_low_risk_gt": 0.67}

VARIANT_SPECS = [
    {
        "id": "V1_PhaseI_Baseline",
        "short": "V1 Phase I",
        "name": "Phase I baseline",
        "uses_behavior": True,
        "uses_sentiment_reputation": False,
        "uses_multimodal_review_risk": False,
        "confidence_aware_weights": False,
        "description": (
            "Phase I trust-aware ranking using the cached Phase I brand trust table "
            "(behavioural Isolation Forest trust + Phase I fallbacks)."
        ),
    },
    {
        "id": "V2_PhaseI_Plus_ReviewTrust",
        "short": "V2 +ReviewTrust",
        "name": "Phase I + review-based trust",
        "uses_behavior": True,
        "uses_sentiment_reputation": True,
        "uses_multimodal_review_risk": False,
        "confidence_aware_weights": False,
        "description": (
            "Evaluation ablation: equal-weight average of available behaviour, review-sentiment "
            "and rating-reputation risk signals (review-derived trust; excludes multimodal "
            "review authenticity). Trust = 1 - mean available risk."
        ),
    },
    {
        "id": "V3_PhaseI_Plus_MultimodalAuthenticity",
        "short": "V3 +Multimodal",
        "name": "Phase I + multimodal review authenticity",
        "uses_behavior": True,
        "uses_sentiment_reputation": True,
        "uses_multimodal_review_risk": True,
        "confidence_aware_weights": False,
        "description": (
            "Evaluation ablation: equal-weight average of all four available risk signals, "
            "adding Model 2 multimodal review authenticity (review_risk) to V2. "
            "No reliability weighting."
        ),
    },
    {
        "id": "V4_Full_ConfidenceAware",
        "short": "V4 Full CA",
        "name": "Phase I + full confidence-aware brand trust",
        "uses_behavior": True,
        "uses_sentiment_reputation": True,
        "uses_multimodal_review_risk": True,
        "confidence_aware_weights": True,
        "description": (
            "Frozen Stage 6 Formula_ConfidenceAware_Fusion_v1 trust scores and risk bands "
            "(reliability-proportional source weights over all available sources; explicit "
            "zero-confidence fallbacks). Confidence is used inside fusion weights and reported "
            "for interpretation; it is not an extra ranking multiplier."
        ),
    },
]


def risk_band_from_trust(trust: float) -> str:
    if trust > RISK_THRESHOLDS["trust_low_risk_gt"]:
        return "Low"
    if trust <= RISK_THRESHOLDS["trust_high_risk_le"]:
        return "High"
    return "Medium"


def trust_category_from_band(band: str) -> str:
    return {"Low": "High Trust", "Medium": "Medium Trust", "High": "Low Trust"}[band]


def load_inputs():
    cand = pd.read_csv(CANDIDATES_PATH)
    cand["brand"] = cand["brand"].fillna("unknown").astype(str).str.strip().str.lower()
    phase2 = pd.read_csv(PHASE2_TRUST_PATH)
    phase2["brand"] = phase2["brand"].astype(str).str.strip().str.lower()
    phase2["components"] = phase2["component_json"].map(json.loads)
    phase2_lookup = phase2.set_index("brand").to_dict(orient="index")
    return cand, phase2, phase2_lookup


def canonical_fallback(brand: str, unknown: bool = False) -> dict:
    if unknown or brand == "unknown":
        return {
            "trust_score": 0.50,
            "suspiciousness_score": 0.50,
            "risk_level": "Medium",
            "trust_category": "Unknown Brand",
            "scoring_status": "unbranded_fallback",
            "confidence": 0.0,
            "evidence_coverage": 0.0,
            "variant_source": "safety_fallback",
        }
    return {
        "trust_score": 0.75,
        "suspiciousness_score": 0.25,
        "risk_level": "Medium",
        "trust_category": "Insufficient Evidence",
        "scoring_status": "insufficient_evidence_fallback",
        "confidence": 0.0,
        "evidence_coverage": 0.0,
        "variant_source": "no_evidence_fallback",
    }


def resolve_brand_variant(brand: str, phase2_lookup: dict, variant_id: str) -> dict:
    brand = str(brand).strip().lower()
    if brand == "unknown":
        return canonical_fallback(brand, unknown=True)

    row = phase2_lookup.get(brand)
    if row is None or str(row.get("scoring_status")) == "fallback":
        out = canonical_fallback(brand, unknown=False)
        out["variant_source"] = "phase2_fallback" if row is not None else "not_in_phase2_table"
        return out

    comp = row.get("components") or {}
    signals = comp.get("signals") or {}
    available = comp.get("available") or {}

    if variant_id == "V4_Full_ConfidenceAware":
        return {
            "trust_score": float(row["trust_score"]),
            "suspiciousness_score": float(1.0 - float(row["trust_score"])),
            "risk_level": str(row["risk_level"]),
            "trust_category": str(row["trust_category"]),
            "scoring_status": "phase2_scored",
            "confidence": float(row["confidence"]),
            "evidence_coverage": float(row["evidence_coverage"]),
            "variant_source": "phase2_formula_v1",
        }

    # V2 / V3: evaluation-only equal-weight ablations over available signals.
    # Missing modalities are skipped (never imputed as suspicious).
    sources = ["sentiment", "behavior", "reputation"]
    if variant_id == "V3_PhaseI_Plus_MultimodalAuthenticity":
        sources = ["review", "sentiment", "behavior", "reputation"]

    risks = []
    used = []
    for src in sources:
        if available.get(src) and signals.get(f"{src}_risk") is not None:
            risks.append(float(signals[f"{src}_risk"]))
            used.append(src)

    if not risks:
        out = canonical_fallback(brand, unknown=False)
        out["variant_source"] = "no_available_signal_in_variant"
        return out

    risk = float(np.mean(risks))
    trust = float(np.clip(1.0 - risk, 0.0, 1.0))
    band = risk_band_from_trust(trust)
    return {
        "trust_score": trust,
        "suspiciousness_score": float(np.clip(risk, 0.0, 1.0)),
        "risk_level": band,
        "trust_category": trust_category_from_band(band),
        "scoring_status": "phase2_scored",
        "confidence": None,  # not confidence-aware; explicit ablation
        "evidence_coverage": len(used) / 4.0,
        "variant_source": "equal_weight:" + "+".join(used),
    }


def apply_variant(cand: pd.DataFrame, info: pd.DataFrame, variant_id: str) -> pd.DataFrame:
    drop_cols = [
        "trust_score", "suspiciousness_score", "risk_level", "trust_category",
        "scoring_status", "confidence", "evidence_coverage", "variant_source",
    ]
    base = cand.drop(columns=[c for c in drop_cols if c in cand.columns]).copy()
    merged = base.merge(info, on="brand", how="left", validate="many_to_one")
    missing = merged["trust_score"].isna().sum()
    if missing:
        raise ValueError(f"{variant_id}: {missing} candidate rows unresolved for brand trust")
    return merged


def score_variant(candidates: pd.DataFrame, model_name: str):
    scored = compute_trust_aware_scores(candidates, alpha=ALPHA, beta=BETA)
    topk = extract_topk_recommendations(scored, "trust_aware_score", model_name, K)
    return scored, topk


def compute_metrics(
    topk: pd.DataFrame,
    variant_id: str,
    phase1_risk_by_brand: dict,
    purchase_only_high_exposure: float,
    purchase_only_anchored_high_exposure: float,
    baseline_mean_risk: float,
    baseline_ndcg10: float,
    baseline_recall10: float,
    baseline_precision10: float,
) -> dict:
    base_metrics = evaluate_topk_session_metrics(topk, k=K)
    n_slots = int(len(topk))
    own_high_exposure = float((topk["risk_level"] == "High").sum() / max(1, n_slots) * 100.0)
    own_elevated_exposure = float(
        topk["risk_level"].isin(["Medium", "High"]).sum() / max(1, n_slots) * 100.0
    )
    anchored_risk = topk["brand"].map(phase1_risk_by_brand)
    anchored_high_exposure = float((anchored_risk == "High").sum() / max(1, n_slots) * 100.0)
    anchored_low_exposure = float((anchored_risk == "Low").sum() / max(1, n_slots) * 100.0)

    mean_trust = float(topk["trust_score"].mean())
    mean_risk = float((1.0 - topk["trust_score"]).mean())
    if variant_id == "V4_Full_ConfidenceAware" and "confidence" in topk.columns:
        conf_vals = pd.to_numeric(topk["confidence"], errors="coerce")
        mean_conf = float(conf_vals.mean()) if conf_vals.notna().any() else None
    else:
        # V1/V2/V3 are not confidence-aware; their fallback rows carry no
        # confidence estimate, so report n/a rather than a misleading zero mean.
        mean_conf = None

    risk_reduction_vs_untrusted = (
        (purchase_only_high_exposure - own_high_exposure) / purchase_only_high_exposure * 100.0
        if purchase_only_high_exposure > 0 else None
    )
    anchored_risk_reduction_vs_untrusted = (
        (purchase_only_anchored_high_exposure - anchored_high_exposure)
        / purchase_only_anchored_high_exposure * 100.0
        if purchase_only_anchored_high_exposure > 0 else None
    )

    return {
        "variant_id": variant_id,
        "n_sessions": int(topk["user_session"].nunique()),
        "n_slots": n_slots,
        "NDCG@10": float(base_metrics["NDCG@10"]),
        "Recall@10": float(base_metrics["Recall@10"]),
        "Precision@10": float(base_metrics["Precision@10"]),
        "HitRate@10": float(base_metrics["HitRate@10"]),
        "RiskExposure@10": own_high_exposure,
        "RiskReduction@10": risk_reduction_vs_untrusted,
        "AverageTrust@10": mean_trust,
        "MeanRisk@10": mean_risk,
        "ElevatedRiskExposure@10": own_elevated_exposure,
        "PhaseIAnchoredRiskExposure@10": anchored_high_exposure,
        "AnchoredRiskReduction@10": anchored_risk_reduction_vs_untrusted,
        "PhaseIAnchoredLowRiskShare@10": anchored_low_exposure,
        "MeanConfidence@10": mean_conf,
        "NDCG@10_delta_vs_PhaseI": float(base_metrics["NDCG@10"] - baseline_ndcg10),
        "Recall@10_delta_vs_PhaseI": float(base_metrics["Recall@10"] - baseline_recall10),
        "Precision@10_delta_vs_PhaseI": float(base_metrics["Precision@10"] - baseline_precision10),
        "MeanRiskReduction_vs_PhaseI@10": (
            (baseline_mean_risk - mean_risk) / baseline_mean_risk * 100.0
            if baseline_mean_risk > 0 else None
        ),
        "LowTrustExposureRate@10": float(base_metrics["LowTrustExposureRate@10 (%)"]),
        "high_risk_brand_slots": int((topk["risk_level"] == "High").sum()),
        "phase1_anchored_high_risk_brand_slots": int((anchored_risk == "High").sum()),
        "top10_brands": (
            topk.groupby("brand")["rank"].size().sort_values(ascending=False).head(10).to_dict()
        ),
    }


def build_brand_scores_table(cand: pd.DataFrame, phase2: pd.DataFrame) -> pd.DataFrame:
    """Brand-level trust/risk values for every variant (audit appendix)."""
    cand_brands = sorted(cand["brand"].dropna().astype(str).str.strip().str.lower().unique())
    p1_brand = cand.drop_duplicates("brand").set_index("brand")
    rows = []
    for b in cand_brands:
        p1 = p1_brand.loc[b]
        row = {
            "brand": b,
            "phase1_scoring_status": str(p1.get("scoring_status")),
            "phase1_trust": float(p1.get("trust_score")),
            "phase1_risk_level": str(p1.get("risk_level")),
        }
        p2 = phase2[phase2["brand"] == b]
        if not p2.empty:
            r = p2.iloc[0]
            row["phase2_scoring_status"] = str(r["scoring_status"])
            row["phase2_group"] = (r["components"] or {}).get("group")
            row["phase2_evidence_coverage"] = (
                None if pd.isna(r["evidence_coverage"]) else float(r["evidence_coverage"])
            )
            row["phase2_confidence"] = (
                None if pd.isna(r["confidence"]) else float(r["confidence"])
            )
        else:
            row["phase2_scoring_status"] = None
            row["phase2_group"] = None
            row["phase2_evidence_coverage"] = None
            row["phase2_confidence"] = None
        rows.append(row)
    out = pd.DataFrame(rows)
    for vid in [s["id"] for s in VARIANT_SPECS]:
        vals = []
        for b in cand_brands:
            if vid == "V1_PhaseI_Baseline":
                p1 = p1_brand.loc[b]
                vals.append({
                    "trust_score": float(p1["trust_score"]),
                    "risk_level": str(p1["risk_level"]),
                    "trust_category": str(p1["trust_category"]),
                    "scoring_status": str(p1["scoring_status"]),
                    "source": "phase1_cache",
                })
            else:
                info = resolve_brand_variant(b, PHASE2_LOOKUP_FOR_TABLE, vid)
                vals.append({
                    "trust_score": info["trust_score"],
                    "risk_level": info["risk_level"],
                    "trust_category": info["trust_category"],
                    "scoring_status": info["scoring_status"],
                    "source": info["variant_source"],
                })
        for field in ["trust_score", "risk_level", "trust_category", "scoring_status", "source"]:
            col = f"{vid}__{field}"
            out[col] = [v[field] for v in vals]
    return out


# Set in main() for the audit table helper.
PHASE2_LOOKUP_FOR_TABLE: dict = {}


def plot_relevance(rows: pd.DataFrame, baseline_ndcg: float):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=300)
    labels = rows["short"].tolist()
    colors = ["#607d8b", "#1e88e5", "#43a047", "#8e24aa"]
    specs = [
        ("NDCG@10", "NDCG@10", (0.55, 0.64)),
        ("Recall@10", "Recall@10 (hit-based)", (0.88, 0.97)),
        ("Precision@10", "Precision@10", (0.088, 0.101)),
    ]
    for ax, (col, title, ylim) in zip(axes, specs):
        vals = rows[col].astype(float).tolist()
        bars = ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.6, alpha=0.9)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.4f}" if col != "Precision@10" else f"{v:.4f}",
                        xy=(b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5)
        if col == "NDCG@10":
            ax.axhline(baseline_ndcg, color="#d32f2f", linestyle="--", linewidth=1.2,
                       label=f"Phase I baseline {baseline_ndcg:.4f}")
            ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Experiment 4 - Relevance metrics across trust variants (Top-10, 1,000 sessions)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_RELEVANCE_PATH, dpi=300)
    plt.close(fig)


def plot_risk(rows: pd.DataFrame, purchase_only_high: float, purchase_only_anchored: float):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)
    labels = rows["short"].tolist()
    colors = ["#607d8b", "#1e88e5", "#43a047", "#8e24aa"]
    x = np.arange(len(rows))
    panels = [
        ("RiskExposure@10", "Own-band High-risk exposure (%)", purchase_only_high, "#d32f2f"),
        ("PhaseIAnchoredRiskExposure@10", "Phase I-anchored High-risk exposure (%)",
         purchase_only_anchored, "#ef6c00"),
    ]
    for ax, (col, title, ref, refcolor) in zip(axes, panels):
        vals = rows[col].astype(float).tolist()
        bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.6, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(0, max(ref * 1.20, max(vals + [0]) * 1.35, 1.0))
        ax.grid(axis="y", alpha=0.25)
        ax.axhline(ref, color=refcolor, linestyle="--", linewidth=1.2,
                   label=f"Untrusted Purchase-Only ref {ref:.2f}%")
        ax.legend(fontsize=7.5, loc="upper right")
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}%", xy=(b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
    fig.suptitle("Experiment 4 - Risk exposure is reported separately from relevance",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_RISK_PATH, dpi=300)
    plt.close(fig)


def plot_trust(rows: pd.DataFrame, brand_table: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)
    labels = rows["short"].tolist()
    colors = ["#607d8b", "#1e88e5", "#43a047", "#8e24aa"]

    ax = axes[0]
    x = np.arange(len(rows))
    width = 0.38
    trust_vals = rows["AverageTrust@10"].astype(float).tolist()
    risk_vals = rows["MeanRisk@10"].astype(float).tolist()
    ax.bar(x - width / 2, trust_vals, width, color=colors, edgecolor="black", linewidth=0.6,
           alpha=0.9, label="Average trust@10")
    ax.bar(x + width / 2, risk_vals, width, color="#b0bec5", edgecolor="black", linewidth=0.6,
           alpha=0.9, label="Mean risk@10 (1 - trust)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_title("Top-10 mean trust and latent risk", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right")
    for i, (t, r) in enumerate(zip(trust_vals, risk_vals)):
        ax.annotate(f"{t:.3f}", xy=(i - width / 2, t), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=7)
        ax.annotate(f"{r:.3f}", xy=(i + width / 2, r), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=7)

    ax = axes[1]
    for vid, label, color in [
        ("V1_PhaseI_Baseline", "V1 Phase I", colors[0]),
        ("V2_PhaseI_Plus_ReviewTrust", "V2 +ReviewTrust", colors[1]),
        ("V3_PhaseI_Plus_MultimodalAuthenticity", "V3 +Multimodal", colors[2]),
        ("V4_Full_ConfidenceAware", "V4 Full CA", colors[3]),
    ]:
        vals = brand_table[f"{vid}__trust_score"].astype(float)
        ax.hist(vals, bins=20, density=True, histtype="step", linewidth=1.6, color=color, label=label)
    ax.set_title("Brand-level trust distribution (738 candidate brands)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Trust score")
    ax.set_ylabel("Density")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7.5)

    fig.suptitle("Experiment 4 - Trust distribution and top-10 trust/risk profile",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_TRUST_PATH, dpi=300)
    plt.close(fig)


def fmt(v, digits=4):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "n/a"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.{digits}f}"


def md_table(rows: pd.DataFrame) -> str:
    header = (
        "| Variant | NDCG@10 | Recall@10 | Precision@10 | RiskExposure@10 (%) | "
        "RiskReduction@10 (%) | Phase I-anchored exposure (%) | Mean trust@10 | Mean risk@10 |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for _, r in rows.iterrows():
        lines.append(
            f"| {r['name']} | {fmt(r['NDCG@10'])} | {fmt(r['Recall@10'])} | "
            f"{fmt(r['Precision@10'])} | {fmt(r['RiskExposure@10'], 2)} | "
            f"{fmt(r['RiskReduction@10'], 2)} | {fmt(r['PhaseIAnchoredRiskExposure@10'], 2)} | "
            f"{fmt(r['AverageTrust@10'])} | {fmt(r['MeanRisk@10'])} |"
        )
    return "\n".join(lines)


def main() -> int:
    global PHASE2_LOOKUP_FOR_TABLE

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cand, phase2, phase2_lookup = load_inputs()
    PHASE2_LOOKUP_FOR_TABLE = phase2_lookup
    catalog = pd.read_csv(CATALOG_PATH)

    # ---- Phase I baseline, using the cached Phase I trust table unchanged ----
    baseline_scored = compute_trust_aware_scores(cand, alpha=ALPHA, beta=BETA)
    baseline_topk = extract_topk_recommendations(
        baseline_scored, "trust_aware_score", "V1_PhaseI_Baseline", K
    )
    baseline_metrics = evaluate_topk_session_metrics(baseline_topk, k=K)

    # Purchase-only reference (untrusted relevance ranking, for risk-reduction reference)
    po_scored = compute_baseline_scores(baseline_scored, catalog_df=catalog, alpha=ALPHA)
    po_topk = extract_topk_recommendations(
        po_scored, "purchase_only_score", "PurchaseOnly_Reference", K
    )
    po_metrics = evaluate_topk_session_metrics(po_topk, k=K)

    # Verify exact reproduction of the saved Phase I Trust-Aware top-10 and metrics
    saved_topk = pd.read_csv(PHASE1_TOPK_PATH)
    key_cols = ["user_session", "product_id", "rank"]
    cmp = baseline_topk[key_cols].merge(
        saved_topk[key_cols], on=["user_session", "product_id", "rank"], how="outer", indicator=True
    )
    topk_mismatch = int((cmp["_merge"] != "both").sum())
    comp_table = pd.read_csv(PHASE1_COMPARISON_PATH)
    p1_row = comp_table.loc[comp_table["Model"] == "Trust-Aware (Proposed)"].iloc[0]
    baseline_verification = {
        "saved_phase1_topk_matches": topk_mismatch == 0,
        "saved_phase1_topk_mismatches": topk_mismatch,
        "baseline_NDCG@10_recomputed": float(baseline_metrics["NDCG@10"]),
        "baseline_NDCG@10_saved_phase1": float(p1_row["NDCG@10"]),
        "baseline_NDCG@10_plan_reference": PHASE1_NDCG10_EXACT,
        "baseline_NDCG@10_matches_saved": bool(
            abs(float(baseline_metrics["NDCG@10"]) - float(p1_row["NDCG@10"])) < 1e-6
        ),
        "baseline_NDCG@10_matches_plan": bool(
            abs(float(baseline_metrics["NDCG@10"]) - PHASE1_NDCG10) < 1e-4
        ),
        "baseline_Recall@10_recomputed": float(baseline_metrics["Recall@10"]),
        "baseline_Recall@10_saved_phase1": float(p1_row["Recall@10"]),
        "baseline_Precision@10_recomputed": float(baseline_metrics["Precision@10"]),
        "baseline_Precision@10_saved_phase1": float(p1_row["Precision@10"]),
        "baseline_HighRiskExposure@10_recomputed": float(
            baseline_metrics["HighRiskExposureRate@10 (%)"]
        ),
        "baseline_HighRiskExposure@10_saved_phase1": float(
            p1_row["HighRiskExposureRate@10 (%)"]
        ),
        "baseline_rows": int(len(baseline_topk)),
    }

    po_own_high = float(po_metrics["HighRiskExposureRate@10 (%)"])
    phase1_risk_by_brand = (
        cand.drop_duplicates("brand").set_index("brand")["risk_level"].astype(str).to_dict()
    )
    po_anchored_high = float(
        po_topk["brand"].map(phase1_risk_by_brand).eq("High").mean() * 100.0
    )
    baseline_mean_risk = float((1.0 - baseline_topk["trust_score"]).mean())
    baseline_ndcg = float(baseline_metrics["NDCG@10"])
    baseline_recall = float(baseline_metrics["Recall@10"])
    baseline_precision = float(baseline_metrics["Precision@10"])

    # ---- Build all four variants ----
    variant_outputs = {}
    metric_rows = []
    brand_tables = {}
    topk_frames = {}

    for spec in VARIANT_SPECS:
        vid = spec["id"]
        if vid == "V1_PhaseI_Baseline":
            topk = baseline_topk
            scored = baseline_scored
            brand_info = None
        else:
            brand_info = pd.DataFrame.from_dict(
                {b: resolve_brand_variant(b, phase2_lookup, vid) for b in cand["brand"].unique()},
                orient="index",
            ).rename_axis("brand").reset_index()
            variant_cand = apply_variant(cand, brand_info, vid)
            scored, topk = score_variant(variant_cand, vid)
            brand_info = brand_info.copy()
            brand_info["variant_id"] = vid

        metrics = compute_metrics(
            topk, vid, phase1_risk_by_brand, po_own_high, po_anchored_high,
            baseline_mean_risk, baseline_ndcg, baseline_recall, baseline_precision,
        )
        rows_for_table = {**spec, **metrics}
        metric_rows.append(rows_for_table)
        variant_outputs[vid] = {
            "metrics": metrics,
            "description": spec["description"],
            "brand_info": brand_info,
            "topk": topk,
            "scored": scored,
        }
        topk_frames[vid] = topk

    rows = pd.DataFrame(metric_rows)
    # friendly column order: keep all columns, put specs/metrics first
    ordered_cols = [
        "id", "short", "name", "description", "uses_behavior",
        "uses_sentiment_reputation", "uses_multimodal_review_risk",
        "confidence_aware_weights", "n_sessions", "n_slots",
        "NDCG@10", "Recall@10", "Precision@10", "HitRate@10",
        "RiskExposure@10", "RiskReduction@10",
        "PhaseIAnchoredRiskExposure@10", "AnchoredRiskReduction@10",
        "PhaseIAnchoredLowRiskShare@10", "ElevatedRiskExposure@10",
        "AverageTrust@10", "MeanRisk@10", "MeanConfidence@10",
        "NDCG@10_delta_vs_PhaseI", "Recall@10_delta_vs_PhaseI",
        "Precision@10_delta_vs_PhaseI", "MeanRiskReduction_vs_PhaseI@10",
        "LowTrustExposureRate@10", "high_risk_brand_slots",
        "phase1_anchored_high_risk_brand_slots", "top10_brands",
    ]
    rows = rows[ordered_cols]
    rows.to_csv(TABLE_PATH, index=False)

    # ---- Brand-level audit table ----
    brand_table = build_brand_scores_table(cand, phase2)
    brand_table.to_csv(VARIANT_BRANDS_PATH, index=False)

    # ---- Candidate evidence / coverage summary ----
    cand_unique = cand.drop_duplicates("brand")[["brand"]].copy()
    p2_meta = phase2[["brand", "scoring_status", "confidence", "evidence_coverage", "components"]].copy()
    p2_meta["group"] = p2_meta["components"].map(lambda c: (c or {}).get("group"))
    cand_meta = cand_unique.merge(
        p2_meta.drop(columns=["components"]), on="brand", how="left"
    )
    cand_meta["group"] = cand_meta["group"].fillna("unknown")
    phase1_scored_candidates = int(
        cand.drop_duplicates("brand")["scoring_status"].eq("scored").sum()
    )
    evidence_coverage = {
        "candidate_sessions": int(cand["user_session"].nunique()),
        "candidate_rows": int(len(cand)),
        "candidate_unique_brands": int(cand["brand"].nunique()),
        "candidate_phase1_scored_brands": phase1_scored_candidates,
        "candidate_phase2_scored_brands": int(cand_meta["scoring_status"].eq("phase2_scored").sum()),
        "candidate_phase2_fallback_brands": int(cand_meta["scoring_status"].eq("fallback").sum()),
        "candidate_unknown_brand": int(cand_meta["brand"].eq("unknown").sum()),
        "candidate_group_counts": {
            str(k): int(v) for k, v in cand_meta["group"].value_counts().items()
        },
        "candidate_brands_with_review_evidence": int(
            cand_meta["group"].isin(["behavior_and_review", "review_only"]).sum()
        ),
        "candidate_brands_full_four_source_evidence": int(
            cand_meta["group"].eq("behavior_and_review").sum()
        ),
        "candidate_brands_review_only": int(cand_meta["group"].eq("review_only").sum()),
        "candidate_brands_behavior_only": int(cand_meta["group"].eq("behavior_only").sum()),
        "stage5_brand_matching": {},
        "review_sample_coverage_note": (
            "Review evidence covers a small minority of candidate brands; missing review "
            "modalities are masked/explicitly excluded, never imputed as suspicious."
        ),
    }
    try:
        ev = pd.read_csv(PHASE2_EVIDENCE_PATH)
        mt = pd.read_csv(PHASE2_MATCHING_PATH)
        evidence_coverage["stage5_brand_matching"] = {
            "rees46_brands": int(len(ev)),
            "matched": int(ev["match_status"].eq("matched").sum()) if "match_status" in ev else None,
            "manual_review_required": int(ev["match_status"].eq("manual_review_required").sum())
            if "match_status" in ev else None,
            "unmatched": int(ev["match_status"].eq("unmatched").sum()) if "match_status" in ev else None,
            "matching_rows": int(len(mt)),
        }
    except Exception as exc:  # pragma: no cover - audit metadata only
        evidence_coverage["stage5_brand_matching"] = {"error": str(exc)}

    # ---- Top-10 exposure by brand/risk (small audit CSV) ----
    exposure_rows = []
    for vid, topk in topk_frames.items():
        tmp = topk.copy()
        tmp["phase1_risk_level"] = tmp["brand"].map(phase1_risk_by_brand)
        for brand, grp in tmp.groupby("brand"):
            exposure_rows.append({
                "variant_id": vid,
                "brand": brand,
                "slots": int(len(grp)),
                "variant_risk_level": str(grp["risk_level"].iloc[0]),
                "phase1_risk_level": str(grp["phase1_risk_level"].iloc[0]),
                "variant_trust": float(grp["trust_score"].iloc[0]),
                "phase1_high_anchored": bool(grp["phase1_risk_level"].iloc[0] == "High"),
                "variant_high": bool(grp["risk_level"].iloc[0] == "High"),
                "mean_rank": float(grp["rank"].mean()),
            })
    exposure_df = pd.DataFrame(exposure_rows).sort_values(
        ["variant_id", "slots", "brand"], ascending=[True, False, True]
    )
    exposure_df.to_csv(TOP10_EXPOSURE_PATH, index=False)

    # ---- Risk audit for relaxed brands ----
    relaxed = []
    for brand in ["lg", "huggies", "oppo"]:
        row_p2 = phase2.loc[phase2["brand"] == brand]
        row_p1 = cand.loc[cand["brand"] == brand]
        if row_p2.empty:
            continue
        r2 = row_p2.iloc[0]
        p1_risk = str(row_p1["risk_level"].iloc[0]) if not row_p1.empty else None
        entries = []
        for vid, topk in topk_frames.items():
            n = int((topk["brand"] == brand).sum())
            if n:
                entries.append({
                    "variant_id": vid,
                    "slots": n,
                    "mean_rank": float(topk.loc[topk["brand"] == brand, "rank"].mean()),
                    "variant_trust": float(topk.loc[topk["brand"] == brand, "trust_score"].iloc[0]),
                    "variant_risk_level": str(topk.loc[topk["brand"] == brand, "risk_level"].iloc[0]),
                })
        relaxed.append({
            "brand": brand,
            "phase1_risk_level": p1_risk,
            "phase2_risk_level": str(r2["risk_level"]),
            "phase2_trust": float(r2["trust_score"]),
            "phase2_confidence": float(r2["confidence"]),
            "phase2_review_count": int(
                json.loads(r2["component_json"]).get("counts", {}).get("n_reviews", 0)
            ),
            "top10_exposure_by_variant": entries,
        })

    risk_audit = {
        "purchase_only_reference": {
            "NDCG@10": float(po_metrics["NDCG@10"]),
            "Recall@10": float(po_metrics["Recall@10"]),
            "Precision@10": float(po_metrics["Precision@10"]),
            "RiskExposure@10": po_own_high,
            "PhaseIAnchoredRiskExposure@10": po_anchored_high,
        },
        "phase1_baseline_mean_risk@10": baseline_mean_risk,
        "phase1_baseline_own_label_exposure": float(rows.loc[rows["id"] == "V1_PhaseI_Baseline", "RiskExposure@10"].iloc[0]),
        "risk_exposure_definition": (
            "Percentage of top-10 slots whose brand is High risk under the variant's own risk "
            "band. Phase I-anchored exposure fixes Phase I risk labels as the reference so "
            "risk-band relaxations cannot hide exposure."
        ),
        "risk_reduction_definition": (
            "RiskReduction@10 = relative reduction in own-label High-risk exposure vs the "
            "untrusted Purchase-Only reference (7.18% High-risk exposure). The Phase I "
            "Trust-Aware baseline already has 0.00% own-label exposure, so there is no "
            "headroom vs that baseline; anchored exposure and mean risk are reported separately."
        ),
        "relaxed_brand_audit": relaxed,
        "top10_phase1_anchored_high_brands": {
            vid: {
                str(b): int(n) for b, n in topk.loc[
                    topk["brand"].map(phase1_risk_by_brand).eq("High"), "brand"
                ].value_counts().items()
            }
            for vid, topk in topk_frames.items()
        },
    }

    # ---- Protocol and limitations ----
    protocol = {
        "candidate_pool": "recommendation/data/recommendation_candidates.csv (frozen Phase I cache)",
        "sessions": int(cand["user_session"].nunique()),
        "candidate_rows": int(len(cand)),
        "candidate_brands": int(cand["brand"].nunique()),
        "train_or_retrain": "none; evaluation-only replay of frozen artifacts",
        "ranking_formula": "base_relevance * (1 + alpha * purchase_probability) * trust_score^beta * Psi(risk_level)",
        "alpha": ALPHA,
        "beta": BETA,
        "risk_penalties": RISK_PENALTIES,
        "top_k": K,
        "topk_slots": int(len(baseline_topk)),
        "relevance_ground_truth": (
            "candidate_pool.is_ground_truth_target (cart/purchase in session, else last viewed "
            "product); binary relevance per candidate"
        ),
        "evaluation_functions": (
            "recommendation.evaluation.evaluate_topk_session_metrics (unchanged Phase I "
            "implementation; Recall@10 is the Phase I session hit-based convention)"
        ),
        "confidence_role": (
            "Reliability weights enter the Stage 6 fusion formula (C_i proportional weights). "
            "The reported confidence column is not an additional ranking multiplier."
        ),
        "variants": [{k: v for k, v in s.items()} for s in VARIANT_SPECS],
        "limitations": [
            "No authenticity ground truth exists for Amazon All_Beauty; YelpCHI is the supervised "
            "label source (ground-truth proxy labels) and verified_purchase was never used as a label.",
            "Amazon image-branch supervision uses proxy pseudo-labels from a text teacher on a "
            "3,000-review sample; image/fusion proxy metrics are not comparable to YelpCHI ground truth.",
            "Brand linkage covers only 169 exact matches out of 1,746 REES46 brands (96 fuzzy "
            "suggestions withheld from fusion, 1,481 unmatched); only 77 of 738 candidate brands "
            "have any matched review evidence (47 four-source, 30 review-only).",
            "Dataset mismatch: Model 2 review evidence comes from YelpCHI + Amazon All_Beauty, "
            "while recommendation evaluation uses the REES46 clickstream candidate pool; cross-dataset "
            "brand and population mismatch limits generalisation claims.",
            "Single frozen 1,000-session candidate-pool replay; 2019-Oct.csv is absent, so the "
            "candidate pool cannot be regenerated here. Relevance targets are session-level cart/"
            "purchase/last-view proxies, and Recall@10 follows the Phase I hit-based convention.",
            "Phase II brand trust has no independent brand-level trust ground truth; Experiment 2 is "
            "an agreement benchmark against Phase I behavioural risk (proxy target), not validation.",
            "RiskExposure@10 uses own-label High risk and is sensitive to risk-band relaxation; "
            "Phase I-anchored exposure and mean risk@10 are therefore reported alongside it.",
            "V2/V3 are evaluation-only equal-weight ablations, not deployed models; the deployed "
            "model remains frozen Formula_ConfidenceAware_Fusion_v1 (V4).",
        ],
    }

    report_json = {
        "stage": "Stage11_RecEvaluation",
        "experiment": "Experiment4_RecommendationPerformance",
        "generated_by": "phase2_eval/src/eval_recommendation.py",
        "protocol": protocol,
        "baseline_verification": baseline_verification,
        "results": json.loads(rows.to_json(orient="records", double_precision=15)),
        "evidence_coverage": evidence_coverage,
        "risk_audit": risk_audit,
        "artifacts": {
            "table_csv": str(TABLE_PATH),
            "report_md": str(REPORT_MD_PATH),
            "report_json": str(REPORT_JSON_PATH),
            "variant_brand_scores_csv": str(VARIANT_BRANDS_PATH),
            "topk_exposure_csv": str(TOP10_EXPOSURE_PATH),
            "figures": [str(FIG_RELEVANCE_PATH), str(FIG_RISK_PATH), str(FIG_TRUST_PATH)],
        },
    }
    REPORT_JSON_PATH.write_text(json.dumps(report_json, indent=2, default=str), encoding="utf-8")

    # ---- Plots ----
    plot_relevance(rows, baseline_ndcg)
    plot_risk(rows, po_own_high, po_anchored_high)
    plot_trust(rows, brand_table)

    # ---- Markdown report ----
    row_by_id = {r["id"]: r for _, r in rows.iterrows()}
    v1 = row_by_id["V1_PhaseI_Baseline"]
    v2 = row_by_id["V2_PhaseI_Plus_ReviewTrust"]
    v3 = row_by_id["V3_PhaseI_Plus_MultimodalAuthenticity"]
    v4 = row_by_id["V4_Full_ConfidenceAware"]
    top10_anchor = risk_audit["top10_phase1_anchored_high_brands"]
    relaxed_lines = []
    for entry in relaxed:
        exp = "; ".join(
            f"{e['variant_id']}: {e['slots']} slots" for e in entry["top10_exposure_by_variant"]
        ) or "none"
        relaxed_lines.append(
            f"| {entry['brand']} | {entry['phase1_risk_level']} -> {entry['phase2_risk_level']} | "
            f"{entry['phase2_trust']:.4f} | {entry['phase2_confidence']:.4f} | "
            f"{entry['phase2_review_count']} | {exp} |"
        )
    md = f"""# Stage 11 - Experiment 4: Recommendation Performance Evaluation

**Generated by:** `phase2_eval/src/eval_recommendation.py`
**Report JSON:** `phase2_eval/reports/experiment4_report.json`
**Table CSV:** `phase2_eval/reports/experiment4_table.csv`

## 1. Goal and protocol

Experiment 4 evaluates whether Phase II trust evidence changes recommendation relevance and
risk exposure on the frozen Phase I benchmark candidate pool. Four trust variants are replayed
through the **unchanged Phase I ranking formula** (no Phase I model file is modified):

- Candidate pool: **{protocol['sessions']:,} sessions**, **{protocol['candidate_rows']:,} candidate rows**,
  **{protocol['candidate_brands']:,} unique brands** from `recommendation/data/recommendation_candidates.csv`
  (frozen Phase I cache; `2019-Oct.csv` is absent, so the pool is replayed rather than regenerated).
- Ranking: `score = base_relevance * (1 + alpha * purchase_probability) * trust_score^beta * Psi(risk_level)`
  with `alpha={ALPHA}`, `beta={BETA}`, `Psi={RISK_PENALTIES}`, Top-10 per session
  ({protocol['topk_slots']:,} slots total).
- Relevance target: `is_ground_truth_target` from the candidate cache (cart/purchase in session,
  else last viewed product); binary relevance. **Recall@10 is the Phase I hit-based convention**
  (a session contributes 1 when any target appears in Top-10), matching the Phase I comparison table.
- Metrics are computed with the existing `recommendation.evaluation.evaluate_topk_session_metrics`.
- **Relevance and risk are reported separately**; no claim is made that higher trust necessarily
  improves relevance, or that higher relevance implies lower risk.
- `RiskExposure@10` = percentage of Top-10 slots whose brand is **High risk under that variant's
  own risk band** (same convention as Phase I `HighRiskExposureRate@10`).
- `RiskReduction@10` = relative reduction in own-label High-risk exposure versus the **untrusted
  Purchase-Only reference** ({po_own_high:.2f}%). The Phase I Trust-Aware baseline already has
  **0.00%** own-label exposure, so it has no headroom; relative reduction vs that baseline is
  therefore not defined. To prevent risk-band relabeling from hiding exposure, the table also
  reports **Phase I-anchored High-risk exposure** (fixed Phase I `risk_level` labels as reference)
  and **MeanRisk@10 = mean(1 - trust_score)** among Top-10 slots.

### Baseline verification

| Check | Value |
|---|---:|
| Recomputed Phase I NDCG@10 | {baseline_verification['baseline_NDCG@10_recomputed']:.6f} |
| Saved Phase I NDCG@10 | {baseline_verification['baseline_NDCG@10_saved_phase1']:.6f} |
| Plan reference NDCG@10 | {PHASE1_NDCG10:.4f} |
| Saved Phase I top-10 rows reproduced | {baseline_verification['saved_phase1_topk_matches']} ({baseline_verification['saved_phase1_topk_mismatches']} mismatches) |
| Recomputed Phase I Recall@10 | {baseline_verification['baseline_Recall@10_recomputed']:.4f} |
| Recomputed Phase I Precision@10 | {baseline_verification['baseline_Precision@10_recomputed']:.4f} |
| Phase I High-risk exposure@10 | {baseline_verification['baseline_HighRiskExposure@10_recomputed']:.2f}% |

## 2. Variant definitions

| Variant | Trust construction | Confidence-aware weights | Deployed? |
|---|---|---|---:|---|
| **V1 Phase I baseline** | Cached Phase I behavioural trust + Phase I fallbacks | No | Phase I |
| **V2 +ReviewTrust** | Equal-weight mean of available **behaviour + sentiment + reputation** risks; trust = 1 - mean risk; excludes multimodal `review_risk`; explicit Phase I/predefined fallbacks | No | Evaluation ablation only |
| **V3 +Multimodal** | Equal-weight mean of **all four** available risks (adds Model 2 multimodal `review_risk`); trust = 1 - mean risk; explicit fallbacks | No | Evaluation ablation only |
| **V4 Full CA** | Frozen Stage 6 `Formula_ConfidenceAware_Fusion_v1`: reliability-proportional weights over all available sources, confidence/coverage reported, explicit zero-confidence fallbacks | Yes (source reliability weights) | **Yes (frozen Phase II table)** |

V2/V3 skip missing modalities rather than imputing them as suspicious; if no signal is available
they use the same explicit fallback policy as Phase I. V4 uses the frozen
`brand_trust_phase2.csv` values directly (fallback rows 0.75 / confidence 0; `unknown` 0.50).
The reported confidence and coverage are not an extra ranking multiplier in any variant.
Risk bands for V2/V3 use the Stage 6 thresholds: trust > 0.67 -> Low, trust <= 0.33 -> High,
else Medium.

## 3. Main results (Top-10, {protocol['sessions']:,} sessions)

{md_table(rows)}

### Relevance

- Phase I baseline reproduces **NDCG@10 = {v1['NDCG@10']:.6f}** (plan reference 0.6078),
  Recall@10 = {v1['Recall@10']:.4f}, Precision@10 = {v1['Precision@10']:.4f}.
- V2 +ReviewTrust: NDCG@10 = {v2['NDCG@10']:.6f} ({v2['NDCG@10_delta_vs_PhaseI']:+.6f} vs baseline),
  Recall@10 = {v2['Recall@10']:.4f}, Precision@10 = {v2['Precision@10']:.4f}.
- V3 +Multimodal: NDCG@10 = {v3['NDCG@10']:.6f} ({v3['NDCG@10_delta_vs_PhaseI']:+.6f}),
  Recall@10 = {v3['Recall@10']:.4f}, Precision@10 = {v3['Precision@10']:.4f}.
- V4 Full Confidence-Aware: NDCG@10 = {v4['NDCG@10']:.6f} ({v4['NDCG@10_delta_vs_PhaseI']:+.6f}),
  Recall@10 = {v4['Recall@10']:.4f}, Precision@10 = {v4['Precision@10']:.4f}.
- All three Phase II variants improve relevance slightly over the Phase I baseline on this
  benchmark, but the full V4 is **not** the best NDCG variant (V3 is higher by
  {v3['NDCG@10'] - v4['NDCG@10']:+.4f}); V4 has the highest HitRate@10 / Precision@10.
  Differences are small on 1,000 sessions and are not evidence that extra complexity
  monotonically improves relevance.

### Risk (separate from relevance)

- Own-label High-risk exposure@10 is **0.00%** for all four variants, so
  `RiskReduction@10 = 100.00%` against the untrusted Purchase-Only reference
  ({po_own_high:.2f}% exposure). The Phase I Trust-Aware baseline already sits at 0.00%,
  so this metric saturates; it does **not** demonstrate additional risk reduction by Phase II.
- Phase I-anchored High-risk exposure@10 is **{v1['PhaseIAnchoredRiskExposure@10']:.2f}%** for V1,
  **{v2['PhaseIAnchoredRiskExposure@10']:.2f}%** for V2, **{v3['PhaseIAnchoredRiskExposure@10']:.2f}%**
  for V3 and **{v4['PhaseIAnchoredRiskExposure@10']:.2f}%** for V4. The non-zero values come from
  Phase II risk-band relaxations (primarily `oppo`, plus `huggies`) that let brands labelled High
  under Phase I enter Top-10 under Phase II; no Phase II-labelled High-risk brand enters Top-10.
  Anchored exposure reduction vs the untrusted reference is
  {v2['AnchoredRiskReduction@10']:.2f}% (V2), {v3['AnchoredRiskReduction@10']:.2f}% (V3),
  {v4['AnchoredRiskReduction@10']:.2f}% (V4).
- Mean risk@10 (`1 - trust_score`) is {v1['MeanRisk@10']:.4f} for V1 vs
  {v2['MeanRisk@10']:.4f} (V2), {v3['MeanRisk@10']:.4f} (V3), {v4['MeanRisk@10']:.4f} (V4);
  relative to Phase I baseline, V4 changes mean risk by
  {v4['MeanRiskReduction_vs_PhaseI@10']:+.2f}%. The small relevance gain therefore does **not**
  translate into a lower average latent-risk profile; risk conclusions are reported separately.

### Top-10 exposure to Phase I High-risk brands

| Variant | Phase I High-risk brand slots (of 10,000) | Brands |
|---|---:|---|
| V1 Phase I Baseline | {v1['phase1_anchored_high_risk_brand_slots']} | {json.dumps(top10_anchor['V1_PhaseI_Baseline'])} |
| V2 +ReviewTrust | {v2['phase1_anchored_high_risk_brand_slots']} | {json.dumps(top10_anchor['V2_PhaseI_Plus_ReviewTrust'])} |
| V3 +Multimodal | {v3['phase1_anchored_high_risk_brand_slots']} | {json.dumps(top10_anchor['V3_PhaseI_Plus_MultimodalAuthenticity'])} |
| V4 Full CA | {v4['phase1_anchored_high_risk_brand_slots']} | {json.dumps(top10_anchor['V4_Full_ConfidenceAware'])} |

### Relaxed-brand audit (Stage 9 carry-over)

| Brand | Phase I -> Phase II band | Phase II trust | Phase II confidence | Reviews | Top-10 exposure |
|---|---|---:|---:|---:|---|
{chr(10).join(relaxed_lines)}

## 4. Evidence coverage in the candidate pool

| Evidence group | Candidate brands |
|---|---:|
| `behavior_and_review` (4 sources) | {evidence_coverage['candidate_brands_full_four_source_evidence']} |
| `review_only` (review + sentiment + reputation) | {evidence_coverage['candidate_brands_review_only']} |
| `behavior_only` (Phase I behaviour only) | {evidence_coverage['candidate_brands_behavior_only']} |
| Phase II fallback (no behavioural or matched review evidence) | {evidence_coverage['candidate_phase2_fallback_brands']} |
| `unknown` | {evidence_coverage['candidate_unknown_brand']} |
| **Any matched review evidence** | **{evidence_coverage['candidate_brands_with_review_evidence']} / {evidence_coverage['candidate_unique_brands']}** |

Stage 5 brand matching: {evidence_coverage['stage5_brand_matching']}. The full review score table
covers 694,252 Amazon reviews but only 11,828 scores (1.70%) belong to the 169 exact-matched
REES46 brands; 96 fuzzy suggestions remain withheld for manual review and 1,481 brands are
unmatched (not fused). Missing review modalities are masked, never imputed as suspicious.

## 5. Limitations

1. **Proxy labels, not authenticity ground truth.** Amazon All_Beauty has no authenticity labels;
   YelpCHI `training_data.csv` supplies the supervised proxy labels. `verified_purchase` is never
   used as a label. The image branch is weakly supervised on a 3,000-review Amazon sample with
   text-teacher pseudo-labels; those proxy metrics are not comparable to YelpCHI ground truth.
2. **Coverage and matching.** Only 169/1,746 REES46 brands are exact-matched to Amazon review
   evidence (96 fuzzy withheld, 1,481 unmatched); only 77/738 candidate brands have any matched
   review evidence (47 four-source, 30 review-only). Review evidence is thin for most brands, so
   Phase II behaves close to Phase I for the majority of candidate brands and confidence is low
   for behaviour-only brands.
3. **Dataset mismatch.** Model 2 is trained/evaluated on YelpCHI and Amazon All_Beauty; Phase I
   recommendation candidates and purchase intent come from the REES46 clickstream sample. Brand
   populations, time periods and domains differ, so results may not transfer to other categories
   or live traffic.
4. **Cached benchmark replay.** `2019-Oct.csv` is absent (gitignored), so Experiment 4 replays the
   frozen 1,000-session Phase I candidate pool; it cannot regenerate candidates from raw
   clickstream here. Relevance labels are session-level cart/purchase/last-view proxies, and
   Recall@10 follows Phase I's hit-based convention rather than full-recall accounting.
5. **No independent brand-trust ground truth.** Experiment 2 is an agreement benchmark against
   Phase I elevated behavioural risk (proxy target), not independent validation.
6. **Risk metric saturation and band relaxation.** The Phase I Trust-Aware baseline already has
   0.00% own-label High-risk exposure@10, so RiskReduction@10 vs untrusted is 100% for all
   variants and is not evidence of incremental improvement. Phase II relaxes `lg`, `huggies` and
   `oppo` bands (zero tightenings), creating small Phase I-anchored exposure; `oppo` and `lg`
   relaxations are provisional under the confidence support rule (Stage 9). Mean risk@10 does
   not improve. These facts are reported rather than hidden.
7. **Evaluation-only ablations.** V2/V3 use simple equal-weight fusion to isolate review trust and
   multimodal authenticity contributions; they are not deployed. The deployed model is the frozen
   Stage 6 `Formula_ConfidenceAware_Fusion_v1` (V4), whose confidence is part of fusion weights
   and trust reporting, not a separate ranking multiplier.
8. **No training or retuning on the evaluation target.** All variants are replayed with the
   unchanged Phase I ranking hyperparameters (`alpha=1`, `beta=1`, risk penalties 1.00/0.75/0.20).
   No hyperparameter was tuned on Experiment 4 results.

## 6. Figures and artifacts

- Relevance metrics: `{FIG_RELEVANCE_PATH.name}` (`{FIG_RELEVANCE_PATH}`)
- Risk exposure (own-label and Phase I-anchored): `{FIG_RISK_PATH.name}`
- Trust distribution and Top-10 trust/risk profile: `{FIG_TRUST_PATH.name}`
- Main table: `{TABLE_PATH}`; full JSON: `{REPORT_JSON_PATH}`
- Brand-level variant scores: `{VARIANT_BRANDS_PATH}`
- Top-10 brand exposure audit: `{TOP10_EXPOSURE_PATH}`

![Relevance metrics]({FIG_RELEVANCE_PATH.name})

![Risk exposure]({FIG_RISK_PATH.name})

![Trust distribution]({FIG_TRUST_PATH.name})
"""
    REPORT_MD_PATH.write_text(md, encoding="utf-8")

    print(f"[exp4] wrote {TABLE_PATH}")
    print(f"[exp4] wrote {REPORT_MD_PATH}")
    print(f"[exp4] wrote {REPORT_JSON_PATH}")
    print(f"[exp4] V1 NDCG@10={baseline_verification['baseline_NDCG@10_recomputed']:.6f} "
          f"(saved match={baseline_verification['baseline_NDCG@10_matches_saved']}, "
          f"topk mismatches={topk_mismatch})")
    print(rows[["id", "NDCG@10", "Recall@10", "Precision@10", "RiskExposure@10",
                "RiskReduction@10", "PhaseIAnchoredRiskExposure@10",
                "AverageTrust@10", "MeanRisk@10"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
