# ============================================================
# review-authenticity/src/stage4_report.py
# Compiles the Experiment 1 ablation table, Stage 4 summary and gate
# verification from experiment_log.csv and Stage 4 artifacts.
# ============================================================

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402

LOG_PATH = cfg.WORKSPACE_ROOT / "phase2_eval" / "reports" / "experiment_log.csv"

ABLATION_SPEC = [
    ("1. TF-IDF + SVM (best single-modality text baseline)", "Stage2_TextBaseline", "TFIDF_Char_LinearSVC_Calibrated", "ground truth (YelpCHI held-out test)"),
    ("2. BERT-only (MiniLM frozen embeddings)", "Stage4_Ablation", "BERT_Only_MiniLM_Frozen", "ground truth (YelpCHI held-out test)"),
    ("3. Image-only (EfficientNet-B0, weakly supervised)", "Stage4_Ablation", "Image_Only_EfficientNet_B0_ProxyLabels", "proxy pseudo-labels (Amazon 3k image sample)"),
    ("4. Text + image fusion", "Stage4_Ablation", "Text_Image_Fusion_ProxyLabels", "proxy pseudo-labels (Amazon 3k image sample)"),
    ("5. Text + image + rating/consistency", "Stage4_Ablation", "Text_Image_Rating_Fusion_ProxyLabels", "proxy pseudo-labels (Amazon 3k image sample)"),
    ("6. Proposed: reliability-aware multimodal fusion", "Stage4_Fusion", "Proposed_ReliabilityAware_Multimodal_Fusion", "ground truth (YelpCHI held-out test)"),
]


def main() -> None:
    log = pd.read_csv(LOG_PATH)
    rows = []
    missing = []
    for label, stage, model, protocol in ABLATION_SPEC:
        sub = log[(log["stage"] == stage) & (log["model"] == model)]
        if len(sub) == 0:
            missing.append(f"{stage}/{model}")
            continue
        r = sub.iloc[-1]
        rows.append(
            {
                "ablation": label,
                "model": model,
                "dataset": r["dataset"],
                "split": r["split"],
                "label_protocol": protocol,
                "accuracy": r["accuracy"],
                "precision": r["precision"],
                "recall": r["recall"],
                "f1": r["f1"],
                "pr_auc": r["pr_auc"],
                "roc_auc": r["roc_auc"],
                "ece": r["ece"],
                "brier": r["brier"],
                "notes": r["notes"],
            }
        )
    ablation = pd.DataFrame(rows)
    ablation.to_csv(cfg.REPORTS_DIR / "stage4_experiment1_ablation.csv", index=False)
    phase2_ablation = cfg.WORKSPACE_ROOT / "phase2_eval" / "reports" / "experiment1_ablation.csv"
    ablation.to_csv(phase2_ablation, index=False)

    calib_path = cfg.REPORTS_DIR / "stage4_calibration_report.json"
    calib = json.loads(calib_path.read_text(encoding="utf-8")) if calib_path.exists() else {}
    img_path = cfg.REPORTS_DIR / "stage4_image_branch_report.json"
    img = json.loads(img_path.read_text(encoding="utf-8")) if img_path.exists() else {}
    score_path = cfg.REPORTS_DIR / "stage4_review_scores_summary.json"
    scores = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else {}

    # Gate checks
    baseline = ablation.loc[ablation["model"] == "TFIDF_Char_LinearSVC_Calibrated"]
    proposed = ablation.loc[ablation["model"] == "Proposed_ReliabilityAware_Multimodal_Fusion"]
    gate_pr = bool(len(baseline) and len(proposed) and proposed.iloc[0]["pr_auc"] > baseline.iloc[0]["pr_auc"])
    gate_ece = bool(len(proposed) and proposed.iloc[0]["ece"] < 0.05)
    gate_rows = len(missing) == 0 and len(ablation) == len(ABLATION_SPEC)
    gate_scores = cfg.REVIEW_SCORES_PATH.exists()

    lines = [
        "# Stage 4 - Model 2: Reliability-Aware Multimodal Fusion & Calibration",
        "",
        "## Experiment 1 - Review authenticity ablation",
        "",
        "| # | Model | Label protocol | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in ablation.iterrows():
        lines.append(
            f"| {r['ablation']} | {r['model']} | {r['label_protocol']} | {r['accuracy']} | {r['precision']} | {r['recall']} | "
            f"{r['f1']} | {r['pr_auc']} | {r['roc_auc']} | {r['ece']} | {r['brier']} |"
        )
    if missing:
        lines += ["", f"**Missing ablation rows:** {', '.join(missing)}"]
    lines += [
        "",
        "### Protocol caveats (important)",
        "- Rows 1, 2 and 6 are evaluated on the YelpCHI held-out test split with ground-truth labels. YelpCHI has no user-uploaded "
        "images, so the image branch is masked off there; row 6 measures text + rating + rating-sentiment consistency under the "
        "modality-presence mask.",
        "- Amazon Reviews 2023 All_Beauty has no authenticity ground-truth labels. Rows 3-5 are evaluated on the deterministic "
        "3,000-review image sample using **proxy pseudo-labels** from the char TF-IDF+SVM teacher (top 13.23% score quantile = "
        "YelpCHI spam prevalence). They are a signal-complementarity check only and are **not comparable** to the ground-truth rows.",
        "- `verified_purchase` is never used as an authenticity label. No product/brand labels are used as labels.",
        "- Image-only/fusion-proxy rows use the word TF-IDF LogReg as the text component (not the char teacher) to reduce direct "
        "label circularity, but the proxy labels remain text-teacher derived and should be read conservatively.",
        "",
        "## Calibration",
    ]
    if calib:
        lines += [
            f"- Method: **{calib['calibration_method']}** on YelpCHI validation calibration half (n={calib['n_val_cal']:,}); test n={calib['n_test']:,}",
            f"- Test ECE: {calib['ece_before']} -> **{calib['ece_after']}** (improvement {calib['ece_improvement']})",
            f"- Test Brier: {calib['brier_before']} -> **{calib['brier_after']}** (improvement {calib['brier_improvement']})",
            f"- Calibrated threshold: {calib['threshold_calibrated']}",
        ]
    lines += ["", "## Image branch (weak supervision on Amazon image sample)"]
    if img:
        lines += [
            f"- Sample: {img['sample_reviews']:,} reviews / {img['images']:,} EfficientNet-B0 embeddings (1280-d, PCA {cfg.IMAGE_PCA_DIM if hasattr(cfg,'IMAGE_PCA_DIM') else 64})",
            f"- Proxy label rule: {img['proxy_label_definition']} ({img['proxy_positives']} positives)",
            f"- Image-only OOF metrics (calibrated): PR-AUC={img['image_only_oof_metrics']['pr_auc']}, "
            f"ROC-AUC={img['image_only_oof_metrics']['roc_auc']}, F1={img['image_only_oof_metrics']['f1']}, ECE={img['image_only_oof_metrics']['ece']}",
            f"- Estimated image reliability `r_img` = 2*AUC-1 = {img['image_reliability_r_img']}",
            f"- {img['caveat']}",
        ]
    lines += ["", "## Per-review scores"]
    if scores:
        lines += [
            f"- `review_scores.csv`: {scores['rows_deduplicated']:,} rows ({scores['duplicates_removed']:,} exact duplicate raw records removed)",
            f"- Risk mean/median/q95: {scores['review_risk']['mean']} / {scores['review_risk']['median']} / {scores['review_risk']['q95']}",
            f"- High risk >= 0.5: {scores['review_risk']['high_risk_ge_0.5']:,}; at threshold {scores['review_risk']['threshold']}: {scores['review_risk']['high_risk_ge_threshold']:,}",
            f"- Confidence mean/median: {scores['review_confidence']['mean']} / {scores['review_confidence']['median']}",
            f"- Coverage: c_rs={scores['coverage']['c_rs_available']:,}, c_ir={scores['coverage']['c_ir_available']:,}, "
            f"c_ti={scores['coverage']['c_ti_available']:,}, image branch active={scores['coverage']['image_branch_active']:,}",
        ]
    lines += [
        "",
        "## Gate verification",
        f"- Proposed beats best single-modality baseline on PR-AUC: **{'PASS' if gate_pr else 'FAIL'}**"
        + (f" ({proposed.iloc[0]['pr_auc']} vs {baseline.iloc[0]['pr_auc']})" if len(proposed) and len(baseline) else ""),
        f"- Calibrated ECE < 0.05: **{'PASS' if gate_ece else 'FAIL'}**"
        + (f" (ECE={proposed.iloc[0]['ece']})" if len(proposed) else ""),
        f"- All 6 ablation rows logged: **{'PASS' if gate_rows else 'FAIL'}**",
        f"- `review_scores.csv` produced: **{'PASS' if gate_scores else 'FAIL'}**",
        f"- Overall Stage 4 gate: **{'PASS' if (gate_pr and gate_ece and gate_rows and gate_scores) else 'FAIL'}**",
    ]
    md = "\n".join(lines)
    (cfg.REPORTS_DIR / "stage4_summary.md").write_text(md, encoding="utf-8")
    (cfg.REPORTS_DIR / "stage4_summary.json").write_text(
        json.dumps(
            {
                "ablation_rows": rows,
                "missing_rows": missing,
                "calibration": calib,
                "image_branch": img,
                "review_scores": scores,
                "gate": {
                    "pr_auc_improves_over_baseline": gate_pr,
                    "ece_lt_0.05": gate_ece,
                    "all_ablation_rows_logged": gate_rows,
                    "review_scores_exist": gate_scores,
                    "pass": bool(gate_pr and gate_ece and gate_rows and gate_scores),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(md)


if __name__ == "__main__":
    main()
