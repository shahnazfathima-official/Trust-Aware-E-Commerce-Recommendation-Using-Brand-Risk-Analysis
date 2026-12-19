# ============================================================
# phase2_eval/src/log_stage11.py
# Append Stage 11 Experiment 4 rows to the shared experiment log.
# Idempotent: existing Stage11_RecEvaluation rows are removed first.
# ============================================================

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LOG_PATH = REPO_ROOT / "phase2_eval" / "reports" / "experiment_log.csv"
TABLE_PATH = REPO_ROOT / "phase2_eval" / "reports" / "experiment4_table.csv"

COLUMNS = [
    "experiment", "stage", "model", "dataset", "split",
    "accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc",
    "ece", "brier", "notes",
]

NULL_METRICS = {
    "accuracy": None, "f1": None, "pr_auc": None, "roc_auc": None,
    "ece": None, "brier": None,
}


def main() -> int:
    table = pd.read_csv(TABLE_PATH)
    rows = []
    for _, r in table.iterrows():
        rows.append({
            "experiment": "Experiment4_RecommendationPerformance",
            "stage": "Stage11_RecEvaluation",
            "model": str(r["id"]),
            "dataset": "REES46 Phase I benchmark candidate pool (1,000 sessions, 29,566 rows, 738 brands)",
            "split": "Top-10 replay; relevance and risk reported separately",
            **NULL_METRICS,
            "precision": float(r["Precision@10"]),
            "recall": float(r["Recall@10"]),
            "notes": (
                f"Variant={r['name']}; NDCG@10={float(r['NDCG@10']):.6f} "
                f"(delta vs Phase I {float(r['NDCG@10_delta_vs_PhaseI']):+.6f}); "
                f"HitRate@10={float(r['HitRate@10']):.4f}; "
                f"RiskExposure@10={float(r['RiskExposure@10']):.2f}% own-label "
                f"(RiskReduction@10={float(r['RiskReduction@10']):.2f}% vs untrusted Purchase-Only 7.18%); "
                f"PhaseIAnchoredRiskExposure@10={float(r['PhaseIAnchoredRiskExposure@10']):.2f}%; "
                f"MeanTrust@10={float(r['AverageTrust@10']):.4f}; "
                f"MeanRisk@10={float(r['MeanRisk@10']):.4f}; "
                f"confidence-aware weights={bool(r['confidence_aware_weights'])}; "
                "Phase I model code unchanged; baseline NDCG@10 0.6078 reproduced exactly; "
                "limitations: proxy labels, 169/1746 matched brands, YelpCHI/Amazon vs REES46 dataset mismatch."
            ),
        })

    log = pd.read_csv(LOG_PATH)
    before = len(log)
    log = log[log["stage"] != "Stage11_RecEvaluation"]
    dropped = before - len(log)
    rows_df = pd.DataFrame(rows)[COLUMNS]
    out = pd.concat([log, rows_df], ignore_index=True)
    out.to_csv(LOG_PATH, index=False)

    print(f"[log] was {before} rows, dropped {dropped} stale Stage11 rows, now {len(out)} rows")
    print(f"[log] Stage11_RecEvaluation rows: {int((out['stage'] == 'Stage11_RecEvaluation').sum())}")
    dup = out.duplicated(subset=["experiment", "stage", "model", "split"]).sum()
    print(f"[log] duplicate keys: {int(dup)}")
    exp_counts = out["experiment"].value_counts().to_dict()
    print(f"[log] experiments: {exp_counts}")
    return 0 if dup == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
