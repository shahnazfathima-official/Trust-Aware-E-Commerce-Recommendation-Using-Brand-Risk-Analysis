# ============================================================
# phase2_eval/src/log_stage9.py
# Append Stage 9 integration rows to the shared experiment log.
# Idempotent: existing Stage9_Integration rows are removed first.
# ============================================================

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LOG_PATH = REPO_ROOT / "phase2_eval" / "reports" / "experiment_log.csv"
GATE_PATH = REPO_ROOT / "phase2_eval" / "reports" / "stage9_gate.json"

COLUMNS = [
    "experiment", "stage", "model", "dataset", "split",
    "accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc",
    "ece", "brier", "notes",
]


def main() -> int:
    gate = json.loads(GATE_PATH.read_text(encoding="utf-8"))
    res = gate["trust_resolution"]
    fb = gate["fallback_rank_comparison"]
    smoke = gate["backend_smoke"]
    frozen = gate["frozen_artifacts"]

    rows = [
        {
            "experiment": "Integration_BackendTrustResolution",
            "stage": "Stage9_Integration",
            "model": "Phase2_Trust_Adapter_v1",
            "dataset": "brand_trust_phase2.csv -> backend.get_brand_trust",
            "split": f"{res['catalog_brands']} catalog brands; 3-tier precedence phase2->phase1->fallback",
            **{k: None for k in ("accuracy", "precision", "recall", "f1", "pr_auc",
                                 "roc_auc", "ece", "brier")},
            "notes": (
                f"Phase II table sha256={frozen['phase2_trust_sha256_prefix']} "
                f"({frozen['phase2_shape'][0]} brands, {frozen['phase2_scored']} scored / "
                f"{frozen['phase2_fallback']} fallback). Resolution changed for "
                f"{res['catalog_brands_changed_vs_phase1']} catalog brands "
                f"({res['catalog_brands_newly_scored_review_only']} review-only brands newly scored); "
                f"{res['fallback_brands_identical_to_phase1']} fallback brands byte-identical to Phase I. "
                f"penalty_multiplier re-derived from RISK_PENALTIES via risk_level ("
                f"{'consistent' if frozen['penalty_matches_risk_band'] else 'INCONSISTENT'}). "
                "Legacy keys preserved; additive confidence/components/scoring_status/trust_source."
            ),
        },
        {
            "experiment": "Integration_BackendTrustResolution",
            "stage": "Stage9_Integration",
            "model": "Phase2_Trust_Adapter_v1__fallback_invariance",
            "dataset": "recommendation/data/product_catalog.csv brands",
            "split": f"{fb['fallback_brands_checked']} fallback brands",
            **{k: None for k in ("accuracy", "precision", "recall", "f1", "pr_auc",
                                 "roc_auc", "ece", "brier")},
            "notes": (
                "Gate item 'rank comparison unchanged for fallback brands': every fallback brand's "
                "ranking inputs (trust_score, penalty_multiplier, risk_level) identical to Phase I "
                f"behaviour; violations={len(fb['fallback_inputs_violations'])}. "
                "unknown->0.50/psi0.75, unscored->0.75/psi0.75 unchanged."
            ),
        },
        {
            "experiment": "Integration_BackendTrustResolution",
            "stage": "Stage9_Integration",
            "model": "Phase2_Trust_Adapter_v1__api_regression",
            "dataset": "FastAPI live routes (health, brand-trust, reviews, recommendations, session-state, rank-comparison, catalog)",
            "split": "44-check smoke suite on random free port",
            **{k: None for k in ("accuracy", "precision", "recall", "f1", "pr_auc",
                                 "roc_auc", "ece", "brier")},
            "notes": (
                f"{smoke['summary']}; exit={smoke['exit_code']}. "
                "/api/recommendations row keys unchanged (display-only fields, no trust_score exposed). "
                "Schema additive only; Phase I validation suite 71/73 with the same 2 pre-existing "
                "failures caused by absent raw 2019-Oct.csv."
            ),
        },
        {
            "experiment": "Integration_BackendTrustResolution",
            "stage": "Stage9_Integration",
            "model": "Phase2_Trust_Adapter_v1__risk_band_audit",
            "dataset": "765 Phase I brands with Phase II re-scoring",
            "split": "3 risk-band changes out of 765 (relaxations=3, tightenings=0)",
            **{k: None for k in ("accuracy", "precision", "recall", "f1", "pr_auc",
                                 "roc_auc", "ece", "brier")},
            "notes": (
                "Risk band relaxed for lg (Medium->Low, conf 0.4209), huggies (High->Medium, conf 0.7741, "
                "68 reviews) and oppo (High->Medium, conf 0.3574, 2 reviews). Relaxation multiplies the "
                "ranking penalty 0.2->0.75 (3.75x). Exposed additively via risk_band_changed_vs_phase1 / "
                "risk_band_relaxed_vs_phase1 / risk_band_relaxation_provisional (threshold 0.60) and "
                "risk_band_note. oppo and lg flagged provisional; huggies well supported. Model policy "
                "left frozen (no Stage 6/7 artifact change). Stage 10 must render a provisional badge. "
                "High-risk top-10 exposure remains 0.0000% over 1000 replayed sessions."
            ),
        },
    ]

    log = pd.read_csv(LOG_PATH)
    before = len(log)
    log = log[log["stage"] != "Stage9_Integration"]
    dropped = before - len(log)
    rows_df = pd.DataFrame(rows)[COLUMNS]
    out = pd.concat([log, rows_df], ignore_index=True)
    out.to_csv(LOG_PATH, index=False)

    print(f"[log] was {before} rows, dropped {dropped} stale Stage9 rows, now {len(out)} rows")
    print(f"[log] Stage9_Integration rows: {int((out['stage'] == 'Stage9_Integration').sum())}")
    print(f"[log] experiments: {out['experiment'].value_counts().to_dict()}")
    dup = out.duplicated(subset=["experiment", "stage", "model", "split"]).sum()
    print(f"[log] duplicate keys: {int(dup)}")
    return 0 if dup == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
