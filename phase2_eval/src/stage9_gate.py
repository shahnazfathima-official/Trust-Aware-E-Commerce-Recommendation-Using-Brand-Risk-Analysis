# ============================================================
# phase2_eval/src/stage9_gate.py
# Stage 9 gate: backend integration (additive, Phase I preserved).
#
# Runs the full set of gate checks and writes:
#   phase2_eval/reports/stage9_gate.json
#   phase2_eval/reports/stage9_integration_report.md
#
# Gate criteria (PHASE2_STAGES.md, Stage 9):
#   1. Phase I validation suite passes (unchanged baseline; see note below).
#   2. API regression checks pass (backend smoke suite).
#   3. Rank comparison unchanged for fallback brands.
#   4. No breaking schema change (/api/recommendations shape + trust range).
#
# Note on (1): the Phase I validation suite has 2 pre-existing FAILs caused by
# the absent raw clickstream file 2019-Oct.csv (gitignored dataset, not part of
# Phase II). The Stage 9 gate therefore records those as KNOWN-PREEXISTING and
# requires the pass count to be >= the baseline recorded before Stage 9 changes.
# ============================================================

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REPORTS_DIR = REPO_ROOT / "phase2_eval" / "reports"
GATE_PATH = REPORTS_DIR / "stage9_gate.json"
REPORT_PATH = REPORTS_DIR / "stage9_integration_report.md"

PHASE2_TRUST_PATH = REPO_ROOT / "brand-trust-fusion" / "data" / "processed" / "brand_trust_phase2.csv"
PHASE1_TRUST_PATH = REPO_ROOT / "behavioral-analysis" / "data" / "processed" / "final_brand_trust_dataset.csv"
REVIEW_SAMPLES_PATH = REPO_ROOT / "brand-trust-fusion" / "data" / "processed" / "review_samples.csv"
CATALOG_PATH = REPO_ROOT / "recommendation" / "data" / "product_catalog.csv"

EXPECTED_PHASE2_SHA256 = "6e815c457990a4cd"  # frozen Stage 6 artifact prefix
PHASE1_BASELINE_PASS = 71
PHASE1_BASELINE_TOTAL = 73
PHASE1_KNOWN_FAILURES = ["Phase 3 Pipeline Exit Code", "Phase 4 Config Path Resolution"]

RISK_PENALTIES = {"Low": 1.0, "Medium": 0.75, "High": 0.2}
SEVERITY = {"Low": 0, "Medium": 1, "High": 2}


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def run_validation_suite() -> dict:
    """Run the Phase I validation suite and parse its result summary."""
    result_json = REPO_ROOT / "recommendation" / "tests" / "validation_results.json"
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", str(REPO_ROOT / "recommendation" / "tests" / "run_full_validation_suite.py")],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=900,
    )
    total = passed = failed = None
    for line in (proc.stdout or "").splitlines():
        if "Total Checks:" in line:
            parts = line.replace("|", " ").split()
            for i, tok in enumerate(parts):
                if tok == "Total":
                    total = int(parts[i + 2].rstrip(","))
                if tok == "Passed:":
                    passed = int(parts[i + 1].rstrip(","))
                if tok == "Failed:":
                    failed = int(parts[i + 1].rstrip(","))
    failures = []
    if result_json.exists():
        data = json.loads(result_json.read_text(encoding="utf-8"))
        failures = [
            {"phase": x.get("phase"), "test": x.get("test_name"), "details": str(x.get("details"))[:160]}
            for x in data if x.get("status") != "PASS"
        ]
    # Restore the tracked artifact so the gate run does not dirty the repo.
    subprocess.run(["git", "checkout", "--", "recommendation/tests/validation_results.json"],
                   cwd=str(REPO_ROOT), capture_output=True, text=True)
    unknown = [f for f in failures if f["phase"] not in ("Phase 3", "Phase 4")]
    return {
        "exit_code": proc.returncode,
        "total": total, "passed": passed, "failed": failed,
        "failures": failures,
        "unexpected_failures": unknown,
        "pass_count_ge_baseline": bool(passed is not None and passed >= PHASE1_BASELINE_PASS),
        "known_pre_existing_only": len(unknown) == 0,
    }


def run_smoke_suite() -> dict:
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", str(REPO_ROOT / "phase2_eval" / "src" / "stage9_backend_smoke.py")],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=900,
    )
    summary = ""
    failures = []
    for line in (proc.stdout or "").splitlines():
        if "STAGE 9 SMOKE:" in line:
            summary = line.strip()
        if "FAILED:" in line:
            failures.append(line.strip())
    return {
        "exit_code": proc.returncode,
        "summary": summary,
        "failures": failures,
        "pass": proc.returncode == 0 and "0 failed" in summary,
    }


def check_frozen_artifacts() -> dict:
    p2 = pd.read_csv(PHASE2_TRUST_PATH)
    p1 = pd.read_csv(PHASE1_TRUST_PATH)
    p2_sha = sha256_prefix(PHASE2_TRUST_PATH)
    return {
        "phase2_trust_sha256_prefix": p2_sha,
        "phase2_trust_sha_matches_frozen": p2_sha == EXPECTED_PHASE2_SHA256,
        "phase2_shape": [int(p2.shape[0]), int(p2.shape[1])],
        "phase2_scored": int((p2["scoring_status"] == "phase2_scored").sum()),
        "phase2_fallback": int((p2["scoring_status"] == "fallback").sum()),
        "phase1_shape": [int(p1.shape[0]), int(p1.shape[1])],
        "penalty_matches_risk_band": bool(
            (p2["penalty_multiplier"] - p2["risk_level"].map(RISK_PENALTIES)).abs().lt(1e-9).all()
        ),
    }


def check_trust_resolution() -> dict:
    """Compare new resolution against the Phase I-only behaviour."""
    from backend import service

    ds = service.DATA_STORE
    catalog = pd.read_csv(CATALOG_PATH, usecols=["product_id", "brand"])
    catalog["brand"] = catalog["brand"].fillna("unknown").astype(str).str.lower().str.strip()
    brands = sorted(set(catalog["brand"]))

    def phase1_only(brand):
        b = str(brand or "").strip().lower()
        if b in ("", "unknown"):
            return ("unbranded_fallback", 0.5, 0.75, "Medium", None)
        if b in ds.trust_dict:
            r = ds.trust_dict[b]
            rl = str(r.get("risk_level", "Medium"))
            return ("scored", float(r["trust_score"]), RISK_PENALTIES.get(rl, 0.75), rl, None)
        return ("insufficient_evidence_fallback", 0.75, 0.75, "Medium", None)

    def now(brand):
        i = ds.get_brand_trust(brand)
        return (i["scoring_status"], i["trust_score"], i["penalty_multiplier"],
                i["risk_level"], i["confidence"], i["trust_source"])

    changed, fallback_identical, newly_scored = 0, 0, 0
    for b in brands:
        o = phase1_only(b)
        n = now(b)
        o_status, o_trust, o_pen, o_band = o[:4]
        n_status, n_trust, n_pen, n_band, n_conf, n_src = n
        if n_src == "fallback":
            # Fallback policy must be byte-identical to Phase I behaviour.
            if (n_status, n_trust, n_pen, n_band) == (o_status, o_trust, o_pen, o_band):
                fallback_identical += 1
        elif o_status != "scored":
            newly_scored += 1
        if (o_status, o_trust, o_pen, o_band) != (n_status, n_trust, n_pen, n_band):
            changed += 1

    # Full-table schema checks
    p1_brands = set(ds.trust_dict)
    p2_scored_brands = {b for b, r in ds.phase2_trust_dict.items() if r["scoring_status"] == "phase2_scored"}
    all_scored_phase2 = all(ds.get_brand_trust(b)["scoring_status"] == "phase2_scored" for b in p2_scored_brands)
    all_phase1_resolve = all(
        (b in p2_scored_brands) or (ds.get_brand_trust(b)["trust_source"] in ("phase1", "phase2"))
        for b in p1_brands
    )
    ranges_ok = True
    for b in brands:
        i = ds.get_brand_trust(b)
        if not (0.0 <= i["trust_score"] <= 1.0):
            ranges_ok = False
        if i["confidence"] is not None and not (0.0 <= i["confidence"] <= 1.0):
            ranges_ok = False

    return {
        "catalog_brands": len(brands),
        "catalog_brands_changed_vs_phase1": changed,
        "catalog_brands_newly_scored_review_only": newly_scored,
        "fallback_brands_identical_to_phase1": fallback_identical,
        "all_phase2_scored_resolve_as_phase2": all_scored_phase2,
        "all_phase1_brands_still_resolve": all_phase1_resolve,
        "trust_confidence_ranges_ok": ranges_ok,
    }


def check_fallback_rank_comparison() -> dict:
    """
    Gate item: rank comparison unchanged for fallback brands.

    For every catalog brand that resolves to a fallback, the trust inputs to the
    ranker (trust_score, penalty_multiplier, risk_level) must be identical to the
    Phase I / legacy fallback values, so no fallback-brand comparison row can move.
    """
    from backend import service

    ds = service.DATA_STORE
    catalog = pd.read_csv(CATALOG_PATH, usecols=["brand"])
    brands = sorted(catalog["brand"].fillna("unknown").astype(str).str.lower().str.strip().unique())
    violations = []
    for b in brands:
        i = ds.get_brand_trust(b)
        if i["trust_source"] != "fallback":
            continue
        if b == "unknown":
            ok = i["trust_score"] == 0.5 and i["penalty_multiplier"] == 0.75 and i["risk_level"] == "Medium"
        else:
            ok = i["trust_score"] == 0.75 and i["penalty_multiplier"] == 0.75 and i["risk_level"] == "Medium"
        if not ok:
            violations.append(b)
    return {
        "fallback_brands_checked": sum(1 for b in brands if ds.get_brand_trust(b)["trust_source"] == "fallback"),
        "fallback_inputs_violations": violations,
        "fallback_rank_inputs_unchanged": len(violations) == 0,
    }


def check_schema_contract() -> dict:
    """
    No breaking schema change: every legacy key still present in every response
    surface, and trust_score remains in [0, 1].
    """
    from backend import service

    ds = service.DATA_STORE

    legacy_trust_keys = {
        "brand", "trust_score", "suspiciousness_score", "risk_level",
        "trust_category", "penalty_multiplier", "scoring_status", "interpretation",
    }
    sample_brands = ["unknown", "canon", "a-case", "zzz-not-a-brand", "huggies"]
    missing = {}
    for b in sample_brands:
        info = ds.get_brand_trust(b)
        miss = sorted(legacy_trust_keys - set(info))
        if miss:
            missing[b] = miss

    # Layout assertions: the /api/recommendations row keys are built in
    # backend/service.py; assert the legacy subset is constructed explicitly.
    service_src = (REPO_ROOT / "backend" / "service.py").read_text(encoding="utf-8")
    legacy_row_tokens = [
        '"rank": int(row["rank"])',
        '"product_id": pid',
        '"title": DATA_STORE.format_product(pid)["title"]',
        '"brand": b_name',
        '"category_code": str(row["category_code"])',
        '"purchase_probability"',
        '"trust_score": round(float(row["trust_score"]), 4)',
        '"risk_level": r_level',
        '"penalty_multiplier": RISK_PENALTIES.get(r_level, 0.75)',
        '"base_relevance": round(float(row["base_relevance_score"]), 2)',
        '"final_score": round(float(row["trust_aware_score"]), 4)',
    ]
    tokens_present = all(tok in service_src for tok in legacy_row_tokens)

    return {
        "legacy_trust_keys": sorted(legacy_trust_keys),
        "missing_legacy_keys_by_brand": missing,
        "legacy_keys_present_everywhere": len(missing) == 0,
        "recommendation_legacy_row_tokens_present": tokens_present,
    }


def main() -> int:
    print("[gate] Running Phase I validation suite ...")
    validation = run_validation_suite()
    print(f"       passed={validation['passed']}/{validation['total']} "
          f"(baseline {PHASE1_BASELINE_PASS}/{PHASE1_BASELINE_TOTAL}) "
          f"unknown_failures={len(validation['unexpected_failures'])}")

    print("[gate] Running Stage 9 backend smoke suite ...")
    smoke = run_smoke_suite()
    print(f"       {smoke['summary']} (exit {smoke['exit_code']})")

    print("[gate] Checking frozen artifacts ...")
    frozen = check_frozen_artifacts()

    print("[gate] Checking trust resolution (Phase II -> Phase I -> fallback) ...")
    resolution = check_trust_resolution()

    print("[gate] Checking fallback-brand rank comparison invariance ...")
    fallback = check_fallback_rank_comparison()

    print("[gate] Checking schema contract ...")
    schema = check_schema_contract()

    checks = {
        "phase1_validation_runs": validation["total"] is not None,
        "phase1_validation_no_regression": validation["pass_count_ge_baseline"] and validation["known_pre_existing_only"],
        "backend_smoke_pass": smoke["pass"],
        "phase2_artifacts_frozen": frozen["phase2_trust_sha_matches_frozen"],
        "phase2_penalty_derivation_consistent": frozen["penalty_matches_risk_band"],
        "phase2_scored_all_resolve": resolution["all_phase2_scored_resolve_as_phase2"],
        "phase1_brands_still_resolve": resolution["all_phase1_brands_still_resolve"],
        "trust_confidence_ranges_ok": resolution["trust_confidence_ranges_ok"],
        "fallback_rank_comparison_unchanged": fallback["fallback_rank_inputs_unchanged"],
        "legacy_trust_keys_preserved": schema["legacy_keys_present_everywhere"],
        "recommendation_row_legacy_tokens_present": schema["recommendation_legacy_row_tokens_present"],
    }

    gate_pass = all(checks.values())
    gate = {
        "stage": "Stage9_BackendIntegration",
        "gate_pass": gate_pass,
        "checks": checks,
        "failed_checks": [k for k, v in checks.items() if not v],
        "phase1_validation": validation,
        "backend_smoke": smoke,
        "frozen_artifacts": frozen,
        "trust_resolution": resolution,
        "fallback_rank_comparison": fallback,
        "schema_contract": schema,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    GATE_PATH.write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(f"[gate] wrote {GATE_PATH}")
    print(f"[gate] GATE {'PASS' if gate_pass else 'FAIL'} ({sum(checks.values())}/{len(checks)} checks)")
    if not gate_pass:
        print("[gate] failed:", gate["failed_checks"])
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
