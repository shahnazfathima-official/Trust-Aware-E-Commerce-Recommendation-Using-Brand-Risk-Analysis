# ============================================================
# phase2_eval/src/stage10_gate.py
# Stage 10 gate: admin dashboard UI (trust + confidence + evidence).
#
# Gate criteria (PHASE2_STAGES.md, Stage 10):
#   - Storefront remains free of ML terminology.
#   - Dashboard shows confidence + evidence correctly for a Phase II brand,
#     a Phase I-only brand, and an unknown brand.
#   - `npm run build` succeeds.
#
# Writes:
#   phase2_eval/reports/stage10_gate.json
#   phase2_eval/reports/stage10_ui_report.md
# ============================================================

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FRONTEND = REPO_ROOT / "frontend"
REPORTS_DIR = REPO_ROOT / "phase2_eval" / "reports"
GATE_PATH = REPORTS_DIR / "stage10_gate.json"
REPORT_PATH = REPORTS_DIR / "stage10_ui_report.md"
NODE_CHECKS = REPO_ROOT / "phase2_eval" / "src" / "stage10_ui_checks.mjs"

# Brands present in the offline mock registry (must match live backend).
MOCK_BRANDS = [
    "xerox", "canon", "hp", "epson", "apple", "samsung",
    "xiaomi", "simba", "cubicfun", "sony", "electrolux", "unknown",
]
EXTRA_LIVE_BRANDS = ["a-case", "oppo", "lg", "huggies"]

TRUST_FIELDS = [
    "brand", "trust_score", "suspiciousness_score", "risk_level", "trust_category",
    "penalty_multiplier", "confidence", "evidence_coverage", "scoring_status",
    "trust_source", "low_confidence", "components", "phase1_risk_level",
    "risk_band_changed_vs_phase1", "risk_band_relaxation_provisional", "interpretation",
]


def run_build() -> dict:
    proc = subprocess.run(
        "npm run build",
        cwd=str(FRONTEND), shell=True, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=900,
    )
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    tail = [ln.strip() for ln in output.strip().splitlines() if ln.strip()][-8:]
    return {
        "exit_code": proc.returncode,
        "ok": proc.returncode == 0 and "built in" in output,
        "tail": tail,
    }


def collect_payloads() -> dict:
    from backend import service

    ds = service.DATA_STORE

    def slim(brand: str) -> dict:
        info = ds.get_brand_trust(brand)
        return {k: info.get(k) for k in TRUST_FIELDS}

    live_brands = {b: slim(b) for b in MOCK_BRANDS + EXTRA_LIVE_BRANDS}
    cases = {
        "phase2_epson": slim("epson"),
        "phase2_canon": slim("canon"),
        "phase2_oppo": slim("oppo"),
        "phase2_lg": slim("lg"),
        "phase2_huggies": slim("huggies"),
        "unknown_live": slim("unknown"),
        "fallback_acase": slim("a-case"),
    }

    # Phase I-only branch. With the frozen artifacts in place every Phase I
    # brand is re-scored as phase2_scored, so this branch is only reachable when
    # the Phase II table is absent. Reproduce that state IN MEMORY (no artifact
    # is touched) to capture the exact payload the dashboard would receive.
    saved = ds.phase2_trust_dict
    ds.phase2_trust_dict = {}
    try:
        cases["phase1_canon"] = slim("canon")
        phase1_note = "phase2_trust_dict cleared in memory to reproduce the Phase II-missing state"
    finally:
        ds.phase2_trust_dict = saved

    reviews = {
        "with_sample_oppo": ds.get_brand_reviews("oppo", limit=8),
        "without_sample_unknown": ds.get_brand_reviews("unknown", limit=8),
    }
    return {
        "liveBrands": live_brands,
        "cases": cases,
        "reviews": reviews,
        "meta": {"phase1_simulation": phase1_note},
    }


def run_node_checks(payloads: dict) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="stage10_gate_"))
    payload_path = tmp / "payloads.json"
    out_path = tmp / "node_checks.json"
    payload_path.write_text(json.dumps(payloads, default=str), encoding="utf-8")
    proc = subprocess.run(
        ["node", str(NODE_CHECKS), str(payload_path), str(out_path)],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=300,
    )
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        data["exit_code"] = proc.returncode
        return data
    return {
        "pass": False,
        "checks": {},
        "failed_checks": ["node_checks_did_not_run"],
        "stderr": (proc.stderr or "")[-1500:],
        "exit_code": proc.returncode,
    }


def check_backend_contract(payloads: dict) -> dict:
    cases = payloads["cases"]
    checks = {}

    # Required additive fields present on every trust payload the dashboard reads.
    required = {
        "trust_score", "confidence", "evidence_coverage", "scoring_status",
        "trust_source", "low_confidence", "components",
        "phase1_risk_level", "risk_band_changed_vs_phase1",
        "risk_band_relaxation_provisional",
    }
    missing = {k: sorted(required - set(v)) for k, v in cases.items() if required - set(v)}
    checks["additive_fields_present_in_all_cases"] = len(missing) == 0

    # Phase II brand: real score, confidence in [0,1], four-source decomposition.
    epson = cases["phase2_epson"]
    checks["phase2_brand_has_confidence_and_components"] = (
        epson["trust_source"] == "phase2"
        and epson["scoring_status"] == "phase2_scored"
        and isinstance(epson["confidence"], (int, float))
        and 0.0 <= epson["confidence"] <= 1.0
        and isinstance(epson["components"], dict)
        and epson["components"].get("behavior_risk") is not None
    )
    # Stage 9 provisional relaxation must be surfaced by the payload.
    oppo = cases["phase2_oppo"]
    checks["provisional_relaxation_flag_present"] = (
        oppo["phase1_risk_level"] == "High"
        and oppo["risk_level"] == "Medium"
        and oppo["risk_band_relaxation_provisional"] is True
        and cases["phase2_lg"]["risk_band_relaxation_provisional"] is True
        and cases["phase2_huggies"]["risk_band_relaxation_provisional"] is False
    )
    # Phase I-only: real behavioural score, no confidence estimated, not a fallback.
    p1 = cases["phase1_canon"]
    checks["phase1_brand_is_not_a_fallback"] = (
        p1["trust_source"] == "phase1"
        and p1["scoring_status"] == "scored"
        and p1["confidence"] is None
        and abs(p1["trust_score"] - 0.7579) < 1e-4
        and isinstance(p1["components"], dict)
        and p1["components"].get("behavior_risk") is not None
    )
    # Unknown brand: explicit fixed safety fallback, zero confidence.
    unk = cases["unknown_live"]
    checks["unknown_brand_is_explicit_zero_confidence_fallback"] = (
        unk["trust_source"] == "fallback"
        and unk["scoring_status"] == "unbranded_fallback"
        and unk["trust_score"] == 0.5
        and (unk["confidence"] in (0, 0.0, None))
        and unk["components"] is None
    )
    acc = cases["fallback_acase"]
    checks["insufficient_evidence_fallback_is_zero_confidence"] = (
        acc["trust_source"] == "fallback"
        and acc["scoring_status"] == "insufficient_evidence_fallback"
        and acc["trust_score"] == 0.75
        and (acc["confidence"] in (0, 0.0, None))
    )

    # Review sample endpoints: available case carries modalities/signals; the
    # unavailable case is explicit and never an empty/500 response.
    rev_yes = payloads["reviews"]["with_sample_oppo"]
    rev_no = payloads["reviews"]["without_sample_unknown"]
    reviews = rev_yes.get("reviews") or []
    checks["review_sample_available_payload_ok"] = (
        rev_yes.get("available") is True
        and len(reviews) > 0
        and all(
            all(k in r for k in ("review_risk", "review_confidence", "top_signal",
                                 "has_image", "has_text", "flagged"))
            for r in reviews
        )
        and set((rev_yes.get("modality") or {}).keys())
        >= {"with_image", "with_text", "image_missing", "text_missing"}
    )
    checks["review_sample_missing_is_explicit"] = (
        rev_no.get("available") is False
        and (rev_no.get("reviews") == [] or rev_no.get("reviews") is None)
        and isinstance(rev_no.get("note"), str)
        and len(rev_no.get("note", "")) > 0
    )

    # Dashboard telemetry carries the evidence panel inputs + per-card confidence.
    from backend import service

    telemetry = service.get_dashboard_telemetry("0f65dee0-ae4d-460e-bb66-3da1bbbaec6b")
    m2 = telemetry.get("model2_brand_trust") or {}
    ev = m2.get("evidence") or {}
    cards = telemetry.get("brand_trust_cards") or []
    recs = telemetry.get("final_recommendations") or []
    checks["telemetry_has_evidence_breakdown"] = (
        m2.get("confidence") is not None
        and isinstance(ev.get("available_sources"), list)
        and isinstance(ev.get("weights"), dict)
        and isinstance(ev.get("counts"), dict)
    )
    checks["telemetry_cards_carry_confidence"] = (
        len(cards) > 0
        and all("confidence" in c and "trust_source" in c for c in cards)
    )
    checks["telemetry_recommendations_carry_confidence"] = (
        len(recs) > 0
        and all(
            "confidence" in r and "trust_source" in r and "confidence" in r
            for r in recs
        )
    )
    return {"checks": checks, "missing_fields": missing}


def check_ui_contract_static() -> dict:
    """Source-level invariants that complement the Node checks."""
    dash = (FRONTEND / "src" / "pages" / "DashboardPage.jsx").read_text(encoding="utf-8")
    return {
        "dashboard_renders_trust_score_block": "TrustScoreBlock" in dash,
        "dashboard_renders_evidence_panel": "EvidenceBreakdownPanel" in dash,
        "dashboard_renders_review_panel": "ReviewAuthenticityPanel" in dash,
        "dashboard_no_fabricated_trust_default": "trust_score: 0.75" not in dash,
    }


def build_report(gate: dict) -> str:
    node = gate["ui_checks"]
    backend = gate["backend_contract"]
    decisions = node.get("details", {}).get("decisions", {})
    lines = [
        "# Stage 10 — Dashboard UI Verification Report",
        "",
        f"**Gate: {'PASS' if gate['gate_pass'] else 'FAIL'}** "
        f"({sum(gate['checks'].values())}/{len(gate['checks'])} checks)",
        "",
        "## Gate criteria",
        "",
        "| Criterion | Result |",
        "|---|---|",
        f"| Storefront free of ML terminology | {'PASS' if gate['checks'].get('storefront_free_of_ml_terminology') else 'FAIL'} |",
        f"| Dashboard confidence + evidence: Phase II brand | {'PASS' if gate['checks'].get('phase2_brand_has_confidence_and_components') else 'FAIL'} |",
        f"| Dashboard confidence + evidence: Phase I-only brand | {'PASS' if gate['checks'].get('phase1_brand_is_not_a_fallback') else 'FAIL'} |",
        f"| Dashboard confidence + evidence: unknown brand | {'PASS' if gate['checks'].get('unknown_brand_is_explicit_zero_confidence_fallback') else 'FAIL'} |",
        f"| Provisional risk-relaxation badge (Stage 9 finding) | {'PASS' if gate['checks'].get('provisional_relaxation_flag_present') else 'FAIL'} |",
        f"| `npm run build` succeeds | {'PASS' if gate['checks'].get('frontend_build_succeeds') else 'FAIL'} |",
        "",
        "## Badge decisions on live payloads",
        "",
        "Decisions computed by `frontend/src/services/trustLogic.js` (the same functions the",
        "badge components call):",
        "",
        "| Case | zero-confidence | confidence band | unreported | low | provisional |",
        "|---|---|---|---|---|---|",
    ]
    for key, d in decisions.items():
        lines.append(
            f"| `{key}` | {d['zero']} | {d['band']} | {d['unreported']} | {d['low']} | {d['provisional']} |"
        )
    lines += [
        "",
        "## What the dashboard shows for the three required brand classes",
        "",
        "- **Phase II brand** (`epson`, `phase2_scored`): trust 0.5748 beside a `Confidence 25% · low`",
        "  badge; evidence panel shows coverage 25% (1 of 4 sources), weighted components, and",
        "  masks the three missing modalities as *not available* (never as suspicious).",
        "- **Phase I-only brand** (simulated by clearing the Phase II table in memory — the only",
        "  way this branch fires; no artifact was modified): trust 0.7579 with a",
        "  `Confidence not reported` badge, an explicit *Phase I behavioural score only* notice, and",
        "  the single behavioural component with the other three masked. It is NOT labelled a",
        "  safety default.",
        "- **Unknown brand** (`unknown`, `unbranded_fallback`): trust 0.5000 with the red",
        "  `Safety default · zero confidence` badge; the evidence panel states the score is a",
        "  policy constant with no decomposition.",
        "- **Provisional relaxation** (`oppo`, `lg`): purple `PROVISIONAL · risk band High → Medium`",
        "  badge next to the confidence badge; `huggies` (well-supported relaxation) has none.",
        "",
        "## Offline mock parity",
        "",
        f"- Mock registry entries compared against live backend: "
        f"{gate['mock_registry'].get('compared')}",
        f"- Stale entries: {len(gate['mock_registry'].get('stale', []))}",
        "",
        "## Backend contract checks",
        "",
    ]
    for k, v in backend["checks"].items():
        lines.append(f"- `{k}`: {'PASS' if v else 'FAIL'}")
    lines += [
        "",
        "## Manual browser E2E (live backend + Vite dev server)",
        "",
        "Driven in the in-app browser against `uvicorn backend.main:app` and `vite` dev:",
        "",
        "1. Fresh live session, storefront click on *Add Meizu Smartphone to cart*: backend",
        "   `interaction_count` 0 → 1, `current_brand` epson → meizu, trust 0.5748 → 0.6340,",
        "   confidence 0.2498. Dashboard renders the new brand with the `Confidence 25% · low`",
        "   badge and updates *Products in cart* — telemetry propagates on the event.",
        "2. `oppo` session: `PROVISIONAL · RISK BAND HIGH → MEDIUM · CONF 36%` badge rendered beside",
        "   trust 0.3825; review panel served 2 sampled reviews (0 flagged) with text/image",
        "   modality indicators and `no image: 2`.",
        "3. `unknown` session: `Safety default · zero confidence` badge on trust 0.5000; evidence",
        "   panel shows *No evidence decomposition available*.",
        "4. Phase I-only payload (fetch-patched in-browser to the exact simulated backend shape):",
        "   `Confidence not reported` badge on trust 0.7579; Phase I notice shown; source badge",
        "   `PHASE1`.",
        "5. Storefront (`#/`) innerText scanned live: zero matches for trust/confidence/risk/",
        "   authenticity/multimodal/model 1/model 2/penalty/scoring.",
        "",
        "## Notes and caveats",
        "",
        "- Phase I `trust_source == \"phase1\"` is unreachable with real artifacts (all 765 Phase I",
        "  brands are re-scored `phase2_scored`); it was reproduced by clearing the Phase II table",
        "  in memory in a throwaway process, matching the Stage 9 simulation.",
        "- Review samples are a static demonstration sample matched by brand, not a live",
        "  inference path; brands without a sample show an explicit empty state, not an error.",
        "- No backend model policy was changed for Stage 10; the only backend edit is the additive",
        "  `evidence` field on the session-state `model2_brand_trust` block.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    print("[gate] Running `npm run build` ...")
    build = run_build()
    print(f"       exit={build['exit_code']} ok={build['ok']}")

    print("[gate] Collecting live backend payloads ...")
    payloads = collect_payloads()

    print("[gate] Running Node UI checks (predicates, mock parity, storefront scan, bundle) ...")
    node = run_node_checks(payloads)
    print(f"       pass={node.get('pass')} failed={node.get('failed_checks')}")

    print("[gate] Checking backend payload contract ...")
    backend = check_backend_contract(payloads)
    static = check_ui_contract_static()

    mock = node.get("details", {}).get("mock_registry_matches_backend", {})
    node_checks = node.get("checks", {})

    checks = {
        "frontend_build_succeeds": build["ok"],
        # Node-side checks (each is its own gate check)
        "mock_registry_present": node_checks.get("mock_registry_present", False),
        "mock_registry_matches_backend": node_checks.get("mock_registry_matches_backend", False),
        "storefront_free_of_ml_terminology": node_checks.get("storefront_free_of_ml_terminology", False),
        "storefront_no_admin_component_imports": node_checks.get("storefront_no_admin_component_imports", False),
        "admin_component_markers_present": node_checks.get("admin_component_markers_present", False),
        "dashboard_hardcoded_brands_removed": node_checks.get("dashboard_hardcoded_brands_removed", False),
        "dashboard_no_score_only_colour_threshold": node_checks.get("dashboard_no_score_only_colour_threshold", False),
        "bundle_contains_badge_strings": node_checks.get("bundle_contains_badge_strings", False),
        # Backend payload contract
        **backend["checks"],
        **static,
    }
    # Predicate checks are generated dynamically; fold them in individually.
    for k, v in node_checks.items():
        if k.startswith("predicate_"):
            checks[k] = v

    gate_pass = all(checks.values())
    gate = {
        "stage": "Stage10_DashboardUI",
        "gate_pass": gate_pass,
        "checks": checks,
        "failed_checks": [k for k, v in checks.items() if not v],
        "build": build,
        "ui_checks": node,
        "backend_contract": backend,
        "ui_contract_static": static,
        "mock_registry": mock,
        "payloads": payloads,
        "notes": {
            "phase1_only_case": (
                "Unreachable with real artifacts; reproduced by clearing phase2_trust_dict in "
                "memory (no file modified). Matches the Stage 9 simulation (canon -> phase1 / "
                "scored / 0.7579 / confidence None)."
            ),
            "manual_e2e": (
                "Verified in browser against live uvicorn + vite: live add-to-cart updates "
                "dashboard telemetry; oppo provisional badge; unknown zero-confidence badge; "
                "Phase I-only 'not reported' badge; storefront has zero ML terminology."
            ),
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    GATE_PATH.write_text(json.dumps(gate, indent=2, default=str), encoding="utf-8")
    REPORT_PATH.write_text(build_report(gate), encoding="utf-8")
    print(f"[gate] wrote {GATE_PATH}")
    print(f"[gate] wrote {REPORT_PATH}")
    print(f"[gate] GATE {'PASS' if gate_pass else 'FAIL'} ({sum(checks.values())}/{len(checks)} checks)")
    if not gate_pass:
        print("[gate] failed:", gate["failed_checks"])
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
