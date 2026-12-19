# Stage 9 — Backend Integration (Additive)

**Gate: PASS (11/11 checks)** · `phase2_eval/reports/stage9_gate.json`
**Runtime:** ~2 min (Phase I validation suite + 44-check backend smoke suite)

---

## 1. Purpose

Wire the frozen Stage 6 Phase II brand trust table (`brand-trust-fusion/data/processed/brand_trust_phase2.csv`)
into the existing FastAPI backend **without breaking Phase I**. Integration is strictly additive:
the Phase I ranker, `trust_integrator`, and all Phase I model code are untouched.

Resolution order in `BackendDataStore.get_brand_trust()`:

| Priority | Source | `scoring_status` | `trust_source` |
|---|---|---|---|
| 1 | Phase II confidence-aware fusion (868 brands) | `phase2_scored` | `phase2` |
| 2 | Phase I behavioural trust (765 brands) | `scored` | `phase1` |
| 3 | Existing safety fallbacks | `unbranded_fallback` / `insufficient_evidence_fallback` | `fallback` |

Fallback policies are byte-identical to Phase I: unknown brand → trust **0.50** / ψ **0.75**;
known-but-unscored → trust **0.75** / ψ **0.75**.

---

## 2. What changed

### `backend/service.py`
- **Loader layer**: `load_phase2_trust()` parses the frozen 16-column CSV once at startup and
  pre-parses `component_json` so request-time lookups stay dictionary-only. Missing table →
  warning + fail-soft (empty dict), never a startup crash.
- **`load_review_samples()`**: bounded static review sample (858 rows / 167 brands).
  The full Model 2 output (~694k rows, 103 MB) is **never** loaded by the API.
- **`get_brand_trust()`**: rewritten with the 3-tier precedence above. Every legacy key preserved
  with identical meaning and range (`brand`, `trust_score`, `suspiciousness_score`, `risk_level`,
  `trust_category`, `penalty_multiplier`, `scoring_status`, `interpretation`).
  New additive keys: `confidence`, `evidence_coverage`, `components`, `explanation`, `trust_source`,
  `low_confidence`, `evidence_available`, `phase2`, plus `evidence` provenance and Phase I audit fields.
- **`get_brand_reviews(brand, limit)`**: brand-keyed review sample with explicit
  `available: false` state (no matched reviews ≠ suspicious).
- **`penalty_multiplier`** is still derived from `RISK_PENALTIES[risk_level]` — single source of
  truth. Verified: 0/1,763 mismatches against the frozen table.
- Dashboard telemetry: additive `brand_trust_cards` (one card per distinct candidate brand) and
  additive per-recommendation `confidence` / `scoring_status` / `trust_source` / `low_confidence`.

### `backend/main.py`
- `GET /api/admin/brand-trust/{brand}` — full trust detail + `display_note` + `interpretation_guidance`.
- `GET /api/products/{product_id}/reviews` — static sample resolved **via brand** (catalog REES46
  product IDs never overlap Amazon ASINs), with risk, confidence, dominant signal, `flagged`, and
  explicit `has_text` / `has_image` presence.
- `GET /api/admin/review-evidence/{brand}` — brand-keyed authenticity panel.
- `/api/health` — additive `model1_phase2`, `model2_multimodal` flags plus a `phase2` block.
- `/api/admin/session-state` — additive `confidence`, `components`, `scoring_status`, `trust_source`,
  `evidence_coverage`, `low_confidence`, plus Phase I audit fields.

### `brand-trust-fusion/src/export_review_samples.py`
Generates the bounded static review sample: ≤8 reviews per accepted brand (4 highest-risk +
random remainder, seed 2026), joined to review text, clipped excerpts. Output: 858 reviews /
167 brands / 49 flagged / 41 with images.

---

## 3. Gate evidence

| Check | Result |
|---|---|
| `phase1_validation_runs` | ✅ 73 checks executed |
| `phase1_validation_no_regression` | ✅ 71/73, same 2 pre-existing failures |
| `backend_smoke_pass` | ✅ 44/44 |
| `phase2_artifacts_frozen` | ✅ sha256 `6e815c457990a4cd…` |
| `phase2_penalty_derivation_consistent` | ✅ 0 mismatches |
| `phase2_scored_all_resolve` | ✅ 868/868 |
| `phase1_brands_still_resolve` | ✅ 765/765 |
| `trust_confidence_ranges_ok` | ✅ all in [0, 1] |
| `fallback_rank_comparison_unchanged` | ✅ 896 fallback brands, 0 violations |
| `legacy_trust_keys_preserved` | ✅ 8/8 keys, every brand |
| `recommendation_row_legacy_tokens_present` | ✅ 11/11 row fields |

**Phase I validation baseline:** 71/73. The 2 failures are **pre-existing and unrelated** —
`Phase 3 Pipeline Exit Code` and `Phase 4 Config Path Resolution` both fail on the absent raw
dataset `2019-Oct.csv` (gitignored, not part of Phase II). `unexpected_failures: []`.
The tracked `recommendation/tests/validation_results.json` is restored after each gate run.

**Trust resolution across the 1,747 catalog brands:** 896 fallback brands are identical to Phase I
behaviour; 851 changed (748 `scored → phase2_scored`, 103 `insufficient_evidence_fallback →
phase2_scored` — the 103 review-only brands gaining their first evidence); 97 penalties changed.

---

## 4. Findings that must travel to Stage 10

### 4.1 Phase II rehabilitates two brands Phase I called High risk
`huggies` 0.262 → 0.580 (High → Medium, conf 0.774, 68 reviews) and
`oppo` 0.211 → 0.383 (High → Medium, conf 0.357, 2 reviews).
Risk-band **tightenings: 0**; **relaxations: 3** (`lg`, `huggies`, `oppo`).

These brands now enter top-10 in candidate-pool replay (`huggies` 6, `oppo` 27 appearances), whereas
Phase I never surfaced them. This is the intended Phase II effect — review evidence can correct a
misleading behavioural signal — **but it raises the ranking penalty 0.2 → 0.75 (3.75×), and `oppo`
is authorised by confidence 0.3574, only 0.0074 above the 0.35 admission minimum, on 2 reviews.**

Per the Stage 8 safety principle (*a trust advantage must never appear unsupported*), the model
policy is left frozen but the hazard is exposed additively:

- `risk_band_changed_vs_phase1`, `risk_band_relaxed_vs_phase1`
- `risk_band_relaxation_provisional` — `true` when a relaxation clears the 0.35 admission bar but
  not the `PHASE2_RELAXATION_SUPPORT_CONFIDENCE = 0.60` "majority evidence" bar
- `risk_band_note` — human-readable explanation, including a WARNING for provisional relaxations

Result: `oppo` and `lg` → provisional; `huggies` → well supported. **Stage 10 must render a
provisional-relaxation badge.** This is a new constraint, in the same family as the Stage 8
zero-confidence fallback badge.

### 4.2 High-risk exposure guarantee holds
Replayed 1,000 benchmark sessions (29,566 candidate rows): High-risk exposure in top-10 is
**0.0000 %** under both Phase I and Phase II resolution. Phase II High-risk brands
(`janome`, `starline`, `ariston`, `portcase`) never reach a top-10. 33 Phase-II-selected top-10 items
carry a Phase I High label, all at trust ≤ 0.60 with Medium/Low Phase II bands — consistent with the
relaxations above, not with unpenalised risk.

### 4.3 Ranking movement
Top-10 order identical for **574/1000** sessions (57.4 %); 426 sessions displaced with mean
|rank shift| 0.41 and max 7. Of the 3 benchmark demo sessions, `0f65dee0` (printers) and `2bb8e316`
are **unchanged**; `5a5350f2` (smartphones) swaps `xiaomi`/`samsung` at ranks 5↔6 and 8↔9 because
Phase II scores `xiaomi` 0.6531 → 0.6194 (Medium either way, confidence 0.311). No product enters or
leaves that top-10 — only the order changes.

### 4.4 Every Phase II demo brand is low-confidence
`epson` 0.2494, `samsung` 0.2500, `hp` 0.2499, `xiaomi` 0.3112, `xerox` 0.2458, `simba` 0.2316,
`cubicfun` 0.2162 — all below 0.35. Only `canon` (0.4342) clears the bar. Across all 765 Phase I
brands, **717 are below 0.35** and 699 have evidence coverage 0.25. The dashboard must not present
these as confident estimates.

### 4.5 Review sample coverage is thin
858 reviews / 167 accepted brands for 1,747 catalog brands. `canon` 4 reviews, `xiaomi` 1, `sony` 1,
most brands 0. The endpoint returns an explicit `available: false` + explanatory `note` rather than
an empty list or a 500. Missing reviews are stated as *not* evidence of authenticity problems.

---

## 5. Test surface

`phase2_eval/src/stage9_backend_smoke.py` — 44 checks, all passing, exercising live HTTP routes on a
random free port:

- health flags + preserved Phase I flags + `phase2` block
- Phase II brand: new fields, penalty ↔ risk band, component completeness, ranges, ψ = 1 − trust
- fallback paths: unknown → 0.50, ghost → 0.75, Phase II-fallback precedence + provenance
- risk-band audit: `huggies` well-supported, `oppo`/`lg` provisional, unchanged band not flagged
- reviews endpoint: shape, modality flags, uncovered brand → explicit not-available, missing product → 404
- `/api/recommendations`: legacy row keys unchanged
- `/api/admin/session-state`: legacy keys intact + additive fields + `brand_trust_cards`
- `/api/admin/rank-comparison`, `/api/products`: row keys intact, catalog totals 30,223

`phase2_eval/src/stage9_gate.py` — re-runs both suites and independently verifies frozen artifact
hashes, trust resolution, fallback invariance, and schema contract.

---

## 6. Limitations

1. **No ranking-layer swap.** `recommendation/ranking.py` still computes trust-aware scores from
   whatever `get_brand_trust()` returns; Phase II values flow through it unchanged. No Phase I
   model code was modified, by design.
2. **Ranking replay is not the thesis evaluation.** The 1,000-session candidate-pool replay above is
   a regression diagnostic. NDCG/Recall/RiskExposure under the four variants is **Stage 11
   (Experiment 4)** and is not claimed here.
3. **`provisional relaxation` is a display heuristic, not a model change.** The 0.60 bar is a
   judgement call documented inline; it does not alter any frozen artifact or ranking input.
4. **Review samples are a bounded, non-representative subset** (highest-risk + random), suitable for
   demonstration only — never for inference.
5. **Phase I suite depends on absent raw data.** Stages 3–4 checks cannot run without
   `2019-Oct.csv`; the gate pins the pass count to the pre-Stage-9 baseline rather than claiming
   a clean 73/73.

---

## 7. Next stage

**Stage 10 — Frontend integration.** Blocked-by-nothing. Must implement:
- confidence badge **always** beside `trust_score` (Stage 8 constraint)
- zero-confidence badge for fallback trust 0.75 (Stage 8 constraint)
- **provisional risk-relaxation badge** (new, Stage 9 §4.1)
- `scoring_status` / `evidence_coverage` / `trust_source` surfacing
- review-authenticity panel consuming `/api/products/{id}/reviews` with its no-sample state
