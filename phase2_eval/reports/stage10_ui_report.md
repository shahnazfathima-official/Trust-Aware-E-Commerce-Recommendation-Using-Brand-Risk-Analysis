# Stage 10 — Dashboard UI Verification Report

**Gate: PASS** (45/45 checks)

## Gate criteria

| Criterion | Result |
|---|---|
| Storefront free of ML terminology | PASS |
| Dashboard confidence + evidence: Phase II brand | PASS |
| Dashboard confidence + evidence: Phase I-only brand | PASS |
| Dashboard confidence + evidence: unknown brand | PASS |
| Provisional risk-relaxation badge (Stage 9 finding) | PASS |
| `npm run build` succeeds | PASS |

## Badge decisions on live payloads

Decisions computed by `frontend/src/services/trustLogic.js` (the same functions the
badge components call):

| Case | zero-confidence | confidence band | unreported | low | provisional |
|---|---|---|---|---|---|
| `phase2_epson` | False | low | False | True | False |
| `phase2_canon` | False | moderate | False | False | False |
| `phase2_oppo` | False | moderate | False | False | True |
| `phase2_lg` | False | moderate | False | False | True |
| `phase2_huggies` | False | strong | False | False | False |
| `unknown_live` | True | zero | False | False | False |
| `fallback_acase` | True | zero | False | True | False |
| `phase1_canon` | False | unreported | True | False | False |

## What the dashboard shows for the three required brand classes

- **Phase II brand** (`epson`, `phase2_scored`): trust 0.5748 beside a `Confidence 25% · low`
  badge; evidence panel shows coverage 25% (1 of 4 sources), weighted components, and
  masks the three missing modalities as *not available* (never as suspicious).
- **Phase I-only brand** (simulated by clearing the Phase II table in memory — the only
  way this branch fires; no artifact was modified): trust 0.7579 with a
  `Confidence not reported` badge, an explicit *Phase I behavioural score only* notice, and
  the single behavioural component with the other three masked. It is NOT labelled a
  safety default.
- **Unknown brand** (`unknown`, `unbranded_fallback`): trust 0.5000 with the red
  `Safety default · zero confidence` badge; the evidence panel states the score is a
  policy constant with no decomposition.
- **Provisional relaxation** (`oppo`, `lg`): purple `PROVISIONAL · risk band High → Medium`
  badge next to the confidence badge; `huggies` (well-supported relaxation) has none.

## Offline mock parity

- Mock registry entries compared against live backend: 12
- Stale entries: 0

## Backend contract checks

- `additive_fields_present_in_all_cases`: PASS
- `phase2_brand_has_confidence_and_components`: PASS
- `provisional_relaxation_flag_present`: PASS
- `phase1_brand_is_not_a_fallback`: PASS
- `unknown_brand_is_explicit_zero_confidence_fallback`: PASS
- `insufficient_evidence_fallback_is_zero_confidence`: PASS
- `review_sample_available_payload_ok`: PASS
- `review_sample_missing_is_explicit`: PASS
- `telemetry_has_evidence_breakdown`: PASS
- `telemetry_cards_carry_confidence`: PASS
- `telemetry_recommendations_carry_confidence`: PASS

## Manual browser E2E (live backend + Vite dev server)

Driven in the in-app browser against `uvicorn backend.main:app` and `vite` dev:

1. Fresh live session, storefront click on *Add Meizu Smartphone to cart*: backend
   `interaction_count` 0 → 1, `current_brand` epson → meizu, trust 0.5748 → 0.6340,
   confidence 0.2498. Dashboard renders the new brand with the `Confidence 25% · low`
   badge and updates *Products in cart* — telemetry propagates on the event.
2. `oppo` session: `PROVISIONAL · RISK BAND HIGH → MEDIUM · CONF 36%` badge rendered beside
   trust 0.3825; review panel served 2 sampled reviews (0 flagged) with text/image
   modality indicators and `no image: 2`.
3. `unknown` session: `Safety default · zero confidence` badge on trust 0.5000; evidence
   panel shows *No evidence decomposition available*.
4. Phase I-only payload (fetch-patched in-browser to the exact simulated backend shape):
   `Confidence not reported` badge on trust 0.7579; Phase I notice shown; source badge
   `PHASE1`.
5. Storefront (`#/`) innerText scanned live: zero matches for trust/confidence/risk/
   authenticity/multimodal/model 1/model 2/penalty/scoring.

## Notes and caveats

- Phase I `trust_source == "phase1"` is unreachable with real artifacts (all 765 Phase I
  brands are re-scored `phase2_scored`); it was reproduced by clearing the Phase II table
  in memory in a throwaway process, matching the Stage 9 simulation.
- Review samples are a static demonstration sample matched by brand, not a live
  inference path; brands without a sample show an explicit empty state, not an error.
- No backend model policy was changed for Stage 10; the only backend edit is the additive
  `evidence` field on the session-state `model2_brand_trust` block.
