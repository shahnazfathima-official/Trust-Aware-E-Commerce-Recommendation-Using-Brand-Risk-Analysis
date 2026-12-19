# Trust-Aware E-Commerce Recommendation System

Final Year Project combining a Phase I trust-aware recommender (user purchase intent + behavioural brand risk) with a **Phase II confidence-aware multimodal brand trust extension** (multimodal review authenticity + evidence fusion).

## Documentation map

| Document | What it covers |
|---|---|
| [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) | Complete Phase I system reference plus Phase II extension (§16: architecture, data contracts, results, limitations) |
| [`PHASE2_IMPLEMENTATION_PLAN.md`](PHASE2_IMPLEMENTATION_PLAN.md) | Phase II research design, model definitions, deliverables |
| [`PHASE2_STAGES.md`](PHASE2_STAGES.md) | Stage-by-stage tasks, outputs and gates (Stages 0-11) |
| [`phase2_eval/reports/experiment4_report.md`](phase2_eval/reports/experiment4_report.md) | Experiment 4: recommendation relevance and risk evaluation across four trust variants |
| [`phase2_eval/reports/final_verification_checklist.md`](phase2_eval/reports/final_verification_checklist.md) | Final regression, smoke-test and gate evidence |
| [`behavioral-analysis/README.md`](behavioral-analysis/README.md) | Phase I behavioural brand-risk model |
| [`recommendation/README.md`](recommendation/README.md) | Phase I trust-aware ranking and evaluation engine |
| [`frontend/README.md`](frontend/README.md) | React + Vite frontend |

## Repository layout

```text
behavioral-analysis/    Phase I behavioural anomaly model (Isolation Forest brand risk)
user-intent/            Phase I purchase-intent stacking ensemble
recommendation/         Phase I candidate generation, ranking, evaluation (unchanged by Phase II)
review-authenticity/    Phase II Model 2: multimodal review authenticity + calibration
brand-trust-fusion/     Phase II Model 1: brand review evidence + confidence-aware fusion
phase2_eval/            Phase II evaluation scripts, Experiment 4 artifacts, stage gates/reports
backend/                FastAPI service (Phase II additions are additive/opt-in)
frontend/               React storefront + admin dashboard (trust/confidence/evidence UI)
```

## Phase I summary

- Purchase intent: stacking meta-ensemble on REES46 clickstream sessions.
- Brand risk: Isolation Forest behavioural anomaly score mapped to brand trust (`final_brand_trust_dataset.csv`).
- Ranking: `score = base_relevance * (1 + alpha * purchase_probability) * trust_score^beta * Psi(risk_level)`, with `alpha=1`, `beta=1`, `Psi={Low:1.00, Medium:0.75, High:0.20}`.
- Phase I Trust-Aware benchmark (1,000 sessions, Top-10): NDCG@10 **0.6078**, Recall@10 0.941, Precision@10 0.0956, High-risk exposure 0.00%.

## Phase II summary

Phase II adds a two-level confidence-aware framework without modifying Phase I model code:

1. **Model 2 — Multimodal Review Authenticity** (`review-authenticity/`): text sentiment/authenticity, image branch, cross-modal consistency, reliability-aware fusion and isotonic calibration. YelpCHI `training_data.csv` is the supervised proxy-label source; Amazon All_Beauty has no authenticity labels and `verified_purchase` is never a label.
2. **Model 1 — Confidence-Aware Brand Trust Fusion** (`brand-trust-fusion/`): fuses review authenticity risk, sentiment risk, Phase I behavioural risk and reputation risk with reliability-proportional weights, producing `trust_score` **and** an explicit `confidence` / `evidence_coverage`. Missing modalities are masked, never imputed as suspicious. The deployed model is the frozen `Formula_ConfidenceAware_Fusion_v1`; the learned LightGBM fusion was rejected as circular.
3. **Additive integration** (`backend/`, `frontend/`): three-tier trust resolution (`phase2_scored` -> Phase I `scored` -> explicit fallback), legacy API keys preserved, admin dashboard badges for confidence, zero-confidence fallbacks and provisional risk relaxations; storefront remains free of ML terminology.

### Four experiments

| Experiment | Evidence |
|---|---|
| 1 — Review authenticity ablation/calibration | [`review-authenticity/reports/stage4_summary.md`](review-authenticity/reports/stage4_summary.md) |
| 2 — Brand trust fusion agreement benchmark | [`brand-trust-fusion/reports/stage7_ablation_report.md`](brand-trust-fusion/reports/stage7_ablation_report.md) |
| 3 — Missing-data robustness stress test | [`brand-trust-fusion/reports/robustness_report.md`](brand-trust-fusion/reports/robustness_report.md) |
| 4 — Recommendation performance (four variants) | [`phase2_eval/reports/experiment4_report.md`](phase2_eval/reports/experiment4_report.md) |

Experiment 4 replays the frozen Phase I 1,000-session candidate pool through the unchanged ranking formula. Phase I baseline NDCG@10 is reproduced exactly (0.607796). Relevance and risk are reported separately:

| Variant | NDCG@10 | Recall@10 | Precision@10 | Own-label High-risk@10 | Phase I-anchored High-risk@10 | Mean trust@10 |
|---|---:|---:|---:|---:|---:|---:|
| V1 Phase I baseline | 0.6078 | 0.9410 | 0.0956 | 0.00% | 0.00% | 0.6991 |
| V2 + review-based trust | 0.6150 | 0.9490 | 0.0964 | 0.00% | 0.38% | 0.6902 |
| V3 + multimodal authenticity | 0.6158 | 0.9480 | 0.0963 | 0.00% | 1.77% | 0.6948 |
| V4 full confidence-aware trust | 0.6143 | 0.9500 | 0.0965 | 0.00% | 0.33% | 0.6966 |

Phase II variants show only small relevance changes; own-label High-risk exposure saturates at 0.00%, and the small Phase I-anchored exposure comes from three Stage 9 band relaxations (`lg`, `huggies`, `oppo`), two of which are provisional. No claim is made that Phase II reduces risk or monotonically improves relevance.

### Key limitations

- **Proxy labels:** YelpCHI supplies supervised authenticity labels; Amazon has no authenticity ground truth. The image branch uses weak text-teacher pseudo-labels on a 3,000-review sample.
- **Coverage:** only 169 / 1,746 REES46 brands are exact-matched to Amazon review evidence (11,828 / 694,252 review scores, 1.70%); 96 fuzzy suggestions are withheld and 1,481 brands are unmatched. In the Experiment 4 candidate pool, 77 / 738 brands have any matched review evidence.
- **Dataset mismatch:** Model 2 evidence is YelpCHI + Amazon All_Beauty, while recommendation evaluation uses the REES46 clickstream candidate pool.
- **Benchmark replay:** `2019-Oct.csv` is absent (gitignored), so Experiment 4 replays the frozen candidate cache and cannot regenerate candidates. Recall@10 follows the Phase I hit-based convention.
- **Risk-band relaxations:** `oppo` and `lg` are provisional (confidence < 0.60) and the dashboard displays mandatory warning badges.
- **Fallback safety:** the constant 0.75 fallback is only safe because confidence collapses to 0 and the UI shows an explicit zero-confidence badge.

Full details are in [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) §16.9 and [`phase2_eval/reports/experiment4_report.md`](phase2_eval/reports/experiment4_report.md).

## Quick start

Backend (from repository root; requires Python with FastAPI/uvicorn dependencies):

```powershell
uvicorn backend.main:app --reload --port 8000
```

Frontend:

```powershell
cd frontend
npm install
npm run dev
```

### Product imagery

The storefront shows real product photos bundled locally, so the demo works offline:

- `frontend/public/products/photos/product-<id>.jpg` - curated exact brand/model photos (e.g. Epson EcoTank L3150, Electrolux EWH 50 Royal, Sony WH-1000XM4).
- `frontend/public/products/photos/<brand>--<category>.jpg` - brand+category product photos for the featured catalog brands (e.g. `meizu--smartphone.jpg`, `ariston--water-heater.jpg`).
- `frontend/public/products/*.svg` - category illustrations used only when a brand/model has no cached photo (unbranded `Apex` placeholders).

`frontend/public/products/photos/manifest.json` records the source page, source domain and retrieval date for every photo. Photos belong to their respective retailers/manufacturers and are included for educational FYP demonstration. To refresh or extend the set:

```powershell
python -X utf8 scripts/fetch_product_photos.py --mode all
```

## Validation and gates

```powershell
# Phase I regression suite (71/73 expected: 2 pre-existing failures due to absent gitignored 2019-Oct.csv)
python -X utf8 recommendation/tests/run_full_validation_suite.py

# Phase II backend smoke suite (44 checks)
python -X utf8 phase2_eval/src/stage9_backend_smoke.py

# Re-run Experiment 4 and regenerate report tables/figures
python -X utf8 phase2_eval/src/eval_recommendation.py
python -X utf8 phase2_eval/src/log_stage11.py

# Stage 11 final gate (evaluation, baseline reproduction, docs, regression, smoke, UI build)
python -X utf8 phase2_eval/src/stage11_gate.py
```

Stage 10 dashboard UI gate (45 checks, includes `npm run build`):

```powershell
python -X utf8 phase2_eval/src/stage10_gate.py
```

Final gate evidence is written to `phase2_eval/reports/stage11_gate.json` and `phase2_eval/reports/final_verification_checklist.md`.
