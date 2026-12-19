# Phase II Implementation Plan

**Project Title:** Confidence-Aware Multimodal Brand Trust Assessment for E-Commerce Using Review Authenticity and Behavioural Evidence Fusion

**Integration Target:** Current Phase I repository (`backend/` + `recommendation/` + `frontend/`)

**Document Status:** Implemented (Stages 0-11 complete)

**Cross-references:** [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) (§16 Phase II architecture, data contracts, results, limitations) | [`PHASE2_STAGES.md`](PHASE2_STAGES.md) (stage tasks and gates) | [`README.md`](README.md) (project overview and quick start) | [`phase2_eval/reports/experiment4_report.md`](phase2_eval/reports/experiment4_report.md) (Experiment 4) | [`phase2_eval/reports/final_verification_checklist.md`](phase2_eval/reports/final_verification_checklist.md) (final verification)

---

## 1. Overview

Phase II extends the Phase I trust-aware recommender with a two-level, confidence-aware framework:

| Model | Level | Purpose | Output |
|---|---|---|---|
| **Model 1 — Confidence-Aware Brand Trust Fusion** | Brand | Fuses review authenticity risk, sentiment, Phase I behavioural anomalies, and brand reputation, weighted by evidence reliability | Brand trust score (0–1 / 0–100) + confidence + contributing evidence |
| **Model 2 — Multimodal Review Authenticity** | Individual review | Analyses review text, images, ratings, cross-modal consistency, and image reuse | Review authenticity risk score + confidence + explanation flags |

**Connection:** Model 2 scores each review → confidence-weighted aggregation to brand-level review risk (`R_b = sum(q_i * r_i) / sum(q_i)`) → fused with Phase I Isolation Forest behavioural suspiciousness → final brand trust score feeds the existing trust-aware ranking formula:

```
FinalScore = R(s,p) * (1 + alpha * P(purchase)) * (Trust^beta) * Psi(b)
```

**Core research contribution:** A two-level confidence-aware framework that integrates review-level multimodal authenticity analysis with brand-level behavioural and reputation evidence fusion, explicitly separating **trust estimate** from **confidence in that estimate**.

---

## 2. Guiding Rules

- **Do not modify Phase I model files** (`user-intent/`, `behavioral-analysis/`, `recommendation/ranking.py`, `recommendation/trust_integrator.py`). Integration happens only at the trust-lookup seam.
- Keep the existing backend contract: `trust_score` (0–1), `risk_level` (`Low`/`Medium`/`High`), `penalty_multiplier`, `scoring_status`. **Add** `confidence`, `evidence`, `phase2` fields — never remove old keys, so the ranker and dashboard keep working.
- Ship in vertical slices: every stage ends with a runnable artifact and a metric on disk, not just notebooks.
- All outputs are CSV/Parquet files (no external database), consistent with Phase I's zero-infrastructure design.

---

## 3. Current Phase I Integration Points

| Location | What exists today | Phase II use |
|---|---|---|
| `behavioral-analysis/data/processed/final_brand_trust_dataset.csv` | 766 scored brands: `brand, anomaly features, suspiciousness_score, risk_level, trust_score, trust_category, trust_interpretation, scoring_status` | Behavioural evidence source for Model 1; fallback for unmatched brands |
| `backend/service.py` → `BackendDataStore.get_brand_trust(brand)` (≈ line 273) | Loads `trust_dict` from Phase I trust CSV; applies fallback policies for unknown/unscored brands; returns `trust_score`, `risk_level`, `penalty_multiplier`, etc. | Replace lookup with a Phase II adapter that prefers new table and falls back to Phase I |
| `recommendation/config.py` | `RISK_PENALTIES = {"Low": 1.00, "Medium": 0.75, "High": 0.20}`, `ALPHA=1.0`, `BETA=1.0`, fallback priors | Reuse unchanged; ensure Phase II `risk_level` maps consistently |
| `recommendation/data/product_catalog.csv` | `product_id, category_code, brand, price, total_events, views, carts, purchases, popularity_score` | REES46 brand universe for matching to Amazon brands |
| `recommendation/data/model_comparison_table.csv` | Phase I baseline: Trust-Aware HitRate@10 = 0.941, NDCG@10 = 0.6078, HighRiskExposure@10 = 0% | Comparison baseline for Experiment 4 |
| `recommendation/tests/run_full_validation_suite.py` | Validation suite | Must still pass after backend integration |
| `frontend/` | React customer store + admin/FYP dashboard | Add trust + confidence display and review evidence panel |

---

## 4. Target Repository Structure

```
review-authenticity/                      # Model 2
  data/
    raw/                                  # YelpCHI/YelpNYC, Amazon Reviews 2023 + metadata
    interim/
    processed/
      review_features.parquet
      review_scores.csv                   # per-review output
  models/                                 # saved encoders, fusion model, calibrator
  src/
    config.py
    data_audit.py                         # Milestone 1 audit
    brand_matcher.py                      # REES46 <-> Amazon matching
    features_text.py                      # TF-IDF, DistilBERT/SBERT embeddings, sentiment/aspects
    features_image.py                     # EfficientNet-B0 embeddings, pHash, reuse
    consistency.py                        # CLIP text-image, rating-sentiment, image reuse
    train_text_baseline.py                # Experiment 1 baselines
    train_multimodal.py                   # reliability-aware fusion + modality mask
    calibrate.py                          # isotonic / Platt, ECE, Brier
    score_reviews.py                      # inference -> review_scores.csv
  notebooks/                              # exploration only, no pipeline logic

brand-trust-fusion/                       # Model 1
  data/
    processed/
      brand_matching.csv
      brand_review_evidence.csv           # aggregated from Model 2
      brand_trust_phase2.csv              # final output
  models/
  src/
    config.py
    aggregate_reviews.py                  # R_b = sum(q_i r_i)/sum(q_i)
    reliability.py                        # C_review, C_sentiment, C_behavior, C_reputation
    fusion_formula.py                     # explainable formula baseline
    fusion_lgbm.py                        # learned fusion + calibration
    ablation.py                           # Experiments 2 & 3
    export_integration.py                 # writes backend-consumable table
  reports/                                # metrics tables, plots

phase2_eval/                              # Experiment 4 + thesis tables
  src/eval_recommendation.py
  reports/
```

---

## 5. Work Breakdown & Milestones

| Milestone | Weeks | Scope | Deliverable | Acceptance Criteria |
|---|---|---|---|---|
| **M1 — Audit & decisions** | 1 | Dataset download/audit, label policy, category subset, brand matching v1 | `data_audit.md`, `brand_matching.csv`, frozen schema doc | Image-link coverage quantified; 1–2 Amazon categories selected; label source confirmed (YelpCHI/NYC proxy labels) |
| **M2 — Text baseline + sentiment** | 2 | TF-IDF+SVM, DistilBERT sentiment, aspect extraction | `review_features.parquet` (text cols), baseline metrics | Text-only fake-review model trained on YelpCHI; F1, PR-AUC, ROC-AUC, ECE reported on held-out split |
| **M3 — Image + consistency** | 3–4 | EfficientNet-B0 embeddings, pHash reuse, CLIP text–image similarity, rating–sentiment gap | `features_image.py`, `consistency.py`, merged feature table | Missing-image reviews handled via mask; consistency distributions visualised; no image never penalised for absence |
| **M4 — Model 2 fusion** | 5 | Reliability-aware intermediate fusion MLP + modality-presence mask, calibration | `review_scores.csv` (`review_id, risk, confidence, flags`) | Beats best single-modality baseline on PR-AUC; calibration ECE < 0.05; ablation table produced |
| **M5 — Brand aggregation** | 6 | Confidence-weighted aggregation + review-burst/similarity/verified-purchase/reviewer-concentration features | `brand_review_evidence.csv` | Every brand row has evidence counts + coverage ratio; unmatched brands flagged, not silently imputed |
| **M6 — Model 1 fusion** | 7–8 | Load Phase I trust/behaviour + review evidence; reliability estimators; formula fusion first, then LightGBM variant | `brand_trust_phase2.csv` | Formula and learned fusion compared; brand-level ablation (Experiment 2); trust and confidence separately output |
| **M7 — Robustness & calibration** | 9 | Experiment 3: drop 20% images / 30% text / 40% reviews / some behavioural signals; measure calibration + ranking stability | Robustness report + plots | Confidence degrades gracefully; no overconfident predictions under missingness (ECE tracked) |
| **M8 — Backend integration** | 10 | Adapter loading Phase II table with Phase I fallback; extend `get_brand_trust()`; additive API fields | Updated `service.py` adapter + tests | `/api/recommendations` response shape unchanged; `trust_score` range identical; Phase I validation suite passes; `/api/health` reports Phase II status |
| **M9 — Dashboard** | 11 | Trust + confidence badges, evidence breakdown, review-level authenticity panel | React components | Storefront shows no ML jargon; admin dashboard shows score, confidence, evidence sources, flagged reviews |
| **M10 — Final evaluation & docs** | 12 | Experiment 4 recommendation comparison vs 0.6078 NDCG@10 baseline; thesis tables/figures; limitations | `phase2_eval/reports/`, updated documentation | NDCG@10, Recall@10, Precision@10, RiskExposure@10, RiskReduction@10 reported for all 4 variants; proxy-label caveat documented |

**Scope control:** If time is tight, M2–M4 can use a single Amazon category + YelpCHI labels. CLIP is a stretch goal; an SBERT/text vs EfficientNet/image learned projection can substitute while keeping the cross-modal consistency concept.

---

## 6. Data Contracts (Define Early, Freeze in M1)

### 6.1 `review_scores.csv` (Model 2 output)

```text
review_id, product_id, brand_norm, review_time, rating,
review_risk, review_confidence,
sentiment_score, sentiment_label,
c_ti,           # text-image semantic consistency (CLIP cosine)
c_rs,           # rating-sentiment consistency = 1 - |R - S|
c_ir,           # image reuse / near-duplicate similarity signal
has_image, has_text, top_signal, model_version
```

### 6.2 `brand_review_evidence.csv` (Bridge table)

```text
brand_norm, amazon_brand, match_confidence, n_reviews, n_with_image,
review_risk_avg, review_risk_weighted, pct_high_risk_reviews,
pos_ratio, neg_ratio, neu_ratio, avg_sentiment,
rating_mean, rating_var, pct_1star, pct_5star,
review_burst_score, review_similarity_avg,
verified_purchase_ratio, reviewer_concentration,
evidence_quality_q, data_completeness
```

### 6.3 `brand_trust_phase2.csv` (Model 1 output → backend)

```text
brand, trust_score (0-1), confidence (0-1), risk_level, penalty_multiplier,
suspiciousness_score, trust_category,
scoring_status ("phase2_scored" | fallback),
review_risk, sentiment_risk, behavior_risk, reputation_risk,
evidence_coverage, match_confidence,
explanation (short text), component_json
```

### 6.4 `brand_matching.csv`

```text
rees46_brand, amazon_brand, match_method, match_confidence, verified_manual (bool)
```

Rules:
- `match_confidence >= 0.90` → auto-fused.
- `0.70–0.90` → requires manual verification.
- `< 0.70` → no direct fusion; brand remains Phase I only.
- `match_confidence` is retained as a feature in Model 1.

---

## 7. Backend Adapter Behavior

New loader in `backend/service.py` (e.g. `load_phase2_trust()`), used by `get_brand_trust()`:

1. **Brand in Phase II table** → return Phase II values; set `scoring_status = "phase2_scored"`; add `confidence`, `evidence`, `component_json`; derive `risk_level`/`penalty_multiplier` using the existing `RISK_PENALTIES` thresholds.
2. **Brand not in Phase II but in Phase I `trust_dict`** → existing Phase I behavior unchanged; `scoring_status = "scored"`; `confidence = None`.
3. **Unbranded / insufficient evidence** → existing fallback policies unchanged (`unknown`: trust 0.50, Psi 0.75; unscored: trust 0.75, Psi 0.75).

### 7.1 Additive API endpoints / fields

- `GET /api/admin/brand-trust/{brand}` → `trust_score`, `confidence`, `risk_level`, `components`, `evidence_coverage`, `explanation`.
- Extend `GET /api/admin/session-state` brand cards with `confidence`, `components`, `scoring_status`.
- `GET /api/products/{product_id}/reviews` → static sample of reviews with authenticity risk, confidence, and flagged signals (for the dashboard demonstration; served from a precomputed CSV, no live inference required).
- `/api/health` → add `model1_phase2` and `model2_multimodal` booleans.

---

## 8. Experiments & Evaluation Tables (Thesis Deliverables)

### Experiment 1 — Review authenticity ablation (M4)
Compare:
1. TF-IDF + SVM
2. BERT/DistilBERT only
3. Image-only (EfficientNet/ResNet)
4. Text + image fusion
5. Text + image + rating
6. Proposed: + cross-modal consistency + confidence-aware fusion

Metrics: Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC, ECE, Brier Score.

### Experiment 2 — Brand trust comparison (M6)
Compare:
1. Rating-only brand score
2. Sentiment-only brand score
3. Phase I behavioural score
4. Review authenticity + sentiment
5. Behaviour + review evidence
6. Proposed confidence-aware fusion

Metrics: brand-risk agreement, calibration, evidence coverage, trust distribution.

### Experiment 3 — Missing-data robustness (M7)
Artificially remove: 20% of review images, 30% of review text, 40% of review records, selected behavioural signals.
Report calibration (ECE), trust rank stability (Spearman correlation vs full-data ranking), and confidence shifts.

### Experiment 4 — Recommendation performance (M10)
Compare:
1. Phase I recommendation (baseline NDCG@10 = 0.6078)
2. Phase I + review-based trust
3. Phase I + multimodal review authenticity
4. Phase I + complete confidence-aware brand trust

Metrics: NDCG@10, Recall@10, Precision@10, RiskExposure@10, RiskReduction@10.
Report relevance and risk separately; do not claim improved trust necessarily implies improved relevance.

---

## 9. Technical Decisions to Lock in M1

| Topic | Default Choice | Fallback |
|---|---|---|
| Fake-review labels | YelpCHI (+ YelpNYC) proxy labels | Weak supervision from high-confidence rule signals on Amazon — documented as limitation |
| Amazon scope | 1–2 categories with most review images | Single category; report image coverage honestly |
| Brand linking | Normalised name + manual review for 0.70–0.95 band; only ≥0.90 auto-fuse, retain `match_confidence` | Fuse at category level if direct brand links are too sparse |
| Text encoder | DistilBERT (sentiment) + Sentence-BERT (embeddings) | TF-IDF + SVM and VADER baseline only |
| Image encoder | EfficientNet-B0, frozen features | MobileNetV3 |
| Text–image similarity | CLIP cosine | SBERT text vs EfficientNet image via learned projection |
| Fusion | Formula-first (explainable) + LightGBM/MLP comparison | Formula only |
| Calibration | Isotonic regression on held-out split | Platt scaling |
| Storage | Parquet/CSV files | No PostgreSQL needed; consistent with Phase I |

---

## 10. Risk Register & Mitigations

| Risk | Mitigation |
|---|---|
| No image URLs / poor image coverage in Amazon Reviews 2023 | Audit in M1 before designing Model 2; use image-enabled subset; report coverage |
| Brand mismatch REES46 ↔ Amazon | Manual verification table, `match_confidence` feature, never force low-confidence matches |
| Proxy labels ≠ ground truth | State explicitly in methodology; evaluate calibration and robustness, not just accuracy |
| Scope explosion (3 modalities + 2 models + integration) | Freeze mandatory core: text sentiment, rating consistency, pHash reuse, formula fusion; CLIP and learned fusion are stretch goals |
| Breaking Phase I ranker | Adapter wrapper + run `recommendation/tests/run_full_validation_suite.py` after integration |
| Overclaiming novelty | Frame contribution as two-level confidence-aware integration; cite uncertainty/multimodal papers as motivation |

---

## 11. Sprint 1 Checklist (This Week)

1. Create folder skeletons and `config.py` for `review-authenticity/` and `brand-trust-fusion/`.
2. Write `review-authenticity/src/data_audit.py`: count reviews, images, brands, ratings per Amazon category; sample YelpCHI label balance.
3. Produce `brand_matching.csv` v1: REES46 `product_catalog.csv` brands vs Amazon brands (exact/normalised match + candidate scores).
4. Decide category subset and label plan; write `data_audit.md` with numbers.
5. Set up the Experiment 1 harness (train/val/test split script + metrics function) so every model from M2 onward logs to one comparison table.

**Definition of done for Sprint 1:** a one-page audit with image coverage, brand-match coverage, chosen category(ies), and the label decision — no modelling yet.

---

## 12. Deliverables Summary

| Deliverable | Location |
|---|---|
| Per-review authenticity scores | `review-authenticity/data/processed/review_scores.csv` |
| Brand-level review evidence | `brand-trust-fusion/data/processed/brand_review_evidence.csv` |
| Final Phase II brand trust table | `brand-trust-fusion/data/processed/brand_trust_phase2.csv` |
| Brand matching table | `brand-trust-fusion/data/processed/brand_matching.csv` |
| Model 2 fusion model + calibrator | `review-authenticity/models/` |
| Model 1 fusion models | `brand-trust-fusion/models/` |
| Experiment reports (Exps 1–4) | `review-authenticity/reports/`, `brand-trust-fusion/reports/`, `phase2_eval/reports/` |
| Integrated backend + dashboard | `backend/service.py`, `backend/main.py`, `frontend/src/` |
| Updated technical docs | `TECHNICAL_DOCUMENTATION.md` (Phase II section) |
