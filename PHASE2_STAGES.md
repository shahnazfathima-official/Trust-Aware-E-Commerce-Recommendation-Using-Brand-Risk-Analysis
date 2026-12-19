# Phase II — Staged Implementation Guide

**Companion to:** `PHASE2_IMPLEMENTATION_PLAN.md`
**Technical reference:** [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) (§16 Phase II extension) | **Project overview:** [`README.md`](README.md)
**Purpose:** Break Phase II into sequential, independently verifiable stages. Each stage has inputs, tasks, outputs, and a gate that must pass before moving on.
**Status:** Stages 0-11 complete; Stage 11 final evidence in [`phase2_eval/reports/stage11_gate.json`](phase2_eval/reports/stage11_gate.json), [`phase2_eval/reports/final_verification_checklist.md`](phase2_eval/reports/final_verification_checklist.md) and [`phase2_eval/reports/experiment4_report.md`](phase2_eval/reports/experiment4_report.md).

---

## Stage Dependency Map

```
Stage 0 (Setup)
   |
Stage 1 (Data Audit, Labels, Brand Matching)
   |
   +----------------------------+
   |                            |
Stage 2 (Text + Sentiment)   Stage 3A (Image Features + pHash)
   |                            |
   +-------------+--------------+
                 |
            Stage 3B (Cross-Modal Consistency)
                 |
            Stage 4 (Model 2 Fusion + Calibration)
                 |
            Stage 5 (Brand Review Evidence)
                 |
            Stage 6 (Model 1 Formula Fusion)
                 |
            Stage 7 (Learned Fusion + Ablations)
                 |
            Stage 8 (Missing-Data Robustness)
                 |
            Stage 9 (Backend Integration)
                 |
            Stage 10 (Dashboard UI)
                 |
            Stage 11 (Recommendation Evaluation + Docs)
```

Stages 2 and 3A can run in parallel. Everything after Stage 3B is sequential.

---

## Stage 0 — Project Setup

**Goal:** Create the module skeleton and shared configuration without touching Phase I.

**Tasks**
1. Create directories:
   - `review-authenticity/{data/{raw,interim,processed},models,src,notebooks}`
   - `brand-trust-fusion/{data/processed,models,src,reports}`
   - `phase2_eval/{src,reports}`
2. Add `review-authenticity/src/config.py` and `brand-trust-fusion/src/config.py` with paths, random seed, metric settings, and Phase I paths (`behavioral-analysis/data/processed/final_brand_trust_dataset.csv`, `recommendation/data/product_catalog.csv`).
3. Add an empty experiment log table (CSV) with columns: `experiment, model, split, accuracy, precision, recall, f1, pr_auc, roc_auc, ece, brier, notes`.
4. Add `.gitignore` entries for raw data and large model files if not already covered.

**Outputs:** folder tree + configs + metrics log template.

**Gate:** `python -c "import review_authenticity...config"` equivalent import check works; no Phase I files changed (`git status` confirms).

**Estimate:** 0.5 day.

---

## Stage 1 — Data Audit, Label Decision & Brand Matching

**Goal:** De-risk the hardest unknowns (labels, image availability, cross-dataset brand linkage) before any modelling.

**Tasks**
1. Download/place datasets:
   - YelpCHI / YelpNYC (proxy authenticity labels).
   - Amazon Reviews 2023 for the chosen category(ies) + product metadata.
   - Confirm existing REES46 Phase I data paths (already in repo).
2. Write `review-authenticity/src/data_audit.py`:
   - Per-category counts of reviews, unique products, unique brands.
   - Image-link coverage: % reviews with linked images, % products with metadata images.
   - Rating distribution, review time range, verified-purchase availability.
   - YelpCHI label balance (fake/genuine proxy counts).
3. Write `brand-trust-fusion/src/brand_matcher.py`:
   - Normalise brand names (lowercase, strip suffixes like "official", "products", punctuation).
   - Exact + fuzzy candidates (`rapidfuzz`) → `brand_matching.csv` with `match_confidence`.
   - Auto-accept ≥ 0.90; flag 0.70–0.90 for manual verification; drop < 0.70 from direct fusion.
4. Write `data_audit.md` summarising coverage, chosen category subset, label strategy, and limitations (proxy labels ≠ ground truth).

**Outputs**
- `review-authenticity/src/data_audit.py`, `brand-trust-fusion/src/brand_matcher.py`
- `brand-trust-fusion/data/processed/brand_matching.csv`
- `data_audit.md`

**Gate:** Audit numbers documented; category subset chosen; image coverage quantified; label plan stated; brand match coverage reported.

**Estimate:** 2–3 days.

---

## Stage 2 — Text Modality: Sentiment & Text-Only Authenticity Baseline

**Goal:** Build text features and the first supervised authenticity baseline.

**Tasks**
1. `features_text.py`:
   - Sentiment: TF-IDF + SVM baseline (fast), then DistilBERT sentiment classifier (pretrained/fine-tuned on a sentiment dataset).
   - Aspect sentiment extraction (quality, price, packaging, durability, delivery, customer service).
   - SBERT/DistilBERT embeddings saved alongside metadata.
   - Review-level structural features: length, repetition ratio, exclamation/caps density, specificity proxy.
2. `train_text_baseline.py`:
   - Train TF-IDF + SVM and BERT-only classifiers on YelpCHI with stratified train/val/test split.
   - Log Precision, Recall, F1, PR-AUC, ROC-AUC, ECE, Brier to the experiment log.
3. Save `review-authenticity/data/processed/review_features.parquet` (text columns + sentiment).

**Outputs:** feature parquet, trained text baseline model(s), metrics row(s) in experiment log.

**Gate:** Text-only baseline trained; metrics logged; class imbalance handled (class weights or threshold tuning); no leakage (split by reviewer/product where appropriate).

**Estimate:** 3–4 days.

---

## Stage 3A — Image Modality & Reuse Signals

**Goal:** Extract image embeddings and detect cross-review image reuse.

**Tasks**
1. `features_image.py`:
   - Download/cache review/product images for the selected subset.
   - EfficientNet-B0 (frozen) embeddings; store `image_id → embedding`.
   - Perceptual hash (pHash) for near-duplicate detection.
   - Reuse signal `c_ir`: proportion of highly similar images within a brand/time window and globally.
2. Handle missing images explicitly: `has_image = 0`, never impute as suspicious.
3. Sanity checks: nearest-neighbour examples of near-duplicate images; embedding dimensionality check.

**Outputs:** image embedding store, pHash table, updated feature parquet with image-level columns.

**Gate:** Image coverage matches audit expectation; reuse signal computed; missing-image rows preserved with mask; sample near-duplicate pairs reviewed manually.

**Estimate:** 3–4 days.

---

## Stage 3B — Cross-Modal Consistency

**Goal:** Compute explicit agreement signals between modalities.

**Tasks**
1. `consistency.py`:
   - `c_ti` (text–image semantic consistency): CLIP cosine between review text and attached image. If CLIP unavailable, project SBERT text and EfficientNet image embeddings into a shared space.
   - `c_rs` (rating–sentiment consistency): `1 - |normalized_rating - sentiment_score|`.
   - `c_ir` (image reuse): finalised from Stage 3A.
2. Distribute/plot consistency scores; verify low-consistency cases make sense qualitatively.
3. Document that low `c_ti` is a suspiciousness indicator only, not proof of fake review.

**Outputs:** consistency columns in feature parquet, distribution plots in `review-authenticity/reports/`.

**Gate:** All three consistency signals present for available modalities; missing modalities masked; qualitative spot-check documented.

**Estimate:** 3–4 days.

---

## Stage 4 — Model 2: Reliability-Aware Multimodal Fusion & Calibration

**Goal:** Train the review authenticity classifier and produce calibrated per-review outputs.

**Tasks**
1. `train_multimodal.py`:
   - Input vector `H = [T, I, R, c_ti, c_rs, c_ir, has_image, has_text]`.
   - Reliability-aware intermediate fusion MLP; modality-presence mask so missing modality is not treated as evidence.
   - Train on labelled data (YelpCHI) or transfer with documented protocol; evaluate on held-out test.
2. `calibrate.py`:
   - Isotonic regression (fallback Platt) on validation split.
   - Report ECE and Brier before/after calibration.
3. `score_reviews.py`:
   - Inference over the Amazon/aligned review set → `review-authenticity/data/processed/review_scores.csv` with `review_risk`, `review_confidence`, `top_signal`, consistency values.
4. Log Experiment 1 ablation rows (TF-IDF+SVM, BERT-only, image-only, text+image, +rating, proposed).

**Outputs:** `review_scores.csv`, saved fusion model + calibrator in `review-authenticity/models/`, Experiment 1 table.

**Gate:** Proposed model beats best single-modality baseline on PR-AUC; calibrated ECE < 0.05; all ablation rows logged.

**Estimate:** 4–5 days.

---

## Stage 5 — Bridge: Brand-Level Review Evidence Aggregation

**Goal:** Aggregate review-level Model 2 outputs into brand-level evidence features for Model 1.

**Tasks**
1. `aggregate_reviews.py`:
   - Confidence-weighted average: `R_b = sum(q_i * r_i) / sum(q_i)`.
   - Also compute simple average, % high-risk reviews, review count, image count.
   - Sentiment ratios (pos/neg/neu) and avg sentiment.
   - Brand reputation: rating mean/variance, % 1-star, % 5-star.
   - Behavioural review patterns: burst score (time-window concentration), review-similarity average, verified-purchase ratio, reviewer concentration.
   - `evidence_quality_q`, `data_completeness`, `match_confidence` join.
2. Join `brand_matching.csv`; output `brand_review_evidence.csv`.
3. Validate: compare brand distributions for matched vs unmatched; check no silent default values.

**Outputs:** `brand-trust-fusion/data/processed/brand_review_evidence.csv`.

**Gate:** Each brand row has counts + coverage; matched brand count documented; unmatched brands explicitly flagged.

**Estimate:** 2–3 days.

---

## Stage 6 — Model 1: Confidence-Aware Fusion (Formula Version)

**Goal:** Implement the explainable formula-based brand trust fusion and reliability estimators.

**Tasks**
1. `reliability.py`:
   - `C_review = N/(N+k) * Q_review`, similarly for sentiment, behaviour (Phase I interaction evidence), and reputation.
   - Missingness handling (no behavioural data → low confidence, not zero trust).
2. `fusion_formula.py`:
   - Normalise signals R, S, B, P to 0–1.
   - Weights `w_i = C_i * exp(z_i) / sum_j C_j * exp(z_j)` with initial/learned `z`.
   - `T_b = 100 * [1 - (w1*R + w2*(1-S) + w3*B + w4*(1-P))]`.
   - Brand confidence `f(C_review, C_sentiment, C_behavior, C_reputation)` (e.g. weighted mean coverage).
   - Output component breakdown + short explanation text.
3. Map trust to `risk_level` using documented thresholds consistent with Phase I penalty semantics (`Low/Medium/High` → `RISK_PENALTIES`).
4. Produce `brand_trust_phase2.csv` v1 and Experiment 2 rows for rating-only, sentiment-only, Phase I behavioural, and formula fusion.

**Outputs:** `brand-trust-fusion/src/reliability.py`, `fusion_formula.py`, `brand_trust_phase2.csv` (v1), reports.

**Gate:** Trust and confidence are distinct columns with sensible distributions; confidence drops for low-evidence brands; fallback brands preserved.

**Estimate:** 3–4 days.

---

## Stage 7 — Learned Fusion + Brand-Level Ablation

**Goal:** Add a learned fusion variant and compare it with the formula approach.

**Tasks**
1. `fusion_lgbm.py`:
   - Features: review risk, sentiment, Phase I suspiciousness, reputation, coverage/confidence features, `match_confidence`.
   - Label/target: defensible brand-risk target (e.g. held-out anomaly/risk proxy or weakly supervised risk band) — document clearly.
   - Train LightGBM with calibration; compare against formula fusion.
2. `ablation.py`:
   - Experiment 2 full table: rating-only, sentiment-only, Phase I behavioural, review+sentiment, behaviour+review, formula fusion, learned fusion.
   - Save metrics + plots.

**Outputs:** `fusion_lgbm.py`, final `brand_trust_phase2.csv` (selected approach documented), Experiment 2 report.

**Gate:** Formula vs learned comparison complete; chosen approach justified in writing (explainability vs performance); `brand_trust_phase2.csv` schema frozen.

**Estimate:** 3–4 days.

---

## Stage 8 — Missing-Data Robustness & Calibration Stress Test

**Goal:** Demonstrate confidence-awareness under degraded evidence (Experiment 3).

**Tasks**
1. Write robustness runner that masks: 20% images, 30% text, 40% review records, subset behavioural signals.
2. For each condition, recompute trust + confidence; report ECE, Brier, trust rank stability (Spearman vs full-data), and mean confidence drop.
3. Produce plots + table.

**Outputs:** `brand-trust-fusion/reports/robustness_*`, Experiment 3 table.

**Gate:** Report shows confidence decreases appropriately without wild trust swings; calibration remains acceptable; conclusions recorded.

**Estimate:** 2–3 days.

---

## Stage 9 — Backend Integration (Additive)

**Goal:** Wire Phase II trust table into the FastAPI backend with full Phase I fallback.

**Tasks**
1. In `backend/service.py`:
   - Add loader for `brand-trust-fusion/data/processed/brand_trust_phase2.csv`.
   - Update `BackendDataStore.get_brand_trust()`: Phase II → Phase I scored → existing fallbacks. Preserve all existing keys; add `confidence`, `components`, `scoring_status` values.
   - Ensure `penalty_multiplier` still derives from `RISK_PENALTIES` via `risk_level`.
2. In `backend/main.py`:
   - Add `GET /api/admin/brand-trust/{brand}`.
   - Extend `/api/admin/session-state` brand metrics additively.
   - Add `GET /api/products/{product_id}/reviews` reading a static sample CSV (review risk, confidence, flags).
   - Update `/api/health` with Phase II flags.
3. Add tests: Phase II brand returns new fields; Phase I brand still works; unknown brand fallback unchanged; `/api/recommendations` response schema unchanged.
4. Run `recommendation/tests/run_full_validation_suite.py` and backend smoke tests.

**Outputs:** updated backend files, adapter tests, health check flags.

**Gate:** Phase I validation suite passes; API regression checks pass; rank comparison unchanged for fallback brands; no breaking schema change.

**Estimate:** 3–4 days.

---

## Stage 10 — Dashboard UI

**Goal:** Surface trust + confidence + evidence on the admin dashboard without leaking ML jargon to the storefront.

**Tasks**
1. Add trust score + confidence badge component (confidence visually separate from score).
2. Evidence breakdown panel (review risk, sentiment, behaviour, reputation + coverage).
3. Review authenticity panel on admin (sample reviews with risk, confidence, flagged signal, missing-modality indicator).
4. Update API client in `frontend/src/services/` and verify storefront unaffected.
5. Manual E2E check: live session events → dashboard telemetry updates.

**Outputs:** updated React pages/components.

**Gate:** Storefront remains free of ML terminology; dashboard shows confidence + evidence correctly for a Phase II brand, a Phase I-only brand, and an unknown brand; `npm run build` succeeds.

**Estimate:** 3–4 days.

---

## Stage 11 — Recommendation Evaluation & Documentation

**Goal:** Run Experiment 4, finalise thesis tables, and document limitations.

**Tasks**
1. `phase2_eval/src/eval_recommendation.py`:
   - Evaluate four variants: Phase I baseline (NDCG@10 0.6078), + review trust, + multimodal authenticity, + full confidence-aware trust.
   - Metrics: NDCG@10, Recall@10, Precision@10, RiskExposure@10, RiskReduction@10.
   - Report relevance and risk separately; no conflating claims.
2. Generate final tables/figures in `phase2_eval/reports/`.
3. Update `TECHNICAL_DOCUMENTATION.md` (Phase II architecture, data contracts, results, limitations: proxy labels, coverage, dataset mismatch).
4. Final regression run of Phase I suite + Phase II smoke tests; tag/commit.

**Outputs:** Experiment 4 report, updated docs, final verification checklist.

**Gate:** All four experiments documented with metrics; limitations stated; repository tests pass; README/plan cross-referenced.

**Status:** Complete. Evidence: `phase2_eval/reports/experiment4_report.md`, `phase2_eval/reports/final_verification_checklist.md`, `phase2_eval/reports/stage11_gate.json`; technical documentation in `TECHNICAL_DOCUMENTATION.md` §16.

**Estimate:** 4–5 days.

---

## Summary Timeline

| Stage | Focus | Days |
|---|---|---|
| 0 | Setup | 0.5 |
| 1 | Audit, labels, brand matching | 2–3 |
| 2 | Text + sentiment baseline | 3–4 |
| 3A | Image features + reuse | 3–4 |
| 3B | Cross-modal consistency | 3–4 |
| 4 | Model 2 fusion + calibration | 4–5 |
| 5 | Brand evidence aggregation | 2–3 |
| 6 | Model 1 formula fusion | 3–4 |
| 7 | Learned fusion + ablation | 3–4 |
| 8 | Robustness | 2–3 |
| 9 | Backend integration | 3–4 |
| 10 | Dashboard UI | 3–4 |
| 11 | Rec evaluation + docs | 4–5 |

**Critical path:** Stage 1 → 2 → 3A → 3B → 4 → 5 → 6 → 7 → 8 → 9 → 11. Stage 10 can overlap with Stage 11 once the backend fields are stable.

**Hard stop-and-review checkpoints:** end of Stage 1 (data feasibility), Stage 4 (Model 2 quality), Stage 7 (Model 1 approach chosen), Stage 9 (no Phase I regression).
