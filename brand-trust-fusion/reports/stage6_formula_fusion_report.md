# Stage 6 - Model 1: Confidence-Aware Brand Trust Fusion (Formula v1)

- Output: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\data\processed\brand_trust_phase2.csv`
- Rows: **1,763** brands (union of 1,746 `brand_matching.csv` brands and 765 Phase I trust brands; 17 Phase I brands are not in Brand Matching)
- Schema: frozen 16-column `BRAND_TRUST_PHASE2_COLUMNS` (exact order)
- `phase2_scored`: **868**; `fallback`: **895**
- Risk levels (all rows): {'Medium': 954, 'Low': 802, 'High': 7}; phase2_scored only: {'Low': 802, 'Medium': 59, 'High': 7}; fallback rows: {'Medium': 895}
- Trust categories: {'Insufficient Evidence': 895, 'High Trust': 802, 'Medium Trust': 59, 'Low Trust': 7}
- Model parameters: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\models\formula_fusion_params.json`

## Formula

- Signals (risk-oriented, 0-1, higher = riskier): `R = review_risk`, `1-S = 1 - (avg_sentiment+1)/2`, `B = Phase I suspiciousness_score`, `1-P = 1 - (rating_mean-1)/4`.
- Weight: `w_i = C_i * exp(z_i) / sum_j C_j * exp(z_j)` with `z = [0.0, 0.0, 0.0, 0.0]` (source order: review, sentiment, behavior, reputation).
- Trust: `trust = 1 - sum_i w_i * risk_i` stored on 0-1 (equivalent to plan's `T/100`).
- Reliability: `C_m = N_m/(N_m+k_m) * Q_m` with `k = {"review": 10.0, "sentiment": 10.0, "behavior": 5.0, "reputation": 10.0}`; `N_review=n_reviews, Q_review=evidence_quality_q`; `N_sentiment=n_reviews*label_coverage, Q_sentiment=label_coverage`; `N_behavior=Phase I total_events, Q_behavior=1`; `N_reputation=n_reviews, Q_reputation=1`.
- Confidence: equal-source mean `mean(C_review, C_sentiment, C_behavior, C_reputation)` (distinct from trust; drops when sources are missing or sparse).
- Evidence coverage: fraction of the 4 sources available.
- Risk thresholds: trust > 0.67 -> Low risk / High Trust (penalty 1.0); trust <= 0.33 -> High risk / Low Trust (penalty 0.2); otherwise Medium risk / Medium Trust (penalty 0.75).
- Fallback (no behavioral record AND no matched review evidence): trust=0.75, suspiciousness=0.25, risk=Medium, penalty=0.75, category='Insufficient Evidence', confidence=0, signals=NaN.

## Evidence groups (confidence-awareness gate)

| Group | Brands | Mean trust | Mean confidence | Mean coverage | Low-confidence % | Risk levels |
|---|---:|---:|---:|---:|---:|---|
| behavior_and_review | 66 | 0.8108 | 0.5025 | 1.0 | 27.27 | {'Low': 61, 'Medium': 5} |
| behavior_only | 699 | 0.8566 | 0.2372 | 0.25 | 100.0 | {'Low': 650, 'Medium': 45, 'High': 4} |
| review_only | 103 | 0.7904 | 0.32 | 0.75 | 56.31 | {'Low': 91, 'Medium': 9, 'High': 3} |
| fallback | 895 | 0.75 | 0.0 | 0.0 | 100.0 | {'Medium': 895} |

- Confidence ordering full-evidence (0.5025) > behavior-only (0.2372) > fallback (0.0); full > review-only (0.32); **PASS**.
- Behavior-only scored brands keep Phase I trust exactly (max abs diff 5e-05).
- Trust vs confidence correlation across all rows: 0.3455 (distinct columns).

## Trust distributions (phase2_scored)

| Distribution | Mean | Median | q10 | q90 | Min | Max |
|---|---:|---:|---:|---:|---:|---:|
| trust_score | 0.8452 | 0.8798 | 0.6925 | 0.9573 | 0.1664 | 0.9919 |
| confidence | 0.2672 | 0.2443 | 0.2109 | 0.3821 | 0.0455 | 0.9275 |
| evidence_coverage | 0.3664 | 0.25 | 0.25 | 0.75 | 0.25 | 1.0 |

## Experiment 2 (Stage 6 rows)

Evaluation subset: 66 brands with both Phase I behavioral record and matched review evidence. Proxy target: Phase I elevated behavioral risk (trust <= 0.67; 6 positives). Threshold: risk >= 0.33.

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier | Spearman vs Phase I trust | Mean coverage | Mean confidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rating_Only_BrandScore | 0.1061 | 0.0794 | 0.8333 | 0.1449 | 0.0799 | 0.3972 | 0.7009 | 0.6099 | 0.1399 | 0.25 | n/a |
| Sentiment_Only_BrandScore | 0.7727 | 0.1538 | 0.3333 | 0.2105 | 0.1837 | 0.6778 | 0.1605 | 0.1242 | -0.0176 | 0.25 | n/a |
| Phase1_Behavioural_Trust | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.1436 | 0.0416 | 1.0 | 0.25 | n/a |
| Formula_ConfidenceAware_Fusion_v1 | 0.9848 | 1.0 | 0.8333 | 0.9091 | 0.9167 | 0.9833 | 0.1747 | 0.0624 | 0.6712 | 1.0 | 0.5025 |

Notes: no independent brand-trust ground truth exists; this is an agreement benchmark with Phase I behavioral risk, not independent validation (behavior/formula variants include the Phase I signal). Calibration of risk scores is measured against the binary elevated-risk proxy.

## Gate verification

| Check | Result |
|---|---|
| schema_exact | True |
| row_count | 1763 |
| unique_brands | True |
| phase1_brands_covered | 765 |
| matched_review_brands_covered | 169 |
| all_phase1_brands_present | True |
| phase2_scored_count | 868 |
| fallback_count | 895 |
| scored_equals_expected_union | True |
| trust_in_0_1 | True |
| confidence_in_0_1 | True |
| no_missing_core_fields | True |
| trust_confidence_distinct | True |
| trust_confidence_corr | 0.3455 |
| penalty_matches_risk_level | True |
| risk_thresholds_consistent | True |
| suspiciousness_equals_1_minus_trust | True |
| component_json_parses | True |
| confidence_full_evidence | 0.5025 |
| confidence_behavior_only | 0.2372 |
| confidence_review_only | 0.32 |
| confidence_fallback | 0.0 |
| confidence_drops_for_low_evidence | True |
| fallback_preserved | True |
| fallback_core_signals_nan | True |
| behavior_only_trust_matches_phase1_max_abs_diff | 5e-05 |
| behavior_only_trust_preserved | True |
| gate_pass | True |
| failed_checks | [] |

**Gate summary:** trust and confidence are separate columns with distinct distributions; confidence drops monotonically with missing evidence; fallback brands preserved with standard safety values; Phase I-only (behavior-only) brands retain their Phase I trust with low confidence. Overall: **PASS**.

Elapsed: 2.1s