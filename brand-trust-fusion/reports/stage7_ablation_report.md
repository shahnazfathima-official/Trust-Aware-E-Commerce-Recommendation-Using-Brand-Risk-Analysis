# Stage 7 - Learned Fusion + Brand-Level Ablation (Experiment 2)

- Experiment 2 table: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\stage7_experiment2_table.csv`
- Supplementary all-765 table: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\stage7_supplementary_all765.csv`
- Learned model: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\models\brand_fusion_lgbm.pkl`
- Learned OOF predictions: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\data\processed\stage7_learned_oof.csv`
- Selection record: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\models\fusion_selection.json`
- Selected deployment approach: **Formula_ConfidenceAware_Fusion_v1** (`D:\clickstream\phase 1\modelsML\brand-trust-fusion\data\processed\brand_trust_phase2.csv`, schema unchanged)

## Evaluation protocol

- Primary subset: **66 brands** with both a Phase I behavioral record and matched Stage-5 review evidence (same subset as Stage 6).
- Proxy target: **Phase I elevated behavioral risk** (`risk_level` in {Medium, High}, i.e. `trust_score <= 0.67`; **6 positives** of 66).
- Decision threshold: `risk >= 0.33` (equivalent to `trust <= 0.67`).
- No independent brand-trust ground truth exists; this is an **agreement benchmark**. Variants containing Phase I behavior include the proxy signal, and the learned model's weak label is a thresholded version of a required input feature. Metrics are not independent validation.

## Experiment 2 - full comparison table

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier | Spearman vs Phase I trust | Mean coverage | Mean confidence | Mean trust | Median trust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rating_Only_BrandScore | 0.7424 | 0.0769 | 0.1667 | 0.1053 | 0.1624 | 0.6028 | 0.1579 | 0.1339 | -0.1399 | 0.2500 | n/a | 0.7767 | 0.8272 |
| Sentiment_Only_BrandScore | 0.7727 | 0.1538 | 0.3333 | 0.2105 | 0.1837 | 0.6778 | 0.1605 | 0.1242 | -0.0176 | 0.2500 | n/a | 0.7579 | 0.7757 |
| Phase1_Behavioural_Trust | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.1436 | 0.0416 | 1.0000 | 0.2500 | n/a | 0.8232 | 0.8728 |
| Review_Sentiment_Fusion | 0.8182 | 0.1250 | 0.1667 | 0.1429 | 0.1806 | 0.6667 | 0.1315 | 0.1077 | -0.0283 | 0.5000 | 0.3205 | 0.7920 | 0.7940 |
| Behaviour_Review_Fusion | 0.9848 | 1.0000 | 0.8333 | 0.9091 | 0.9333 | 0.9889 | 0.1743 | 0.0568 | 0.8571 | 0.7500 | 0.5348 | 0.8164 | 0.8425 |
| Formula_ConfidenceAware_Fusion_v1 | 0.9848 | 1.0000 | 0.8333 | 0.9091 | 0.9167 | 0.9833 | 0.1747 | 0.0624 | 0.6712 | 1.0000 | 0.5025 | 0.8108 | 0.8315 |
| Learned_LightGBM_Fusion_v1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0073 | 0.0018 | 0.5658 | 1.0000 | 0.5025 | 0.9020 | 1.0000 |

### Variant definitions

- **Rating-only**: `risk = reputation_risk = 1 - (rating_mean-1)/4` (corrected risk direction; the Stage 6 partial row accidentally used `1 - reputation_risk`). Single source, coverage 0.25, no confidence.
- **Sentiment-only**: `risk = sentiment_risk = 1 - (avg_sentiment+1)/2`. Single source, coverage 0.25, no confidence.
- **Phase I behavioural**: `risk = behavior_risk = Phase I suspiciousness_score`. Single source, coverage 0.25, no confidence.
- **Review+sentiment fusion**: reliability-weighted (`z=0`, weights proportional to source reliability `C`) fusion of review authenticity and sentiment risk only; confidence = mean(C_review, C_sentiment); coverage = available review-side sources / 4.
- **Behaviour+review fusion**: reliability-weighted fusion of review authenticity + sentiment + Phase I behavioral risk (all sources except rating/reputation); confidence = mean(C_review, C_sentiment, C_behavior); coverage = available sources / 4.
- **Formula fusion v1 (selected)**: full four-source reliability-weighted fusion (Stage 6), confidence = mean(C_review, C_sentiment, C_behavior, C_reputation), coverage = available sources / 4.
- **Learned LightGBM v1**: 24 features (review/sentiment/behavior/reputation risks, source reliabilities, coverage/confidence, log counts, evidence quality/completeness, high-risk review share, availability flags, match confidence); LightGBM (300 trees, lr 0.05, 15 leaves) with isotonic calibration, `scale_pos_weight=12.91`; 5-fold stratified OOF predictions on 765 Phase I brands; weak target = Phase I elevated behavioral risk (55 positives / 765).

Notes:
- Stage 6 partial rows in `experiment_log.csv` are retained as history; Stage 7's full table supersedes them under `Stage7_Ablation`. The rating-only risk direction is corrected here (Stage 6 used `1 - reputation_risk`).
- All 7 Stage 7 rows were appended to `phase2_eval/reports/experiment_log.csv`.

## Learned vs formula comparison (765 Phase I brands, OOF)

| Descriptor | Value |
|---|---:|
| Learned OOF target positives / rows | 55 / 765 |
| Spearman(learned OOF risk, formula risk) - all 765 | 0.4673 |
| Spearman(learned OOF risk, formula risk) - 66 overlap | 0.5439 |
| Mean abs diff learned vs formula risk - all 765 | 0.1455 |
| Median abs diff learned vs formula risk - all 765 | 0.1083 |
| OOF degenerate share (<=1e-6 or >=1-1e-6) | 0.9608 |
| Formula risk std / Learned risk std | 0.1267 / 0.2545 |

Supplementary all-765 agreement table (target: Phase I elevated risk, 55 positives):

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier | Spearman vs Phase I trust | Mean coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase1_Behavioural_Trust | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.1254 | 0.0375 | 1.0000 | 0.2500 |
| Formula_ConfidenceAware_Fusion_v1 | 0.9987 | 1.0000 | 0.9818 | 0.9908 | 0.9899 | 0.9983 | 0.1280 | 0.0393 | 0.9701 | 0.3147 |
| Learned_LightGBM_Fusion_v1 | 0.9974 | 0.9818 | 0.9818 | 0.9818 | 0.9993 | 0.9999 | 0.0046 | 0.0022 | 0.4715 | 0.3147 |

**Why the learned metrics are not a win:** the weak target `risk_level` is by construction the 0.33/0.67 threshold on Phase I `suspiciousness_score`, which is also a required feature (`behavior_risk`, plus reliabilities derived from Phase I events). The LightGBM OOF near-perfect agreement is therefore target leakage/circularity, not generalization. Isotonic calibration additionally collapses most OOF risks to 0/1 on this near-separable label, whereas the formula produces graded risks.

## Chosen approach and rationale

**Selected: Formula_ConfidenceAware_Fusion_v1** (frozen 16-column `brand_trust_phase2.csv` retained unchanged; learned outputs stored separately for ablation).

- Formula fusion is transparent and decomposes trust into per-source risk contributions, source reliabilities, weights, coverage and confidence (component_json + human-readable explanation), which the backend adapter (Stage 9) and dashboard (Stage 11) need.
- Learned LightGBM fusion reaches near-perfect OOF agreement with the proxy target by construction: the weak label is the Phase I risk band (thresholds 0.33/0.67 on Phase I suspiciousness/trust) while Phase I behavior risk/suspiciousness is a required input feature. This is circular target leakage and not evidence of superior generalization.
- Isotonic-calibrated learned probabilities collapse onto near-binary values on this near-separable weak label (large share of OOF scores at 0 or 1), making the learned risk scale unsuitable as a graded brand-trust score; the formula yields continuous, interpretable scores.
- No independent brand-level authenticity/trust ground truth exists. The formula's fixed, documented weighting (source reliability proportional weighting, z=[0,0,0,0]) and confidence/coverage semantics are defensible without a supervised brand label; learned fusion cannot be independently validated.
- The formula preserves Phase I trust for behavior-only brands and explicit fallback semantics; the frozen 16-column brand_trust_phase2.csv schema is retained unchanged.

## Plots

- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\stage7_exp2_metrics.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\stage7_exp2_roc_pr.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\stage7_exp2_trust_distribution.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\stage7_exp2_calibration.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\stage7_trust_confidence_overview.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\stage7_learned_vs_formula.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\stage7_feature_importance.png`

## Gate verification (Stage 7)

| Check | Result |
|---|---|
| experiment2_row_count | 7 |
| experiment2_models_complete | True |
| experiment2_eval_n | 66 |
| experiment2_positives | 6 |
| formula_row_present | True |
| learned_row_present | True |
| learned_oof_overlap_complete | True |
| formula_vs_learned_comparison_complete | True |
| selection_documented | True |
| brand_trust_phase2_schema_frozen | True |
| brand_trust_phase2_row_count | 1763 |
| brand_trust_phase2_unique_brands | True |
| brand_trust_phase2_unchanged_by_stage7 | True |
| experiment_log_updated | True |
| plots_generated | 7 |
| plots_exist | True |
| gate_pass | True |
| failed_checks | [] |

**Gate summary:** PASS - formula vs learned comparison complete; formula fusion selected with documented explainability/leakage/granularity rationale; `brand_trust_phase2.csv` schema frozen (16 columns) and unchanged.

Elapsed: 4.4s