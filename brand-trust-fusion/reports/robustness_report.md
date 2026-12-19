# Stage 8 - Missing-Data Robustness & Calibration Stress Test (Experiment 3)

- Experiment 3 table: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\robustness_experiment3_table.csv`
- Review-level condition summary: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\robustness_review_level_summary.csv`
- Condition brand scores: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\data\processed\stage8_robustness_brand_scores.parquet`
- Report JSON: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\robustness_report.json`
- Gate file: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\robustness_gate.json`

## Protocol

- Review universe: **11,828** accepted matched Amazon All_Beauty reviews (169 matched brands).
- Brand universe: frozen **1,763-brand** Phase II table (16-column schema untouched; conditions stored separately).
- Each condition masks evidence, then re-runs frozen Model 2 inference (explicit masks; no retraining) when text/image are masked, recomputes Stage 5 review evidence, and recomputes Stage 6 formula fusion (trust, confidence, risk level).
- Seeds: `image_masked_20pct=4201`, `text_masked_30pct=4202`, `reviews_dropped_40pct=4203`, `behaviour_source_dropped_25pct=4204`.
- Proxy target for ECE/Brier: Phase I elevated behavioral risk (`risk_level` Medium/High, trust <= 0.67); **765 Phase I brands (55 positives)** and fixed **66-brand overlap (6 positives)**. This is an agreement proxy, not independent brand-trust ground truth.

## Baseline reproduction (sanity check)

| Check | Value |
|---|---:|
| Evidence status match (1,746 brands) | 1.0000 |
| Evidence n_reviews max abs diff | 0 |
| Evidence review_risk_weighted max abs diff | 0.000000 |
| Evidence evidence_quality_q max abs diff | 0.000000 |
| Formula trust max abs diff (1,763 brands) | 0.000000 |
| Formula confidence max abs diff | 0.000000 |
| Formula risk_level match | 1.0000 |
| Formula scoring_status match | 1.0000 |

## Experiment 3 - robustness table

| Condition | Conf drop (all) | Conf drop (affected brands) | # affected | Mean \|trust delta\| common-scored | p95 \|trust delta\| common-scored | Spearman vs full (common-scored) | Spearman vs full (scored 868) | ECE 765 | Brier 765 | ECE 66 | Brier 66 | n scored | n fallback | Low/Med/High |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.0000 | 0.000000 | 0 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.1280 | 0.0393 | 0.1747 | 0.0624 | 868 | 895 | 802/954/7 |
| image_masked_20pct | 0.0000 | 0.000100 | 3 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.1280 | 0.0393 | 0.1747 | 0.0624 | 868 | 895 | 802/954/7 |
| text_masked_30pct | 0.0042 | 0.057853 | 129 | 0.0021 | 0.0124 | 0.9936 | 0.9936 | 0.1276 | 0.0390 | 0.1696 | 0.0594 | 868 | 895 | 802/954/7 |
| reviews_dropped_40pct | 0.0049 | 0.060415 | 143 | 0.0056 | 0.0308 | 0.9833 | 0.9764 | 0.1287 | 0.0391 | 0.1824 | 0.0598 | 858 | 905 | 792/963/8 |
| behaviour_events_halved | 0.0044 | 0.010237 | 761 | 0.0001 | 0.0001 | 1.0000 | 1.0000 | 0.1281 | 0.0393 | 0.1757 | 0.0629 | 868 | 895 | 802/954/7 |
| behaviour_source_dropped_25pct | 0.0257 | 0.237606 | 191 | 0.0034 | 0.0000 | 0.9842 | 0.7243 | 0.1390 | 0.0542 | 0.1419 | 0.0796 | 693 | 1070 | 635/1123/5 |
| combined_stress | 0.0374 | 0.077013 | 857 | 0.0096 | 0.0475 | 0.9702 | 0.7050 | 0.1426 | 0.0537 | 0.1654 | 0.0741 | 678 | 1085 | 621/1137/5 |

## Review-level and evidence-level summary

| Condition | Matched records after drop | Image masked | Text masked | Reviews dropped | Embedded image active | Mean review confidence | Mean review coverage | Mean evidence_quality_q | Matched reviews total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 11,828 | 0 | 0 | 0 | 14 | 0.6306 | 0.9332 | 0.5687 | 11,828 |
| image_masked_20pct | 11,828 | 53 | 0 | 0 | 9 | 0.6306 | 0.9332 | 0.5687 | 11,828 |
| text_masked_30pct | 11,828 | 0 | 3,545 | 0 | 14 | 0.6038 | 0.7518 | 0.5694 | 11,828 |
| reviews_dropped_40pct | 7,097 | 0 | 0 | 4,731 | 11 | 0.6347 | 0.9333 | 0.5086 | 7,097 |
| behaviour_events_halved | 11,828 | 0 | 0 | 0 | 14 | 0.6306 | 0.9332 | 0.5687 | 11,828 |
| behaviour_source_dropped_25pct | 11,828 | 0 | 0 | 0 | 14 | 0.6306 | 0.9332 | 0.5687 | 11,828 |
| combined_stress | 7,097 | 53 | 3,545 | 4,731 | 9 | 0.6037 | 0.7514 | 0.5042 | 7,097 |

## Condition definitions

- **image_masked_20pct**: remove images for 20% of image-bearing matched reviews (seed 4201); has_image=False and image branch mask/quality=0.
- **text_masked_30pct**: remove text for 30% of text-bearing matched reviews (seed 4202); word_count/char_count=0, text branch masked/zeroed, sentiment evidence set missing for brand aggregation.
- **reviews_dropped_40pct**: drop 40% of matched review records (seed 4203) before Stage 5 aggregation.
- **behaviour_events_halved**: halve Phase I total_events (N_behavior) for all Phase I brands; behavior risk unchanged, C_behavior reduced.
- **behaviour_source_dropped_25pct**: remove Phase I behavioral source for 25% of Phase I brands (seed 4204); affected behavior-only brands fall back to standard fallback, behavior+review brands become review-only.
- **combined_stress**: all five degradations applied simultaneously using the same masks.

## Interpretation and conclusions

- **Confidence moves in the intended direction and only that direction:** across every condition, **no brand** shows a confidence increase (0 of 1,763), mean confidence drops for every primary mask on the brands that mask actually touches (`{'image_masked_20pct': 0.0001, 'text_masked_30pct': 0.057853, 'reviews_dropped_40pct': 0.060415, 'behaviour_events_halved': 0.010237, 'behaviour_source_dropped_25pct': 0.237606}`), and `combined_stress` has the largest all-brand drop (0.0374 all brands; 0.0760 on baseline-scored brands; 98.7% of baseline-scored brands lose confidence).
- **Trust ranking is stable like-for-like:** on brands scored in both baseline and condition the minimum Spearman correlation is 0.9702 (max p95 |trust delta| = 0.0475; max share of common-scored brands shifting >0.10 = 2.36%). The raw all-1,763 figure falls to 0.8073 / scored-868 0.7050 **only because** scored→fallback transitions move 175 (behaviour-removal) / 190 (combined) brands to the explicit zero-confidence fallback state; that is a state change, not a trust swing, and every transition is verified flagged (trust 0.75, confidence 0.0, risk Medium). Removing the Phase I behavioural source is the only stressor that can push a brand into fallback.
- **No overconfidence under missing data:** zero brands show trust up *and* confidence up. Every baseline High-risk brand that gains trust when high-risk evidence is removed (7 condition-level instances across 3 distinct brands: ariston and starline under behaviour-source removal/combined stress, jack under review-record drop/combined stress) is below the low-confidence threshold (`MIN_CONFIDENCE_THRESHOLD=0.35`), so a softer score is always a less-certain score. This is the confidence-aware contract.
- **Caveat / limitation (recorded, not hidden):** the constant 0.75 fallback can *raise* a baseline risky brand's displayed trust when its source disappears (behaviour-source removal: 28/175 newly fallback brands raised; review drop: 5/10; combined: 34/190). The safety invariant above only holds because those brands carry zero/low confidence. Stage 9/10 should therefore surface confidence/evidence status next to trust and never present a fallback brand as high-trust; the constant 0.75 fallback is a display default, not a validated trust estimate.
- **Calibration remains acceptable:** ECE on the 765 Phase I brands ranges 0.1276-0.1426 vs baseline 0.1280 (max change +0.0146); Brier 0.0390-0.0542; 66-overlap ECE 0.1419-0.1824. This is an agreement proxy derived from Phase I behavioural risk, not independent brand-trust ground truth, so treat these as calibration diagnostics.
- **Image masking has a tiny effect because image coverage is genuinely tiny:** only 264 of 11,828 matched reviews carry image flags and only 14 have an active EfficientNet image-branch input; masking 20% of image-bearing reviews removes 53 flags and 5 active branch inputs (3 brand confidence values move, by 0.0001). The mask does bite congruently on the review evidence level (`embedded image active` 14→9; mean review coverage 0.933223→0.933208); the null brand-level effect is a Stage 1 data-coverage limitation, not a masking failure.
- **Text and review-record loss are the dominant drivers** for review-bearing brands (text masking removes the text gate plus text-derived sentiment evidence; review dropping reduces N for C_review/C_sentiment/C_reputation). `behaviour_events_halved` reduces confidence broadly (761 brands affected) but shifts trust very little.
- **Recommendation:** retain the confidence-aware formula fusion; surface confidence, evidence coverage and fallback status alongside trust (Stages 9–10); do not treat missing image/text evidence as suspicious; never present fallback trust (0.75) without its zero-confidence badge. Optional future work: replace the constant 0.75 fallback with a conservative value derived from the available source so a lost source cannot raise trust.

## Gate verification (Stage 8)

| Check | Result |
|---|---|
| baseline_evidence_reproduced_status_match | 1.0 |
| baseline_evidence_reproduced_n_reviews_max_diff | 0 |
| baseline_evidence_reproduced_risk_weighted_max_diff | 0.0 |
| baseline_evidence_reproduced_quality_q_max_diff | 0.0 |
| baseline_formula_max_trust_diff | 0.0 |
| baseline_formula_max_confidence_diff | 0.0 |
| baseline_formula_risk_level_match | 1.0 |
| baseline_formula_status_match | 1.0 |
| baseline_reproduction_pass | True |
| conditions_complete | True |
| all_condition_tables_valid | True |
| masks_actually_bite | {'image_masked_20pct': True, 'text_masked_30pct': True, 'reviews_dropped_40pct': True} |
| masks_actually_bite_pass | True |
| n_brands_confidence_increased_max | 0 |
| confidence_never_increases | True |
| primary_mean_confidence_drop_affected | {'image_masked_20pct': 0.0001, 'text_masked_30pct': 0.057853, 'reviews_dropped_40pct': 0.060415, 'behaviour_events_halved': 0.010237, 'behaviour_source_dropped_25pct': 0.237606} |
| confidence_drops_for_all_primary_masks | True |
| share_baseline_scored_conf_drop_combined | 0.9873 |
| combined_confidence_drop_largest | True |
| max_ece_765 | 0.1426 |
| baseline_ece_765 | 0.128 |
| calibration_pass | True |
| min_spearman_trust_common_scored | 0.9702 |
| min_spearman_trust_all1763 | 0.8073 |
| min_spearman_trust_baseline_scored868 | 0.705 |
| max_p95_abs_trust_delta_common_scored | 0.0475 |
| max_share_common_scored_trust_shift_gt_0.1 | 0.0236 |
| rank_stability_pass | True |
| n_overconfident_brands_max | 0 |
| overconfidence_absent_pass | True |
| fallback_transitions_all_flagged_pass | True |
| baseline_high_risk_trust_gains_total | 7 |
| baseline_high_risk_trust_gains_low_confidence | 7 |
| high_risk_gains_never_silent_pass | True |
| plots_generated | 7 |
| plots_exist | True |
| experiment3_table_path | D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\robustness_experiment3_table.csv |
| experiment_log_updated | True |
| gate_pass | True |
| failed_checks | [] |

**Gate summary:** PASS - confidence drops under missing evidence, trust ranking is stable without wild swings, calibration remains acceptable, conclusions recorded.

## Plots

- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\robustness_confidence_trust_shift.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\robustness_rank_stability.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\robustness_calibration.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\robustness_reliability_diagrams.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\robustness_trust_distribution.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\robustness_coverage_confidence.png`
- `D:\clickstream\phase 1\modelsML\brand-trust-fusion\reports\plots\robustness_safety_invariants.png`

Elapsed: 24.2s