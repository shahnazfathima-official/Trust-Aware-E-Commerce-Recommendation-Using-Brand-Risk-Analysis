# Stage 7 - Learned Brand-Trust Fusion (LightGBM + Isotonic)

- Model: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\models\brand_fusion_lgbm.pkl`
- Training rows: **765** Phase I brands (55 elevated-risk positives, 710 low-risk)
- Features: 24 (review/sentiment/behavior/reputation risks, reliabilities, coverage/confidence, counts, match confidence)
- Calibration: isotonic embedded in CalibratedClassifierCV(cv=5)
- Scale pos weight: 12.91

## Target (weakly supervised, documented limitation)
- Phase I elevated behavioral risk (risk_level Medium/High; trust<=0.67)
- This is an **agreement proxy**, not independent brand-trust ground truth. Phase I suspiciousness is both a required feature and the source of the target (risk_level is the 0.33/0.67 threshold on suspiciousness/trust), so the near-perfect OOF agreement is **expected by construction** and is not independent validation.
- OOF prediction degeneracy: 96.1% of OOF risk scores are <=1e-6 or >=1-1e-6 (isotonic calibration collapses the scale on this near-separable weak label), unlike the graded formula risk.

## OOF performance (all 765 Phase I brands)

| Metric | Value |
|---|---:|
| accuracy | 0.9974 |
| precision | 0.9818 |
| recall | 0.9818 |
| f1 | 0.9818 |
| pr_auc | 0.9993 |
| roc_auc | 0.9999 |
| ece | 0.0046 |
| brier | 0.0022 |
| Spearman vs Phase I suspiciousness | 0.4702 |

## Learned vs formula comparison

| Comparison | Value |
|---|---:|
| Spearman(learned OOF risk, formula risk), all 765 | 0.4673 |
| Spearman(learned OOF risk, formula risk), 66-brand overlap | 0.5439 |
| OOF degenerate prediction share | 0.9608 |

| 66-brand overlap (6 elevated-risk positives) | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Learned LightGBM (OOF) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0073 | 0.0018 |
| Formula fusion v1 | 0.9848 | 1.0 | 0.8333 | 0.9091 | 0.9167 | 0.9833 | 0.1747 | 0.0624 |

## Top feature importances (mean gain across calibrated CV estimators)

| Feature | Gain importance |
|---|---:|
| confidence | 1045.6 |
| C_behavior | 1012.2 |
| behavior_risk | 597.4 |
| N_behavior_log | 294.8 |
| pct_high_risk_reviews | 19.2 |
| review_risk | 16.6 |
| sentiment_risk | 16.0 |
| reputation_risk | 11.4 |
| evidence_coverage | 10.6 |
| C_sentiment | 5.8 |
| n_with_image_log | 4.2 |
| evidence_quality_q | 4.2 |

## Fold details

| Fold | n | positives | PR-AUC | ROC-AUC | F1 | ECE |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 153 | 11 | 1.0 | 1.0 | 1.0 | 0.0072 |
| 2 | 153 | 11 | 1.0 | 1.0 | 0.9524 | 0.0084 |
| 3 | 153 | 11 | 1.0 | 1.0 | 0.9565 | 0.0066 |
| 4 | 153 | 11 | 1.0 | 1.0 | 1.0 | 0.0006 |
| 5 | 153 | 11 | 1.0 | 1.0 | 1.0 | 0.0003 |

Artifacts: `data/processed/stage7_learned_oof.csv` (OOF predictions) and `data/processed/stage7_learned_scored.csv` (final predictions for scored brands).

Elapsed: 4.9s