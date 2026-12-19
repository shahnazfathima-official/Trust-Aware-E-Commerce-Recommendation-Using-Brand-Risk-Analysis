# Stage 4 - Model 2: Reliability-Aware Multimodal Fusion & Calibration

## Experiment 1 - Review authenticity ablation

| # | Model | Label protocol | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. TF-IDF + SVM (best single-modality text baseline) | TFIDF_Char_LinearSVC_Calibrated | ground truth (YelpCHI held-out test) | 0.756 | 0.2846 | 0.5571 | 0.3768 | 0.3419 | 0.7518 | 0.0145 | 0.1024 |
| 2. BERT-only (MiniLM frozen embeddings) | BERT_Only_MiniLM_Frozen | ground truth (YelpCHI held-out test) | 0.6832 | 0.2285 | 0.5859 | 0.3287 | 0.245 | 0.6875 | 0.315 | 0.2197 |
| 3. Image-only (EfficientNet-B0, weakly supervised) | Image_Only_EfficientNet_B0_ProxyLabels | proxy pseudo-labels (Amazon 3k image sample) | 0.4603 | 0.1513 | 0.6675 | 0.2466 | 0.1512 | 0.5543 | 0.0011 | 0.1145 |
| 4. Text + image fusion | Text_Image_Fusion_ProxyLabels | proxy pseudo-labels (Amazon 3k image sample) | 0.8323 | 0.404 | 0.5617 | 0.47 | 0.4311 | 0.809 | 0.2593 | 0.1772 |
| 5. Text + image + rating/consistency | Text_Image_Rating_Fusion_ProxyLabels | proxy pseudo-labels (Amazon 3k image sample) | 0.8297 | 0.3964 | 0.5491 | 0.4604 | 0.429 | 0.8069 | 0.2585 | 0.1776 |
| 6. Proposed: reliability-aware multimodal fusion | Proposed_ReliabilityAware_Multimodal_Fusion | ground truth (YelpCHI held-out test) | 0.8095 | 0.3599 | 0.5635 | 0.4393 | 0.3914 | 0.8127 | 0.0037 | 0.0951 |

### Protocol caveats (important)
- Rows 1, 2 and 6 are evaluated on the YelpCHI held-out test split with ground-truth labels. YelpCHI has no user-uploaded images, so the image branch is masked off there; row 6 measures text + rating + rating-sentiment consistency under the modality-presence mask.
- Amazon Reviews 2023 All_Beauty has no authenticity ground-truth labels. Rows 3-5 are evaluated on the deterministic 3,000-review image sample using **proxy pseudo-labels** from the char TF-IDF+SVM teacher (top 13.23% score quantile = YelpCHI spam prevalence). They are a signal-complementarity check only and are **not comparable** to the ground-truth rows.
- `verified_purchase` is never used as an authenticity label. No product/brand labels are used as labels.
- Image-only/fusion-proxy rows use the word TF-IDF LogReg as the text component (not the char teacher) to reduce direct label circularity, but the proxy labels remain text-teacher derived and should be read conservatively.

## Calibration
- Method: **isotonic** on YelpCHI validation calibration half (n=3,539); test n=7,077
- Test ECE: 0.2623 -> **0.0037** (improvement 0.2586)
- Test Brier: 0.1912 -> **0.0951** (improvement 0.0961)
- Calibrated threshold: 0.22

## Image branch (weak supervision on Amazon image sample)
- Sample: 3,000 reviews / 5,442 EfficientNet-B0 embeddings (1280-d, PCA 64)
- Proxy label rule: p_char_svc >= 0.2838 (top 13.23% quantile = YelpCHI spam prevalence) (397 positives)
- Image-only OOF metrics (calibrated): PR-AUC=0.1512, ROC-AUC=0.5543, F1=0.2466, ECE=0.0011
- Estimated image reliability `r_img` = 2*AUC-1 = 0.10862490577138773
- No ground-truth authenticity labels exist for Amazon All_Beauty reviews. All rows in this report use pseudo-labels derived from the char TF-IDF+SVM text teacher; they are a signal-complementarity check only and must not be compared numerically with the YelpCHI ground-truth results.

## Per-review scores
- `review_scores.csv`: 694,252 rows (7,276 exact duplicate raw records removed)
- Risk mean/median/q95: 0.2077 / 0.2115 / 0.5139
- High risk >= 0.5: 57,244; at threshold 0.22: 337,770
- Confidence mean/median: 0.5749 / 0.5568
- Coverage: c_rs=694,252, c_ir=58,532, c_ti=3,000, image branch active=3,000

## Gate verification
- Proposed beats best single-modality baseline on PR-AUC: **PASS** (0.3914 vs 0.3419)
- Calibrated ECE < 0.05: **PASS** (ECE=0.0037)
- All 6 ablation rows logged: **PASS**
- `review_scores.csv` produced: **PASS**
- Overall Stage 4 gate: **PASS**