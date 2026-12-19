# Stage 4 - Model 2 Per-Review Output Summary

- Output: `D:\clickstream\phase 1\modelsML\review-authenticity\data\processed\review_scores.csv`
- Rows: 701,528 raw -> 694,252 deduplicated (7,276 exact duplicate raw records removed)
- Review risk (calibrated): mean=0.2077, median=0.2115, q90=0.3898, q95=0.5139, q99=0.5139
- High risk (>= 0.5): 57,244 reviews; at calibrated threshold 0.22: 337,770
- Review confidence: mean=0.5749, median=0.5568, q10=0.2108, q90=0.9743

## Modality coverage
- has_text: 693,818
- has_image (raw): 58,983
- has_processed_image: 58,532
- c_rs available: 694,252
- c_ir available: 58,532
- c_ti available: 3,000
- image branch active (EfficientNet embeddings): 3,000

## Modality gate weights (mean alpha)
| Modality | Mean alpha |
|---|---:|
| text | 0.3023 |
| rating | 0.3402 |
| consistency | 0.3573 |
| image | 0.0002 |

## Top signal counts

| top_signal | count |
|---|---:|
| consistent_low_risk | 599,033 |
| rating_sentiment_gap | 57,514 |
| text_authenticity | 37,474 |
| image_reuse | 226 |
| low_text_image_match | 5 |

## Notes
- Exact duplicate raw records (same composite review_key) were deduplicated before scoring.
- Missing modalities are masked; confidence degrades with evidence coverage rather than treating absence as suspicious.
- Image branch is active only on the 3,000-review embedded sample; c_ti/c_ir are carried through as consistency values/flags.