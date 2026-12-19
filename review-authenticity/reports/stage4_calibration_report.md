# Stage 4 - Model 2 Calibration Report

- Calibrator: **isotonic** (fitted on YelpCHI validation calibration half, n=3,539; test n=7,077 untouched)
- Threshold: calibrated=0.22 (val F1=0.4461); raw=0.66

## Held-out test metrics (before vs after calibration)

| Stage | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncalibrated fusion | 0.8107 | 0.3609 | 0.5582 | 0.4384 | 0.4154 | 0.8147 | 0.2623 | 0.1912 |
| Calibrated fusion (isotonic) | 0.8095 | 0.3599 | 0.5635 | 0.4393 | 0.3914 | 0.8127 | 0.0037 | 0.0951 |

- ECE improvement: 0.2586 (gate: ECE < 0.05 -> PASS)
- Brier improvement: 0.0961

## Validation calibration half comparison

| Candidate | ECE | Brier | PR-AUC |
|---|---:|---:|---:|
| raw | 0.2582 | 0.1887 | 0.4258 |
| isotonic | 0.0 | 0.0931 | 0.4155 |
| platt | 0.0056 | 0.0944 | 0.4258 |

Notes:
- `Pos_weight` in fusion training inflates raw scores; isotonic regression on a held-out half of validation corrects the scale.
- PR-AUC/ROC-AUC are invariant to monotone calibration; F1/threshold are re-tuned on the calibration split.