# Stage 2 - Leakage-Controlled Group Split Check

The main Stage 2 baselines use a stratified random 70/15/15 row split.
YelpCHI has only 201 products and 29,446 reviewers; this check re-trains the two
strongest text baselines with **reviewer-grouped** and **product-grouped** splits
so no reviewer or product appears in more than one split.

## ReviewerGrouped

Split: 70/15/15 reviewer-grouped (train=33201, val=7019, test=6956)

Spam rate: {'train': 0.1302, 'val': 0.1386, 'test': 0.1363}

| Model | Threshold | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TFIDF_Char_LinearSVC_ReviewerGrouped | 0.17 | 0.7535 | 0.2866 | 0.5432 | 0.3752 | 0.335 | 0.7506 | 0.0153 | 0.1054 |
| TFIDF_Word_LogisticRegression_ReviewerGrouped | 0.43 | 0.6908 | 0.2467 | 0.6181 | 0.3527 | 0.2748 | 0.7178 | 0.2274 | 0.1708 |

## ProductGrouped

Split: 70/15/15 product-grouped (train=33758, val=5708, test=7710)

Spam rate: {'train': 0.1349, 'val': 0.141, 'test': 0.1147}

| Model | Threshold | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TFIDF_Char_LinearSVC_ProductGrouped | 0.19 | 0.7991 | 0.284 | 0.4943 | 0.3607 | 0.3331 | 0.761 | 0.0222 | 0.0903 |
| TFIDF_Word_LogisticRegression_ProductGrouped | 0.48 | 0.7425 | 0.2257 | 0.5124 | 0.3134 | 0.2424 | 0.7157 | 0.2477 | 0.1676 |

## Notes
- Thresholds were tuned on the validation split only; metrics are on the held-out test split.
- Grouped splits are not stratified, so test spam rate can differ slightly from the ~13.2% base rate.
- Results are also appended to `phase2_eval/reports/experiment_log.csv` under stage `Stage2_TextBaseline_GroupCVCheck`.