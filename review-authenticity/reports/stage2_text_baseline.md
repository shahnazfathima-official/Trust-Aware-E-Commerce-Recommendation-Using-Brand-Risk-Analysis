# Stage 2 - Text-Only Authenticity Baselines

Dataset: YelpCHI labelled (`training_data.csv`), 47,176 rows / 6,243 spam (13.23%)
Split: train=33,022, val=7,077, test=7,077 (stratified, seed=42)

| Model | Threshold | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tfidf_word_linear_svc_calibrated | 0.15 | 0.6954 | 0.2246 | 0.5304 | 0.3156 | 0.2505 | 0.6899 | 0.0139 | 0.1088 |
| tfidf_word_logreg | 0.47 | 0.7311 | 0.257 | 0.5454 | 0.3494 | 0.2731 | 0.7221 | 0.2315 | 0.1691 |
| structured_vader_logreg | 0.57 | 0.7539 | 0.2308 | 0.3682 | 0.2837 | 0.2156 | 0.6642 | 0.3405 | 0.2315 |
| tfidf_char_linear_svc_calibrated | 0.17 | 0.756 | 0.2846 | 0.5571 | 0.3768 | 0.3419 | 0.7518 | 0.0145 | 0.1024 |

## Notes
- Class imbalance handled with `class_weight='balanced'`; spam rate is ~13.2%.
- Sentiment is computed with VADER as the trained-transformer-free baseline (DistilBERT/SBERT can be added later when PyTorch/Transformers are available).
- `testing_data.csv` has no labels and was not used for supervised evaluation.
- Probability thresholds were tuned on the validation split (max F1); all reported metrics are on the held-out test split.
- Probability quality (ECE/Brier) is reported as-is; calibration refinement is planned in Stage 4.

## Leakage-controlled check (group splits)

`stage2_leakage_check.py` re-trained the two strongest baselines with reviewer-grouped and product-grouped 70/15/15 splits (no reviewer/product shared across splits):

| Split | Model | F1 | PR-AUC | ROC-AUC | ECE |
|---|---|---:|---:|---:|---:|
| Reviewer-grouped | TF-IDF char_wb(3,5) + calibrated LinearSVC | 0.3752 | 0.3350 | 0.7506 | 0.0153 |
| Reviewer-grouped | TF-IDF word(1,2) + LogReg | 0.3527 | 0.2748 | 0.7178 | 0.2274 |
| Product-grouped | TF-IDF char_wb(3,5) + calibrated LinearSVC | 0.3607 | 0.3331 | 0.7610 | 0.0222 |
| Product-grouped | TF-IDF word(1,2) + LogReg | 0.3134 | 0.2424 | 0.7157 | 0.2477 |

Results are close to the stratified split, so the baseline is not materially inflated by reviewer/product leakage. Details in `stage2_leakage_check.md`; logged under `Stage2_TextBaseline_GroupCVCheck`.

## Amazon All_Beauty text features

`features_text.py --dataset amazon --workers 4` built `data/processed/review_features.parquet`:

- **701,528 reviews × 43 columns** (all reviews; ~362s with 4 workers).
- Sentiment (VADER over title + text): 545,405 positive / 105,456 negative / 50,667 neutral.
- Signed structural + lexical features, aspect sentiment/mentions for 6 aspects (quality 9.63%, price 13.65%, packaging 3.86%, durability 7.03%, delivery 3.41%, customer service 2.78% of reviews).
- Metadata attached: `product_id`, `brand_norm` (6.55% `unknown`), `rating`, `review_time`, `helpful_vote`, `verified_purchase` (90.51%), `has_image` (8.51%), `n_images`.
- Data-quality note: `review_id` is a truncated SHA1 (first 120 chars of text) — 6,139 IDs repeat across different full texts, and 7,276 rows are exact duplicate records in the raw JSONL. Planned handling: deduplicate/flag in Stage 4 feature assembly; not used as a label or leak source in Stage 2.
- Amazon has no authenticity labels, so these features are inputs for later unsupervised/consistency stages; supervised evaluation remains YelpCHI-only.

## Stage 2 gate

- Text-only baselines trained on YelpCHI labelled data: **passed**.
- Metrics logged to `phase2_eval/reports/experiment_log.csv`: **passed**.
- Class imbalance handled (class weights + validation-tuned thresholds): **passed**.
- Leakage check (reviewer- and product-grouped splits): **passed**.
- Sentiment fallback is VADER + TF-IDF/SVM; transformer embeddings (DistilBERT/SBERT) are deferred to Stage 4 (PyTorch/Transformers not installed in the current Python 3.14 environment; no GPU detected).