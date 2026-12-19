# Stage 5 - Brand-Level Review Evidence Aggregation

- Output: `D:\clickstream\phase 1\modelsML\brand-trust-fusion\data\processed\brand_review_evidence.csv`
- Rows: **1,746** REES46 brands (1 row per brand, `brand_matching.csv` join)
- Matched brands: **169** (exact auto-accepted: 169; manually verified: 0)
- Fuzzy suggestions awaiting manual review (flagged `manual_review_required`, NOT fused): **96**
- Unmatched brands (flagged `unmatched`, zero evidence): **1,481**
- Matched reviews aggregated: **11,828** / 694,252 review scores (1.70%)
- High-risk threshold: calibrated `review_risk >= 0.6`

## Validation

| Check | Result |
|---|---|
| one_row_per_rees46_brand | True |
| matched_brand_count | 169 |
| exact_auto_accepted | 169 |
| manual_verified_matched | 0 |
| fuzzy_manual_review_flagged | 96 |
| unmatched_flagged | 1481 |
| all_matched_have_reviews | True |
| unmatched_zero_reviews | True |
| unmatched_metrics_nan | True |
| unmatched_quality_zero | True |
| unknown_brand_not_joined | True |
| matched_reviews_sum | 11828 |
| scores_matched_reviews | 11828 |
| matched_reviews_complete | True |
| duplicate_brand_rows | 0 |
| weighted_risk_nan_brands | 2 |
| similarity_nan_brands | 31 |
| burst_nan_brands | 31 |
| pass | True |

## Matched brand distributions

- Reviews per matched brand: median=6.0, min=1, max=2939, q90=140.2
- Brands with >=2 reviews: 81.66%; with >=1 image in at least one review: 38.46%
- Simple review_risk_avg: mean=0.2087, median=0.206, q10=0.0958, q90=0.3312
- Confidence-weighted review_risk_weighted: mean=0.1501, median=0.1376, q10=0.0425, q90=0.2643
- Brands with any review_risk >= 0.6: 25 (mean pct_high_risk_reviews=0.0041)
- High reviewer concentration (>=0.5 share, >= 5 reviews): 0.0% of matched brands

## Matched vs unmatched comparison

| Group | Brands | Reviews | Brands with reviews | Brands with image | Mean reviews/brand | Mean evidence_quality_q | Mean data_completeness |
|---|---:|---:|---:|---:|---:|---:|---:|
| matched | 169 | 11,828 | 169 | 65 | 69.988 | 0.5687 | 0.8003 |
| manual_review_required | 96 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| unmatched | 1,481 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 |

## Top 5 / bottom 5 matched brands by weighted review risk

| Brand | Amazon brand | n_reviews | review_risk_weighted | evidence_quality_q |
|---|---|---:|---:|---:|
| mantra | MANTRA | 1 | 0.5139 | 0.0265 |
| pampers | Pampers | 5 | 0.4854 | 0.4078 |
| avalon | Avalon Products | 2 | 0.389 | 0.2159 |
| inhouse | Inhouse | 1 | 0.3882 | 0.2175 |
| lanvin | LANVIN | 1 | 0.3882 | 0.2108 |
| ... | | | | |
| nissan | Nissan | 1 | 0.0 | 0.959 |
| nakamichi | Nakamichi | 1 | 0.0 | 0.9825 |
| viking | Viking | 1 | 0.0 | 0.9825 |
| ambition | Ambition | 1 | nan | 0.0 |
| elan | ELAN | 1 | nan | 0.0 |

## Definitions & no-silent-default policy
- `review_risk_weighted` = sum(review_confidence * review_risk) / sum(review_confidence); NaN when total confidence is 0 (2 matched brand(s), explicitly NaN).
- `review_burst_score` = max share of a brand's reviews inside any trailing 7-day window; NaN for n<2 or missing timestamps (31 matched brand(s)).
- `review_similarity_avg` = mean pairwise TF-IDF (1-2 gram) cosine similarity of a brand's reviews; NaN for n<2 (31 matched brand(s)).
- `reviewer_concentration` = largest single-reviewer share of a brand's reviews.
- `evidence_quality_q` = mean Stage 4 `review_confidence` of contributing reviews (0.0 when no accepted reviews).
- `data_completeness` = mean of 4 availability blocks (reviews present; risk/sentiment/rating non-null; behaviour fields non-null; image evidence present).
- Fuzzy suggestions and unmatched brands are never assigned imputed values: all evidence metrics are NaN, counts 0, quality/completeness 0.0, and `match_status` explicitly flags them.
- `verified_purchase_ratio` is descriptive evidence only; `verified_purchase` is not used as an authenticity label.
- Extra additive flag columns: match_method, match_status, verified_manual (frozen contract columns come first in order).
- Elapsed: 10.2s