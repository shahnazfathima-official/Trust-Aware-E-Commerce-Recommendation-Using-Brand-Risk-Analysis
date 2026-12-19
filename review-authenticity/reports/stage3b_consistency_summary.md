# Stage 3B - Cross-Modal Consistency Summary

- Reviews total: 701,528 rows (694,252 unique composite review keys; raw duplicate records explain the difference)
- Raw `has_image` reviews: 59,684 rows (58,983 unique keys)
- Processed image reviews: 59,228 rows (58,532 unique keys)
- c_rs available: 701,528 (mean 0.8063, median 0.8751)
- c_ti available: 3,039 rows / 3,000 sampled unique keys (mean 0.2538, median 0.2532, below floor 0.15: 5)
- c_ir available: 59,228 rows (mean 0.0028, reuse>0: 0.38%, brand-window reuse>0: 0.16%)

Missing modality handling: no-image reviews have `has_image=0` and NaN `c_ti`/`c_ir`; image-bearing reviews without a downloaded/embedded image keep `has_processed_image=0`. No missing modality is imputed as suspicious.

Scope: `c_rs` is computed for all 701,528 reviews; `c_ir` for image-bearing reviews with a successfully downloaded/hashed image; `c_ti` (CLIP) for the deterministic 3,000-review image sample (5,442 images) matching the Stage 3A EfficientNet-B0 embedding sample.

See `stage3_consistency_distributions.png`, `stage3_spotcheck.md`, `stage3_near_duplicate_pairs_sample.png`, and `stage3b_consistency_summary.json`.