# Stage 3A - Image Modality & Reuse Signals

- Image references (review-image pairs): 107,122
- Unique image URLs: 105,197
- Unique reviews with user images: 58,983
- Downloaded images: 104,446 ok / 751 failed (964.2 MB)
- pHash computed: 104,446 ok / 751 failed (64-bit DCT pHash, Hamming <= 6)
- Cross-review near-duplicate pairs: 55
- Reviews with processed image reuse signal: 58,532
- Reviews with any reuse: 226 (0.39%)
- Brand/time-window reuse: 0.16% (window +/-180 days)
- EfficientNet-B0 embeddings: shape (5442, 1280) (expected dim 1280); deterministic sample of 3,000 image-bearing reviews
- Download coverage: 104,446/105,197 unique images succeeded (99.29%); failed downloads remain unmasked as missing/NaN (never treated as suspicious)

## Scope & missingness
- All user review images in All_Beauty were downloaded at `small` resolution (~256px) for pHash/reuse.
- Product catalogue metadata images are not used in the reuse signal (re-sharing a listing image across reviews of the same product is expected, not a fake-review signal).
- EfficientNet-B0 embeddings and CLIP consistency are computed on a deterministic random sample of reviews with images (see `IMAGE_EMBED_SAMPLE_REVIEWS` in config) due to CPU-only compute.
- Reviews without an image keep `has_image=0` and NaN consistency/reuse values; missing images are never imputed as suspicious.
- Review IDs are truncated hashes; consistency merges use a composite `review_key` (`review_id|product_id|reviewer_id|review_time`) to avoid hash-collision misattribution.

## Near-duplicate pair spot check
- Full list: `stage3a_near_duplicate_pairs.csv`; enriched examples: `stage3_spotcheck.md`; visual contact sheet: `stage3_near_duplicate_pairs_sample.png`.
- The five visually inspected pairs are pixel-identical photos reused across different review titles (selfies, hair, makeup set, hair clips), confirming that the pHash reuse signal captures real cross-review image reuse.