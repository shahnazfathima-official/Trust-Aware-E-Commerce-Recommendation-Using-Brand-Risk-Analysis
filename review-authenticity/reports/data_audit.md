# Phase II - Stage 1 Data Audit

Generated: 2026-12-17T17:07:20.926503+00:00
Amazon target category: All_Beauty

## Amazon Reviews 2023 - Reviews
- File: `D:\clickstream\phase 1\modelsML\review-authenticity\data\raw\amazon\amazon_reviews.jsonl`
- Total reviews: 701,528
- Unique users: 631,986
- Unique parent ASINs: 112,565
- Rating distribution: {'1': 102080, '2': 43034, '3': 56307, '4': 79381, '5': 420726}
- Verified purchases: 634,969 (90.51%)
- Reviews with images: 59,684 (8.51%)
- Total review images: 107,122
- Non-empty text: 99.9%
- Date range: 2000-11-01 to 2023-09-09

## Amazon Reviews 2023 - Item Metadata
- File: `D:\clickstream\phase 1\modelsML\review-authenticity\data\raw\amazon\amazon_metadata.jsonl`
- Total items: 112,590
- Unique parent ASINs: 112,590
- Unique brands (store): 30,368
- Items missing brand: 11,331 (10.06%)
- Items with images: 112,590 (100.0%)
- Items with hi-res images: 112,590 (100.0%)
- Items with price: 15.72%
- Top categories: [('All Beauty', 112135), ('Premium Beauty', 455)]

## Amazon Linkage (reviews -> metadata)
- Reviews linked to metadata: 701,528 (100.0%)
- Reviews with metadata brand: 651,636 (92.89%)
- Reviews with metadata image: 701,528 (100.0%)
- Reviews with user-uploaded review image: 59,684 (8.51%)
- Reviews with any image (review or metadata): 701,528 (100.0%)

## YelpCHI Benchmark (proxy labels)
- Total rows: 67,395
- Labeled rows: 47,176
- Unlabeled rows: 20,219
- Label distribution (labeled rows): {'N': 40933, 'Y': 6243}
- Spam/fake rate (labeled rows): 13.23%
- Rating distribution: {'1': 3493, '2': 5003, '3': 9186, '4': 24314, '5': 25399}
- Non-empty review text: 67,395 (100.0%)
- Date range: {'min': '2004-10-12 00:00:00', 'max': '2012-10-08 00:00:00'}
  - `training_data.csv`: 47,176 rows, label column=yes, labels={'N': 40933, 'Y': 6243}
  - `testing_data.csv`: 20,219 rows, label column=NO

## Phase I REES46 Catalog
- Products: 30,223
- Unique brands: 1,746
- Top brands: {'samsung': 551, 'bosch': 472, 'xiaomi': 417, 'respect': 355, 'apple': 341, 'hp': 326, 'casio': 315, 'sony': 310, 'lucente': 272, 'philips': 217}

## Stage 1 Decisions & Label Policy

- **Amazon category subset:** `All_Beauty` is used as the initial development subset. It has 100% review-to-metadata linkage and usable product images for all items; only a minority of reviews carry user-uploaded images (8.51%).
- **Review authenticity labels:** Amazon Reviews 2023 has **no** genuine/fake labels. `verified_purchase` is treated only as an evidence feature, never as a label (a verified purchase is not proof of authenticity).
- **YelpCHI proxy labels:** Only `training_data.csv` is labelled (47,176 rows; 6,243 spam / 40,933 non-spam, 13.23% spam). `testing_data.csv` (20,219 rows) has **no** label column, so it cannot be used for supervised evaluation. Model 2 training will use a stratified train/val/test split of the labelled file; the unlabelled file can be kept for qualitative or unsupervised consistency checks only.
- **Brand matching (REES46 <-> Amazon):** exact normalised matches are auto-accepted; fuzzy matches are suggestions only and require `verified_manual=True` before fusion. Matching coverage is summarised in `brand-trust-fusion/reports/brand_matching_summary.json`.
- **Limitations to document:** YelpCHI proxy labels come from Yelp's filter (not ground truth); YelpCHI is hotel/restaurant review text while Amazon is the target e-commerce domain (domain transfer gap); brand-name matching is name-based and can produce false positives/negatives; images are mostly product catalogue images rather than user-uploaded review photos.
- **Recommended follow-up:** evaluate adding an Amazon category aligned with Phase I appliances/electronics (e.g. `Appliances`) if Phase I brand coverage needs to be higher for Model 1 fusion.
