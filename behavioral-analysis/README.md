# Behavioral Analysis

This folder implements the behavioral-risk and brand-trust scoring pipeline for e-commerce clickstream data. The system reads raw user events, converts them into brand-by-category behavioral signals, filters for evidence-rich observations, trains an anomaly model, and then converts those anomaly signals into brand-level suspiciousness and trust scores.

The overall pipeline is designed to work with very large transaction/event files without loading the full dataset into memory at once.

## Goal

The project answers a simple but important business question:

- Which brands show behavior that is unusually different from their own category patterns?
- How risky or suspicious is each brand based on that deviation?
- How trusted should a brand be after converting suspiciousness into a normalized trust score?

This is implemented as a multi-stage pipeline that starts with raw clickstream data and ends with a final brand trust dataset.

## Implementation flow

The code is organized into phases, which are coordinated by the main entry point in [main.py](./main.py) and the orchestration logic in [src/pipeline.py](./src/pipeline.py).

### 1. Configuration and dataset setup

The central configuration is defined in [src/config.py](./src/config.py).

Key responsibilities:

- Resolves the raw CSV path (`2019-Oct.csv`) across common workspace locations.
- Defines processed data paths under `data/processed/`.
- Defines model artifacts in `models/`.
- Sets chunking parameters for large-file processing.
- Stores required columns, valid event types, evidence thresholds, and model hyperparameters.

This file acts as the single source of truth for all intermediate outputs and model settings.

### 2. Large-file data loading

The data loader in [src/data_loader.py](./src/data_loader.py) handles the fact that the raw clickstream dataset can be very large.

It implements:

- `check_dataset_exists()` to confirm the raw file is present and report file size.
- `read_dataset_in_chunks()` to read the CSV in manageable chunks with `pandas.read_csv(..., chunksize=...)`.
- `validate_columns()` to verify that required event columns exist before processing.
- `load_first_chunk()` and `inspect_first_chunk()` for quick dataset inspection.

This ensures the pipeline is memory-safe and prevents failures when the dataset contains millions of rows.

### 3. Feature extraction: brand × category behavior

The first real analytical stage is implemented in [src/category_relative_features.py](./src/category_relative_features.py).

This stage reads a limited subset of cleaned raw data (first N chunks, by default 3 chunks of 500,000 rows) and generates brand-category behavioral features such as:

- total events
- total views, carts, and purchases
- unique sessions, users, products
- average price and total revenue
- conversion-style rates like:
  - view-to-cart rate
  - cart-to-purchase rate
  - view-to-purchase rate
  - purchase/cart/view event shares

The core idea is to aggregate behavior at the intersection of:

- brand
- category_code

This creates a per-brand, per-category behavioral profile, which makes it possible to compare a brand’s behavior against the category baseline instead of treating the whole catalog as one homogeneous set.

The output of this stage is a final brand-category dataset stored in `data/processed/final_brand_dataset.csv`.

### 4. Model preparation and evidence filtering

The model-preparation stage is in [src/model_preparation.py](./src/model_preparation.py).

This step is responsible for turning the raw brand-category features into a stable, anomaly-detection-ready matrix.

It does the following:

- validates that all required columns are present
- filters to rows with sufficient evidence (`sufficient_evidence == 1`)
- converts numeric features into consistent dtypes
- applies log transforms to count-heavy features using `log1p()` to reduce skew caused by very popular brands
- builds the final feature set from:
  - count features
  - rate features
  - deviation features
  - relative-share features
- handles missing values via median imputation
- applies `RobustScaler` so the model is not overwhelmed by extreme outliers

This stage saves:

- `data/processed/model_ready_features.csv`
- `data/processed/model_feature_matrix.csv`
- `models/feature_scaler.pkl`
- `models/model_feature_columns.txt`

The result is a cleaned, normalized matrix ready for anomaly modeling.

### 5. Isolation Forest anomaly detection

Anomaly detection is implemented in [src/anomaly_model.py](./src/anomaly_model.py).

The model used is `sklearn.ensemble.IsolationForest` configured with:

- `n_estimators = 300`
- `contamination = 0.05`
- `random_state = 42`

The logic is:

- load the model-ready dataset and feature matrix
- train the model on the scaled feature set
- get `model.predict()` values (`+1` for normal, `-1` for anomaly)
- compute `decision_function()`
- convert the decision score into an anomaly-oriented score by negating the decision values and normalizing them to `[0, 1]`

This produces an anomaly score per brand-category observation, where higher values indicate stronger deviation from typical category patterns.

The trained model is saved to `models/isolation_forest.pkl`, and the full anomaly output is saved in `data/processed/anomaly_results.csv`.

### 6. Brand-level suspiciousness aggregation

The suspiciousness aggregation stage is implemented in [src/scoring.py](./src/scoring.py).

This step takes the anomaly results and combines them into a brand-level suspiciousness score.

It does the following:

- removes unknown brands and unknown categories from the scoring process
- keeps only rows with sufficient evidence
- merges anomaly labels with evidence data by `brand` and `category_code`
- calculates, per brand:
  - analyzed categories
  - anomalous categories
  - anomaly category ratio
  - mean anomaly score
  - maximum anomaly score
  - evidence-weighted anomaly score
- produces a final suspiciousness score and risk level

The result is a brand-level suspiciousness file written to `data/output/brand_scores.csv`.

The brand risk score is designed to reflect not just whether a brand had anomalies, but how much anomaly evidence it accumulated across its categories and how strongly those anomalies deviated from the expected behavioral profile.

### 7. Trust score conversion

The final trust score stage is in [src/trust_score.py](./src/trust_score.py).

This converts suspiciousness into a normalized trust value:

- `trust_score = 1.0 - suspiciousness_score`
- values are clipped to the range `[0, 1]`

After this, the code assigns trust categories:

- High Trust: above 0.67
- Medium Trust: between 0.33 and 0.67
- Low Trust: 0.33 or below
- Insufficient Evidence: when no reliable score was produced

The final output is saved to `data/processed/final_brand_trust_dataset.csv` and contains columns such as:

- `brand`
- `analyzed_categories`
- `anomalous_categories`
- `anomaly_category_ratio`
- `mean_anomaly_score`
- `max_anomaly_score`
- `evidence_weighted_anomaly_score`
- `suspiciousness_score`
- `risk_level`
- `trust_score`
- `trust_category`
- `trust_interpretation`
- `scoring_status`

This file is the final business-facing output of the behavioral analysis module.

## Execution entry point

The project is run from [main.py](./main.py):

```bash
python main.py
```

This calls `run_pipeline()` from [src/pipeline.py](./src/pipeline.py), which executes the stages in order:

1. dataset check
2. Phase 6 feature extraction
3. Phase 7 model preparation
4. Phase 8 Isolation Forest training
5. Phase 9 brand suspiciousness scoring
6. Phase 10 trust scoring

The pipeline is designed to skip files that already exist and only recompute the necessary steps when necessary, unless forced with a rerun flag.

## File structure

```text
behavioral-analysis/
├── main.py
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   ├── processed/
│   │   ├── final_brand_dataset.csv
│   │   ├── model_ready_features.csv
│   │   ├── model_feature_matrix.csv
│   │   ├── anomaly_results.csv
│   │   ├── final_brand_trust_dataset.csv
│   │   └── ...
│   └── output/
│       └── brand_scores.csv
├── models/
│   ├── isolation_forest.pkl
│   ├── feature_scaler.pkl
│   └── model_feature_columns.txt
└── src/
    ├── config.py
    ├── data_loader.py
    ├── category_relative_features.py
    ├── model_preparation.py
    ├── anomaly_model.py
    ├── scoring.py
    ├── trust_score.py
    └── pipeline.py
```

## Why this design works

This implementation follows a realistic ML pipeline pattern:

- raw behavior data is processed in chunks for scalability
- brand/category feature engineering creates a rich behavioral context
- evidence thresholds prevent low-signal rows from polluting the model
- robust scaling protects the anomaly model from outlier skew
- Isolation Forest identifies behavior that differs from expected patterns
- a brand-level aggregation converts observation-level anomalies into a business-friendly reputation score
- trust is derived directly from suspiciousness, keeping the logic interpretable

In short, the system does not classify brands from a single event or a single category; it learns from repeated behavioral patterns across product categories and expresses the final result as a normalized brand trust score.

## Dependencies

The module relies on common Python scientific libraries, especially:

- pandas
- numpy
- scikit-learn
- joblib

See [requirements.txt](./requirements.txt) for the pinned dependency list.

## Notes

- The current pipeline is intentionally optimized for a representative working subset of the raw data rather than full end-to-end processing of extremely large clickstream files in one pass.
- Outputs are saved at each stage so the pipeline can be rerun efficiently without rebuilding every dataset from scratch.
- The trust score is meant to support ranking and prioritization, not as a legal or financial compliance score.
