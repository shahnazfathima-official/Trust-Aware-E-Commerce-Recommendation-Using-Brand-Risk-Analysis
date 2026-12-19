# ============================================================
# brand-trust-fusion/src/config.py
# Central Configuration for Phase II Model 1:
# Confidence-Aware Brand Trust Fusion
# ============================================================

from pathlib import Path

# ------------------------------------------------------------
# 1. BASE DIRECTORIES & PATH RESOLUTION
# ------------------------------------------------------------

SRC_DIR = Path(__file__).resolve().parent
MODEL1_DIR = SRC_DIR.parent
WORKSPACE_ROOT = MODEL1_DIR.parent

DATA_DIR = MODEL1_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = MODEL1_DIR / "models"
REPORTS_DIR = MODEL1_DIR / "reports"

# Ensure directories exist automatically
for _d in (PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. PHASE I & MODEL 2 INPUT PATHS (READ-ONLY)
# ------------------------------------------------------------

PHASE1_TRUST_DATASET_PATH = (
    WORKSPACE_ROOT
    / "behavioral-analysis"
    / "data"
    / "processed"
    / "final_brand_trust_dataset.csv"
)
PHASE1_BRAND_FEATURES_PATH = (
    WORKSPACE_ROOT / "behavioral-analysis" / "data" / "processed" / "brand_features.csv"
)
REES46_PRODUCT_CATALOG_PATH = (
    WORKSPACE_ROOT / "recommendation" / "data" / "product_catalog.csv"
)

MODEL2_REVIEW_SCORES_PATH = (
    WORKSPACE_ROOT
    / "review-authenticity"
    / "data"
    / "processed"
    / "review_scores.csv"
)


# ------------------------------------------------------------
# 3. INTERMEDIATE & PROCESSED OUTPUT PATHS
# ------------------------------------------------------------

BRAND_MATCHING_PATH = PROCESSED_DATA_DIR / "brand_matching.csv"
BRAND_REVIEW_EVIDENCE_PATH = PROCESSED_DATA_DIR / "brand_review_evidence.csv"
BRAND_TRUST_PHASE2_PATH = PROCESSED_DATA_DIR / "brand_trust_phase2.csv"
EXPERIMENT_LOG_PATH = WORKSPACE_ROOT / "phase2_eval" / "reports" / "experiment_log.csv"


# ------------------------------------------------------------
# 4. MODEL ARTIFACT PATHS
# ------------------------------------------------------------

FORMULA_FUSION_CONFIG_PATH = MODELS_DIR / "formula_fusion_params.json"
LGBM_FUSION_MODEL_PATH = MODELS_DIR / "brand_fusion_lgbm.pkl"
BRAND_CALIBRATOR_PATH = MODELS_DIR / "brand_calibrator.pkl"


# ------------------------------------------------------------
# 5. BRAND MATCHING SETTINGS (STAGE 1)
# ------------------------------------------------------------

# Exact normalised matches are auto-accepted (confidence 0.99).
# Fuzzy matches are ONLY suggestions for manual review; they are never auto-fused
# until verified_manual is set to True.
BRAND_EXACT_CONFIDENCE = 0.99
BRAND_FUZZY_SUGGESTION_THRESHOLD = 0.88
BRAND_FUZZY_MIN_PREFIX_CHARS = 3
BRAND_FUZZY_MAX_LENGTH_DIFF = 3
BRAND_IGNORE_TOKENS = [
    "official",
    "store",
    "shop",
    "products",
    "product",
    "brand",
    "inc",
    "llc",
    "co",
    "the",
]


# ------------------------------------------------------------
# 6. REVIEW EVIDENCE AGGREGATION SETTINGS (STAGE 5)
# ------------------------------------------------------------

REVIEW_RISK_HIGH_THRESHOLD = 0.60
REVIEW_BURST_WINDOW_DAYS = 7
REVIEW_SIMILARITY_MIN_RATIO = 0.85
REVIEWER_CONCENTRATION_MIN_REVIEWS = 5


# ------------------------------------------------------------
# 7. EVIDENCE RELIABILITY SETTINGS (STAGE 6)
# ------------------------------------------------------------

# Smoothing constant k in C = N / (N + k)
RELIABILITY_SMOOTHING_K = {
    "review": 10.0,
    "sentiment": 10.0,
    "behavior": 5.0,
    "reputation": 10.0,
}

# Evidence-source weights for formula-based fusion (initial / Stage 6 draft)
# Source order: [review, sentiment, behavior, reputation]
SOURCE_NAMES = ["review", "sentiment", "behavior", "reputation"]
SOURCE_IMPORTANCE_Z = [0.0, 0.0, 0.0, 0.0]

# Minimum coverage before a brand is considered low-confidence
MIN_CONFIDENCE_THRESHOLD = 0.35


# ------------------------------------------------------------
# 8. TRUST-TO-RISK MAPPING (CONSISTENT WITH PHASE I)
# ------------------------------------------------------------

# Phase I uses suspiciousness thresholds: Low < 0.33, High > 0.67.
# Since trust = 1 - suspiciousness, trust thresholds are inverted.
TRUST_HIGH_RISK_THRESHOLD = 0.33  # trust < 0.33 => High risk
TRUST_LOW_RISK_THRESHOLD = 0.67   # trust > 0.67 => Low risk

RISK_PENALTIES = {
    "Low": 1.00,
    "Medium": 0.75,
    "High": 0.20,
}


# ------------------------------------------------------------
# 9. LEARNED FUSION SETTINGS (STAGE 7)
# ------------------------------------------------------------

RANDOM_STATE = 42
LGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 10,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "random_state": RANDOM_STATE,
}
CALIBRATION_METHOD = "isotonic"  # fallback: "platt"


# ------------------------------------------------------------
# 10. OUTPUT SCHEMA (FROZEN IN STAGE 6)
# ------------------------------------------------------------

BRAND_TRUST_PHASE2_COLUMNS = [
    "brand",
    "trust_score",
    "confidence",
    "risk_level",
    "penalty_multiplier",
    "suspiciousness_score",
    "trust_category",
    "scoring_status",
    "review_risk",
    "sentiment_risk",
    "behavior_risk",
    "reputation_risk",
    "evidence_coverage",
    "match_confidence",
    "explanation",
    "component_json",
]

REVIEW_EVIDENCE_COLUMNS = [
    "brand_norm",
    "amazon_brand",
    "match_confidence",
    "n_reviews",
    "n_with_image",
    "review_risk_avg",
    "review_risk_weighted",
    "pct_high_risk_reviews",
    "pos_ratio",
    "neg_ratio",
    "neu_ratio",
    "avg_sentiment",
    "rating_mean",
    "rating_var",
    "pct_1star",
    "pct_5star",
    "review_burst_score",
    "review_similarity_avg",
    "verified_purchase_ratio",
    "reviewer_concentration",
    "evidence_quality_q",
    "data_completeness",
]

MODEL_VERSION = "phase2-model1-v1"
