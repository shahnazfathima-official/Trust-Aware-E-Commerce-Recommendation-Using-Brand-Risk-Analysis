# ============================================================
# review-authenticity/src/config.py
# Central Configuration for Phase II Model 2:
# Multimodal Review Authenticity
# ============================================================

from pathlib import Path

# ------------------------------------------------------------
# 1. BASE DIRECTORIES & PATH RESOLUTION
# ------------------------------------------------------------

SRC_DIR = Path(__file__).resolve().parent
MODEL2_DIR = SRC_DIR.parent
WORKSPACE_ROOT = MODEL2_DIR.parent

DATA_DIR = MODEL2_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = MODEL2_DIR / "models"
NOTEBOOKS_DIR = MODEL2_DIR / "notebooks"
REPORTS_DIR = MODEL2_DIR / "reports"

# Ensure directories exist automatically
for _d in (
    RAW_DATA_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    NOTEBOOKS_DIR,
    REPORTS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. PHASE I SHARED PATHS (READ-ONLY)
# ------------------------------------------------------------

PHASE1_TRUST_DATASET_PATH = (
    WORKSPACE_ROOT
    / "behavioral-analysis"
    / "data"
    / "processed"
    / "final_brand_trust_dataset.csv"
)
PHASE1_MODEL1_TEST_RESULTS_PATH = (
    WORKSPACE_ROOT / "user-intent" / "data" / "purchase_prediction_test_results.csv"
)
REES46_PRODUCT_CATALOG_PATH = (
    WORKSPACE_ROOT / "recommendation" / "data" / "product_catalog.csv"
)


# ------------------------------------------------------------
# 3. RAW DATASET PLACEHOLDERS (STAGE 1 FILLS THESE)
# ------------------------------------------------------------
# YelpCHI / YelpNYC proxy-labelled benchmark data
YELP_RAW_DIR = RAW_DATA_DIR / "yelp"
# Public mirror ships train/test CSVs with embedded text + Label (Y/N)
YELP_TRAIN_PATH = YELP_RAW_DIR / "training_data.csv"
YELP_TEST_PATH = YELP_RAW_DIR / "testing_data.csv"
# Normalised single-file outputs written by Stage 1 audit/preprocessing
YELP_REVIEWS_PATH = YELP_RAW_DIR / "yelp_reviews.csv"
YELP_LABELS_PATH = YELP_RAW_DIR / "yelp_labels.csv"
YELP_IMAGES_PATH = YELP_RAW_DIR / "yelp_images.csv"

# Amazon Reviews 2023 category files + metadata (image URLs, brand)
AMAZON_RAW_DIR = RAW_DATA_DIR / "amazon"
AMAZON_REVIEWS_PATH = AMAZON_RAW_DIR / "amazon_reviews.jsonl"
AMAZON_METADATA_PATH = AMAZON_RAW_DIR / "amazon_metadata.jsonl"
AMAZON_IMAGES_DIR = AMAZON_RAW_DIR / "images"

# Selected Amazon category subset (frozen in Stage 1 audit)
TARGET_AMAZON_CATEGORIES = ["All_Beauty"]  # quick-start subset; change after audit


# ------------------------------------------------------------
# 4. INTERMEDIATE & PROCESSED OUTPUT PATHS
# ------------------------------------------------------------

REVIEW_FEATURES_PATH = PROCESSED_DATA_DIR / "review_features.parquet"
TEXT_FEATURES_PATH = PROCESSED_DATA_DIR / "text_features.parquet"
IMAGE_EMBEDDINGS_PATH = PROCESSED_DATA_DIR / "image_embeddings.npz"
IMAGE_INDEX_PATH = PROCESSED_DATA_DIR / "image_index.csv"
PHASH_TABLE_PATH = PROCESSED_DATA_DIR / "image_phash.csv"
CONSISTENCY_FEATURES_PATH = PROCESSED_DATA_DIR / "consistency_features.parquet"
REVIEW_SCORES_PATH = PROCESSED_DATA_DIR / "review_scores.csv"


# ------------------------------------------------------------
# 5. MODEL ARTIFACT PATHS
# ------------------------------------------------------------

TEXT_BASELINE_MODEL_PATH = MODELS_DIR / "text_authenticity_baseline.pkl"
SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_classifier"
FUSION_MODEL_PATH = MODELS_DIR / "multimodal_fusion.pt"
FUSION_CALIBRATOR_PATH = MODELS_DIR / "review_calibrator.pkl"


# ------------------------------------------------------------
# 6. REPRODUCIBILITY & SPLIT SETTINGS
# ------------------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.10


# ------------------------------------------------------------
# 7. TEXT MODALITY SETTINGS
# ------------------------------------------------------------

TEXT_ENCODER_NAME = "distilbert-base-uncased"
SENTENCE_ENCODER_NAME = "all-MiniLM-L6-v2"
SENTIMENT_LABELS = ["negative", "neutral", "positive"]

ASPECT_KEYWORDS = {
    "quality": ["quality", "build", "material", "sturdy", "flimsy", "durable"],
    "price": ["price", "cost", "expensive", "cheap", "value", "worth"],
    "packaging": ["package", "packaging", "box", "damaged", "sealed"],
    "durability": ["durability", "last", "broke", "broken", "wear"],
    "delivery": ["delivery", "shipping", "shipped", "arrived", "late"],
    "customer_service": ["service", "support", "return", "refund", "seller"],
}

# Lexical features used by text baseline
MIN_REVIEW_WORDS = 3
MAX_TEXT_LENGTH_TOKENS = 256


# ------------------------------------------------------------
# 8. IMAGE MODALITY SETTINGS
# ------------------------------------------------------------

IMAGE_ENCODER_NAME = "efficientnet_b0"
IMAGE_EMBEDDING_DIM = 1280
IMAGE_INPUT_SIZE = 224
IMAGE_BATCH_SIZE = 32
PHASH_HASH_SIZE = 8
PHASH_HAMMING_DUPLICATE_THRESHOLD = 6  # <= this distance => near-duplicate
PHASH_SIMILARITY_MIN_REVIEWS = 2

# Stage 3 scoping / tuning (CPU-only environment)
IMAGE_EMBED_SAMPLE_REVIEWS = 3000  # deterministic sample of image-bearing reviews for CNN/CLIP
IMAGE_DOWNLOAD_WORKERS = 64
REUSE_BRAND_WINDOW_DAYS = 180
CLIP_BATCH_SIZE = 32
CLIP_MAX_TEXT_TOKENS = 77


# ------------------------------------------------------------
# 9. CROSS-MODAL CONSISTENCY SETTINGS
# ------------------------------------------------------------

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
TEXT_IMAGE_CONSISTENCY_FLOOR = 0.15  # below this => weak text-image match
RATING_SENTIMENT_SCALE = 5.0


# ------------------------------------------------------------
# 10. FUSION & CALIBRATION SETTINGS
# ------------------------------------------------------------

FUSION_HIDDEN_DIMS = [256, 128, 64]
FUSION_DROPOUT = 0.25
FUSION_LR = 1e-3
FUSION_EPOCHS = 30
FUSION_BATCH_SIZE = 64

CALIBRATION_METHOD = "isotonic"  # fallback: "platt"
ECE_NUM_BINS = 10
PR_AUC_AVERAGE_METHOD = "weighted"


# ------------------------------------------------------------
# 11. OUTPUT SCHEMA (FROZEN IN STAGE 4)
# ------------------------------------------------------------

REVIEW_SCORES_COLUMNS = [
    "review_id",
    "product_id",
    "brand_norm",
    "review_time",
    "rating",
    "review_risk",
    "review_confidence",
    "sentiment_score",
    "sentiment_label",
    "c_ti",
    "c_rs",
    "c_ir",
    "has_image",
    "has_text",
    "top_signal",
    "model_version",
]

MODEL_VERSION = "phase2-model2-v1"
