# ============================================================
# review-authenticity/src/fusion_features.py
# Stage 4 shared feature builders for Model 2 fusion.
# Input vector H = [T, I, R, c_ti, c_rs, c_ir, has_image, has_text]
# with explicit modality-presence masks and reliability scores.
# ============================================================

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from features_text import NUMERIC_FEATURES  # noqa: E402

TEXT_BASE_COLS = [
    "p_word_logreg",
    "p_word_svc",
    "p_char_svc",
    "p_struct",
    "l_word_logreg",
    "l_word_svc",
    "l_char_svc",
    "l_struct",
]
RATING_FEATURE_NAMES = ["rating_norm", "sentiment_score"]
CONSISTENCY_FEATURE_NAMES = [
    "c_rs",
    "rating_norm",
    "sentiment_norm",
    "c_ti",
    "c_ti_max",
    "c_ti_min",
    "c_ir",
    "c_ir_global",
    "c_ir_brand",
    "has_image",
    "has_text",
    "has_processed_image",
    "c_ti_available",
    "c_ir_available",
]
# Columns that are always 0 in YelpCHI training (no image modalities there).
# Their first-layer weights are zero-initialised so they cannot inject
# untrained noise on Amazon image-bearing reviews.
CONSISTENCY_UNSUPERVISED_COLS = [
    "c_ti",
    "c_ti_max",
    "c_ti_min",
    "c_ir",
    "c_ir_global",
    "c_ir_brand",
    "has_image",
    "has_processed_image",
    "c_ti_available",
    "c_ir_available",
]
IMAGE_QUALITY_FEATURES = [
    "c_ti",
    "c_ti_max",
    "c_ti_min",
    "c_ir",
    "c_ir_global",
    "c_ir_brand",
    "reuse_global_images",
    "reuse_brand_images",
    "n_reuse_global_reviews",
    "n_reuse_brand_reviews",
    "log_n_images",
]
IMAGE_RAW_DIM = 1280
IMAGE_PCA_DIM = 64
IMAGE_BRANCH_RELIABILITY = 0.31  # 2*AUC-1 proxy placeholder; overwritten by trained estimate
MASK_NAMES = ["has_text", "has_rating", "has_image_embedded", "has_consistency"]


def add_review_key(df: pd.DataFrame) -> pd.DataFrame:
    """Composite key matching the Stage 3 feature builders."""
    df = df.copy()
    parts = []
    for col in ["review_id", "product_id", "reviewer_id", "review_time"]:
        if col in df.columns:
            parts.append(df[col].fillna("").astype(str))
        else:
            parts.append(pd.Series([""] * len(df), index=df.index))
    df["review_key"] = parts[0] + "|" + parts[1] + "|" + parts[2] + "|" + parts[3]
    return df


def get_analysis_text(df: pd.DataFrame) -> pd.Series:
    """Title + body when a title exists, mirroring Stage 2 feature extraction."""
    body = df["review_text"].fillna("").astype(str) if "review_text" in df.columns else pd.Series([""] * len(df), index=df.index)
    if "title" in df.columns:
        title = df["title"].fillna("").astype(str).str.strip()
        combined = np.where(title.str.len() > 0, title + ". " + body, body)
        return pd.Series(combined, index=df.index)
    return body


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype("float64"), 1e-4, 1 - 1e-4)
    return np.log(p / (1.0 - p)).astype("float32")


def predict_text_bases(
    df: pd.DataFrame,
    bundle: dict,
    batch_size: int = 25000,
    verbose: bool = True,
) -> pd.DataFrame:
    """Apply the four saved Stage 2 text models to a dataframe (batched)."""
    models = bundle["models"]
    texts = get_analysis_text(df).to_numpy()

    def run(name: str, kind: str) -> np.ndarray:
        out = np.zeros(len(texts), dtype="float32")
        if len(texts) == 0:
            return out
        m = models[name]
        if kind == "text":
            vec, clf = m["vectorizer"], m["classifier"]
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                X = vec.transform(batch)
                out[start : start + batch_size] = clf.predict_proba(X)[:, 1]
                if verbose and len(texts) > batch_size:
                    print(f"[text-base] {name} {min(start + batch_size, len(texts)):,}/{len(texts):,}", flush=True)
        else:
            cols = m["feature_columns"]
            X = df[cols].to_numpy(dtype="float32")
            for start in range(0, len(texts), batch_size):
                out[start : start + batch_size] = m["pipeline"].predict_proba(X[start : start + batch_size])[:, 1]
                if verbose and len(texts) > batch_size:
                    print(f"[text-base] {name} {min(start + batch_size, len(texts)):,}/{len(texts):,}", flush=True)
        return out

    p_word_lr = run("tfidf_word_logreg", "text")
    p_word_svc = run("tfidf_word_linear_svc_calibrated", "text")
    p_char_svc = run("tfidf_char_linear_svc_calibrated", "text")
    p_struct = run("structured_vader_logreg", "struct")
    return pd.DataFrame(
        {
            "p_word_logreg": p_word_lr,
            "p_word_svc": p_word_svc,
            "p_char_svc": p_char_svc,
            "p_struct": p_struct,
            "l_word_logreg": _logit(p_word_lr),
            "l_word_svc": _logit(p_word_svc),
            "l_char_svc": _logit(p_char_svc),
            "l_struct": _logit(p_struct),
        }
    )


def build_text_matrix(df: pd.DataFrame, base_probs: pd.DataFrame) -> np.ndarray:
    """T modality features: base model scores/logits + lexical/VADER descriptors."""
    cols = [base_probs[c].to_numpy(dtype="float32") for c in TEXT_BASE_COLS]
    for c in NUMERIC_FEATURES:
        v = pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy(dtype="float64")
        if c in ("char_count", "word_count"):
            v = np.log1p(np.clip(v, 0, None))
        elif c in ("exclamation_count", "question_count"):
            v = np.clip(v, 0, 20)
        cols.append(v.astype("float32"))
    helpful = np.log1p(
        np.clip(pd.to_numeric(df["helpful_vote"], errors="coerce").fillna(0).to_numpy(dtype="float64"), 0, None)
    )
    cols.append(helpful.astype("float32"))
    return np.column_stack(cols).astype("float32")


def build_rating_and_consistency(df: pd.DataFrame) -> dict:
    """Rating branch features, consistency vector, masks and reliability scores."""
    n = len(df)
    rating = pd.to_numeric(df["rating"], errors="coerce").to_numpy(dtype="float64")
    sentiment = pd.to_numeric(df["sentiment_score"], errors="coerce").to_numpy(dtype="float64")
    rating_norm = (rating - 1.0) / 4.0
    sentiment_norm = (sentiment + 1.0) / 2.0
    rating_ok = np.isfinite(rating_norm)
    sent_ok = np.isfinite(sentiment_norm)
    rating_norm_f = np.where(rating_ok, rating_norm, 0.0)
    sentiment_norm_f = np.where(sent_ok, sentiment_norm, 0.5)
    c_rs = np.where(
        rating_ok & sent_ok,
        np.clip(1.0 - np.abs(rating_norm - sentiment_norm), 0.0, 1.0),
        0.5,
    )
    sentiment_score = np.where(np.isfinite(sentiment), sentiment, 0.0)

    def col(name: str, default=0.0) -> np.ndarray:
        if name in df.columns:
            v = pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy(dtype="float64")
            # boolean columns come through as 0/1
            return v
        return np.full(n, default, dtype="float64")

    c_ti_raw = pd.to_numeric(df["c_ti"], errors="coerce").to_numpy(dtype="float64") if "c_ti" in df.columns else np.full(n, np.nan)
    c_ir_raw = pd.to_numeric(df["c_ir"], errors="coerce").to_numpy(dtype="float64") if "c_ir" in df.columns else np.full(n, np.nan)
    c_ti_avail = np.isfinite(c_ti_raw).astype("float64")
    c_ir_avail = np.isfinite(c_ir_raw).astype("float64")

    word_count = pd.to_numeric(df["word_count"], errors="coerce").fillna(0).to_numpy(dtype="float64")
    has_text = (word_count > 0).astype("float64")
    has_image = col("has_image").astype("float64")
    has_proc = col("has_processed_image").astype("float64") if "has_processed_image" in df.columns else np.zeros(n)
    char_count = pd.to_numeric(df["char_count"], errors="coerce").fillna(0).to_numpy(dtype="float64")

    C = {
        "c_rs": c_rs,
        "rating_norm": rating_norm_f,
        "sentiment_norm": sentiment_norm_f,
        "c_ti": np.where(c_ti_avail > 0, c_ti_raw, 0.0),
        "c_ti_max": np.where(c_ti_avail > 0, col("c_ti_max"), 0.0),
        "c_ti_min": np.where(c_ti_avail > 0, col("c_ti_min"), 0.0),
        "c_ir": np.where(c_ir_avail > 0, c_ir_raw, 0.0),
        "c_ir_global": np.where(c_ir_avail > 0, col("c_ir_global"), 0.0),
        "c_ir_brand": np.where(c_ir_avail > 0, col("c_ir_brand"), 0.0),
        "has_image": has_image,
        "has_text": has_text,
        "has_processed_image": has_proc,
        "c_ti_available": c_ti_avail,
        "c_ir_available": c_ir_avail,
    }
    consistency = np.column_stack([C[name].astype("float32") for name in CONSISTENCY_FEATURE_NAMES])
    rating_feats = np.column_stack([rating_norm_f.astype("float32"), sentiment_score.astype("float32")])

    masks = np.column_stack(
        [
            has_text,
            rating_ok.astype("float64"),
            np.zeros(n),  # filled by caller once image embedding presence is known
            ((has_text > 0) | (c_ti_avail > 0) | (c_ir_avail > 0)).astype("float64"),
        ]
    )
    q_text = has_text * np.clip(
        0.5 + 0.5 * np.clip(np.log1p(char_count) / np.log1p(500.0), 0, 1), 0.5, 1.0
    )
    quality = np.column_stack(
        [
            q_text,
            rating_ok.astype("float64"),
            np.zeros(n),  # image reliability filled by caller
            ((has_text > 0) | (c_ti_avail > 0) | (c_ir_avail > 0)).astype("float64"),
        ]
    )
    return {
        "rating": rating_feats,
        "consistency": consistency,
        "masks": masks.astype("float32"),
        "quality": quality.astype("float32"),
    }


def aggregate_image_embeddings(index_review_ids: np.ndarray, embeddings: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Mean-pool L2-normalised per-image embeddings per review_id."""
    df = pd.DataFrame({"review_id": index_review_ids.astype(str)})
    df["row"] = np.arange(len(df))
    E = embeddings.astype("float32")
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    E = E / np.clip(norms, 1e-9, None)
    out_ids, out_emb = [], []
    for rid, grp in df.groupby("review_id", sort=True):
        rows = grp["row"].to_numpy()
        v = E[rows].mean(axis=0)
        v = v / max(float(np.linalg.norm(v)), 1e-9)
        out_ids.append(rid)
        out_emb.append(v)
    return out_ids, np.vstack(out_emb).astype("float32")


def image_quality_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = []
    for c in IMAGE_QUALITY_FEATURES:
        if c == "log_n_images":
            v = np.log1p(pd.to_numeric(df.get("n_images", 0), errors="coerce").fillna(0).to_numpy(dtype="float64"))
        else:
            v = pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy(dtype="float64") if c in df.columns else np.zeros(len(df))
        cols.append(v.astype("float32"))
    return np.column_stack(cols).astype("float32")
