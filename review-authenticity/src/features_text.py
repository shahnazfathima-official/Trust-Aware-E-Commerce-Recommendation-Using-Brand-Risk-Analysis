# ============================================================
# review-authenticity/src/features_text.py
# Stage 2 - Text Modality Feature Extraction
#   - structural / lexical review features
#   - VADER sentiment (baseline sentiment, no training needed)
#   - aspect-level sentiment for 6 configured aspects
# Outputs:
#   - data/processed/text_features.parquet      (YelpCHI labelled)
#   - data/processed/review_features.parquet    (Amazon All_Beauty)
# ============================================================

import argparse
import hashlib
import json
import math
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402

# ------------------------------------------------------------
# Regexes & Aspect Patterns
# ------------------------------------------------------------

WORD_RE = re.compile(r"[A-Za-z0-9']+")
ALPHA_RE = re.compile(r"[A-Za-z]")
CAPS_RE = re.compile(r"[A-Z]")
DIGIT_RE = re.compile(r"[0-9]")
SENT_SPLIT_RE = re.compile(r"[.!?\n]+")

ASPECT_PATTERNS = {
    aspect: re.compile(
        r"\b(?:" + "|".join(re.escape(k) for k in keywords) + r")\b", re.IGNORECASE
    )
    for aspect, keywords in cfg.ASPECT_KEYWORDS.items()
}

AELLIPSIS = "..."
MAX_ANALYSIS_CHARS = 4000

NUMERIC_FEATURES = [
    "char_count",
    "word_count",
    "sentence_count",
    "avg_word_len",
    "unique_word_ratio",
    "repetition_ratio",
    "exclamation_count",
    "question_count",
    "caps_ratio",
    "digit_ratio",
    "specificity_proxy",
    "sentiment_score",
    "sentiment_pos",
    "sentiment_neg",
    "sentiment_neu",
]
for _a in cfg.ASPECT_KEYWORDS:
    NUMERIC_FEATURES.append(f"aspect_{_a}_sentiment")
    NUMERIC_FEATURES.append(f"aspect_{_a}_mentions")

_VADER = None


def _get_vader():
    global _VADER
    if _VADER is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        _VADER = SentimentIntensityAnalyzer()
    return _VADER


# ------------------------------------------------------------
# Per-text feature extraction
# ------------------------------------------------------------

def _sentiment_label(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def extract_single(text: str) -> dict:
    vader = _get_vader()
    t = (text or "")[:MAX_ANALYSIS_CHARS]
    t_stripped = t.strip()

    words = WORD_RE.findall(t_stripped)
    word_count = len(words)
    char_count = len(t_stripped)

    sentences = [s.strip() for s in SENT_SPLIT_RE.split(t_stripped) if s.strip()]
    sentence_count = len(sentences) if sentences else 1

    lower_words = [w.lower() for w in words]
    unique_count = len(set(lower_words))
    unique_ratio = (unique_count / word_count) if word_count else 0.0
    repetition_ratio = 1.0 - unique_ratio

    avg_word_len = (sum(len(w) for w in words) / word_count) if word_count else 0.0
    letters = len(ALPHA_RE.findall(t_stripped))
    caps = len(CAPS_RE.findall(t_stripped))
    digits = len(DIGIT_RE.findall(t_stripped))

    exclam = t_stripped.count("!")
    question = t_stripped.count("?")

    polarity = vader.polarity_scores(t_stripped) if t_stripped else {
        "neg": 0.0, "neu": 1.0, "pos": 0.0, "compound": 0.0
    }
    compound = float(polarity.get("compound", 0.0))

    row = {
        "char_count": char_count,
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_word_len": avg_word_len,
        "unique_word_ratio": unique_ratio,
        "repetition_ratio": repetition_ratio,
        "exclamation_count": exclam,
        "question_count": question,
        "caps_ratio": (caps / letters) if letters else 0.0,
        "digit_ratio": (digits / char_count) if char_count else 0.0,
        "specificity_proxy": unique_ratio * math.log1p(word_count),
        "sentiment_score": compound,
        "sentiment_pos": float(polarity.get("pos", 0.0)),
        "sentiment_neg": float(polarity.get("neg", 0.0)),
        "sentiment_neu": float(polarity.get("neu", 0.0)),
        "sentiment_label": _sentiment_label(compound),
    }

    for aspect, pattern in ASPECT_PATTERNS.items():
        if pattern.search(t_stripped):
            matched_sents = [s for s in sentences if pattern.search(s)]
            mentions = len(matched_sents)
            if mentions:
                scores = [vader.polarity_scores(s)["compound"] for s in matched_sents]
                row[f"aspect_{aspect}_sentiment"] = float(np.mean(scores))
            else:
                row[f"aspect_{aspect}_sentiment"] = np.nan
            row[f"aspect_{aspect}_mentions"] = mentions
        else:
            row[f"aspect_{aspect}_sentiment"] = np.nan
            row[f"aspect_{aspect}_mentions"] = 0

    return row


def _extract_chunk(texts):
    # Worker entrypoint (top-level for Windows spawn)
    out = {col: [] for col in NUMERIC_FEATURES}
    out["sentiment_label"] = []
    for text in texts:
        rec = extract_single(text)
        for col in NUMERIC_FEATURES:
            out[col].append(rec.get(col))
        out["sentiment_label"].append(rec["sentiment_label"])
    return out


def compute_features(texts, workers: int = 4, chunk_size: int = 2000) -> pd.DataFrame:
    texts = [("" if t is None else str(t)) for t in texts]
    n = len(texts)
    if n == 0:
        return pd.DataFrame(columns=NUMERIC_FEATURES + ["sentiment_label"])

    chunks = [texts[i : i + chunk_size] for i in range(0, n, chunk_size)]

    if workers <= 1 or len(chunks) == 1:
        parts = [_extract_chunk(c) for c in chunks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_extract_chunk, chunks))

    merged = {col: [] for col in NUMERIC_FEATURES}
    merged["sentiment_label"] = []
    for part in parts:
        for col in part:
            merged[col].extend(part[col])

    df = pd.DataFrame(merged)
    for col in NUMERIC_FEATURES:
        if col.endswith("_mentions"):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int16")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    df["sentiment_label"] = df["sentiment_label"].astype("category")
    return df


# ------------------------------------------------------------
# Dataset builders
# ------------------------------------------------------------

def build_yelp_features(workers: int = 4) -> pd.DataFrame:
    df = pd.read_csv(cfg.YELP_TRAIN_PATH, low_memory=False)

    out = pd.DataFrame(
        {
            "review_id": df["review ID"].astype(str),
            "product_id": df["product ID"].astype(str),
            "reviewer_id": df["reviewer ID"].astype(str),
            "brand_norm": "",
            "review_time": df["Date"].astype(str),
            "rating": pd.to_numeric(df["rating_OhNo"], errors="coerce"),
            "title": "",
            "review_text": df["reviews"].fillna("").astype(str),
            "helpful_vote": pd.to_numeric(df["rating_Helpful"], errors="coerce").fillna(0),
            "verified_purchase": np.nan,
            "has_image": False,
            "n_images": 0,
            "source": "yelpchi",
            "label": (
                df["Label"].astype(str).str.strip().str.upper() == "Y"
            ).astype("int8"),
        }
    )

    t0 = time.time()
    feats = compute_features(out["review_text"].tolist(), workers=workers)
    print(f"[yelp] extraction for {len(out):,} rows took {time.time()-t0:.1f}s")

    out = pd.concat([out.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
    cfg.TEXT_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cfg.TEXT_FEATURES_PATH, index=False)
    print(f"[yelp] wrote {cfg.TEXT_FEATURES_PATH} ({len(out):,} rows x {len(out.columns)} cols)")
    return out


def load_amazon_brand_map() -> dict:
    """parent_asin -> lowercase brand/store (fallback: details Brand)."""
    mapping = {}
    if not cfg.AMAZON_METADATA_PATH.exists():
        return mapping
    with open(cfg.AMAZON_METADATA_PATH, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = rec.get("parent_asin")
            if not pid:
                continue
            brand = (rec.get("store") or "").strip()
            if not brand:
                details = rec.get("details") or {}
                if isinstance(details, dict):
                    brand = str(details.get("Brand") or details.get("brand") or "").strip()
            mapping[pid] = brand.lower() if brand else "unknown"
    return mapping


def _make_review_id(asin: str, user_id: str, timestamp, text: str) -> str:
    raw = f"{asin}|{user_id}|{timestamp}|{str(text)[:120]}".encode("utf-8", errors="ignore")
    return hashlib.sha1(raw).hexdigest()[:16]


def _ts_to_str(ms) -> str:
    try:
        return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def build_amazon_features(workers: int = 4, max_rows: int | None = None, read_chunk: int = 25000):
    brand_map = load_amazon_brand_map()
    print(f"[amazon] brand map entries: {len(brand_map):,}")

    rows_meta = []
    analysis_texts = []
    frames = []
    processed = 0
    t0 = time.time()

    def flush(meta_list, texts):
        if not meta_list:
            return None
        feats = compute_features(texts, workers=workers)
        meta_df = pd.DataFrame(meta_list)
        return pd.concat([meta_df.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)

    with open(cfg.AMAZON_REVIEWS_PATH, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if max_rows is not None and processed >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            parent = rec.get("parent_asin") or rec.get("asin") or ""
            asin = rec.get("asin") or parent
            user_id = rec.get("user_id") or ""
            title = rec.get("title") or ""
            text = rec.get("text") or ""
            ts = rec.get("timestamp")
            images = rec.get("images") or []
            n_images = len(images) if isinstance(images, list) else 0
            full_text = f"{title}. {text}" if title else text

            rows_meta.append(
                {
                    "review_id": _make_review_id(asin, user_id, ts, text),
                    "product_id": parent,
                    "asin": asin,
                    "reviewer_id": user_id,
                    "brand_norm": brand_map.get(parent, "unknown"),
                    "review_time": _ts_to_str(ts),
                    "rating": rec.get("rating"),
                    "title": title,
                    "review_text": text,
                    "helpful_vote": rec.get("helpful_vote", 0),
                    "verified_purchase": bool(rec.get("verified_purchase", False)),
                    "has_image": n_images > 0,
                    "n_images": n_images,
                    "source": "amazon",
                    "label": np.nan,
                }
            )
            analysis_texts.append(full_text)
            processed += 1

            if len(rows_meta) >= read_chunk:
                part = flush(rows_meta, analysis_texts)
                if part is not None:
                    frames.append(part)
                print(f"[amazon] processed {processed:,} reviews ({time.time()-t0:.1f}s)")
                rows_meta, analysis_texts = [], []

    part = flush(rows_meta, analysis_texts)
    if part is not None:
        frames.append(part)

    out = pd.concat(frames, ignore_index=True)
    # Normalise dtypes
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce").astype("float32")
    out["helpful_vote"] = pd.to_numeric(out["helpful_vote"], errors="coerce").fillna(0).astype("int32")
    out["n_images"] = pd.to_numeric(out["n_images"], errors="coerce").fillna(0).astype("int16")
    out["verified_purchase"] = out["verified_purchase"].astype(bool)
    out["has_image"] = out["has_image"].astype(bool)

    cfg.REVIEW_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cfg.REVIEW_FEATURES_PATH, index=False)
    print(
        f"[amazon] wrote {cfg.REVIEW_FEATURES_PATH} "
        f"({len(out):,} rows x {len(out.columns)} cols) in {time.time()-t0:.1f}s"
    )
    return out


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 text feature extraction")
    parser.add_argument("--dataset", choices=["yelp", "amazon", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    if args.dataset in ("yelp", "all"):
        build_yelp_features(workers=args.workers)
    if args.dataset in ("amazon", "all"):
        build_amazon_features(workers=args.workers, max_rows=args.max_rows)


if __name__ == "__main__":
    main()
