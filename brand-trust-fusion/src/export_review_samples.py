# ============================================================
# brand-trust-fusion/src/export_review_samples.py
# Stage 9: export a small, static per-brand review sample for the
# admin dashboard ("review authenticity panel").
#
# The full Model 2 output (review_scores.csv, ~694k rows / ~100 MB)
# must never be loaded by the API at startup. This script writes a
# bounded CSV (<= 8 reviews per matched brand) with the fields the
# dashboard needs, plus explicit missing-modality flags.
#
# Read-only inputs:
#   review-authenticity/data/processed/review_scores.csv
#   review-authenticity/data/processed/review_features.parquet
#   brand-trust-fusion/data/processed/brand_matching.csv
# Output:
#   brand-trust-fusion/data/processed/review_samples.csv
# ============================================================

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SRC_DIR.parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (  # noqa: E402
    BRAND_MATCHING_PATH,
    PROCESSED_DATA_DIR,
    MODEL2_REVIEW_SCORES_PATH,
    WORKSPACE_ROOT as CFG_WORKSPACE_ROOT,
)

REVIEW_FEATURES_PATH = (
    CFG_WORKSPACE_ROOT / "review-authenticity" / "data" / "processed" / "review_features.parquet"
)
OUT_PATH = PROCESSED_DATA_DIR / "review_samples.csv"

MAX_PER_BRAND = 8
FLAGGED_PER_BRAND = 4          # highest-risk reviews kept per brand
TEXT_CHARS = 240
TITLE_CHARS = 120
RANDOM_STATE = 2026
HIGH_RISK_THRESHOLD = 0.60     # mirrors config.REVIEW_RISK_HIGH_THRESHOLD


def load_accepted_brands() -> set:
    """Brands with an accepted Stage 1 exact/manual link (never fuzzy)."""
    m = pd.read_csv(BRAND_MATCHING_PATH)
    accepted = m[
        m["match_method"].isin(["exact", "manual_verified"]) | (m["verified_manual"] == True)  # noqa: E712
    ]
    return set(accepted["rees46_brand"].astype(str).str.lower().str.strip())


def main() -> int:
    print("[samples] loading Model 2 review scores ...")
    scores = pd.read_csv(
        MODEL2_REVIEW_SCORES_PATH,
        usecols=[
            "review_id",
            "product_id",
            "brand_norm",
            "review_time",
            "rating",
            "review_risk",
            "review_confidence",
            "sentiment_label",
            "has_image",
            "has_text",
            "top_signal",
        ],
    )
    scores["brand_norm"] = scores["brand_norm"].astype(str).str.lower().str.strip()
    accepted = load_accepted_brands()
    scores = scores[scores["brand_norm"].isin(accepted)].copy()
    print(f"[samples] scored reviews for accepted brands: {len(scores):,} "
          f"across {scores['brand_norm'].nunique():,} brands")

    rng = np.random.default_rng(RANDOM_STATE)
    keep_ids = []
    for _, grp in scores.groupby("brand_norm"):
        flagged = grp.nlargest(FLAGGED_PER_BRAND, "review_risk")
        remaining = grp.drop(index=flagged.index)
        n_extra = min(MAX_PER_BRAND - len(flagged), len(remaining))
        if n_extra > 0:
            idx = rng.choice(remaining.index.to_numpy(), size=n_extra, replace=False)
            extra = remaining.loc[idx]
            picked = pd.concat([flagged, extra])
        else:
            picked = flagged
        keep_ids.extend(picked["review_id"].tolist())

    sample = scores[scores["review_id"].isin(set(keep_ids))].copy()
    print(f"[samples] selected {len(sample):,} reviews for the static sample")

    print("[samples] loading review text for selected reviews ...")
    text = pd.read_parquet(
        REVIEW_FEATURES_PATH, columns=["review_id", "title", "review_text"]
    )
    text = text[text["review_id"].isin(set(sample["review_id"]))].drop_duplicates("review_id")
    sample = sample.merge(text, on="review_id", how="left")

    def _clip(value, n):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return ""
        s = str(value).replace("\r", " ").replace("\n", " ").strip()
        return s[:n]

    sample["title_excerpt"] = sample["title"].map(lambda v: _clip(v, TITLE_CHARS))
    sample["text_excerpt"] = sample["review_text"].map(lambda v: _clip(v, TEXT_CHARS))
    sample["has_image"] = sample["has_image"].fillna(False).astype(bool)
    sample["has_text"] = sample["has_text"].fillna(False).astype(bool)

    out = pd.DataFrame({
        "review_id": sample["review_id"].astype(str),
        "brand": sample["brand_norm"],
        "product_asin": sample["product_id"].astype(str),
        "review_time": sample["review_time"].astype(str),
        "rating": pd.to_numeric(sample["rating"], errors="coerce"),
        "review_risk": pd.to_numeric(sample["review_risk"], errors="coerce").round(4),
        "review_confidence": pd.to_numeric(sample["review_confidence"], errors="coerce").round(4),
        "sentiment_label": sample["sentiment_label"].astype(str),
        "top_signal": sample["top_signal"].astype(str),
        "flagged": (pd.to_numeric(sample["review_risk"], errors="coerce")
                    >= HIGH_RISK_THRESHOLD).astype(int),
        "has_image": sample["has_image"].astype(int),
        "has_text": sample["has_text"].astype(int),
        "title_excerpt": sample["title_excerpt"],
        "text_excerpt": sample["text_excerpt"],
    }).sort_values(["brand", "review_risk"], ascending=[True, False])

    out.to_csv(OUT_PATH, index=False)
    stats = {
        "output": str(OUT_PATH),
        "rows": int(len(out)),
        "brands": int(out["brand"].nunique()),
        "flagged_reviews": int(out["flagged"].sum()),
        "reviews_with_image": int(out["has_image"].sum()),
        "reviews_without_text": int((out["has_text"] == 0).sum()),
        "random_state": RANDOM_STATE,
        "max_per_brand": MAX_PER_BRAND,
        "high_risk_threshold": HIGH_RISK_THRESHOLD,
    }
    print(json.dumps(stats, indent=2))
    print(f"[samples] wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
