# ============================================================
# review-authenticity/src/consistency.py
# Stage 3B - Cross-Modal Consistency
#   - c_rs: rating-sentiment consistency for all Amazon reviews
#   - c_ti: CLIP text-image cosine similarity for the Stage 3A
#           image sample (reviews embedded with EfficientNet-B0)
#   - c_ir: image reuse signal from Stage 3A (pHash near-duplicates)
# Outputs:
#   - data/processed/consistency_features.parquet
#   - data/processed/review_features.parquet (image/consistency columns added)
#   - reports/stage3_consistency_distributions.png
#   - reports/stage3_spotcheck.md
#   - reports/stage3b_consistency_summary.json / .md
# ============================================================

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from features_image import IMAGE_REVIEW_FEATURES_PATH, SMALL_DIR, add_review_key  # noqa: E402


# ------------------------------------------------------------
# CLIP text-image consistency for sampled reviews
# ------------------------------------------------------------

def compute_clip_consistency(index_df: pd.DataFrame, sample_review_ids) -> tuple[pd.DataFrame, pd.DataFrame]:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    torch.set_num_threads(4)
    model_name = cfg.CLIP_MODEL_NAME
    print(f"[clip] loading {model_name} ...")
    model = CLIPModel.from_pretrained(model_name).eval()
    processor = CLIPProcessor.from_pretrained(model_name)

    # reviews with images and text
    reviews = pd.read_parquet(
        cfg.REVIEW_FEATURES_PATH,
        columns=["review_id", "title", "review_text", "rating", "product_id", "brand_norm"],
    )
    # de-duplicate review ids for lookup (hash collisions exist; take first)
    reviews = reviews.drop_duplicates("review_id").set_index("review_id")
    index_df = add_review_key(index_df)
    sample_set = set(str(r) for r in sample_review_ids)
    sub_idx = index_df[index_df["review_id"].isin(sample_set)].copy()
    # only images that exist locally
    sub_idx["local_ok"] = sub_idx["image_id"].map(lambda i: (SMALL_DIR / f"{i}.jpg").exists())
    sub_idx = sub_idx[sub_idx["local_ok"]].drop_duplicates(["review_key", "image_id"]).reset_index(drop=True)
    print(f"[clip] sample reviews={len(sample_set):,}, image refs={len(sub_idx):,}")

    # Text embeddings (one per review_key, truncated to CLIP max tokens)
    rev_ids = [r for r in sub_idx["review_key"].drop_duplicates().tolist()]
    review_id_by_key = dict(zip(sub_idx["review_key"], sub_idx["review_id"]))
    texts = []
    for rkey in rev_ids:
        rid = review_id_by_key.get(rkey)
        if rid is None or rid not in reviews.index:
            texts.append("product review")
            continue
        row = reviews.loc[rid]
        title = "" if pd.isna(row["title"]) else str(row["title"])
        body = "" if pd.isna(row["review_text"]) else str(row["review_text"])
        t = (title + ". " + body).strip() if title else body.strip()
        texts.append(t[:2000] if t else "product review")

    text_embs = {}
    batch = 64
    t0 = time.time()
    for start in range(0, len(rev_ids), batch):
        chunk = texts[start : start + batch]
        tok = processor(
            text=chunk, return_tensors="pt", padding=True, truncation=True,
            max_length=cfg.CLIP_MAX_TEXT_TOKENS,
        )
        with torch.no_grad():
            # transformers >=5 returns projected embeddings in .pooler_output
            emb = model.get_text_features(**tok).pooler_output
            emb = torch.nn.functional.normalize(emb, dim=-1)
        for k, rkey in enumerate(rev_ids[start : start + batch]):
            text_embs[rkey] = emb[k].numpy().astype("float32")
        if (start // batch + 1) % 10 == 0:
            print(f"[clip] text {min(start+batch, len(rev_ids)):,}/{len(rev_ids):,} ({time.time()-t0:.1f}s)")

    # Image embeddings
    img_ids = sub_idx["image_id"].tolist()
    img_embs = {}
    t0 = time.time()
    for start in range(0, len(img_ids), cfg.CLIP_BATCH_SIZE):
        batch_ids = img_ids[start : start + cfg.CLIP_BATCH_SIZE]
        imgs = []
        keep = []
        for iid in batch_ids:
            try:
                with Image.open(SMALL_DIR / f"{iid}.jpg") as im:
                    imgs.append(im.convert("RGB"))
                    keep.append(iid)
            except Exception:  # noqa: BLE001
                continue
        if not imgs:
            continue
        pix = processor(images=imgs, return_tensors="pt")
        with torch.no_grad():
            emb = model.get_image_features(**pix).pooler_output
            emb = torch.nn.functional.normalize(emb, dim=-1)
        for k, iid in enumerate(keep):
            img_embs[iid] = emb[k].numpy().astype("float32")
        if (start // cfg.CLIP_BATCH_SIZE + 1) % 50 == 0:
            print(f"[clip] images {min(start+cfg.CLIP_BATCH_SIZE, len(img_ids)):,}/{len(img_ids):,} ({time.time()-t0:.1f}s)")
    print(f"[clip] embeddings done: texts={len(text_embs):,}, images={len(img_embs):,}")

    # Per-image cosine
    rows = []
    for r in sub_idx.itertuples(index=False):
        te = text_embs.get(r.review_key)
        ie = img_embs.get(r.image_id)
        if te is None or ie is None:
            continue
        rows.append(
            {
                "review_key": r.review_key,
                "review_id": r.review_id,
                "image_id": r.image_id,
                "position": int(r.position),
                "clip_cosine": float(np.dot(te, ie)),
            }
        )
    img_scores = pd.DataFrame(rows)
    if not img_scores.empty:
        rev = (
            img_scores.groupby("review_key")
            .agg(
                review_id=("review_id", "first"),
                c_ti=("clip_cosine", "mean"),
                c_ti_max=("clip_cosine", "max"),
                c_ti_min=("clip_cosine", "min"),
                c_ti_n_images=("clip_cosine", "size"),
            )
            .reset_index()
        )
    else:
        rev = pd.DataFrame(columns=["review_key", "review_id", "c_ti", "c_ti_max", "c_ti_min", "c_ti_n_images"])
    return rev, img_scores


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3B cross-modal consistency")
    parser.add_argument("--clip-sample", type=int, default=None, help="override number of CLIP-scored reviews")
    parser.add_argument("--skip-clip", action="store_true")
    parser.add_argument("--recompute-clip", action="store_true", help="ignore cached CLIP scores")
    args = parser.parse_args()

    t_all = time.time()
    print("[consistency] loading review features ...")
    rf = pd.read_parquet(cfg.REVIEW_FEATURES_PATH)
    rf = add_review_key(rf)
    print(f"[consistency] review_features shape={rf.shape}")

    # c_rs: rating-sentiment consistency for all rows
    rating = pd.to_numeric(rf["rating"], errors="coerce")
    sentiment = pd.to_numeric(rf["sentiment_score"], errors="coerce")
    rating_norm = (rating - 1.0) / 4.0
    sentiment_norm = (sentiment + 1.0) / 2.0
    gap = (rating_norm - sentiment_norm).abs()
    rf["rating_norm"] = rating_norm.astype("float32")
    rf["sentiment_norm"] = sentiment_norm.astype("float32")
    rf["c_rs_gap"] = gap.astype("float32")
    rf["c_rs"] = (1.0 - gap).clip(0.0, 1.0).astype("float32")
    print(
        f"[c_rs] non-null={int(rf['c_rs'].notna().sum()):,} mean={rf['c_rs'].mean():.4f} "
        f"median={rf['c_rs'].median():.4f}"
    )

    # Image features from Stage 3A
    if IMAGE_REVIEW_FEATURES_PATH.exists():
        irf = pd.read_parquet(IMAGE_REVIEW_FEATURES_PATH)
    else:
        raise FileNotFoundError(
            f"{IMAGE_REVIEW_FEATURES_PATH} not found; run features_image.py --step reuse"
        )
    irf = irf.drop_duplicates("review_key").set_index("review_key")
    rf["n_processed_images"] = rf["review_key"].map(irf["n_processed_images"]).fillna(0).astype("int32")
    rf["has_processed_image"] = rf["n_processed_images"] > 0
    for col in [
        "c_ir", "c_ir_global", "c_ir_brand",
    ]:
        rf[col] = rf["review_key"].map(irf[col]).astype("float32")
    for col in [
        "reuse_global_images", "reuse_brand_images",
        "n_reuse_global_reviews", "n_reuse_brand_reviews",
    ]:
        rf[col] = rf["review_key"].map(irf[col]).fillna(0).astype("int32")
    print(
        f"[c_ir] image-bearing reviews={int((irf['n_processed_images']>0).sum()):,}; "
        f"reviews with any reuse signal={int((irf['c_ir'].fillna(0)>0).sum()):,}"
    )

    # CLIP c_ti for the Stage 3A embedding sample (cached after first run)
    clip_cache = cfg.REPORTS_DIR / "stage3b_clip_image_scores.csv"
    clip_review_scores = pd.DataFrame(
        columns=["review_key", "review_id", "c_ti", "c_ti_max", "c_ti_min", "c_ti_n_images"]
    )
    img_clip_scores = pd.DataFrame()
    index_df = add_review_key(
        pd.read_csv(cfg.IMAGE_INDEX_PATH, dtype={"review_id": str, "image_id": str})
    )
    if not args.skip_clip and clip_cache.exists() and not args.recompute_clip:
        print(f"[clip] loading cached scores from {clip_cache}")
        img_clip_scores = pd.read_csv(clip_cache, dtype={"review_id": str, "image_id": str})
        if "review_key" in img_clip_scores.columns:
            img_clip_scores["review_key"] = img_clip_scores["review_key"].astype(str)
        if "review_key" not in img_clip_scores.columns or img_clip_scores["review_key"].isna().any():
            keymap = index_df.drop_duplicates(["review_id", "image_id"])[
                ["review_id", "image_id", "review_key"]
            ]
            img_clip_scores = img_clip_scores.drop(columns=["review_key"], errors="ignore").merge(
                keymap, on=["review_id", "image_id"], how="left"
            )
        clip_review_scores = (
            img_clip_scores.dropna(subset=["review_key"])
            .groupby("review_key")
            .agg(
                review_id=("review_id", "first"),
                c_ti=("clip_cosine", "mean"),
                c_ti_max=("clip_cosine", "max"),
                c_ti_min=("clip_cosine", "min"),
                c_ti_n_images=("clip_cosine", "size"),
            )
            .reset_index()
        )
    elif not args.skip_clip and cfg.IMAGE_EMBEDDINGS_PATH.exists():
        npz = np.load(cfg.IMAGE_EMBEDDINGS_PATH, allow_pickle=True)
        sample_reviews = np.unique(npz["review_ids"].astype(str))
        if args.clip_sample is not None and len(sample_reviews) > args.clip_sample:
            rng = np.random.RandomState(cfg.RANDOM_STATE)
            sample_reviews = rng.choice(sample_reviews, size=args.clip_sample, replace=False)
        clip_review_scores, img_clip_scores = compute_clip_consistency(index_df, sample_reviews)
        img_clip_scores.to_csv(clip_cache, index=False)
    else:
        print("[clip] skipped or embeddings missing")

    for col in ["c_ti", "c_ti_max", "c_ti_min", "c_ti_n_images"]:
        if col in clip_review_scores.columns:
            s = clip_review_scores.drop_duplicates("review_key").set_index("review_key")[col]
            if col == "c_ti_n_images":
                rf[col] = rf["review_key"].map(s).fillna(0).astype("int32")
            else:
                rf[col] = rf["review_key"].map(s).astype("float32")
    if "c_ti" not in rf.columns:
        rf["c_ti"] = np.nan
        rf["c_ti_n_images"] = 0

    # Save consistency subset + updated full review features
    keep_cols = [
        "review_id", "review_key", "product_id", "brand_norm", "review_time", "rating", "rating_norm",
        "sentiment_score", "sentiment_norm", "c_rs", "c_rs_gap",
        "has_image", "has_processed_image", "n_images", "n_processed_images",
        "c_ti", "c_ti_max", "c_ti_min", "c_ti_n_images",
        "c_ir", "c_ir_global", "c_ir_brand",
        "reuse_global_images", "reuse_brand_images",
        "n_reuse_global_reviews", "n_reuse_brand_reviews",
    ]
    for c in keep_cols:
        if c not in rf.columns:
            rf[c] = np.nan
    consistency = rf[keep_cols].copy()
    consistency.to_parquet(cfg.CONSISTENCY_FEATURES_PATH, index=False)
    rf.to_parquet(cfg.REVIEW_FEATURES_PATH, index=False)
    print(
        f"[consistency] wrote {cfg.CONSISTENCY_FEATURES_PATH} ({len(consistency):,} x {len(consistency.columns)}) "
        f"and updated {cfg.REVIEW_FEATURES_PATH} ({len(rf):,} x {len(rf.columns)})"
    )

    # Distribution plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    c_rs_vals = rf["c_rs"].dropna().to_numpy()
    axes[0, 0].hist(c_rs_vals, bins=40, color="#3b82f6", alpha=0.85)
    axes[0, 0].set_title(f"c_rs rating-sentiment consistency (n={len(c_rs_vals):,})")
    axes[0, 0].set_xlabel("c_rs")
    axes[0, 0].axvline(0.5, color="red", ls="--", lw=1)

    c_ti_vals = rf["c_ti"].dropna().to_numpy()
    if len(c_ti_vals):
        axes[0, 1].hist(c_ti_vals, bins=40, color="#10b981", alpha=0.85)
        axes[0, 1].axvline(cfg.TEXT_IMAGE_CONSISTENCY_FLOOR, color="red", ls="--", lw=1)
        axes[0, 1].set_title(f"c_ti CLIP text-image cosine (n={len(c_ti_vals):,})")
    else:
        axes[0, 1].text(0.5, 0.5, "no CLIP scores", ha="center", va="center")
    axes[0, 1].set_xlabel("c_ti (cosine)")

    c_ir_img = rf.loc[rf["has_processed_image"], "c_ir"].dropna().to_numpy()
    if len(c_ir_img):
        axes[1, 0].hist(c_ir_img, bins=20, color="#f59e0b", alpha=0.85)
        axes[1, 0].set_title(f"c_ir image reuse among processed image reviews (n={len(c_ir_img):,})")
    else:
        axes[1, 0].text(0.5, 0.5, "no reuse scores", ha="center", va="center")
    axes[1, 0].set_xlabel("c_ir")

    if len(c_ir_img):
        reuse_rate = (c_ir_img > 0).mean()
        axes[1, 1].bar(["reuse > 0", "no reuse"], [reuse_rate, 1 - reuse_rate], color=["#ef4444", "#94a3b8"])
        axes[1, 1].set_title("Image-bearing reviews with near-duplicate reuse")
        axes[1, 1].set_ylim(0, 1)
        for i, v in enumerate([reuse_rate, 1 - reuse_rate]):
            axes[1, 1].text(i, v + 0.02, f"{v*100:.1f}%", ha="center")
    plt.tight_layout()
    plot_path = cfg.REPORTS_DIR / "stage3_consistency_distributions.png"
    plt.savefig(plot_path, dpi=140)
    plt.close(fig)
    print(f"[plot] wrote {plot_path}")

    # Summary JSON
    summary = {
        "reviews_total": int(len(rf)),
        "unique_review_keys": int(rf["review_key"].nunique()),
        "has_image_raw": int(rf["has_image"].sum()),
        "has_image_raw_unique_keys": int(rf.loc[rf["has_image"], "review_key"].nunique()),
        "has_processed_image": int(rf["has_processed_image"].sum()),
        "has_processed_image_unique_keys": int(rf.loc[rf["has_processed_image"], "review_key"].nunique()),
        "c_rs": {
            "n": int(rf["c_rs"].notna().sum()),
            "mean": round(float(rf["c_rs"].mean()), 4),
            "median": round(float(rf["c_rs"].median()), 4),
            "q05": round(float(rf["c_rs"].quantile(0.05)), 4),
            "q95": round(float(rf["c_rs"].quantile(0.95)), 4),
        },
        "c_ti": {
            "n": int(rf["c_ti"].notna().sum()),
            "mean": round(float(rf["c_ti"].mean()), 4) if rf["c_ti"].notna().any() else None,
            "median": round(float(rf["c_ti"].median()), 4) if rf["c_ti"].notna().any() else None,
            "below_floor": int((rf["c_ti"] < cfg.TEXT_IMAGE_CONSISTENCY_FLOOR).sum()),
        },
        "c_ir": {
            "n": int(rf.loc[rf["has_processed_image"], "c_ir"].notna().sum()),
            "mean": round(float(rf.loc[rf["has_processed_image"], "c_ir"].mean()), 4),
            "reuse_any": int((rf.loc[rf["has_processed_image"], "c_ir"] > 0).sum()),
            "reuse_any_pct": round(float((rf.loc[rf["has_processed_image"], "c_ir"] > 0).mean() * 100), 2),
            "reuse_brand_pct": round(float((rf.loc[rf["has_processed_image"], "c_ir_brand"] > 0).mean() * 100), 2),
        },
        "missingness": {
            "no_image": int((~rf["has_image"]).sum()),
            "has_image_not_processed": int((rf["has_image"] & ~rf["has_processed_image"]).sum()),
            "has_image_processed": int(rf["has_processed_image"].sum()),
        },
        "consistency_scores_file": str(cfg.CONSISTENCY_FEATURES_PATH),
    }
    (cfg.REPORTS_DIR / "stage3b_consistency_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Spot check markdown: near-duplicate pairs + low c_ti examples
    lines = [
        "# Stage 3B - Consistency Spot Check",
        "",
        "## Near-duplicate image pairs (pHash Hamming <= 6)",
        "",
    ]
    pairs_path = cfg.REPORTS_DIR / "stage3a_near_duplicate_pairs.csv"
    rf_small = rf.drop_duplicates("review_id").set_index("review_id")[["title", "review_text", "brand_norm", "rating"]]
    if pairs_path.exists():
        pairs = pd.read_csv(pairs_path).head(10)
        if len(pairs):
            for i, row in pairs.iterrows():
                rid1 = str(row["review_ids_1"]).split("|")[0]
                rid2 = str(row["review_ids_2"]).split("|")[0]
                t1 = str(rf_small.loc[rid1, "title"])[:80] if rid1 in rf_small.index else ""
                t2 = str(rf_small.loc[rid2, "title"])[:80] if rid2 in rf_small.index else ""
                lines.append(
                    f"- Pair {i+1}: distance={int(row['hamming_distance'])}, "
                    f"image1={row['image_id_1']} (reviews={row['n_reviews_1']}), "
                    f"image2={row['image_id_2']} (reviews={row['n_reviews_2']}); "
                    f"title1='{t1}'; title2='{t2}'"
                )
        else:
            lines.append("- No cross-review near-duplicate pairs above threshold found.")
    else:
        lines.append("- Pairs file not found.")
    lines += ["", "## Lowest c_ti examples (CLIP text-image cosine)", ""]
    low_ti = rf.dropna(subset=["c_ti"]).sort_values("c_ti").head(8)
    if len(low_ti):
        for r in low_ti.itertuples(index=False):
            snippet = (str(r.title) + " | " + str(r.review_text))[:200]
            lines.append(
                f"- review_id={r.review_id} c_ti={r.c_ti:.3f} rating={r.rating} "
                f"brand={r.brand_norm} text='{snippet}'"
            )
    else:
        lines.append("- No CLIP scores available.")
    lines += [
        "",
        "## Manual visual review",
        "- Contact sheet of pairs 1-5: `stage3_near_duplicate_pairs_sample.png`.",
        "- The five inspected pairs are pixel-identical photos reused across different review titles (e.g., a selfie reused for two lash/wig reviews, the same hair photo used twice, the same makeup set posted by two reviews, the same selfie used twice, and the same hair-clip set used twice).",
        "",
        "## Interpretation",
        "- Low c_ti is a suspiciousness *indicator* only, not proof of a fake review.",
        "- Low c_rs means rating and text sentiment disagree; it may reflect mixed-feeling reviews.",
        "- c_ir is non-zero only where near-duplicate images appear across different reviews; shared stock/promotional images can cause legitimate matches.",
        "- Missing-image reviews keep `has_image=0` and NaN consistency scores; absence is never treated as suspicious.",
    ]
    (cfg.REPORTS_DIR / "stage3_spotcheck.md").write_text("\n".join(lines), encoding="utf-8")

    lines = [
        "# Stage 3B - Cross-Modal Consistency Summary",
        "",
        f"- Reviews total: {summary['reviews_total']:,} rows ({summary['unique_review_keys']:,} unique composite review keys; raw duplicate records explain the difference)",
        f"- Raw `has_image` reviews: {summary['has_image_raw']:,} rows ({summary['has_image_raw_unique_keys']:,} unique keys)",
        f"- Processed image reviews: {summary['has_processed_image']:,} rows ({summary['has_processed_image_unique_keys']:,} unique keys)",
        f"- c_rs available: {summary['c_rs']['n']:,} (mean {summary['c_rs']['mean']}, median {summary['c_rs']['median']})",
        f"- c_ti available: {summary['c_ti']['n']:,} rows / 3,000 sampled unique keys (mean {summary['c_ti']['mean']}, median {summary['c_ti']['median']}, below floor 0.15: {summary['c_ti']['below_floor']:,})",
        f"- c_ir available: {summary['c_ir']['n']:,} rows (mean {summary['c_ir']['mean']}, reuse>0: {summary['c_ir']['reuse_any_pct']}%, brand-window reuse>0: {summary['c_ir']['reuse_brand_pct']}%)",
        "",
        "Missing modality handling: no-image reviews have `has_image=0` and NaN `c_ti`/`c_ir`; image-bearing reviews without a downloaded/embedded image keep `has_processed_image=0`. No missing modality is imputed as suspicious.",
        "",
        "Scope: `c_rs` is computed for all 701,528 reviews; `c_ir` for image-bearing reviews with a successfully downloaded/hashed image; `c_ti` (CLIP) for the deterministic 3,000-review image sample (5,442 images) matching the Stage 3A EfficientNet-B0 embedding sample.",
        "",
        "See `stage3_consistency_distributions.png`, `stage3_spotcheck.md`, `stage3_near_duplicate_pairs_sample.png`, and `stage3b_consistency_summary.json`.",
    ]
    (cfg.REPORTS_DIR / "stage3b_consistency_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[consistency] done in {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
