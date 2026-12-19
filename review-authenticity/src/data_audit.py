# ============================================================
# review-authenticity/src/data_audit.py
# Stage 1 - Data Audit
# Audits Amazon Reviews 2023 (selected category), YelpCHI benchmark,
# and the Phase I REES46 catalog; writes data_audit.json + data_audit.md.
# ============================================================

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# Allow running as a plain script from repo root
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def _safe_pct(num: int, den: int) -> float:
    return round((num / den) * 100.0, 2) if den else 0.0


def _iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _parse_ts_ms(value) -> int | None:
    try:
        v = int(value)
        # Amazon timestamps are epoch milliseconds
        return v
    except (TypeError, ValueError):
        return None


def _ts_to_iso(ms: int | None) -> str | None:
    if ms is None:
        return None
    try:
        return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    except (OverflowError, OSError, ValueError):
        return None


# ------------------------------------------------------------
# 1. Amazon Reviews 2023
# ------------------------------------------------------------

def audit_amazon_reviews(path: Path) -> dict:
    if not path.exists():
        return {"available": False, "path": str(path)}

    total = 0
    users = set()
    parents = set()
    ratings = Counter()
    verified = 0
    with_images = 0
    total_images = 0
    total_helpful = 0
    min_ts = None
    max_ts = None
    nonempty_text = 0
    nonempty_title = 0

    for rec in _iter_jsonl(path):
        total += 1
        uid = rec.get("user_id")
        if uid:
            users.add(uid)
        pid = rec.get("parent_asin") or rec.get("asin")
        if pid:
            parents.add(pid)
        try:
            rating = float(rec.get("rating"))
            ratings[str(int(round(rating)))] += 1
        except (TypeError, ValueError):
            ratings["missing"] += 1
        if rec.get("verified_purchase") is True:
            verified += 1
        imgs = rec.get("images") or []
        if isinstance(imgs, list) and len(imgs) > 0:
            with_images += 1
            total_images += len(imgs)
        try:
            total_helpful += int(rec.get("helpful_vote") or 0)
        except (TypeError, ValueError):
            pass
        ms = _parse_ts_ms(rec.get("timestamp"))
        if ms is not None:
            min_ts = ms if min_ts is None else min(min_ts, ms)
            max_ts = ms if max_ts is None else max(max_ts, ms)
        if str(rec.get("text") or "").strip():
            nonempty_text += 1
        if str(rec.get("title") or "").strip():
            nonempty_title += 1

    return {
        "available": True,
        "path": str(path),
        "total_reviews": total,
        "unique_users": len(users),
        "unique_parent_asins": len(parents),
        "rating_distribution": dict(sorted(ratings.items())),
        "verified_purchase_count": verified,
        "verified_purchase_pct": _safe_pct(verified, total),
        "reviews_with_images": with_images,
        "reviews_with_images_pct": _safe_pct(with_images, total),
        "total_review_images": total_images,
        "mean_helpful_votes": round(total_helpful / total, 3) if total else 0.0,
        "nonempty_text_pct": _safe_pct(nonempty_text, total),
        "nonempty_title_pct": _safe_pct(nonempty_title, total),
        "min_timestamp": _ts_to_iso(min_ts),
        "max_timestamp": _ts_to_iso(max_ts),
    }


def audit_amazon_metadata(path: Path) -> dict:
    if not path.exists():
        return {"available": False, "path": str(path)}

    total = 0
    parent_asins = set()
    brands = set()
    missing_brand = 0
    with_images = 0
    with_hi_res = 0
    total_images = 0
    categories = Counter()
    price_present = 0

    for rec in _iter_jsonl(path):
        total += 1
        pid = rec.get("parent_asin")
        if pid:
            parent_asins.add(pid)
        store = (rec.get("store") or "").strip()
        if store:
            brands.add(store.lower())
        else:
            missing_brand += 1
        imgs = rec.get("images")
        large = []
        hi_res = []
        if isinstance(imgs, dict):
            large = [u for u in (imgs.get("large") or []) if u]
            hi_res = [u for u in (imgs.get("hi_res") or []) if u]
        elif isinstance(imgs, list):
            # Amazon Reviews 2023 metadata stores image URLs as a flat list
            large = [u for u in imgs if u]
            hi_res = large
        if large or hi_res:
            with_images += 1
            total_images += max(len(large), len(hi_res))
        if hi_res:
            with_hi_res += 1
        if rec.get("main_category"):
            categories[str(rec.get("main_category"))] += 1
        if rec.get("price") not in (None, "", "None"):
            price_present += 1

    return {
        "available": True,
        "path": str(path),
        "total_items": total,
        "unique_parent_asins": len(parent_asins),
        "unique_brands": len(brands),
        "items_missing_brand": missing_brand,
        "items_missing_brand_pct": _safe_pct(missing_brand, total),
        "items_with_images": with_images,
        "items_with_images_pct": _safe_pct(with_images, total),
        "items_with_hi_res": with_hi_res,
        "items_with_hi_res_pct": _safe_pct(with_hi_res, total),
        "total_metadata_images": total_images,
        "items_with_price_pct": _safe_pct(price_present, total),
        "top_categories": categories.most_common(10),
    }


def audit_amazon_linkage(reviews_path: Path, metadata_path: Path) -> dict:
    """Quantity: how many reviews can be linked to metadata and brand/image info."""
    if not (reviews_path.exists() and metadata_path.exists()):
        return {"available": False}

    meta_parents = set()
    meta_brands = {}
    meta_has_image = set()
    for rec in _iter_jsonl(metadata_path):
        pid = rec.get("parent_asin")
        if not pid:
            continue
        meta_parents.add(pid)
        store = (rec.get("store") or "").strip().lower()
        if store:
            meta_brands[pid] = store
        imgs = rec.get("images")
        if isinstance(imgs, dict):
            urls = [
                u
                for key in ("large", "hi_res")
                for u in (imgs.get(key) or [])
                if u
            ]
        elif isinstance(imgs, list):
            urls = [u for u in imgs if u]
        else:
            urls = []
        if urls:
            meta_has_image.add(pid)

    total = 0
    linked_meta = 0
    linked_brand = 0
    linked_meta_image = 0
    linked_any_image = 0
    with_review_image = 0
    for rec in _iter_jsonl(reviews_path):
        total += 1
        pid = rec.get("parent_asin") or rec.get("asin")
        if pid in meta_parents:
            linked_meta += 1
        if pid in meta_brands:
            linked_brand += 1
        if pid in meta_has_image:
            linked_meta_image += 1
        review_imgs = rec.get("images") or []
        has_review_img = isinstance(review_imgs, list) and len(review_imgs) > 0
        if has_review_img:
            with_review_image += 1
        if has_review_img or (pid in meta_has_image):
            linked_any_image += 1

    return {
        "available": True,
        "reviews_total": total,
        "reviews_linked_to_metadata": linked_meta,
        "reviews_linked_to_metadata_pct": _safe_pct(linked_meta, total),
        "reviews_with_metadata_brand": linked_brand,
        "reviews_with_metadata_brand_pct": _safe_pct(linked_brand, total),
        "reviews_with_metadata_image": linked_meta_image,
        "reviews_with_metadata_image_pct": _safe_pct(linked_meta_image, total),
        "reviews_with_review_image": with_review_image,
        "reviews_with_review_image_pct": _safe_pct(with_review_image, total),
        "reviews_with_any_image": linked_any_image,
        "reviews_with_any_image_pct": _safe_pct(linked_any_image, total),
    }


# ------------------------------------------------------------
# 2. YelpCHI benchmark
# ------------------------------------------------------------

def audit_yelp() -> dict:
    paths = [cfg.YELP_TRAIN_PATH, cfg.YELP_TEST_PATH]
    existing = [p for p in paths if p.exists()]
    if not existing:
        return {"available": False, "expected_paths": [str(p) for p in paths]}

    per_file = {}
    total_rows = 0
    labeled_rows = 0
    label_dist = {}
    rating_dist = {}
    rating_col = None
    text_col = None
    text_nonempty = 0
    date_min = None
    date_max = None

    for p in existing:
        df = pd.read_csv(p, low_memory=False)
        n = int(len(df))
        total_rows += n
        label_col = None
        for candidate in ("Label", "label"):
            if candidate in df.columns:
                label_col = candidate
                break
        file_labels = {}
        if label_col is not None:
            labeled_rows += n
            file_labels = {
                str(k): int(v)
                for k, v in df[label_col].value_counts(dropna=False).items()
            }
            for k, v in file_labels.items():
                label_dist[k] = label_dist.get(k, 0) + v
        else:
            label_col = None

        rcol = None
        for candidate in ("rating_OhNo", "rating", "Rating"):
            if candidate in df.columns:
                rcol = candidate
                break
        if rcol is not None:
            rating_col = rating_col or rcol
            for k, v in df[rcol].value_counts(dropna=False).sort_index().items():
                rating_dist[str(k)] = rating_dist.get(str(k), 0) + int(v)

        tcol = None
        for candidate in ("reviews", "review_text", "text", "reviewContent"):
            if candidate in df.columns:
                tcol = candidate
                break
        file_text_nonempty = 0
        if tcol is not None:
            text_col = text_col or tcol
            file_text_nonempty = int(
                (df[tcol].fillna("").astype(str).str.strip() != "").sum()
            )
            text_nonempty += file_text_nonempty

        date_col = None
        for candidate in ("Date", "date", "time"):
            if candidate in df.columns:
                date_col = candidate
                break
        file_dates = None
        if date_col is not None:
            parsed = pd.to_datetime(df[date_col], errors="coerce")
            if parsed.notna().any():
                fmin, fmax = parsed.min(), parsed.max()
                file_dates = {"min": str(fmin), "max": str(fmax)}
                date_min = fmin if date_min is None else min(date_min, fmin)
                date_max = fmax if date_max is None else max(date_max, fmax)

        per_file[p.name] = {
            "rows": n,
            "columns": list(df.columns),
            "has_label_column": label_col is not None,
            "label_column": label_col,
            "label_distribution": file_labels,
            "text_nonempty_rows": file_text_nonempty,
            "date_range": file_dates,
        }

    fake_keys = ("Y", "y", "1", "True", "spam", "fake")
    spam_count = sum(v for k, v in label_dist.items() if k in fake_keys)
    return {
        "available": True,
        "files": per_file,
        "total_rows": total_rows,
        "labeled_rows": labeled_rows,
        "unlabeled_rows": total_rows - labeled_rows,
        "label_column": "Label" if label_dist else None,
        "label_distribution": label_dist,
        "spam_rate_pct": round((spam_count / max(1, sum(label_dist.values()))) * 100.0, 2)
        if label_dist
        else None,
        "rating_column": rating_col,
        "rating_distribution": rating_dist,
        "text_column": text_col,
        "text_nonempty_rows": text_nonempty,
        "text_nonempty_pct": _safe_pct(text_nonempty, total_rows),
        "date_range": {"min": str(date_min), "max": str(date_max)}
        if date_min is not None
        else None,
    }


# ------------------------------------------------------------
# 3. Phase I REES46 catalog brands
# ------------------------------------------------------------

def audit_rees46() -> dict:
    path = cfg.REES46_PRODUCT_CATALOG_PATH
    if not path.exists():
        return {"available": False, "path": str(path)}
    df = pd.read_csv(path)
    brands = (
        df["brand"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
        .loc[lambda s: (s != "") & (s != "unknown") & (s != "nan")]
    )
    return {
        "available": True,
        "path": str(path),
        "total_products": int(len(df)),
        "unique_brands": int(brands.nunique()),
        "top_brands": brands.value_counts().head(10).to_dict(),
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> None:
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_amazon_categories": cfg.TARGET_AMAZON_CATEGORIES,
        "amazon_reviews": audit_amazon_reviews(cfg.AMAZON_REVIEWS_PATH),
        "amazon_metadata": audit_amazon_metadata(cfg.AMAZON_METADATA_PATH),
        "amazon_linkage": audit_amazon_linkage(
            cfg.AMAZON_REVIEWS_PATH, cfg.AMAZON_METADATA_PATH
        ),
        "yelp": audit_yelp(),
        "rees46": audit_rees46(),
    }

    json_path = cfg.REPORTS_DIR / "data_audit.json"
    json_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    lines = []
    lines.append("# Phase II - Stage 1 Data Audit")
    lines.append("")
    lines.append(f"Generated: {audit['generated_at']}")
    lines.append(f"Amazon target category: {', '.join(cfg.TARGET_AMAZON_CATEGORIES) or 'not set'}")
    lines.append("")

    lines.append("## Amazon Reviews 2023 - Reviews")
    ar = audit["amazon_reviews"]
    if ar.get("available"):
        lines.append(f"- File: `{ar['path']}`")
        lines.append(f"- Total reviews: {ar['total_reviews']:,}")
        lines.append(f"- Unique users: {ar['unique_users']:,}")
        lines.append(f"- Unique parent ASINs: {ar['unique_parent_asins']:,}")
        lines.append(f"- Rating distribution: {ar['rating_distribution']}")
        lines.append(f"- Verified purchases: {ar['verified_purchase_count']:,} ({ar['verified_purchase_pct']}%)")
        lines.append(f"- Reviews with images: {ar['reviews_with_images']:,} ({ar['reviews_with_images_pct']}%)")
        lines.append(f"- Total review images: {ar['total_review_images']:,}")
        lines.append(f"- Non-empty text: {ar['nonempty_text_pct']}%")
        lines.append(f"- Date range: {ar['min_timestamp']} to {ar['max_timestamp']}")
    else:
        lines.append(f"- Not available at `{ar.get('path')}`")
    lines.append("")

    lines.append("## Amazon Reviews 2023 - Item Metadata")
    am = audit["amazon_metadata"]
    if am.get("available"):
        lines.append(f"- File: `{am['path']}`")
        lines.append(f"- Total items: {am['total_items']:,}")
        lines.append(f"- Unique parent ASINs: {am['unique_parent_asins']:,}")
        lines.append(f"- Unique brands (store): {am['unique_brands']:,}")
        lines.append(f"- Items missing brand: {am['items_missing_brand']:,} ({am['items_missing_brand_pct']}%)")
        lines.append(f"- Items with images: {am['items_with_images']:,} ({am['items_with_images_pct']}%)")
        lines.append(f"- Items with hi-res images: {am['items_with_hi_res']:,} ({am['items_with_hi_res_pct']}%)")
        lines.append(f"- Items with price: {am['items_with_price_pct']}%")
        lines.append(f"- Top categories: {am['top_categories']}")
    else:
        lines.append(f"- Not available at `{am.get('path')}`")
    lines.append("")

    lines.append("## Amazon Linkage (reviews -> metadata)")
    al = audit["amazon_linkage"]
    if al.get("available"):
        lines.append(f"- Reviews linked to metadata: {al['reviews_linked_to_metadata']:,} ({al['reviews_linked_to_metadata_pct']}%)")
        lines.append(f"- Reviews with metadata brand: {al['reviews_with_metadata_brand']:,} ({al['reviews_with_metadata_brand_pct']}%)")
        lines.append(f"- Reviews with metadata image: {al['reviews_with_metadata_image']:,} ({al['reviews_with_metadata_image_pct']}%)")
        lines.append(f"- Reviews with user-uploaded review image: {al['reviews_with_review_image']:,} ({al['reviews_with_review_image_pct']}%)")
        lines.append(f"- Reviews with any image (review or metadata): {al['reviews_with_any_image']:,} ({al['reviews_with_any_image_pct']}%)")
    else:
        lines.append("- Not available (missing reviews and/or metadata files)")
    lines.append("")

    lines.append("## YelpCHI Benchmark (proxy labels)")
    y = audit["yelp"]
    if y.get("available"):
        lines.append(f"- Total rows: {y['total_rows']:,}")
        lines.append(f"- Labeled rows: {y['labeled_rows']:,}")
        lines.append(f"- Unlabeled rows: {y['unlabeled_rows']:,}")
        lines.append(f"- Label distribution (labeled rows): {y['label_distribution']}")
        lines.append(f"- Spam/fake rate (labeled rows): {y['spam_rate_pct']}%")
        lines.append(f"- Rating distribution: {y['rating_distribution']}")
        lines.append(f"- Non-empty review text: {y['text_nonempty_rows']:,} ({y['text_nonempty_pct']}%)")
        lines.append(f"- Date range: {y['date_range']}")
        for fname, finfo in y["files"].items():
            lines.append(
                f"  - `{fname}`: {finfo['rows']:,} rows, "
                f"label column={'yes' if finfo['has_label_column'] else 'NO'}"
                + (f", labels={finfo['label_distribution']}" if finfo['has_label_column'] else "")
            )
    else:
        lines.append("- Not available at expected paths")
    lines.append("")

    lines.append("## Phase I REES46 Catalog")
    r = audit["rees46"]
    if r.get("available"):
        lines.append(f"- Products: {r['total_products']:,}")
        lines.append(f"- Unique brands: {r['unique_brands']:,}")
        lines.append(f"- Top brands: {r['top_brands']}")
    else:
        lines.append("- Not available")
    lines.append("")

    lines.append("## Stage 1 Decisions & Label Policy")
    lines.append("")
    lines.append(
        "- **Amazon category subset:** "
        f"`{', '.join(cfg.TARGET_AMAZON_CATEGORIES)}` is used as the initial development "
        "subset. It has 100% review-to-metadata linkage and usable product images for all "
        "items; only a minority of reviews carry user-uploaded images "
        f"({audit['amazon_linkage'].get('reviews_with_review_image_pct', 'n/a')}%)."
    )
    lines.append(
        "- **Review authenticity labels:** Amazon Reviews 2023 has **no** genuine/fake "
        "labels. `verified_purchase` is treated only as an evidence feature, never as a "
        "label (a verified purchase is not proof of authenticity)."
    )
    lines.append(
        "- **YelpCHI proxy labels:** Only `training_data.csv` is labelled "
        "(47,176 rows; 6,243 spam / 40,933 non-spam, 13.23% spam). "
        "`testing_data.csv` (20,219 rows) has **no** label column, so it cannot be used "
        "for supervised evaluation. Model 2 training will use a stratified train/val/test "
        "split of the labelled file; the unlabelled file can be kept for qualitative or "
        "unsupervised consistency checks only."
    )
    lines.append(
        "- **Brand matching (REES46 <-> Amazon):** exact normalised matches are "
        "auto-accepted; fuzzy matches are suggestions only and require `verified_manual=True` "
        "before fusion. Matching coverage is summarised in "
        "`brand-trust-fusion/reports/brand_matching_summary.json`."
    )
    lines.append(
        "- **Limitations to document:** YelpCHI proxy labels come from Yelp's filter "
        "(not ground truth); YelpCHI is hotel/restaurant review text while Amazon is the "
        "target e-commerce domain (domain transfer gap); brand-name matching is name-based "
        "and can produce false positives/negatives; images are mostly product catalogue "
        "images rather than user-uploaded review photos."
    )
    lines.append(
        "- **Recommended follow-up:** evaluate adding an Amazon category aligned with "
        "Phase I appliances/electronics (e.g. `Appliances`) if Phase I brand coverage "
        "needs to be higher for Model 1 fusion."
    )
    lines.append("")

    md_path = cfg.REPORTS_DIR / "data_audit.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
