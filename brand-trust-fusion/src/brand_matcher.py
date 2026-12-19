# ============================================================
# brand-trust-fusion/src/brand_matcher.py
# Stage 1 - Brand Matching (REES46 catalog brands <-> Amazon metadata brands)
# Outputs brand_matching.csv with match confidence + verification flags.
# ============================================================

import difflib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402

AMAZON_METADATA_PATH = (
    cfg.WORKSPACE_ROOT
    / "review-authenticity"
    / "data"
    / "raw"
    / "amazon"
    / "amazon_metadata.jsonl"
)

TOKEN_RE = re.compile(r"[^a-z0-9]+")


def normalize_brand(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.lower().strip()
    s = TOKEN_RE.sub(" ", s)
    tokens = [t for t in s.split() if t]
    tokens = [t for t in tokens if t not in cfg.BRAND_IGNORE_TOKENS]
    return " ".join(tokens)


def load_rees46_brands() -> list[str]:
    df = pd.read_csv(cfg.REES46_PRODUCT_CATALOG_PATH)
    brands = (
        df["brand"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
    )
    brands = brands[(brands != "") & (brands != "unknown") & (brands != "nan")]
    return sorted(brands.unique().tolist())


def load_amazon_brands() -> dict[str, str]:
    """Return mapping: amazon_brand_original_lower -> most common store string."""
    if not AMAZON_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Amazon metadata not found at {AMAZON_METADATA_PATH}. "
            "Run the Amazon download first (see PHASE2_DATA_DOWNLOAD / instructions)."
        )

    counts: dict[str, int] = {}
    display: dict[str, str] = {}
    with open(AMAZON_METADATA_PATH, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            store = (rec.get("store") or "").strip()
            if not store:
                continue
            key = store.lower()
            counts[key] = counts.get(key, 0) + 1
            display.setdefault(key, store)
    return {k: display[k] for k in counts}


def match_brands(rees46_brands: list[str], amazon_brands: dict[str, str]) -> pd.DataFrame:
    # Precompute normalized Amazon brands
    amz_norm_to_orig: dict[str, str] = {}
    for orig_lower, orig_display in amazon_brands.items():
        norm = normalize_brand(orig_lower)
        if norm:
            amz_norm_to_orig.setdefault(norm, orig_display)

    amz_norms = list(amz_norm_to_orig.keys())
    # Blocking index by first N characters; restrictive on purpose so fuzzy
    # candidates are plausible suggestions rather than noise.
    prefix_len = cfg.BRAND_FUZZY_MIN_PREFIX_CHARS
    by_prefix: dict[str, list[str]] = {}
    for norm in amz_norms:
        by_prefix.setdefault(norm[:prefix_len], []).append(norm)

    rows = []
    for rb in rees46_brands:
        r_norm = normalize_brand(rb)
        if not r_norm:
            continue

        # 1. Exact normalized match (auto-accepted)
        if r_norm in amz_norm_to_orig:
            rows.append(
                {
                    "rees46_brand": rb,
                    "amazon_brand": amz_norm_to_orig[r_norm],
                    "match_method": "exact",
                    "match_confidence": cfg.BRAND_EXACT_CONFIDENCE,
                    "verified_manual": False,
                    "rees46_normalized": r_norm,
                    "amazon_normalized": r_norm,
                }
            )
            continue

        # 2. Conservative fuzzy suggestions for manual review only
        candidates = by_prefix.get(r_norm[:prefix_len], [])
        best_norm = None
        best_score = 0.0
        for cand in candidates:
            if abs(len(cand) - len(r_norm)) > cfg.BRAND_FUZZY_MAX_LENGTH_DIFF:
                continue
            score = difflib.SequenceMatcher(None, r_norm, cand).ratio()
            if score > best_score:
                best_score = score
                best_norm = cand

        if best_norm is not None and best_score >= cfg.BRAND_FUZZY_SUGGESTION_THRESHOLD:
            rows.append(
                {
                    "rees46_brand": rb,
                    "amazon_brand": amz_norm_to_orig[best_norm],
                    "match_method": "fuzzy_suggested",
                    "match_confidence": round(best_score, 4),
                    "verified_manual": False,
                    "rees46_normalized": r_norm,
                    "amazon_normalized": best_norm,
                }
            )
        else:
            rows.append(
                {
                    "rees46_brand": rb,
                    "amazon_brand": "",
                    "match_method": "unmatched",
                    "match_confidence": round(best_score, 4) if best_norm else 0.0,
                    "verified_manual": False,
                    "rees46_normalized": r_norm,
                    "amazon_normalized": best_norm or "",
                }
            )

    return pd.DataFrame(rows)


def _coverage_metrics(result: pd.DataFrame) -> dict:
    """Measure how much of the Phase I catalog (products/events) is covered."""
    catalog = pd.read_csv(cfg.REES46_PRODUCT_CATALOG_PATH)
    catalog["brand_l"] = catalog["brand"].astype(str).str.strip().str.lower()
    auto = set(result.loc[result["match_method"] == "exact", "rees46_brand"])
    verified = set(result.loc[result["verified_manual"] == True, "rees46_brand"])  # noqa: E712
    accepted = auto | verified
    matched_products = catalog["brand_l"].isin(accepted)
    total_events = float(catalog["total_events"].sum()) if "total_events" in catalog else 0.0
    matched_events = (
        float(catalog.loc[matched_products, "total_events"].sum())
        if "total_events" in catalog
        else 0.0
    )
    return {
        "rees46_products_total": int(len(catalog)),
        "rees46_products_brand_matched": int(matched_products.sum()),
        "rees46_products_brand_matched_pct": round(
            matched_products.mean() * 100.0, 2
        ) if len(catalog) else 0.0,
        "rees46_events_total": int(total_events),
        "rees46_events_brand_matched": int(matched_events),
        "rees46_events_brand_matched_pct": round(
            (matched_events / total_events) * 100.0, 2
        ) if total_events else 0.0,
    }


def main() -> None:
    cfg.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    rees_brands = load_rees46_brands()
    amazon_brands = load_amazon_brands()
    result = match_brands(rees_brands, amazon_brands)

    # Keep only useful columns in final exported schema
    export_cols = [
        "rees46_brand",
        "amazon_brand",
        "match_method",
        "match_confidence",
        "verified_manual",
    ]
    result[export_cols].to_csv(cfg.BRAND_MATCHING_PATH, index=False)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rees46_brands_total": int(len(result)),
        "amazon_brands_total": int(len(amazon_brands)),
        "exact_auto_accepted": int((result["match_method"] == "exact").sum()),
        "fuzzy_suggested_for_manual_review": int(
            (result["match_method"] == "fuzzy_suggested").sum()
        ),
        "manually_verified": int(result["verified_manual"].sum()),
        "unmatched": int((result["match_method"] == "unmatched").sum()),
        **_coverage_metrics(result),
    }
    summary_path = cfg.REPORTS_DIR / "brand_matching_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote {cfg.BRAND_MATCHING_PATH} ({len(result)} brands)")
    print(f"Wrote {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
