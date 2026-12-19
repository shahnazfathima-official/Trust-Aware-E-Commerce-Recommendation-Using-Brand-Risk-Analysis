# ============================================================
# brand-trust-fusion/src/aggregate_reviews.py
# Stage 5 - Bridge: Brand-Level Review Evidence Aggregation
#
# Aggregates Stage 4 Model 2 per-review outputs into one row per
# REES46 brand using brand_matching.csv. Only exact matches (and
# manually verified matches, if any) are fused; fuzzy suggestions
# and unmatched brands are kept as zero-evidence rows with explicit
# match_status flags (never silently imputed).
# ============================================================

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402

MODEL2_REVIEW_FEATURES_PATH = (
    cfg.WORKSPACE_ROOT
    / "review-authenticity"
    / "data"
    / "processed"
    / "review_features.parquet"
)

# Frozen contract columns + explicit additive match/evidence flags.
EVIDENCE_COLUMNS = list(cfg.REVIEW_EVIDENCE_COLUMNS)
FLAG_COLUMNS = ["match_method", "match_status", "verified_manual"]
OUTPUT_COLUMNS = EVIDENCE_COLUMNS + FLAG_COLUMNS


def _to_bool_ratio(values: pd.Series) -> float | None:
    """Return mean of booleans parsed from bool/string values; NaN if all missing."""
    if len(values) == 0:
        return None
    s = values.copy()
    if s.dtype == bool:
        arr = s.to_numpy(dtype=float)
    else:
        mapped = (
            s.astype(str)
            .str.strip()
            .str.lower()
            .map({"true": 1.0, "1": 1.0, "yes": 1.0, "false": 0.0, "0": 0.0, "no": 0.0, "": np.nan, "nan": np.nan})
        )
        arr = mapped.to_numpy(dtype=float)
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return None
    return float(finite.mean())


def _burst_score(times: pd.Series, n_reviews: int, window_days: int) -> float | None:
    t = pd.to_datetime(times, errors="coerce").dropna()
    if len(t) < 2 or n_reviews <= 0:
        return None
    t = t.sort_values()
    vals = t.to_numpy(dtype="datetime64[ns]").astype("int64")
    window_ns = int(window_days) * 24 * 3600 * (10**9)
    left = 0
    max_count = 1
    for right in range(len(vals)):
        while vals[right] - vals[left] > window_ns:
            left += 1
        if right - left + 1 > max_count:
            max_count = right - left + 1
    return float(max_count / n_reviews)


def _pairwise_cosine_mean(X) -> float | None:
    """Exact mean off-diagonal cosine similarity for L2-normalised rows.

    mean_{i<j} x_i.x_j = (||sum_i x_i||^2 - sum_i ||x_i||^2) / (n(n-1))
    """
    n = X.shape[0]
    if n < 2:
        return None
    row_norm_sq = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    col_sum = np.asarray(X.sum(axis=0)).ravel()
    total_pair = float(np.dot(col_sum, col_sum) - row_norm_sq.sum())
    mean_sim = total_pair / (n * (n - 1))
    return float(np.clip(mean_sim, 0.0, 1.0))


def _reviewer_concentration(reviewers: pd.Series) -> float | None:
    s = reviewers.dropna().astype(str).str.strip()
    s = s[s != ""]
    if len(s) == 0:
        return None
    counts = s.value_counts()
    return float(counts.iloc[0] / len(s))


def main() -> None:
    t0 = time.time()
    print("[stage5] loading review_scores.csv ...", flush=True)
    scores = pd.read_csv(cfg.MODEL2_REVIEW_SCORES_PATH)
    scores["review_id"] = scores["review_id"].astype(str)
    scores["brand_norm"] = scores["brand_norm"].astype(str).str.strip()
    n_scores = len(scores)
    print(f"[stage5] {n_scores:,} unique reviews; {scores['brand_norm'].nunique():,} Amazon brand strings", flush=True)

    # Reviewer / verified-purchase / text fields are only in review_features.parquet.
    print("[stage5] loading review feature fields (reviewer, verified_purchase, text) ...", flush=True)
    feat_cols = ["review_id", "reviewer_id", "verified_purchase", "review_text", "title"]
    feats = pd.read_parquet(MODEL2_REVIEW_FEATURES_PATH, columns=feat_cols)
    feats["review_id"] = feats["review_id"].astype(str)
    feats = feats.drop_duplicates("review_id").reset_index(drop=True)
    scores = scores.merge(feats, on="review_id", how="left", validate="many_to_one")
    if len(scores) != n_scores:
        raise RuntimeError("Review-feature merge changed row count")

    matching = pd.read_csv(cfg.BRAND_MATCHING_PATH)
    matching["rees46_brand"] = matching["rees46_brand"].astype(str)
    matching["amazon_brand"] = matching["amazon_brand"].fillna("").astype(str)
    matching["verified_manual"] = matching["verified_manual"].fillna(False).astype(bool)
    matching["accepted"] = (matching["match_method"] == "exact") | matching["verified_manual"]

    # Amazon store-name join key: review_scores brand_norm is stripped lowercase store string.
    matching["join_key"] = matching["amazon_brand"].str.lower().str.strip()
    accepted = matching[matching["accepted"] & (matching["join_key"] != "")].copy()
    accepted_keys = set(accepted["join_key"])
    sub = scores[scores["brand_norm"].isin(accepted_keys)].copy()
    sub = sub.merge(
        accepted[["join_key", "rees46_brand"]],
        left_on="brand_norm",
        right_on="join_key",
        how="left",
        validate="many_to_one",
    )
    sub = sub.sort_values(["rees46_brand", "review_id"]).reset_index(drop=True)
    print(
        f"[stage5] accepted matched brands={len(accepted)}; matched reviews={len(sub):,} "
        f"({len(sub)/max(n_scores,1)*100:.2f}% of review scores)",
        flush=True,
    )

    # Global TF-IDF on accepted matched-brand reviews for within-brand text similarity.
    print("[stage5] computing within-brand review text similarity (TF-IDF cosine) ...", flush=True)
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=30000,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        stop_words="english",
    )
    texts = (sub["title"].fillna("").astype(str) + ". " + sub["review_text"].fillna("").astype(str)).to_numpy()
    X_text = tfidf.fit_transform(texts)
    print(f"[stage5] similarity matrix fitted: {X_text.shape[0]:,} rows x {X_text.shape[1]:,} terms", flush=True)

    high_thr = float(cfg.REVIEW_RISK_HIGH_THRESHOLD)
    window_days = int(cfg.REVIEW_BURST_WINDOW_DAYS)

    # Group positions once
    grouped: dict[str, np.ndarray] = {
        brand: idx.to_numpy()
        for brand, idx in sub.groupby("rees46_brand", sort=False).groups.items()
    }

    rows: list[dict] = []
    for _, mrow in matching.iterrows():
        brand = mrow["rees46_brand"]
        method = mrow["match_method"]
        verified = bool(mrow["verified_manual"])
        is_accepted = bool(mrow["accepted"]) and mrow["join_key"] != "" and brand in grouped

        if is_accepted:
            match_status = "matched"
        elif method == "fuzzy_suggested" and not verified:
            match_status = "manual_review_required"
        elif method == "unmatched":
            match_status = "unmatched"
        else:
            match_status = "unmatched"

        base = {
            "brand_norm": brand,
            "amazon_brand": mrow["amazon_brand"] if is_accepted else np.nan,
            "match_confidence": float(mrow["match_confidence"]),
            "match_method": method,
            "match_status": match_status,
            "verified_manual": verified,
        }

        if not is_accepted:
            base.update(
                {
                    "n_reviews": 0,
                    "n_with_image": 0,
                    "review_risk_avg": np.nan,
                    "review_risk_weighted": np.nan,
                    "pct_high_risk_reviews": np.nan,
                    "pos_ratio": np.nan,
                    "neg_ratio": np.nan,
                    "neu_ratio": np.nan,
                    "avg_sentiment": np.nan,
                    "rating_mean": np.nan,
                    "rating_var": np.nan,
                    "pct_1star": np.nan,
                    "pct_5star": np.nan,
                    "review_burst_score": np.nan,
                    "review_similarity_avg": np.nan,
                    "verified_purchase_ratio": np.nan,
                    "reviewer_concentration": np.nan,
                    "evidence_quality_q": 0.0,
                    "data_completeness": 0.0,
                }
            )
            rows.append(base)
            continue

        pos = grouped[brand]
        g = sub.iloc[pos]
        n = len(g)
        risk = pd.to_numeric(g["review_risk"], errors="coerce").to_numpy(dtype=float)
        conf = pd.to_numeric(g["review_confidence"], errors="coerce").to_numpy(dtype=float)
        sent_score = pd.to_numeric(g["sentiment_score"], errors="coerce").to_numpy(dtype=float)
        rating = pd.to_numeric(g["rating"], errors="coerce").to_numpy(dtype=float)
        labels = g["sentiment_label"].astype(str).str.lower()

        valid_risk = np.isfinite(risk)
        risk_avg = float(np.nanmean(risk)) if valid_risk.any() else None
        high_mask = valid_risk & (risk >= high_thr)
        pct_high = float(high_mask.sum() / valid_risk.sum()) if valid_risk.any() else None

        valid_conf = np.isfinite(conf) & np.isfinite(risk) & (conf > 0)
        wsum = float(conf[valid_conf].sum()) if valid_conf.any() else 0.0
        risk_weighted = (
            float(np.sum(conf[valid_conf] * risk[valid_conf]) / wsum) if wsum > 0 else None
        )

        pos_ratio = float((labels == "positive").sum() / n)
        neg_ratio = float((labels == "negative").sum() / n)
        neu_ratio = float((labels == "neutral").sum() / n)
        avg_sent = float(np.nanmean(sent_score)) if np.isfinite(sent_score).any() else None

        valid_rating = np.isfinite(rating)
        rating_mean = float(np.mean(rating[valid_rating])) if valid_rating.any() else None
        rating_var = (
            float(np.var(rating[valid_rating], ddof=1)) if valid_rating.sum() >= 2 else None
        )
        pct_1star = float((rating[valid_rating] == 1).sum() / valid_rating.sum()) if valid_rating.any() else None
        pct_5star = float((rating[valid_rating] == 5).sum() / valid_rating.sum()) if valid_rating.any() else None

        burst = _burst_score(g["review_time"], n, window_days)
        sim_avg = _pairwise_cosine_mean(X_text[pos])
        verified_ratio = _to_bool_ratio(g["verified_purchase"])
        reviewer_conc = _reviewer_concentration(g["reviewer_id"])

        mean_conf = float(np.nanmean(conf)) if np.isfinite(conf).any() else 0.0
        evidence_q = float(np.clip(mean_conf, 0.0, 1.0))

        blocks = [
            n > 0,
            risk_avg is not None and avg_sent is not None and rating_mean is not None,
            all(v is not None for v in (burst, sim_avg, verified_ratio, reviewer_conc)),
            int(g["has_image"].astype(bool).sum()) > 0,
        ]
        data_completeness = float(np.mean([1.0 if b else 0.0 for b in blocks]))

        base.update(
            {
                "n_reviews": int(n),
                "n_with_image": int(g["has_image"].astype(bool).sum()),
                "review_risk_avg": risk_avg,
                "review_risk_weighted": risk_weighted,
                "pct_high_risk_reviews": pct_high,
                "pos_ratio": pos_ratio,
                "neg_ratio": neg_ratio,
                "neu_ratio": neu_ratio,
                "avg_sentiment": avg_sent,
                "rating_mean": rating_mean,
                "rating_var": rating_var,
                "pct_1star": pct_1star,
                "pct_5star": pct_5star,
                "review_burst_score": burst,
                "review_similarity_avg": sim_avg,
                "verified_purchase_ratio": verified_ratio,
                "reviewer_concentration": reviewer_conc,
                "evidence_quality_q": evidence_q,
                "data_completeness": data_completeness,
            }
        )
        rows.append(base)

    out = pd.DataFrame(rows)
    # Round floats for stable CSV output; keep NaN for undefined values.
    float_cols = out.select_dtypes(include=["float64", "float32"]).columns
    out[float_cols] = out[float_cols].round(4)
    out = out[OUTPUT_COLUMNS]
    out.to_csv(cfg.BRAND_REVIEW_EVIDENCE_PATH, index=False)
    print(f"[stage5] wrote {cfg.BRAND_REVIEW_EVIDENCE_PATH} ({len(out):,} rows x {len(out.columns)} cols)", flush=True)

    # ------------------------------------------------------------
    # Validation checks
    # ------------------------------------------------------------
    matched = out[out["match_status"] == "matched"]
    unmatched_like = out[out["match_status"] != "matched"]
    checks = {}
    checks["one_row_per_rees46_brand"] = bool(len(out) == len(matching) == out["brand_norm"].nunique())
    checks["matched_brand_count"] = int(len(matched))
    checks["exact_auto_accepted"] = int((out["match_method"] == "exact").sum())
    checks["manual_verified_matched"] = int(((out["match_method"] != "exact") & (out["match_status"] == "matched")).sum())
    checks["fuzzy_manual_review_flagged"] = int((out["match_status"] == "manual_review_required").sum())
    checks["unmatched_flagged"] = int((out["match_status"] == "unmatched").sum())
    checks["all_matched_have_reviews"] = bool((matched["n_reviews"] > 0).all())
    checks["unmatched_zero_reviews"] = bool((unmatched_like["n_reviews"] == 0).all())
    checks["unmatched_metrics_nan"] = bool(
        unmatched_like[
            [
                "review_risk_avg", "review_risk_weighted", "pct_high_risk_reviews",
                "pos_ratio", "neg_ratio", "neu_ratio", "avg_sentiment",
                "rating_mean", "rating_var", "pct_1star", "pct_5star",
                "review_burst_score", "review_similarity_avg",
                "verified_purchase_ratio", "reviewer_concentration",
            ]
        ].isna().all().all()
    )
    checks["unmatched_quality_zero"] = bool(
        (unmatched_like["evidence_quality_q"] == 0).all() and (unmatched_like["data_completeness"] == 0).all()
    )
    checks["unknown_brand_not_joined"] = bool(~out["brand_norm"].eq("unknown").any())
    checks["matched_reviews_sum"] = int(matched["n_reviews"].sum())
    checks["scores_matched_reviews"] = int(len(sub))
    checks["matched_reviews_complete"] = bool(checks["matched_reviews_sum"] == checks["scores_matched_reviews"])
    checks["duplicate_brand_rows"] = int(out["brand_norm"].duplicated().sum())
    checks["weighted_risk_nan_brands"] = int(matched["review_risk_weighted"].isna().sum())
    checks["similarity_nan_brands"] = int(matched["review_similarity_avg"].isna().sum())
    checks["burst_nan_brands"] = int(matched["review_burst_score"].isna().sum())

    hard_fail = [
        k
        for k in (
            "one_row_per_rees46_brand",
            "all_matched_have_reviews",
            "unmatched_zero_reviews",
            "unmatched_metrics_nan",
            "unmatched_quality_zero",
            "unknown_brand_not_joined",
            "matched_reviews_complete",
        )
        if not checks[k]
    ]
    checks["pass"] = len(hard_fail) == 0
    print(f"[stage5] validation checks: pass={checks['pass']} hard_fail={hard_fail}")

    # Matched vs unmatched distribution comparison
    dist = {}
    for label, frame in [("matched", matched), ("manual_review_required", out[out["match_status"] == "manual_review_required"]), ("unmatched", out[out["match_status"] == "unmatched"])]:
        dist[label] = {
            "n_brands": int(len(frame)),
            "n_reviews_total": int(frame["n_reviews"].sum()) if len(frame) else 0,
            "brands_with_reviews": int((frame["n_reviews"] > 0).sum()) if len(frame) else 0,
            "brands_with_image": int((frame["n_with_image"] > 0).sum()) if len(frame) else 0,
            "mean_reviews_per_brand": round(float(frame["n_reviews"].mean()), 3) if len(frame) else 0.0,
            "evidence_quality_q_mean": round(float(frame["evidence_quality_q"].mean()), 4) if len(frame) else 0.0,
            "data_completeness_mean": round(float(frame["data_completeness"].mean()), 4) if len(frame) else 0.0,
        }
    matched_risk = {
        "review_risk_avg": {
            "mean": round(float(matched["review_risk_avg"].mean()), 4),
            "median": round(float(matched["review_risk_avg"].median()), 4),
            "q10": round(float(matched["review_risk_avg"].quantile(0.10)), 4),
            "q90": round(float(matched["review_risk_avg"].quantile(0.90)), 4),
            "min": round(float(matched["review_risk_avg"].min()), 4),
            "max": round(float(matched["review_risk_avg"].max()), 4),
        },
        "review_risk_weighted": {
            "mean": round(float(matched["review_risk_weighted"].mean()), 4),
            "median": round(float(matched["review_risk_weighted"].median()), 4),
            "q10": round(float(matched["review_risk_weighted"].quantile(0.10)), 4),
            "q90": round(float(matched["review_risk_weighted"].quantile(0.90)), 4),
        },
        "pct_high_risk_reviews": {
            "mean": round(float(matched["pct_high_risk_reviews"].mean()), 4),
            "brands_gt_0": int((matched["pct_high_risk_reviews"] > 0).sum()),
        },
        "n_reviews": {
            "median": float(matched["n_reviews"].median()),
            "min": int(matched["n_reviews"].min()),
            "max": int(matched["n_reviews"].max()),
            "q90": float(matched["n_reviews"].quantile(0.90)),
        },
        "pct_brands_with_image": round(float((matched["n_with_image"] > 0).mean() * 100), 2),
        "pct_brands_with_multiple_reviews": round(float((matched["n_reviews"] >= 2).mean() * 100), 2),
        "pct_brands_reviewer_concentration_ge_0.5_and_ge5_reviews": round(
            float(((matched["reviewer_concentration"] >= 0.5) & (matched["n_reviews"] >= cfg.REVIEWER_CONCENTRATION_MIN_REVIEWS)).mean() * 100), 2
        ),
    }
    extremes = matched.sort_values("review_risk_weighted", ascending=False)
    top5 = extremes.head(5)[["brand_norm", "amazon_brand", "n_reviews", "review_risk_weighted", "evidence_quality_q"]].to_dict("records")
    bottom5 = extremes.tail(5)[["brand_norm", "amazon_brand", "n_reviews", "review_risk_weighted", "evidence_quality_q"]].to_dict("records")

    summary = {
        "output_path": str(cfg.BRAND_REVIEW_EVIDENCE_PATH),
        "rows": int(len(out)),
        "columns": OUTPUT_COLUMNS,
        "additive_flag_columns": FLAG_COLUMNS,
        "matched_brand_count": int(len(matched)),
        "match_status_counts": out["match_status"].value_counts().to_dict(),
        "match_method_counts": out["match_method"].value_counts().to_dict(),
        "high_risk_threshold": high_thr,
        "burst_window_days": window_days,
        "definitions": {
            "review_risk_avg": "simple mean of Stage 4 calibrated review_risk over matched reviews",
            "review_risk_weighted": "sum(review_confidence * review_risk) / sum(review_confidence) (NaN if total confidence is 0)",
            "pct_high_risk_reviews": f"share of matched reviews with calibrated review_risk >= {high_thr}",
            "review_burst_score": f"max share of reviews in any trailing {window_days}-day window (NaN for n<2 or missing times)",
            "review_similarity_avg": "mean off-diagonal TF-IDF (1-2 gram) cosine similarity between reviews of the same brand (NaN for n<2)",
            "reviewer_concentration": "largest single-reviewer share of the brand's reviews",
            "evidence_quality_q": "mean Stage 4 review_confidence of contributing reviews (0.0 for no accepted reviews)",
            "data_completeness": "mean of 4 availability blocks: reviews present, risk/sentiment/rating non-null, behaviour features non-null, image evidence present (0.0 for no accepted reviews)",
            "match_status": "matched = exact auto-accepted or manually verified; manual_review_required = fuzzy suggestion awaiting verification; unmatched = no accepted link",
        },
        "matched_distributions": matched_risk,
        "validation": checks,
        "matched_vs_unmatched": dist,
        "top5_brands_by_weighted_risk": top5,
        "bottom5_brands_by_weighted_risk": bottom5,
    }
    (cfg.REPORTS_DIR / "stage5_aggregation_report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    lines = [
        "# Stage 5 - Brand-Level Review Evidence Aggregation",
        "",
        f"- Output: `{cfg.BRAND_REVIEW_EVIDENCE_PATH}`",
        f"- Rows: **{len(out):,}** REES46 brands (1 row per brand, `brand_matching.csv` join)",
        f"- Matched brands: **{len(matched):,}** (exact auto-accepted: {checks['exact_auto_accepted']}; manually verified: {checks['manual_verified_matched']})",
        f"- Fuzzy suggestions awaiting manual review (flagged `manual_review_required`, NOT fused): **{checks['fuzzy_manual_review_flagged']:,}**",
        f"- Unmatched brands (flagged `unmatched`, zero evidence): **{checks['unmatched_flagged']:,}**",
        f"- Matched reviews aggregated: **{checks['matched_reviews_sum']:,}** / {n_scores:,} review scores ({checks['matched_reviews_sum']/max(n_scores,1)*100:.2f}%)",
        f"- High-risk threshold: calibrated `review_risk >= {high_thr}`",
        "",
        "## Validation",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    for k, v in checks.items():
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "## Matched brand distributions",
        "",
        f"- Reviews per matched brand: median={matched_risk['n_reviews']['median']:.1f}, min={matched_risk['n_reviews']['min']}, max={matched_risk['n_reviews']['max']}, q90={matched_risk['n_reviews']['q90']:.1f}",
        f"- Brands with >=2 reviews: {matched_risk['pct_brands_with_multiple_reviews']}%; with >=1 image in at least one review: {matched_risk['pct_brands_with_image']}%",
        f"- Simple review_risk_avg: mean={matched_risk['review_risk_avg']['mean']}, median={matched_risk['review_risk_avg']['median']}, q10={matched_risk['review_risk_avg']['q10']}, q90={matched_risk['review_risk_avg']['q90']}",
        f"- Confidence-weighted review_risk_weighted: mean={matched_risk['review_risk_weighted']['mean']}, median={matched_risk['review_risk_weighted']['median']}, q10={matched_risk['review_risk_weighted']['q10']}, q90={matched_risk['review_risk_weighted']['q90']}",
        f"- Brands with any review_risk >= {high_thr}: {matched_risk['pct_high_risk_reviews']['brands_gt_0']} (mean pct_high_risk_reviews={matched_risk['pct_high_risk_reviews']['mean']})",
        f"- High reviewer concentration (>=0.5 share, >= {cfg.REVIEWER_CONCENTRATION_MIN_REVIEWS} reviews): {matched_risk['pct_brands_reviewer_concentration_ge_0.5_and_ge5_reviews']}% of matched brands",
        "",
        "## Matched vs unmatched comparison",
        "",
        "| Group | Brands | Reviews | Brands with reviews | Brands with image | Mean reviews/brand | Mean evidence_quality_q | Mean data_completeness |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, d in dist.items():
        lines.append(
            f"| {label} | {d['n_brands']:,} | {d['n_reviews_total']:,} | {d['brands_with_reviews']:,} | "
            f"{d['brands_with_image']:,} | {d['mean_reviews_per_brand']} | {d['evidence_quality_q_mean']} | {d['data_completeness_mean']} |"
        )
    lines += [
        "",
        "## Top 5 / bottom 5 matched brands by weighted review risk",
        "",
        "| Brand | Amazon brand | n_reviews | review_risk_weighted | evidence_quality_q |",
        "|---|---|---:|---:|---:|",
    ]
    for r in top5:
        lines.append(f"| {r['brand_norm']} | {r['amazon_brand']} | {r['n_reviews']} | {round(r['review_risk_weighted'],4)} | {round(r['evidence_quality_q'],4)} |")
    lines.append("| ... | | | | |")
    for r in bottom5:
        lines.append(f"| {r['brand_norm']} | {r['amazon_brand']} | {r['n_reviews']} | {round(r['review_risk_weighted'],4)} | {round(r['evidence_quality_q'],4)} |")
    lines += [
        "",
        "## Definitions & no-silent-default policy",
        f"- `review_risk_weighted` = sum(review_confidence * review_risk) / sum(review_confidence); NaN when total confidence is 0 ({checks['weighted_risk_nan_brands']} matched brand(s), explicitly NaN).",
        f"- `review_burst_score` = max share of a brand's reviews inside any trailing {window_days}-day window; NaN for n<2 or missing timestamps ({checks['burst_nan_brands']} matched brand(s)).",
        f"- `review_similarity_avg` = mean pairwise TF-IDF (1-2 gram) cosine similarity of a brand's reviews; NaN for n<2 ({checks['similarity_nan_brands']} matched brand(s)).",
        "- `reviewer_concentration` = largest single-reviewer share of a brand's reviews.",
        "- `evidence_quality_q` = mean Stage 4 `review_confidence` of contributing reviews (0.0 when no accepted reviews).",
        "- `data_completeness` = mean of 4 availability blocks (reviews present; risk/sentiment/rating non-null; behaviour fields non-null; image evidence present).",
        "- Fuzzy suggestions and unmatched brands are never assigned imputed values: all evidence metrics are NaN, counts 0, quality/completeness 0.0, and `match_status` explicitly flags them.",
        "- `verified_purchase_ratio` is descriptive evidence only; `verified_purchase` is not used as an authenticity label.",
        f"- Extra additive flag columns: {', '.join(FLAG_COLUMNS)} (frozen contract columns come first in order).",
        f"- Elapsed: {time.time()-t0:.1f}s",
    ]
    (cfg.REPORTS_DIR / "stage5_aggregation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[stage5] wrote reports; done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
