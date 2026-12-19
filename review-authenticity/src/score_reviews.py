# ============================================================
# review-authenticity/src/score_reviews.py
# Stage 4 - Inference over the Amazon All_Beauty review set.
# Outputs review-authenticity/data/processed/review_scores.csv with
# calibrated review_risk, review_confidence, top_signal and consistency
# values. Missing modalities are masked, never imputed as suspicious.
# ============================================================

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from fusion_features import (  # noqa: E402
    IMAGE_PCA_DIM,
    IMAGE_QUALITY_FEATURES,
    add_review_key,
    aggregate_image_embeddings,
    build_rating_and_consistency,
    build_text_matrix,
    image_quality_matrix,
    predict_text_bases,
)
from fusion_model import ReliabilityAwareFusion  # noqa: E402

AMAZON_BASE_CACHE = cfg.PROCESSED_DATA_DIR / "amazon_base_probs.parquet"


def load_model(checkpoint_path: Path, calibrator_path: Path):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    zero_c_cols = [
        ckpt["consistency_feature_names"].index(c) for c in ckpt["consistency_unsupervised_cols"]
    ]
    model = ReliabilityAwareFusion(
        t_dim=ckpt["t_dim"], r_dim=ckpt["r_dim"], c_dim=ckpt["c_dim"], i_dim=ckpt["i_dim"],
        zero_c_cols=zero_c_cols, branch_dim=32, dropout=0.2,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    cal_bundle = joblib.load(calibrator_path)
    return ckpt, model, cal_bundle


def apply_calibrator(cal_bundle: dict, raw_probs: np.ndarray) -> np.ndarray:
    p = np.asarray(raw_probs, dtype="float64")
    obj = cal_bundle["calibrator"]
    if cal_bundle["method"] == "isotonic":
        return np.clip(obj.predict(p), 0.0, 1.0)
    # Platt scaling fallback: sigmoid(a * logit(p) + b)
    z = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(z / (1 - z)).reshape(-1, 1)
    return np.clip(obj.predict_proba(z)[:, 1], 0.0, 1.0)


def main() -> None:
    t0 = time.time()
    print("[score] loading fusion model + calibrator ...")
    ckpt, model, cal_bundle = load_model(cfg.FUSION_MODEL_PATH, cfg.FUSION_CALIBRATOR_PATH)
    r_img = float(ckpt["r_img"])
    print(f"[score] model loaded; calibration={cal_bundle['method']} threshold={cal_bundle['threshold']} r_img={r_img:.3f}")

    print("[score] loading Amazon review features ...")
    df = pd.read_parquet(cfg.REVIEW_FEATURES_PATH)
    n_raw = len(df)
    df = add_review_key(df)
    df = df.drop_duplicates("review_key").reset_index(drop=True)
    n_dedup = len(df)
    print(f"[score] rows raw={n_raw:,} -> deduplicated={n_dedup:,} (removed {n_raw - n_dedup:,} exact duplicate raw records)")

    # Text base model probabilities (cached after first full inference)
    if AMAZON_BASE_CACHE.exists():
        base_probs = pd.read_parquet(AMAZON_BASE_CACHE)
        if len(base_probs) == len(df):
            print(f"[score] loaded cached Amazon base probs from {AMAZON_BASE_CACHE}")
        else:
            base_probs = None
    else:
        base_probs = None
    if base_probs is None:
        print("[score] computing text base model probabilities for all Amazon reviews ...", flush=True)
        bundle = joblib.load(cfg.TEXT_BASELINE_MODEL_PATH)
        base_probs = predict_text_bases(df, bundle, batch_size=25000, verbose=True)
        base_probs.to_parquet(AMAZON_BASE_CACHE, index=False)
        print(f"[score] cached Amazon base probs -> {AMAZON_BASE_CACHE} ({time.time()-t0:.1f}s)", flush=True)
    df = df.drop(columns=["review_text", "title"], errors="ignore")

    # Text modality matrix + preprocessing from checkpoint
    T = build_text_matrix(df, base_probs)
    X_T = ckpt["text_scaler"].transform(ckpt["text_imputer"].transform(T)).astype("float32")

    rc = build_rating_and_consistency(df)
    X_R = ckpt["rating_scaler"].transform(rc["rating"]).astype("float32")
    X_C = ckpt["consistency_scaler"].transform(rc["consistency"]).astype("float32")
    masks = rc["masks"]
    quality = rc["quality"]

    # Image branch features for the 3,000-review embedded sample
    print("[score] building image branch features for embedded sample ...")
    img_ckpt = torch.load(cfg.MODELS_DIR / "image_branch.pt", map_location="cpu", weights_only=False)
    npz = np.load(cfg.IMAGE_EMBEDDINGS_PATH, allow_pickle=True)
    rev_ids, rev_emb = aggregate_image_embeddings(npz["review_ids"].astype(str), npz["embeddings"].astype("float32"))
    emb_lookup = {rid: rev_emb[i] for i, rid in enumerate(rev_ids)}
    n = len(df)
    X_I = np.zeros((n, IMAGE_PCA_DIM + len(IMAGE_QUALITY_FEATURES)), dtype="float32")
    embedded_mask = df["review_id"].isin(emb_lookup).to_numpy()
    emb_indices = np.where(embedded_mask)[0]
    if len(emb_indices) > 0:
        E = np.vstack([emb_lookup[df["review_id"].iloc[i]] for i in emb_indices]).astype("float32")
        Z = img_ckpt["pca"].transform(E).astype("float32")
        Q = image_quality_matrix(df.iloc[emb_indices])
        X_I[emb_indices] = img_ckpt["scaler"].transform(np.hstack([Z, Q])).astype("float32")
    masks[:, 2] = embedded_mask.astype("float32")
    quality[:, 2] = embedded_mask.astype("float32") * r_img
    print(f"[score] embedded image reviews: {int(embedded_mask.sum()):,} / {n:,}")

    # Batch inference
    print("[score] running fusion inference ...", flush=True)
    raw_probs = np.zeros(n, dtype="float32")
    branch_z = {k: np.zeros(n, dtype="float32") for k in ["zt", "zr", "zc", "zi"]}
    alpha_all = np.zeros((n, 4), dtype="float32")
    batch_size = 50000
    with torch.no_grad():
        for start in range(0, n, batch_size):
            sl = slice(start, min(start + batch_size, n))
            logit, br = model(
                torch.from_numpy(X_T[sl]), torch.from_numpy(X_R[sl]),
                torch.from_numpy(X_C[sl]), torch.from_numpy(X_I[sl]),
                torch.from_numpy(masks[sl]), torch.from_numpy(quality[sl]),
            )
            raw_probs[sl] = torch.sigmoid(logit).numpy()
            for k in branch_z:
                branch_z[k][sl] = br[k].numpy()
            alpha_all[sl] = br["alpha"].numpy()
            if (start // batch_size) % 4 == 0:
                print(f"[score] {min(start + batch_size, n):,}/{n:,}", flush=True)

    risk = np.clip(apply_calibrator(cal_bundle, raw_probs), 0.0, 1.0).astype("float32")
    print(f"[score] raw prob mean={raw_probs.mean():.4f}; calibrated risk mean={risk.mean():.4f}")

    # Confidence: calibrated decision margin x evidence coverage (degrades with missingness)
    uncertainty_conf = 1.0 - 2.0 * np.minimum(risk, 1.0 - risk)
    coverage = quality.sum(axis=1) / (1.0 + 1.0 + 1.0 + r_img)
    confidence = np.clip(uncertainty_conf * (0.5 + 0.5 * coverage), 0.0, 1.0).astype("float32")

    # Top signal (vectorised heuristic explanation)
    names_mod = np.array(["text_authenticity", "rating_sentiment_gap", "rating_sentiment_consistency", "image_authenticity"], dtype=object)
    contrib = np.column_stack(
        [
            alpha_all[:, 0] * np.maximum(branch_z["zt"], 0),
            alpha_all[:, 1] * np.maximum(branch_z["zr"], 0),
            alpha_all[:, 2] * np.maximum(branch_z["zc"], 0),
            alpha_all[:, 3] * np.maximum(branch_z["zi"], 0),
        ]
    )
    top_signal = np.full(n, "consistent_low_risk", dtype=object)
    high = risk >= 0.5
    top_signal[high] = names_mod[np.argmax(contrib[high], axis=1)] if high.any() else top_signal[high]
    c_rs_vals = rc["consistency"][:, 0]
    top_signal[(~high) & (c_rs_vals < 0.5)] = "rating_sentiment_gap"
    # Explicit high-precision evidence flags override
    c_ti_vals = df["c_ti"].to_numpy() if "c_ti" in df.columns else np.full(n, np.nan)
    c_ir_vals = df["c_ir"].to_numpy() if "c_ir" in df.columns else np.full(n, np.nan)
    low_ti = np.isfinite(c_ti_vals) & (c_ti_vals < cfg.TEXT_IMAGE_CONSISTENCY_FLOOR)
    reuse = np.isfinite(c_ir_vals) & (c_ir_vals > 0)
    top_signal[low_ti] = "low_text_image_match"
    top_signal[reuse] = "image_reuse"

    out = pd.DataFrame(
        {
            "review_id": df["review_id"].astype(str).values,
            "product_id": df["product_id"].astype(str).values,
            "brand_norm": df["brand_norm"].astype(str).values,
            "review_time": df["review_time"].astype(str).values,
            "rating": pd.to_numeric(df["rating"], errors="coerce").values,
            "review_risk": np.round(risk, 4),
            "review_confidence": np.round(confidence, 4),
            "sentiment_score": pd.to_numeric(df["sentiment_score"], errors="coerce").round(4).values,
            "sentiment_label": df["sentiment_label"].astype(str).values,
            "c_ti": pd.to_numeric(df["c_ti"], errors="coerce").round(4).values if "c_ti" in df.columns else np.nan,
            "c_rs": pd.to_numeric(df["c_rs"], errors="coerce").round(4).values if "c_rs" in df.columns else np.round(c_rs_vals, 4),
            "c_ir": pd.to_numeric(df["c_ir"], errors="coerce").round(4).values if "c_ir" in df.columns else np.nan,
            "has_image": df["has_image"].astype(bool).values,
            "has_text": (pd.to_numeric(df["word_count"], errors="coerce").fillna(0).to_numpy() > 0),
            "top_signal": top_signal,
            "model_version": cfg.MODEL_VERSION,
        }
    )
    out = out[cfg.REVIEW_SCORES_COLUMNS]
    out.to_csv(cfg.REVIEW_SCORES_PATH, index=False)
    print(f"[score] wrote {cfg.REVIEW_SCORES_PATH} ({len(out):,} rows x {len(out.columns)} cols) in {time.time()-t0:.1f}s")

    # Summary report
    sig_counts = out["top_signal"].value_counts().to_dict()
    summary = {
        "rows_input": int(n_raw),
        "rows_deduplicated": int(n),
        "duplicates_removed": int(n_raw - n),
        "review_risk": {
            "mean": round(float(out["review_risk"].mean()), 4),
            "median": round(float(out["review_risk"].median()), 4),
            "q90": round(float(out["review_risk"].quantile(0.90)), 4),
            "q95": round(float(out["review_risk"].quantile(0.95)), 4),
            "q99": round(float(out["review_risk"].quantile(0.99)), 4),
            "high_risk_ge_0.5": int((out["review_risk"] >= 0.5).sum()),
            "high_risk_ge_threshold": int((out["review_risk"] >= cal_bundle["threshold"]).sum()),
            "threshold": float(cal_bundle["threshold"]),
        },
        "review_confidence": {
            "mean": round(float(out["review_confidence"].mean()), 4),
            "median": round(float(out["review_confidence"].median()), 4),
            "q10": round(float(out["review_confidence"].quantile(0.10)), 4),
            "q90": round(float(out["review_confidence"].quantile(0.90)), 4),
        },
        "coverage": {
            "has_text": int(out["has_text"].sum()),
            "has_image_raw": int(out["has_image"].sum()),
            "has_processed_image": int(df["has_processed_image"].sum()) if "has_processed_image" in df.columns else None,
            "c_rs_available": int(out["c_rs"].notna().sum()),
            "c_ir_available": int(out["c_ir"].notna().sum()),
            "c_ti_available": int(out["c_ti"].notna().sum()),
            "image_branch_active": int(embedded_mask.sum()),
        },
        "top_signal_counts": {str(k): int(v) for k, v in sig_counts.items()},
        "modality_alpha_mean": {
            "text": round(float(alpha_all[:, 0].mean()), 4),
            "rating": round(float(alpha_all[:, 1].mean()), 4),
            "consistency": round(float(alpha_all[:, 2].mean()), 4),
            "image": round(float(alpha_all[:, 3].mean()), 4),
        },
        "calibration_method": cal_bundle["method"],
        "model_version": cfg.MODEL_VERSION,
        "output_path": str(cfg.REVIEW_SCORES_PATH),
        "notes": [
            "Exact duplicate raw records (same composite review_key) were deduplicated before scoring; review_id is then unique.",
            "Missing images keep has_image=false, NaN c_ti/c_ir, and confidence is reduced via evidence coverage; no missing modality is imputed as suspicious.",
            "The image branch is active only for the 3,000-review embedded sample; c_ti/c_ir columns are carried for evidence/flags and are zero-weighted in the YelpCHI-trained fusion head.",
        ],
    }
    (cfg.REPORTS_DIR / "stage4_review_scores_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Stage 4 - Model 2 Per-Review Output Summary",
        "",
        f"- Output: `{cfg.REVIEW_SCORES_PATH}`",
        f"- Rows: {n_raw:,} raw -> {n:,} deduplicated ({n_raw-n:,} exact duplicate raw records removed)",
        f"- Review risk (calibrated): mean={summary['review_risk']['mean']}, median={summary['review_risk']['median']}, "
        f"q90={summary['review_risk']['q90']}, q95={summary['review_risk']['q95']}, q99={summary['review_risk']['q99']}",
        f"- High risk (>= 0.5): {summary['review_risk']['high_risk_ge_0.5']:,} reviews; "
        f"at calibrated threshold {summary['review_risk']['threshold']}: {summary['review_risk']['high_risk_ge_threshold']:,}",
        f"- Review confidence: mean={summary['review_confidence']['mean']}, median={summary['review_confidence']['median']}, "
        f"q10={summary['review_confidence']['q10']}, q90={summary['review_confidence']['q90']}",
        "",
        "## Modality coverage",
        f"- has_text: {summary['coverage']['has_text']:,}",
        f"- has_image (raw): {summary['coverage']['has_image_raw']:,}",
        f"- has_processed_image: {summary['coverage']['has_processed_image']:,}",
        f"- c_rs available: {summary['coverage']['c_rs_available']:,}",
        f"- c_ir available: {summary['coverage']['c_ir_available']:,}",
        f"- c_ti available: {summary['coverage']['c_ti_available']:,}",
        f"- image branch active (EfficientNet embeddings): {summary['coverage']['image_branch_active']:,}",
        "",
        "## Modality gate weights (mean alpha)",
        "| Modality | Mean alpha |",
        "|---|---:|",
        f"| text | {summary['modality_alpha_mean']['text']} |",
        f"| rating | {summary['modality_alpha_mean']['rating']} |",
        f"| consistency | {summary['modality_alpha_mean']['consistency']} |",
        f"| image | {summary['modality_alpha_mean']['image']} |",
        "",
        "## Top signal counts",
        "",
        "| top_signal | count |",
        "|---|---:|",
    ]
    for k, v in sorted(sig_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v:,} |")
    lines += [
        "",
        "## Notes",
        "- Exact duplicate raw records (same composite review_key) were deduplicated before scoring.",
        "- Missing modalities are masked; confidence degrades with evidence coverage rather than treating absence as suspicious.",
        "- Image branch is active only on the 3,000-review embedded sample; c_ti/c_ir are carried through as consistency values/flags.",
    ]
    (cfg.REPORTS_DIR / "stage4_review_scores_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[score] wrote summary reports; total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
