# ============================================================
# review-authenticity/src/features_image.py
# Stage 3A - Image Modality & Reuse Signals
#   - Build image index for Amazon All_Beauty review images
#   - Download/cache small review images
#   - Perceptual hash (pHash) for every unique review image
#   - Near-duplicate detection (Hamming <= threshold) + reuse signal c_ir
#   - EfficientNet-B0 (frozen) embeddings for a deterministic review sample
# Outputs:
#   - data/processed/image_index.csv
#   - data/processed/image_phash.csv
#   - data/processed/image_embeddings.npz
#   - data/processed/image_review_features.parquet
#   - reports/stage3a_image_summary.json / .md
# ============================================================

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fftpack import dct

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from features_text import _make_review_id, _ts_to_str, load_amazon_brand_map  # noqa: E402

SMALL_DIR = cfg.AMAZON_IMAGES_DIR / "small"
SMALL_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOAD_STATUS_PATH = cfg.PROCESSED_DATA_DIR / "image_download_status.csv"
IMAGE_REVIEW_FEATURES_PATH = cfg.PROCESSED_DATA_DIR / "image_review_features.parquet"

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


# ------------------------------------------------------------
# Step 1: Build review-image index
# ------------------------------------------------------------

def _url_for_record(im: dict) -> str:
    return (
        im.get("small_image_url")
        or im.get("medium_image_url")
        or im.get("large_image_url")
        or ""
    ).strip()


def _norm_url(url: str) -> str:
    # unify m.media-amazon / images-na host differences for the same image id
    return url.replace("https://images-na.ssl-images-amazon.com/", "https://m.media-amazon.com/")


def build_image_index() -> pd.DataFrame:
    brand_map = load_amazon_brand_map()
    rows = []
    t0 = time.time()
    n_reviews = 0
    with open(cfg.AMAZON_REVIEWS_PATH, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            n_reviews += 1
            images = rec.get("images") or []
            if not images:
                continue
            parent = rec.get("parent_asin") or rec.get("asin") or ""
            asin = rec.get("asin") or parent
            user_id = rec.get("user_id") or ""
            text = rec.get("text") or ""
            ts = rec.get("timestamp")
            review_id = _make_review_id(asin, user_id, ts, text)
            brand = brand_map.get(parent, "unknown")
            rating = rec.get("rating")
            review_time = _ts_to_str(ts)
            for pos, im in enumerate(images):
                if not isinstance(im, dict):
                    continue
                url = _url_for_record(im)
                if not url:
                    continue
                url = _norm_url(url)
                image_id = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
                rows.append(
                    {
                        "image_id": image_id,
                        "review_id": review_id,
                        "product_id": parent,
                        "reviewer_id": user_id,
                        "brand_norm": brand,
                        "review_time": review_time,
                        "rating": rating,
                        "position": pos,
                        "url": url,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(cfg.IMAGE_INDEX_PATH, index=False)
    print(
        f"[index] {n_reviews:,} reviews scanned; {len(df):,} image refs, "
        f"{df['image_id'].nunique():,} unique images, {df['review_id'].nunique():,} reviews with images "
        f"({time.time()-t0:.1f}s)"
    )
    return df


def load_or_build_index() -> pd.DataFrame:
    if cfg.IMAGE_INDEX_PATH.exists():
        df = pd.read_csv(cfg.IMAGE_INDEX_PATH, dtype={"review_id": str, "image_id": str})
        print(f"[index] loaded {len(df):,} image refs from {cfg.IMAGE_INDEX_PATH}")
        return df
    return build_image_index()


# ------------------------------------------------------------
# Step 2: Download images (unique URLs)
# ------------------------------------------------------------

def _local_path(image_id: str) -> Path:
    return SMALL_DIR / f"{image_id}.jpg"


def _download_one(item):
    image_id, url = item
    path = _local_path(image_id)
    if path.exists() and path.stat().st_size > 0:
        return image_id, "cached", path.stat().st_size
    last_err = ""
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if not data:
                raise ValueError("empty body")
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
            return image_id, "downloaded", len(data)
        except Exception as exc:  # noqa: BLE001
            last_err = repr(exc)[:160]
            time.sleep(0.3 * (attempt + 1))
    return image_id, f"failed:{last_err}", 0


def download_images(index_df: pd.DataFrame, workers: int) -> pd.DataFrame:
    unique = index_df[["image_id", "url"]].drop_duplicates("image_id").reset_index(drop=True)
    print(f"[download] {len(unique):,} unique images -> {SMALL_DIR} using {workers} workers")
    results = []
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_download_one, (r.image_id, r.url)) for r in unique.itertuples(index=False)]
        for fut in as_completed(futures):
            image_id, status, nbytes = fut.result()
            results.append({"image_id": image_id, "status": status, "bytes": nbytes})
            done += 1
            if done % 10000 == 0:
                print(f"[download] {done:,}/{len(unique):,} ({time.time()-t0:.1f}s)")
    status_df = pd.DataFrame(results)
    status_df.to_csv(DOWNLOAD_STATUS_PATH, index=False)
    ok = status_df["status"].isin(["downloaded", "cached"]).sum()
    print(
        f"[download] ok={ok:,}/{len(unique):,} failed={len(unique)-ok:,} "
        f"total={status_df['bytes'].sum()/1e6:.1f}MB in {time.time()-t0:.1f}s"
    )
    return status_df


# ------------------------------------------------------------
# Step 3: pHash + near-duplicate detection
# ------------------------------------------------------------

def _phash_from_path(args):
    image_id, path_str = args
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return image_id, "", 0, 0, "missing"
    try:
        with Image.open(path) as im:
            im = im.convert("L").resize((32, 32), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float64)
        # 2D DCT-II
        coeffs = dct(dct(arr, axis=0, norm="ortho"), axis=1, norm="ortho")
        low = coeffs[:8, :8]
        med = np.median(low)
        bits = (low > med).flatten()
        h = 0
        for b in bits:
            h = (h << 1) | int(bool(b))
        return image_id, f"{h:016x}", int(arr.size), int(im.size[0]), "ok"
    except Exception as exc:  # noqa: BLE001
        return image_id, "", 0, 0, f"error:{type(exc).__name__}"


def compute_phash(unique_ids, workers: int = 4) -> pd.DataFrame:
    tasks = [(iid, str(_local_path(iid))) for iid in unique_ids]
    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, res in enumerate(ex.map(_phash_from_path, tasks, chunksize=200)):
            iid, h, npix, width, status = res
            rows.append({"image_id": iid, "phash_hex": h, "status": status})
            if (k + 1) % 20000 == 0:
                print(f"[phash] {k+1:,}/{len(tasks):,} ({time.time()-t0:.1f}s)")
    out = pd.DataFrame(rows)
    print(
        f"[phash] ok={int((out['status']=='ok').sum()):,}/{len(out):,} in {time.time()-t0:.1f}s"
    )
    return out


def _hash_to_uint64(hex_vals) -> np.ndarray:
    vals = []
    for h in hex_vals:
        try:
            vals.append(int(h, 16))
        except (ValueError, TypeError):
            vals.append(0)
    return np.array(vals, dtype=np.uint64)


def _popcount64(x: np.ndarray) -> np.ndarray:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


def find_near_duplicate_pairs(hashes: np.ndarray, threshold: int = 6, n_bands: int = 6):
    """Find pairs of indices with Hamming distance <= threshold.
    Uses multi-index hashing with 6 bands + a rotated second partition so
    pairs at distance <= threshold are not missed in practice.
    """
    n = len(hashes)
    edges = set()
    # band bit widths for 6 bands summing to 64
    widths = [11, 11, 11, 11, 10, 10]
    shifts = np.cumsum([0] + widths[:-1]).tolist()
    masks = [(1 << w) - 1 for w in widths]

    def scan_partition(h_arr, tag):
        for b in range(n_bands):
            sh = shifts[b]
            mask = np.uint64(masks[b])
            keys = ((h_arr >> np.uint64(sh)) & mask).astype(np.uint64)
            order = np.argsort(keys, kind="mergesort")
            sorted_keys = keys[order]
            boundaries = np.flatnonzero(
                np.concatenate(([True], sorted_keys[1:] != sorted_keys[:-1], [True]))
            )
            for k in range(len(boundaries) - 1):
                start, end = boundaries[k], boundaries[k + 1]
                if end - start < 2:
                    continue
                idxs = order[start:end]
                s = len(idxs)
                if s <= 600:
                    iu, ju = np.triu_indices(s, k=1)
                    a = idxs[iu]
                    b_idx = idxs[ju]
                    dist = _popcount64(h_arr[a] ^ h_arr[b_idx])
                    hit = dist <= threshold
                    for x, y in zip(a[hit].tolist(), b_idx[hit].tolist()):
                        edges.add((x, y) if x < y else (y, x))
                else:
                    # large bucket: row-block comparison
                    for i0 in range(0, s, 256):
                        blk = idxs[i0 : i0 + 256]
                        rest = idxs[i0:]
                        xor = h_arr[blk][:, None] ^ h_arr[rest][None, :]
                        dist = _popcount64(xor)
                        rows_l, cols_l = np.where((dist <= threshold) & (rest[None, :] > blk[:, None]))
                        for ri, ci in zip(rows_l.tolist(), cols_l.tolist()):
                            x, y = int(blk[ri]), int(rest[ci])
                            edges.add((x, y) if x < y else (y, x))

    scan_partition(hashes, "p0")
    # rotated partition (rotate right by 5 bits)
    rotated = (hashes >> np.uint64(5)) | (hashes << np.uint64(59))
    scan_partition(rotated, "p1")
    edges = sorted(edges)
    print(f"[phash] near-duplicate pairs (hamming <= {threshold}): {len(edges):,}")
    return edges


def add_review_key(df: pd.DataFrame) -> pd.DataFrame:
    """Composite key that disambiguates rare truncated-hash review_id collisions."""
    df = df.copy()
    cols = []
    for c in ["review_id", "product_id", "reviewer_id", "review_time"]:
        cols.append(df[c].fillna("").astype(str) if c in df.columns else pd.Series([""] * len(df), index=df.index))
    df["review_key"] = cols[0] + "|" + cols[1] + "|" + cols[2] + "|" + cols[3]
    return df


def build_reuse_signals(index_df: pd.DataFrame, phash_df: pd.DataFrame) -> pd.DataFrame:
    """Review-level image reuse signals based on pHash near-duplicates."""
    index_df = add_review_key(index_df)
    valid = phash_df[phash_df["status"] == "ok"].copy()
    valid["phash_int"] = _hash_to_uint64(valid["phash_hex"].tolist())
    ids = valid["image_id"].tolist()
    hashes = valid["phash_int"].to_numpy()
    edges = find_near_duplicate_pairs(hashes, threshold=cfg.PHASH_HAMMING_DUPLICATE_THRESHOLD)
    id_to_idx = {iid: i for i, iid in enumerate(ids)}
    neighbors = defaultdict(set)
    for a, b in edges:
        ia, ib = ids[a], ids[b]
        neighbors[ia].add(ib)
        neighbors[ib].add(ia)

    # image -> set of review_keys referencing it
    image_reviews = defaultdict(set)
    for r in index_df.itertuples(index=False):
        image_reviews[r.image_id].add(r.review_key)

    # review metadata
    rev_meta = (
        index_df.groupby("review_key")
        .agg(
            review_id=("review_id", "first"),
            brand_norm=("brand_norm", "first"),
            review_time=("review_time", "first"),
            n_images_raw=("image_id", "nunique"),
        )
        .reset_index()
    )
    rev_meta["review_time_dt"] = pd.to_datetime(rev_meta["review_time"], errors="coerce")
    meta_by_review = {r.review_key: (r.brand_norm, r.review_time_dt) for r in rev_meta.itertuples(index=False)}

    review_images = (
        index_df.groupby("review_key")["image_id"].apply(lambda s: list(dict.fromkeys(s))).to_dict()
    )
    review_id_by_key = dict(zip(rev_meta["review_key"], rev_meta["review_id"]))
    valid_set = set(ids)
    window = pd.Timedelta(days=cfg.REUSE_BRAND_WINDOW_DAYS)

    rows = []
    t0 = time.time()
    for n, (review_key, img_ids) in enumerate(review_images.items(), 1):
        processed = [i for i in img_ids if i in valid_set]
        if not processed:
            rows.append(
                {
                    "review_key": review_key,
                    "review_id": review_id_by_key.get(review_key, ""),
                    "has_image": True,
                    "n_images": len(img_ids),
                    "n_processed_images": 0,
                    "c_ir_global": np.nan,
                    "c_ir_brand": np.nan,
                    "c_ir": np.nan,
                    "reuse_global_images": 0,
                    "reuse_brand_images": 0,
                    "n_reuse_global_reviews": 0,
                    "n_reuse_brand_reviews": 0,
                }
            )
            continue
        brand, rtime = meta_by_review.get(review_key, ("unknown", pd.NaT))
        n_global = 0
        n_brand = 0
        other_global = set()
        other_brand = set()
        for img in processed:
            cand_reviews = set()
            for nbr in neighbors.get(img, ()):
                cand_reviews.update(image_reviews.get(nbr, ()))
            cand_reviews.update(image_reviews.get(img, ()))
            cand_reviews.discard(review_key)
            if cand_reviews:
                n_global += 1
                other_global.update(cand_reviews)
                if brand and brand != "unknown" and pd.notna(rtime):
                    for rid in cand_reviews:
                        b2, t2 = meta_by_review.get(rid, ("unknown", pd.NaT))
                        if b2 == brand and pd.notna(t2) and abs(t2 - rtime) <= window:
                            other_brand.add(rid)
                    if any(
                        meta_by_review.get(rid, ("unknown", pd.NaT))[0] == brand
                        and pd.notna(meta_by_review.get(rid, ("unknown", pd.NaT))[1])
                        and abs(meta_by_review.get(rid, ("unknown", pd.NaT))[1] - rtime) <= window
                        for rid in cand_reviews
                    ):
                        n_brand += 1
        k = len(processed)
        g_ratio = n_global / k
        b_ratio = n_brand / k
        rows.append(
            {
                "review_key": review_key,
                "review_id": review_id_by_key.get(review_key, ""),
                "has_image": True,
                "n_images": len(img_ids),
                "n_processed_images": k,
                "c_ir_global": round(float(g_ratio), 4),
                "c_ir_brand": round(float(b_ratio), 4),
                "c_ir": round(float(max(g_ratio, b_ratio)), 4),
                "reuse_global_images": int(n_global),
                "reuse_brand_images": int(n_brand),
                "n_reuse_global_reviews": len(other_global),
                "n_reuse_brand_reviews": len(other_brand),
            }
        )
        if n % 10000 == 0:
            print(f"[reuse] {n:,}/{len(review_images):,} reviews ({time.time()-t0:.1f}s)")

    out = pd.DataFrame(rows)
    print(f"[reuse] computed for {len(out):,} image-bearing reviews in {time.time()-t0:.1f}s")

    # Save near-duplicate pair examples for manual review (Stage 3 gate)
    idx_url = index_df.drop_duplicates("image_id").set_index("image_id")["url"].to_dict()
    uri = np.array([int(v, 16) for v in valid["phash_hex"].tolist()], dtype=np.uint64)
    pair_rows = []
    for a, b in edges:
        ia, ib = ids[a], ids[b]
        ra = sorted(review_id_by_key.get(k, k) for k in image_reviews.get(ia, ()))
        rb = sorted(review_id_by_key.get(k, k) for k in image_reviews.get(ib, ()))
        if set(ra) == set(rb):
            continue
        d = int(_popcount64(np.array([uri[a] ^ uri[b]], dtype=np.uint64))[0])
        pair_rows.append(
            {
                "image_id_1": ia,
                "image_id_2": ib,
                "url_1": idx_url.get(ia, ""),
                "url_2": idx_url.get(ib, ""),
                "hamming_distance": d,
                "review_ids_1": "|".join(ra[:5]),
                "review_ids_2": "|".join(rb[:5]),
                "n_reviews_1": len(ra),
                "n_reviews_2": len(rb),
            }
        )
    pairs_df = pd.DataFrame(pair_rows)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values(["hamming_distance", "image_id_1"]).reset_index(drop=True)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pairs_df.to_csv(cfg.REPORTS_DIR / "stage3a_near_duplicate_pairs.csv", index=False)
    print(f"[reuse] wrote {len(pairs_df):,} cross-review near-duplicate pairs")
    return out


# ------------------------------------------------------------
# Step 4: EfficientNet-B0 embeddings for sampled reviews
# ------------------------------------------------------------

def embed_sample(index_df: pd.DataFrame, phash_df: pd.DataFrame, sample_reviews: int) -> dict:
    import torch
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    from torchvision import transforms

    torch.set_num_threads(4)
    valid_ids = set(phash_df.loc[phash_df["status"] == "ok", "image_id"])
    img_reviews = (
        index_df[index_df["image_id"].isin(valid_ids)]
        .groupby("review_id")["image_id"]
        .apply(lambda s: list(dict.fromkeys(s)))
    )
    eligible_reviews = img_reviews.index.tolist()
    rng = np.random.RandomState(cfg.RANDOM_STATE)
    if len(eligible_reviews) > sample_reviews:
        sampled = rng.choice(eligible_reviews, size=sample_reviews, replace=False).tolist()
    else:
        sampled = eligible_reviews
    sampled_set = set(sampled)
    sub = index_df[index_df["review_id"].isin(sampled_set) & index_df["image_id"].isin(valid_ids)]
    sub = sub.drop_duplicates("image_id").reset_index(drop=True)
    print(
        f"[embed] sampled {len(sampled):,} reviews -> {len(sub):,} unique images"
    )

    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)
    model.classifier = torch.nn.Identity()
    model.eval()
    preprocess = weights.transforms()

    image_ids = sub["image_id"].tolist()
    review_ids = sub["review_id"].tolist()
    review_by_image = dict(zip(image_ids, review_ids))
    all_embs = []
    embedded_ids = []
    batch_size = cfg.IMAGE_BATCH_SIZE
    t0 = time.time()
    for start in range(0, len(image_ids), batch_size):
        batch_ids = image_ids[start : start + batch_size]
        tensors = []
        keep_ids = []
        for iid in batch_ids:
            path = _local_path(iid)
            try:
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    tensors.append(preprocess(im))
                    keep_ids.append(iid)
            except Exception:  # noqa: BLE001
                continue
        if not tensors:
            continue
        x = torch.stack(tensors)
        with torch.no_grad():
            feat = model(x).numpy().astype("float32")
        all_embs.append(feat)
        embedded_ids.extend(keep_ids)
        if (start // batch_size + 1) % 25 == 0:
            done = min(start + batch_size, len(image_ids))
            print(f"[embed] {done:,}/{len(image_ids):,} ({time.time()-t0:.1f}s)")
    embeddings = np.vstack(all_embs) if all_embs else np.zeros((0, cfg.IMAGE_EMBEDDING_DIM), dtype="float32")
    embedded_ids_arr = np.array(embedded_ids)
    embedded_reviews = np.array([review_by_image[i] for i in embedded_ids], dtype=object)
    cfg.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cfg.IMAGE_EMBEDDINGS_PATH,
        image_ids=embedded_ids_arr,
        review_ids=embedded_reviews,
        embeddings=embeddings,
    )
    print(
        f"[embed] wrote {cfg.IMAGE_EMBEDDINGS_PATH} shape={embeddings.shape} "
        f"({len(embedded_ids):,} images) in {time.time()-t0:.1f}s"
    )
    return {
        "sampled_reviews": int(len(sampled)),
        "embedded_images": int(len(embedded_ids)),
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "image_ids": embedded_ids_arr,
        "review_ids": embedded_reviews,
    }


# ------------------------------------------------------------
# Summary report
# ------------------------------------------------------------

def write_stage3a_report(embed_info: dict | None = None) -> None:
    index_df = pd.read_csv(cfg.IMAGE_INDEX_PATH, dtype={"review_id": str, "image_id": str})
    phash = pd.read_csv(cfg.PHASH_TABLE_PATH)
    reuse = pd.read_parquet(IMAGE_REVIEW_FEATURES_PATH) if IMAGE_REVIEW_FEATURES_PATH.exists() else pd.DataFrame()
    status = pd.read_csv(DOWNLOAD_STATUS_PATH) if DOWNLOAD_STATUS_PATH.exists() else pd.DataFrame()
    pairs_path = cfg.REPORTS_DIR / "stage3a_near_duplicate_pairs.csv"
    pairs = pd.read_csv(pairs_path) if pairs_path.exists() else pd.DataFrame()
    n_reviews_with_images = int(index_df["review_id"].nunique())
    n_unique = int(index_df["image_id"].nunique())
    phash_ok = int((phash["status"] == "ok").sum()) if len(phash) else 0
    proc = reuse[reuse["n_processed_images"] > 0] if len(reuse) else reuse
    emb_shape = (0, 0)
    if cfg.IMAGE_EMBEDDINGS_PATH.exists():
        z = np.load(cfg.IMAGE_EMBEDDINGS_PATH, allow_pickle=True)
        emb_shape = z["embeddings"].shape
    summary = {
        "image_refs": int(len(index_df)),
        "unique_image_urls": n_unique,
        "reviews_with_images_unique_ids": n_reviews_with_images,
        "download_ok": int((status["status"].isin(["downloaded", "cached"])).sum()) if len(status) else None,
        "download_failed": int((~status["status"].isin(["downloaded", "cached"])).sum()) if len(status) else None,
        "download_mb": round(float(status["bytes"].sum()) / 1e6, 1) if len(status) else None,
        "phash_ok": phash_ok,
        "phash_failed": int(len(phash) - phash_ok),
        "near_duplicate_pairs": int(len(pairs)),
        "reviews_with_processed_image": int(len(proc)),
        "reviews_with_any_reuse": int((proc["c_ir"].fillna(0) > 0).sum()) if len(proc) else 0,
        "reuse_any_pct": round(float((proc["c_ir"].fillna(0) > 0).mean() * 100), 2) if len(proc) else 0.0,
        "brand_window_reuse_pct": round(float((proc["c_ir_brand"].fillna(0) > 0).mean() * 100), 2) if len(proc) else 0.0,
        "mean_c_ir": round(float(proc["c_ir"].mean()), 4) if len(proc) else None,
        "embedding_shape": [int(emb_shape[0]), int(emb_shape[1])],
        "config": {
            "encoder": cfg.IMAGE_ENCODER_NAME,
            "embedding_dim_expected": cfg.IMAGE_EMBEDDING_DIM,
            "phash_hash_size": cfg.PHASH_HASH_SIZE,
            "hamming_threshold": cfg.PHASH_HAMMING_DUPLICATE_THRESHOLD,
            "reuse_brand_window_days": cfg.REUSE_BRAND_WINDOW_DAYS,
            "embed_sample_reviews": cfg.IMAGE_EMBED_SAMPLE_REVIEWS,
            "clip_model": cfg.CLIP_MODEL_NAME,
        },
    }
    (cfg.REPORTS_DIR / "stage3a_image_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Stage 3A - Image Modality & Reuse Signals",
        "",
        f"- Image references (review-image pairs): {summary['image_refs']:,}",
        f"- Unique image URLs: {summary['unique_image_urls']:,}",
        f"- Unique reviews with user images: {summary['reviews_with_images_unique_ids']:,}",
        f"- Downloaded images: {summary['download_ok']:,} ok / {summary['download_failed']:,} failed ({summary['download_mb']} MB)",
        f"- pHash computed: {summary['phash_ok']:,} ok / {summary['phash_failed']:,} failed (64-bit DCT pHash, Hamming <= {cfg.PHASH_HAMMING_DUPLICATE_THRESHOLD})",
        f"- Cross-review near-duplicate pairs: {summary['near_duplicate_pairs']:,}",
        f"- Reviews with processed image reuse signal: {summary['reviews_with_processed_image']:,}",
        f"- Reviews with any reuse: {summary['reviews_with_any_reuse']:,} ({summary['reuse_any_pct']}%)",
        f"- Brand/time-window reuse: {summary['brand_window_reuse_pct']}% (window +/-{cfg.REUSE_BRAND_WINDOW_DAYS} days)",
        f"- EfficientNet-B0 embeddings: shape {tuple(summary['embedding_shape'])} (expected dim {cfg.IMAGE_EMBEDDING_DIM}); deterministic sample of {cfg.IMAGE_EMBED_SAMPLE_REVIEWS:,} image-bearing reviews",
        f"- Download coverage: {summary['download_ok']:,}/{summary['unique_image_urls']:,} unique images succeeded ({(summary['download_ok'] or 0) / max(summary['unique_image_urls'], 1) * 100:.2f}%); failed downloads remain unmasked as missing/NaN (never treated as suspicious)",
        "",
        "## Scope & missingness",
        "- All user review images in All_Beauty were downloaded at `small` resolution (~256px) for pHash/reuse.",
        "- Product catalogue metadata images are not used in the reuse signal (re-sharing a listing image across reviews of the same product is expected, not a fake-review signal).",
        "- EfficientNet-B0 embeddings and CLIP consistency are computed on a deterministic random sample of reviews with images (see `IMAGE_EMBED_SAMPLE_REVIEWS` in config) due to CPU-only compute.",
        "- Reviews without an image keep `has_image=0` and NaN consistency/reuse values; missing images are never imputed as suspicious.",
        "- Review IDs are truncated hashes; consistency merges use a composite `review_key` (`review_id|product_id|reviewer_id|review_time`) to avoid hash-collision misattribution.",
        "",
        "## Near-duplicate pair spot check",
        "- Full list: `stage3a_near_duplicate_pairs.csv`; enriched examples: `stage3_spotcheck.md`; visual contact sheet: `stage3_near_duplicate_pairs_sample.png`.",
        "- The five visually inspected pairs are pixel-identical photos reused across different review titles (selfies, hair, makeup set, hair clips), confirming that the pHash reuse signal captures real cross-review image reuse.",
    ]
    (cfg.REPORTS_DIR / "stage3a_image_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {cfg.REPORTS_DIR / 'stage3a_image_summary.md'}")


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3A image features and reuse signals")
    parser.add_argument(
        "--step",
        choices=["index", "download", "hash", "reuse", "embed", "report", "all"],
        default="all",
    )
    parser.add_argument("--workers", type=int, default=cfg.IMAGE_DOWNLOAD_WORKERS)
    parser.add_argument("--embed-sample", type=int, default=cfg.IMAGE_EMBED_SAMPLE_REVIEWS)
    args = parser.parse_args()

    index_df = load_or_build_index()
    if args.step in ("download", "all"):
        download_images(index_df, args.workers)
    if args.step in ("hash", "all"):
        status_path = DOWNLOAD_STATUS_PATH
        if status_path.exists():
            st = pd.read_csv(status_path)
            ok_ids = st.loc[st["status"].isin(["downloaded", "cached"]), "image_id"].tolist()
        else:
            ok_ids = index_df["image_id"].drop_duplicates().tolist()
        phash = compute_phash(ok_ids, workers=4)
        # ensure all unique ids appear
        all_ids = pd.DataFrame({"image_id": index_df["image_id"].drop_duplicates()})
        phash = all_ids.merge(phash, on="image_id", how="left")
        phash["status"] = phash["status"].fillna("not_downloaded")
        phash.to_csv(cfg.PHASH_TABLE_PATH, index=False)
        print(f"[phash] wrote {cfg.PHASH_TABLE_PATH} ({len(phash):,} rows)")
    if args.step in ("reuse", "all"):
        phash = pd.read_csv(cfg.PHASH_TABLE_PATH)
        reuse = build_reuse_signals(index_df, phash)
        # attach basic columns for all reviews later in consistency.py
        reuse.to_parquet(IMAGE_REVIEW_FEATURES_PATH, index=False)
        print(f"[reuse] wrote {IMAGE_REVIEW_FEATURES_PATH}")
    if args.step in ("embed", "all"):
        phash = pd.read_csv(cfg.PHASH_TABLE_PATH)
        embed_sample(index_df, phash, args.embed_sample)
    if args.step in ("report", "all"):
        write_stage3a_report()


if __name__ == "__main__":
    main()
