# ============================================================
# review-authenticity/src/train_multimodal.py
# Stage 4 - Model 2 Reliability-Aware Multimodal Fusion (Experiment 1)
#
# Protocol (CPU-only, no external multimodal ground-truth labels):
#  * Text/rating/consistency fusion is trained on YelpCHI ground-truth
#    labels via out-of-fold base text probabilities (70/15/15 split;
#    validation is split into model-selection and calibration halves;
#    test is untouched until final evaluation).
#  * YelpCHI has no user images, so image features are masked out there.
#    The EfficientNet-B0 image branch is weakly supervised on the
#    deterministic 3,000-review Amazon All_Beauty image sample using
#    pseudo-labels from the Stage 2 char TF-IDF+SVM teacher (top 13.23%
#    score quantile = YelpCHI spam prevalence). These are proxy labels,
#    never ground truth. No product/brand labels or verified_purchase
#    fields are used as labels.
# ============================================================

from __future__ import annotations

import copy
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from features_text import NUMERIC_FEATURES  # noqa: E402
from fusion_features import (  # noqa: E402
    CONSISTENCY_FEATURE_NAMES,
    CONSISTENCY_UNSUPERVISED_COLS,
    IMAGE_PCA_DIM,
    IMAGE_QUALITY_FEATURES,
    RATING_FEATURE_NAMES,
    TEXT_BASE_COLS,
    add_review_key,
    aggregate_image_embeddings,
    build_rating_and_consistency,
    build_text_matrix,
    image_quality_matrix,
    predict_text_bases,
)
from fusion_model import ImageBranch, ReliabilityAwareFusion  # noqa: E402
from metrics import append_experiment_log, compute_metrics, find_best_threshold  # noqa: E402

torch.set_num_threads(4)
BASE_CACHE = cfg.PROCESSED_DATA_DIR / "fusion_base_probs.npz"
IMAGE_SAMPLE_CACHE = cfg.PROCESSED_DATA_DIR / "fusion_image_sample_probs.parquet"
IMAGE_ABLATION_PATH = cfg.REPORTS_DIR / "stage4_image_branch_report.json"
RAW_PRED_PATH = cfg.PROCESSED_DATA_DIR / "stage4_raw_fusion_predictions.npz"


# ------------------------------------------------------------
# Base text probabilities (OOF on train; full model on val/test)
# ------------------------------------------------------------

def _logit_np(p):
    p = np.clip(np.asarray(p, dtype="float64"), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).astype("float32")


def compute_base_prob_cache(df: pd.DataFrame, y: np.ndarray, idx_train, idx_val, idx_test) -> dict:
    if BASE_CACHE.exists():
        z = np.load(BASE_CACHE, allow_pickle=True)
        expected = {"idx_train", "idx_val", "idx_test", "y", "p_tfidf_word_logreg", "p_tfidf_word_linear_svc_calibrated", "p_tfidf_char_linear_svc_calibrated", "p_structured_vader_logreg"}
        if expected.issubset(set(z.files)) and len(z["y"]) == len(y):
            print(f"[fusion] loaded cached base probs from {BASE_CACHE}")
            return {k: z[k] for k in z.files}
    print("[fusion] computing base text model probabilities (full + 3-fold OOF on train) ...", flush=True)
    bundle = joblib.load(cfg.TEXT_BASELINE_MODEL_PATH)
    models = bundle["models"]

    full_probs = {}
    for name in ["tfidf_word_logreg", "tfidf_word_linear_svc_calibrated", "tfidf_char_linear_svc_calibrated"]:
        t0 = time.time()
        m = models[name]
        X = m["vectorizer"].transform(df["review_text"].fillna("").astype(str).to_numpy())
        full_probs[name] = m["classifier"].predict_proba(X)[:, 1].astype("float32")
        print(f"[fusion] full {name} done in {time.time()-t0:.1f}s", flush=True)
    num_cols = models["structured_vader_logreg"]["feature_columns"]
    Xnum = df[num_cols].to_numpy(dtype="float32")
    full_probs["structured_vader_logreg"] = (
        models["structured_vader_logreg"]["pipeline"].predict_proba(Xnum)[:, 1].astype("float32")
    )

    oof = {k: np.zeros(len(df), dtype="float32") for k in full_probs}
    texts = df["review_text"].fillna("").astype(str).to_numpy()
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg.RANDOM_STATE)
    t_all = time.time()
    for fold, (tr_pos, va_pos) in enumerate(skf.split(idx_train, y[idx_train]), 1):
        tr = idx_train[tr_pos]
        va = idx_train[va_pos]
        # word LogReg
        wv = TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True,
            strip_accents="unicode", lowercase=True,
        )
        Xtr = wv.fit_transform(texts[tr]); Xva = wv.transform(texts[va])
        lr = LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear", random_state=cfg.RANDOM_STATE)
        lr.fit(Xtr, y[tr])
        oof["tfidf_word_logreg"][va] = lr.predict_proba(Xva)[:, 1]
        # word LinearSVC calibrated
        svc = CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=cfg.RANDOM_STATE, max_iter=5000),
            method="sigmoid", cv=3,
        )
        svc.fit(Xtr, y[tr])
        oof["tfidf_word_linear_svc_calibrated"][va] = svc.predict_proba(Xva)[:, 1]
        # char LinearSVC calibrated
        cv = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=50000,
            sublinear_tf=True, lowercase=True,
        )
        Xtrc = cv.fit_transform(texts[tr]); Xvac = cv.transform(texts[va])
        svcc = CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=cfg.RANDOM_STATE, max_iter=5000),
            method="sigmoid", cv=3,
        )
        svcc.fit(Xtrc, y[tr])
        oof["tfidf_char_linear_svc_calibrated"][va] = svcc.predict_proba(Xvac)[:, 1]
        # structured
        pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear", random_state=cfg.RANDOM_STATE)),
            ]
        )
        pipe.fit(Xnum[tr], y[tr])
        oof["structured_vader_logreg"][va] = pipe.predict_proba(Xnum[va])[:, 1]
        print(f"[fusion] OOF fold {fold} done ({time.time()-t_all:.1f}s total)", flush=True)

    out = {"idx_train": idx_train, "idx_val": idx_val, "idx_test": idx_test, "y": y}
    for name in full_probs:
        arr = full_probs[name].copy()
        arr[idx_train] = oof[name][idx_train]
        out[f"p_{name}"] = arr
    np.savez_compressed(BASE_CACHE, **out)
    print(f"[fusion] cached base probs -> {BASE_CACHE}")
    return out


def base_probs_dataframe(cache: dict) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "p_word_logreg": cache["p_tfidf_word_logreg"],
            "p_word_svc": cache["p_tfidf_word_linear_svc_calibrated"],
            "p_char_svc": cache["p_tfidf_char_linear_svc_calibrated"],
            "p_struct": cache["p_structured_vader_logreg"],
        }
    ).astype("float32")
    for c in ["word_logreg", "word_svc", "char_svc", "struct"]:
        df["l_" + c] = _logit_np(df["p_" + c].to_numpy())
    return df


# ------------------------------------------------------------
# Image branch: weak supervision on the Amazon image sample
# ------------------------------------------------------------

def _train_image_branch(Xtr, ytr, epochs=15, seed=42, lr=1e-3, wd=1e-2, batch=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ImageBranch(Xtr.shape[1], hidden=64, out_dim=32, dropout=0.2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    pos = float((ytr == 1).sum())
    neg = float((ytr == 0).sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(max(neg / max(pos, 1.0), 1.0), dtype=torch.float32))
    Xt = torch.from_numpy(Xtr.astype("float32"))
    yt = torch.from_numpy(ytr.astype("float32"))
    n = len(ytr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            logits, _ = model(Xt[idx])
            loss = loss_fn(logits, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def train_image_branch_and_proxy_ablations(y: np.ndarray) -> dict:
    if IMAGE_SAMPLE_CACHE.exists() and IMAGE_ABLATION_PATH.exists():
        print(f"[image-branch] loading cached proxy report from {IMAGE_ABLATION_PATH}")
        return json.loads(IMAGE_ABLATION_PATH.read_text(encoding="utf-8"))

    print("[image-branch] building 3,000-review Amazon image sample ...", flush=True)
    rf = pd.read_parquet(cfg.REVIEW_FEATURES_PATH)
    rf = add_review_key(rf)
    # exact duplicate raw records share review_key and identical content
    rf = rf.drop_duplicates("review_key").reset_index(drop=True)

    npz = np.load(cfg.IMAGE_EMBEDDINGS_PATH, allow_pickle=True)
    emb = npz["embeddings"].astype("float32")
    img_ids = npz["image_ids"].astype(str)
    img_review_ids = npz["review_ids"].astype(str)
    rev_ids, rev_emb = aggregate_image_embeddings(img_review_ids, emb)
    sample = rf[rf["review_id"].isin(set(rev_ids))].copy()
    emb_lookup = {rid: rev_emb[i] for i, rid in enumerate(rev_ids)}
    E = np.vstack([emb_lookup[rid] for rid in sample["review_id"]]).astype("float32")
    print(f"[image-branch] matched {len(sample):,} reviews with {emb.shape[0]:,} images", flush=True)

    bundle = joblib.load(cfg.TEXT_BASELINE_MODEL_PATH)
    base_probs = predict_text_bases(sample, bundle, batch_size=5000, verbose=False)
    sample["p_word_logreg"] = base_probs["p_word_logreg"].values
    sample["p_word_svc"] = base_probs["p_word_svc"].values
    sample["p_char_svc"] = base_probs["p_char_svc"].values
    sample["p_struct"] = base_probs["p_struct"].values
    sample["l_word_logreg"] = base_probs["l_word_logreg"].values

    spam_rate = float(np.mean(y))
    p_teacher = sample["p_char_svc"].to_numpy(dtype="float64")
    q_thr = float(np.quantile(p_teacher, 1.0 - spam_rate))
    y_proxy = (p_teacher >= q_thr).astype(int)
    sample["y_proxy"] = y_proxy
    print(f"[image-branch] proxy labels: top {spam_rate*100:.2f}% char-teacher score >= {q_thr:.4f} -> {int(y_proxy.sum())} positives / {len(sample)}", flush=True)

    Q = image_quality_matrix(sample)
    n = len(sample)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.RANDOM_STATE)
    oof_logits = np.zeros(n, dtype="float32")
    fold_rows = []
    for fold, (tr, va) in enumerate(skf.split(E, y_proxy), 1):
        pca = PCA(n_components=IMAGE_PCA_DIM, random_state=cfg.RANDOM_STATE).fit(E[tr])
        Ztr = pca.transform(E[tr]).astype("float32")
        Zva = pca.transform(E[va]).astype("float32")
        Xtr_raw = np.hstack([Ztr, Q[tr]])
        Xva_raw = np.hstack([Zva, Q[va]])
        sc = StandardScaler().fit(Xtr_raw)
        Xtr = sc.transform(Xtr_raw).astype("float32")
        Xva = sc.transform(Xva_raw).astype("float32")
        model = _train_image_branch(Xtr, y_proxy[tr], epochs=15, seed=cfg.RANDOM_STATE + fold)
        with torch.no_grad():
            logits, _ = model(torch.from_numpy(Xva))
        oof_logits[va] = logits.numpy()
        with torch.no_grad():
            tr_logits, _ = model(torch.from_numpy(Xtr))
        fold_rows.append({"fold": fold, "val_auc": float(roc_auc_score(y_proxy[va], oof_logits[va]))})
        print(f"[image-branch] fold {fold} val ROC-AUC={fold_rows[-1]['val_auc']:.4f}", flush=True)

    # Platt calibration of image branch logits on OOF
    platt = LogisticRegression(C=1e6, solver="lbfgs")
    platt.fit(oof_logits.reshape(-1, 1), y_proxy)
    a = float(platt.coef_[0, 0]); b = float(platt.intercept_[0])
    p_img_oof = 1.0 / (1.0 + np.exp(-(a * oof_logits + b)))
    img_auc = float(roc_auc_score(y_proxy, p_img_oof))
    img_pr = float(average_precision_score(y_proxy, p_img_oof))
    img_thr, img_valf1 = find_best_threshold(y_proxy, p_img_oof)
    img_metrics = compute_metrics(y_proxy, p_img_oof, threshold=img_thr)
    print(f"[image-branch] OOF image-only calibrated: PR-AUC={img_pr:.4f} ROC-AUC={img_auc:.4f} F1={img_metrics['f1']:.4f} ECE={img_metrics['ece']:.4f}", flush=True)
    r_img = float(np.clip(2.0 * img_auc - 1.0, 0.05, 1.0))

    # Fit final image branch on all 3,000 proxy-labelled reviews
    pca_full = PCA(n_components=IMAGE_PCA_DIM, random_state=cfg.RANDOM_STATE).fit(E)
    Z_full = pca_full.transform(E).astype("float32")
    X_full_raw = np.hstack([Z_full, Q])
    sc_full = StandardScaler().fit(X_full_raw)
    X_full = sc_full.transform(X_full_raw).astype("float32")
    final_model = _train_image_branch(X_full, y_proxy, epochs=15, seed=cfg.RANDOM_STATE)

    # Proxy fusion ablation rows (5-fold CV logistic combination on OOF signals)
    def cv_logreg(feature_df: pd.DataFrame) -> np.ndarray:
        X = feature_df.to_numpy(dtype="float32")
        oof = np.zeros(n, dtype="float32")
        for tr, va in skf.split(X, y_proxy):
            pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("clf", LogisticRegression(class_weight="balanced", C=1.0, max_iter=3000)),
                ]
            )
            pipe.fit(X[tr], y_proxy[tr])
            oof[va] = pipe.predict_proba(X[va])[:, 1]
        return oof

    rnorm = (pd.to_numeric(sample["rating"], errors="coerce") - 1.0) / 4.0
    sent = pd.to_numeric(sample["sentiment_score"], errors="coerce")
    snorm = (sent + 1.0) / 2.0
    c_rs = np.clip(1.0 - (rnorm - snorm).abs(), 0.0, 1.0)
    p_word = sample["p_word_logreg"].to_numpy(dtype="float64")
    base_df = pd.DataFrame({"logit_word": _logit_np(p_word), "logit_image": _logit_np(p_img_oof)})
    p_ti = cv_logreg(base_df)
    base_rating_df = base_df.copy()
    base_rating_df["rating_norm"] = rnorm.fillna(0).to_numpy()
    base_rating_df["c_rs"] = c_rs.fillna(0.5).to_numpy()
    base_rating_df["c_ti"] = pd.to_numeric(sample["c_ti"], errors="coerce").fillna(0.0).to_numpy()
    base_rating_df["c_ir"] = pd.to_numeric(sample["c_ir"], errors="coerce").fillna(0.0).to_numpy()
    p_tir = cv_logreg(base_rating_df)

    proxy_rows = []
    for name, probs, desc in [
        ("Image_Only_EfficientNet_B0_ProxyLabels", p_img_oof, "EfficientNet-B0 PCA64 + image quality signals MLP, weakly supervised on text-teacher pseudo-labels"),
        ("Text_Image_Fusion_ProxyLabels", p_ti, "Word TF-IDF LogReg text score + image branch (5-fold CV logistic combination) on same proxy labels"),
        ("Text_Image_Rating_Fusion_ProxyLabels", p_tir, "Word text + image branch + rating/c_rs/c_ti/c_ir (5-fold CV logistic combination) on same proxy labels"),
    ]:
        thr, val_f1 = find_best_threshold(y_proxy, probs)
        m = compute_metrics(y_proxy, probs, threshold=thr)
        proxy_rows.append({"model": name, "threshold": thr, "val_f1": val_f1, "metrics": m, "description": desc})
        append_experiment_log(
            {
                "experiment": "Experiment1_ReviewAuthenticity",
                "stage": "Stage4_Ablation",
                "model": name,
                "dataset": "Amazon_AllBeauty_image_sample_pseudo_labels",
                "split": "5-fold stratified CV (3,000 reviews; proxy labels from char teacher top 13.23%)",
                **m,
                "notes": (
                    f"{desc}; PROXY LABELS ONLY (text-teacher threshold at YelpCHI spam prevalence; no authenticity ground truth). "
                    f"Threshold tuned on OOF={thr} (F1={val_f1}). Text component for fusion rows uses word TF-IDF LogReg, not the char teacher."
                ),
            }
        )

    # Save image branch assets + sample frame for later scoring
    ckpt = {
        "state_dict": final_model.state_dict(),
        "platt_a": a,
        "platt_b": b,
        "pca": pca_full,
        "scaler": sc_full,
        "feature_names": [f"pca_{i}" for i in range(IMAGE_PCA_DIM)] + list(IMAGE_QUALITY_FEATURES),
        "r_img": r_img,
        "train_proxy_prevalence": float(np.mean(y_proxy)),
        "q_thr": q_thr,
    }
    torch.save(ckpt, cfg.MODELS_DIR / "image_branch.pt")
    sample[["review_id", "review_key", "product_id", "rating", "sentiment_score", "c_rs", "c_ti", "c_ir",
            "p_word_logreg", "p_char_svc", "y_proxy", "has_image", "has_processed_image"]].to_parquet(IMAGE_SAMPLE_CACHE, index=False)

    report = {
        "sample_reviews": int(n),
        "images": int(emb.shape[0]),
        "proxy_label_definition": f"p_char_svc >= {q_thr:.4f} (top {spam_rate*100:.2f}% quantile = YelpCHI spam prevalence)",
        "proxy_positive_rate": round(float(y_proxy.mean()), 4),
        "proxy_positives": int(y_proxy.sum()),
        "folds": fold_rows,
        "image_branch_platt": {"a": a, "b": b},
        "image_reliability_r_img": r_img,
        "image_only_oof_metrics": img_metrics,
        "proxy_ablation_rows": proxy_rows,
        "caveat": (
            "No ground-truth authenticity labels exist for Amazon All_Beauty reviews. All rows in this report use "
            "pseudo-labels derived from the char TF-IDF+SVM text teacher; they are a signal-complementarity check only "
            "and must not be compared numerically with the YelpCHI ground-truth results."
        ),
    }
    IMAGE_ABLATION_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[image-branch] wrote {IMAGE_ABLATION_PATH}", flush=True)
    return report


# ------------------------------------------------------------
# YelpCHI fusion training
# ------------------------------------------------------------

def make_yelp_features(y_df: pd.DataFrame, cache: dict):
    base_df = base_probs_dataframe(cache)
    T = build_text_matrix(y_df, base_df)
    rc = build_rating_and_consistency(y_df)
    R = rc["rating"]
    C = rc["consistency"]
    masks = rc["masks"]
    quality = rc["quality"]
    return T, R, C, masks, quality


def train_fusion(y_df: pd.DataFrame, cache: dict) -> dict:
    y = cache["y"].astype(int)
    idx_train = cache["idx_train"]; idx_val = cache["idx_val"]; idx_test = cache["idx_test"]
    T, R, C, masks, quality = make_yelp_features(y_df, cache)

    impT = SimpleImputer(strategy="median").fit(T[idx_train])
    scT = StandardScaler().fit(impT.transform(T[idx_train]))
    X_T = scT.transform(impT.transform(T)).astype("float32")
    scR = StandardScaler().fit(R[idx_train])
    X_R = scR.transform(R).astype("float32")
    scC = StandardScaler().fit(C[idx_train])
    X_C = scC.transform(C).astype("float32")
    print(f"[fusion] feature shapes T={X_T.shape} R={X_R.shape} C={X_C.shape}; val={len(idx_val)} test={len(idx_test)}", flush=True)

    idx_val_select, idx_val_cal = train_test_split(
        idx_val, test_size=0.5, random_state=cfg.RANDOM_STATE, stratify=y[idx_val]
    )
    print(f"[fusion] val_select={len(idx_val_select)} val_cal={len(idx_val_cal)}", flush=True)

    zero_c_cols = [CONSISTENCY_FEATURE_NAMES.index(c) for c in CONSISTENCY_UNSUPERVISED_COLS]
    i_dim = IMAGE_PCA_DIM + 11  # PCA + image quality features
    torch.manual_seed(cfg.RANDOM_STATE)
    np.random.seed(cfg.RANDOM_STATE)
    model = ReliabilityAwareFusion(
        t_dim=X_T.shape[1], r_dim=X_R.shape[1], c_dim=X_C.shape[1], i_dim=i_dim,
        zero_c_cols=zero_c_cols, branch_dim=32, dropout=0.2,
    )
    # Attach pretrained image branch if available (weakly supervised, frozen)
    img_ckpt_path = cfg.MODELS_DIR / "image_branch.pt"
    if img_ckpt_path.exists():
        img_ckpt = torch.load(img_ckpt_path, map_location="cpu", weights_only=False)
        model.image_branch.load_state_dict(img_ckpt["state_dict"])
        for p in model.image_branch.parameters():
            p.requires_grad = False
        with torch.no_grad():
            model.img_platt_a.fill_(float(img_ckpt["platt_a"]))
            model.img_platt_b.fill_(float(img_ckpt["platt_b"]))
        r_img = float(img_ckpt["r_img"])
        print(f"[fusion] loaded frozen image branch (r_img={r_img:.3f}, Platt a={img_ckpt['platt_a']:.3f}, b={img_ckpt['platt_b']:.3f})", flush=True)
    else:
        r_img = 0.31
        print("[fusion] WARNING: image_branch.pt missing; using random frozen image branch", flush=True)

    X_I_train = np.zeros((len(idx_train), i_dim), dtype="float32")
    X_I_all = np.zeros((len(y), i_dim), dtype="float32")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.FUSION_LR, weight_decay=1e-3)
    pos_weight = torch.tensor((y[idx_train] == 0).sum() / max((y[idx_train] == 1).sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    batch_size = 256
    max_epochs = 18
    patience = 4
    best_state, best_val, best_ep, wait = None, -1.0, 0, 0
    t0 = time.time()

    def predict(indices):
        model.eval()
        with torch.no_grad():
            logit, _ = model(
                torch.from_numpy(X_T[indices]), torch.from_numpy(X_R[indices]),
                torch.from_numpy(X_C[indices]), torch.from_numpy(X_I_all[indices]),
                torch.from_numpy(masks[indices]), torch.from_numpy(quality[indices]),
            )
            return torch.sigmoid(logit).numpy()

    for ep in range(max_epochs):
        model.train()
        tr = idx_train.copy()
        np.random.shuffle(tr)
        for start in range(0, len(tr), batch_size):
            b = tr[start : start + batch_size]
            xt = torch.from_numpy(X_T[b]); xr = torch.from_numpy(X_R[b]); xc = torch.from_numpy(X_C[b])
            xi = torch.from_numpy(X_I_all[b])
            mb = torch.from_numpy(masks[b]); qb = torch.from_numpy(quality[b]).clone()
            yb = torch.from_numpy(y[b].astype("float32"))
            # modality dropout on text / rating / consistency reliability
            md = torch.rand(len(b), 3) > 0.1
            qb[:, :3] = qb[:, :3] * md.float()
            zero_rows = qb.sum(dim=1) == 0
            qb[zero_rows, 0] = torch.from_numpy(quality[b][zero_rows.numpy(), 0])
            out, branches = model(xt, xr, xc, xi, mb, qb)
            loss = loss_fn(out, yb)
            aux_terms = []
            for name, ok in zip(["zt", "zr", "zc"], [md[:, 0], md[:, 1], md[:, 2]]):
                if ok.sum() > 0:
                    aux_terms.append(loss_fn(branches[name][ok], yb[ok]))
            if aux_terms:
                loss = loss + 0.25 * torch.stack(aux_terms).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict(idx_val_select)
        val_pr = average_precision_score(y[idx_val_select], pv)
        print(f"[fusion] epoch {ep+1}/{max_epochs} val_select PR-AUC={val_pr:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if val_pr > best_val:
            best_val, best_ep, wait = float(val_pr), ep + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    p_val_cal_raw = predict(idx_val_cal)
    p_test_raw = predict(idx_test)
    p_val_select_raw = predict(idx_val_select)
    print(f"[fusion] best epoch={best_ep} val_select PR-AUC={best_val:.4f}", flush=True)
    print(f"[fusion] raw val_cal PR-AUC={average_precision_score(y[idx_val_cal], p_val_cal_raw):.4f} test PR-AUC={average_precision_score(y[idx_test], p_test_raw):.4f}", flush=True)

    # Save raw calibrated-set predictions for calibrate.py + checkpoint bundle
    np.savez(
        RAW_PRED_PATH,
        y_val_cal=y[idx_val_cal],
        p_val_cal_raw=p_val_cal_raw.astype("float32"),
        y_test=y[idx_test],
        p_test_raw=p_test_raw.astype("float32"),
        y_val_select=y[idx_val_select],
        p_val_select_raw=p_val_select_raw.astype("float32"),
        idx_val_cal=idx_val_cal,
        idx_test=idx_test,
        idx_val_select=idx_val_select,
    )
    ckpt = {
        "state_dict": model.state_dict(),
        "text_imputer": impT,
        "text_scaler": scT,
        "rating_scaler": scR,
        "consistency_scaler": scC,
        "text_feature_names": TEXT_BASE_COLS + list(NUMERIC_FEATURES) + ["helpful_vote_log"],
        "rating_feature_names": RATING_FEATURE_NAMES,
        "consistency_feature_names": CONSISTENCY_FEATURE_NAMES,
        "consistency_unsupervised_cols": CONSISTENCY_UNSUPERVISED_COLS,
        "image_quality_features": IMAGE_QUALITY_FEATURES,
        "image_pca_dim": IMAGE_PCA_DIM,
        "image_branch_ckpt": str(img_ckpt_path),
        "r_img": r_img,
        "t_dim": int(X_T.shape[1]),
        "r_dim": int(X_R.shape[1]),
        "c_dim": int(X_C.shape[1]),
        "i_dim": int(i_dim),
        "metadata": {
            "model_version": cfg.MODEL_VERSION,
            "training_dataset": "YelpCHI training_data.csv (ground-truth labels; text + rating + c_rs; images absent/masked)",
            "split": {
                "train": int(len(idx_train)),
                "val_select": int(len(idx_val_select)),
                "val_cal": int(len(idx_val_cal)),
                "test": int(len(idx_test)),
            },
            "best_epoch": int(best_ep),
            "val_select_pr_auc": round(float(best_val), 4),
            "modality_weights_softplus": {
                "text": float(torch.nn.functional.softplus(model.w[0]).detach()),
                "rating": float(torch.nn.functional.softplus(model.w[1]).detach()),
                "consistency": float(torch.nn.functional.softplus(model.w[2]).detach()),
                "image_fixed": 1.0,
            },
            "image_reliability_r_img": r_img,
            "protocol_note": (
                "Text/rating/c_rs fusion trained on YelpCHI OOF base text probabilities; image branch weakly supervised "
                "on Amazon image sample proxy labels and frozen; c_ti/c_ir columns are masked and zero-weighted in YelpCHI "
                "training (no image labels), surfaced as evidence flags in review_scores.csv."
            ),
        },
    }
    torch.save(ckpt, cfg.FUSION_MODEL_PATH)
    print(f"[fusion] saved {cfg.FUSION_MODEL_PATH}", flush=True)
    return {"best_epoch": best_ep, "val_select_pr_auc": best_val}


def main() -> None:
    t0 = time.time()
    y_df = pd.read_parquet(cfg.TEXT_FEATURES_PATH)
    y_df = y_df.dropna(subset=["review_text", "label"]).reset_index(drop=True)
    y = y_df["label"].astype(int).to_numpy()
    idx = np.arange(len(y_df))
    idx_train, idx_test = train_test_split(
        idx, test_size=0.15, random_state=cfg.RANDOM_STATE, stratify=y
    )
    idx_train, idx_val = train_test_split(
        idx_train, test_size=0.15 / 0.85, random_state=cfg.RANDOM_STATE, stratify=y[idx_train]
    )

    cache = compute_base_prob_cache(y_df, y, idx_train, idx_val, idx_test)
    img_report = train_image_branch_and_proxy_ablations(y)
    info = train_fusion(y_df, cache)
    summary = {
        "image_branch": {
            "image_reliability_r_img": img_report["image_reliability_r_img"],
            "image_only_oof_metrics": img_report["image_only_oof_metrics"],
            "proxy_ablation_models": [r["model"] for r in img_report["proxy_ablation_rows"]],
        },
        "fusion": info,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (cfg.REPORTS_DIR / "stage4_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[fusion] done", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
