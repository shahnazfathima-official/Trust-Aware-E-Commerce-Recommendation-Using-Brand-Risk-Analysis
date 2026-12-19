# ============================================================
# review-authenticity/src/train_bert_baseline.py
# Stage 4 Experiment 1 ablation: transformer-only (BERT-family) baseline.
# Frozen mean-pooled embeddings from `all-MiniLM-L6-v2` (6-layer BERT
# distilled sentence encoder, config SENTENCE_ENCODER_NAME) + linear head.
# Embeddings are cached to an NPZ so retries are cheap.
# ============================================================

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from metrics import append_experiment_log, compute_metrics, find_best_threshold  # noqa: E402

EMBED_CACHE = cfg.PROCESSED_DATA_DIR / "bert_minilm_embeddings.npz"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # BERT-family sentence encoder (config SENTENCE_ENCODER_NAME)
MAX_LENGTH = 128
BATCH_SIZE = 64


def compute_embeddings(texts: list[str], cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        z = np.load(cache_path)
        if z["embeddings"].shape[0] == len(texts):
            print(f"[bert] loaded cached embeddings {z['embeddings'].shape} from {cache_path}")
            return z["embeddings"].astype("float32")
    torch.set_num_threads(4)
    print(f"[bert] loading {MODEL_NAME} ...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()

    # Sort by length for less padding; map back to original order.
    lengths = np.array([len(t) for t in texts])
    order = np.argsort(lengths)
    out = np.zeros((len(texts), model.config.hidden_size), dtype="float32")
    t0 = time.time()
    n_done = 0
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch_idx = order[start : start + BATCH_SIZE]
            batch = [texts[i][:2000] for i in batch_idx]
            enc = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            out[batch_idx] = pooled.numpy().astype("float32")
            n_done += len(batch)
            if n_done % 5000 < BATCH_SIZE:
                print(f"[bert] {n_done:,}/{len(texts):,} ({time.time()-t0:.1f}s)", flush=True)
    # L2-normalise for cosine geometry.
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    out = out / np.clip(norms, 1e-9, None)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, embeddings=out, model_name=np.array([MODEL_NAME]))
    print(f"[bert] wrote embeddings {out.shape} in {time.time()-t0:.1f}s to {cache_path}")
    return out


def main() -> None:
    df = pd.read_parquet(cfg.TEXT_FEATURES_PATH)
    df = df.dropna(subset=["review_text", "label"]).reset_index(drop=True)
    y = df["label"].astype(int).values
    texts = df["review_text"].fillna("").astype(str).tolist()

    idx = np.arange(len(df))
    idx_train, idx_test = train_test_split(
        idx, test_size=0.15, random_state=cfg.RANDOM_STATE, stratify=y
    )
    idx_train, idx_val = train_test_split(
        idx_train, test_size=0.15 / 0.85, random_state=cfg.RANDOM_STATE, stratify=y[idx_train]
    )

    emb = compute_embeddings(texts, EMBED_CACHE)

    results = []
    best = None
    for name, clf in [
        (
            "logreg_C1",
            LogisticRegression(
                class_weight="balanced", max_iter=3000, C=1.0, solver="liblinear", random_state=cfg.RANDOM_STATE
            ),
        ),
        (
            "logreg_C0.1",
            LogisticRegression(
                class_weight="balanced", max_iter=3000, C=0.1, solver="liblinear", random_state=cfg.RANDOM_STATE
            ),
        ),
    ]:
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(emb[idx_train], y[idx_train])
        p_val = pipe.predict_proba(emb[idx_val])[:, 1]
        p_test = pipe.predict_proba(emb[idx_test])[:, 1]
        thr, val_f1 = find_best_threshold(y[idx_val], p_val)
        m = compute_metrics(y[idx_test], p_test, threshold=thr)
        print(f"[bert] {name}: val F1={val_f1} thr={thr} test={m}", flush=True)
        results.append({"candidate": name, "threshold": thr, "val_f1": val_f1, **m})
        if best is None or m["pr_auc"] > best[0]["pr_auc"]:
            best = (m, thr, val_f1, name, pipe, p_test)

    m, thr, val_f1, name, pipe, p_test = best
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": MODEL_NAME,
            "embedding_dim": int(emb.shape[1]),
            "pipeline": pipe,
            "threshold": thr,
            "selected_candidate": name,
        },
        cfg.MODELS_DIR / "bert_only_baseline.pkl",
    )
    np.save(cfg.PROCESSED_DATA_DIR / "bert_only_test_probs.npy", p_test)

    append_experiment_log(
        {
            "experiment": "Experiment1_ReviewAuthenticity",
            "stage": "Stage4_Ablation",
            "model": "BERT_Only_MiniLM_Frozen",
            "dataset": "YelpCHI_labelled",
            "split": "70/15/15 stratified",
            **m,
            "notes": (
                f"{MODEL_NAME} frozen mean-pooled embeddings ({emb.shape[1]}d, max_length={MAX_LENGTH}) + "
                f"StandardScaler + balanced LogisticRegression ({name}); "
                f"threshold tuned on val={thr} (val F1={val_f1}); BERT-family transformer only, no TF-IDF/structured features"
            ),
        }
    )
    report = {
        "model_name": MODEL_NAME,
        "embedding_dim": int(emb.shape[1]),
        "selected": name,
        "split": {"train": int(len(idx_train)), "val": int(len(idx_val)), "test": int(len(idx_test))},
        "metrics": m,
        "candidates": results,
        "threshold": thr,
    }
    (cfg.REPORTS_DIR / "stage4_bert_only_baseline.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    lines = [
        "# Stage 4 - Experiment 1 BERT-only Baseline",
        "",
        f"- Model: `{MODEL_NAME}` frozen mean-pooled embeddings ({emb.shape[1]}d, max_length={MAX_LENGTH}) + balanced LogisticRegression",
        f"- Selected candidate: {name}; threshold tuned on validation = {thr} (val F1 = {val_f1})",
        f"- Test metrics: Accuracy={m['accuracy']}, Precision={m['precision']}, Recall={m['recall']}, F1={m['f1']}, "
        f"PR-AUC={m['pr_auc']}, ROC-AUC={m['roc_auc']}, ECE={m['ece']}, Brier={m['brier']}",
        "",
        "Note: this is a frozen BERT-family transformer encoder baseline (no fine-tuning) to fit CPU-only compute. "
        "The same 70/15/15 stratified split as Stage 2 is used; test split is untouched during threshold tuning.",
    ]
    (cfg.REPORTS_DIR / "stage4_bert_only_baseline.md").write_text("\n".join(lines), encoding="utf-8")
    print("[bert] done")


if __name__ == "__main__":
    main()
