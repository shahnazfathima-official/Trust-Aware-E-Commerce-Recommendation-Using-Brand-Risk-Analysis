# ============================================================
# review-authenticity/src/stage2_leakage_check.py
# Stage 2 gate check - leakage-controlled group splits
#   Re-trains the strongest Stage 2 text baselines with reviewer-grouped
#   and product-grouped 70/15/15 splits (no reviewer/product shared
#   between train/val/test) and logs the results.
# ============================================================

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from train_text_baseline import (  # noqa: E402
    append_experiment_log,
    compute_metrics,
    find_best_threshold,
)


def group_split(df: pd.DataFrame, group_col: str):
    """70/15/15 split with no group overlap across sets."""
    y = df["label"].astype(int).values
    groups = df[group_col].astype(str).values
    idx = np.arange(len(df))

    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=cfg.RANDOM_STATE)
    train_val_pos, test_pos = next(gss_test.split(idx, y, groups=groups))
    train_val_idx = idx[train_val_pos]
    test_idx = idx[test_pos]

    gss_val = GroupShuffleSplit(
        n_splits=1, test_size=0.15 / 0.85, random_state=cfg.RANDOM_STATE
    )
    train_pos, val_pos = next(
        gss_val.split(train_val_idx, y[train_val_idx], groups=groups[train_val_idx])
    )
    return train_val_idx[train_pos], train_val_idx[val_pos], test_idx


def evaluate_char_svc(texts, y, idx_train, idx_val, idx_test, label: str, split_desc: str):
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=5,
        max_features=50000,
        sublinear_tf=True,
        lowercase=True,
    )
    Xtr = vec.fit_transform(texts[idx_train])
    Xva = vec.transform(texts[idx_val])
    Xte = vec.transform(texts[idx_test])
    base = LinearSVC(class_weight="balanced", random_state=cfg.RANDOM_STATE, max_iter=5000)
    try:
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    except TypeError:
        clf = CalibratedClassifierCV(base_estimator=base, method="sigmoid", cv=3)
    clf.fit(Xtr, y[idx_train])
    thr, val_f1 = find_best_threshold(y[idx_val], clf.predict_proba(Xva)[:, 1])
    m = compute_metrics(y[idx_test], clf.predict_proba(Xte)[:, 1], threshold=thr)
    print(f"  [{label}] threshold={thr} (val F1={val_f1}) metrics={m}")
    append_experiment_log(
        {
            "experiment": "Experiment1_ReviewAuthenticity",
            "stage": "Stage2_TextBaseline_GroupCVCheck",
            "model": f"TFIDF_Char_LinearSVC_{label}",
            "dataset": "YelpCHI_labelled",
            "split": split_desc,
            **m,
            "notes": f"Leakage check on {split_desc}; char_wb(3,5) max_features=50k min_df=5 sublinear_tf; class_weight=balanced; sigmoid calibration cv=3; threshold tuned on val={thr} (val F1={val_f1})",
        }
    )
    return {"model": f"TFIDF_Char_LinearSVC_{label}", "threshold": thr, **m}


def evaluate_word_lr(texts, y, idx_train, idx_val, idx_test, label: str, split_desc: str):
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=50000,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
    )
    Xtr = vec.fit_transform(texts[idx_train])
    Xva = vec.transform(texts[idx_val])
    Xte = vec.transform(texts[idx_test])
    clf = LogisticRegression(
        class_weight="balanced", max_iter=2000, solver="liblinear", random_state=cfg.RANDOM_STATE
    )
    clf.fit(Xtr, y[idx_train])
    thr, val_f1 = find_best_threshold(y[idx_val], clf.predict_proba(Xva)[:, 1])
    m = compute_metrics(y[idx_test], clf.predict_proba(Xte)[:, 1], threshold=thr)
    print(f"  [{label}] threshold={thr} (val F1={val_f1}) metrics={m}")
    append_experiment_log(
        {
            "experiment": "Experiment1_ReviewAuthenticity",
            "stage": "Stage2_TextBaseline_GroupCVCheck",
            "model": f"TFIDF_Word_LogisticRegression_{label}",
            "dataset": "YelpCHI_labelled",
            "split": split_desc,
            **m,
            "notes": f"Leakage check on {split_desc}; TF-IDF word(1,2) max_features=50k min_df=3 sublinear_tf; class_weight=balanced; liblinear; threshold tuned on val={thr} (val F1={val_f1})",
        }
    )
    return {"model": f"TFIDF_Word_LogisticRegression_{label}", "threshold": thr, **m}


def main() -> None:
    df = pd.read_parquet(cfg.TEXT_FEATURES_PATH)
    df = df.dropna(subset=["review_text", "label"]).reset_index(drop=True)
    y = df["label"].astype(int).values
    texts = df["review_text"].fillna("").astype(str).values

    all_results = {}
    for group_col, label in [("reviewer_id", "ReviewerGrouped"), ("product_id", "ProductGrouped")]:
        idx_train, idx_val, idx_test = group_split(df, group_col)
        # sanity: no shared groups
        tr_g = set(df[group_col].astype(str).values[idx_train])
        va_g = set(df[group_col].astype(str).values[idx_val])
        te_g = set(df[group_col].astype(str).values[idx_test])
        assert not (tr_g & va_g) and not (tr_g & te_g) and not (va_g & te_g)
        split_desc = (
            f"70/15/15 {group_col.replace('_id','')}-grouped (train={len(idx_train)}, "
            f"val={len(idx_val)}, test={len(idx_test)})"
        )
        print(f"\n=== {label} split: {split_desc} ===")
        print(
            f"  spam rate train={y[idx_train].mean():.3f} val={y[idx_val].mean():.3f} test={y[idx_test].mean():.3f}"
        )
        res = {
            "split": split_desc,
            "train": int(len(idx_train)),
            "val": int(len(idx_val)),
            "test": int(len(idx_test)),
            "spam_rate": {
                "train": round(float(y[idx_train].mean()), 4),
                "val": round(float(y[idx_val].mean()), 4),
                "test": round(float(y[idx_test].mean()), 4),
            },
            "results": [],
        }
        res["results"].append(
            evaluate_char_svc(texts, y, idx_train, idx_val, idx_test, label, split_desc)
        )
        res["results"].append(
            evaluate_word_lr(texts, y, idx_train, idx_val, idx_test, label, split_desc)
        )
        all_results[label] = res

    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.REPORTS_DIR / "stage2_leakage_check.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )

    lines = [
        "# Stage 2 - Leakage-Controlled Group Split Check",
        "",
        "The main Stage 2 baselines use a stratified random 70/15/15 row split.",
        "YelpCHI has only 201 products and 29,446 reviewers; this check re-trains the two",
        "strongest text baselines with **reviewer-grouped** and **product-grouped** splits",
        "so no reviewer or product appears in more than one split.",
        "",
    ]
    for label, res in all_results.items():
        lines.append(f"## {label}")
        lines.append("")
        lines.append(f"Split: {res['split']}")
        lines.append("")
        lines.append(f"Spam rate: {res['spam_rate']}")
        lines.append("")
        lines.append("| Model | Threshold | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in res["results"]:
            lines.append(
                f"| {r['model']} | {r['threshold']} | {r['accuracy']} | {r['precision']} | "
                f"{r['recall']} | {r['f1']} | {r['pr_auc']} | {r['roc_auc']} | {r['ece']} | {r['brier']} |"
            )
        lines.append("")
    lines.append("## Notes")
    lines.append("- Thresholds were tuned on the validation split only; metrics are on the held-out test split.")
    lines.append("- Grouped splits are not stratified, so test spam rate can differ slightly from the ~13.2% base rate.")
    lines.append("- Results are also appended to `phase2_eval/reports/experiment_log.csv` under stage `Stage2_TextBaseline_GroupCVCheck`.")
    (cfg.REPORTS_DIR / "stage2_leakage_check.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {cfg.REPORTS_DIR / 'stage2_leakage_check.md'}")


if __name__ == "__main__":
    main()
