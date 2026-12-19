# ============================================================
# review-authenticity/src/train_text_baseline.py
# Stage 2 - Text-Only Review Authenticity Baselines
# Trains on YelpCHI labelled data (stratified 70/15/15 split) and logs
# metrics to phase2_eval/reports/experiment_log.csv.
# ============================================================

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def find_best_threshold(y_true, y_prob, metric: str = "f1") -> tuple[float, float]:
    """Choose a probability threshold on the validation split (no test leakage)."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    best_thr, best_score = 0.5, -1.0
    for thr in np.linspace(0.02, 0.98, 97):
        y_pred = (y_prob >= thr).astype(int)
        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        else:
            score = accuracy_score(y_true, y_pred)
        if score > best_score:
            best_score, best_thr = float(score), float(round(thr, 3))
    return best_thr, float(round(best_score, 4))
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from features_text import NUMERIC_FEATURES  # noqa: E402


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

def expected_calibration_error(y_true, y_prob, n_bins: int = None) -> float:
    n_bins = n_bins or cfg.ECE_NUM_BINS
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        n = mask.sum()
        if n == 0:
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        ece += (n / len(y_true)) * abs(acc - conf)
    return float(ece)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "ece": round(float(expected_calibration_error(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


# ------------------------------------------------------------
# Experiment log
# ------------------------------------------------------------

LOG_COLUMNS = [
    "experiment",
    "stage",
    "model",
    "dataset",
    "split",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
    "ece",
    "brier",
    "notes",
]


def append_experiment_log(row: dict) -> None:
    cfg.LOG_PATH = cfg.WORKSPACE_ROOT / "phase2_eval" / "reports" / "experiment_log.csv"
    cfg.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if cfg.LOG_PATH.exists():
        log_df = pd.read_csv(cfg.LOG_PATH)
        if list(log_df.columns) != LOG_COLUMNS:
            log_df = pd.DataFrame(columns=LOG_COLUMNS)
    else:
        log_df = pd.DataFrame(columns=LOG_COLUMNS)
    # Idempotent: replace an existing row for the same experiment/stage/model
    same = (
        (log_df["experiment"] == row["experiment"])
        & (log_df["stage"] == row["stage"])
        & (log_df["model"] == row["model"])
    )
    log_df = log_df.loc[~same]
    log_df = pd.concat([log_df, pd.DataFrame([row], columns=LOG_COLUMNS)], ignore_index=True)
    log_df.to_csv(cfg.LOG_PATH, index=False)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 text-only authenticity baselines")
    parser.add_argument("--no-char", action="store_true", help="skip char TF-IDF model")
    args = parser.parse_args()

    if not cfg.TEXT_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"{cfg.TEXT_FEATURES_PATH} not found. Run features_text.py --dataset yelp first."
        )

    df = pd.read_parquet(cfg.TEXT_FEATURES_PATH)
    df = df.dropna(subset=["review_text", "label"]).reset_index(drop=True)
    y = df["label"].astype(int).values
    texts = df["review_text"].fillna("").astype(str).values

    # Stratified 70/15/15 split (explicit indices so text + numeric features stay aligned)
    idx = np.arange(len(df))
    idx_train, idx_test = train_test_split(
        idx, test_size=0.15, random_state=cfg.RANDOM_STATE, stratify=y
    )
    idx_train, idx_val = train_test_split(
        idx_train, test_size=0.15 / 0.85, random_state=cfg.RANDOM_STATE, stratify=y[idx_train]
    )

    X_train_txt = texts[idx_train]
    X_val_txt = texts[idx_val]
    X_test_txt = texts[idx_test]
    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]

    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    X_num = df[num_cols]
    X_train_num = X_num.iloc[idx_train].values
    X_test_num = X_num.iloc[idx_test].values
    print(
        f"Aligned split: train={len(y_train):,}, val={len(y_val):,}, test={len(y_test):,} "
        f"(spam rate train={y_train.mean():.3f}, test={y_test.mean():.3f})"
    )

    models_to_save = {}
    results = []

    # --------------------------------------------------------
    # Baseline A: TF-IDF word (1,2) + calibrated LinearSVC
    # --------------------------------------------------------
    print("\nTraining A: TF-IDF word(1,2) + calibrated LinearSVC ...")
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=50000,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
    )
    Xtr = word_vec.fit_transform(X_train_txt)
    Xva = word_vec.transform(X_val_txt)
    Xte = word_vec.transform(X_test_txt)
    print(f"  TF-IDF word shape: {Xtr.shape}")

    base_svc = LinearSVC(
        class_weight="balanced", random_state=cfg.RANDOM_STATE, max_iter=5000
    )
    try:
        clf_svc = CalibratedClassifierCV(base_svc, method="sigmoid", cv=3)
    except TypeError:
        clf_svc = CalibratedClassifierCV(base_estimator=base_svc, method="sigmoid", cv=3)
    clf_svc.fit(Xtr, y_train)
    prob_svc_val = clf_svc.predict_proba(Xva)[:, 1]
    thr_svc, val_f1_svc = find_best_threshold(y_val, prob_svc_val)
    prob_svc = clf_svc.predict_proba(Xte)[:, 1]
    m_svc = compute_metrics(y_test, prob_svc, threshold=thr_svc)
    print(f"  val best threshold={thr_svc} (val F1={val_f1_svc})")
    print("  metrics:", m_svc)
    results.append(("tfidf_word_linear_svc_calibrated", m_svc, "TF-IDF word(1,2), 50k feats, balanced LinearSVC + sigmoid calibration (cv=3)", thr_svc))
    models_to_save["tfidf_word_linear_svc_calibrated"] = {
        "vectorizer": word_vec,
        "classifier": clf_svc,
        "threshold": thr_svc,
    }
    append_experiment_log(
        {
            "experiment": "Experiment1_ReviewAuthenticity",
            "stage": "Stage2_TextBaseline",
            "model": "TFIDF_Word_LinearSVC_Calibrated",
            "dataset": "YelpCHI_labelled",
            "split": "70/15/15 stratified",
            **m_svc,
            "notes": f"TF-IDF word(1,2) max_features=50k min_df=3 sublinear_tf; class_weight=balanced; sigmoid calibration cv=3; threshold tuned on val={thr_svc} (val F1={val_f1_svc})",
        }
    )

    # --------------------------------------------------------
    # Baseline B: TF-IDF word (1,2) + Logistic Regression
    # --------------------------------------------------------
    print("\nTraining B: TF-IDF word(1,2) + LogisticRegression ...")
    lr = LogisticRegression(
        class_weight="balanced", max_iter=2000, solver="liblinear", random_state=cfg.RANDOM_STATE
    )
    lr.fit(Xtr, y_train)
    prob_lr_val = lr.predict_proba(Xva)[:, 1]
    thr_lr, val_f1_lr = find_best_threshold(y_val, prob_lr_val)
    prob_lr = lr.predict_proba(Xte)[:, 1]
    m_lr = compute_metrics(y_test, prob_lr, threshold=thr_lr)
    print(f"  val best threshold={thr_lr} (val F1={val_f1_lr})")
    print("  metrics:", m_lr)
    results.append(("tfidf_word_logreg", m_lr, "TF-IDF word(1,2), balanced LogisticRegression (liblinear)", thr_lr))
    models_to_save["tfidf_word_logreg"] = {"vectorizer": word_vec, "classifier": lr, "threshold": thr_lr}
    append_experiment_log(
        {
            "experiment": "Experiment1_ReviewAuthenticity",
            "stage": "Stage2_TextBaseline",
            "model": "TFIDF_Word_LogisticRegression",
            "dataset": "YelpCHI_labelled",
            "split": "70/15/15 stratified",
            **m_lr,
            "notes": f"TF-IDF word(1,2) max_features=50k min_df=3 sublinear_tf; class_weight=balanced; liblinear; threshold tuned on val={thr_lr} (val F1={val_f1_lr})",
        }
    )

    # --------------------------------------------------------
    # Baseline C: Structural + VADER features + Logistic Regression
    # --------------------------------------------------------
    print("\nTraining C: Structured text/lexicon features + LogisticRegression ...")
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    solver="liblinear",
                    random_state=cfg.RANDOM_STATE,
                ),
            ),
        ]
    )
    num_pipe.fit(X_train_num, y_train)
    X_val_num = X_num.iloc[idx_val].values
    prob_num_val = num_pipe.predict_proba(X_val_num)[:, 1]
    thr_num, val_f1_num = find_best_threshold(y_val, prob_num_val)
    prob_num = num_pipe.predict_proba(X_test_num)[:, 1]
    m_num = compute_metrics(y_test, prob_num, threshold=thr_num)
    print(f"  val best threshold={thr_num} (val F1={val_f1_num})")
    print("  metrics:", m_num)
    results.append(("structured_vader_logreg", m_num, "Structural + VADER + aspect features, LogReg", thr_num))
    models_to_save["structured_vader_logreg"] = {
        "feature_columns": num_cols,
        "pipeline": num_pipe,
        "threshold": thr_num,
    }
    append_experiment_log(
        {
            "experiment": "Experiment1_ReviewAuthenticity",
            "stage": "Stage2_TextBaseline",
            "model": "Structured_VADER_LogisticRegression",
            "dataset": "YelpCHI_labelled",
            "split": "70/15/15 stratified",
            **m_num,
            "notes": f"Structural/VADER/aspect features only (no TF-IDF); median impute + standardise + balanced LogReg; threshold tuned on val={thr_num} (val F1={val_f1_num})",
        }
    )

    # --------------------------------------------------------
    # Baseline D (optional): char TF-IDF + calibrated LinearSVC
    # --------------------------------------------------------
    if not args.no_char:
        print("\nTraining D: TF-IDF char_wb(3,5) + calibrated LinearSVC ...")
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=5,
            max_features=50000,
            sublinear_tf=True,
            lowercase=True,
        )
        Xtr_c = char_vec.fit_transform(X_train_txt)
        Xva_c = char_vec.transform(X_val_txt)
        Xte_c = char_vec.transform(X_test_txt)
        print(f"  TF-IDF char shape: {Xtr_c.shape}")
        base_svc_c = LinearSVC(
            class_weight="balanced", random_state=cfg.RANDOM_STATE, max_iter=5000
        )
        try:
            clf_svc_c = CalibratedClassifierCV(base_svc_c, method="sigmoid", cv=3)
        except TypeError:
            clf_svc_c = CalibratedClassifierCV(base_estimator=base_svc_c, method="sigmoid", cv=3)
        clf_svc_c.fit(Xtr_c, y_train)
        prob_svc_c_val = clf_svc_c.predict_proba(Xva_c)[:, 1]
        thr_svc_c, val_f1_svc_c = find_best_threshold(y_val, prob_svc_c_val)
        prob_svc_c = clf_svc_c.predict_proba(Xte_c)[:, 1]
        m_svc_c = compute_metrics(y_test, prob_svc_c, threshold=thr_svc_c)
        print(f"  val best threshold={thr_svc_c} (val F1={val_f1_svc_c})")
        print("  metrics:", m_svc_c)
        results.append(("tfidf_char_linear_svc_calibrated", m_svc_c, "TF-IDF char_wb(3,5) + calibrated LinearSVC", thr_svc_c))
        models_to_save["tfidf_char_linear_svc_calibrated"] = {
            "vectorizer": char_vec,
            "classifier": clf_svc_c,
            "threshold": thr_svc_c,
        }
        append_experiment_log(
            {
                "experiment": "Experiment1_ReviewAuthenticity",
                "stage": "Stage2_TextBaseline",
                "model": "TFIDF_Char_LinearSVC_Calibrated",
                "dataset": "YelpCHI_labelled",
                "split": "70/15/15 stratified",
                **m_svc_c,
                "notes": f"TF-IDF char_wb(3,5) max_features=50k min_df=5 sublinear_tf; class_weight=balanced; sigmoid calibration cv=3; threshold tuned on val={thr_svc_c} (val F1={val_f1_svc_c})",
            }
        )

    # --------------------------------------------------------
    # Save artifacts + reports
    # --------------------------------------------------------
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "models": models_to_save,
            "metadata": {
                "dataset": "YelpCHI training_data.csv (labelled)",
                "split": {"train": int(len(y_train)), "val": int(len(y_val)), "test": int(len(y_test))},
                "random_state": cfg.RANDOM_STATE,
                "numeric_feature_columns": num_cols,
                "threshold": 0.5,
            },
        },
        cfg.TEXT_BASELINE_MODEL_PATH,
    )
    print(f"\nSaved model bundle: {cfg.TEXT_BASELINE_MODEL_PATH}")

    report_rows = [
        {
            "model": name,
            **metrics,
            "threshold": thr,
            "description": desc,
        }
        for name, metrics, desc, thr in results
    ]
    report_df = pd.DataFrame(report_rows)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(cfg.REPORTS_DIR / "stage2_text_baseline_metrics.csv", index=False)
    (cfg.REPORTS_DIR / "stage2_text_baseline_metrics.json").write_text(
        json.dumps(
            {
                "split": {"train": int(len(y_train)), "val": int(len(y_val)), "test": int(len(y_test))},
                "results": report_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Stage 2 - Text-Only Authenticity Baselines",
        "",
        f"Dataset: YelpCHI labelled (`training_data.csv`), {len(df):,} rows / {int(y.sum()):,} spam ({y.mean()*100:.2f}%)",
        f"Split: train={len(y_train):,}, val={len(y_val):,}, test={len(y_test):,} (stratified, seed={cfg.RANDOM_STATE})",
        "",
        "| Model | Threshold | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report_rows:
        lines.append(
            f"| {r['model']} | {r['threshold']} | {r['accuracy']} | {r['precision']} | {r['recall']} | {r['f1']} | "
            f"{r['pr_auc']} | {r['roc_auc']} | {r['ece']} | {r['brier']} |"
        )
    lines += [
        "",
        "## Notes",
        "- Class imbalance handled with `class_weight='balanced'`; spam rate is ~13.2%.",
        "- Sentiment is computed with VADER as the trained-transformer-free baseline (DistilBERT/SBERT can be added later when PyTorch/Transformers are available).",
        "- `testing_data.csv` has no labels and was not used for supervised evaluation.",
        "- Probability thresholds were tuned on the validation split (max F1); all reported metrics are on the held-out test split.",
        "- Probability quality (ECE/Brier) is reported as-is; calibration refinement is planned in Stage 4.",
    ]
    (cfg.REPORTS_DIR / "stage2_text_baseline.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote reports to {cfg.REPORTS_DIR}")
    print(report_df.to_string(index=False))


if __name__ == "__main__":
    main()
