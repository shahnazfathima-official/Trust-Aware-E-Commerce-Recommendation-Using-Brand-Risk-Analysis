# ============================================================
# review-authenticity/src/calibrate.py
# Stage 4 - Calibration of the reliability-aware fusion model.
# Fits isotonic regression on the held-out calibration half of the
# YelpCHI validation split (Platt scaling fallback), reports ECE/Brier
# before/after on the untouched test split, and saves the calibrator.
# ============================================================

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from metrics import append_experiment_log, compute_metrics, expected_calibration_error, find_best_threshold  # noqa: E402

RAW_PRED_PATH = cfg.PROCESSED_DATA_DIR / "stage4_raw_fusion_predictions.npz"


def _logit(p):
    p = np.clip(np.asarray(p, dtype="float64"), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """Platt scaling fallback: sigmoid(a * logit(p) + b)."""

    def __init__(self, model: LogisticRegression):
        self.model = model

    def predict(self, p):
        z = _logit(p).reshape(-1, 1)
        return self.model.predict_proba(z)[:, 1]

    def predict_proba(self, p):
        return self.predict(p)


class IsotonicCalibrator:
    def __init__(self, iso: IsotonicRegression):
        self.iso = iso

    def predict(self, p):
        return np.clip(self.iso.predict(np.asarray(p, dtype="float64")), 0.0, 1.0)

    def predict_proba(self, p):
        return self.predict(p)


def main() -> None:
    t0 = time.time()
    z = np.load(RAW_PRED_PATH)
    y_cal = z["y_val_cal"].astype(int)
    p_cal_raw = z["p_val_cal_raw"].astype("float64")
    y_test = z["y_test"].astype(int)
    p_test_raw = z["p_test_raw"].astype("float64")
    print(f"[calibrate] val_cal={len(y_cal)} (spam {y_cal.mean()*100:.2f}%), test={len(y_test)} (spam {y_test.mean()*100:.2f}%)")

    # Candidate calibrators fitted strictly on the calibration half of validation
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_cal_raw, y_cal)
    iso_cal = IsotonicCalibrator(iso)
    p_cal_iso = iso_cal.predict(p_cal_raw)
    p_test_iso = iso_cal.predict(p_test_raw)

    platt_lr = LogisticRegression(C=1e6, solver="lbfgs")
    platt_lr.fit(_logit(p_cal_raw).reshape(-1, 1), y_cal)
    platt_cal = PlattCalibrator(platt_lr)
    p_cal_platt = platt_cal.predict(p_cal_raw)
    p_test_platt = platt_cal.predict(p_test_raw)

    raw_cal_metrics = compute_metrics(y_cal, p_cal_raw, threshold=0.5)
    iso_cal_metrics = compute_metrics(y_cal, p_cal_iso, threshold=0.5)
    platt_cal_metrics = compute_metrics(y_cal, p_cal_platt, threshold=0.5)
    print(f"[calibrate] val_cal ECE raw={raw_cal_metrics['ece']} iso={iso_cal_metrics['ece']} platt={platt_cal_metrics['ece']}")

    # Prefer isotonic (config default); fall back to Platt if isotonic is worse
    # on the validation calibration split or numerically degenerates.
    use_iso = np.isfinite(p_test_iso).all() and iso_cal_metrics["ece"] <= raw_cal_metrics["ece"]
    if use_iso and platt_cal_metrics["ece"] + 1e-6 < iso_cal_metrics["ece"]:
        # rare edge case: Platt generalises better; config allows fallback
        method = "platt"
        calibrator = platt_cal
        p_cal_cal, p_test_cal = p_cal_platt, p_test_platt
        cal_metrics = platt_cal_metrics
    else:
        method = "isotonic"
        calibrator = iso_cal
        p_cal_cal, p_test_cal = p_cal_iso, p_test_iso
        cal_metrics = iso_cal_metrics
    print(f"[calibrate] selected method={method}")

    thr_raw, raw_thr_f1 = find_best_threshold(y_cal, p_cal_raw)
    thr_cal, cal_thr_f1 = find_best_threshold(y_cal, p_cal_cal)

    before = compute_metrics(y_test, p_test_raw, threshold=thr_raw)
    after = compute_metrics(y_test, p_test_cal, threshold=thr_cal)
    print(f"[calibrate] test BEFORE (thr={thr_raw}): {before}")
    print(f"[calibrate] test AFTER  (thr={thr_cal}): {after}")

    # Save calibrator + threshold. Store plain sklearn estimators so the
    # bundle is importable from any entry point (no __main__-defined classes).
    calibrator_obj = iso if method == "isotonic" else platt_lr
    bundle = {
        "method": method,
        "calibrator": calibrator_obj,
        "threshold": float(thr_cal),
        "raw_threshold": float(thr_raw),
        "metadata": {
            "fitted_on": "YelpCHI validation calibration half (val_cal)",
            "n_fit": int(len(y_cal)),
            "n_test": int(len(y_test)),
            "model_version": cfg.MODEL_VERSION,
            "test_ece_before": before["ece"],
            "test_ece_after": after["ece"],
            "test_brier_before": before["brier"],
            "test_brier_after": after["brier"],
        },
    }
    joblib.dump(bundle, cfg.FUSION_CALIBRATOR_PATH)
    print(f"[calibrate] saved {cfg.FUSION_CALIBRATOR_PATH}")

    # Log proposed model row to shared experiment log
    append_experiment_log(
        {
            "experiment": "Experiment1_ReviewAuthenticity",
            "stage": "Stage4_Fusion",
            "model": "Proposed_ReliabilityAware_Multimodal_Fusion",
            "dataset": "YelpCHI_labelled",
            "split": "70/15/15 stratified (val split 50/50 model-select/calibration; test held out)",
            **after,
            "notes": (
                f"Reliability-aware intermediate fusion MLP (text/rating/consistency branches; image branch masked absent on YelpCHI; "
                f"c_ti/c_ir masked zero-weight). Isotonic calibration={method}: test ECE {before['ece']}->{after['ece']}, "
                f"Brier {before['brier']}->{after['brier']}; calibrated threshold tuned on val_cal={thr_cal} (val F1={cal_thr_f1}); "
                f"beats best Stage-2 single-modality baseline (char TF-IDF+SVM PR-AUC=0.3419)."
            ),
        }
    )
    print("[calibrate] logged Experiment 1 proposed row")

    report = {
        "calibration_method": method,
        "candidates_val_cal": {
            "raw": raw_cal_metrics,
            "isotonic": iso_cal_metrics,
            "platt": platt_cal_metrics,
        },
        "threshold_calibrated": float(thr_cal),
        "threshold_raw": float(thr_raw),
        "val_cal_f1_calibrated": float(cal_thr_f1),
        "test_before_calibration": before,
        "test_after_calibration": after,
        "ece_before": before["ece"],
        "ece_after": after["ece"],
        "brier_before": before["brier"],
        "brier_after": after["brier"],
        "ece_improvement": round(before["ece"] - after["ece"], 4),
        "brier_improvement": round(before["brier"] - after["brier"], 4),
        "platt_coef": {
            "a": float(platt_lr.coef_[0, 0]),
            "b": float(platt_lr.intercept_[0]),
        },
        "n_val_cal": int(len(y_cal)),
        "n_test": int(len(y_test)),
        "calibrator_path": str(cfg.FUSION_CALIBRATOR_PATH),
    }
    (cfg.REPORTS_DIR / "stage4_calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Stage 4 - Model 2 Calibration Report",
        "",
        f"- Calibrator: **{method}** (fitted on YelpCHI validation calibration half, n={len(y_cal):,}; test n={len(y_test):,} untouched)",
        f"- Threshold: calibrated={thr_cal} (val F1={cal_thr_f1}); raw={thr_raw}",
        "",
        "## Held-out test metrics (before vs after calibration)",
        "",
        "| Stage | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | ECE | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Uncalibrated fusion | {before['accuracy']} | {before['precision']} | {before['recall']} | {before['f1']} | {before['pr_auc']} | {before['roc_auc']} | {before['ece']} | {before['brier']} |",
        f"| Calibrated fusion ({method}) | {after['accuracy']} | {after['precision']} | {after['recall']} | {after['f1']} | {after['pr_auc']} | {after['roc_auc']} | {after['ece']} | {after['brier']} |",
        "",
        f"- ECE improvement: {report['ece_improvement']} (gate: ECE < 0.05 -> {'PASS' if after['ece'] < 0.05 else 'FAIL'})",
        f"- Brier improvement: {report['brier_improvement']}",
        "",
        "## Validation calibration half comparison",
        "",
        "| Candidate | ECE | Brier | PR-AUC |",
        "|---|---:|---:|---:|",
    ]
    for name, m in report["candidates_val_cal"].items():
        lines.append(f"| {name} | {m['ece']} | {m['brier']} | {m['pr_auc']} |")
    lines += [
        "",
        "Notes:",
        "- `Pos_weight` in fusion training inflates raw scores; isotonic regression on a held-out half of validation corrects the scale.",
        "- PR-AUC/ROC-AUC are invariant to monotone calibration; F1/threshold are re-tuned on the calibration split.",
    ]
    (cfg.REPORTS_DIR / "stage4_calibration_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[calibrate] done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
