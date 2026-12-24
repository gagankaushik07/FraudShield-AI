
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
)


# ============================================================
# FRAUDSHIELD AI
# STEP 41 — PLATT CALIBRATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "artifacts/predictions/"
    "xgboost_validation_predictions.parquet"
)

OUTPUT_DIR = ROOT / "artifacts/calibration"

CALIBRATOR_FILE = (
    OUTPUT_DIR / "xgboost_eta005_platt.joblib"
)

PREDICTION_FILE = (
    ROOT / "artifacts/predictions/"
    "xgboost_eta005_calibrated_validation.parquet"
)

REPORT_FILE = (
    ROOT / "research/experiments/"
    "xgboost_eta005_calibration.json"
)

EXPECTED_ROWS = 943_289
EXPECTED_FRAUD = 560

FIT_START = 324
FIT_END = 350

THRESHOLD_START = 351
THRESHOLD_END = 377

EPSILON = 1e-7
ECE_BINS = 15


# ============================================================
# 1. LOAD VALIDATION PREDICTIONS
# ============================================================

def load_predictions():

    print("\nSTEP 1: LOADING VALIDATION PREDICTIONS")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    table = pq.read_table(
        INPUT_FILE,
        columns=[
            "edge_id",
            "step",
            "isFraud",
            "xgb_eta005_probability",
        ],
    )

    edge_ids = table["edge_id"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    steps = table["step"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    labels = table["isFraud"].to_numpy(
        zero_copy_only=False
    ).astype(np.int8)

    scores = table["xgb_eta005_probability"].to_numpy(
        zero_copy_only=False
    ).astype(np.float64)

    if len(labels) != EXPECTED_ROWS:
        raise RuntimeError("Validation row count mismatch.")

    if int(np.count_nonzero(labels == 1)) != EXPECTED_FRAUD:
        raise RuntimeError("Validation fraud count mismatch.")

    if len(np.unique(edge_ids)) != EXPECTED_ROWS:
        raise RuntimeError("Duplicate edge IDs detected.")

    if not np.isfinite(scores).all():
        raise RuntimeError("Non-finite probability detected.")

    if np.any((scores < 0) | (scores > 1)):
        raise RuntimeError("Invalid probability outside [0,1].")

    if np.any((steps < 324) | (steps > 377)):
        raise RuntimeError("Unexpected validation simulation step.")

    calibration_mask = (
        (steps >= FIT_START)
        & (steps <= FIT_END)
    )

    threshold_mask = (
        (steps >= THRESHOLD_START)
        & (steps <= THRESHOLD_END)
    )

    if np.any(calibration_mask & threshold_mask):
        raise RuntimeError("Calibration/threshold data overlap.")

    if not np.all(calibration_mask | threshold_mask):
        raise RuntimeError("Some validation rows are unassigned.")

    print(f"Validation rows: {len(labels):,}")
    print(f"Total fraud cases: {int(labels.sum()):,}")

    for name, mask in [
        ("Calibration fitting", calibration_mask),
        ("Threshold selection", threshold_mask),
    ]:

        count = int(mask.sum())
        fraud = int(labels[mask].sum())

        print(
            f"{name}: rows={count:,} | "
            f"fraud={fraud:,} | "
            f"fraud_rate={fraud / count:.6%}"
        )

        if fraud == 0 or fraud == count:
            raise RuntimeError(
                f"{name} must contain both classes."
            )

    print("Unique transaction IDs: PASS")
    print("Probability validity: PASS")
    print("Chronological partitioning: PASS")

    return edge_ids, steps, labels, scores, calibration_mask, threshold_mask


# ============================================================
# 2. PROBABILITY TRANSFORMATION
# ============================================================

def probability_logit(probabilities):

    clipped = np.clip(
        probabilities,
        EPSILON,
        1.0 - EPSILON,
    )

    return np.log(
        clipped / (1.0 - clipped)
    ).reshape(-1, 1)


# ============================================================
# 3. CALIBRATION QUALITY METRICS
# ============================================================

def expected_calibration_error(labels, probabilities):

    order = np.argsort(probabilities)

    groups = np.array_split(
        order,
        min(ECE_BINS, len(order)),
    )

    ece = 0.0
    details = []

    for indices in groups:

        if len(indices) == 0:
            continue

        confidence = float(
            probabilities[indices].mean()
        )

        observed_rate = float(
            labels[indices].mean()
        )

        fraction = len(indices) / len(labels)

        ece += fraction * abs(
            observed_rate - confidence
        )

        details.append({
            "count": int(len(indices)),
            "mean_predicted_probability": confidence,
            "observed_fraud_rate": observed_rate,
        })

    return float(ece), details


def probability_metrics(labels, probabilities):

    ece, reliability = expected_calibration_error(
        labels,
        probabilities,
    )

    return {
        "rows": int(len(labels)),
        "fraud_cases": int(labels.sum()),
        "fraud_prevalence": float(labels.mean()),
        "average_precision_pr_auc": float(
            average_precision_score(
                labels,
                probabilities,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                labels,
                probabilities,
            )
        ),
        "brier_score": float(
            brier_score_loss(
                labels,
                probabilities,
            )
        ),
        "log_loss": float(
            log_loss(
                labels,
                probabilities,
                labels=[0, 1],
            )
        ),
        "expected_calibration_error_15_bins": ece,
        "reliability_bins": reliability,
    }


# ============================================================
# 4. FIT PLATT CALIBRATOR
# ============================================================

def fit_calibrator(labels, scores, calibration_mask):

    print("\nSTEP 2: FITTING PLATT CALIBRATOR")
    print("=" * 70)

    x_fit = probability_logit(
        scores[calibration_mask]
    )

    y_fit = labels[calibration_mask]

    calibrator = LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=2000,
        random_state=42,
    )

    calibrator.fit(
        x_fit,
        y_fit,
    )

    fitted = calibrator.predict_proba(
        x_fit
    )[:, 1]

    if not np.isfinite(fitted).all():
        raise RuntimeError("Invalid calibration predictions.")

    if calibrator.coef_[0, 0] <= 0:
        raise RuntimeError(
            "Platt calibrator has a non-positive slope. "
            "Investigate before accepting calibration."
        )

    print(f"Calibration rows: {len(y_fit):,}")
    print(f"Calibration fraud cases: {int(y_fit.sum()):,}")
    print(f"Coefficient: {calibrator.coef_[0, 0]:.8f}")
    print(f"Intercept: {calibrator.intercept_[0]:.8f}")
    print("Calibration fitting: PASS")

    original_metrics = probability_metrics(
        y_fit,
        scores[calibration_mask],
    )

    calibrated_metrics = probability_metrics(
        y_fit,
        fitted,
    )

    print("\nCALIBRATION FIT SUBSET")
    print("-" * 70)

    print(
        f"Original Brier score: "
        f"{original_metrics['brier_score']:.8f}"
    )

    print(
        f"Calibrated Brier score: "
        f"{calibrated_metrics['brier_score']:.8f}"
    )

    print(
        f"Original log loss: "
        f"{original_metrics['log_loss']:.8f}"
    )

    print(
        f"Calibrated log loss: "
        f"{calibrated_metrics['log_loss']:.8f}"
    )

    return calibrator, original_metrics, calibrated_metrics


# ============================================================
# 5. APPLY CALIBRATOR TO VALIDATION DATA
# ============================================================

def apply_calibrator(calibrator, scores):

    print("\nSTEP 3: APPLYING CALIBRATOR")
    print("=" * 70)

    calibrated = calibrator.predict_proba(
        probability_logit(scores)
    )[:, 1]

    calibrated = calibrated.astype(np.float64)

    if not np.isfinite(calibrated).all():
        raise RuntimeError("Non-finite calibrated probabilities.")

    if np.any((calibrated < 0) | (calibrated > 1)):
        raise RuntimeError("Calibrated probability range invalid.")

    print(f"Predictions transformed: {len(calibrated):,}")
    print(
        f"Minimum calibrated probability: "
        f"{calibrated.min():.8f}"
    )
    print(
        f"Maximum calibrated probability: "
        f"{calibrated.max():.8f}"
    )
    print("Calibrated predictions: PASS")

    return calibrated


# ============================================================
# 6. SELECT THRESHOLD ON LATER VALIDATION PERIOD
# ============================================================

def confusion_metrics(labels, probabilities, threshold):

    predicted = probabilities >= threshold
    actual = labels == 1

    tp = int(np.count_nonzero(actual & predicted))
    fp = int(np.count_nonzero(~actual & predicted))
    tn = int(np.count_nonzero(~actual & ~predicted))
    fn = int(np.count_nonzero(actual & ~predicted))

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "threshold": float(threshold),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def select_operating_threshold(
    labels,
    calibrated,
    threshold_mask,
):

    print("\nSTEP 4: SELECTING OPERATING THRESHOLD")
    print("=" * 70)

    y = labels[threshold_mask]
    probabilities = calibrated[threshold_mask]

    original_scores = None

    precision, recall, thresholds = precision_recall_curve(
        y,
        probabilities,
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(
            precision[:-1] + recall[:-1],
            1e-15,
        )
    )

    best_index = int(np.argmax(f1_values))

    best_threshold = float(
        thresholds[best_index]
    )

    best_f1 = confusion_metrics(
        y,
        probabilities,
        best_threshold,
    )

    # Also calculate precision-constrained operating points.
    constrained = {}

    for target_precision in [0.50, 0.70, 0.80]:

        eligible = np.flatnonzero(
            precision[:-1] >= target_precision
        )

        if len(eligible) == 0:
            constrained[str(target_precision)] = None
            continue

        selected = eligible[
            np.argmax(recall[eligible])
        ]

        threshold = float(
            thresholds[selected]
        )

        constrained[str(target_precision)] = (
            confusion_metrics(
                y,
                probabilities,
                threshold,
            )
        )

    print(
        f"Threshold-selection rows: {len(y):,}"
    )

    print(
        f"Fraud cases: {int(y.sum()):,}"
    )

    print("\nBEST F1 OPERATING POINT")
    print("-" * 70)

    for key, value in best_f1.items():
        print(f"{key}: {value}")

    print("\nPRECISION-CONSTRAINED OPTIONS")
    print("-" * 70)

    for target, result in constrained.items():

        print(f"Required precision: {float(target):.0%}")

        if result is None:
            print("  Not achieved.")
            continue

        print(
            f"  Threshold={result['threshold']:.8f} | "
            f"Precision={result['precision']:.4f} | "
            f"Recall={result['recall']:.4f} | "
            f"F1={result['f1']:.4f}"
        )

    return {
        "threshold_selection_steps": [
            THRESHOLD_START,
            THRESHOLD_END,
        ],
        "selection_rows": int(len(y)),
        "selection_fraud_cases": int(y.sum()),
        "best_f1_operating_point": best_f1,
        "precision_constrained_options": constrained,
    }


# ============================================================
# 7. SAVE CALIBRATED VALIDATION PREDICTIONS
# ============================================================

def save_predictions(
    edge_ids,
    steps,
    labels,
    original_scores,
    calibrated,
):

    print("\nSTEP 5: SAVING CALIBRATED PREDICTIONS")
    print("=" * 70)

    table = pa.table({
        "edge_id": edge_ids,
        "step": steps,
        "isFraud": labels,
        "xgb_eta005_probability": original_scores.astype(
            np.float32
        ),
        "xgb_eta005_calibrated_probability": calibrated.astype(
            np.float32
        ),
    })

    PREDICTION_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pq.write_table(
        table,
        PREDICTION_FILE,
        compression="zstd",
    )

    print(f"Rows saved: {table.num_rows:,}")
    print(
        f"Output: {PREDICTION_FILE.relative_to(ROOT)}"
    )

    return table.num_rows


# ============================================================
# 8. SAVE CALIBRATION ARTIFACTS
# ============================================================

def save_artifacts(
    calibrator,
    original_metrics,
    calibrated_metrics,
    threshold_result,
    all_calibrated_metrics,
    prediction_rows,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        calibrator,
        CALIBRATOR_FILE,
    )

    report = {
        "project": "FraudShield AI",
        "experiment": "XGBoost eta 0.05 Platt calibration",
        "method": "Platt scaling",
        "base_model": "xgboost_eta_005.json",

        "validation_rows": EXPECTED_ROWS,
        "validation_fraud_cases": EXPECTED_FRAUD,

        "calibration_fit_period": {
            "steps": [FIT_START, FIT_END],
            "rows": 480_328,
            "fraud_cases": 258,
        },

        "threshold_selection_period": {
            "steps": [THRESHOLD_START, THRESHOLD_END],
            "rows": 462_961,
            "fraud_cases": 302,
        },

        "calibrator": {
            "coefficient": float(calibrator.coef_[0, 0]),
            "intercept": float(calibrator.intercept_[0]),
            "method": "Logistic regression on the base-score logit",
        },

        "calibration_fit_metrics_before": original_metrics,
        "calibration_fit_metrics_after": calibrated_metrics,

        "full_validation_descriptive_metrics_after": (
            all_calibrated_metrics
        ),

        "operating_threshold": threshold_result,

        "prediction_rows_saved": prediction_rows,

        "test_data_used": False,

        "limitations": [
            "The calibration fitting and threshold selection use different chronological validation periods.",
            "The base XGBoost model was previously selected using validation data.",
            "Validation contains only 560 fraud cases.",
            "The later test period has a different fraud prevalence.",
            "Calibration quality may change under temporal prevalence or concept drift.",
            "The frozen threshold must be assessed without adjustment on the final test set.",
        ],
    }

    with REPORT_FILE.open("w") as f:
        json.dump(report, f, indent=2)

    print(f"Calibrator: {CALIBRATOR_FILE.relative_to(ROOT)}")
    print(f"Report: {REPORT_FILE.relative_to(ROOT)}")

    print("Calibration artifacts saved: PASS")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FRAUDSHIELD AI")
    print("XGBOOST PROBABILITY CALIBRATION")
    print("=" * 70)

    start_time = time.perf_counter()

    (
        edge_ids,
        steps,
        labels,
        scores,
        calibration_mask,
        threshold_mask,
    ) = load_predictions()

    (
        calibrator,
        original_metrics,
        calibrated_metrics,
    ) = fit_calibrator(
        labels,
        scores,
        calibration_mask,
    )

    calibrated = apply_calibrator(
        calibrator,
        scores,
    )

    threshold_result = select_operating_threshold(
        labels,
        calibrated,
        threshold_mask,
    )

    # Descriptive full-validation metrics.
    # These are not an independent holdout estimate.
    full_metrics = probability_metrics(
        labels,
        calibrated,
    )

    print("\nFULL VALIDATION — DESCRIPTIVE CALIBRATION METRICS")
    print("-" * 70)

    print(
        f"Brier score: "
        f"{full_metrics['brier_score']:.8f}"
    )

    print(
        f"Log loss: "
        f"{full_metrics['log_loss']:.8f}"
    )

    print(
        f"ECE: "
        f"{full_metrics['expected_calibration_error_15_bins']:.8f}"
    )

    prediction_rows = save_predictions(
        edge_ids,
        steps,
        labels,
        scores,
        calibrated,
    )

    save_artifacts(
        calibrator,
        original_metrics,
        calibrated_metrics,
        threshold_result,
        full_metrics,
        prediction_rows,
    )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 70)
    print("XGBOOST CALIBRATION COMPLETE")
    print("=" * 70)

    print(f"Validation rows: {len(labels):,}")
    print(f"Calibration fitting fraud cases: 258")
    print(f"Threshold selection fraud cases: 302")
    print("Chronological separation: PASS")
    print("Test data used: NO")
    print(f"Elapsed seconds: {elapsed:.2f}")

    print("\nNEXT: REVIEW CALIBRATION AND FREEZE OPERATING THRESHOLD")


if __name__ == "__main__":
    main()