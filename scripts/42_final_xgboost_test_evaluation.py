
from pathlib import Path
import json
import time
import gc

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xgboost as xgb

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
)


# ============================================================
# FRAUDSHIELD AI
# STEP 42 — FINAL HELD-OUT TEST EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TEST_FILE = (
    ROOT / "dataset/processed/features/test_features.parquet"
)

MODEL_FILE = (
    ROOT / "artifacts/checkpoints/xgboost_eta_005.json"
)

CALIBRATOR_FILE = (
    ROOT / "artifacts/calibration/xgboost_eta005_platt.joblib"
)

PREDICTION_DIR = ROOT / "artifacts/predictions"

PREDICTION_FILE = (
    PREDICTION_DIR / "xgboost_eta005_final_test_predictions.parquet"
)

REPORT_FILE = (
    ROOT / "research/experiments/"
    "xgboost_eta005_final_test_metrics.json"
)

EXPECTED_ROWS = 955_744
EXPECTED_FRAUD = 4_010

BATCH_SIZE = 100_000

# Frozen exclusively from the validation threshold-selection period.
FROZEN_THRESHOLD = 0.3937314150659141

# Calibration numerical protection.
EPSILON = 1e-7

# Exact feature configuration from the original XGBoost pipeline.
NUMERIC_FEATURES = [
    "amount_log1p",
    "hour_of_day",
    "simulation_day",
    "hour_sin",
    "hour_cos",
    "sender_prev_out_count",
    "sender_prev_in_count",
    "sender_prev_out_amount",
    "sender_prev_in_amount",
    "sender_prev_avg_out_amount",
    "sender_prev_avg_in_amount",
    "sender_has_prior_activity",
    "sender_steps_since_last_activity",
    "receiver_prev_in_count",
    "receiver_prev_out_count",
    "receiver_prev_in_amount",
    "receiver_prev_out_amount",
    "receiver_prev_avg_in_amount",
    "receiver_prev_avg_out_amount",
    "receiver_has_prior_activity",
    "receiver_steps_since_last_activity",
]

TYPE_CATEGORIES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]

FEATURE_NAMES = (
    NUMERIC_FEATURES
    + [f"type_{category}" for category in TYPE_CATEGORIES]
)

GAP_FEATURES = {
    "sender_steps_since_last_activity",
    "receiver_steps_since_last_activity",
}

LOG1P_FEATURES = {
    "sender_prev_out_count",
    "sender_prev_in_count",
    "receiver_prev_in_count",
    "receiver_prev_out_count",
    "sender_prev_out_amount",
    "sender_prev_in_amount",
    "receiver_prev_in_amount",
    "receiver_prev_out_amount",
    "sender_prev_avg_out_amount",
    "sender_prev_avg_in_amount",
    "receiver_prev_avg_in_amount",
    "receiver_prev_avg_out_amount",
    "sender_steps_since_last_activity",
    "receiver_steps_since_last_activity",
}

INPUT_COLUMNS = [
    "step",
    "isFraud",
    "type",
    *NUMERIC_FEATURES,
]


# ============================================================
# 1. FEATURE EXTRACTION
# ============================================================

def extract_features(batch):

    n = batch.num_rows

    numeric = np.empty(
        (n, len(NUMERIC_FEATURES)),
        dtype=np.float32,
    )

    for j, name in enumerate(NUMERIC_FEATURES):

        array = batch.column(
            batch.schema.get_field_index(name)
        )

        if array.null_count:

            if name not in GAP_FEATURES:
                raise ValueError(
                    f"Unexpected NULL values in {name}"
                )

            # Missing historical activity is represented by zero.
            array = pc.fill_null(
                array,
                pa.scalar(0, type=array.type),
            )

        values = np.asarray(
            array.to_numpy(zero_copy_only=False),
            dtype=np.float32,
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values in {name}"
            )

        if name in LOG1P_FEATURES:

            if np.any(values < 0):
                raise ValueError(
                    f"Negative value in log1p feature: {name}"
                )

            values = np.log1p(values)

        numeric[:, j] = values

    type_array = batch.column(
        batch.schema.get_field_index("type")
    )

    if type_array.null_count:
        raise ValueError("NULL transaction type.")

    categorical = np.empty(
        (n, len(TYPE_CATEGORIES)),
        dtype=np.float32,
    )

    for j, category in enumerate(TYPE_CATEGORIES):

        matches = pc.equal(
            type_array,
            category,
        ).to_numpy(zero_copy_only=False)

        categorical[:, j] = matches.astype(
            np.float32,
            copy=False,
        )

    if not np.all(categorical.sum(axis=1) == 1):
        raise ValueError(
            "Invalid transaction type encoding."
        )

    X = np.concatenate(
        [numeric, categorical],
        axis=1,
    )

    if X.shape != (n, 26):
        raise RuntimeError(
            f"Expected 26 features, got {X.shape}"
        )

    if not np.isfinite(X).all():
        raise ValueError("Non-finite model inputs.")

    return X


# ============================================================
# 2. LOAD FINAL MODEL AND CALIBRATOR
# ============================================================

def load_artifacts():

    print("\nSTEP 1: LOADING FINAL MODEL ARTIFACTS")
    print("=" * 70)

    for path in [
        TEST_FILE,
        MODEL_FILE,
        CALIBRATOR_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    booster = xgb.Booster()
    booster.load_model(str(MODEL_FILE))

    if booster.num_features() != 26:
        raise RuntimeError("XGBoost feature count mismatch.")

    if booster.feature_names != FEATURE_NAMES:
        raise RuntimeError("XGBoost feature ordering mismatch.")

    rounds = booster.num_boosted_rounds()

    if rounds != 175:
        raise RuntimeError(
            f"Expected 175 boosted rounds, found {rounds}."
        )

    calibrator = joblib.load(CALIBRATOR_FILE)

    if not hasattr(calibrator, "predict_proba"):
        raise RuntimeError("Invalid Platt calibrator artifact.")

    coefficient = float(calibrator.coef_[0, 0])
    intercept = float(calibrator.intercept_[0])

    if coefficient <= 0:
        raise RuntimeError("Invalid Platt calibration slope.")

    print(f"XGBoost model: {MODEL_FILE.name}")
    print(f"Boosted rounds: {rounds}")
    print(f"Model features: {booster.num_features()}")
    print(f"Platt coefficient: {coefficient:.8f}")
    print(f"Platt intercept: {intercept:.8f}")
    print(f"Frozen threshold: {FROZEN_THRESHOLD:.10f}")
    print("Model verification: PASS")
    print("Calibrator verification: PASS")

    return booster, calibrator, coefficient, intercept, rounds


# ============================================================
# 3. LOAD TEST DATA AND GENERATE PREDICTIONS
# ============================================================

def generate_test_predictions(booster, calibrator):

    print("\nSTEP 2: GENERATING FINAL TEST PREDICTIONS")
    print("=" * 70)

    parquet = pq.ParquetFile(TEST_FILE)

    total_rows = parquet.metadata.num_rows

    if total_rows != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS:,} rows, got {total_rows:,}."
        )

    # Preallocate output arrays.
    steps = np.empty(
        total_rows,
        dtype=np.int32,
    )

    labels = np.empty(
        total_rows,
        dtype=np.int8,
    )

    raw_probabilities = np.empty(
        total_rows,
        dtype=np.float32,
    )

    calibrated_probabilities = np.empty(
        total_rows,
        dtype=np.float32,
    )

    cursor = 0

    start_time = time.perf_counter()

    for batch_number, batch in enumerate(
        parquet.iter_batches(
            columns=INPUT_COLUMNS,
            batch_size=BATCH_SIZE,
        ),
        start=1,
    ):

        count = batch.num_rows
        end = cursor + count

        # Extract labels and timestamps for evaluation only.
        # They are not supplied to the model.
        batch_steps = batch.column(
            batch.schema.get_field_index("step")
        ).to_numpy(
            zero_copy_only=False
        ).astype(np.int32, copy=False)

        batch_labels = batch.column(
            batch.schema.get_field_index("isFraud")
        ).to_numpy(
            zero_copy_only=False
        ).astype(np.int8, copy=False)

        if not np.isin(batch_labels, [0, 1]).all():
            raise ValueError("Invalid test labels.")

        if np.any((batch_steps < 378) | (batch_steps > 743)):
            raise ValueError("Unexpected test simulation step.")

        X = extract_features(batch)

        # No labels are passed into the feature matrix.
        dmatrix = xgb.DMatrix(
            X,
            feature_names=FEATURE_NAMES,
        )

        raw = booster.predict(
            dmatrix,
            iteration_range=(0, 175),
        ).astype(np.float64)

        if not np.isfinite(raw).all():
            raise RuntimeError("Non-finite XGBoost predictions.")

        # Apply the already-fitted validation calibrator.
        clipped = np.clip(
            raw,
            EPSILON,
            1.0 - EPSILON,
        )

        logits = np.log(
            clipped / (1.0 - clipped)
        ).reshape(-1, 1)

        calibrated = calibrator.predict_proba(
            logits
        )[:, 1]

        if not np.isfinite(calibrated).all():
            raise RuntimeError("Non-finite calibrated probabilities.")

        if np.any((calibrated < 0) | (calibrated > 1)):
            raise RuntimeError("Calibrated probability out of range.")

        steps[cursor:end] = batch_steps
        labels[cursor:end] = batch_labels

        raw_probabilities[cursor:end] = raw.astype(
            np.float32
        )

        calibrated_probabilities[cursor:end] = calibrated.astype(
            np.float32
        )

        cursor = end

        if batch_number % 2 == 0 or cursor == total_rows:

            print(
                f"Batch {batch_number} | "
                f"Predicted: {cursor:,}/{total_rows:,}"
            )

        del X, dmatrix, raw, logits, calibrated
        gc.collect()

    elapsed = time.perf_counter() - start_time

    if cursor != total_rows:
        raise RuntimeError("Test prediction count mismatch.")

    fraud_count = int(np.count_nonzero(labels == 1))
    legitimate_count = total_rows - fraud_count

    if fraud_count != EXPECTED_FRAUD:
        raise RuntimeError(
            f"Expected {EXPECTED_FRAUD:,} test frauds, "
            f"found {fraud_count:,}."
        )

    if int(steps.min()) != 378 or int(steps.max()) != 743:
        raise RuntimeError("Test temporal boundaries mismatch.")

    print("\nTEST DATA SUMMARY")
    print("-" * 70)
    print(f"Test transactions: {total_rows:,}")
    print(f"Fraud cases: {fraud_count:,}")
    print(f"Legitimate cases: {legitimate_count:,}")
    print(f"Fraud prevalence: {fraud_count / total_rows:.6%}")
    print(f"Simulation steps: {steps.min()}–{steps.max()}")
    print(f"Inference time: {elapsed:.2f} seconds")
    print("Prediction generation: PASS")

    return (
        steps,
        labels,
        raw_probabilities,
        calibrated_probabilities,
        elapsed,
    )


# ============================================================
# 4. FIXED-THRESHOLD CONFUSION METRICS
# ============================================================

def classification_metrics(labels, probabilities, threshold):

    predicted = (
        probabilities >= threshold
    ).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predicted,
        labels=[0, 1],
    ).ravel()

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
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


# ============================================================
# 5. CALIBRATION DIAGNOSTICS
# ============================================================

def expected_calibration_error(labels, probabilities, bins=15):

    order = np.argsort(probabilities)

    groups = np.array_split(
        order,
        min(bins, len(order)),
    )

    ece = 0.0
    details = []

    for indices in groups:

        if len(indices) == 0:
            continue

        predicted_rate = float(
            probabilities[indices].mean()
        )

        observed_rate = float(
            labels[indices].mean()
        )

        fraction = len(indices) / len(labels)

        ece += fraction * abs(
            observed_rate - predicted_rate
        )

        details.append({
            "rows": int(len(indices)),
            "mean_prediction": predicted_rate,
            "observed_fraud_rate": observed_rate,
        })

    return float(ece), details


# ============================================================
# 6. FINAL HELD-OUT TEST METRICS
# ============================================================

def evaluate_test(
    labels,
    raw_probabilities,
    calibrated_probabilities,
):

    print("\nSTEP 3: FINAL TEST EVALUATION")
    print("=" * 70)

    raw_ap = float(
        average_precision_score(
            labels,
            raw_probabilities,
        )
    )

    raw_roc = float(
        roc_auc_score(
            labels,
            raw_probabilities,
        )
    )

    calibrated_ap = float(
        average_precision_score(
            labels,
            calibrated_probabilities,
        )
    )

    calibrated_roc = float(
        roc_auc_score(
            labels,
            calibrated_probabilities,
        )
    )

    brier = float(
        brier_score_loss(
            labels,
            calibrated_probabilities,
        )
    )

    calibrated_logloss = float(
        log_loss(
            labels,
            calibrated_probabilities,
        )
    )

    ece, reliability = expected_calibration_error(
        labels,
        calibrated_probabilities,
    )

    # Primary operating result.
    # This threshold was frozen on validation data.
    frozen_metrics = classification_metrics(
        labels,
        calibrated_probabilities,
        FROZEN_THRESHOLD,
    )

    # Additional fixed reference threshold, not selected
    # or optimized using test labels.
    default_metrics = classification_metrics(
        labels,
        calibrated_probabilities,
        0.5,
    )

    metrics = {
        "test_rows": int(len(labels)),
        "fraud_cases": int(labels.sum()),
        "legitimate_cases": int(len(labels) - labels.sum()),
        "fraud_prevalence": float(labels.mean()),

        "raw_xgboost": {
            "average_precision_pr_auc": raw_ap,
            "roc_auc": raw_roc,
        },

        "platt_calibrated": {
            "average_precision_pr_auc": calibrated_ap,
            "roc_auc": calibrated_roc,
            "brier_score": brier,
            "log_loss": calibrated_logloss,
            "expected_calibration_error_15_bins": ece,
            "reliability_bins": reliability,
        },

        "primary_frozen_operating_point": frozen_metrics,

        "reference_0_5_threshold": default_metrics,
    }

    print(f"Test transactions: {len(labels):,}")
    print(f"Fraud cases: {int(labels.sum()):,}")
    print(f"Fraud prevalence: {labels.mean():.6%}")

    print("\nRAW XGBOOST RANKING METRICS")
    print("-" * 70)
    print(f"PR-AUC: {raw_ap:.8f}")
    print(f"ROC-AUC: {raw_roc:.8f}")

    print("\nCALIBRATED PROBABILITY METRICS")
    print("-" * 70)
    print(f"PR-AUC: {calibrated_ap:.8f}")
    print(f"ROC-AUC: {calibrated_roc:.8f}")
    print(f"Brier score: {brier:.8f}")
    print(f"Log loss: {calibrated_logloss:.8f}")
    print(f"ECE: {ece:.8f}")

    print("\nFROZEN VALIDATION THRESHOLD")
    print("-" * 70)

    for key, value in frozen_metrics.items():
        print(f"{key}: {value}")

    print("\nREFERENCE THRESHOLD = 0.5")
    print("-" * 70)

    for key, value in default_metrics.items():
        print(f"{key}: {value}")

    return metrics, frozen_metrics


# ============================================================
# 7. SAVE TEST PREDICTION ARTIFACT
# ============================================================

def save_predictions(
    steps,
    labels,
    raw_probabilities,
    calibrated_probabilities,
):

    print("\nSTEP 4: SAVING TEST PREDICTIONS")
    print("=" * 70)

    predicted = (
        calibrated_probabilities >= FROZEN_THRESHOLD
    ).astype(np.int8)

    table = pa.table({
        "test_row_index": pa.array(
            np.arange(len(labels), dtype=np.int64)
        ),
        "step": pa.array(steps),
        "isFraud": pa.array(labels),
        "xgb_eta005_probability": pa.array(
            raw_probabilities
        ),
        "calibrated_probability": pa.array(
            calibrated_probabilities
        ),
        "frozen_threshold_prediction": pa.array(
            predicted
        ),
    })

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pq.write_table(
        table,
        PREDICTION_FILE,
        compression="zstd",
    )

    print(f"Rows saved: {table.num_rows:,}")
    print(f"Output: {PREDICTION_FILE.relative_to(ROOT)}")
    print("Test predictions saved: PASS")


# ============================================================
# 8. SAVE FINAL EXPERIMENT REPORT
# ============================================================

def save_report(
    metrics,
    frozen_metrics,
    inference_seconds,
    coefficient,
    intercept,
    boosted_rounds,
):

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "project": "FraudShield AI",
        "experiment": "Final XGBoost held-out test evaluation",

        "selected_model": "XGBoost eta 0.05",

        "model_checkpoint": str(
            MODEL_FILE.relative_to(ROOT)
        ),

        "calibrator": str(
            CALIBRATOR_FILE.relative_to(ROOT)
        ),

        "boosted_rounds": boosted_rounds,

        "calibration_parameters": {
            "method": "Platt scaling",
            "coefficient": coefficient,
            "intercept": intercept,
        },

        "threshold_policy": {
            "threshold": FROZEN_THRESHOLD,
            "source": "Validation steps 351-377",
            "validation_threshold_selection_f1": 0.5720823798627003,
            "frozen_before_test_evaluation": True,
            "test_labels_used_for_threshold_selection": False,
        },

        "test_metrics": metrics,

        "prediction_artifact": str(
            PREDICTION_FILE.relative_to(ROOT)
        ),

        "prediction_rows": EXPECTED_ROWS,

        "inference_seconds": inference_seconds,

        "test_data_policy": {
            "test_used_for_training": False,
            "test_used_for_calibration": False,
            "test_used_for_threshold_selection": False,
            "test_used_for_model_selection": False,
            "threshold_changed_after_test": False,
        },

        "limitations": [
            "Test fraud prevalence differs substantially from validation prevalence.",
            "Calibration performance may shift under prevalence or concept drift.",
            "The test metrics are the final held-out assessment for this selected model and threshold.",
            "Do not retune on test labels and continue reporting the same test set as an independent estimate.",
        ],
    }

    with REPORT_FILE.open("w") as f:
        json.dump(
            report,
            f,
            indent=2,
        )

    print(f"Report: {REPORT_FILE.relative_to(ROOT)}")
    print("Final experiment report saved: PASS")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("FRAUDSHIELD AI")
    print("FINAL XGBOOST HELD-OUT TEST EVALUATION")
    print("=" * 75)

    print("Selected model: XGBoost eta 0.05")
    print(f"XGBoost version: {xgb.__version__}")
    print(f"Frozen threshold: {FROZEN_THRESHOLD:.10f}")

    start = time.perf_counter()

    booster, calibrator, coefficient, intercept, rounds = (
        load_artifacts()
    )

    (
        steps,
        labels,
        raw_probabilities,
        calibrated_probabilities,
        inference_seconds,
    ) = generate_test_predictions(
        booster,
        calibrator,
    )

    metrics, frozen_metrics = evaluate_test(
        labels,
        raw_probabilities,
        calibrated_probabilities,
    )

    save_predictions(
        steps,
        labels,
        raw_probabilities,
        calibrated_probabilities,
    )

    save_report(
        metrics,
        frozen_metrics,
        inference_seconds,
        coefficient,
        intercept,
        rounds,
    )

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 75)
    print("FINAL HELD-OUT TEST EVALUATION COMPLETE")
    print("=" * 75)

    print(f"Test transactions: {len(labels):,}")
    print(f"Fraud cases: {int(labels.sum()):,}")
    print(
        f"PR-AUC: "
        f"{metrics['raw_xgboost']['average_precision_pr_auc']:.6f}"
    )

    print(
        f"ROC-AUC: "
        f"{metrics['raw_xgboost']['roc_auc']:.6f}"
    )

    print(
        f"Frozen threshold F1: "
        f"{frozen_metrics['f1']:.6f}"
    )

    print(f"Elapsed seconds: {elapsed:.2f}")

    print("\nTest data used for threshold tuning: NO")
    print("Test data used for calibration: NO")
    print("Frozen threshold preserved: YES")

    print("\nNEXT: FINAL MODEL COMPARISON AND EXPLAINABILITY")


if __name__ == "__main__":
    main()