import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# FRAUDSHIELD AI
# STREAMING LOGISTIC REGRESSION BASELINE
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "dataset" / "processed" / "features"
MODEL_DIR = ROOT / "artifacts" / "checkpoints"
REPORT_DIR = ROOT / "research" / "experiments"

TRAIN_FILE = FEATURE_DIR / "train_features.parquet"
VALIDATION_FILE = FEATURE_DIR / "validation_features.parquet"

MODEL_FILE = MODEL_DIR / "logistic_sgd_baseline.joblib"
REPORT_FILE = REPORT_DIR / "logistic_baseline_metrics.json"

BATCH_SIZE = 100_000
EPOCHS = 3
RANDOM_SEED = 42

# Use transformed amount rather than raw amount.
# Exclude step, raw account IDs and the target.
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

BATCH_COLUMNS = [
    "isFraud",
    "type",
    *NUMERIC_FEATURES,
]

CLASS_LABELS = np.array([0, 1], dtype=np.int8)


def extract_batch(batch):
    """Create numeric, categorical and target arrays from an Arrow batch."""

    row_count = batch.num_rows

    numeric = np.empty(
        (row_count, len(NUMERIC_FEATURES)),
        dtype=np.float64,
    )

    for column_index, column_name in enumerate(NUMERIC_FEATURES):

        array = batch.column(
            batch.schema.get_field_index(column_name)
        )

        # A missing historical gap means no recorded prior activity.
        # Represent that missing gap with -1.
        if array.null_count:
            fill_value = (
                False
                if pa.types.is_boolean(array.type)
                else -1
            )

            array = pc.fill_null(
                array,
                pa.scalar(fill_value, type=array.type),
            )

        numeric[:, column_index] = np.asarray(
            array.to_numpy(zero_copy_only=False),
            dtype=np.float64,
        )

    if not np.isfinite(numeric).all():
        raise ValueError(
            "Non-finite values found in numeric model features."
        )

    # One-hot encode transaction type.
    type_array = batch.column(
        batch.schema.get_field_index("type")
    )

    if type_array.null_count:
        raise ValueError("Null transaction types found.")

    categorical = np.empty(
        (row_count, len(TYPE_CATEGORIES)),
        dtype=np.float32,
    )

    for category_index, category in enumerate(TYPE_CATEGORIES):

        matches = pc.equal(
            type_array,
            category,
        ).to_numpy(zero_copy_only=False)

        categorical[:, category_index] = matches.astype(
            np.float32,
            copy=False,
        )

    # Each transaction must match exactly one known category.
    category_matches = categorical.sum(axis=1)

    if not np.all(category_matches == 1):
        raise ValueError(
            "Unknown or invalid transaction type encountered."
        )

    target_array = batch.column(
        batch.schema.get_field_index("isFraud")
    )

    target = target_array.to_numpy(
        zero_copy_only=False
    ).astype(np.int8, copy=False)

    if not np.isin(target, [0, 1]).all():
        raise ValueError("Invalid target labels encountered.")

    return numeric, categorical, target


def iterate_batches(file_path):

    parquet_file = pq.ParquetFile(file_path)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=BATCH_COLUMNS,
    ):
        yield extract_batch(batch)


def make_model_matrix(numeric, categorical, scaler):

    numeric_scaled = scaler.transform(numeric).astype(
        np.float32,
        copy=False,
    )

    return np.concatenate(
        [numeric_scaled, categorical],
        axis=1,
    )


def fit_scaler():

    print("\nSTEP 1: FITTING FEATURE SCALER")
    print("-" * 60)

    scaler = StandardScaler()

    positive_count = 0
    negative_count = 0
    total_rows = 0

    for batch_number, (numeric, _, target) in enumerate(
        iterate_batches(TRAIN_FILE),
        start=1,
    ):

        scaler.partial_fit(numeric)

        positive_count += int(np.count_nonzero(target == 1))
        negative_count += int(np.count_nonzero(target == 0))
        total_rows += len(target)

        if batch_number % 10 == 0:
            print(
                f"Scaler processed: {total_rows:,} rows"
            )

    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "Training data must contain both classes."
        )

    print(f"Total training rows: {total_rows:,}")
    print(f"Legitimate transactions: {negative_count:,}")
    print(f"Fraudulent transactions: {positive_count:,}")
    print(
        f"Training fraud rate: "
        f"{positive_count / total_rows:.6%}"
    )

    return scaler, positive_count, negative_count


def train_model(scaler, positive_count, negative_count):

    print("\nSTEP 2: TRAINING LOGISTIC REGRESSION")
    print("-" * 60)

    total = positive_count + negative_count

    # Balanced weights, normalized to an average sample weight of 1.
    class_weights = {
        0: total / (2.0 * negative_count),
        1: total / (2.0 * positive_count),
    }

    print("Class weights:", class_weights)

    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        learning_rate="optimal",
        class_weight=class_weights,
        random_state=RANDOM_SEED,
        average=True,
    )

    rng = np.random.default_rng(RANDOM_SEED)

    for epoch in range(1, EPOCHS + 1):

        print(f"\nTraining epoch {epoch}/{EPOCHS}")

        processed_rows = 0

        for batch_number, (
            numeric,
            categorical,
            target,
        ) in enumerate(iterate_batches(TRAIN_FILE), start=1):

            matrix = make_model_matrix(
                numeric,
                categorical,
                scaler,
            )

            # Shuffle rows inside each batch.
            order = rng.permutation(len(target))

            model.partial_fit(
                matrix[order],
                target[order],
                classes=CLASS_LABELS,
            )

            processed_rows += len(target)

            if batch_number % 10 == 0:
                print(
                    f"Processed: {processed_rows:,} rows"
                )

        print(
            f"Epoch {epoch} completed: "
            f"{processed_rows:,} rows"
        )

    return model, class_weights


def evaluate_validation(model, scaler):

    print("\nSTEP 3: VALIDATION EVALUATION")
    print("-" * 60)

    all_targets = []
    all_scores = []

    processed_rows = 0

    for numeric, categorical, target in iterate_batches(
        VALIDATION_FILE
    ):

        matrix = make_model_matrix(
            numeric,
            categorical,
            scaler,
        )

        probabilities = model.predict_proba(matrix)[:, 1]

        all_targets.append(target)
        all_scores.append(probabilities)

        processed_rows += len(target)

    y_true = np.concatenate(all_targets)
    y_score = np.concatenate(all_scores)

    if np.unique(y_true).size != 2:
        raise ValueError(
            "Validation data must contain both target classes."
        )

    average_precision = average_precision_score(
        y_true,
        y_score,
    )

    roc_auc = roc_auc_score(
        y_true,
        y_score,
    )

    # Select a threshold using validation data only.
    precisions, recalls, thresholds = precision_recall_curve(
        y_true,
        y_score,
    )

    f1_values = (
        2 * precisions[:-1] * recalls[:-1]
        / (precisions[:-1] + recalls[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    predictions = (
        y_score >= best_threshold
    ).astype(np.int8)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    metrics = {
        "validation_rows": int(processed_rows),
        "validation_fraud_count": int(np.sum(y_true == 1)),
        "validation_fraud_rate": float(np.mean(y_true)),
        "average_precision_pr_auc": float(average_precision),
        "roc_auc": float(roc_auc),
        "selected_threshold": best_threshold,
        "threshold_selection": "Maximum F1 on validation data",
        "precision_at_selected_threshold": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall_at_selected_threshold": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1_at_selected_threshold": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_order": [
            ["true_negative", "false_positive"],
            ["false_negative", "true_positive"],
        ],
        "average_precision_baseline": float(np.mean(y_true)),
    }

    # Comparison using the default 0.5 threshold.
    default_predictions = (
        y_score >= 0.5
    ).astype(np.int8)

    metrics["default_0_5_threshold"] = {
        "precision": float(
            precision_score(
                y_true,
                default_predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                default_predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                default_predictions,
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            default_predictions,
            labels=[0, 1],
        ).tolist(),
    }

    print(f"Validation rows: {processed_rows:,}")
    print(f"Validation frauds: {np.sum(y_true == 1):,}")
    print(f"Average Precision / PR-AUC: {average_precision:.6f}")
    print(f"ROC-AUC: {roc_auc:.6f}")
    print(f"Selected threshold: {best_threshold:.8f}")
    print(
        "Precision: "
        f"{metrics['precision_at_selected_threshold']:.6f}"
    )
    print(
        "Recall: "
        f"{metrics['recall_at_selected_threshold']:.6f}"
    )
    print(
        "F1-score: "
        f"{metrics['f1_at_selected_threshold']:.6f}"
    )
    print("Confusion matrix:")
    print(matrix)

    return metrics, best_threshold


def main():

    print("=" * 60)
    print("FRAUDSHIELD AI")
    print("STREAMING LOGISTIC REGRESSION BASELINE")
    print("=" * 60)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(VALIDATION_FILE)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nBatch size: {BATCH_SIZE:,}")
    print(f"Training epochs: {EPOCHS}")
    print(f"Numeric features: {len(NUMERIC_FEATURES)}")
    print(f"Transaction type categories: {len(TYPE_CATEGORIES)}")
    print(
        "Total model features: "
        f"{len(NUMERIC_FEATURES) + len(TYPE_CATEGORIES)}"
    )

    scaler, positive_count, negative_count = fit_scaler()

    model, class_weights = train_model(
        scaler,
        positive_count,
        negative_count,
    )

    metrics, selected_threshold = evaluate_validation(
        model,
        scaler,
    )

    feature_names = (
        NUMERIC_FEATURES
        + [
            f"type_{category}"
            for category in TYPE_CATEGORIES
        ]
    )

    model_artifact = {
        "model": model,
        "scaler": scaler,
        "numeric_features": NUMERIC_FEATURES,
        "type_categories": TYPE_CATEGORIES,
        "feature_names": feature_names,
        "selected_threshold": selected_threshold,
        "class_weights": class_weights,
        "training_rows": positive_count + negative_count,
        "training_fraud_count": positive_count,
        "training_legitimate_count": negative_count,
        "training_epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "random_seed": RANDOM_SEED,
        "model_type": "SGDClassifier with log_loss",
    }

    joblib.dump(
        model_artifact,
        MODEL_FILE,
        compress=3,
    )

    report = {
        "project": "FraudShield AI",
        "experiment": "Logistic Regression Baseline",
        "model_type": "SGDClassifier with log_loss",
        "training": {
            "rows": positive_count + negative_count,
            "fraud_count": positive_count,
            "legitimate_count": negative_count,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "class_weights": class_weights,
            "random_seed": RANDOM_SEED,
        },
        "features": feature_names,
        "excluded_columns": [
            "isFraud",
            "nameOrig",
            "nameDest",
            "step",
            "amount",
        ],
        "validation_metrics": metrics,
        "test_set_used": False,
        "probability_note": (
            "Scores from a class-weighted model are not assumed "
            "to be calibrated fraud probabilities. The decision "
            "threshold is selected using validation data."
        ),
        "model_file": str(MODEL_FILE),
    }

    with open(REPORT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("LOGISTIC REGRESSION BASELINE COMPLETED")
    print("=" * 60)
    print(f"Model saved: {MODEL_FILE}")
    print(f"Metrics saved: {REPORT_FILE}")
    print("Test dataset has NOT been used.")


if __name__ == "__main__":
    main()
