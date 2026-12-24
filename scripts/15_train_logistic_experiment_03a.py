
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
# LOGISTIC REGRESSION - EXPERIMENT 03A
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "dataset/processed/features"
MODEL_DIR = ROOT / "artifacts/checkpoints"
REPORT_DIR = ROOT / "research/experiments"

TRAIN_FILE = FEATURE_DIR / "train_features.parquet"
VALIDATION_FILE = FEATURE_DIR / "validation_features.parquet"

MODEL_FILE = MODEL_DIR / "logistic_experiment_03a.joblib"
REPORT_FILE = REPORT_DIR / "logistic_experiment_03a_metrics.json"

BATCH_SIZE = 100_000
EPOCHS = 3
RANDOM_SEED = 42

CLASS_WEIGHTS = {
    0: 1.0,
    1: 100.0,
}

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

BATCH_COLUMNS = [
    "isFraud",
    "type",
    *NUMERIC_FEATURES,
]


def extract_batch(batch):

    n = batch.num_rows

    numeric = np.empty(
        (n, len(NUMERIC_FEATURES)),
        dtype=np.float64,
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

            array = pc.fill_null(
                array,
                pa.scalar(0, type=array.type),
            )

        values = np.asarray(
            array.to_numpy(zero_copy_only=False),
            dtype=np.float64,
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values found in {name}"
            )

        if name in LOG1P_FEATURES:
            if np.any(values < 0):
                raise ValueError(
                    f"Negative values found in log1p feature: {name}"
                )

            values = np.log1p(values)

        numeric[:, j] = values

    type_array = batch.column(
        batch.schema.get_field_index("type")
    )

    if type_array.null_count:
        raise ValueError("NULL transaction type found.")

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
            "Unknown transaction type found."
        )

    target_array = batch.column(
        batch.schema.get_field_index("isFraud")
    )

    if target_array.null_count:
        raise ValueError("NULL target labels found.")

    target = target_array.to_numpy(
        zero_copy_only=False
    ).astype(np.int8, copy=False)

    if not np.isin(target, [0, 1]).all():
        raise ValueError("Invalid target labels found.")

    return numeric, categorical, target


def iterate_batches(file_path):

    parquet = pq.ParquetFile(file_path)

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=BATCH_COLUMNS,
    ):
        yield extract_batch(batch)


def make_matrix(numeric, categorical, scaler):

    scaled = scaler.transform(numeric).astype(
        np.float32,
        copy=False,
    )

    return np.concatenate(
        [scaled, categorical],
        axis=1,
    )


def fit_scaler():

    print("\nSTEP 1: FITTING TRAINING SCALER")
    print("-" * 60)

    scaler = StandardScaler()

    positive = 0
    negative = 0
    total = 0

    for numeric, _, target in iterate_batches(TRAIN_FILE):

        scaler.partial_fit(numeric)

        positive += int(np.count_nonzero(target == 1))
        negative += int(np.count_nonzero(target == 0))
        total += len(target)

        if total % 1_000_000 < BATCH_SIZE:
            print(f"Processed: {total:,} rows")

    if positive == 0 or negative == 0:
        raise ValueError(
            "Training dataset must contain both classes."
        )

    print(f"\nTotal training rows: {total:,}")
    print(f"Fraud cases: {positive:,}")
    print(f"Legitimate cases: {negative:,}")
    print(f"Fraud rate: {positive / total:.6%}")

    print("\nClass weights:", CLASS_WEIGHTS)

    return scaler, positive, negative


def train_model(scaler):

    print("\nSTEP 2: TRAINING EXPERIMENT 02")
    print("-" * 60)

    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        learning_rate="optimal",
        class_weight=CLASS_WEIGHTS,
        random_state=RANDOM_SEED,
        average=True,
    )

    rng = np.random.default_rng(RANDOM_SEED)

    for epoch in range(1, EPOCHS + 1):

        print(f"\nEpoch {epoch}/{EPOCHS}")

        total = 0

        for numeric, categorical, target in iterate_batches(
            TRAIN_FILE
        ):

            matrix = make_matrix(
                numeric,
                categorical,
                scaler,
            )

            order = rng.permutation(len(target))

            model.partial_fit(
                matrix[order],
                target[order],
                classes=np.array([0, 1], dtype=np.int8),
            )

            total += len(target)

            if total % 1_000_000 < BATCH_SIZE:
                print(f"Processed: {total:,} rows")

        print(f"Epoch completed: {total:,} rows")

    return model


def calculate_metrics(y_true, predictions):

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    return {
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "true_negatives": int(cm[0, 0]),
        "false_positives": int(cm[0, 1]),
        "false_negatives": int(cm[1, 0]),
        "true_positives": int(cm[1, 1]),
        "confusion_matrix": cm.tolist(),
    }


def evaluate_model(model, scaler):

    print("\nSTEP 3: VALIDATION EVALUATION")
    print("-" * 60)

    targets = []
    margins_all = []

    total = 0

    for numeric, categorical, target in iterate_batches(
        VALIDATION_FILE
    ):

        matrix = make_matrix(
            numeric,
            categorical,
            scaler,
        )

        margins = model.decision_function(matrix)

        if not np.isfinite(margins).all():
            raise ValueError(
                "Non-finite model margins found."
            )

        targets.append(target)
        margins_all.append(margins)

        total += len(target)

        if total % 200_000 < BATCH_SIZE:
            print(f"Processed: {total:,} rows")

    y_true = np.concatenate(targets)
    margins = np.concatenate(margins_all)

    if np.unique(y_true).size != 2:
        raise ValueError(
            "Validation data must contain both classes."
        )

    ap = average_precision_score(
        y_true,
        margins,
    )

    roc = roc_auc_score(
        y_true,
        margins,
    )

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        margins,
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))

    best_threshold = float(
        thresholds[best_index]
    )

    best_predictions = (
        margins >= best_threshold
    ).astype(np.int8)

    best_metrics = calculate_metrics(
        y_true,
        best_predictions,
    )

    print("\nRANKING PERFORMANCE")
    print(f"Average Precision / PR-AUC: {ap:.8f}")
    print(f"ROC-AUC: {roc:.8f}")

    print("\nBEST F1 OPERATING POINT")
    print(f"Margin threshold: {best_threshold:.12g}")
    print(f"Precision: {best_metrics['precision']:.6f}")
    print(f"Recall: {best_metrics['recall']:.6f}")
    print(f"F1: {best_metrics['f1']:.6f}")
    print("Confusion matrix:")
    print(best_metrics["confusion_matrix"])

    print("\nPRECISION-CONSTRAINED OPERATING POINTS")

    constrained = {}

    for target_precision in [0.01, 0.02, 0.05, 0.10]:

        eligible = np.flatnonzero(
            precision[:-1] >= target_precision
        )

        if len(eligible) == 0:

            print(
                f"No threshold achieved "
                f"{target_precision:.0%} precision"
            )

            continue

        selected = eligible[
            np.argmax(recall[eligible])
        ]

        threshold = float(thresholds[selected])

        predictions = (
            margins >= threshold
        ).astype(np.int8)

        result = calculate_metrics(
            y_true,
            predictions,
        )

        constrained[str(target_precision)] = {
            "required_precision": target_precision,
            "margin_threshold": threshold,
            **result,
        }

        print(
            f"Required precision: {target_precision:.0%} | "
            f"Actual: {result['precision']:.4f} | "
            f"Recall: {result['recall']:.4f} | "
            f"F1: {result['f1']:.4f}"
        )

    return {
        "validation_rows": int(total),
        "fraud_count": int(np.sum(y_true == 1)),
        "legitimate_count": int(np.sum(y_true == 0)),
        "fraud_rate": float(np.mean(y_true)),
        "average_precision_margin": float(ap),
        "roc_auc_margin": float(roc),
        "best_f1_operating_point": {
            "margin_threshold": best_threshold,
            **best_metrics,
        },
        "precision_constrained_operating_points": constrained,
    }


def main():

    print("=" * 65)
    print("FRAUDSHIELD AI")
    print("LOGISTIC REGRESSION - EXPERIMENT 03A")
    print("=" * 65)

    for path in [TRAIN_FILE, VALIDATION_FILE]:

        if not path.exists():
            raise FileNotFoundError(path)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    scaler, positive, negative = fit_scaler()

    # Restore the original balanced class-weight strategy.
    total = positive + negative

    CLASS_WEIGHTS.update({
        0: total / (2.0 * negative),
        1: total / (2.0 * positive),
    })

    print("\nEXPERIMENT 03A CLASS WEIGHTS")
    print("-" * 60)
    print("Negative class weight:", CLASS_WEIGHTS[0])
    print("Positive class weight:", CLASS_WEIGHTS[1])
    print("Positive/negative weight ratio:",
          CLASS_WEIGHTS[1] / CLASS_WEIGHTS[0])

    model = train_model(scaler)

    metrics = evaluate_model(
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

    artifact = {
        "model": model,
        "scaler": scaler,
        "numeric_features": NUMERIC_FEATURES,
        "type_categories": TYPE_CATEGORIES,
        "feature_names": feature_names,
        "class_weights": CLASS_WEIGHTS,
        "training_rows": positive + negative,
        "training_fraud_count": positive,
        "training_legitimate_count": negative,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "random_seed": RANDOM_SEED,
        "model_type": "SGDClassifier with log_loss",
        "experiment": "Experiment 03A - transformed features with balanced weights",
    }

    joblib.dump(
        artifact,
        MODEL_FILE,
        compress=3,
    )

    report = {
        "project": "FraudShield AI",
        "experiment": "Logistic Regression Experiment 03A",
        "model_type": "SGDClassifier with log_loss",
        "training": {
            "rows": positive + negative,
            "fraud_count": positive,
            "legitimate_count": negative,
            "class_weights": CLASS_WEIGHTS,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "random_seed": RANDOM_SEED,
        },
        "transformations": {
            "historical_counts": "log1p",
            "historical_amounts": "log1p",
            "activity_gaps": "NULL to 0, then log1p",
            "prior_activity_flags": "Retained",
        },
        "features": feature_names,
        "validation_metrics": metrics,
        "baseline_reference": {
            "experiment_01_margin_average_precision": 0.01042715,
            "experiment_01_margin_roc_auc": 0.91866918,
            "experiment_01_best_f1": 0.04188482,
        },
        "test_dataset_used": False,
        "model_file": str(MODEL_FILE),
    }

    with open(REPORT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("EXPERIMENT 03A COMPLETED")
    print("=" * 65)
    print("Model:", MODEL_FILE)
    print("Report:", REPORT_FILE)
    print("Test dataset used: False")


if __name__ == "__main__":
    main()