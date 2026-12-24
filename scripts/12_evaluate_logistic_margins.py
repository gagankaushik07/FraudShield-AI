
import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

# ============================================================
# FRAUDSHIELD AI
# LOGISTIC REGRESSION - RAW MARGIN EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = (
    ROOT / "artifacts/checkpoints/logistic_sgd_baseline.joblib"
)

VALIDATION_FILE = (
    ROOT / "dataset/processed/features/validation_features.parquet"
)

OUTPUT_FILE = (
    ROOT / "research/experiments/logistic_margin_evaluation.json"
)

BATCH_SIZE = 100_000

artifact = joblib.load(MODEL_FILE)

model = artifact["model"]
scaler = artifact["scaler"]

numeric_features = artifact["numeric_features"]
type_categories = artifact["type_categories"]

columns = [
    "isFraud",
    "type",
    *numeric_features,
]


def extract_batch(batch):

    n = batch.num_rows

    numeric = np.empty(
        (n, len(numeric_features)),
        dtype=np.float64,
    )

    for j, name in enumerate(numeric_features):

        array = batch.column(
            batch.schema.get_field_index(name)
        )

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

        numeric[:, j] = np.asarray(
            array.to_numpy(zero_copy_only=False),
            dtype=np.float64,
        )

    if not np.isfinite(numeric).all():
        raise ValueError("Non-finite numeric features found.")

    type_array = batch.column(
        batch.schema.get_field_index("type")
    )

    categorical = np.empty(
        (n, len(type_categories)),
        dtype=np.float32,
    )

    for j, category in enumerate(type_categories):

        matches = pc.equal(
            type_array,
            category,
        ).to_numpy(zero_copy_only=False)

        categorical[:, j] = matches.astype(np.float32)

    if not np.all(categorical.sum(axis=1) == 1):
        raise ValueError("Invalid transaction category found.")

    target = batch.column(
        batch.schema.get_field_index("isFraud")
    ).to_numpy(
        zero_copy_only=False
    ).astype(np.int8, copy=False)

    return numeric, categorical, target


def calculate_metrics(y_true, predictions):

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    return {
        "precision": float(
            precision_score(
                y_true, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true, predictions, zero_division=0
            )
        ),
        "confusion_matrix": matrix.tolist(),
        "true_negatives": int(matrix[0, 0]),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_positives": int(matrix[1, 1]),
    }


def main():

    print("=" * 65)
    print("FRAUDSHIELD AI")
    print("RAW DECISION MARGIN EVALUATION")
    print("=" * 65)

    all_targets = []
    all_margins = []
    all_probabilities = []

    parquet = pq.ParquetFile(VALIDATION_FILE)

    processed = 0

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
    ):

        numeric, categorical, target = extract_batch(batch)

        scaled = scaler.transform(numeric).astype(
            np.float32,
            copy=False,
        )

        matrix = np.concatenate(
            [scaled, categorical],
            axis=1,
        )

        margins = model.decision_function(matrix)
        probabilities = model.predict_proba(matrix)[:, 1]

        if (
            not np.isfinite(margins).all()
            or not np.isfinite(probabilities).all()
        ):
            raise ValueError("Non-finite model outputs found.")

        all_targets.append(target)
        all_margins.append(margins)
        all_probabilities.append(probabilities)

        processed += len(target)

        print(f"Processed: {processed:,} rows")

    y_true = np.concatenate(all_targets)
    margins = np.concatenate(all_margins)
    probabilities = np.concatenate(all_probabilities)

    if np.unique(y_true).size != 2:
        raise ValueError("Both target classes are required.")

    print("\nSTEP 1: COMPARE RANKING METRICS")
    print("-" * 65)

    probability_ap = average_precision_score(
        y_true, probabilities
    )

    margin_ap = average_precision_score(
        y_true, margins
    )

    probability_roc = roc_auc_score(
        y_true, probabilities
    )

    margin_roc = roc_auc_score(
        y_true, margins
    )

    print(f"Probability Average Precision: {probability_ap:.8f}")
    print(f"Margin Average Precision:      {margin_ap:.8f}")
    print(f"Probability ROC-AUC:           {probability_roc:.8f}")
    print(f"Margin ROC-AUC:                {margin_roc:.8f}")

    print("\nSTEP 2: OPTIMIZE VALIDATION THRESHOLD")
    print("-" * 65)

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        margins,
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    best_predictions = (
        margins >= best_threshold
    ).astype(np.int8)

    best_metrics = calculate_metrics(
        y_true,
        best_predictions,
    )

    print(f"Best margin threshold: {best_threshold:.12g}")
    print(f"Best validation F1:    {best_metrics['f1']:.8f}")
    print(f"Precision:             {best_metrics['precision']:.8f}")
    print(f"Recall:                {best_metrics['recall']:.8f}")
    print("Confusion matrix:")
    print(best_metrics["confusion_matrix"])

    print("\nSTEP 3: PRECISION-CONSTRAINED OPERATING POINTS")
    print("-" * 65)

    operating_points = {}

    for target_precision in [0.05, 0.10, 0.20, 0.50]:

        eligible = np.flatnonzero(
            precision[:-1] >= target_precision
        )

        if len(eligible) == 0:
            print(
                f"No threshold achieved precision "
                f">= {target_precision:.0%}"
            )
            continue

        # Maximize recall among thresholds satisfying
        # the requested precision constraint.
        selected = eligible[
            np.argmax(recall[eligible])
        ]

        threshold = float(thresholds[selected])

        predictions = (
            margins >= threshold
        ).astype(np.int8)

        metrics = calculate_metrics(
            y_true,
            predictions,
        )

        operating_points[str(target_precision)] = {
            "required_precision": target_precision,
            "selected_margin_threshold": threshold,
            **metrics,
        }

        print(
            f"Target precision: {target_precision:.0%} | "
            f"Actual precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1']:.4f}"
        )

    print("\nSTEP 4: SCORE DISTRIBUTION")
    print("-" * 65)

    fraud = y_true == 1
    legitimate = y_true == 0

    distribution = {
        "fraud_margin_median": float(
            np.median(margins[fraud])
        ),
        "legitimate_margin_median": float(
            np.median(margins[legitimate])
        ),
        "fraud_margin_p95": float(
            np.percentile(margins[fraud], 95)
        ),
        "legitimate_margin_p95": float(
            np.percentile(margins[legitimate], 95)
        ),
        "fraud_margin_p99": float(
            np.percentile(margins[fraud], 99)
        ),
        "legitimate_margin_p99": float(
            np.percentile(margins[legitimate], 99)
        ),
    }

    for key, value in distribution.items():
        print(f"{key}: {value:.8f}")

    report = {
        "experiment": "Logistic Regression Raw Margin Evaluation",
        "data_used": "validation_only",
        "test_dataset_used": False,
        "validation_rows": int(len(y_true)),
        "fraud_count": int(np.sum(fraud)),
        "legitimate_count": int(np.sum(legitimate)),
        "ranking_metrics": {
            "probability_average_precision": float(probability_ap),
            "margin_average_precision": float(margin_ap),
            "probability_roc_auc": float(probability_roc),
            "margin_roc_auc": float(margin_roc),
        },
        "best_f1_operating_point": {
            "margin_threshold": best_threshold,
            **best_metrics,
        },
        "precision_constrained_operating_points": operating_points,
        "margin_distribution": distribution,
        "probability_saturation": {
            "exactly_one": int(np.sum(probabilities == 1.0)),
            "exactly_zero": int(np.sum(probabilities == 0.0)),
        },
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("MARGIN EVALUATION COMPLETED")
    print("=" * 65)
    print("Report:", OUTPUT_FILE)
    print("Test dataset used: False")


if __name__ == "__main__":
    main()