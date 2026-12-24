
import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# ============================================================
# FRAUDSHIELD AI - LOGISTIC REGRESSION DIAGNOSTICS
# Validation data only. Test data remains untouched.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "artifacts/checkpoints/logistic_sgd_baseline.joblib"
VALIDATION_FILE = (
    ROOT / "dataset/processed/features/validation_features.parquet"
)
OUTPUT_FILE = (
    ROOT / "research/experiments/logistic_score_diagnostics.json"
)

BATCH_SIZE = 100_000

artifact = joblib.load(MODEL_FILE)

model = artifact["model"]
scaler = artifact["scaler"]

numeric_features = artifact["numeric_features"]
type_categories = artifact["type_categories"]
feature_names = artifact["feature_names"]
selected_threshold = float(artifact["selected_threshold"])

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
                False if pa.types.is_boolean(array.type) else -1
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
            type_array, category
        ).to_numpy(zero_copy_only=False)

        categorical[:, j] = matches.astype(np.float32)

    if not np.all(categorical.sum(axis=1) == 1):
        raise ValueError("Unknown transaction category found.")

    target = batch.column(
        batch.schema.get_field_index("isFraud")
    ).to_numpy(
        zero_copy_only=False
    ).astype(np.int8, copy=False)

    return numeric, categorical, target


print("=" * 65)
print("FRAUDSHIELD AI")
print("LOGISTIC REGRESSION SCORE DIAGNOSTICS")
print("=" * 65)

all_targets = []
all_scores = []
all_margins = []

parquet = pq.ParquetFile(VALIDATION_FILE)

for batch_number, batch in enumerate(
    parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
    ),
    start=1,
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

    scores = model.predict_proba(matrix)[:, 1]
    margins = model.decision_function(matrix)

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite prediction scores found.")

    all_targets.append(target)
    all_scores.append(scores)
    all_margins.append(margins)

    print(f"Processed: {batch_number * BATCH_SIZE:,} rows")

y = np.concatenate(all_targets)
scores = np.concatenate(all_scores)
margins = np.concatenate(all_margins)

fraud = y == 1
legitimate = y == 0

if not fraud.any() or not legitimate.any():
    raise ValueError("Validation data must contain both classes.")


def score_distribution(values):
    quantiles = [0, 50, 90, 99, 99.9, 99.99, 100]

    result = np.percentile(values, quantiles)

    return {
        f"p{q:g}": float(value)
        for q, value in zip(quantiles, result)
    }


def threshold_metrics(threshold):
    predictions = scores >= threshold

    tp = int(np.sum(predictions & fraud))
    fp = int(np.sum(predictions & legitimate))
    fn = int(np.sum(~predictions & fraud))
    tn = int(np.sum(~predictions & legitimate))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


print("\nDATASET SUMMARY")
print("-" * 65)
print("Validation rows:", len(y))
print("Fraud cases:", int(fraud.sum()))
print("Legitimate cases:", int(legitimate.sum()))
print("Fraud prevalence:", float(y.mean()))

print("\nPREDICTION SCORE DISTRIBUTION")
print("-" * 65)
print("All transactions:", score_distribution(scores))
print("Fraud transactions:", score_distribution(scores[fraud]))
print("Legitimate transactions:", score_distribution(scores[legitimate]))

print("\nSCORE SATURATION")
print("-" * 65)
print("Scores exactly 0:", int(np.sum(scores == 0.0)))
print("Scores exactly 1:", int(np.sum(scores == 1.0)))
print("Scores >= 0.999999:", int(np.sum(scores >= 0.999999)))
print("Minimum score:", float(scores.min()))
print("Maximum score:", float(scores.max()))

print("\nDECISION FUNCTION MARGINS")
print("-" * 65)
print("Fraud:", score_distribution(margins[fraud]))
print("Legitimate:", score_distribution(margins[legitimate]))

print("\nTHRESHOLD COMPARISON")
print("-" * 65)

thresholds = [
    0.5,
    0.9,
    0.99,
    0.999,
    0.9999,
    0.99999,
    selected_threshold,
]

threshold_results = []

for threshold in sorted(set(thresholds)):
    result = threshold_metrics(threshold)
    threshold_results.append(result)

    print(
        f"Threshold={threshold:.15g} | "
        f"Precision={result['precision']:.6f} | "
        f"Recall={result['recall']:.6f} | "
        f"F1={result['f1']:.6f} | "
        f"TP={result['true_positives']} | "
        f"FP={result['false_positives']}"
    )

print("\nLARGEST MODEL COEFFICIENTS")
print("-" * 65)

coefficients = model.coef_.ravel()

top_indices = np.argsort(
    np.abs(coefficients)
)[::-1][:12]

coefficient_results = []

for index in top_indices:
    item = {
        "feature": feature_names[index],
        "coefficient": float(coefficients[index]),
        "absolute_coefficient": float(abs(coefficients[index])),
    }

    coefficient_results.append(item)

    print(
        f"{item['feature']:40} "
        f"{item['coefficient']:+.8f}"
    )

report = {
    "experiment": "Logistic Regression Score Diagnostics",
    "data_used": "validation_only",
    "test_dataset_used": False,
    "validation_rows": int(len(y)),
    "fraud_count": int(fraud.sum()),
    "legitimate_count": int(legitimate.sum()),
    "selected_threshold": selected_threshold,
    "score_distribution": {
        "all": score_distribution(scores),
        "fraud": score_distribution(scores[fraud]),
        "legitimate": score_distribution(scores[legitimate]),
    },
    "score_saturation": {
        "exactly_zero": int(np.sum(scores == 0.0)),
        "exactly_one": int(np.sum(scores == 1.0)),
        "at_least_0_999999": int(np.sum(scores >= 0.999999)),
    },
    "decision_margins": {
        "fraud": score_distribution(margins[fraud]),
        "legitimate": score_distribution(margins[legitimate]),
    },
    "threshold_comparison": threshold_results,
    "largest_coefficients": coefficient_results,
}

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 65)
print("DIAGNOSTICS COMPLETED")
print("=" * 65)
print("Report saved:", OUTPUT_FILE)
print("Test dataset used: False")