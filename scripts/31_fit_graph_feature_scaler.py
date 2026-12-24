
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "dataset/processed/graph/edges/train_edges.parquet"
OUTPUT_FILE = ROOT / "configs/graph_feature_scaler.json"

BATCH_SIZE = 250_000

COUNT_FEATURES = [
    "sender_prev_out_count",
    "sender_prev_in_count",
    "receiver_prev_in_count",
    "receiver_prev_out_count",
]

AMOUNT_FEATURES = [
    "sender_prev_out_amount",
    "sender_prev_in_amount",
    "sender_prev_avg_out_amount",
    "sender_prev_avg_in_amount",
    "receiver_prev_in_amount",
    "receiver_prev_out_amount",
    "receiver_prev_avg_in_amount",
    "receiver_prev_avg_out_amount",
]

GAP_FEATURES = [
    "sender_steps_since_last_activity",
    "receiver_steps_since_last_activity",
]

FLAG_FEATURES = [
    "sender_has_prior_activity",
    "receiver_has_prior_activity",
]

# Final 24-dimensional feature representation.
FEATURES = (
    ["amount_log1p", "hour_sin", "hour_cos"]
    + COUNT_FEATURES
    + AMOUNT_FEATURES
    + FLAG_FEATURES
    + GAP_FEATURES
)

# One-hot transaction type (5 dimensions) is constructed separately.
INPUT_COLUMNS = ["type_code"] + FEATURES

# Standardize:
# 5: amount
# 8-19: historical counts and amounts
# 22-23: historical activity gaps
STANDARDIZE_INDICES = [5] + list(range(8, 20)) + [22, 23]


def transform_batch(batch):
    """Convert an Arrow batch into a validated 24-dimensional matrix."""

    data = {
        name: batch.column(batch.schema.get_field_index(name))
        .to_numpy(zero_copy_only=False)
        for name in INPUT_COLUMNS
    }

    type_code = data["type_code"].astype(np.int64)

    if np.any((type_code < 0) | (type_code > 4)):
        raise ValueError("Invalid transaction type code.")

    type_onehot = np.eye(5, dtype=np.float64)[type_code]

    # Log-transform historical counts and amounts.
    continuous = [
        np.log1p(data[name].astype(np.float64))
        for name in COUNT_FEATURES + AMOUNT_FEATURES
    ]

    # Boolean activity indicators.
    flags = [
        data[name].astype(np.float64)
        for name in FLAG_FEATURES
    ]

    # Missing history is represented by zero gap plus activity flag.
    gaps = [
        np.log1p(
            np.nan_to_num(
                data[name].astype(np.float64),
                nan=0.0,
            )
        )
        for name in GAP_FEATURES
    ]

    result = np.column_stack([
        type_onehot,
        data["amount_log1p"].astype(np.float64),
        data["hour_sin"].astype(np.float64),
        data["hour_cos"].astype(np.float64),
        *continuous,
        *flags,
        *gaps,
    ])

    if result.shape[1] != 24:
        raise ValueError(
            f"Expected 24 features, received {result.shape[1]}."
        )

    if not np.isfinite(result).all():
        raise ValueError("Non-finite transformed feature detected.")

    return result


def main():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    parquet = pq.ParquetFile(TRAIN_FILE)

    missing_columns = set(INPUT_COLUMNS) - set(
        parquet.schema_arrow.names
    )

    if missing_columns:
        raise ValueError(
            f"Missing Parquet columns: {sorted(missing_columns)}"
        )

    sums = np.zeros(
        len(STANDARDIZE_INDICES),
        dtype=np.float64,
    )

    sums_sq = np.zeros(
        len(STANDARDIZE_INDICES),
        dtype=np.float64,
    )

    rows = 0

    print("=" * 65)
    print("FRAUDSHIELD AI — FIT GRAPH FEATURE SCALER")
    print("=" * 65)

    for batch in parquet.iter_batches(
        columns=INPUT_COLUMNS,
        batch_size=BATCH_SIZE,
    ):
        transformed = transform_batch(batch)
        selected = transformed[:, STANDARDIZE_INDICES]

        sums += selected.sum(axis=0)
        sums_sq += np.square(selected).sum(axis=0)

        rows += len(transformed)

        if rows % 1_000_000 < BATCH_SIZE:
            print(f"Processed: {rows:,} rows")

    if rows == 0:
        raise ValueError("No training rows processed.")

    means = sums / rows
    variances = np.maximum(
        sums_sq / rows - means**2,
        0.0,
    )
    stds = np.sqrt(variances)

    if not np.isfinite(means).all():
        raise ValueError("Invalid scaler means.")

    if not np.isfinite(stds).all():
        raise ValueError("Invalid scaler standard deviations.")

    if np.any(stds < 1e-12):
        raise ValueError("A standardized feature has near-zero variance.")

    scaler = {
        "schema_version": 1,
        "feature_dimensions": 24,
        "training_rows": rows,
        "standardize_indices": STANDARDIZE_INDICES,
        "means": means.tolist(),
        "stds": stds.tolist(),
        "fit_split": "train",
        "transform_policy": "log1p_then_standardize",
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open("w") as f:
        json.dump(scaler, f, indent=2)

    print("\nSCALER VALIDATION")
    print(f"Training rows: {rows:,}")
    print(f"Feature dimensions: 24")
    print(f"Standardized dimensions: {len(STANDARDIZE_INDICES)}")
    print("Training-only fitting: PASS")
    print("Finite statistics: PASS")
    print(f"Output: {OUTPUT_FILE.relative_to(ROOT)}")

    print("\nGRAPH FEATURE SCALER CREATED")


if __name__ == "__main__":
    main()
