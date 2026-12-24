from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "dataset/processed/graph/edges/train_edges.parquet"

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

BOOLEAN_FEATURES = [
    "sender_has_prior_activity",
    "receiver_has_prior_activity",
]

FEATURES = (
    ["type_code", "amount_log1p", "hour_sin", "hour_cos"]
    + COUNT_FEATURES
    + AMOUNT_FEATURES
    + BOOLEAN_FEATURES
    + GAP_FEATURES
)

def main():
    parquet = pq.ParquetFile(TRAIN_FILE)

    minimum = np.full(24, np.inf)
    maximum = np.full(24, -np.inf)
    total = np.zeros(24)
    total_sq = np.zeros(24)
    count = 0
    nonfinite = np.zeros(24, dtype=np.int64)

    print("=" * 70)
    print("FRAUDSHIELD AI — GRAPH FEATURE TRANSFORMATION AUDIT")
    print("=" * 70)

    for batch in parquet.iter_batches(
        columns=FEATURES,
        batch_size=BATCH_SIZE
    ):
        data = {
            name: batch.column(i).to_numpy(
                zero_copy_only=False
            )
            for i, name in enumerate(FEATURES)
        }

        type_code = data["type_code"].astype(np.int64)
        if np.any((type_code < 0) | (type_code > 4)):
            raise ValueError("Unexpected transaction type code.")

        type_onehot = np.eye(5, dtype=np.float64)[type_code]

        continuous = [
            np.log1p(data[name].astype(np.float64))
            for name in COUNT_FEATURES + AMOUNT_FEATURES
        ]

        flags = [
            data[name].astype(np.float64)
            for name in BOOLEAN_FEATURES
        ]

        gaps = [
            np.log1p(
                np.nan_to_num(
                    data[name].astype(np.float64),
                    nan=0.0
                )
            )
            for name in GAP_FEATURES
        ]

        transformed = np.column_stack([
            type_onehot,
            data["amount_log1p"].astype(np.float64),
            data["hour_sin"].astype(np.float64),
            data["hour_cos"].astype(np.float64),
            *continuous,
            *flags,
            *gaps,
        ])

        if transformed.shape[1] != 24:
            raise ValueError(
                f"Expected 24 features, got {transformed.shape[1]}"
            )

        finite_mask = np.isfinite(transformed)
        nonfinite += (~finite_mask).sum(axis=0)

        if not finite_mask.all():
            raise ValueError("Non-finite transformed values detected.")

        minimum = np.minimum(minimum, transformed.min(axis=0))
        maximum = np.maximum(maximum, transformed.max(axis=0))
        total += transformed.sum(axis=0)
        total_sq += np.square(transformed).sum(axis=0)
        count += len(transformed)

    mean = total / count
    variance = np.maximum(total_sq / count - mean**2, 0)
    std = np.sqrt(variance)

    print(f"\nRows audited: {count:,}")
    print(f"Feature dimensions: {len(mean)}")
    print(f"Non-finite values: {nonfinite.sum():,}")

    print("\nTRANSFORMED FEATURE STATISTICS")
    print("-" * 70)

    for i in range(len(mean)):
        print(
            f"Feature {i + 1:02d}: "
            f"min={minimum[i]:.5f}, "
            f"max={maximum[i]:.5f}, "
            f"mean={mean[i]:.5f}, "
            f"std={std[i]:.5f}"
        )

    print("\nTRANSFORMATION VALIDATION")
    print("Feature dimensions: PASS" if len(mean) == 24 else "FAIL")
    print("Finite values: PASS" if nonfinite.sum() == 0 else "FAIL")
    print("Training rows processed: PASS" if count > 0 else "FAIL")

    print("\nGRAPH FEATURE TRANSFORMATION AUDIT COMPLETE")


if __name__ == "__main__":
    main()