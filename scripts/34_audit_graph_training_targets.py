
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

TARGET_FILE = (
    ROOT
    / "dataset/processed/graph/targets/train_targets_1to50.parquet"
)

EXPECTED_FRAUD = 3_643
EXPECTED_LEGITIMATE = 182_150

def main():
    print("=" * 70)
    print("FRAUDSHIELD AI")
    print("GRAPH TRAINING TARGET TEMPORAL AUDIT")
    print("=" * 70)

    if not TARGET_FILE.exists():
        raise FileNotFoundError(TARGET_FILE)

    table = pq.read_table(
        TARGET_FILE,
        columns=[
            "edge_id",
            "step",
            "edge_time",
            "isFraud",
        ],
    )

    edge_ids = table["edge_id"].to_numpy().astype(np.int64)
    steps = table["step"].to_numpy().astype(np.int64)
    edge_times = table["edge_time"].to_numpy().astype(np.int64)
    labels = table["isFraud"].to_numpy().astype(np.int8)

    total = len(labels)
    fraud = int(np.count_nonzero(labels == 1))
    legitimate = int(np.count_nonzero(labels == 0))

    print("\n1. DATASET COUNTS")
    print("-" * 65)
    print(f"Total targets: {total:,}")
    print(f"Fraud targets: {fraud:,}")
    print(f"Legitimate targets: {legitimate:,}")
    print(f"Fraud prevalence: {fraud / total:.4%}")

    assert total == EXPECTED_FRAUD + EXPECTED_LEGITIMATE
    assert fraud == EXPECTED_FRAUD
    assert legitimate == EXPECTED_LEGITIMATE
    assert set(np.unique(labels).tolist()).issubset({0, 1})

    print("Class counts and labels: PASS")

    print("\n2. EDGE ID INTEGRITY")
    print("-" * 65)

    unique_ids = len(np.unique(edge_ids))

    print(f"Unique edge IDs: {unique_ids:,}")
    assert unique_ids == total

    print("No duplicate target edge IDs: PASS")

    print("\n3. TEMPORAL INTEGRITY")
    print("-" * 65)

    min_step = int(steps.min())
    max_step = int(steps.max())

    print(f"Minimum simulation step: {min_step}")
    print(f"Maximum simulation step: {max_step}")

    timestamp_valid = np.array_equal(
        edge_times,
        2 * steps,
    )

    assert timestamp_valid
    assert min_step >= 1
    assert max_step <= 323

    print("Edge timestamp = 2 × simulation step: PASS")
    print("Training period boundaries: PASS")

    print("\n4. CLASS DISTRIBUTION BY TEMPORAL PERIOD")
    print("-" * 65)

    periods = [
        (1, 81),
        (82, 162),
        (163, 243),
        (244, 323),
    ]

    for start, end in periods:
        mask = (steps >= start) & (steps <= end)

        period_total = int(mask.sum())
        period_fraud = int(np.count_nonzero(labels[mask] == 1))
        period_legitimate = period_total - period_fraud

        prevalence = (
            period_fraud / period_total
            if period_total else 0.0
        )

        print(
            f"Steps {start:03d}-{end:03d}: "
            f"rows={period_total:>7,} | "
            f"fraud={period_fraud:>5,} | "
            f"legitimate={period_legitimate:>7,} | "
            f"fraud_rate={prevalence:.4%}"
        )

    print("\n5. FINAL VALIDATION")
    print("-" * 65)
    print("All fraud targets retained: PASS")
    print("Negative sampling ratio: PASS")
    print("Unique transaction identifiers: PASS")
    print("Temporal timestamp consistency: PASS")
    print("Training-only target dataset: PASS")

    print("\nGRAPH TRAINING TARGET AUDIT COMPLETE")


if __name__ == "__main__":
    main()
