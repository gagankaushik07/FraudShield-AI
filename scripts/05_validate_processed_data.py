
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed"
MANIFEST_PATH = DATA_DIR / "preprocessing_manifest.json"

OUTPUT_PATH = (
    ROOT / "research" / "experiments"
    / "processed_validation.json"
)

SPLITS = {
    "train": (1, 520),
    "validation": (521, 631),
    "test": (632, 743)
}

EXPECTED_ROWS = {
    "train": 6_082_007,
    "validation": 191_147,
    "test": 89_466
}

EXPECTED_COLUMNS = [
    "step", "type", "amount",
    "nameOrig", "nameDest", "isFraud"
]


def validate_split(name, step_range):

    path = DATA_DIR / f"{name}.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    parquet = pq.ParquetFile(path)

    rows = 0
    fraud = 0
    legitimate = 0

    min_step = None
    max_step = None

    missing = {}
    invalid_amounts = 0
    invalid_labels = 0
    invalid_types = 0
    invalid_steps = 0

    allowed_types = {
        "CASH_IN", "CASH_OUT",
        "DEBIT", "PAYMENT", "TRANSFER"
    }

    schema_columns = parquet.schema_arrow.names

    if schema_columns != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected columns in {name}: {schema_columns}"
        )

    print(f"\nChecking {name.upper()}...")

    for batch in parquet.iter_batches(
        batch_size=200_000
    ):

        df = batch.to_pandas()

        rows += len(df)

        fraud += int(df["isFraud"].sum())

        legitimate += int(
            (df["isFraud"] == 0).sum()
        )

        for column, count in df.isna().sum().items():
            missing[column] = (
                missing.get(column, 0) + int(count)
            )

        if not df["type"].isin(allowed_types).all():
            invalid_types += int(
                (~df["type"].isin(allowed_types)).sum()
            )

        invalid_labels += int(
            (~df["isFraud"].isin([0, 1])).sum()
        )

        invalid_amounts += int(
            (~np.isfinite(df["amount"])).sum()
            + (df["amount"] < 0).sum()
        )

        lower, upper = step_range

        invalid_steps += int(
            (~df["step"].between(lower, upper)).sum()
        )

        batch_min = int(df["step"].min())
        batch_max = int(df["step"].max())

        min_step = (
            batch_min if min_step is None
            else min(min_step, batch_min)
        )

        max_step = (
            batch_max if max_step is None
            else max(max_step, batch_max)
        )

    if rows != EXPECTED_ROWS[name]:
        raise ValueError(
            f"{name}: expected {EXPECTED_ROWS[name]:,}, "
            f"found {rows:,}"
        )

    if any(missing.values()):
        raise ValueError(
            f"Missing values found in {name}: {missing}"
        )

    if invalid_types or invalid_labels:
        raise ValueError(
            f"Invalid categories or labels in {name}"
        )

    if invalid_amounts or invalid_steps:
        raise ValueError(
            f"Invalid amounts or steps in {name}"
        )

    result = {
        "transactions": rows,
        "fraud": fraud,
        "legitimate": legitimate,
        "fraud_rate_percent": fraud / rows * 100,
        "minimum_step": min_step,
        "maximum_step": max_step,
        "missing_values": missing,
        "invalid_amounts": invalid_amounts,
        "invalid_labels": invalid_labels,
        "invalid_types": invalid_types,
        "invalid_steps": invalid_steps,
        "file_size_mb": round(
            path.stat().st_size / (1024 ** 2), 2
        )
    }

    print(f"Rows: {rows:,}")
    print(f"Fraud: {fraud:,}")
    print(f"Legitimate: {legitimate:,}")
    print(f"Step range: {min_step}–{max_step}")
    print("Validation: PASSED")

    return result


def main():

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    results = {}

    for name, step_range in SPLITS.items():

        results[name] = validate_split(
            name, step_range
        )

    total_rows = sum(
        result["transactions"]
        for result in results.values()
    )

    total_fraud = sum(
        result["fraud"]
        for result in results.values()
    )

    if total_rows != 6_362_620:
        raise ValueError("Total transaction count mismatch")

    if total_fraud != 8_213:
        raise ValueError("Total fraud count mismatch")

    report = {
        "overall_status": "PASSED",
        "total_transactions": total_rows,
        "total_fraud": total_fraud,
        "splits": results
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(OUTPUT_PATH, "w") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 55)
    print("ALL DATA QUALITY CHECKS PASSED")
    print(f"Total transactions: {total_rows:,}")
    print(f"Total fraudulent: {total_fraud:,}")
    print(f"Report: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()