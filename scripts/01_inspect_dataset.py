
from pathlib import Path
from collections import defaultdict
import json

import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "transactions.csv"
REPORT_DIR = PROJECT_ROOT / "research" / "experiments"

CHUNK_SIZE = 200_000


def label_key(value):
    """Convert class labels into consistent string keys."""
    if pd.isna(value):
        return "Missing"

    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass

    return str(value)


def inspect_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Check that transactions.csv is inside dataset/raw/."
        )

    print("=" * 65)
    print("             FRAUDSHIELD AI - DATASET INSPECTION")
    print("=" * 65)

    total_rows = 0
    missing_values = defaultdict(int)
    fraud_counts = defaultdict(int)
    transaction_type_counts = defaultdict(int)
    type_fraud_counts = defaultdict(int)
    amount_stats = {}

    min_step = None
    max_step = None
    column_names = None
    column_dtypes = None

    reader = pd.read_csv(
        DATASET_PATH,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    for chunk_number, chunk in enumerate(reader, start=1):
        rows = len(chunk)
        total_rows += rows

        if column_names is None:
            column_names = chunk.columns.tolist()
            column_dtypes = {
                col: str(dtype)
                for col, dtype in chunk.dtypes.items()
            }

        # Missing value analysis
        for col, count in chunk.isna().sum().items():
            missing_values[col] += int(count)

        # Fraud and legitimate transaction counts
        for label, count in chunk["isFraud"].value_counts(
            dropna=False
        ).items():
            fraud_counts[label_key(label)] += int(count)

        # Transaction type distribution
        for txn_type, count in chunk["type"].value_counts(
            dropna=False
        ).items():
            transaction_type_counts[str(txn_type)] += int(count)

        # Fraud distribution by transaction type
        grouped = chunk.groupby(
            ["type", "isFraud"], dropna=False
        ).size()

        for (txn_type, label), count in grouped.items():
            key = f"{txn_type}|{label_key(label)}"
            type_fraud_counts[key] += int(count)

        # Amount statistics by fraud class
        for label, values in chunk.groupby(
            "isFraud", dropna=False
        )["amount"]:
            key = label_key(label)
            values = values.dropna()

            if values.empty:
                continue

            stats = amount_stats.setdefault(
                key,
                {
                    "count": 0,
                    "sum": 0.0,
                    "min": float("inf"),
                    "max": float("-inf")
                }
            )

            stats["count"] += len(values)
            stats["sum"] += float(values.sum())
            stats["min"] = min(
                stats["min"], float(values.min())
            )
            stats["max"] = max(
                stats["max"], float(values.max())
            )

        # Time range
        if "step" in chunk.columns:
            chunk_min = chunk["step"].min()
            chunk_max = chunk["step"].max()

            min_step = (
                chunk_min if min_step is None
                else min(min_step, chunk_min)
            )
            max_step = (
                chunk_max if max_step is None
                else max(max_step, chunk_max)
            )

        print(
            f"Processed chunk {chunk_number}: "
            f"{total_rows:,} rows so far"
        )

    # Calculate fraud percentage
    fraud_total = fraud_counts.get("1", 0)
    normal_total = fraud_counts.get("0", 0)

    fraud_percentage = (
        fraud_total / total_rows * 100
        if total_rows else 0
    )

    # Final amount averages
    for stats in amount_stats.values():
        stats["mean"] = (
            stats["sum"] / stats["count"]
            if stats["count"] else 0
        )

    # Prepare research report
    profile = {
        "dataset": DATASET_PATH.name,
        "total_transactions": total_rows,
        "columns": column_names,
        "data_types": column_dtypes,
        "missing_values": dict(missing_values),
        "fraud_distribution": dict(fraud_counts),
        "fraud_percentage": fraud_percentage,
        "transaction_types": dict(transaction_type_counts),
        "transaction_type_fraud_counts": dict(type_fraud_counts),
        "amount_statistics_by_fraud_class": amount_stats,
        "time_range": {
            "minimum_step": (
                int(min_step) if min_step is not None else None
            ),
            "maximum_step": (
                int(max_step) if max_step is not None else None
            )
        }
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "dataset_profile.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(profile, file, indent=4)

    # Display results
    print("\n" + "=" * 65)
    print("                DATASET INSPECTION RESULTS")
    print("=" * 65)

    print(f"\nTotal transactions: {total_rows:,}")
    print(f"Total columns: {len(column_names)}")

    print("\nColumn names:")
    for column in column_names:
        print(f" - {column}: {column_dtypes[column]}")

    print("\nFraud distribution:")
    print(f"Legitimate: {normal_total:,}")
    print(f"Fraudulent: {fraud_total:,}")
    print(f"Fraud percentage: {fraud_percentage:.4f}%")

    print("\nTransaction types:")
    for txn_type, count in transaction_type_counts.items():
        print(f"{txn_type}: {count:,}")

    print("\nMissing values:")
    for column, count in missing_values.items():
        print(f"{column}: {count:,}")

    print(f"\nTime range: {min_step} to {max_step}")

    print("\nAmount statistics by fraud class:")
    for label, stats in amount_stats.items():
        print(f"\nClass {label}:")
        for metric, value in stats.items():
            print(f"  {metric}: {value:,.2f}")

    print("\nResearch report saved:")
    print(report_path)

    print("\nDATASET INSPECTION COMPLETED!")


if __name__ == "__main__":
    inspect_dataset()
