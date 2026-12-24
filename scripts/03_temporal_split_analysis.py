
from pathlib import Path
from collections import defaultdict
import json

import pandas as pd


# -----------------------------------------
# PROJECT CONFIGURATION
# -----------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "raw" / "transactions.csv"

OUTPUT_PATH = (
    ROOT
    / "research"
    / "experiments"
    / "temporal_split_audit.json"
)

CHUNK_SIZE = 200_000

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

REQUIRED_COLUMNS = ["step", "type", "isFraud"]


# -----------------------------------------
# 1. FIND THE TIME RANGE
# -----------------------------------------

def find_time_range():

    min_step = None
    max_step = None

    reader = pd.read_csv(
        DATA_PATH,
        usecols=["step"],
        chunksize=CHUNK_SIZE
    )

    for chunk in reader:

        values = pd.to_numeric(
            chunk["step"],
            errors="coerce"
        )

        if values.isna().any():
            raise ValueError("Missing or invalid step values found.")

        chunk_min = int(values.min())
        chunk_max = int(values.max())

        min_step = (
            chunk_min if min_step is None
            else min(min_step, chunk_min)
        )

        max_step = (
            chunk_max if max_step is None
            else max(max_step, chunk_max)
        )

    if min_step is None:
        raise ValueError("Dataset is empty.")

    return min_step, max_step


# -----------------------------------------
# 2. CALCULATE TEMPORAL BOUNDARIES
# -----------------------------------------

def calculate_boundaries(min_step, max_step):

    total_steps = max_step - min_step + 1

    train_steps = int(total_steps * TRAIN_RATIO)

    validation_end_offset = int(
        total_steps * (
            TRAIN_RATIO + VALIDATION_RATIO
        )
    )

    train_end = min_step + train_steps - 1

    validation_end = (
        min_step + validation_end_offset - 1
    )

    return {
        "total_steps": total_steps,
        "train_start": min_step,
        "train_end": train_end,
        "validation_start": train_end + 1,
        "validation_end": validation_end,
        "test_start": validation_end + 1,
        "test_end": max_step
    }


# -----------------------------------------
# 3. AUDIT THE THREE TIME PERIODS
# -----------------------------------------

def audit_splits(boundaries):

    results = {
        "train": {
            "transactions": 0,
            "fraud": 0,
            "legitimate": 0,
            "by_type": defaultdict(
                lambda: {
                    "transactions": 0,
                    "fraud": 0
                }
            )
        },
        "validation": {
            "transactions": 0,
            "fraud": 0,
            "legitimate": 0,
            "by_type": defaultdict(
                lambda: {
                    "transactions": 0,
                    "fraud": 0
                }
            )
        },
        "test": {
            "transactions": 0,
            "fraud": 0,
            "legitimate": 0,
            "by_type": defaultdict(
                lambda: {
                    "transactions": 0,
                    "fraud": 0
                }
            )
        }
    }

    reader = pd.read_csv(
        DATA_PATH,
        usecols=REQUIRED_COLUMNS,
        chunksize=CHUNK_SIZE
    )

    for chunk_number, chunk in enumerate(reader, start=1):

        if chunk[REQUIRED_COLUMNS].isna().any().any():
            raise ValueError(
                f"Missing required values in chunk {chunk_number}."
            )

        chunk["step"] = pd.to_numeric(
            chunk["step"],
            errors="coerce"
        )

        chunk["isFraud"] = pd.to_numeric(
            chunk["isFraud"],
            errors="coerce"
        )

        if chunk[["step", "isFraud"]].isna().any().any():
            raise ValueError(
                f"Invalid numeric values in chunk {chunk_number}."
            )

        if not chunk["isFraud"].isin([0, 1]).all():
            raise ValueError(
                f"Unexpected fraud labels in chunk {chunk_number}."
            )

        if not (chunk["step"] % 1 == 0).all():
            raise ValueError(
                f"Non-integer step values in chunk {chunk_number}."
            )

        chunk["step"] = chunk["step"].astype("int32")

        train_mask = (
            chunk["step"] <= boundaries["train_end"]
        )

        validation_mask = (
            (chunk["step"] > boundaries["train_end"])
            & (
                chunk["step"]
                <= boundaries["validation_end"]
            )
        )

        test_mask = (
            chunk["step"] > boundaries["validation_end"]
        )

        masks = {
            "train": train_mask,
            "validation": validation_mask,
            "test": test_mask
        }

        for split_name, mask in masks.items():

            part = chunk.loc[mask]

            if part.empty:
                continue

            stats = results[split_name]

            total = len(part)
            fraud = int(part["isFraud"].sum())

            stats["transactions"] += total
            stats["fraud"] += fraud
            stats["legitimate"] += total - fraud

            grouped = part.groupby("type")["isFraud"].agg(
                ["size", "sum"]
            )

            for txn_type, row in grouped.iterrows():

                type_stats = stats["by_type"][str(txn_type)]

                type_stats["transactions"] += int(row["size"])
                type_stats["fraud"] += int(row["sum"])

        print(
            f"Audited chunk {chunk_number}: "
            f"{chunk_number * CHUNK_SIZE:,} approximate rows processed"
        )

    return results


# -----------------------------------------
# 4. CALCULATE FINAL STATISTICS
# -----------------------------------------

def prepare_report(results, boundaries):

    report = {
        "method": "Chronological 70/15/15 time split",
        "time_boundaries": boundaries,
        "splits": {}
    }

    for split_name, stats in results.items():

        total = stats["transactions"]
        fraud = stats["fraud"]

        fraud_rate = (
            fraud / total * 100
            if total else 0
        )

        by_type = {}

        for txn_type, values in stats["by_type"].items():

            type_total = values["transactions"]
            type_fraud = values["fraud"]

            by_type[txn_type] = {
                **values,
                "fraud_rate_percent": (
                    type_fraud / type_total * 100
                    if type_total else 0
                )
            }

        report["splits"][split_name] = {
            "transactions": total,
            "legitimate": stats["legitimate"],
            "fraud": fraud,
            "fraud_rate_percent": fraud_rate,
            "by_type": by_type
        }

    return report


# -----------------------------------------
# 5. DISPLAY AND SAVE RESULTS
# -----------------------------------------

def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    print("\nFRAUDSHIELD AI - TEMPORAL SPLIT AUDIT")
    print("=" * 55)

    min_step, max_step = find_time_range()

    boundaries = calculate_boundaries(
        min_step,
        max_step
    )

    print("\nProposed time boundaries:")
    print(f"Training:   {min_step} - {boundaries['train_end']}")
    print(
        f"Validation: "
        f"{boundaries['validation_start']} - "
        f"{boundaries['validation_end']}"
    )
    print(
        f"Testing:    "
        f"{boundaries['test_start']} - "
        f"{max_step}"
    )

    results = audit_splits(boundaries)

    report = prepare_report(
        results,
        boundaries
    )

    print("\nSPLIT DISTRIBUTION")
    print("=" * 55)

    for split_name, stats in report["splits"].items():

        print(f"\n{split_name.upper()}")

        print(
            f"Transactions: {stats['transactions']:,}"
        )

        print(
            f"Legitimate: {stats['legitimate']:,}"
        )

        print(
            f"Fraudulent: {stats['fraud']:,}"
        )

        print(
            f"Fraud rate: "
            f"{stats['fraud_rate_percent']:.4f}%"
        )

        print("\nFraud by transaction type:")

        for txn_type, type_stats in stats["by_type"].items():

            print(
                f"  {txn_type}: "
                f"{type_stats['fraud']:,} fraud / "
                f"{type_stats['transactions']:,} total"
            )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nAudit report saved to:")
    print(OUTPUT_PATH)

    print("\nTEMPORAL SPLIT AUDIT COMPLETED!")


if __name__ == "__main__":
    main()
