
from pathlib import Path
from collections import defaultdict
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT / "dataset" / "raw" / "transactions.csv"

OUTPUT_DIR = ROOT / "dataset" / "processed"

MANIFEST_PATH = OUTPUT_DIR / "preprocessing_manifest.json"

CHUNK_SIZE = 200_000

# Boundaries established by our temporal audit.
TRAIN_END = 520
VALIDATION_END = 631

ALLOWED_TYPES = {
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"
}

# Columns retained in the initial research dataset.
KEEP_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "isFraud"
]


# ==================================================
# 2. PARQUET SCHEMA
# ==================================================

SCHEMA = pa.schema([
    ("step", pa.int16()),
    ("type", pa.string()),
    ("amount", pa.float64()),
    ("nameOrig", pa.string()),
    ("nameDest", pa.string()),
    ("isFraud", pa.int8())
])


# ==================================================
# 3. OUTPUT FILE CONFIGURATION
# ==================================================

OUTPUT_PATHS = {
    "train": OUTPUT_DIR / "train.parquet",
    "validation": OUTPUT_DIR / "validation.parquet",
    "test": OUTPUT_DIR / "test.parquet"
}


# ==================================================
# 4. INITIALIZE STATISTICS
# ==================================================

def initialize_stats():

    return {
        split: {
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
        for split in OUTPUT_PATHS
    }


# ==================================================
# 5. VALIDATE EACH CHUNK
# ==================================================

def validate_chunk(chunk, chunk_number):

    if chunk.isna().any().any():

        raise ValueError(
            f"Missing values found in chunk {chunk_number}."
        )

    if not chunk["type"].isin(ALLOWED_TYPES).all():

        raise ValueError(
            f"Unexpected transaction type in chunk {chunk_number}."
        )

    if not chunk["isFraud"].isin([0, 1]).all():

        raise ValueError(
            f"Invalid fraud labels in chunk {chunk_number}."
        )

    if not chunk["step"].between(1, 743).all():

        raise ValueError(
            f"Invalid simulation step in chunk {chunk_number}."
        )

    if (chunk["amount"] < 0).any():

        raise ValueError(
            f"Negative transaction amount in chunk {chunk_number}."
        )


# ==================================================
# 6. UPDATE STATISTICS
# ==================================================

def update_stats(stats, split_name, part):

    current = stats[split_name]

    current["transactions"] += len(part)

    fraud_count = int(part["isFraud"].sum())

    current["fraud"] += fraud_count

    current["legitimate"] += (
        len(part) - fraud_count
    )

    grouped = part.groupby("type")["isFraud"].agg(
        transactions="size",
        fraud="sum"
    )

    for txn_type, row in grouped.iterrows():

        type_stats = current["by_type"][str(txn_type)]

        type_stats["transactions"] += int(
            row["transactions"]
        )

        type_stats["fraud"] += int(row["fraud"])


# ==================================================
# 7. SAVE MANIFEST
# ==================================================

def save_manifest(stats, total_rows):

    split_report = {}

    for split_name, values in stats.items():

        total = values["transactions"]
        fraud = values["fraud"]

        type_report = {}

        for txn_type, type_stats in values["by_type"].items():

            type_total = type_stats["transactions"]
            type_fraud = type_stats["fraud"]

            type_report[txn_type] = {
                **type_stats,
                "fraud_rate_percent": (
                    type_fraud / type_total * 100
                    if type_total else 0
                )
            }

        split_report[split_name] = {
            "transactions": total,
            "legitimate": values["legitimate"],
            "fraud": fraud,
            "percentage_of_dataset": (
                total / total_rows * 100
                if total_rows else 0
            ),
            "fraud_rate_percent": (
                fraud / total * 100
                if total else 0
            ),
            "by_type": type_report
        }

    manifest = {
        "source": "PaySim transactions.csv",
        "total_transactions": total_rows,

        "retained_columns": KEEP_COLUMNS,

        "target_column": "isFraud",

        "account_identifiers": [
            "nameOrig",
            "nameDest"
        ],

        "predictor_policy": (
            "Account identifiers are retained for graph "
            "construction, not passed directly into "
            "the initial tabular baseline models."
        ),

        "excluded_columns": [
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "isFlaggedFraud"
        ],

        "split_method": "Chronological time-based split",

        "time_boundaries": {
            "train": "1-520",
            "validation": "521-631",
            "test": "632-743"
        },

        "splits": split_report
    }

    with open(
        MANIFEST_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(manifest, file, indent=4)


# ==================================================
# 8. MAIN PREPROCESSING PIPELINE
# ==================================================

def main():

    if not RAW_PATH.exists():

        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove previous processed outputs before rerunning.
    for path in OUTPUT_PATHS.values():

        if path.exists():
            path.unlink()

    if MANIFEST_PATH.exists():
        MANIFEST_PATH.unlink()

    stats = initialize_stats()

    writers = {}

    total_rows = 0

    print("=" * 65)

    print("FRAUDSHIELD AI - DATA PREPROCESSING")

    print("=" * 65)

    try:

        reader = pd.read_csv(
            RAW_PATH,
            usecols=KEEP_COLUMNS,
            dtype={
                "step": "int16",
                "type": "string",
                "amount": "float64",
                "nameOrig": "string",
                "nameDest": "string",
                "isFraud": "int8"
            },
            chunksize=CHUNK_SIZE
        )

        for chunk_number, chunk in enumerate(reader, start=1):

            validate_chunk(chunk, chunk_number)

            total_rows += len(chunk)

            # --------------------------------------
            # Assign chronological split
            # --------------------------------------

            masks = {
                "train": (
                    chunk["step"] <= TRAIN_END
                ),

                "validation": (
                    (chunk["step"] > TRAIN_END)
                    &
                    (chunk["step"] <= VALIDATION_END)
                ),

                "test": (
                    chunk["step"] > VALIDATION_END
                )
            }

            # --------------------------------------
            # Write each split to Parquet
            # --------------------------------------

            for split_name, mask in masks.items():

                part = chunk.loc[
                    mask,
                    KEEP_COLUMNS
                ].copy()

                if part.empty:
                    continue

                table = pa.Table.from_pandas(
                    part,
                    schema=SCHEMA,
                    preserve_index=False
                )

                if split_name not in writers:

                    writers[split_name] = pq.ParquetWriter(
                        OUTPUT_PATHS[split_name],
                        SCHEMA,
                        compression="zstd",
                        use_dictionary=["type"]
                    )

                writers[split_name].write_table(table)

                update_stats(
                    stats,
                    split_name,
                    part
                )

            print(
                f"Processed chunk {chunk_number}: "
                f"{total_rows:,} rows"
            )

    finally:

        for writer in writers.values():
            writer.close()

    # ------------------------------------------
    # Validate total split records
    # ------------------------------------------

    split_total = sum(
        values["transactions"]
        for values in stats.values()
    )

    if split_total != total_rows:

        raise RuntimeError(
            "Split transaction counts do not match "
            "the total processed rows."
        )

    # Verify that all three files exist.
    for split_name, path in OUTPUT_PATHS.items():

        if not path.exists():

            raise RuntimeError(
                f"Missing Parquet output: {path}"
            )

    save_manifest(stats, total_rows)

    # ------------------------------------------
    # Display final results
    # ------------------------------------------

    print("\n" + "=" * 65)

    print("PREPROCESSING RESULTS")

    print("=" * 65)

    print(f"Total transactions: {total_rows:,}")

    for split_name, values in stats.items():

        total = values["transactions"]
        fraud = values["fraud"]

        fraud_rate = (
            fraud / total * 100
            if total else 0
        )

        print(f"\n{split_name.upper()}")

        print(f"Transactions: {total:,}")

        print(f"Fraud: {fraud:,}")

        print(
            f"Legitimate: {values['legitimate']:,}"
        )

        print(f"Fraud rate: {fraud_rate:.4f}%")

        output = OUTPUT_PATHS[split_name]

        print(
            f"Parquet file size: "
            f"{output.stat().st_size / (1024 ** 2):.2f} MB"
        )

    print("\nManifest saved:")
    print(MANIFEST_PATH)

    print("\nDATA PREPROCESSING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
