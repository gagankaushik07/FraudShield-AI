
from pathlib import Path
from collections import defaultdict
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT / "dataset" / "raw" / "transactions.csv"

OUTPUT_DIR = (
    ROOT / "dataset" / "processed" / "volume_based"
)

CHUNK_SIZE = 200_000

# Frozen chronological boundaries selected by
# cumulative transaction volume.
TRAIN_END = 323
VALIDATION_END = 377

KEEP_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "isFraud"
]

ALLOWED_TYPES = {
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"
}

SCHEMA = pa.schema([
    ("step", pa.int16()),
    ("type", pa.string()),
    ("amount", pa.float64()),
    ("nameOrig", pa.string()),
    ("nameDest", pa.string()),
    ("isFraud", pa.int8())
])

OUTPUT_PATHS = {
    "train": OUTPUT_DIR / "train.parquet",
    "validation": OUTPUT_DIR / "validation.parquet",
    "test": OUTPUT_DIR / "test.parquet"
}


# ==================================================
# 2. INITIALIZE STATISTICS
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
# 3. VALIDATE DATA CHUNK
# ==================================================

def validate_chunk(chunk, chunk_number):

    if chunk.isna().any().any():
        raise ValueError(
            f"Missing values in chunk {chunk_number}"
        )

    if not chunk["type"].isin(ALLOWED_TYPES).all():
        raise ValueError(
            f"Invalid transaction type in chunk {chunk_number}"
        )

    if not chunk["isFraud"].isin([0, 1]).all():
        raise ValueError(
            f"Invalid fraud label in chunk {chunk_number}"
        )

    if not chunk["step"].between(1, 743).all():
        raise ValueError(
            f"Invalid step in chunk {chunk_number}"
        )

    if (chunk["amount"] < 0).any():
        raise ValueError(
            f"Negative amount in chunk {chunk_number}"
        )


# ==================================================
# 4. ASSIGN CHRONOLOGICAL SPLITS
# ==================================================

def get_split_masks(chunk):

    return {
        "train": chunk["step"] <= TRAIN_END,

        "validation": (
            (chunk["step"] > TRAIN_END)
            &
            (chunk["step"] <= VALIDATION_END)
        ),

        "test": chunk["step"] > VALIDATION_END
    }


# ==================================================
# 5. UPDATE STATISTICS
# ==================================================

def update_stats(stats, split_name, part):

    current = stats[split_name]

    total = len(part)
    fraud = int(part["isFraud"].sum())

    current["transactions"] += total
    current["fraud"] += fraud
    current["legitimate"] += total - fraud

    grouped = part.groupby("type")["isFraud"].agg(
        transactions="size",
        fraud="sum"
    )

    for txn_type, row in grouped.iterrows():

        target = current["by_type"][str(txn_type)]

        target["transactions"] += int(
            row["transactions"]
        )

        target["fraud"] += int(row["fraud"])


# ==================================================
# 6. BUILD REPORT
# ==================================================

def build_manifest(stats, total_rows):

    split_report = {}

    for split_name, values in stats.items():

        total = values["transactions"]
        fraud = values["fraud"]

        by_type = {}

        for txn_type, item in values["by_type"].items():

            type_total = item["transactions"]
            type_fraud = item["fraud"]

            by_type[txn_type] = {
                **item,
                "fraud_rate_percent": (
                    type_fraud / type_total * 100
                    if type_total else 0
                )
            }

        split_report[split_name] = {
            "transactions": total,
            "legitimate": values["legitimate"],
            "fraud": fraud,
            "dataset_percentage": (
                total / total_rows * 100
            ),
            "fraud_rate_percent": (
                fraud / total * 100
                if total else 0
            ),
            "by_type": by_type
        }

    return {
        "dataset": "PaySim",
        "total_transactions": total_rows,
        "total_fraud": sum(
            value["fraud"] for value in stats.values()
        ),
        "split_strategy": (
            "Transaction-volume-based chronological split"
        ),
        "boundaries_selected_using": (
            "Cumulative transaction counts, not fraud labels"
        ),
        "boundaries": {
            "training": "1-323",
            "validation": "324-377",
            "testing": "378-743"
        },
        "retained_columns": KEEP_COLUMNS,
        "excluded_columns": [
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "isFlaggedFraud"
        ],
        "account_ids_retained_for_graph_learning": True,
        "splits": split_report
    }


# ==================================================
# 7. MAIN PIPELINE
# ==================================================

def main():

    if not RAW_PATH.exists():
        raise FileNotFoundError(RAW_PATH)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for output in OUTPUT_PATHS.values():

        if output.exists():
            output.unlink()

    manifest_path = OUTPUT_DIR / "manifest.json"

    if manifest_path.exists():
        manifest_path.unlink()

    stats = initialize_stats()

    writers = {}

    total_rows = 0

    print("=" * 60)
    print("FRAUDSHIELD AI")
    print("VOLUME-BASED DATA PREPARATION")
    print("=" * 60)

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

        for chunk_number, chunk in enumerate(
            reader, start=1
        ):

            validate_chunk(chunk, chunk_number)

            total_rows += len(chunk)

            masks = get_split_masks(chunk)

            for split_name, mask in masks.items():

                part = chunk.loc[
                    mask, KEEP_COLUMNS
                ]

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

    # Verify records are conserved.
    split_total = sum(
        value["transactions"]
        for value in stats.values()
    )

    if split_total != total_rows:
        raise RuntimeError(
            "Transaction count mismatch across splits."
        )

    for path in OUTPUT_PATHS.values():

        if not path.exists():
            raise RuntimeError(
                f"Output missing: {path}"
            )

    manifest = build_manifest(stats, total_rows)

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(manifest, file, indent=4)

    print("\n" + "=" * 60)
    print("PRIMARY DATASET PREPARATION RESULTS")
    print("=" * 60)

    for name, values in stats.items():

        total = values["transactions"]
        fraud = values["fraud"]

        print(f"\n{name.upper()}")
        print(f"Transactions: {total:,}")
        print(f"Fraud: {fraud:,}")
        print(f"Legitimate: {values['legitimate']:,}")
        print(
            f"Fraud rate: {fraud / total * 100:.4f}%"
        )

        print(
            "File size:",
            f"{OUTPUT_PATHS[name].stat().st_size / 1024**2:.2f} MB"
        )

    print("\nManifest:", manifest_path)
    print("\nVOLUME-BASED DATA PREPARATION COMPLETED!")


if __name__ == "__main__":
    main()