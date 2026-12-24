
from pathlib import Path
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "dataset/processed/graph/edges/train_edges.parquet"
)

OUTPUT_DIR = ROOT / "dataset/processed/graph/targets"

OUTPUT_FILE = OUTPUT_DIR / "train_targets_1to50.parquet"

MANIFEST_FILE = (
    OUTPUT_DIR / "train_targets_1to50_manifest.json"
)

BATCH_SIZE = 250_000
NEGATIVES_PER_POSITIVE = 50
RANDOM_SEED = 42

TARGET_COLUMNS = [
    "edge_id",
    "src_node",
    "dst_node",
    "step",
    "edge_time",
    "type_code",
    "amount_log1p",
    "hour_sin",
    "hour_cos",
    "sender_prev_out_count",
    "sender_prev_in_count",
    "sender_prev_out_amount",
    "sender_prev_in_amount",
    "sender_prev_avg_out_amount",
    "sender_prev_avg_in_amount",
    "sender_has_prior_activity",
    "sender_steps_since_last_activity",
    "receiver_prev_in_count",
    "receiver_prev_out_count",
    "receiver_prev_in_amount",
    "receiver_prev_out_amount",
    "receiver_prev_avg_in_amount",
    "receiver_prev_avg_out_amount",
    "receiver_has_prior_activity",
    "receiver_steps_since_last_activity",
    "isFraud",
]


def count_classes(parquet):
    print("\nSTEP 1: COUNTING TRAINING CLASSES")
    print("-" * 65)

    fraud_count = 0
    legitimate_count = 0
    total_rows = 0

    for batch in parquet.iter_batches(
        columns=["isFraud"],
        batch_size=BATCH_SIZE,
    ):
        labels = batch.column(0).to_numpy(
            zero_copy_only=False
        )

        fraud_count += int(np.count_nonzero(labels == 1))
        legitimate_count += int(np.count_nonzero(labels == 0))
        total_rows += len(labels)

    if fraud_count == 0 or legitimate_count == 0:
        raise RuntimeError("Both classes must be present.")

    print(f"Total training rows: {total_rows:,}")
    print(f"Fraud transactions: {fraud_count:,}")
    print(f"Legitimate transactions: {legitimate_count:,}")

    return total_rows, fraud_count, legitimate_count


def select_training_indices(
    parquet,
    fraud_count,
    legitimate_count,
):
    print("\nSTEP 2: SELECTING TRAINING TARGETS")
    print("-" * 65)

    negative_target_count = min(
        fraud_count * NEGATIVES_PER_POSITIVE,
        legitimate_count,
    )

    rng = np.random.default_rng(RANDOM_SEED)

    positive_indices = []

    reservoir_indices = np.empty(0, dtype=np.int64)
    reservoir_scores = np.empty(0, dtype=np.float64)

    row_offset = 0

    for batch in parquet.iter_batches(
        columns=["isFraud"],
        batch_size=BATCH_SIZE,
    ):
        labels = batch.column(0).to_numpy(
            zero_copy_only=False
        ).astype(np.int8, copy=False)

        positive_local = np.flatnonzero(labels == 1)
        negative_local = np.flatnonzero(labels == 0)

        if len(positive_local):
            positive_indices.extend(
                (row_offset + positive_local).tolist()
            )

        if len(negative_local):
            negative_global = (
                row_offset + negative_local
            ).astype(np.int64)

            scores = rng.random(len(negative_global))

            candidate_indices = np.concatenate([
                reservoir_indices,
                negative_global,
            ])

            candidate_scores = np.concatenate([
                reservoir_scores,
                scores,
            ])

            if len(candidate_indices) > negative_target_count:
                keep = np.argpartition(
                    candidate_scores,
                    negative_target_count - 1,
                )[:negative_target_count]

                reservoir_indices = candidate_indices[keep]
                reservoir_scores = candidate_scores[keep]

            else:
                reservoir_indices = candidate_indices
                reservoir_scores = candidate_scores

        row_offset += len(labels)

        if row_offset % 1_000_000 < BATCH_SIZE:
            print(f"Scanned rows: {row_offset:,}")

    if len(positive_indices) != fraud_count:
        raise RuntimeError("Positive target count mismatch.")

    if len(reservoir_indices) != negative_target_count:
        raise RuntimeError("Negative target sampling incomplete.")

    selected_indices = np.concatenate([
        np.asarray(positive_indices, dtype=np.int64),
        reservoir_indices,
    ])

    selected_indices.sort()

    if len(np.unique(selected_indices)) != len(selected_indices):
        raise RuntimeError("Duplicate target row indices detected.")

    print(f"\nSelected fraudulent targets: {len(positive_indices):,}")
    print(f"Selected legitimate targets: {len(reservoir_indices):,}")
    print(f"Total selected targets: {len(selected_indices):,}")

    return selected_indices, negative_target_count


def write_sampled_targets(parquet, selected_indices):
    print("\nSTEP 3: WRITING SAMPLED TARGET DATASET")
    print("-" * 65)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_FILE}. "
            "Move or remove it before regenerating."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    writer = None
    row_offset = 0
    written_rows = 0

    try:
        for batch in parquet.iter_batches(
            columns=TARGET_COLUMNS,
            batch_size=BATCH_SIZE,
        ):
            end_offset = row_offset + len(batch)

            left = np.searchsorted(
                selected_indices,
                row_offset,
                side="left",
            )

            right = np.searchsorted(
                selected_indices,
                end_offset,
                side="left",
            )

            if right > left:
                local_indices = (
                    selected_indices[left:right] - row_offset
                )

                selected_table = (
                    pa.Table.from_batches([batch]).take(
                        pa.array(
                            local_indices,
                            type=pa.int64(),
                        )
                    )
                )

                if writer is None:
                    writer = pq.ParquetWriter(
                        OUTPUT_FILE,
                        selected_table.schema,
                        compression="zstd",
                    )

                writer.write_table(selected_table)
                written_rows += selected_table.num_rows

            row_offset = end_offset

            if row_offset % 1_000_000 < BATCH_SIZE:
                print(
                    f"Source rows scanned: {row_offset:,} | "
                    f"Targets written: {written_rows:,}"
                )

    finally:
        if writer is not None:
            writer.close()

    if written_rows != len(selected_indices):
        raise RuntimeError(
            f"Expected {len(selected_indices):,} rows, "
            f"wrote {written_rows:,}."
        )

    return written_rows


def main():
    print("=" * 70)
    print("FRAUDSHIELD AI")
    print("TEMPORAL GRAPH TRAINING TARGET PREPARATION")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    parquet = pq.ParquetFile(INPUT_FILE)

    missing = set(TARGET_COLUMNS) - set(
        parquet.schema_arrow.names
    )

    if missing:
        raise ValueError(
            f"Missing input columns: {sorted(missing)}"
        )

    (
        total_rows,
        fraud_count,
        legitimate_count,
    ) = count_classes(parquet)

    selected_indices, negative_count = select_training_indices(
        parquet,
        fraud_count,
        legitimate_count,
    )

    written_rows = write_sampled_targets(
        parquet,
        selected_indices,
    )

    actual_parquet = pq.ParquetFile(OUTPUT_FILE)

    if actual_parquet.metadata.num_rows != written_rows:
        raise RuntimeError("Output Parquet row count mismatch.")

    manifest = {
        "project": "FraudShield AI",
        "dataset": "PaySim",
        "purpose": "Temporal graph supervised training targets",
        "source": str(INPUT_FILE.relative_to(ROOT)),
        "output": str(OUTPUT_FILE.relative_to(ROOT)),
        "source_training_rows": total_rows,
        "positive_targets": fraud_count,
        "negative_targets": negative_count,
        "total_targets": written_rows,
        "negative_to_positive_ratio": (
            negative_count / fraud_count
        ),
        "random_seed": RANDOM_SEED,
        "sampling_method": (
            "Retain all positives and uniformly sample "
            "negative rows without replacement."
        ),
        "fit_split": "train",
        "validation_used": False,
        "test_used": False,
        "graph_context_policy": (
            "Use the full training edge graph with "
            "temporal sampling; exclude same-step and future edges."
        ),
    }

    with MANIFEST_FILE.open("w") as f:
        json.dump(manifest, f, indent=2)

    print("\nTRAINING TARGET VALIDATION")
    print("-" * 65)
    print(f"Source rows: {total_rows:,}")
    print(f"Fraud targets: {fraud_count:,}")
    print(f"Legitimate targets: {negative_count:,}")
    print(f"Total targets: {written_rows:,}")
    print(
        f"Negative-to-positive ratio: "
        f"1:{negative_count / fraud_count:.0f}"
    )
    print("All positive cases retained: PASS")
    print("Negative sampling without replacement: PASS")
    print("Output row count: PASS")
    print("Validation/test isolation: PASS")

    print(f"\nDataset: {OUTPUT_FILE.relative_to(ROOT)}")
    print(f"Manifest: {MANIFEST_FILE.relative_to(ROOT)}")
    print("\nGRAPH TRAINING TARGET PREPARATION COMPLETE")


if __name__ == "__main__":
    main()
