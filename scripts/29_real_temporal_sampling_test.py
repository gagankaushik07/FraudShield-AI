
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader


ROOT = Path(__file__).resolve().parents[1]

GRAPH_DIR = ROOT / "dataset/processed/graph"
EDGE_DIR = GRAPH_DIR / "edges"

TRAIN_FILE = EDGE_DIR / "train_edges.parquet"
VALIDATION_FILE = EDGE_DIR / "validation_edges.parquet"

EXPECTED_NODES = 9_073_900

TARGET_STEP = 324
TARGET_BATCH_SIZE = 256
LOADER_BATCH_SIZE = 64
BATCH_SIZE = 500_000

# Simulation step 324 has edge_time 648.
# Use an inclusive cutoff of 647 to exclude step 324.
TEMPORAL_CUTOFF = 2 * TARGET_STEP - 1


def load_context_graph():

    print("\nSTEP 1: LOADING HISTORICAL GRAPH CONTEXT")
    print("-" * 65)

    files = [TRAIN_FILE, VALIDATION_FILE]

    total_edges = sum(
        pq.ParquetFile(path).metadata.num_rows
        for path in files
    )

    edge_index = torch.empty(
        (2, total_edges),
        dtype=torch.long,
    )

    edge_time = torch.empty(
        total_edges,
        dtype=torch.long,
    )

    cursor = 0

    for path in files:

        parquet = pq.ParquetFile(path)

        print(f"Reading: {path.name}")

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=[
                "src_node",
                "dst_node",
                "edge_time",
            ],
        ):

            src = batch.column("src_node").to_numpy(
                zero_copy_only=False
            )

            dst = batch.column("dst_node").to_numpy(
                zero_copy_only=False
            )

            times = batch.column("edge_time").to_numpy(
                zero_copy_only=False
            )

            end = cursor + len(src)

            edge_index[0, cursor:end] = torch.from_numpy(
                np.asarray(src, dtype=np.int64)
            )

            edge_index[1, cursor:end] = torch.from_numpy(
                np.asarray(dst, dtype=np.int64)
            )

            edge_time[cursor:end] = torch.from_numpy(
                np.asarray(times, dtype=np.int64)
            )

            cursor = end

            if cursor % 1_000_000 < BATCH_SIZE:
                print(f"Loaded context edges: {cursor:,}")

    if cursor != total_edges:
        raise ValueError("Context edge count mismatch.")

    if edge_time.numel() != total_edges:
        raise ValueError("Context timestamp count mismatch.")

    data = Data(
        edge_index=edge_index,
        edge_time=edge_time,
        num_nodes=EXPECTED_NODES,
    )

    print(f"\nTotal context edges: {total_edges:,}")
    print(f"Total graph nodes: {EXPECTED_NODES:,}")
    print(f"Edge index shape: {tuple(edge_index.shape)}")

    return data


def load_validation_targets():

    print("\nSTEP 2: SELECTING VALIDATION TARGETS")
    print("-" * 65)

    table = pq.read_table(
        VALIDATION_FILE,
        columns=[
            "src_node",
            "dst_node",
            "step",
            "edge_time",
            "isFraud",
        ],
        filters=[
            ("step", "=", TARGET_STEP)
        ],
    )

    if table.num_rows < TARGET_BATCH_SIZE:
        raise ValueError(
            "Not enough validation transactions at target step."
        )

    table = table.slice(
        0,
        TARGET_BATCH_SIZE,
    )

    src = table.column("src_node").to_numpy(
        zero_copy_only=False
    ).astype(np.int64, copy=False)

    dst = table.column("dst_node").to_numpy(
        zero_copy_only=False
    ).astype(np.int64, copy=False)

    steps = table.column("step").to_numpy(
        zero_copy_only=False
    )

    times = table.column("edge_time").to_numpy(
        zero_copy_only=False
    )

    labels = table.column("isFraud").to_numpy(
        zero_copy_only=False
    ).astype(np.float32, copy=False)

    if not np.all(steps == TARGET_STEP):
        raise ValueError("Unexpected validation target step.")

    if not np.all(times == 2 * TARGET_STEP):
        raise ValueError("Unexpected target timestamps.")

    edge_label_index = torch.from_numpy(
        np.stack([src, dst])
    )

    edge_label = torch.from_numpy(labels)

    edge_label_time = torch.full(
        (TARGET_BATCH_SIZE,),
        TEMPORAL_CUTOFF,
        dtype=torch.long,
    )

    print("Target transactions:", TARGET_BATCH_SIZE)
    print("Target simulation step:", TARGET_STEP)
    print("Target edge timestamp:", 2 * TARGET_STEP)
    print("Sampling cutoff:", TEMPORAL_CUTOFF)
    print("Fraud labels in targets:", int(labels.sum()))

    return edge_label_index, edge_label, edge_label_time


def run_temporal_sampling(data):

    print("\nSTEP 3: RUNNING REAL TEMPORAL SAMPLER")
    print("-" * 65)

    targets, labels, target_times = load_validation_targets()

    loader = LinkNeighborLoader(
        data=data,
        num_neighbors=[10, 5],
        edge_label_index=targets,
        edge_label=labels,
        edge_label_time=target_times,
        time_attr="edge_time",
        temporal_strategy="uniform",
        batch_size=LOADER_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        filter_per_worker=False,
    )

    processed = 0
    sampled_total = 0
    node_total = 0
    maximum_sampled_time = -1
    minimum_sampled_time = None

    for batch_number, batch in enumerate(loader, start=1):

        sampled_times = batch.edge_time

        if sampled_times.numel() == 0:
            print(f"Batch {batch_number}: no historical edges.")
        else:

            batch_max = int(sampled_times.max())
            batch_min = int(sampled_times.min())

            maximum_sampled_time = max(
                maximum_sampled_time,
                batch_max,
            )

            if minimum_sampled_time is None:
                minimum_sampled_time = batch_min
            else:
                minimum_sampled_time = min(
                    minimum_sampled_time,
                    batch_min,
                )

            # Primary temporal leakage check.
            if torch.any(
                sampled_times >= TEMPORAL_CUTOFF
            ):
                raise RuntimeError(
                    "TEMPORAL LEAKAGE: same-step or future edge sampled."
                )

            sampled_steps = sampled_times // 2

            if torch.any(sampled_steps >= TARGET_STEP):
                raise RuntimeError(
                    "TEMPORAL LEAKAGE: invalid simulation step."
                )

            sampled_total += sampled_times.numel()

        processed += batch.edge_label.numel()
        node_total += batch.num_nodes

        print(
            f"Batch {batch_number}: "
            f"targets={batch.edge_label.numel():,}, "
            f"sampled_edges={sampled_times.numel():,}, "
            f"sampled_nodes={batch.num_nodes:,}"
        )

    if processed != TARGET_BATCH_SIZE:
        raise RuntimeError(
            f"Expected {TARGET_BATCH_SIZE} targets, "
            f"processed {processed}."
        )

    print("\nTEMPORAL SAMPLING SUMMARY")
    print("-" * 65)
    print("Targets processed:", processed)
    print("Total sampled edges:", sampled_total)
    print("Cumulative sampled-node count:", node_total)

    print(
        "Minimum sampled edge time:",
        minimum_sampled_time,
    )

    print(
        "Maximum sampled edge time:",
        maximum_sampled_time,
    )

    print("Target cutoff:", TEMPORAL_CUTOFF)

    print("\nVALIDATION CHECKS")
    print("All targets processed: PASS")
    print("Same-step edges excluded: PASS")
    print("Future edges excluded: PASS")
    print("Historical timestamp integrity: PASS")


def main():

    print("=" * 65)
    print("FRAUDSHIELD AI")
    print("REAL TRANSACTION GRAPH TEMPORAL SAMPLING TEST")
    print("=" * 65)

    for path in [TRAIN_FILE, VALIDATION_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)

    data = load_context_graph()

    run_temporal_sampling(data)

    del data

    print("\n" + "=" * 65)
    print("REAL GRAPH TEMPORAL SAMPLING TEST PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()