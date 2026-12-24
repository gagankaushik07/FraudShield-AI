
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader


ROOT = Path(__file__).resolve().parents[1]

EDGE_FILE = (
    ROOT / "dataset/processed/graph/edges/train_edges.parquet"
)

TARGET_FILE = (
    ROOT / "dataset/processed/graph/targets/train_targets_1to50.parquet"
)

EXPECTED_NODES = 9_073_900

GRAPH_BATCH_SIZE = 250_000

PERIODS = [
    (1, 81),
    (82, 162),
    (163, 243),
    (244, 323),
]

SEED = 42


def select_targets():
    print("\nSTEP 1: SELECTING TARGETS ACROSS TIME")
    print("-" * 65)

    table = pq.read_table(
        TARGET_FILE,
        columns=[
            "src_node",
            "dst_node",
            "step",
            "edge_time",
            "isFraud",
        ],
    )

    src = table["src_node"].to_numpy().copy()
    dst = table["dst_node"].to_numpy().copy()
    steps = table["step"].to_numpy().copy()
    times = table["edge_time"].to_numpy().copy()
    labels = table["isFraud"].to_numpy().copy()

    rng = np.random.default_rng(SEED)

    selected = []

    for start, end in PERIODS:
        period_mask = (
            (steps >= start)
            & (steps <= end)
            & (steps >= 2)
        )

        for label in (1, 0):
            candidates = np.flatnonzero(
                period_mask & (labels == label)
            )

            if len(candidates) == 0:
                raise RuntimeError(
                    f"No class-{label} target in "
                    f"steps {start}-{end}."
                )

            selected.append(
                int(rng.choice(candidates))
            )

    selected = np.asarray(selected, dtype=np.int64)

    selected_steps = steps[selected].astype(np.int64)
    selected_times = times[selected].astype(np.int64)
    selected_labels = labels[selected].astype(np.float32)

    if not np.array_equal(
        selected_times,
        2 * selected_steps,
    ):
        raise RuntimeError("Invalid target timestamp.")

    edge_index = torch.from_numpy(
        np.stack([
            src[selected].astype(np.int64),
            dst[selected].astype(np.int64),
        ]).copy()
    )

    edge_label = torch.from_numpy(
        selected_labels.copy()
    )

    # Strictly earlier than target transaction timestamp.
    edge_label_time = torch.from_numpy(
        (selected_times - 1).copy()
    )

    print(f"Targets selected: {len(selected)}")
    print(f"Fraud targets: {int(selected_labels.sum())}")
    print(f"Legitimate targets: {len(selected) - int(selected_labels.sum())}")

    for i, idx in enumerate(selected):
        print(
            f"Target {i + 1}: "
            f"step={selected_steps[i]}, "
            f"label={int(selected_labels[i])}, "
            f"cutoff={selected_times[i] - 1}"
        )

    return edge_index, edge_label, edge_label_time


def load_graph():
    print("\nSTEP 2: LOADING TRAINING GRAPH")
    print("-" * 65)

    parquet = pq.ParquetFile(EDGE_FILE)

    total_edges = parquet.metadata.num_rows

    edge_index = torch.empty(
        (2, total_edges * 2),
        dtype=torch.long,
    )

    edge_time = torch.empty(
        total_edges * 2,
        dtype=torch.long,
    )

    cursor = 0

    for batch in parquet.iter_batches(
        columns=[
            "src_node",
            "dst_node",
            "edge_time",
        ],
        batch_size=GRAPH_BATCH_SIZE,
    ):
        src = batch.column(0).to_numpy().copy()
        dst = batch.column(1).to_numpy().copy()
        times = batch.column(2).to_numpy().copy()

        count = len(src)

        start = cursor
        end = start + count

        reverse_start = total_edges + start
        reverse_end = total_edges + end

        edge_index[0, start:end] = torch.from_numpy(src)
        edge_index[1, start:end] = torch.from_numpy(dst)

        edge_index[0, reverse_start:reverse_end] = torch.from_numpy(dst)
        edge_index[1, reverse_start:reverse_end] = torch.from_numpy(src)

        edge_time[start:end] = torch.from_numpy(times)
        edge_time[reverse_start:reverse_end] = torch.from_numpy(times)

        cursor = end

        if cursor % 1_000_000 < GRAPH_BATCH_SIZE:
            print(f"Loaded forward edges: {cursor:,}/{total_edges:,}")

    if cursor != total_edges:
        raise RuntimeError("Graph edge count mismatch.")

    data = Data(
        edge_index=edge_index,
        edge_time=edge_time,
        num_nodes=EXPECTED_NODES,
    )

    print(f"Forward edges: {total_edges:,}")
    print(f"Bidirectional relationships: {data.num_edges:,}")
    print(f"Account nodes: {data.num_nodes:,}")

    return data


def test_sampler(data, edge_index, labels, target_times):
    print("\nSTEP 3: TESTING MIXED-TIME TEMPORAL SAMPLING")
    print("-" * 65)

    loader = LinkNeighborLoader(
        data=data,
        num_neighbors=[10, 5],
        edge_label_index=edge_index,
        edge_label=labels,
        edge_label_time=target_times,
        time_attr="edge_time",
        temporal_strategy="uniform",
        batch_size=1,
        shuffle=False,
        num_workers=0,
        filter_per_worker=False,
    )

    processed = 0

    for batch in loader:
        target_id = int(batch.input_id.item())

        cutoff = int(target_times[target_id].item())

        sampled_times = batch.edge_time

        if sampled_times.numel() > 0:
            latest = int(sampled_times.max().item())

            if latest >= cutoff:
                raise RuntimeError(
                    f"Temporal leakage detected: "
                    f"sampled={latest}, cutoff={cutoff}"
                )
        else:
            latest = None

        processed += 1

        print(
            f"Target {target_id + 1}: "
            f"cutoff={cutoff}, "
            f"latest_sampled={latest}, "
            f"nodes={batch.num_nodes}, "
            f"edges={batch.num_edges} — PASS"
        )

    if processed != len(target_times):
        raise RuntimeError(
            f"Expected {len(target_times)} targets, got {processed}."
        )

    print("\nMIXED-TIME SAMPLING SUMMARY")
    print("-" * 65)
    print(f"Targets processed: {processed}")
    print("Individual temporal cutoffs: PASS")
    print("Same-step exclusion: PASS")
    print("Future-edge exclusion: PASS")
    print("\nMIXED-TIME TEMPORAL SAMPLING PASSED")


def main():
    print("=" * 70)
    print("FRAUDSHIELD AI")
    print("MIXED-TIMESTAMP TEMPORAL SAMPLING TEST")
    print("=" * 70)

    edge_index, labels, target_times = select_targets()
    data = load_graph()

    test_sampler(
        data,
        edge_index,
        labels,
        target_times,
    )


if __name__ == "__main__":
    main()
