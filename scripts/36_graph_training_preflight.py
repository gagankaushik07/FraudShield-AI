
from pathlib import Path
import importlib.util
import resource
import gc

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from torch_geometric.loader import LinkNeighborLoader


ROOT = Path(__file__).resolve().parents[1]

PROTOTYPE_FILE = ROOT / "scripts/32_temporal_graphsage_prototype.py"

TRAIN_FILE = (
    ROOT / "dataset/processed/graph/edges/train_edges.parquet"
)

TARGET_FILE = (
    ROOT / "dataset/processed/graph/targets/train_targets_1to50.parquet"
)

EXPECTED_NODES = 9_073_900
NEIGHBORS = [10, 5]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def memory_mib():
    # Linux ru_maxrss is reported in KiB.
    return resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss / 1024


def load_prototype_module():
    spec = importlib.util.spec_from_file_location(
        "fraudshield_graphsage_prototype",
        PROTOTYPE_FILE,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load prototype module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def select_targets(module, scaler):
    print("\nSTEP 1: SELECTING MULTI-PERIOD TARGETS")
    print("-" * 65)

    columns = [
        "src_node",
        "dst_node",
        "step",
        "edge_time",
        "isFraud",
    ] + module.INPUT_COLUMNS

    table = pq.read_table(
        TARGET_FILE,
        columns=columns,
    )

    steps = table["step"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    labels = table["isFraud"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    rng = np.random.default_rng(42)

    periods = [
        (1, 81),
        (82, 162),
        (163, 243),
        (244, 323),
    ]

    selected = []

    for start, end in periods:
        for label in (1, 0):
            candidates = np.flatnonzero(
                (steps >= start)
                & (steps <= end)
                & (steps >= 2)
                & (labels == label)
            )

            if len(candidates) == 0:
                raise RuntimeError(
                    f"No class-{label} candidates "
                    f"for steps {start}-{end}."
                )

            selected.append(
                int(rng.choice(candidates))
            )

    selected = np.asarray(selected, dtype=np.int64)

    selected_table = table.take(
        pa.array(selected, type=pa.int64())
    )

    features = module.transform_batch(
        selected_table,
        scaler,
    )

    src = selected_table["src_node"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    dst = selected_table["dst_node"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    times = selected_table["edge_time"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    target_labels = selected_table["isFraud"].to_numpy(
        zero_copy_only=False
    ).astype(np.float32)

    steps_selected = selected_table["step"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    if not np.array_equal(times, 2 * steps_selected):
        raise RuntimeError("Invalid target timestamps.")

    target_edge_index = torch.from_numpy(
        np.stack([src, dst]).copy()
    ).long()

    target_labels = torch.from_numpy(
        target_labels.copy()
    )

    target_times = torch.from_numpy(
        (times - 1).copy()
    ).long()

    target_features = torch.from_numpy(
        features.copy()
    ).float()

    print(f"Targets selected: {len(selected)}")
    print(f"Fraud targets: {int(target_labels.sum().item())}")
    print(
        "Legitimate targets: "
        f"{len(target_labels) - int(target_labels.sum().item())}"
    )

    del table, selected_table

    return (
        target_edge_index,
        target_labels,
        target_times,
        target_features,
    )


def build_full_training_graph(module, scaler):
    print("\nSTEP 2: BUILDING FULL TRAINING GRAPH")
    print("-" * 65)

    parquet = pq.ParquetFile(TRAIN_FILE)
    expected_edges = parquet.metadata.num_rows

    # Step 324 is immediately after the last training step.
    # Therefore, all training edges are included.
    cutoff = 2 * 324 - 1

    data = module.load_historical_graph(
        target_step=324,
        expected_edges=expected_edges,
        scaler=scaler,
        cutoff=cutoff,
    )

    expected_relationships = expected_edges * 2

    if data.num_edges != expected_relationships:
        raise RuntimeError("Unexpected graph relationship count.")

    if data.num_nodes != EXPECTED_NODES:
        raise RuntimeError("Unexpected graph node count.")

    if data.edge_attr.shape[1] != 24:
        raise RuntimeError("Unexpected edge feature dimensions.")

    if not torch.isfinite(data.edge_attr).all():
        raise RuntimeError("Non-finite graph features detected.")

    print(f"Graph relationships: {data.num_edges:,}")
    print(f"Graph nodes: {data.num_nodes:,}")
    print(f"Edge feature dimensions: {data.edge_attr.size(1)}")
    print(f"Peak process RAM so far: {memory_mib():.2f} MiB")

    return data


def test_full_graph_sampler(
    data,
    target_edge_index,
    target_labels,
    target_times,
):
    print("\nSTEP 3: TESTING FULL GRAPH NEIGHBOR SAMPLING")
    print("-" * 65)

    loader = LinkNeighborLoader(
        data=data,
        num_neighbors=NEIGHBORS,
        edge_label_index=target_edge_index,
        edge_label=target_labels,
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

        if batch.edge_attr.size(1) != 24:
            raise RuntimeError("Sampled feature dimension mismatch.")

        if batch.edge_time.numel():
            latest = int(batch.edge_time.max().item())

            if latest >= cutoff:
                raise RuntimeError(
                    f"Temporal leakage detected: "
                    f"sampled={latest}, cutoff={cutoff}"
                )
        else:
            latest = None

        # Transfer only the sampled subgraph to the GPU.
        batch = batch.to(DEVICE)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        processed += 1

        print(
            f"Target {target_id + 1}: "
            f"cutoff={cutoff}, "
            f"latest={latest}, "
            f"nodes={batch.num_nodes}, "
            f"edges={batch.num_edges} — PASS"
        )

    if processed != len(target_times):
        raise RuntimeError("Not all preflight targets were processed.")

    print(f"\nTargets processed: {processed}")
    print("24-dimensional sampled edge attributes: PASS")
    print("Temporal integrity: PASS")
    print("GPU batch transfer: PASS")


def main():
    print("=" * 70)
    print("FRAUDSHIELD AI")
    print("FULL GRAPH TRAINING MEMORY PREFLIGHT")
    print("=" * 70)

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")
    print(f"Device: {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()

    print(f"Initial peak process RAM: {memory_mib():.2f} MiB")

    module = load_prototype_module()
    scaler = module.load_scaler()

    (
        target_edge_index,
        target_labels,
        target_times,
        target_features,
    ) = select_targets(module, scaler)

    data = build_full_training_graph(
        module,
        scaler,
    )

    test_full_graph_sampler(
        data,
        target_edge_index,
        target_labels,
        target_times,
    )

    print("\nSTEP 4: RESOURCE SUMMARY")
    print("-" * 65)

    print(f"Peak process RAM: {memory_mib():.2f} MiB")

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

        allocated = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        )

        reserved = (
            torch.cuda.max_memory_reserved()
            / (1024 ** 2)
        )

        print(f"Peak GPU allocated: {allocated:.2f} MiB")
        print(f"Peak GPU reserved: {reserved:.2f} MiB")

    print("\nFull graph feature loading: PASS")
    print("Full graph temporal sampling: PASS")
    print("Sampled GPU transfer: PASS")
    print("\nGRAPH TRAINING PREFLIGHT COMPLETE")

    del data
    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
