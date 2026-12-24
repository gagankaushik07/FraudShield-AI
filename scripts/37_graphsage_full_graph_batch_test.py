
from pathlib import Path
import importlib.util
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from torch_geometric.loader import LinkNeighborLoader


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROTOTYPE_FILE = ROOT / "scripts/32_temporal_graphsage_prototype.py"

TRAIN_FILE = (
    ROOT / "dataset/processed/graph/edges/train_edges.parquet"
)

TARGET_FILE = (
    ROOT / "dataset/processed/graph/targets/train_targets_1to50.parquet"
)

TARGET_STEP = 212
TARGETS_PER_CLASS = 32

BATCH_SIZE = 64
NEIGHBORS = [10, 5]
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD GRAPHSAGE PROTOTYPE
# ============================================================

def load_prototype():

    spec = importlib.util.spec_from_file_location(
        "fraudshield_prototype",
        PROTOTYPE_FILE,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load GraphSAGE prototype."
        )

    module = importlib.util.module_from_spec(spec)

    # Register before execution for PyG MessagePassing inspection.
    sys.modules[spec.name] = module

    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise

    return module


# ============================================================
# SELECT 32 FRAUD + 32 LEGITIMATE TARGETS
# ============================================================

def select_batch_targets(module, scaler):

    print("\nSTEP 1: SELECTING 64 TRAINING TARGETS")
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
        filters=[("step", "=", TARGET_STEP)],
    )

    steps = table["step"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    labels = table["isFraud"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)

    if len(positive) < TARGETS_PER_CLASS:
        raise RuntimeError(
            f"Insufficient fraud targets at step {TARGET_STEP}: "
            f"{len(positive)}"
        )

    if len(negative) < TARGETS_PER_CLASS:
        raise RuntimeError(
            f"Insufficient legitimate targets at step {TARGET_STEP}: "
            f"{len(negative)}"
        )

    rng = np.random.default_rng(SEED)

    selected_positive = rng.choice(
        positive,
        size=TARGETS_PER_CLASS,
        replace=False,
    )

    selected_negative = rng.choice(
        negative,
        size=TARGETS_PER_CLASS,
        replace=False,
    )

    selected = np.concatenate([
        selected_positive,
        selected_negative,
    ])

    rng.shuffle(selected)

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

    selected_steps = selected_table["step"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    selected_times = selected_table["edge_time"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    selected_labels = selected_table["isFraud"].to_numpy(
        zero_copy_only=False
    ).astype(np.float32)

    # All targets must belong to the selected simulation step.
    if not np.all(selected_steps == TARGET_STEP):
        raise RuntimeError("Mixed target steps detected.")

    # Validate transaction timestamp encoding.
    if not np.array_equal(
        selected_times,
        2 * selected_steps,
    ):
        raise RuntimeError("Target timestamp validation failed.")

    fraud_count = int(selected_labels.sum())
    legitimate_count = len(selected_labels) - fraud_count

    if fraud_count != TARGETS_PER_CLASS:
        raise RuntimeError("Fraud target count mismatch.")

    if legitimate_count != TARGETS_PER_CLASS:
        raise RuntimeError("Legitimate target count mismatch.")

    edge_index = torch.from_numpy(
        np.stack([src, dst]).copy()
    ).long()

    edge_labels = torch.from_numpy(
        selected_labels.copy()
    ).float()

    # Strictly earlier than the target transaction timestamp.
    cutoff = 2 * TARGET_STEP - 1

    edge_label_time = torch.full(
        (BATCH_SIZE,),
        cutoff,
        dtype=torch.long,
    )

    target_features = torch.from_numpy(
        features.copy()
    ).float()

    print(f"Target simulation step: {TARGET_STEP}")
    print(f"Targets: {BATCH_SIZE}")
    print(f"Fraud: {fraud_count}")
    print(f"Legitimate: {legitimate_count}")
    print(f"Target timestamp: {2 * TARGET_STEP}")
    print(f"Temporal cutoff: {cutoff}")
    print(f"Feature dimensions: {target_features.size(1)}")

    del table, selected_table

    return (
        edge_index,
        edge_labels,
        edge_label_time,
        target_features,
        cutoff,
    )


# ============================================================
# BUILD FULL TRAINING GRAPH
# ============================================================

def build_full_training_graph(module, scaler):

    print("\nSTEP 2: LOADING FULL TRAINING GRAPH")
    print("-" * 65)

    parquet = pq.ParquetFile(TRAIN_FILE)

    expected_edges = parquet.metadata.num_rows

    # Load complete training history into CPU graph storage.
    # Temporal sampler applies the target-specific cutoff.
    data = module.load_historical_graph(
        target_step=324,
        expected_edges=expected_edges,
        scaler=scaler,
        cutoff=647,
    )

    if data.num_edges != expected_edges * 2:
        raise RuntimeError("Graph relationship count mismatch.")

    if data.num_nodes != 9_073_900:
        raise RuntimeError("Graph node count mismatch.")

    if data.edge_attr.size(1) != 24:
        raise RuntimeError("Expected 24 edge feature dimensions.")

    if not torch.isfinite(data.edge_attr).all():
        raise RuntimeError("Non-finite graph edge features.")

    print("\nFull training graph validation: PASS")

    return data


# ============================================================
# CREATE TEMPORAL NEIGHBOR LOADER
# ============================================================

def create_temporal_loader(
    data,
    target_edge_index,
    target_labels,
    target_times,
):

    print("\nSTEP 3: INITIALIZING TEMPORAL LOADER")
    print("-" * 65)

    loader = LinkNeighborLoader(
        data=data,
        num_neighbors=NEIGHBORS,
        edge_label_index=target_edge_index,
        edge_label=target_labels,
        edge_label_time=target_times,
        time_attr="edge_time",
        temporal_strategy="uniform",
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        filter_per_worker=False,
    )

    print(f"Neighbor fanout: {NEIGHBORS}")
    print(f"Batch size: {BATCH_SIZE}")
    print("Temporal sampling: enabled")

    return loader


# ============================================================
# INITIALIZE MODEL
# ============================================================

def initialize_model(module):

    model = module.TemporalGraphSAGE(
        hidden_channels=32,
        edge_channels=24,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-5,
    )

    criterion = torch.nn.BCEWithLogitsLoss()

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Model parameters: {parameter_count:,}")

    return model, optimizer, criterion


# ============================================================
# ONE REAL GPU TRAINING UPDATE
# ============================================================

def run_training_batch(
    model,
    optimizer,
    criterion,
    loader,
    target_features,
    target_times,
    cutoff,
):

    print("\nSTEP 4: RUNNING FORWARD AND BACKWARD")
    print("-" * 65)

    # Every target has the same cutoff in this test.
    if torch.unique(target_times).numel() != 1:
        raise RuntimeError(
            "This batch test requires a single common cutoff."
        )

    if int(target_times[0].item()) != cutoff:
        raise RuntimeError("Target cutoff mismatch.")

    model.train()

    batch = next(iter(loader))
    batch = batch.to(DEVICE)

    if batch.num_edges == 0:
        raise RuntimeError(
            "No historical edges sampled. "
            "Cannot perform this graph batch test."
        )

    if batch.edge_attr.size(1) != 24:
        raise RuntimeError(
            "Sampled edge feature dimension mismatch."
        )

    # Because all target transactions have the same timestamp,
    # one batch-level check is valid for every sampled edge.
    if batch.edge_time.numel():
        latest_sampled = int(batch.edge_time.max().item())

        if latest_sampled >= cutoff:
            raise RuntimeError(
                f"Temporal leakage detected: "
                f"latest={latest_sampled}, cutoff={cutoff}"
            )
    else:
        latest_sampled = None

    if not hasattr(batch, "input_id"):
        raise RuntimeError("Missing target input_id mapping.")

    target_ids = batch.input_id.long()

    if target_ids.numel() != batch.edge_label.numel():
        raise RuntimeError("Target mapping size mismatch.")

    if target_ids.min().item() < 0:
        raise RuntimeError("Invalid target mapping.")

    if target_ids.max().item() >= len(target_features):
        raise RuntimeError("Target feature index out of bounds.")

    target_features = target_features.to(DEVICE)

    optimizer.zero_grad(set_to_none=True)

    logits = model(
        batch,
        target_features,
    )

    labels = batch.edge_label.float()

    if logits.shape != labels.shape:
        raise RuntimeError(
            "Prediction and label dimensions mismatch."
        )

    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite model logits.")

    criterion_loss = criterion(logits, labels)

    if not torch.isfinite(criterion_loss):
        raise RuntimeError("Non-finite training loss.")

    criterion_loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    if not gradients:
        raise RuntimeError("No model gradients generated.")

    for gradient in gradients:
        if not torch.isfinite(gradient).all():
            raise RuntimeError("Non-finite gradient detected.")

    optimizer.step()

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    print(f"Sampled nodes: {batch.num_nodes:,}")
    print(f"Sampled edges: {batch.num_edges:,}")
    print(f"Sampled feature dimensions: {batch.edge_attr.size(1)}")
    print(f"Targets in batch: {labels.numel()}")
    print(f"Latest sampled edge time: {latest_sampled}")
    print(f"Target temporal cutoff: {cutoff}")
    print(f"Batch loss: {criterion_loss.item():.6f}")

    print("Temporal integrity: PASS")
    print("Forward pass: PASS")
    print("Loss calculation: PASS")
    print("Backward pass: PASS")
    print("Gradient validation: PASS")
    print("Optimizer update: PASS")

    return float(criterion_loss.item())


# ============================================================
# GPU RESOURCE SUMMARY
# ============================================================

def print_gpu_summary():

    print("\nSTEP 5: GPU RESOURCE SUMMARY")
    print("-" * 65)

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

    else:
        print("CUDA unavailable; CPU execution used.")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FRAUDSHIELD AI")
    print("GRAPHSAGE FULL-GRAPH TRAINING BATCH TEST")
    print("=" * 70)

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Device: {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()

    for path in [PROTOTYPE_FILE, TRAIN_FILE, TARGET_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)

    module = load_prototype()

    scaler = module.load_scaler()

    (
        target_edge_index,
        target_labels,
        target_times,
        target_features,
        cutoff,
    ) = select_batch_targets(
        module,
        scaler,
    )

    data = build_full_training_graph(
        module,
        scaler,
    )

    loader = create_temporal_loader(
        data,
        target_edge_index,
        target_labels,
        target_times,
    )

    model, optimizer, criterion = initialize_model(module)

    loss = run_training_batch(
        model,
        optimizer,
        criterion,
        loader,
        target_features,
        target_times,
        cutoff,
    )

    print_gpu_summary()

    print("\nFINAL VALIDATION")
    print("-" * 65)

    print(f"Training batch loss: {loss:.6f}")
    print("Model initialization: PASS")
    print("Full graph loading: PASS")
    print("Temporal neighbor sampling: PASS")
    print("Forward pass: PASS")
    print("Backward pass: PASS")
    print("Optimizer update: PASS")

    print("\nGRAPHSAGE FULL-GRAPH BATCH TEST PASSED")


if __name__ == "__main__":
    main()
