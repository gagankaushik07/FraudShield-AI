
from pathlib import Path
from datetime import datetime
import importlib.util
import sys
import json
import time
import os
import gc
import resource

import numpy as np
import pyarrow.parquet as pq
import torch

from torch_geometric.loader import LinkNeighborLoader


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROTOTYPE_FILE = (
    ROOT / "scripts/32_temporal_graphsage_prototype.py"
)

TRAIN_FILE = (
    ROOT / "dataset/processed/graph/edges/train_edges.parquet"
)

TARGET_FILE = (
    ROOT / "dataset/processed/graph/targets/train_targets_1to50.parquet"
)

SCALER_FILE = (
    ROOT / "configs/graph_feature_scaler.json"
)

# A separate directory preserves the earlier failed run.
RUN_DIR = ROOT / "artifacts/checkpoints/temporal_graphsage_loss_w1"

LATEST_CHECKPOINT = RUN_DIR / "latest.pt"
HISTORY_FILE = RUN_DIR / "training_history.json"

MAX_EPOCHS = 2
BATCH_SIZE = 64
NUM_NEIGHBORS = [10, 5]

HIDDEN_CHANNELS = 32
EDGE_CHANNELS = 24

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
POSITIVE_WEIGHT = 1.0
GRADIENT_CLIP = 1.0

CHECKPOINT_EVERY_BATCHES = 50

RANDOM_SEED = 42

EXPECTED_TARGETS = 185_793
EXPECTED_FRAUD = 3_643
EXPECTED_LEGITIMATE = 182_150
EXPECTED_GRAPH_NODES = 9_073_900

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(2)
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# 2. DYNAMIC PROTOTYPE IMPORT
# ============================================================

def load_prototype():

    spec = importlib.util.spec_from_file_location(
        "fraudshield_streaming_prototype",
        PROTOTYPE_FILE,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load GraphSAGE prototype."
        )

    module = importlib.util.module_from_spec(spec)

    # Required for PyG MessagePassing inspection.
    sys.modules[spec.name] = module

    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise

    return module


# ============================================================
# 3. MEMORY REPORTING
# ============================================================

def peak_ram_mib():

    # Linux reports ru_maxrss in KiB.
    return (
        resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss / 1024
    )


def report_memory():

    print(
        f"Peak process RAM: "
        f"{peak_ram_mib():.2f} MiB"
    )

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


# ============================================================
# 4. LOAD TRAINING SCALER
# ============================================================

def load_scaler(module):

    if not SCALER_FILE.exists():
        raise FileNotFoundError(SCALER_FILE)

    scaler = module.load_scaler()

    print("Training-only feature scaler: PASS")

    return scaler


# ============================================================
# 5. LOAD TRAINING TARGETS
# ============================================================

def load_training_targets(module, scaler):

    print("\nSTEP 1: LOADING TRAINING TARGETS")
    print("-" * 70)

    if not TARGET_FILE.exists():
        raise FileNotFoundError(TARGET_FILE)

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

    total_rows = table.num_rows

    if total_rows != EXPECTED_TARGETS:
        raise RuntimeError(
            f"Expected {EXPECTED_TARGETS:,} targets, "
            f"received {total_rows:,}."
        )

    steps = table["step"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    labels = table["isFraud"].to_numpy(
        zero_copy_only=False
    ).astype(np.float32)

    edge_times = table["edge_time"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    src = table["src_node"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    dst = table["dst_node"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    if not np.array_equal(edge_times, 2 * steps):
        raise RuntimeError(
            "Training timestamp inconsistency."
        )

    if np.any((steps < 1) | (steps > 323)):
        raise RuntimeError(
            "Target outside the training period."
        )

    fraud_count = int(np.count_nonzero(labels == 1))
    legitimate_count = int(np.count_nonzero(labels == 0))

    if fraud_count != EXPECTED_FRAUD:
        raise RuntimeError("Fraud target count mismatch.")

    if legitimate_count != EXPECTED_LEGITIMATE:
        raise RuntimeError("Legitimate target count mismatch.")

    print(f"Training targets: {total_rows:,}")
    print(f"Fraud targets: {fraud_count:,}")
    print(f"Legitimate targets: {legitimate_count:,}")
    print(f"Simulation steps: {steps.min()}–{steps.max()}")

    print("\nTransforming target transaction features...")

    features = module.transform_batch(
        table,
        scaler,
    )

    if features.shape != (total_rows, EDGE_CHANNELS):
        raise RuntimeError(
            f"Invalid feature shape: {features.shape}"
        )

    if not np.isfinite(features).all():
        raise RuntimeError(
            "Non-finite target features."
        )

    # Chronological stable ordering.
    # Required for deterministic checkpoint resumption.
    order = np.argsort(
        steps,
        kind="stable",
    )

    src = src[order]
    dst = dst[order]
    steps = steps[order]
    labels = labels[order]
    edge_times = edge_times[order]
    features = features[order]

    # One query-specific cutoff for every target.
    cutoffs = edge_times - 1

    if not np.array_equal(cutoffs, 2 * steps - 1):
        raise RuntimeError("Invalid temporal cutoff construction.")

    edge_index = torch.from_numpy(
        np.stack([src, dst]).copy()
    ).long()

    edge_labels = torch.from_numpy(
        labels.copy()
    ).float()

    edge_label_time = torch.from_numpy(
        cutoffs.copy()
    ).long()

    target_features = torch.from_numpy(
        features.copy()
    ).float()

    del table
    del src, dst, steps, labels, edge_times
    del features, order, cutoffs

    gc.collect()

    print(f"Feature dimensions: {target_features.size(1)}")
    print("Chronological target ordering: PASS")
    print("Individual temporal cutoffs: PASS")
    print("Training target validation: PASS")

    return (
        edge_index,
        edge_labels,
        edge_label_time,
        target_features,
    )


# ============================================================
# 6. BUILD FULL TRAINING GRAPH ONCE
# ============================================================

def build_training_graph(module, scaler):

    print("\nSTEP 2: BUILDING FULL TRAINING GRAPH")
    print("-" * 70)

    parquet = pq.ParquetFile(TRAIN_FILE)

    expected_edges = parquet.metadata.num_rows

    if expected_edges != 4_463_587:
        raise RuntimeError(
            "Unexpected training graph edge count."
        )

    graph = module.load_historical_graph(
        target_step=324,
        expected_edges=expected_edges,
        scaler=scaler,
        cutoff=647,
    )

    if graph.num_nodes != EXPECTED_GRAPH_NODES:
        raise RuntimeError("Graph node count mismatch.")

    if graph.num_edges != expected_edges * 2:
        raise RuntimeError("Graph relationship count mismatch.")

    if graph.edge_attr.size(1) != EDGE_CHANNELS:
        raise RuntimeError("Graph feature dimension mismatch.")

    print("\nFULL TRAINING GRAPH READY")
    print(f"Nodes: {graph.num_nodes:,}")
    print(f"Relationships: {graph.num_edges:,}")
    print(f"Edge feature dimensions: {graph.edge_attr.size(1)}")

    report_memory()

    return graph


# ============================================================
# 7. MODEL AND OPTIMIZER
# ============================================================

def create_model(module):

    model = module.TemporalGraphSAGE(
        hidden_channels=HIDDEN_CHANNELS,
        edge_channels=EDGE_CHANNELS,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [POSITIVE_WEIGHT],
            dtype=torch.float32,
            device=DEVICE,
        ),
    )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\nMODEL CONFIGURATION")
    print("-" * 70)
    print(f"Parameters: {parameter_count:,}")
    print(f"Hidden dimensions: {HIDDEN_CHANNELS}")
    print(f"Edge dimensions: {EDGE_CHANNELS}")
    print(f"Neighbor fanout: {NUM_NEIGHBORS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Positive weight: {POSITIVE_WEIGHT}")

    return model, optimizer, criterion


# ============================================================
# 8. CHECKPOINT MANAGEMENT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    current_epoch,
    next_target_index,
    epoch_loss_sum,
    epoch_target_count,
    history,
):

    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "optimizer_state_dict": optimizer.state_dict(),

        "current_epoch": current_epoch,
        "next_target_index": next_target_index,

        "epoch_loss_sum": epoch_loss_sum,
        "epoch_target_count": epoch_target_count,

        "history": history,

        "configuration": {
            "architecture": "EdgeAwareTemporalGraphSAGE",
            "max_epochs": MAX_EPOCHS,
            "batch_size": BATCH_SIZE,
            "num_neighbors": NUM_NEIGHBORS,
            "hidden_channels": HIDDEN_CHANNELS,
            "edge_channels": EDGE_CHANNELS,
            "learning_rate": LEARNING_RATE,
            "positive_weight": POSITIVE_WEIGHT,
            "gradient_clip": GRADIENT_CLIP,
            "training_rows": EXPECTED_TARGETS,
            "seed": RANDOM_SEED,
        },

        "torch_rng_state": torch.get_rng_state(),

        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if DEVICE.type == "cuda"
            else None
        ),
    }

    temporary_path = RUN_DIR / "latest.pt.tmp"

    torch.save(
        payload,
        temporary_path,
    )

    # Atomic replacement: a previous valid checkpoint
    # remains available if writing is interrupted.
    os.replace(
        temporary_path,
        LATEST_CHECKPOINT,
    )

    history_payload = {
        "project": "FraudShield AI",
        "model": "EdgeAwareTemporalGraphSAGE",
        "training_split": "train",
        "validation_used_for_training": False,
        "test_used_for_training": False,
        "configuration": payload["configuration"],
        "completed_epochs": history,
        "current_epoch": current_epoch,
        "next_target_index": next_target_index,
    }

    history_tmp = RUN_DIR / "training_history.json.tmp"

    with history_tmp.open("w") as f:
        json.dump(history_payload, f, indent=2)

    os.replace(
        history_tmp,
        HISTORY_FILE,
    )


def load_checkpoint_if_available(
    model,
    optimizer,
):

    if not LATEST_CHECKPOINT.exists():

        print("\nNo previous checkpoint found.")
        print("Starting a new training run.")

        return {
            "current_epoch": 1,
            "next_target_index": 0,
            "epoch_loss_sum": 0.0,
            "epoch_target_count": 0,
            "history": [],
        }

    print("\nRESUMING FROM PREVIOUS CHECKPOINT")
    print("-" * 70)

    checkpoint = torch.load(
        LATEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    expected_config = {
        "architecture": "EdgeAwareTemporalGraphSAGE",
        "max_epochs": MAX_EPOCHS,
        "batch_size": BATCH_SIZE,
        "num_neighbors": NUM_NEIGHBORS,
        "hidden_channels": HIDDEN_CHANNELS,
        "edge_channels": EDGE_CHANNELS,
        "learning_rate": LEARNING_RATE,
        "positive_weight": POSITIVE_WEIGHT,
        "gradient_clip": GRADIENT_CLIP,
        "training_rows": EXPECTED_TARGETS,
        "seed": RANDOM_SEED,
    }

    if checkpoint["configuration"] != expected_config:
        raise RuntimeError(
            "Checkpoint configuration mismatch. "
            "Do not resume with different training settings."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    torch.set_rng_state(
        checkpoint["torch_rng_state"].cpu()
    )

    if DEVICE.type == "cuda" and checkpoint["cuda_rng_state"] is not None:
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in checkpoint["cuda_rng_state"]]
        )

    state = {
        "current_epoch": int(checkpoint["current_epoch"]),
        "next_target_index": int(checkpoint["next_target_index"]),
        "epoch_loss_sum": float(checkpoint["epoch_loss_sum"]),
        "epoch_target_count": int(checkpoint["epoch_target_count"]),
        "history": checkpoint["history"],
    }

    print(f"Resume epoch: {state['current_epoch']}")
    print(f"Next target index: {state['next_target_index']:,}")
    print(f"Completed epochs: {len(state['history'])}")

    return state


# ============================================================
# 9. CREATE ONE LOADER FOR ALL REMAINING TARGETS
# ============================================================

def create_training_loader(
    graph,
    edge_index,
    labels,
    edge_times,
    start_index,
):

    print("\nINITIALIZING TEMPORAL TRAINING LOADER")
    print("-" * 70)

    remaining_edges = edge_index[:, start_index:]
    remaining_labels = labels[start_index:]
    remaining_times = edge_times[start_index:]

    loader = LinkNeighborLoader(
        data=graph,

        num_neighbors=NUM_NEIGHBORS,

        edge_label_index=remaining_edges,
        edge_label=remaining_labels,
        edge_label_time=remaining_times,

        time_attr="edge_time",
        temporal_strategy="uniform",

        batch_size=BATCH_SIZE,
        shuffle=False,

        num_workers=0,
        filter_per_worker=False,
    )

    print(f"Remaining targets: {len(remaining_labels):,}")
    print(f"Batches approximately: {(len(remaining_labels) + BATCH_SIZE - 1) // BATCH_SIZE:,}")
    print("One-loader-per-epoch design: READY")

    return loader, len(remaining_labels)


# ============================================================
# 10. TRAIN AN EPOCH
# ============================================================

def train_epoch(
    epoch,
    model,
    optimizer,
    criterion,
    graph,
    edge_index,
    labels,
    edge_times,
    target_features,
    start_index,
    previous_loss_sum,
    previous_target_count,
):

    print("\n" + "=" * 70)
    print(f"EPOCH {epoch}/{MAX_EPOCHS}")
    print("=" * 70)

    loader, remaining_count = create_training_loader(
        graph,
        edge_index,
        labels,
        edge_times,
        start_index,
    )

    # Only the remaining target features are placed on the GPU.
    target_features_remaining = target_features[
        start_index:
    ].to(DEVICE)

    model.train()

    loss_sum = previous_loss_sum
    processed_targets = previous_target_count
    batch_count = 0

    epoch_start = time.perf_counter()

    for batch in loader:

        model_batch_start = processed_targets

        batch = batch.to(DEVICE)

        if not hasattr(batch, "input_id"):
            raise RuntimeError("Missing sampler input_id.")

        target_ids_cpu = batch.input_id.detach().cpu().numpy()

        batch_size = batch.edge_label.numel()

        expected_ids = np.arange(
            model_batch_start,
            model_batch_start + batch_size,
        )

        if not np.array_equal(
            target_ids_cpu,
            expected_ids,
        ):
            raise RuntimeError(
                "Unexpected target ordering. "
                "Safe checkpoint resumption cannot continue."
            )

        # Validate sampled timestamps whenever all targets
        # in a batch share one cutoff.
        batch_cutoffs = edge_times[
            start_index + model_batch_start:
            start_index + model_batch_start + batch_size
        ]

        unique_cutoffs = torch.unique(batch_cutoffs)

        if unique_cutoffs.numel() == 1 and batch.edge_time.numel():

            cutoff = int(unique_cutoffs[0].item())
            latest = int(batch.edge_time.max().item())

            if latest >= cutoff:
                raise RuntimeError(
                    f"Temporal leakage: sampled {latest}, "
                    f"cutoff {cutoff}."
                )

        # With mixed cutoffs, LinkNeighborLoader applies
        # each query's own edge_label_time during sampling.
        optimizer.zero_grad(set_to_none=True)

        logits = model(
            batch,
            target_features_remaining,
        )

        batch_labels = batch.edge_label.float()

        if logits.shape != batch_labels.shape:
            raise RuntimeError("Prediction/label mismatch.")

        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite model logits.")

        loss = criterion(
            logits,
            batch_labels,
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRADIENT_CLIP,
        )

        if not torch.isfinite(gradient_norm):
            raise RuntimeError("Non-finite gradient norm.")

        optimizer.step()

        batch_loss = float(loss.item())
        count = int(batch_labels.numel())

        loss_sum += batch_loss * count
        processed_targets += count
        batch_count += 1

        if batch_count % 25 == 0:

            running_loss = (
                loss_sum / processed_targets
            )

            print(
                f"Epoch {epoch} | "
                f"Batch {batch_count} | "
                f"Targets {processed_targets:,}/"
                f"{remaining_count + previous_target_count:,} | "
                f"Loss {running_loss:.6f}"
            )

        # Save resumable state periodically.
        if batch_count % CHECKPOINT_EVERY_BATCHES == 0:

            next_index = (
                start_index + processed_targets
            )

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                current_epoch=epoch,
                next_target_index=next_index,
                epoch_loss_sum=loss_sum,
                epoch_target_count=processed_targets,
                history=current_history,
            )

            print(
                f"Checkpoint saved after "
                f"{next_index:,} total targets."
            )

        # Release temporary batch tensors.
        del batch
        del logits
        del loss
        del batch_labels
        del gradient_norm

        if batch_count % 50 == 0:
            gc.collect()

        if DEVICE.type == "cuda" and batch_count % 100 == 0:
            torch.cuda.empty_cache()

    expected_remaining = remaining_count

    if processed_targets != expected_remaining + previous_target_count:
        raise RuntimeError(
            "Epoch target count mismatch."
        )

    mean_loss = (
        loss_sum / processed_targets
        if processed_targets
        else float("nan")
    )

    elapsed = time.perf_counter() - epoch_start

    metrics = {
        "epoch": epoch,
        "training_targets": processed_targets,
        "training_batches_this_run": batch_count,
        "weighted_training_loss": float(mean_loss),
        "elapsed_seconds_this_run": float(elapsed),
    }

    print("\nEPOCH SUMMARY")
    print("-" * 70)
    print(f"Epoch: {epoch}")
    print(f"Targets processed: {processed_targets:,}")
    print(f"Batches this run: {batch_count:,}")
    print(f"Weighted training loss: {mean_loss:.6f}")
    print(f"Elapsed seconds: {elapsed:.2f}")

    return metrics


# ============================================================
# 11. MAIN TRAINING PROCESS
# ============================================================

# History is shared with train_epoch for periodic checkpoints.
current_history = []


def main():

    global current_history

    print("=" * 70)
    print("FRAUDSHIELD AI")
    print("MEMORY-EFFICIENT TEMPORAL GRAPHSAGE TRAINING")
    print("=" * 70)

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Training device: {DEVICE}")

    if DEVICE.type == "cuda":

        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()

    for path in [
        PROTOTYPE_FILE,
        TRAIN_FILE,
        TARGET_FILE,
        SCALER_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    module = load_prototype()
    scaler = load_scaler(module)

    (
        edge_index,
        labels,
        edge_times,
        target_features,
    ) = load_training_targets(
        module,
        scaler,
    )

    graph = build_training_graph(
        module,
        scaler,
    )

    model, optimizer, criterion = create_model(module)

    state = load_checkpoint_if_available(
        model,
        optimizer,
    )

    current_history = state["history"]

    if state["current_epoch"] > MAX_EPOCHS:

        print("\nRequested training epochs are already complete.")
        print(f"Checkpoint: {LATEST_CHECKPOINT}")
        print(f"History: {HISTORY_FILE}")
        return

    if state["current_epoch"] < 1:
        raise RuntimeError("Invalid checkpoint epoch.")

    if state["next_target_index"] > EXPECTED_TARGETS:
        raise RuntimeError("Invalid resume target index.")

    # Save an initial checkpoint before training.
    # This also provides a recoverable starting point.
    if not LATEST_CHECKPOINT.exists():

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            current_epoch=1,
            next_target_index=0,
            epoch_loss_sum=0.0,
            epoch_target_count=0,
            history=current_history,
        )

        state = {
            "current_epoch": 1,
            "next_target_index": 0,
            "epoch_loss_sum": 0.0,
            "epoch_target_count": 0,
            "history": [],
        }

        print("Initial checkpoint created.")

    for epoch in range(
        state["current_epoch"],
        MAX_EPOCHS + 1,
    ):

        if epoch == state["current_epoch"]:

            start_index = state["next_target_index"]
            previous_loss_sum = state["epoch_loss_sum"]
            previous_target_count = state["epoch_target_count"]

        else:

            start_index = 0
            previous_loss_sum = 0.0
            previous_target_count = 0

        if start_index >= EXPECTED_TARGETS:
            raise RuntimeError(
                "Invalid epoch resume position."
            )

        metrics = train_epoch(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            graph=graph,
            edge_index=edge_index,
            labels=labels,
            edge_times=edge_times,
            target_features=target_features,
            start_index=start_index,
            previous_loss_sum=previous_loss_sum,
            previous_target_count=previous_target_count,
        )

        current_history.append(metrics)

        # Mark the epoch as complete.
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            current_epoch=epoch + 1,
            next_target_index=0,
            epoch_loss_sum=0.0,
            epoch_target_count=0,
            history=current_history,
        )

        print(f"Epoch {epoch} completed and checkpointed.")

        state = {
            "current_epoch": epoch + 1,
            "next_target_index": 0,
            "epoch_loss_sum": 0.0,
            "epoch_target_count": 0,
            "history": current_history,
        }

        gc.collect()

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("GRAPHSAGE TRAINING COMPLETE")
    print("=" * 70)

    for item in current_history:

        print(
            f"Epoch {item['epoch']}: "
            f"loss={item['weighted_training_loss']:.6f}, "
            f"targets={item['training_targets']:,}"
        )

    report_memory()

    print(f"\nCheckpoint: {LATEST_CHECKPOINT.relative_to(ROOT)}")
    print(f"History: {HISTORY_FILE.relative_to(ROOT)}")
    print("Validation used for training: NO")
    print("Test used for training: NO")

    print("\nNEXT: FULL VALIDATION EVALUATION")


if __name__ == "__main__":
    main()
