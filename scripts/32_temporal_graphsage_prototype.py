
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader
from torch_geometric.nn import MessagePassing


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    ROOT / "dataset/processed/graph/edges/train_edges.parquet"
)
SCALER_FILE = ROOT / "configs/graph_feature_scaler.json"

EXPECTED_NODES = 9_073_900

BATCH_SIZE = 8
NEIGHBORS = [10, 5]
HIDDEN_CHANNELS = 32
MAX_TARGETS_PER_CLASS = 16

GRAPH_BATCH_SIZE = 100_000
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================
# FEATURE CONTRACT — MUST MATCH SCRIPT 31
# ============================================================

COUNT_FEATURES = [
    "sender_prev_out_count",
    "sender_prev_in_count",
    "receiver_prev_in_count",
    "receiver_prev_out_count",
]

AMOUNT_FEATURES = [
    "sender_prev_out_amount",
    "sender_prev_in_amount",
    "sender_prev_avg_out_amount",
    "sender_prev_avg_in_amount",
    "receiver_prev_in_amount",
    "receiver_prev_out_amount",
    "receiver_prev_avg_in_amount",
    "receiver_prev_avg_out_amount",
]

GAP_FEATURES = [
    "sender_steps_since_last_activity",
    "receiver_steps_since_last_activity",
]

FLAG_FEATURES = [
    "sender_has_prior_activity",
    "receiver_has_prior_activity",
]

FEATURES = (
    ["amount_log1p", "hour_sin", "hour_cos"]
    + COUNT_FEATURES
    + AMOUNT_FEATURES
    + FLAG_FEATURES
    + GAP_FEATURES
)

INPUT_COLUMNS = ["type_code"] + FEATURES

GRAPH_COLUMNS = [
    "src_node",
    "dst_node",
    "step",
    "edge_time",
] + INPUT_COLUMNS

TARGET_COLUMNS = [
    "src_node",
    "dst_node",
    "step",
    "edge_time",
    "isFraud",
] + INPUT_COLUMNS

# Swap sender/receiver features when reversing an edge.
SWAP_PAIRS = [
    (8, 11),
    (9, 10),
    (12, 17),
    (13, 16),
    (14, 19),
    (15, 18),
    (20, 21),
    (22, 23),
]


# ============================================================
# LOAD TRAINING SCALER
# ============================================================

def load_scaler():
    if not SCALER_FILE.exists():
        raise FileNotFoundError(SCALER_FILE)

    with SCALER_FILE.open() as f:
        config = json.load(f)

    if config["feature_dimensions"] != 24:
        raise ValueError("Unexpected scaler dimensions.")

    if config["fit_split"] != "train":
        raise ValueError("Scaler was not fitted on training data.")

    indices = np.asarray(
        config["standardize_indices"],
        dtype=np.int64,
    )

    means = np.asarray(config["means"], dtype=np.float32)
    stds = np.asarray(config["stds"], dtype=np.float32)

    if len(indices) != 15:
        raise ValueError("Expected 15 standardized features.")

    if not np.isfinite(means).all():
        raise ValueError("Invalid scaler means.")

    if not np.isfinite(stds).all() or np.any(stds <= 0):
        raise ValueError("Invalid scaler standard deviations.")

    print("Training scaler loaded: PASS")

    return indices, means, stds


# ============================================================
# TRANSFORM EDGE FEATURES
# ============================================================

def transform_batch(batch, scaler):
    indices, means, stds = scaler

    data = {
        name: batch.column(
            batch.schema.get_field_index(name)
        ).to_numpy(zero_copy_only=False)
        for name in INPUT_COLUMNS
    }

    type_code = data["type_code"].astype(np.int64)

    if np.any((type_code < 0) | (type_code > 4)):
        raise ValueError("Invalid transaction type code.")

    type_onehot = np.eye(5, dtype=np.float32)[type_code]

    continuous = [
        np.log1p(data[name].astype(np.float32))
        for name in COUNT_FEATURES + AMOUNT_FEATURES
    ]

    flags = [
        data[name].astype(np.float32)
        for name in FLAG_FEATURES
    ]

    gaps = [
        np.log1p(
            np.nan_to_num(
                data[name].astype(np.float32),
                nan=0.0,
            )
        )
        for name in GAP_FEATURES
    ]

    result = np.column_stack([
        type_onehot,
        data["amount_log1p"].astype(np.float32),
        data["hour_sin"].astype(np.float32),
        data["hour_cos"].astype(np.float32),
        *continuous,
        *flags,
        *gaps,
    ]).astype(np.float32, copy=False)

    if result.shape[1] != 24:
        raise ValueError("Expected 24 edge features.")

    if not np.isfinite(result).all():
        raise ValueError("Non-finite edge feature detected.")

    # Apply training-only scaler statistics.
    result[:, indices] = (
        result[:, indices] - means
    ) / stds

    return result


# ============================================================
# FIND A TRAINING STEP WITH FRAUD AND LEGITIMATE TARGETS
# ============================================================

def select_target_step():
    print("\nSTEP 1: SELECTING TRAINING TARGET STEP")
    print("-" * 65)

    table = pq.read_table(
        TRAIN_FILE,
        columns=["step", "isFraud"],
    )

    steps = table["step"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    labels = table["isFraud"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    max_step = int(steps.max())

    fraud_counts = np.bincount(
        steps[labels == 1],
        minlength=max_step + 1,
    )

    normal_counts = np.bincount(
        steps[labels == 0],
        minlength=max_step + 1,
    )

    eligible = np.flatnonzero(
        (fraud_counts > 0) & (normal_counts > 0)
    )

    # Step 1 has no historical context, so exclude it.
    eligible = eligible[eligible >= 2]

    if len(eligible) == 0:
        raise RuntimeError(
            "No training step contains both classes and historical context."
        )

    target_step = int(
        eligible[np.argmax(fraud_counts[eligible])]
    )

    targets_per_class = min(
        MAX_TARGETS_PER_CLASS,
        int(fraud_counts[target_step]),
        int(normal_counts[target_step]),
    )

    context_edges = int(np.count_nonzero(steps < target_step))

    del table, steps, labels

    if context_edges == 0:
        raise RuntimeError("No historical context edges found.")

    if targets_per_class == 0:
        raise RuntimeError("Could not construct balanced targets.")

    print(f"Selected target step: {target_step}")
    print(f"Fraud transactions at step: {fraud_counts[target_step]:,}")
    print(f"Legitimate transactions at step: {normal_counts[target_step]:,}")
    print(f"Targets per class: {targets_per_class}")
    print(f"Historical context edges: {context_edges:,}")

    return target_step, targets_per_class, context_edges


# ============================================================
# LOAD BALANCED TARGET TRANSACTIONS
# ============================================================

def load_targets(target_step, targets_per_class, scaler):
    print("\nSTEP 2: LOADING TARGET TRANSACTIONS")
    print("-" * 65)

    table = pq.read_table(
        TRAIN_FILE,
        columns=TARGET_COLUMNS,
        filters=[("step", "=", target_step)],
    )

    labels = table["isFraud"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)

    if len(positive) < targets_per_class:
        raise RuntimeError("Insufficient positive targets.")

    if len(negative) < targets_per_class:
        raise RuntimeError("Insufficient negative targets.")

    selected = np.concatenate([
        positive[:targets_per_class],
        negative[:targets_per_class],
    ])

    rng = np.random.default_rng(SEED)
    rng.shuffle(selected)

    all_features = transform_batch(table, scaler)
    target_features = all_features[selected].copy()

    src = table["src_node"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)[selected]

    dst = table["dst_node"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)[selected]

    target_labels = labels[selected].astype(np.float32)

    target_edge_index = torch.from_numpy(
        np.stack([src, dst]).copy()
    ).long()

    target_labels = torch.from_numpy(
        target_labels.copy()
    )

    cutoff = 2 * target_step - 1

    target_times = torch.full(
        (len(selected),),
        cutoff,
        dtype=torch.long,
    )

    target_features = torch.from_numpy(
        target_features.copy()
    ).float()

    print(f"Target step: {target_step}")
    print(f"Total targets: {len(selected)}")
    print(f"Fraud targets: {int(target_labels.sum().item())}")
    print(
        f"Legitimate targets: "
        f"{len(target_labels) - int(target_labels.sum().item())}"
    )
    print(f"Temporal cutoff: {cutoff}")

    del table, all_features

    return (
        target_edge_index,
        target_labels,
        target_times,
        target_features,
        cutoff,
    )


# ============================================================
# LOAD HISTORICAL GRAPH
# ============================================================

def load_historical_graph(target_step, expected_edges, scaler, cutoff):
    print("\nSTEP 3: BUILDING HISTORICAL GRAPH")
    print("-" * 65)

    total_edges = expected_edges

    # Store both forward and reverse historical relationships.
    edge_index = torch.empty(
        (2, total_edges * 2),
        dtype=torch.long,
    )

    edge_time = torch.empty(
        total_edges * 2,
        dtype=torch.long,
    )

    edge_attr = torch.empty(
        (total_edges * 2, 24),
        dtype=torch.float32,
    )

    forward_cursor = 0

    parquet = pq.ParquetFile(TRAIN_FILE)

    for batch in parquet.iter_batches(
        columns=GRAPH_COLUMNS,
        batch_size=GRAPH_BATCH_SIZE,
    ):
        step_values = batch.column(
            batch.schema.get_field_index("step")
        ).to_numpy(zero_copy_only=False)

        mask = step_values < target_step

        if not np.any(mask):
            continue

        transformed = transform_batch(batch, scaler)[mask]

        src = np.array(
            batch.column(
                batch.schema.get_field_index("src_node")
            ).to_numpy(zero_copy_only=False)[mask],
            dtype=np.int64,
            copy=True,
        )

        dst = np.array(
            batch.column(
                batch.schema.get_field_index("dst_node")
            ).to_numpy(zero_copy_only=False)[mask],
            dtype=np.int64,
            copy=True,
        )

        times = np.array(
            batch.column(
                batch.schema.get_field_index("edge_time")
            ).to_numpy(zero_copy_only=False)[mask],
            dtype=np.int64,
            copy=True,
        )

        count = len(src)

        if np.any(times >= cutoff):
            raise RuntimeError(
                "Same-step or future edge entered historical context."
            )

        start = forward_cursor
        end = start + count

        reverse_start = total_edges + start
        reverse_end = total_edges + end

        # Forward relationships.
        edge_index[0, start:end] = torch.from_numpy(src)
        edge_index[1, start:end] = torch.from_numpy(dst)

        # Reverse relationships.
        edge_index[0, reverse_start:reverse_end] = torch.from_numpy(dst)
        edge_index[1, reverse_start:reverse_end] = torch.from_numpy(src)

        edge_time[start:end] = torch.from_numpy(times)
        edge_time[reverse_start:reverse_end] = torch.from_numpy(times)

        edge_attr[start:end] = torch.from_numpy(transformed)

        # Reverse the sender/receiver historical features.
        reversed_features = transformed.copy()

        for left, right in SWAP_PAIRS:
            reversed_features[:, left] = transformed[:, right]
            reversed_features[:, right] = transformed[:, left]

        edge_attr[reverse_start:reverse_end] = torch.from_numpy(
            reversed_features
        )

        forward_cursor = end

        if forward_cursor % 1_000_000 < GRAPH_BATCH_SIZE:
            print(
                f"Historical edges loaded: "
                f"{forward_cursor:,}/{total_edges:,}"
            )

    if forward_cursor != total_edges:
        raise RuntimeError(
            f"Expected {total_edges:,} context edges, "
            f"loaded {forward_cursor:,}."
        )

    if not torch.isfinite(edge_attr).all():
        raise RuntimeError("Non-finite graph edge features.")

    if edge_time.numel() and int(edge_time.max()) >= cutoff:
        raise RuntimeError("Historical graph contains a future edge.")

    data = Data(
        edge_index=edge_index,
        edge_time=edge_time,
        edge_attr=edge_attr,
        num_nodes=EXPECTED_NODES,
    )

    print(f"\nHistorical forward edges: {total_edges:,}")
    print(f"Historical reverse edges: {total_edges:,}")
    print(f"Total graph relationships: {data.num_edges:,}")
    print(f"Graph nodes: {data.num_nodes:,}")
    print(f"Edge feature dimensions: {data.edge_attr.size(1)}")
    print("Historical timestamp integrity: PASS")

    return data


# ============================================================
# EDGE-AWARE GRAPHSAGE CONVOLUTION
# ============================================================

class EdgeSAGEConv(MessagePassing):

    def __init__(self, hidden_channels, edge_channels):
        super().__init__(aggr="mean")

        self.message_mlp = nn.Sequential(
            nn.Linear(
                hidden_channels + edge_channels,
                hidden_channels * 2,
            ),
            nn.ReLU(),
            nn.Linear(
                hidden_channels * 2,
                hidden_channels,
            ),
        )

        self.root = nn.Linear(
            hidden_channels,
            hidden_channels,
        )

    def forward(self, x, edge_index, edge_attr):
        if edge_index.size(1) != edge_attr.size(0):
            raise ValueError("Edge index and edge attributes mismatch.")

        aggregated = self.propagate(
            edge_index,
            x=x,
            edge_attr=edge_attr,
        )

        return self.root(x) + aggregated

    def message(self, x_j, edge_attr):
        combined = torch.cat(
            [x_j, edge_attr],
            dim=-1,
        )

        return self.message_mlp(combined)


# ============================================================
# TEMPORAL EDGE CLASSIFIER
# ============================================================

class TemporalGraphSAGE(nn.Module):

    def __init__(self, hidden_channels=32, edge_channels=24):
        super().__init__()

        self.conv1 = EdgeSAGEConv(
            hidden_channels,
            edge_channels,
        )

        self.conv2 = EdgeSAGEConv(
            hidden_channels,
            edge_channels,
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                hidden_channels * 2 + edge_channels,
                64,
            ),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, batch, target_features):
        # Dynamic node representations begin from zero.
        # Historical edge features drive neighborhood messages.
        x = torch.zeros(
            (batch.num_nodes, HIDDEN_CHANNELS),
            device=batch.edge_index.device,
            dtype=batch.edge_attr.dtype,
        )

        h = F.relu(
            self.conv1(
                x,
                batch.edge_index,
                batch.edge_attr,
            )
        )

        h = F.dropout(
            h,
            p=0.1,
            training=self.training,
        )

        h = F.relu(
            self.conv2(
                h,
                batch.edge_index,
                batch.edge_attr,
            )
        )

        src = batch.edge_label_index[0]
        dst = batch.edge_label_index[1]

        # input_id maps each sampled batch target to its
        # corresponding original target feature row.
        target_ids = batch.input_id.long()

        query_features = target_features.index_select(
            0,
            target_ids,
        )

        combined = torch.cat([
            h[src],
            h[dst],
            query_features,
        ], dim=-1)

        return self.classifier(combined).squeeze(-1)


# ============================================================
# RUN TEMPORAL SAMPLING + FORWARD/BACKWARD TEST
# ============================================================

def run_prototype(
    data,
    target_edge_index,
    target_labels,
    target_times,
    target_features,
    cutoff,
):
    print("\nSTEP 4: INITIALIZING TEMPORAL NEIGHBOR SAMPLER")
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
    print(f"Target batch size: {BATCH_SIZE}")
    print(f"Device: {DEVICE}")

    model = TemporalGraphSAGE(
        hidden_channels=HIDDEN_CHANNELS,
        edge_channels=24,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-5,
    )

    criterion = nn.BCEWithLogitsLoss()

    target_features = target_features.to(DEVICE)

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model.train()

    losses = []
    processed = 0

    print("\nSTEP 5: RUNNING GRAPH MODEL")
    print("-" * 65)

    for batch_number, batch in enumerate(loader, start=1):
        batch = batch.to(DEVICE)

        if not hasattr(batch, "input_id"):
            raise RuntimeError(
                "Sampler did not return target input_id mapping."
            )

        if batch.edge_attr.size(1) != 24:
            raise RuntimeError("Sampled edge feature dimension mismatch.")

        if batch.edge_time.numel():
            if int(batch.edge_time.max().item()) >= cutoff:
                raise RuntimeError(
                    "Same-step or future edge found in sampled batch."
                )

        optimizer.zero_grad(set_to_none=True)

        logits = model(
            batch,
            target_features,
        )

        labels = batch.edge_label.float()

        if logits.shape != labels.shape:
            raise RuntimeError("Logit and label dimensions mismatch.")

        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite model logits.")

        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()

        has_gradient = False

        for parameter in model.parameters():
            if parameter.grad is not None:
                has_gradient = True

                if not torch.isfinite(parameter.grad).all():
                    raise RuntimeError("Non-finite model gradient.")

        if not has_gradient:
            raise RuntimeError("No model gradients were generated.")

        optimizer.step()

        losses.append(float(loss.item()))
        processed += labels.numel()

        print(
            f"Batch {batch_number}: "
            f"targets={labels.numel()}, "
            f"sampled_nodes={batch.num_nodes}, "
            f"sampled_edges={batch.num_edges}, "
            f"loss={loss.item():.6f}"
        )

    if processed != target_labels.numel():
        raise RuntimeError(
            f"Expected {target_labels.numel()} targets, "
            f"processed {processed}."
        )

    average_loss = float(np.mean(losses))

    print("\nPROTOTYPE SUMMARY")
    print("-" * 65)
    print(f"Targets processed: {processed}")
    print(f"Training batches: {len(losses)}")
    print(f"Mean prototype loss: {average_loss:.6f}")
    print("Finite logits: PASS")
    print("Finite loss: PASS")
    print("Backward pass: PASS")
    print("Finite gradients: PASS")
    print("Temporal sampling: PASS")

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        )

        print(f"Peak GPU allocated memory: {peak_memory:.2f} MiB")

    print("\nTEMPORAL GRAPHSAGE PROTOTYPE PASSED")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("FRAUDSHIELD AI")
    print("EDGE-AWARE TEMPORAL GRAPHSAGE PROTOTYPE")
    print("=" * 70)

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    scaler = load_scaler()

    (
        target_step,
        targets_per_class,
        context_edges,
    ) = select_target_step()

    (
        target_edge_index,
        target_labels,
        target_times,
        target_features,
        cutoff,
    ) = load_targets(
        target_step,
        targets_per_class,
        scaler,
    )

    data = load_historical_graph(
        target_step,
        context_edges,
        scaler,
        cutoff,
    )

    run_prototype(
        data,
        target_edge_index,
        target_labels,
        target_times,
        target_features,
        cutoff,
    )


if __name__ == "__main__":
    main()
