
from pathlib import Path
import importlib.util
import sys
import json
import gc
import time
import resource

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import torch
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROTOTYPE_FILE = ROOT / "scripts/32_temporal_graphsage_prototype.py"

TRAIN_FILE = (
    ROOT / "dataset/processed/graph/edges/train_edges.parquet"
)

VALIDATION_FILE = (
    ROOT / "dataset/processed/graph/edges/validation_edges.parquet"
)

CHECKPOINT_FILE = (
    ROOT / "artifacts/checkpoints/"
    "temporal_graphsage_loss_w1/latest.pt"
)

PREDICTION_DIR = ROOT / "artifacts/predictions"

PREDICTION_FILE = (
    PREDICTION_DIR / "temporal_graphsage_loss_w1_validation_predictions.parquet"
)

METRICS_FILE = (
    ROOT / "research/experiments/"
    "temporal_graphsage_loss_w1_validation_metrics.json"
)

BATCH_SIZE = 64
NUM_NEIGHBORS = [10, 5]

HIDDEN_CHANNELS = 32
EDGE_CHANNELS = 24

EXPECTED_NODES = 9_073_900
EXPECTED_VALIDATION_ROWS = 943_289
EXPECTED_VALIDATION_FRAUD = 560

GRAPH_BATCH_SIZE = 100_000
TARGET_BATCH_SIZE = 100_000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(2)


# ============================================================
# IMPORT VALIDATED MODEL ARCHITECTURE
# ============================================================

def load_prototype():

    spec = importlib.util.spec_from_file_location(
        "fraudshield_validation_prototype",
        PROTOTYPE_FILE,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load GraphSAGE prototype."
        )

    module = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = module

    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise

    return module


# ============================================================
# MEMORY REPORT
# ============================================================

def peak_ram_mib():

    return (
        resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss / 1024
    )


def report_memory():

    print(
        f"Peak process RAM: {peak_ram_mib():.2f} MiB"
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
# LOAD TRAINING-ONLY FEATURE SCALER
# ============================================================

def load_scaler(module):

    scaler = module.load_scaler()

    print("Training-only feature scaler: PASS")

    return scaler


# ============================================================
# LOAD TRAINED MODEL CHECKPOINT
# ============================================================

def load_trained_model(module):

    print("\nSTEP 1: LOADING TRAINED GRAPHSAGE MODEL")
    print("-" * 70)

    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(CHECKPOINT_FILE)

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location="cpu",
        weights_only=False,
    )

    model = module.TemporalGraphSAGE(
        hidden_channels=HIDDEN_CHANNELS,
        edge_channels=EDGE_CHANNELS,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    print(f"Checkpoint: {CHECKPOINT_FILE.relative_to(ROOT)}")
    print(f"Completed epochs: {len(checkpoint.get('history', []))}")
    print(f"Architecture: {checkpoint['configuration']['architecture']}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Model checkpoint loading: PASS")

    return model


# ============================================================
# LOAD VALIDATION TARGETS IN CHUNKS
# ============================================================

def load_validation_targets(module, scaler):

    print("\nSTEP 2: LOADING VALIDATION TARGETS")
    print("-" * 70)

    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(VALIDATION_FILE)

    parquet = pq.ParquetFile(VALIDATION_FILE)

    total_rows = parquet.metadata.num_rows

    if total_rows != EXPECTED_VALIDATION_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_VALIDATION_ROWS:,} validation rows, "
            f"received {total_rows:,}."
        )

    columns = [
        "edge_id",
        "src_node",
        "dst_node",
        "step",
        "edge_time",
        "isFraud",
    ] + module.INPUT_COLUMNS

    edge_ids = np.empty(total_rows, dtype=np.int64)
    src = np.empty(total_rows, dtype=np.int64)
    dst = np.empty(total_rows, dtype=np.int64)
    steps = np.empty(total_rows, dtype=np.int32)
    edge_times = np.empty(total_rows, dtype=np.int64)
    labels = np.empty(total_rows, dtype=np.float32)

    features = np.empty(
        (total_rows, EDGE_CHANNELS),
        dtype=np.float32,
    )

    cursor = 0

    for batch in parquet.iter_batches(
        columns=columns,
        batch_size=TARGET_BATCH_SIZE,
    ):

        count = len(batch)
        end = cursor + count

        def array(name, dtype):
            return batch.column(
                batch.schema.get_field_index(name)
            ).to_numpy(zero_copy_only=False).astype(
                dtype,
                copy=True,
            )

        edge_ids[cursor:end] = array("edge_id", np.int64)
        src[cursor:end] = array("src_node", np.int64)
        dst[cursor:end] = array("dst_node", np.int64)
        steps[cursor:end] = array("step", np.int32)
        edge_times[cursor:end] = array("edge_time", np.int64)
        labels[cursor:end] = array("isFraud", np.float32)

        transformed = module.transform_batch(
            batch,
            scaler,
        )

        if transformed.shape != (count, EDGE_CHANNELS):
            raise RuntimeError(
                "Validation feature dimension mismatch."
            )

        features[cursor:end] = transformed

        cursor = end

        print(
            f"Validation targets loaded: "
            f"{cursor:,}/{total_rows:,}"
        )

    if cursor != total_rows:
        raise RuntimeError("Validation row count mismatch.")

    if not np.array_equal(
        edge_times,
        2 * steps,
    ):
        raise RuntimeError(
            "Validation timestamp inconsistency."
        )

    if steps.min() != 324 or steps.max() != 377:
        raise RuntimeError(
            "Validation period boundaries are incorrect."
        )

    fraud_count = int(np.count_nonzero(labels == 1))
    legitimate_count = total_rows - fraud_count

    if fraud_count != EXPECTED_VALIDATION_FRAUD:
        raise RuntimeError(
            f"Expected 560 fraud cases, got {fraud_count}."
        )

    if not np.isfinite(features).all():
        raise RuntimeError(
            "Non-finite validation features."
        )

    print("\nVALIDATION TARGET SUMMARY")
    print(f"Total: {total_rows:,}")
    print(f"Fraud: {fraud_count:,}")
    print(f"Legitimate: {legitimate_count:,}")
    print(f"Fraud prevalence: {fraud_count / total_rows:.6%}")
    print(f"Feature dimensions: {features.shape[1]}")
    print("Target feature transformation: PASS")
    print("Validation labels: PASS")

    # Target order is preserved, so loader input_id
    # maps directly to the target feature matrix.
    edge_label_index = torch.from_numpy(
        np.stack([src, dst]).copy()
    ).long()

    edge_label = torch.from_numpy(
        labels.copy()
    ).float()

    edge_label_time = torch.from_numpy(
        (edge_times - 1).copy()
    ).long()

    target_features = torch.from_numpy(
        features.copy()
    ).float().to(DEVICE)

    result = {
        "edge_ids": edge_ids,
        "src": src,
        "dst": dst,
        "steps": steps,
        "labels": labels.astype(np.int8),
        "features": target_features,
        "edge_index": edge_label_index,
        "edge_label": edge_label,
        "edge_label_time": edge_label_time,
    }

    del features
    gc.collect()

    return result


# ============================================================
# BUILD HISTORICAL CONTEXT FROM TRAIN + VALIDATION
# ============================================================

def build_validation_context(module, scaler):

    print("\nSTEP 3: BUILDING VALIDATION HISTORICAL GRAPH")
    print("-" * 70)

    files = [
        TRAIN_FILE,
        VALIDATION_FILE,
    ]

    for path in files:
        if not path.exists():
            raise FileNotFoundError(path)

    parquet_files = [
        pq.ParquetFile(path)
        for path in files
    ]

    total_edges = sum(
        pf.metadata.num_rows
        for pf in parquet_files
    )

    expected_edges = 4_463_587 + 943_289

    if total_edges != expected_edges:
        raise RuntimeError(
            f"Expected {expected_edges:,} context edges, "
            f"got {total_edges:,}."
        )

    total_relationships = total_edges * 2

    edge_index = torch.empty(
        (2, total_relationships),
        dtype=torch.long,
    )

    edge_time = torch.empty(
        total_relationships,
        dtype=torch.long,
    )

    edge_attr = torch.empty(
        (total_relationships, EDGE_CHANNELS),
        dtype=torch.float32,
    )

    graph_columns = [
        "src_node",
        "dst_node",
        "step",
        "edge_time",
    ] + module.INPUT_COLUMNS

    cursor = 0

    for path, parquet in zip(files, parquet_files):

        print(f"\nReading: {path.name}")

        for batch in parquet.iter_batches(
            columns=graph_columns,
            batch_size=GRAPH_BATCH_SIZE,
        ):

            count = len(batch)
            end = cursor + count

            def array(name):
                return batch.column(
                    batch.schema.get_field_index(name)
                ).to_numpy(
                    zero_copy_only=False
                ).astype(
                    np.int64,
                    copy=True,
                )

            src = array("src_node")
            dst = array("dst_node")
            steps = array("step")
            times = array("edge_time")

            if not np.array_equal(times, 2 * steps):
                raise RuntimeError(
                    "Context edge timestamp mismatch."
                )

            if np.any(src == dst):
                raise RuntimeError(
                    "Self-loop detected in transaction graph."
                )

            transformed = module.transform_batch(
                batch,
                scaler,
            )

            if not np.isfinite(transformed).all():
                raise RuntimeError(
                    "Non-finite context features."
                )

            reverse_features = transformed.copy()

            for left, right in module.SWAP_PAIRS:
                reverse_features[:, left] = transformed[:, right]
                reverse_features[:, right] = transformed[:, left]

            # Forward relationships.
            edge_index[0, cursor:end] = torch.from_numpy(src)
            edge_index[1, cursor:end] = torch.from_numpy(dst)

            edge_time[cursor:end] = torch.from_numpy(times)
            edge_attr[cursor:end] = torch.from_numpy(transformed)

            # Reverse relationships.
            reverse_start = total_edges + cursor
            reverse_end = total_edges + end

            edge_index[0, reverse_start:reverse_end] = torch.from_numpy(dst)
            edge_index[1, reverse_start:reverse_end] = torch.from_numpy(src)

            edge_time[reverse_start:reverse_end] = torch.from_numpy(times)

            edge_attr[reverse_start:reverse_end] = torch.from_numpy(
                reverse_features
            )

            cursor = end

            if cursor % 1_000_000 < GRAPH_BATCH_SIZE:
                print(
                    f"Context edges loaded: "
                    f"{cursor:,}/{total_edges:,}"
                )

    if cursor != total_edges:
        raise RuntimeError(
            f"Expected {total_edges:,}, loaded {cursor:,}."
        )

    data = Data(
        edge_index=edge_index,
        edge_time=edge_time,
        edge_attr=edge_attr,
        num_nodes=EXPECTED_NODES,
    )

    if data.num_edges != total_relationships:
        raise RuntimeError("Validation context size mismatch.")

    if not torch.isfinite(data.edge_attr).all():
        raise RuntimeError(
            "Non-finite graph edge features."
        )

    print("\nVALIDATION CONTEXT SUMMARY")
    print(f"Historical transactions: {total_edges:,}")
    print(f"Bidirectional relationships: {data.num_edges:,}")
    print(f"Account nodes: {data.num_nodes:,}")
    print(f"Edge feature dimensions: {data.edge_attr.size(1)}")
    print("Labels included in message-passing data: NO")
    print("Validation context construction: PASS")

    del edge_index, edge_time, edge_attr
    gc.collect()

    return data


# ============================================================
# RUN FULL VALIDATION INFERENCE
# ============================================================

def predict_validation(
    model,
    graph,
    targets,
):

    print("\nSTEP 4: FULL VALIDATION INFERENCE")
    print("-" * 70)

    labels = targets["labels"]
    target_features = targets["features"]

    total_targets = len(labels)

    predictions = np.full(
        total_targets,
        np.nan,
        dtype=np.float32,
    )

    seen = np.zeros(
        total_targets,
        dtype=bool,
    )

    loader = LinkNeighborLoader(
        data=graph,

        num_neighbors=NUM_NEIGHBORS,

        edge_label_index=targets["edge_index"],
        edge_label=targets["edge_label"],
        edge_label_time=targets["edge_label_time"],

        time_attr="edge_time",
        temporal_strategy="uniform",

        batch_size=BATCH_SIZE,
        shuffle=False,

        num_workers=0,
        filter_per_worker=False,
    )

    print(f"Targets: {total_targets:,}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Neighbor fanout: {NUM_NEIGHBORS}")
    print("Per-query temporal cutoff: enabled")

    model.eval()

    start_time = time.perf_counter()

    with torch.inference_mode():

        for batch_number, batch in enumerate(loader, start=1):

            if not hasattr(batch, "input_id"):
                raise RuntimeError(
                    "Missing target input_id."
                )

            target_ids = (
                batch.input_id
                .detach()
                .cpu()
                .numpy()
                .astype(np.int64)
            )

            if np.any(target_ids < 0) or np.any(
                target_ids >= total_targets
            ):
                raise RuntimeError(
                    "Invalid validation target index."
                )

            if seen[target_ids].any():
                raise RuntimeError(
                    "Duplicate validation predictions detected."
                )

            batch = batch.to(DEVICE)

            if batch.edge_attr.size(1) != EDGE_CHANNELS:
                raise RuntimeError(
                    "Sampled edge feature mismatch."
                )

            logits = model(
                batch,
                target_features,
            )

            if not torch.isfinite(logits).all():
                raise RuntimeError(
                    "Non-finite validation logits."
                )

            probabilities = torch.sigmoid(logits)

            probabilities = (
                probabilities
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            predictions[target_ids] = probabilities
            seen[target_ids] = True

            if batch_number % 1000 == 0:

                processed = int(seen.sum())

                elapsed = (
                    time.perf_counter() - start_time
                )

                print(
                    f"Batch {batch_number:,} | "
                    f"Processed {processed:,}/{total_targets:,} | "
                    f"Elapsed {elapsed:.1f}s"
                )

            del batch, logits, probabilities

    elapsed = time.perf_counter() - start_time

    if not seen.all():
        raise RuntimeError(
            f"Missing predictions: "
            f"{int((~seen).sum()):,}"
        )

    if not np.isfinite(predictions).all():
        raise RuntimeError(
            "Non-finite validation probabilities."
        )

    print("\nVALIDATION INFERENCE SUMMARY")
    print(f"Targets predicted: {int(seen.sum()):,}")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print("No duplicate predictions: PASS")
    print("All validation targets processed: PASS")

    return predictions


# ============================================================
# COMPUTE CLASSIFICATION METRICS WITHOUT SKLEARN
# ============================================================

def confusion_metrics(labels, predictions, threshold):

    actual = labels.astype(bool)
    predicted = predictions >= threshold

    tp = int(np.count_nonzero(actual & predicted))
    fp = int(np.count_nonzero(~actual & predicted))
    fn = int(np.count_nonzero(actual & ~predicted))
    tn = int(np.count_nonzero(~actual & ~predicted))

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "threshold": float(threshold),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def calculate_metrics(labels, scores):

    print("\nSTEP 5: CALCULATING VALIDATION METRICS")
    print("-" * 70)

    labels = labels.astype(np.int8)

    positives = int(np.count_nonzero(labels == 1))
    negatives = len(labels) - positives

    if positives == 0 or negatives == 0:
        raise RuntimeError(
            "Both validation classes are required."
        )

    # Sort predicted probabilities in descending order.
    order = np.argsort(
        -scores,
        kind="mergesort",
    )

    sorted_scores = scores[order]
    sorted_labels = labels[order].astype(np.int64)

    cumulative_tp = np.cumsum(sorted_labels)
    cumulative_fp = np.cumsum(1 - sorted_labels)

    # Evaluate once at the end of every unique threshold group.
    group_ends = np.flatnonzero(
        np.r_[
            sorted_scores[:-1] != sorted_scores[1:],
            True,
        ]
    )

    tp = cumulative_tp[group_ends].astype(np.float64)
    fp = cumulative_fp[group_ends].astype(np.float64)

    thresholds = sorted_scores[group_ends]

    precision_curve = tp / (tp + fp)
    recall_curve = tp / positives

    previous_recall = np.r_[
        0.0,
        recall_curve[:-1],
    ]

    # Average precision: step-wise integral of precision-recall curve.
    average_precision = float(
        np.sum(
            (recall_curve - previous_recall)
            * precision_curve
        )
    )

    # ROC-AUC using grouped ROC points.
    fpr = fp / negatives
    tpr = recall_curve

    roc_x = np.r_[0.0, fpr]
    roc_y = np.r_[0.0, tpr]

    roc_auc = float(
        np.trapezoid(roc_y, roc_x)
    )

    # Select best F1 threshold on validation data.
    f1_curve = (
        2 * precision_curve * recall_curve
        / np.maximum(
            precision_curve + recall_curve,
            1e-15,
        )
    )

    best_index = int(np.argmax(f1_curve))
    best_threshold = float(thresholds[best_index])

    metrics = {
        "validation_rows": len(labels),
        "fraud_cases": positives,
        "legitimate_cases": negatives,
        "fraud_prevalence": float(positives / len(labels)),
        "average_precision_pr_auc": average_precision,
        "roc_auc": roc_auc,
        "brier_score": float(
            np.mean(
                np.square(
                    scores - labels.astype(np.float32)
                )
            )
        ),
        "threshold_0_5": confusion_metrics(
            labels,
            scores,
            0.5,
        ),
        "best_validation_f1_threshold": confusion_metrics(
            labels,
            scores,
            best_threshold,
        ),
    }

    print(f"Validation rows: {len(labels):,}")
    print(f"Fraud cases: {positives:,}")
    print(f"Legitimate cases: {negatives:,}")
    print(f"Fraud prevalence: {positives / len(labels):.6%}")
    print(f"PR-AUC / Average Precision: {average_precision:.6f}")
    print(f"ROC-AUC: {roc_auc:.6f}")
    print(f"Brier score: {metrics['brier_score']:.6f}")

    print("\nTHRESHOLD = 0.5")
    print("-" * 70)

    for key, value in metrics["threshold_0_5"].items():
        print(f"{key}: {value}")

    print("\nBEST F1 THRESHOLD ON VALIDATION")
    print("-" * 70)

    for key, value in metrics["best_validation_f1_threshold"].items():
        print(f"{key}: {value}")

    return metrics


# ============================================================
# SAVE VALIDATION PREDICTIONS
# ============================================================

def save_predictions(targets, predictions):

    print("\nSTEP 6: SAVING VALIDATION PREDICTIONS")
    print("-" * 70)

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    table = pa.table({
        "edge_id": targets["edge_ids"],
        "src_node": targets["src"],
        "dst_node": targets["dst"],
        "step": targets["steps"],
        "isFraud": targets["labels"],
        "fraud_probability": predictions,
    })

    pq.write_table(
        table,
        PREDICTION_FILE,
        compression="zstd",
    )

    print(f"Rows saved: {table.num_rows:,}")
    print(
        f"Prediction file: "
        f"{PREDICTION_FILE.relative_to(ROOT)}"
    )

    return table.num_rows


# ============================================================
# SAVE EXPERIMENT REPORT
# ============================================================

def save_metrics(metrics, prediction_rows):

    METRICS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "project": "FraudShield AI",
        "experiment": "Temporal GraphSAGE full validation",
        "model": "EdgeAwareTemporalGraphSAGE",
        "checkpoint": str(CHECKPOINT_FILE.relative_to(ROOT)),
        "validation_context": [
            "train_edges.parquet",
            "validation_edges.parquet",
        ],
        "test_data_used": False,
        "training_configuration": {
            "epochs": 2,
            "batch_size": BATCH_SIZE,
            "num_neighbors": NUM_NEIGHBORS,
            "hidden_channels": HIDDEN_CHANNELS,
            "edge_channels": EDGE_CHANNELS,
        },
        "prediction_rows_saved": prediction_rows,
        "metrics": metrics,
        "threshold_policy": (
            "Best F1 threshold selected on validation. "
            "Freeze this threshold before final test evaluation."
        ),
        "notes": [
            "Validation probabilities are not automatically calibrated.",
            "Training targets were sampled at a 1:50 fraud-to-legitimate ratio.",
            "Validation evaluation uses the natural validation class distribution.",
            "Validation labels were used only for evaluation and threshold selection.",
        ],
    }

    with METRICS_FILE.open("w") as f:
        json.dump(
            report,
            f,
            indent=2,
        )

    print(f"Metrics report: {METRICS_FILE.relative_to(ROOT)}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FRAUDSHIELD AI")
    print("TEMPORAL GRAPHSAGE FULL VALIDATION EVALUATION")
    print("=" * 70)

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Device: {DEVICE}")

    if DEVICE.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

        torch.cuda.reset_peak_memory_stats()

    module = load_prototype()
    scaler = load_scaler(module)

    model = load_trained_model(module)

    targets = load_validation_targets(
        module,
        scaler,
    )

    graph = build_validation_context(
        module,
        scaler,
    )

    predictions = predict_validation(
        model,
        graph,
        targets,
    )

    metrics = calculate_metrics(
        targets["labels"],
        predictions,
    )

    prediction_rows = save_predictions(
        targets,
        predictions,
    )

    save_metrics(
        metrics,
        prediction_rows,
    )

    print("\nSTEP 7: RESOURCE SUMMARY")
    print("-" * 70)

    report_memory()

    print("\n" + "=" * 70)
    print("TEMPORAL GRAPHSAGE VALIDATION COMPLETE")
    print("=" * 70)

    print("All validation targets evaluated: PASS")
    print("Test data used: NO")
    print("Validation prediction artifact: SAVED")
    print("Validation metrics report: SAVED")

    print("\nNEXT: COMPARE GRAPH MODEL AGAINST XGBOOST AND RANDOM FOREST")


if __name__ == "__main__":
    main()
