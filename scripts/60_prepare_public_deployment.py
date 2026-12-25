from pathlib import Path
import hashlib
import hmac
import json
import secrets
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "deployment" / "assets"

SOURCES = {
    "model": "artifacts/checkpoints/xgboost_eta_005.json",
    "calibrator": "artifacts/calibration/xgboost_eta005_platt.joblib",
    "test": "artifacts/predictions/xgboost_eta005_final_test_predictions.parquet",
    "report": "research/experiments/xgboost_eta005_final_test_metrics.json",
    "global_shap": "artifacts/explainability/xgboost_eta005_global_shap.json",
    "local_shap": "artifacts/explainability/xgboost_eta005_top20_local_shap.json",
    "edges": "dataset/processed/graph/edges/validation_edges.parquet",
    "xgb": "artifacts/predictions/xgboost_validation_predictions.parquet",
    "calibrated": "artifacts/predictions/xgboost_eta005_calibrated_validation.parquet",
    "sage": "artifacts/predictions/temporal_graphsage_validation_predictions.parquet",
}

GRAPH_FILES = {
    "edges": (
        "dataset/processed/graph/edges/validation_edges.parquet",
        ["edge_id", "src_node", "dst_node", "step",
         "edge_time", "type_code", "amount_log1p"],
    ),
    "xgb": (
        "artifacts/predictions/xgboost_validation_predictions.parquet",
        ["edge_id", "src_node", "dst_node", "step",
         "xgb_eta005_probability"],
    ),
    "calibrated": (
        "artifacts/predictions/xgboost_eta005_calibrated_validation.parquet",
        ["edge_id", "step", "xgb_eta005_calibrated_probability"],
    ),
    "sage": (
        "artifacts/predictions/temporal_graphsage_validation_predictions.parquet",
        ["edge_id", "src_node", "dst_node", "step", "fraud_probability"],
    ),
}

if DEST.exists() and any(DEST.iterdir()):
    raise RuntimeError(
        f"{DEST} is not empty. Preserve the existing package; "
        "inspect it before deciding whether to replace it."
    )

for name, relative in SOURCES.items():
    if not (ROOT / relative).is_file():
        raise FileNotFoundError(f"Missing required source: {relative}")

salt = secrets.token_bytes(32)
maps = {"node": {}, "edge": {}}
reverse_maps = {"node": {}, "edge": {}}


def pseudonym(kind, value):
    raw = int(value)

    if raw not in maps[kind]:
        message = f"{kind}:{raw}".encode()
        digest = hmac.new(salt, message, hashlib.sha256).digest()
        result = int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)

        previous = reverse_maps[kind].get(result)
        if previous is not None and previous != raw:
            raise RuntimeError(f"{kind} pseudonym collision detected.")

        maps[kind][raw] = result
        reverse_maps[kind][result] = raw

    return maps[kind][raw]


def replace_column(table, name, values):
    index = table.schema.get_field_index(name)
    if index < 0:
        raise RuntimeError(f"Missing column: {name}")
    return table.set_column(
        index,
        name,
        pa.array(values, type=pa.int64()),
    )


def sorted_original(relative, columns):
    table = pq.read_table(ROOT / relative, columns=columns)

    if "isFraud" not in table.column_names:
        raise RuntimeError(f"Expected local alignment label missing: {relative}")

    order = np.argsort(table["edge_id"].to_numpy(), kind="stable")
    table = table.take(pa.array(order))

    return table


print("========== VERIFY ORIGINAL GRAPH ALIGNMENT ==========")

reference = None

for name, (relative, output_columns) in GRAPH_FILES.items():
    source_columns = list(dict.fromkeys(
        output_columns + ["isFraud"]
    ))

    table = sorted_original(relative, source_columns)

    ids = table["edge_id"].to_numpy()
    if len(np.unique(ids)) != len(ids):
        raise RuntimeError(f"Duplicate edge_id values in {relative}")

    signature = {
        "edge_id": ids,
        "isFraud": table["isFraud"].to_numpy(),
        "step": table["step"].to_numpy(),
    }

    if "src_node" in table.column_names:
        signature["src_node"] = table["src_node"].to_numpy()
        signature["dst_node"] = table["dst_node"].to_numpy()

    if reference is None:
        reference = signature
    else:
        for column, values in signature.items():
            if column in reference and not np.array_equal(
                reference[column], values
            ):
                raise RuntimeError(
                    f"Graph alignment mismatch: {name}.{column}"
                )

    print(f"PASS {name}: {len(table):,} aligned rows")

print("\n========== BUILD SANITIZED DEPLOYMENT ASSETS ==========")

manifest = {}

def destination(relative):
    path = DEST / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# Copy small, required non-Parquet assets.
for name in ("model", "calibrator", "report", "global_shap", "local_shap"):
    relative = SOURCES[name]
    target = destination(relative)
    shutil.copy2(ROOT / relative, target)
    manifest[relative] = {
        "bytes": target.stat().st_size,
        "type": "file",
    }
    print("COPIED", relative)


# Final test predictions: omit the individual ground-truth label.
test_source = ROOT / SOURCES["test"]
test_columns = [
    "test_row_index",
    "step",
    "xgb_eta005_probability",
    "calibrated_probability",
    "frozen_threshold_prediction",
]
test_table = pq.read_table(test_source, columns=test_columns)

test_relative = SOURCES["test"]
test_target = destination(test_relative)

pq.write_table(test_table, test_target, compression="zstd")
manifest[test_relative] = {
    "bytes": test_target.stat().st_size,
    "rows": test_table.num_rows,
    "columns": test_table.column_names,
}
print("SANITIZED test predictions:", test_table.num_rows)


# Graph files: retain only query-required columns, remove labels,
# and pseudonymize all graph node and edge identifiers.
for name, (relative, columns) in GRAPH_FILES.items():
    source_table = pq.read_table(ROOT / relative, columns=columns)

    source_table = replace_column(
        source_table,
        "edge_id",
        [pseudonym("edge", value)
         for value in source_table["edge_id"].to_pylist()],
    )

    for node_column in ("src_node", "dst_node"):
        if node_column in source_table.column_names:
            source_table = replace_column(
                source_table,
                node_column,
                [pseudonym("node", value)
                 for value in source_table[node_column].to_pylist()],
            )

    target = destination(relative)
    pq.write_table(source_table, target, compression="zstd")

    manifest[relative] = {
        "bytes": target.stat().st_size,
        "rows": source_table.num_rows,
        "columns": source_table.column_names,
    }

    if "isFraud" in source_table.column_names:
        raise RuntimeError(f"Ground-truth label leaked into {relative}")

    print(f"SANITIZED {name}: {source_table.num_rows:,} rows")


manifest_path = ROOT / "deployment" / "assets-manifest.json"
manifest_path.parent.mkdir(parents=True, exist_ok=True)
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

print("\n========== FINAL PACKAGE ==========")
print("Destination:", DEST)
print("Package size:", sum(
    p.stat().st_size for p in DEST.rglob("*") if p.is_file()
) / (1024 ** 2), "MB")
print("Distinct pseudonymized nodes:", len(maps["node"]))
print("Distinct pseudonymized edges:", len(maps["edge"]))
print("Ground-truth labels in deployment Parquet: NONE")
print("Original research assets: UNCHANGED")
print("MANIFEST:", manifest_path)
