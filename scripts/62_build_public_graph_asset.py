from pathlib import Path
import json

import duckdb
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "deployment/assets"
OUTPUT = ASSETS / "graph/validation_graph_joined.parquet"

FILES = {
    "edges": ASSETS / "dataset/processed/graph/edges/validation_edges.parquet",
    "xgb": ASSETS / "artifacts/predictions/xgboost_validation_predictions.parquet",
    "calibrated": ASSETS / "artifacts/predictions/xgboost_eta005_calibrated_validation.parquet",
    "sage": ASSETS / "artifacts/predictions/temporal_graphsage_validation_predictions.parquet",
}

EXPECTED_ROWS = 943289

for name, path in FILES.items():
    if not path.is_file():
        raise FileNotFoundError(f"Missing sanitized {name} file: {path}")

if OUTPUT.exists():
    raise FileExistsError(f"Output already exists: {OUTPUT}")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

def sql_path(path):
    return "'" + str(path).replace("'", "''") + "'"

sql = f"""
COPY (
    SELECT
        e.edge_id,
        e.src_node,
        e.dst_node,
        e.step,
        e.edge_time,
        e.type_code,
        e.amount_log1p,
        x.xgb_eta005_probability,
        c.xgb_eta005_calibrated_probability,
        g.fraud_probability
    FROM read_parquet({sql_path(FILES["edges"])}) AS e
    INNER JOIN read_parquet({sql_path(FILES["xgb"])}) AS x
        ON e.edge_id = x.edge_id
        AND e.src_node = x.src_node
        AND e.dst_node = x.dst_node
        AND e.step = x.step
    INNER JOIN read_parquet({sql_path(FILES["calibrated"])}) AS c
        ON e.edge_id = c.edge_id
        AND e.step = c.step
    INNER JOIN read_parquet({sql_path(FILES["sage"])}) AS g
        ON e.edge_id = g.edge_id
        AND e.src_node = g.src_node
        AND e.dst_node = g.dst_node
        AND e.step = g.step
) TO {sql_path(OUTPUT)}
(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
"""

print("========== BUILD PREJOINED GRAPH ==========")

con = duckdb.connect(":memory:", config={
    "threads": "2",
    "preserve_insertion_order": "false",
})

try:
    con.execute(sql)
finally:
    con.close()

parquet = pq.ParquetFile(OUTPUT)
rows = parquet.metadata.num_rows
columns = parquet.schema_arrow.names

expected_columns = [
    "edge_id",
    "src_node",
    "dst_node",
    "step",
    "edge_time",
    "type_code",
    "amount_log1p",
    "xgb_eta005_probability",
    "xgb_eta005_calibrated_probability",
    "fraud_probability",
]

if rows != EXPECTED_ROWS:
    OUTPUT.unlink(missing_ok=True)
    raise RuntimeError(f"Expected {EXPECTED_ROWS:,} rows; got {rows:,}")

if columns != expected_columns:
    OUTPUT.unlink(missing_ok=True)
    raise RuntimeError(f"Unexpected schema: {columns}")

if any("fraud" == c.lower() or "isfraud" in c.lower() or "label" in c.lower()
       for c in columns):
    OUTPUT.unlink(missing_ok=True)
    raise RuntimeError("Ground-truth field found in graph output.")

print("PASS rows:", f"{rows:,}")
print("PASS columns:", columns)
print("PASS ground-truth labels excluded")
print("Output size:", round(OUTPUT.stat().st_size / 1024**2, 2), "MB")

manifest_path = ROOT / "deployment/assets-manifest.json"
manifest = json.loads(manifest_path.read_text())

old_paths = [
    "dataset/processed/graph/edges/validation_edges.parquet",
    "artifacts/predictions/xgboost_validation_predictions.parquet",
    "artifacts/predictions/xgboost_eta005_calibrated_validation.parquet",
    "artifacts/predictions/temporal_graphsage_validation_predictions.parquet",
]

# Remove only the sanitized intermediate copies after a successful build.
for relative in old_paths:
    path = ASSETS / relative
    path.unlink()
    manifest.pop(relative, None)
    print("REMOVED intermediate:", relative)

manifest["graph/validation_graph_joined.parquet"] = {
    "bytes": OUTPUT.stat().st_size,
    "rows": rows,
    "columns": columns,
}

manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

print("\nPREJOINED GRAPH PACKAGE READY")
print("Original research data remains untouched.")
