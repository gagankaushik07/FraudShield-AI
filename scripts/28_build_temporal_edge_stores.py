
import json
from pathlib import Path

import duckdb


# ============================================================
# FRAUDSHIELD AI
# TEMPORAL TRANSACTION EDGE STORES - STEP 13
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "dataset" / "processed" / "features"
GRAPH_DIR = ROOT / "dataset" / "processed" / "graph"
EDGE_DIR = GRAPH_DIR / "edges"

NODE_FILE = GRAPH_DIR / "account_nodes.parquet"

TEMP_DIR = ROOT / "logs" / "duckdb_graph"

MANIFEST_FILE = GRAPH_DIR / "edge_store_manifest.json"

MEMORY_LIMIT = "4GB"
THREADS = 2

EXPECTED_NODES = 9_073_900

SPLITS = {
    "train": {
        "rows": 4_463_587,
        "fraud": 3_643,
        "min_step": 1,
        "max_step": 323,
    },
    "validation": {
        "rows": 943_289,
        "fraud": 560,
        "min_step": 324,
        "max_step": 377,
    },
    "test": {
        "rows": 955_744,
        "fraud": 4_010,
        "min_step": 378,
        "max_step": 743,
    },
}

TRANSACTION_TYPES = {
    "CASH_IN": 0,
    "CASH_OUT": 1,
    "DEBIT": 2,
    "PAYMENT": 3,
    "TRANSFER": 4,
}

# All these are transaction-level inputs.
# isFraud is deliberately stored separately as a label column.
EDGE_FEATURE_COLUMNS = [
    "type_code",
    "amount_log1p",
    "hour_of_day",
    "simulation_day",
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
]


def sql_path(path):
    """Safely quote file paths for DuckDB."""
    return "'" + str(path).replace("'", "''") + "'"


def initialize_database():

    GRAPH_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    EDGE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    con = duckdb.connect()

    con.execute(
        f"SET memory_limit = '{MEMORY_LIMIT}'"
    )

    con.execute(
        f"SET threads = {THREADS}"
    )

    con.execute(
        f"SET temp_directory = {sql_path(TEMP_DIR)}"
    )

    con.execute(
        "SET preserve_insertion_order = false"
    )

    return con


def validate_inputs():

    if not NODE_FILE.exists():
        raise FileNotFoundError(
            f"Node mapping missing: {NODE_FILE}"
        )

    node_stats = duckdb.connect().execute(
        """
        SELECT
            COUNT(*),
            MIN(node_id),
            MAX(node_id),
            COUNT_IF(account_id IS NULL)
        FROM read_parquet(?)
        """,
        [str(NODE_FILE)],
    ).fetchone()

    if (
        int(node_stats[0]) != EXPECTED_NODES
        or int(node_stats[1]) != 0
        or int(node_stats[2]) != EXPECTED_NODES - 1
        or int(node_stats[3]) != 0
    ):
        raise ValueError(
            "Global node mapping failed integrity checks."
        )

    files = {}

    for split in SPLITS:

        path = FEATURE_DIR / f"{split}_features.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        files[split] = path

    print("Node mapping integrity: VERIFIED")
    print("Feature split files: VERIFIED")

    return files


def build_edge_store(con, split, input_file):

    expected = SPLITS[split]

    output_file = EDGE_DIR / f"{split}_edges.parquet"

    temporary_file = EDGE_DIR / f"{split}_edges.tmp.parquet"

    if temporary_file.exists():
        temporary_file.unlink()

    print("\n" + "=" * 65)
    print(f"BUILDING {split.upper()} EDGE STORE")
    print("=" * 65)

    source = sql_path(input_file)
    node_map = sql_path(NODE_FILE)
    destination = sql_path(temporary_file)

    # LEFT JOIN is intentional: it allows us to detect
    # missing mappings rather than silently dropping edges.
    query = f"""
    COPY (

        SELECT

            (
                ROW_NUMBER() OVER (
                    ORDER BY
                        t.step,
                        s.node_id,
                        d.node_id,
                        t.amount_log1p,
                        t.type,
                        t.isFraud
                ) - 1
            )::BIGINT AS edge_id,

            s.node_id::BIGINT AS src_node,

            d.node_id::BIGINT AS dst_node,

            t.step::INTEGER AS step,

            (2 * t.step)::BIGINT AS edge_time,

            CASE t.type
                WHEN 'CASH_IN' THEN 0
                WHEN 'CASH_OUT' THEN 1
                WHEN 'DEBIT' THEN 2
                WHEN 'PAYMENT' THEN 3
                WHEN 'TRANSFER' THEN 4
                ELSE -1
            END::TINYINT AS type_code,

            t.amount_log1p::DOUBLE AS amount_log1p,

            t.hour_of_day,
            t.simulation_day,
            t.hour_sin,
            t.hour_cos,

            t.sender_prev_out_count,
            t.sender_prev_in_count,
            t.sender_prev_out_amount,
            t.sender_prev_in_amount,
            t.sender_prev_avg_out_amount,
            t.sender_prev_avg_in_amount,
            t.sender_has_prior_activity,
            t.sender_steps_since_last_activity,

            t.receiver_prev_in_count,
            t.receiver_prev_out_count,
            t.receiver_prev_in_amount,
            t.receiver_prev_out_amount,
            t.receiver_prev_avg_in_amount,
            t.receiver_prev_avg_out_amount,
            t.receiver_has_prior_activity,
            t.receiver_steps_since_last_activity,

            -- Supervision/evaluation target.
            -- Never pass this column as a graph feature.
            t.isFraud::TINYINT AS isFraud

        FROM read_parquet({source}) AS t

        LEFT JOIN read_parquet({node_map}) AS s
            ON t.nameOrig = s.account_id

        LEFT JOIN read_parquet({node_map}) AS d
            ON t.nameDest = d.account_id

    )
    TO {destination}
    (
        FORMAT PARQUET,
        COMPRESSION ZSTD
    )
    """

    print("Joining sender and receiver node identifiers...")
    print("Writing transaction edges to Parquet...")

    con.execute(query)

    # --------------------------------------------------------
    # Validate temporary edge store before replacing output
    # --------------------------------------------------------

    print("\nVALIDATING TEMPORARY EDGE STORE")

    stats = con.execute(
        """
        SELECT
            COUNT(*) AS edges,
            COUNT(DISTINCT edge_id) AS unique_edge_ids,

            COUNT_IF(src_node IS NULL) AS missing_sources,
            COUNT_IF(dst_node IS NULL) AS missing_destinations,

            COUNT_IF(
                src_node < 0 OR src_node >= ?
                OR dst_node < 0 OR dst_node >= ?
            ) AS invalid_node_ids,

            COUNT_IF(src_node = dst_node) AS self_loops,

            COUNT_IF(type_code < 0 OR type_code > 4)
                AS invalid_transaction_types,

            COUNT_IF(edge_time != 2 * step)
                AS invalid_edge_times,

            COUNT_IF(isFraud = 1) AS fraud_edges,
            COUNT_IF(isFraud = 0) AS legitimate_edges,

            MIN(step) AS minimum_step,
            MAX(step) AS maximum_step,

            COUNT_IF(
                isFraud IS NULL OR isFraud NOT IN (0, 1)
            ) AS invalid_labels

        FROM read_parquet(?)
        """,
        [
            EXPECTED_NODES,
            EXPECTED_NODES,
            str(temporary_file),
        ],
    ).fetchone()

    result = {
        "edges": int(stats[0]),
        "unique_edge_ids": int(stats[1]),
        "missing_sources": int(stats[2]),
        "missing_destinations": int(stats[3]),
        "invalid_node_ids": int(stats[4]),
        "self_loops": int(stats[5]),
        "invalid_transaction_types": int(stats[6]),
        "invalid_edge_times": int(stats[7]),
        "fraud_edges": int(stats[8]),
        "legitimate_edges": int(stats[9]),
        "minimum_step": int(stats[10]),
        "maximum_step": int(stats[11]),
        "invalid_labels": int(stats[12]),
    }

    checks = {
        "expected_edge_count": result["edges"] == expected["rows"],
        "unique_edge_ids": result["unique_edge_ids"] == expected["rows"],
        "all_source_nodes_mapped": result["missing_sources"] == 0,
        "all_destination_nodes_mapped": result["missing_destinations"] == 0,
        "valid_node_ids": result["invalid_node_ids"] == 0,
        "no_self_loops": result["self_loops"] == 0,
        "valid_transaction_types": result["invalid_transaction_types"] == 0,
        "valid_edge_times": result["invalid_edge_times"] == 0,
        "expected_fraud_count": result["fraud_edges"] == expected["fraud"],
        "expected_step_range": (
            result["minimum_step"] == expected["min_step"]
            and result["maximum_step"] == expected["max_step"]
        ),
        "valid_labels": result["invalid_labels"] == 0,
    }

    for name, passed in checks.items():
        print(
            f"{'PASS' if passed else 'FAIL'} | "
            f"{name}"
        )

    for key, value in result.items():
        print(f"{key}: {value:,}")

    if not all(checks.values()):
        temporary_file.unlink(missing_ok=True)

        raise ValueError(
            f"{split} edge store failed integrity validation. "
            "Existing output was not replaced."
        )

    # Promote only a successfully validated file.
    temporary_file.replace(output_file)

    file_size_mb = output_file.stat().st_size / 1024**2

    result["file_size_mb"] = round(file_size_mb, 2)
    result["output_file"] = str(output_file)
    result["checks"] = checks
    result["passed"] = True

    print(f"\nSaved: {output_file}")
    print(f"File size: {file_size_mb:.2f} MB")

    return result


def main():

    print("=" * 65)
    print("FRAUDSHIELD AI")
    print("TEMPORAL TRANSACTION EDGE STORE GENERATION")
    print("=" * 65)

    con = initialize_database()

    try:

        files = validate_inputs()

        results = {}

        for split, input_file in files.items():

            results[split] = build_edge_store(
                con,
                split,
                input_file,
            )

        total_edges = sum(
            result["edges"]
            for result in results.values()
        )

        total_fraud = sum(
            result["fraud_edges"]
            for result in results.values()
        )

        manifest = {
            "project": "FraudShield AI",
            "stage": "Temporal Transaction Edge Stores",
            "graph_type": "Directed temporal transaction multigraph",
            "node_count": EXPECTED_NODES,
            "edge_count": total_edges,
            "fraud_edge_count": total_fraud,
            "node_mapping": str(NODE_FILE),
            "edge_direction": "sender_node -> receiver_node",
            "edge_id_scope": "Unique within each split",
            "edge_timestamp_encoding": "edge_time = 2 * simulation_step",
            "strict_sampling_cutoff": (
                "For target step s, use edge_label_time = 2*s - 1"
            ),
            "same_step_edges_excluded": True,
            "future_edges_excluded": True,
            "fraud_label_column": "isFraud",
            "label_usage_policy": (
                "isFraud is a supervision/evaluation label only. "
                "Never include it in node features, edge features, "
                "or message-passing inputs."
            ),
            "transductive_node_vocabulary": True,
            "test_endpoint_ids_used_for_node_mapping": True,
            "test_labels_used_for_model_training": False,
            "test_data_used_for_model_selection": False,
            "edge_feature_columns": EDGE_FEATURE_COLUMNS,
            "splits": results,
        }

        with open(MANIFEST_FILE, "w") as file:
            json.dump(manifest, file, indent=4)

        print("\n" + "=" * 65)
        print("TEMPORAL EDGE STORE GENERATION COMPLETED")
        print("=" * 65)

        print(f"Total nodes: {EXPECTED_NODES:,}")
        print(f"Total edges: {total_edges:,}")
        print(f"Total fraud edges: {total_fraud:,}")

        print("\nEdge files:")

        for split in SPLITS:
            print(results[split]["output_file"])

        print("\nManifest:", MANIFEST_FILE)

    finally:
        con.close()


if __name__ == "__main__":
    main()
