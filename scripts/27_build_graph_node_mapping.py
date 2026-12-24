
import json
from pathlib import Path

import duckdb


# ============================================================
# FRAUDSHIELD AI
# GLOBAL GRAPH NODE MAPPING - STEP 12
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "dataset" / "processed" / "features"

GRAPH_DIR = ROOT / "dataset" / "processed" / "graph"

TEMP_DIR = ROOT / "logs" / "duckdb_graph"

OUTPUT_FILE = GRAPH_DIR / "account_nodes.parquet"

MANIFEST_FILE = GRAPH_DIR / "graph_manifest.json"

EXPECTED_NODES = 9_073_900

MEMORY_LIMIT = "4GB"
THREADS = 2

SPLITS = ["train", "validation", "test"]


def sql_path(path):
    """Safely quote a file path for DuckDB SQL."""
    return "'" + str(path).replace("'", "''") + "'"


def initialize_database():

    GRAPH_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = duckdb.connect()

    connection.execute(
        f"SET memory_limit = '{MEMORY_LIMIT}'"
    )

    connection.execute(
        f"SET threads = {THREADS}"
    )

    connection.execute(
        f"SET temp_directory = {sql_path(TEMP_DIR)}"
    )

    connection.execute(
        "SET preserve_insertion_order = false"
    )

    return connection


def validate_input_files():

    files = {}

    for split in SPLITS:

        path = FEATURE_DIR / f"{split}_features.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        files[split] = path

    return files


def build_node_mapping(connection, files):

    print("\nSTEP 1: REGISTER ACCOUNT IDENTIFIERS")
    print("-" * 65)

    endpoint_queries = []

    for split in SPLITS:

        path = sql_path(files[split])

        endpoint_queries.append(
            f"""
            SELECT nameOrig AS account_id
            FROM read_parquet({path})

            UNION ALL

            SELECT nameDest AS account_id
            FROM read_parquet({path})
            """
        )

    all_endpoints = "\nUNION ALL\n".join(
        endpoint_queries
    )

    connection.execute(
        f"""
        CREATE TEMP VIEW all_account_endpoints AS
        {all_endpoints}
        """
    )

    endpoint_count = connection.execute(
        """
        SELECT COUNT(*)
        FROM all_account_endpoints
        """
    ).fetchone()[0]

    print(f"Total account endpoints: {endpoint_count:,}")

    # --------------------------------------------------------
    # 2. Build unique account vocabulary
    # --------------------------------------------------------

    print("\nSTEP 2: GENERATING UNIQUE NODE IDS")
    print("-" * 65)

    connection.execute(
        """
        CREATE TEMP TABLE unique_accounts AS

        SELECT DISTINCT account_id

        FROM all_account_endpoints

        WHERE account_id IS NOT NULL
        """
    )

    unique_count = connection.execute(
        """
        SELECT COUNT(*)
        FROM unique_accounts
        """
    ).fetchone()[0]

    print(f"Unique accounts: {unique_count:,}")

    if unique_count != EXPECTED_NODES:

        raise ValueError(
            f"Expected {EXPECTED_NODES:,} nodes, "
            f"found {unique_count:,}. "
            "Check the input datasets before continuing."
        )

    # --------------------------------------------------------
    # 3. Assign deterministic integer IDs
    # --------------------------------------------------------

    print("\nSTEP 3: ASSIGNING INTEGER NODE IDS")
    print("-" * 65)

    connection.execute(
        """
        CREATE TEMP TABLE account_nodes AS

        SELECT

            (
                ROW_NUMBER() OVER (
                    ORDER BY account_id
                ) - 1
            )::BIGINT AS node_id,

            account_id

        FROM unique_accounts
        """
    )

    stats = connection.execute(
        """
        SELECT
            COUNT(*) AS total_nodes,
            MIN(node_id) AS minimum_id,
            MAX(node_id) AS maximum_id,
            COUNT_IF(account_id IS NULL) AS null_accounts
        FROM account_nodes
        """
    ).fetchone()

    total_nodes = int(stats[0])
    minimum_id = int(stats[1])
    maximum_id = int(stats[2])
    null_accounts = int(stats[3])

    print(f"Total nodes: {total_nodes:,}")
    print(f"Minimum node ID: {minimum_id}")
    print(f"Maximum node ID: {maximum_id:,}")
    print(f"NULL account identifiers: {null_accounts:,}")

    if (
        total_nodes != EXPECTED_NODES
        or minimum_id != 0
        or maximum_id != EXPECTED_NODES - 1
        or null_accounts != 0
    ):
        raise ValueError(
            "Node mapping integrity validation failed."
        )

    # --------------------------------------------------------
    # 4. Export node mapping
    # --------------------------------------------------------

    print("\nSTEP 4: EXPORTING NODE MAPPING")
    print("-" * 65)

    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()

    connection.execute(
        f"""
        COPY account_nodes
        TO {sql_path(OUTPUT_FILE)}
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
        """
    )

    print(f"Mapping saved: {OUTPUT_FILE}")

    # --------------------------------------------------------
    # 5. Verify saved file
    # --------------------------------------------------------

    print("\nSTEP 5: VERIFYING EXPORTED MAPPING")
    print("-" * 65)

    saved_stats = connection.execute(
        """
        SELECT
            COUNT(*) AS total,
            MIN(node_id) AS minimum_id,
            MAX(node_id) AS maximum_id,
            COUNT_IF(account_id IS NULL) AS null_accounts
        FROM read_parquet(?)
        """,
        [str(OUTPUT_FILE)],
    ).fetchone()

    if (
        int(saved_stats[0]) != EXPECTED_NODES
        or int(saved_stats[1]) != 0
        or int(saved_stats[2]) != EXPECTED_NODES - 1
        or int(saved_stats[3]) != 0
    ):
        raise ValueError(
            "Exported node mapping failed verification."
        )

    print("Exported node mapping: VERIFIED")

    return {
        "total_nodes": total_nodes,
        "minimum_node_id": minimum_id,
        "maximum_node_id": maximum_id,
        "null_account_identifiers": null_accounts,
        "output_file": str(OUTPUT_FILE),
    }


def main():

    print("=" * 65)
    print("FRAUDSHIELD AI")
    print("GLOBAL ACCOUNT-TO-NODE MAPPING")
    print("=" * 65)

    connection = initialize_database()

    try:

        files = validate_input_files()

        result = build_node_mapping(
            connection,
            files,
        )

        manifest = {
            "project": "FraudShield AI",
            "stage": "Global Graph Node Mapping",
            "graph_type": "Directed temporal transaction multigraph",
            "node_definition": "Financial account",
            "node_id_type": "Signed 64-bit integer",
            "node_id_assignment": (
                "Deterministic lexicographic ordering "
                "of unique account identifiers"
            ),
            "mapping_scope": "All three chronological partitions",
            "transductive_vocabulary": True,
            "test_endpoint_identifiers_used_for_vocabulary": True,
            "test_transaction_features_used_for_training": False,
            "test_labels_used_for_training": False,
            "training_split_steps": [1, 323],
            "validation_split_steps": [324, 377],
            "test_split_steps": [378, 743],
            "node_mapping": result,
            "split_files": {
                split: str(path)
                for split, path in files.items()
            },
        }

        with open(MANIFEST_FILE, "w") as file:
            json.dump(manifest, file, indent=4)

        print("\n" + "=" * 65)
        print("GLOBAL NODE MAPPING COMPLETED")
        print("=" * 65)

        print("Total nodes:", f"{result['total_nodes']:,}")
        print("Node mapping:", OUTPUT_FILE)
        print("Graph manifest:", MANIFEST_FILE)

    finally:
        connection.close()


if __name__ == "__main__":
    main()