
import json
from pathlib import Path

import duckdb


# ============================================================
# FRAUDSHIELD AI
# GRAPH DATA AUDIT - EXPERIMENT 09
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "processed" / "volume_based"

OUTPUT_FILE = (
    ROOT / "research" / "experiments" / "graph_data_audit.json"
)

SPLITS = ["train", "validation", "test"]


def main():

    print("=" * 65)
    print("FRAUDSHIELD AI")
    print("GRAPH DATA AUDIT")
    print("=" * 65)

    con = duckdb.connect()

    results = {}

    try:

        queries = []

        for split in SPLITS:

            path = DATA_DIR / f"{split}.parquet"

            if not path.exists():
                raise FileNotFoundError(path)

            escaped = str(path).replace("'", "''")

            queries.append(
                f"""
                SELECT
                    '{split}' AS split,
                    step,
                    nameOrig,
                    nameDest,
                    amount,
                    type,
                    isFraud
                FROM read_parquet('{escaped}')
                """
            )

        union_sql = "\nUNION ALL\n".join(queries)

        con.execute(
            f"CREATE TEMP VIEW graph_transactions AS {union_sql}"
        )

        # ----------------------------------------------------
        # 1. Individual split statistics
        # ----------------------------------------------------

        print("\nSTEP 1: TRANSACTION GRAPH STATISTICS")
        print("-" * 65)

        for split in SPLITS:

            query = """
            SELECT
                COUNT(*) AS edges,
                COUNT(DISTINCT nameOrig) AS unique_senders,
                COUNT(DISTINCT nameDest) AS unique_receivers,
                COUNT_IF(nameOrig = nameDest) AS self_loops,
                COUNT_IF(nameOrig IS NULL) AS null_senders,
                COUNT_IF(nameDest IS NULL) AS null_receivers,
                COUNT_IF(isFraud = 1) AS fraud_edges,
                COUNT_IF(isFraud = 0) AS legitimate_edges,
                MIN(step) AS min_step,
                MAX(step) AS max_step
            FROM graph_transactions
            WHERE split = ?
            """

            row = con.execute(
                query,
                [split]
            ).fetchone()

            edges = int(row[0])
            fraud = int(row[6])

            results[split] = {
                "edges": edges,
                "unique_senders": int(row[1]),
                "unique_receivers": int(row[2]),
                "self_loops": int(row[3]),
                "null_senders": int(row[4]),
                "null_receivers": int(row[5]),
                "fraud_edges": fraud,
                "legitimate_edges": int(row[7]),
                "fraud_rate": fraud / edges,
                "min_step": int(row[8]),
                "max_step": int(row[9]),
            }

            print(f"\n{split.upper()}")

            print(f"Transactions / edges: {edges:,}")
            print(f"Unique senders: {row[1]:,}")
            print(f"Unique receivers: {row[2]:,}")
            print(f"Fraud edges: {fraud:,}")
            print(f"Self-loops: {row[3]:,}")
            print(f"NULL senders: {row[4]:,}")
            print(f"NULL receivers: {row[5]:,}")
            print(f"Step range: {row[8]} - {row[9]}")

        # ----------------------------------------------------
        # 2. Global node count
        # ----------------------------------------------------

        print("\nSTEP 2: GLOBAL ACCOUNT NETWORK")
        print("-" * 65)

        node_result = con.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT nameOrig AS account_id
                FROM graph_transactions

                UNION

                SELECT nameDest AS account_id
                FROM graph_transactions
            )
            """
        ).fetchone()

        global_nodes = int(node_result[0])

        total_edges = sum(
            result["edges"]
            for result in results.values()
        )

        print(f"Total transaction edges: {total_edges:,}")
        print(f"Unique account nodes: {global_nodes:,}")

        # ----------------------------------------------------
        # 3. Transaction type distribution
        # ----------------------------------------------------

        print("\nSTEP 3: TRANSACTION TYPE DISTRIBUTION")
        print("-" * 65)

        type_rows = con.execute(
            """
            SELECT
                type,
                COUNT(*) AS total,
                COUNT_IF(isFraud = 1) AS fraud
            FROM graph_transactions
            GROUP BY type
            ORDER BY total DESC
            """
        ).fetchall()

        type_report = {}

        for transaction_type, total, fraud in type_rows:

            total = int(total)
            fraud = int(fraud)

            type_report[transaction_type] = {
                "total": total,
                "fraud": fraud,
                "fraud_rate": fraud / total,
            }

            print(
                f"{transaction_type:15} "
                f"Total: {total:,} | "
                f"Fraud: {fraud:,}"
            )

        # ----------------------------------------------------
        # 4. Temporal distribution
        # ----------------------------------------------------

        print("\nSTEP 4: TEMPORAL GRAPH DISTRIBUTION")
        print("-" * 65)

        temporal_rows = con.execute(
            """
            SELECT
                step,
                COUNT(*) AS edges,
                COUNT_IF(isFraud = 1) AS fraud
            FROM graph_transactions
            GROUP BY step
            ORDER BY step
            """
        ).fetchall()

        print(
            f"Simulation steps containing transactions: "
            f"{len(temporal_rows):,}"
        )

        fraud_steps = [
            {
                "step": int(step),
                "edges": int(edges),
                "fraud": int(fraud),
            }
            for step, edges, fraud in temporal_rows
            if fraud > 0
        ]

        temporal_summary = {
            "simulation_steps": len(temporal_rows),
            "steps_with_fraud": len(fraud_steps),
            "first_fraud_step": (
                fraud_steps[0]["step"]
                if fraud_steps
                else None
            ),
            "last_fraud_step": (
                fraud_steps[-1]["step"]
                if fraud_steps
                else None
            ),
        }

        print(
            "Steps containing fraud:",
            len(fraud_steps)
        )

        # ----------------------------------------------------
        # 5. Final graph audit report
        # ----------------------------------------------------

        report = {
            "project": "FraudShield AI",
            "experiment": "Graph Data Audit",
            "graph_type": "Directed temporal transaction multigraph",
            "node_definition": "Financial account",
            "edge_definition": "Financial transaction",
            "global_nodes": global_nodes,
            "global_edges": total_edges,
            "splits": results,
            "transaction_types": type_report,
            "temporal_summary": temporal_summary,
            "fraud_step_details": fraud_steps,
            "test_data_used_for_model_selection": False,
        }

        OUTPUT_FILE.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(OUTPUT_FILE, "w") as file:
            json.dump(report, file, indent=4)

        print("\n" + "=" * 65)
        print("GRAPH DATA AUDIT COMPLETED")
        print("=" * 65)

        print("Global nodes:", f"{global_nodes:,}")
        print("Global edges:", f"{total_edges:,}")
        print("Report:", OUTPUT_FILE)

    finally:
        con.close()


if __name__ == "__main__":
    main()