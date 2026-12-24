
from pathlib import Path
import json

import duckdb
import pyarrow.parquet as pq


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    ROOT / "dataset" / "processed" / "volume_based"
)

OUTPUT_DIR = (
    ROOT / "dataset" / "processed" / "features"
)

TEMP_DIR = ROOT / "logs" / "duckdb_temp"

MANIFEST_PATH = OUTPUT_DIR / "feature_manifest.json"

MEMORY_LIMIT = "4GB"
THREADS = 2

SPLITS = ["train", "validation", "test"]

EXPECTED_ROWS = {
    "train": 4_463_587,
    "validation": 943_289,
    "test": 955_744
}


# =========================================================
# 2. SQL PATH HELPER
# =========================================================

def sql_path(path):

    return "'" + str(path).replace("'", "''") + "'"


# =========================================================
# 3. INITIALIZE DUCKDB
# =========================================================

def initialize_database():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True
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


# =========================================================
# 4. REGISTER ALL TRANSACTIONS
# =========================================================

def register_transactions(connection):

    paths = []

    for split in SPLITS:

        path = INPUT_DIR / f"{split}.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        paths.append(path)

    queries = []

    for path in paths:

        queries.append(
            f"""
            SELECT
                step,
                amount,
                nameOrig,
                nameDest
            FROM read_parquet({sql_path(path)})
            """
        )

    union_query = "\nUNION ALL\n".join(queries)

    connection.execute(
        f"""
        CREATE TEMP VIEW all_transactions AS
        {union_query}
        """
    )

    print("Registered all three transaction datasets.")


# =========================================================
# 5. BUILD HOURLY ACCOUNT ACTIVITY
# =========================================================

def build_account_activity(connection):

    print("\nBuilding account activity history...")

    connection.execute(
        """
        CREATE TEMP TABLE account_hourly AS

        SELECT

            account_id,
            step,

            SUM(out_count)::BIGINT AS out_count,

            SUM(in_count)::BIGINT AS in_count,

            SUM(out_amount)::DOUBLE AS out_amount,

            SUM(in_amount)::DOUBLE AS in_amount

        FROM (

            -- Sender activity: outgoing transaction

            SELECT

                nameOrig AS account_id,
                step,

                1::BIGINT AS out_count,
                0::BIGINT AS in_count,

                amount::DOUBLE AS out_amount,
                0.0::DOUBLE AS in_amount

            FROM all_transactions

            UNION ALL

            -- Receiver activity: incoming transaction

            SELECT

                nameDest AS account_id,
                step,

                0::BIGINT AS out_count,
                1::BIGINT AS in_count,

                0.0::DOUBLE AS out_amount,
                amount::DOUBLE AS in_amount

            FROM all_transactions

        ) AS account_events

        GROUP BY
            account_id,
            step
        """
    )

    result = connection.execute(
        """
        SELECT
            COUNT(*) AS account_hour_records,
            COUNT(DISTINCT account_id) AS unique_accounts
        FROM account_hourly
        """
    ).fetchone()

    print(
        f"Account-hour records: {result[0]:,}"
    )

    print(
        f"Unique accounts: {result[1]:,}"
    )


# =========================================================
# 6. CALCULATE CUMULATIVE HISTORICAL ACTIVITY
# =========================================================

def build_cumulative_history(connection):

    print("\nCalculating cumulative account history...")

    connection.execute(
        """
        CREATE TEMP TABLE account_history AS

        SELECT

            account_id,
            step,

            SUM(in_count) OVER (
                PARTITION BY account_id
                ORDER BY step
                ROWS BETWEEN UNBOUNDED PRECEDING
                AND CURRENT ROW
            ) AS cum_in_count,

            SUM(out_count) OVER (
                PARTITION BY account_id
                ORDER BY step
                ROWS BETWEEN UNBOUNDED PRECEDING
                AND CURRENT ROW
            ) AS cum_out_count,

            SUM(in_amount) OVER (
                PARTITION BY account_id
                ORDER BY step
                ROWS BETWEEN UNBOUNDED PRECEDING
                AND CURRENT ROW
            ) AS cum_in_amount,

            SUM(out_amount) OVER (
                PARTITION BY account_id
                ORDER BY step
                ROWS BETWEEN UNBOUNDED PRECEDING
                AND CURRENT ROW
            ) AS cum_out_amount

        FROM account_hourly
        """
    )

    print("Cumulative account history created.")


# =========================================================
# 7. GENERATE TEMPORAL FEATURES
# =========================================================

def generate_features(connection, split):

    input_path = INPUT_DIR / f"{split}.parquet"

    output_path = OUTPUT_DIR / f"{split}_features.parquet"

    if output_path.exists():
        output_path.unlink()

    print(f"\nGenerating {split} features...")

    query = f"""

    COPY (

        WITH sender_join AS (

            SELECT

                t.*,

                s.account_id AS sender_history_id,

                s.step AS sender_last_active_step,

                s.cum_in_count AS sender_cum_in_count,

                s.cum_out_count AS sender_cum_out_count,

                s.cum_in_amount AS sender_cum_in_amount,

                s.cum_out_amount AS sender_cum_out_amount

            FROM read_parquet({sql_path(input_path)}) AS t

            ASOF LEFT JOIN account_history AS s

            ON
                t.nameOrig = s.account_id
                AND t.step > s.step

        ),

        receiver_join AS (

            SELECT

                s.*,

                r.account_id AS receiver_history_id,

                r.step AS receiver_last_active_step,

                r.cum_in_count AS receiver_cum_in_count,

                r.cum_out_count AS receiver_cum_out_count,

                r.cum_in_amount AS receiver_cum_in_amount,

                r.cum_out_amount AS receiver_cum_out_amount

            FROM sender_join AS s

            ASOF LEFT JOIN account_history AS r

            ON
                s.nameDest = r.account_id
                AND s.step > r.step

        )

        SELECT

            -- Original transaction information

            step,
            type,
            amount,

            LN(1.0 + amount) AS amount_log1p,

            nameOrig,
            nameDest,

            isFraud,

            -- Temporal information

            CAST(
                (step - 1) % 24
                AS UTINYINT
            ) AS hour_of_day,

            CAST(
                FLOOR((step - 1) / 24) + 1
                AS SMALLINT
            ) AS simulation_day,

            SIN(
                2.0 * PI() * ((step - 1) % 24) / 24.0
            ) AS hour_sin,

            COS(
                2.0 * PI() * ((step - 1) % 24) / 24.0
            ) AS hour_cos,

            -- Sender historical activity

            COALESCE(
                sender_cum_out_count, 0
            ) AS sender_prev_out_count,

            COALESCE(
                sender_cum_in_count, 0
            ) AS sender_prev_in_count,

            COALESCE(
                sender_cum_out_amount, 0.0
            ) AS sender_prev_out_amount,

            COALESCE(
                sender_cum_in_amount, 0.0
            ) AS sender_prev_in_amount,

            COALESCE(
                sender_cum_out_amount /
                NULLIF(sender_cum_out_count, 0),
                0.0
            ) AS sender_prev_avg_out_amount,

            COALESCE(
                sender_cum_in_amount /
                NULLIF(sender_cum_in_count, 0),
                0.0
            ) AS sender_prev_avg_in_amount,

            CASE
                WHEN sender_history_id IS NULL
                THEN FALSE
                ELSE TRUE
            END AS sender_has_prior_activity,

            CASE
                WHEN sender_history_id IS NULL
                THEN NULL
                ELSE step - sender_last_active_step
            END AS sender_steps_since_last_activity,

            -- Receiver historical activity

            COALESCE(
                receiver_cum_in_count, 0
            ) AS receiver_prev_in_count,

            COALESCE(
                receiver_cum_out_count, 0
            ) AS receiver_prev_out_count,

            COALESCE(
                receiver_cum_in_amount, 0.0
            ) AS receiver_prev_in_amount,

            COALESCE(
                receiver_cum_out_amount, 0.0
            ) AS receiver_prev_out_amount,

            COALESCE(
                receiver_cum_in_amount /
                NULLIF(receiver_cum_in_count, 0),
                0.0
            ) AS receiver_prev_avg_in_amount,

            COALESCE(
                receiver_cum_out_amount /
                NULLIF(receiver_cum_out_count, 0),
                0.0
            ) AS receiver_prev_avg_out_amount,

            CASE
                WHEN receiver_history_id IS NULL
                THEN FALSE
                ELSE TRUE
            END AS receiver_has_prior_activity,

            CASE
                WHEN receiver_history_id IS NULL
                THEN NULL
                ELSE step - receiver_last_active_step
            END AS receiver_steps_since_last_activity

        FROM receiver_join

    )

    TO {sql_path(output_path)}

    (
        FORMAT PARQUET,
        COMPRESSION ZSTD
    )

    """

    connection.execute(query)

    metadata = pq.ParquetFile(output_path).metadata

    if metadata.num_rows != EXPECTED_ROWS[split]:

        raise ValueError(
            f"{split}: Expected {EXPECTED_ROWS[split]:,} "
            f"rows but generated {metadata.num_rows:,}."
        )

    print(f"Rows generated: {metadata.num_rows:,}")

    print(
        f"File size: "
        f"{output_path.stat().st_size / (1024 ** 2):.2f} MB"
    )

    return {
        "rows": metadata.num_rows,
        "columns": len(
            pq.ParquetFile(output_path).schema_arrow.names
        ),
        "file_size_mb": round(
            output_path.stat().st_size / (1024 ** 2),
            2
        )
    }


# =========================================================
# 8. MAIN EXECUTION
# =========================================================

def main():

    print("=" * 65)
    print("FRAUDSHIELD AI")
    print("HISTORICAL FEATURE ENGINEERING")
    print("=" * 65)

    connection = initialize_database()

    results = {}

    try:

        register_transactions(connection)

        build_account_activity(connection)

        build_cumulative_history(connection)

        for split in SPLITS:

            results[split] = generate_features(
                connection,
                split
            )

        manifest = {
            "project": "FraudShield AI",

            "feature_engineering_method": (
                "Historical hourly account aggregation "
                "with strict backward ASOF joins"
            ),

            "history_policy": (
                "Only transactions from strictly earlier "
                "simulation steps are used."
            ),

            "fraud_labels_used_in_history": False,

            "splits": results
        }

        with open(
            MANIFEST_PATH,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(manifest, file, indent=4)

        print("\n" + "=" * 65)

        print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")

        print("=" * 65)

        for split, values in results.items():

            print(
                f"{split.upper()}: "
                f"{values['rows']:,} rows, "
                f"{values['columns']} columns"
            )

        print("\nOutput directory:")
        print(OUTPUT_DIR)

    finally:

        connection.close()


if __name__ == "__main__":
    main()