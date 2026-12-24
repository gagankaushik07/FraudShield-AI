
import json
from pathlib import Path

import duckdb


# ============================================================
# FRAUDSHIELD AI - FEATURE QUALITY VALIDATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = PROJECT_ROOT / "dataset" / "processed" / "features"

OUTPUT_FILE = (
    PROJECT_ROOT
    / "research"
    / "experiments"
    / "feature_validation.json"
)

EXPECTED_ROWS = {
    "train": 4_463_587,
    "validation": 943_289,
    "test": 955_744,
}

EXPECTED_COLUMNS = 27

REQUIRED_COLUMNS = [
    "step",
    "amount",
    "amount_log1p",
    "isFraud",
    "hour_of_day",
    "simulation_day",
    "sender_has_prior_activity",
    "receiver_has_prior_activity",
    "sender_prev_in_count",
    "sender_prev_out_count",
    "receiver_prev_in_count",
    "receiver_prev_out_count",
    "sender_prev_in_amount",
    "sender_prev_out_amount",
    "receiver_prev_in_amount",
    "receiver_prev_out_amount",
    "sender_steps_since_last_activity",
    "receiver_steps_since_last_activity",
]

COUNT_COLUMNS = [
    "sender_prev_in_count",
    "sender_prev_out_count",
    "receiver_prev_in_count",
    "receiver_prev_out_count",
]

AMOUNT_COLUMNS = [
    "sender_prev_in_amount",
    "sender_prev_out_amount",
    "receiver_prev_in_amount",
    "receiver_prev_out_amount",
]


def count_value(value):
    """Convert DuckDB aggregate output to a normal integer."""
    return int(value or 0)


def validate_split(name, file_path, connection):

    print(f"\n{'=' * 60}")
    print(name.upper())
    print("=" * 60)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {file_path}"
        )

    relation = connection.read_parquet(str(file_path))

    # --------------------------------------------------------
    # 1. Dataset dimensions
    # --------------------------------------------------------

    row_count = connection.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [str(file_path)]
    ).fetchone()[0]

    schema = relation.columns
    column_count = len(schema)

    print(f"Rows: {row_count:,}")
    print(f"Columns: {column_count}")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in schema
    ]

    errors = {}

    if row_count != EXPECTED_ROWS[name]:
        errors["unexpected_row_count"] = {
            "expected": EXPECTED_ROWS[name],
            "actual": row_count,
        }

    if column_count != EXPECTED_COLUMNS:
        errors["unexpected_column_count"] = {
            "expected": EXPECTED_COLUMNS,
            "actual": column_count,
        }

    if missing_columns:
        errors["missing_required_columns"] = missing_columns

    if missing_columns:
        return {
            "rows": row_count,
            "columns": column_count,
            "missing_columns": missing_columns,
            "errors": errors,
            "passed": False,
        }

    # --------------------------------------------------------
    # 2. Data quality checks
    # --------------------------------------------------------

    query = """
    SELECT

        -- Target validation
        COALESCE(
            COUNT_IF(isFraud IS NULL OR isFraud NOT IN (0, 1)),
            0
        ) AS invalid_labels,

        -- Transaction amount validation
        COALESCE(
            COUNT_IF(
                amount IS NULL
                OR NOT isfinite(CAST(amount AS DOUBLE))
                OR amount < 0
            ),
            0
        ) AS invalid_amounts,

        -- Log transformation validation
        COALESCE(
            COUNT_IF(
                amount_log1p IS NULL
                OR NOT isfinite(CAST(amount_log1p AS DOUBLE))
                OR ABS(
                    amount_log1p - LN(1.0 + amount)
                ) > 0.000001
            ),
            0
        ) AS invalid_amount_log,

        -- Simulation time validation
        COALESCE(
            COUNT_IF(step IS NULL OR step < 1 OR step > 743),
            0
        ) AS invalid_steps,

        COALESCE(
            COUNT_IF(
                hour_of_day IS NULL
                OR hour_of_day < 0
                OR hour_of_day > 23
            ),
            0
        ) AS invalid_hours,

        COALESCE(
            COUNT_IF(
                simulation_day IS NULL
                OR simulation_day < 1
                OR simulation_day > 31
            ),
            0
        ) AS invalid_simulation_days,

        -- Prior activity flag consistency
        COALESCE(
            COUNT_IF(
                CAST(sender_has_prior_activity AS BOOLEAN)
                IS DISTINCT FROM
                (sender_steps_since_last_activity IS NOT NULL)
            ),
            0
        ) AS sender_flag_mismatches,

        COALESCE(
            COUNT_IF(
                CAST(receiver_has_prior_activity AS BOOLEAN)
                IS DISTINCT FROM
                (receiver_steps_since_last_activity IS NOT NULL)
            ),
            0
        ) AS receiver_flag_mismatches,

        -- A known activity gap must be at least one step
        COALESCE(
            COUNT_IF(
                sender_steps_since_last_activity IS NOT NULL
                AND sender_steps_since_last_activity < 1
            ),
            0
        ) AS invalid_sender_gaps,

        COALESCE(
            COUNT_IF(
                receiver_steps_since_last_activity IS NOT NULL
                AND receiver_steps_since_last_activity < 1
            ),
            0
        ) AS invalid_receiver_gaps,

        -- Historical transaction counts must be nonnegative
        COALESCE(
            COUNT_IF(
                sender_prev_in_count < 0
                OR sender_prev_out_count < 0
                OR receiver_prev_in_count < 0
                OR receiver_prev_out_count < 0
            ),
            0
        ) AS negative_historical_counts,

        -- Historical amounts must be nonnegative
        COALESCE(
            COUNT_IF(
                sender_prev_in_amount < 0
                OR sender_prev_out_amount < 0
                OR receiver_prev_in_amount < 0
                OR receiver_prev_out_amount < 0
            ),
            0
        ) AS negative_historical_amounts,

        -- Report legitimate missing-history values.
        -- These are informational, NOT validation errors.
        COUNT_IF(
            sender_steps_since_last_activity IS NULL
        ) AS null_sender_activity_gaps,

        COUNT_IF(
            receiver_steps_since_last_activity IS NULL
        ) AS null_receiver_activity_gaps

    FROM read_parquet(?)
    """

    row = connection.execute(
        query,
        [str(file_path)]
    ).fetchone()

    result_names = [
        "invalid_labels",
        "invalid_amounts",
        "invalid_amount_log",
        "invalid_steps",
        "invalid_hours",
        "invalid_simulation_days",
        "sender_flag_mismatches",
        "receiver_flag_mismatches",
        "invalid_sender_gaps",
        "invalid_receiver_gaps",
        "negative_historical_counts",
        "negative_historical_amounts",
        "null_sender_activity_gaps",
        "null_receiver_activity_gaps",
    ]

    checks = {
        key: count_value(value)
        for key, value in zip(result_names, row)
    }

    # --------------------------------------------------------
    # 3. Null counts for all columns
    # --------------------------------------------------------

    null_query = "SELECT "

    null_expressions = [
        f'COUNT_IF("{column}" IS NULL) AS "{column}"'
        for column in schema
    ]

    null_query += ", ".join(null_expressions)
    null_query += " FROM read_parquet(?)"

    null_row = connection.execute(
        null_query,
        [str(file_path)]
    ).fetchone()

    null_counts = {
        column: count_value(value)
        for column, value in zip(schema, null_row)
    }

    # --------------------------------------------------------
    # 4. Decide validation result
    # --------------------------------------------------------

    validation_error_keys = [
        key
        for key in checks
        if not key.startswith("null_")
    ]

    for key in validation_error_keys:
        if checks[key] > 0:
            errors[key] = checks[key]

    # --------------------------------------------------------
    # 5. Display results
    # --------------------------------------------------------

    print("\nQUALITY CHECKS")

    for key, value in checks.items():

        if key.startswith("null_"):
            status = "INFO"
        else:
            status = "PASS" if value == 0 else "FAIL"

        print(f"{status:5} | {key}: {value:,}")

    print("\nNULL VALUES IN FEATURES")

    for column, value in null_counts.items():
        if value > 0:
            print(f"{column}: {value:,}")

    passed = len(errors) == 0

    print("\nRESULT:", "PASSED" if passed else "FAILED")

    return {
        "rows": row_count,
        "columns": column_count,
        "checks": checks,
        "null_counts": null_counts,
        "errors": errors,
        "passed": passed,
    }


def main():

    print("=" * 60)
    print("FRAUDSHIELD AI")
    print("FEATURE QUALITY VALIDATION")
    print("=" * 60)

    connection = duckdb.connect()

    results = {}

    try:

        for name in ["train", "validation", "test"]:

            file_path = (
                FEATURE_DIR / f"{name}_features.parquet"
            )

            results[name] = validate_split(
                name,
                file_path,
                connection
            )

    finally:
        connection.close()

    # --------------------------------------------------------
    # 6. Save validation report
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "project": "FraudShield AI",
        "validation_type": "Feature Quality Validation",
        "expected_columns": EXPECTED_COLUMNS,
        "splits": results,
        "overall_passed": all(
            result["passed"]
            for result in results.values()
        ),
    }

    with open(OUTPUT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 60)

    for name, result in results.items():
        status = "PASSED" if result["passed"] else "FAILED"
        print(f"{name.upper():12}: {status}")

    print("-" * 60)

    if report["overall_passed"]:
        print("ALL FEATURE VALIDATION CHECKS PASSED")
    else:
        print("FEATURE VALIDATION FAILED - CHECK ERRORS ABOVE")

    print(f"\nReport saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
