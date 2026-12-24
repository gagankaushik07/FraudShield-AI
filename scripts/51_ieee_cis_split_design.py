from pathlib import Path
import duckdb
import json

SOURCE = Path(
    "dataset/external/ieee_cis/extracted/train_transaction.csv"
)
OUTPUT = Path(
    "research/experiments/ieee_cis_split_design.json"
)

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='4GB'")
con.execute("SET threads=4")

print("=" * 72)
print("FRAUDSHIELD AI — IEEE-CIS CHRONOLOGICAL SPLIT DESIGN")
print("=" * 72)

source = SOURCE.as_posix()

con.execute(f"""
CREATE TEMP TABLE ieee_split_rows AS
WITH ordered AS (
    SELECT
        CAST(TransactionID AS BIGINT) AS transaction_id,
        CAST(TransactionDT AS BIGINT) AS transaction_dt,
        CAST(isFraud AS INTEGER) AS target,

        ROW_NUMBER() OVER (
            ORDER BY
                CAST(TransactionDT AS BIGINT),
                CAST(TransactionID AS BIGINT)
        ) AS row_num,

        COUNT(*) OVER () AS total_rows

    FROM read_csv_auto('{source}', header=true)
)
SELECT
    *,
    CASE
        WHEN row_num <= FLOOR(total_rows * 0.70)
            THEN 'train'
        WHEN row_num <= FLOOR(total_rows * 0.85)
            THEN 'validation'
        ELSE 'internal_test'
    END AS split
FROM ordered
""")

total_rows = con.execute("""
SELECT COUNT(*) FROM ieee_split_rows
""").fetchone()[0]

unique_ids = con.execute("""
SELECT COUNT(DISTINCT transaction_id)
FROM ieee_split_rows
""").fetchone()[0]

if total_rows != unique_ids:
    raise AssertionError("Duplicate TransactionID detected.")

summary = con.execute("""
SELECT
    split,
    COUNT(*) AS rows,
    SUM(target) AS fraud_rows,
    COUNT(*) - SUM(target) AS legitimate_rows,
    ROUND(100.0 * SUM(target) / COUNT(*), 5) AS fraud_rate_pct,
    MIN(transaction_dt) AS min_dt,
    MAX(transaction_dt) AS max_dt,
    MIN(row_num) AS first_row,
    MAX(row_num) AS last_row
FROM ieee_split_rows
GROUP BY split
ORDER BY
    CASE split
        WHEN 'train' THEN 1
        WHEN 'validation' THEN 2
        WHEN 'internal_test' THEN 3
    END
""").fetchall()

expected_train = total_rows * 70 // 100
expected_85 = total_rows * 85 // 100

expected_counts = {
    "train": expected_train,
    "validation": expected_85 - expected_train,
    "internal_test": total_rows - expected_85,
}

results = {}

print("\nSPLIT SUMMARY")
print("-" * 72)

for row in summary:
    (
        split, rows, fraud, legitimate, fraud_rate,
        min_dt, max_dt, first_row, last_row
    ) = row

    rows = int(rows)
    fraud = int(fraud)
    legitimate = int(legitimate)

    if rows != expected_counts[split]:
        raise AssertionError(
            f"{split}: expected {expected_counts[split]}, got {rows}"
        )

    results[split] = {
        "rows": rows,
        "fraud_rows": fraud,
        "legitimate_rows": legitimate,
        "fraud_rate_pct": float(fraud_rate),
        "min_transaction_dt": int(min_dt),
        "max_transaction_dt": int(max_dt),
        "first_row": int(first_row),
        "last_row": int(last_row),
    }

    print(
        f"{split.upper():<14} "
        f"Rows: {rows:>8,} | "
        f"Fraud: {fraud:>6,} | "
        f"Legitimate: {legitimate:>8,} | "
        f"Rate: {float(fraud_rate):.5f}%"
    )

def get_boundary(split, descending=False):
    order = "DESC" if descending else "ASC"

    row = con.execute(f"""
        SELECT transaction_dt, transaction_id
        FROM ieee_split_rows
        WHERE split = ?
        ORDER BY row_num {order}
        LIMIT 1
    """, [split]).fetchone()

    return (int(row[0]), int(row[1]))

print("\nCHRONOLOGICAL BOUNDARY VALIDATION")
print("-" * 72)

train_end = get_boundary("train", descending=True)
validation_start = get_boundary("validation")
validation_end = get_boundary("validation", descending=True)
test_start = get_boundary("internal_test")

print(f"Training end:       {train_end}")
print(f"Validation start:   {validation_start}")
print(f"Validation end:     {validation_end}")
print(f"Internal test start:{test_start}")

if not train_end < validation_start:
    raise AssertionError("Training/validation chronology violated.")

if not validation_end < test_start:
    raise AssertionError("Validation/test chronology violated.")

fraud_total = sum(item["fraud_rows"] for item in results.values())

if sum(item["rows"] for item in results.values()) != total_rows:
    raise AssertionError("Split row counts do not cover the dataset.")

if fraud_total != con.execute("""
    SELECT SUM(target) FROM ieee_split_rows
""").fetchone()[0]:
    raise AssertionError("Fraud-label totals do not match.")

report = {
    "dataset": "IEEE-CIS Fraud Detection",
    "source": str(SOURCE),
    "ordering": ["TransactionDT", "TransactionID"],
    "strategy": "chronological_70_15_15",
    "total_rows": int(total_rows),
    "unique_transaction_ids": int(unique_ids),
    "total_fraud_rows": int(fraud_total),
    "splits": results,
    "boundaries": {
        "train_end": list(train_end),
        "validation_start": list(validation_start),
        "validation_end": list(validation_end),
        "internal_test_start": list(test_start),
    },
    "validation": {
        "row_coverage": True,
        "unique_transaction_ids": True,
        "chronological_order": True,
        "fraud_totals_consistent": True,
    },
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(report, indent=2))

print("\nSaved:", OUTPUT)
print("\nALL SPLIT DESIGN CHECKS PASSED")
print("=" * 72)

con.close()
