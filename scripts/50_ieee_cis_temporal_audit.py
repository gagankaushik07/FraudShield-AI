from pathlib import Path
import duckdb
import json

ROOT = Path("dataset/external/ieee_cis/extracted")
SOURCE = ROOT / "train_transaction.csv"
OUTPUT = Path("research/experiments/ieee_cis_temporal_audit.json")

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='4GB'")
con.execute("SET threads=4")

print("=" * 72)
print("FRAUDSHIELD AI — IEEE-CIS TEMPORAL DISTRIBUTION AUDIT")
print("=" * 72)

query = f"""
WITH ordered AS (
    SELECT
        TransactionID,
        TransactionDT,
        isFraud,
        NTILE(10) OVER (
            ORDER BY TransactionDT, TransactionID
        ) AS time_decile
    FROM read_csv_auto('{SOURCE.as_posix()}', header=true)
)
SELECT
    time_decile,
    COUNT(*) AS transactions,
    SUM(isFraud) AS fraud_transactions,
    COUNT(*) - SUM(isFraud) AS legitimate_transactions,
    ROUND(100.0 * AVG(isFraud), 5) AS fraud_percentage,
    MIN(TransactionDT) AS min_transaction_dt,
    MAX(TransactionDT) AS max_transaction_dt,
    MIN(TransactionID) AS min_transaction_id,
    MAX(TransactionID) AS max_transaction_id
FROM ordered
GROUP BY time_decile
ORDER BY time_decile
"""

rows = con.execute(query).fetchdf()

print("\nCHRONOLOGICAL DISTRIBUTION")
print("-" * 72)

for _, row in rows.iterrows():
    print(
        f"Decile {int(row.time_decile):2d} | "
        f"Rows: {int(row.transactions):7,d} | "
        f"Fraud: {int(row.fraud_transactions):5,d} | "
        f"Rate: {row.fraud_percentage:8.5f}% | "
        f"DT: {int(row.min_transaction_dt):9,d}"
        f"–{int(row.max_transaction_dt):9,d}"
    )

result = {
    "method": "NTILE(10) ordered by TransactionDT, TransactionID",
    "deciles": [
        {
            key: (
                int(value)
                if key not in {"fraud_percentage"}
                else float(value)
            )
            for key, value in row.items()
        }
        for row in rows.to_dict(orient="records")
    ],
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(result, indent=2))

print("\nSaved:", OUTPUT)
print("\nTEMPORAL AUDIT COMPLETE")
con.close()
