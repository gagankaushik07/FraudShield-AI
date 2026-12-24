from pathlib import Path
import duckdb
import json

BASE = Path("dataset/processed/ieee_cis_v1")
OUTPUT = Path("research/experiments/ieee_cis_v107_drift.json")

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=2")

results = {}

print("=" * 72)
print("FRAUDSHIELD AI — V107 TEMPORAL DRIFT ANALYSIS")
print("=" * 72)

for split in ("train", "validation", "internal_test"):
    path = BASE / f"{split}.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    rows = con.execute(f"""
        SELECT
            CASE
                WHEN V107 IS NULL THEN 'MISSING'
                ELSE CAST(V107 AS VARCHAR)
            END AS value,
            COUNT(*) AS total,
            SUM(CAST(isFraud AS BIGINT)) AS fraud
        FROM read_parquet('{path.as_posix()}')
        GROUP BY 1
        ORDER BY 1
    """).fetchall()

    total_rows = sum(int(r[1]) for r in rows)
    total_fraud = sum(int(r[2]) for r in rows)

    results[split] = {
        "rows": total_rows,
        "fraud": total_fraud,
        "values": {}
    }

    print(f"\n{split.upper()}")
    print("-" * 60)

    for value, count, fraud in rows:
        count = int(count)
        fraud = int(fraud)

        rate = 100 * fraud / count if count else 0

        results[split]["values"][value] = {
            "count": count,
            "fraud": fraud,
            "fraud_rate_pct": round(rate, 5),
            "population_pct": round(100 * count / total_rows, 5)
        }

        print(
            f"V107={value:<8} "
            f"Rows: {count:>8,} | "
            f"Fraud: {fraud:>5,} | "
            f"Fraud rate: {rate:>8.5f}%"
        )

    if total_rows != {
        "train": 413378,
        "validation": 88581,
        "internal_test": 88581
    }[split]:
        raise AssertionError(f"{split}: unexpected row count")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, indent=2))

print("\nReport saved:", OUTPUT)
print("\nV107 DRIFT ANALYSIS COMPLETE")
print("=" * 72)

con.close()
