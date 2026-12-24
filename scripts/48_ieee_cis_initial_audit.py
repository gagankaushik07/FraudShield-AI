from pathlib import Path
import json
import duckdb

ROOT = Path("dataset/external/ieee_cis/extracted")
OUTPUT = Path("research/experiments/ieee_cis_initial_audit.json")

FILES = {
    "train_transaction": ROOT / "train_transaction.csv",
    "train_identity": ROOT / "train_identity.csv",
    "test_transaction": ROOT / "test_transaction.csv",
    "test_identity": ROOT / "test_identity.csv",
    "sample_submission": ROOT / "sample_submission.csv",
}

for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing {name}: {path}")

con = duckdb.connect(":memory:")
con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")

def describe_file(path):
    return con.execute(
        "DESCRIBE SELECT * FROM read_csv_auto(?)",
        [str(path.resolve())],
    ).fetchall()

def basic_stats(path):
    return con.execute("""
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT TransactionID) AS unique_ids,
            MIN(TransactionDT) AS min_time,
            MAX(TransactionDT) AS max_time,
            QUANTILE_CONT(TransactionDT, 0.25) AS q25,
            QUANTILE_CONT(TransactionDT, 0.50) AS q50,
            QUANTILE_CONT(TransactionDT, 0.75) AS q75
        FROM read_csv_auto(?)
    """, [str(path.resolve())]).fetchone()

def missingness(path):
    columns = describe_file(path)
    names = [row[0] for row in columns]

    expressions = []
    for name in names:
        escaped = '"' + name.replace('"', '""') + '"'
        expressions.append(
            f'COUNT(*) FILTER (WHERE {escaped} IS NULL) AS "{name}"'
        )

    sql = "SELECT " + ", ".join(expressions) + " FROM read_csv_auto(?)"
    result = con.execute(sql, [str(path.resolve())]).fetchone()

    total = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?)",
        [str(path.resolve())],
    ).fetchone()[0]

    values = [
        {
            "column": name,
            "null_count": int(count),
            "null_percentage": round(100 * count / total, 4),
        }
        for name, count in zip(names, result)
    ]

    return sorted(
        values,
        key=lambda item: item["null_percentage"],
        reverse=True,
    )

def identity_join(transaction_path, identity_path):
    return con.execute("""
        SELECT
            COUNT(*) AS transaction_rows,
            COUNT(i.TransactionID) AS matched_rows,
            COUNT(*) - COUNT(i.TransactionID) AS unmatched_rows,
            COUNT(DISTINCT t.TransactionID) AS unique_transaction_ids,
            COUNT(DISTINCT i.TransactionID) AS unique_matched_identity_ids
        FROM read_csv_auto(?) t
        LEFT JOIN read_csv_auto(?) i
            ON t.TransactionID = i.TransactionID
    """, [
        str(transaction_path.resolve()),
        str(identity_path.resolve()),
    ]).fetchone()

def duplicate_id_count(path):
    return con.execute("""
        SELECT COUNT(*) - COUNT(DISTINCT TransactionID)
        FROM read_csv_auto(?)
    """, [str(path.resolve())]).fetchone()[0]

report = {}

print("=" * 72)
print("FRAUDSHIELD AI — IEEE-CIS INITIAL DATA AUDIT")
print("=" * 72)

# Basic dimensions and transaction-ID checks
for name in [
    "train_transaction",
    "train_identity",
    "test_transaction",
    "test_identity",
    "sample_submission",
]:
    description = describe_file(FILES[name])
    print(f"\n{name}")
    print(f"Columns: {len(description)}")

    report[name] = {
        "columns": len(description),
        "column_names": [row[0] for row in description],
    }

for name in ["train_transaction", "test_transaction"]:
    path = FILES[name]
    stats = basic_stats(path)

    result = {
        "rows": int(stats[0]),
        "unique_transaction_ids": int(stats[1]),
        "duplicate_transaction_ids": int(
            duplicate_id_count(path)
        ),
        "min_transaction_dt": int(stats[2]),
        "max_transaction_dt": int(stats[3]),
        "transaction_dt_quartiles": [
            float(value) for value in stats[4:7]
        ],
    }

    report[name].update(result)

    print(f"\n{name} statistics")
    for key, value in result.items():
        print(f"{key}: {value}")

# Training target distribution
fraud = con.execute("""
    SELECT
        COUNT(*) FILTER (WHERE isFraud = 1),
        COUNT(*) FILTER (WHERE isFraud = 0),
        COUNT(*)
    FROM read_csv_auto(?)
""", [str(FILES["train_transaction"].resolve())]).fetchone()

fraud_count, legitimate_count, total = map(int, fraud)

report["target_distribution"] = {
    "fraud": fraud_count,
    "legitimate": legitimate_count,
    "total": total,
    "fraud_percentage": round(100 * fraud_count / total, 6),
}

print("\nTarget distribution")
print(report["target_distribution"])

# Identity join coverage
for split in ["train", "test"]:
    values = identity_join(
        FILES[f"{split}_transaction"],
        FILES[f"{split}_identity"],
    )

    transaction_rows, matched, unmatched, unique_tx, unique_identity = (
        map(int, values)
    )

    result = {
        "transaction_rows": transaction_rows,
        "matched_identity_rows": matched,
        "unmatched_transaction_rows": unmatched,
        "identity_match_percentage": round(
            100 * matched / transaction_rows, 4
        ),
        "unique_transaction_ids": unique_tx,
        "unique_matched_identity_ids": unique_identity,
    }

    report[f"{split}_identity_join"] = result
    print(f"\n{split.upper()} identity join")
    print(result)

# Missingness profiles
for name in [
    "train_transaction",
    "train_identity",
    "test_transaction",
    "test_identity",
]:
    print(f"\n{name}: top 15 columns by missingness")
    values = missingness(FILES[name])

    report[name]["missingness"] = values

    for item in values[:15]:
        print(
            f"{item['column']:<28}"
            f"{item['null_count']:>12,} "
            f"({item['null_percentage']:>7.3f}%)"
        )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(report, indent=2))

print("\n" + "=" * 72)
print(f"Audit saved to: {OUTPUT}")
print("INITIAL DATA AUDIT COMPLETE")
print("=" * 72)

con.close()
