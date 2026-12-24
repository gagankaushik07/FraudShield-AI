from pathlib import Path
import duckdb
import json

SOURCE = Path("dataset/processed/ieee_cis_v1/train.parquet")
PROFILE = Path("research/experiments/ieee_cis_feature_profile.json")
CARDINALITY = Path("research/experiments/ieee_cis_cardinality_audit.json")
OUTPUT = Path("research/experiments/ieee_cis_missingness_signal.json")

for path in (SOURCE, PROFILE, CARDINALITY):
    if not path.exists():
        raise FileNotFoundError(path)

profile = json.loads(PROFILE.read_text())
cardinality = json.loads(CARDINALITY.read_text())

features = cardinality["features"]

def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"

def quote_identifier(value):
    return '"' + str(value).replace('"', '""') + '"'

def chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

print("=" * 72)
print("FRAUDSHIELD AI — MISSINGNESS SIGNAL AUDIT")
print("=" * 72)

# ------------------------------------------------------------
# 1. Validate schema and target
# ------------------------------------------------------------

schema = con.execute(f"""
    DESCRIBE SELECT *
    FROM read_parquet({sql_string(SOURCE.as_posix())})
""").fetchall()

types = {row[0]: row[1] for row in schema}
feature_names = {item["name"] for item in features}

if feature_names != set(types) - {
    "TransactionID", "TransactionDT", "isFraud"
}:
    raise AssertionError("Feature schema mismatch.")

rows, fraud_total = con.execute(f"""
    SELECT
        COUNT(*),
        SUM(CAST(isFraud AS BIGINT))
    FROM read_parquet({sql_string(SOURCE.as_posix())})
""").fetchone()

rows = int(rows)
fraud_total = int(fraud_total)

if rows != profile["rows"]:
    raise AssertionError("Training row count mismatch.")

baseline_rate = 100.0 * fraud_total / rows

print("\nSTEP 1: TRAINING BASELINE")
print("-" * 72)
print(f"Training rows:       {rows:,}")
print(f"Training fraud:      {fraud_total:,}")
print(f"Baseline fraud rate: {baseline_rate:.5f}%")
print(f"Features to audit:   {len(features)}")

# ------------------------------------------------------------
# 2. Process feature batches
# ------------------------------------------------------------

print("\nSTEP 2: ANALYZING MISSINGNESS BY FEATURE")
print("-" * 72)

results = {}
batches = list(chunks(features, 8))

for batch_number, batch in enumerate(batches, start=1):
    expressions = []

    for index, item in enumerate(batch):
        name = item["name"]
        dtype = types[name].upper()
        column = quote_identifier(name)

        if any(token in dtype for token in (
            "DOUBLE", "FLOAT", "REAL"
        )):
            valid = (
                f"({column} IS NOT NULL AND NOT isnan({column}))"
            )
        else:
            valid = f"({column} IS NOT NULL)"

        missing = f"NOT ({valid})"

        expressions.extend([
            f'COUNT(*) FILTER (WHERE {missing}) AS "m_{index}"',
            (
                f'COALESCE(SUM(CAST(isFraud AS BIGINT)) '
                f'FILTER (WHERE {missing}), 0) AS "mf_{index}"'
            ),
            f'COUNT(*) FILTER (WHERE {valid}) AS "o_{index}"',
            (
                f'COALESCE(SUM(CAST(isFraud AS BIGINT)) '
                f'FILTER (WHERE {valid}), 0) AS "of_{index}"'
            ),
        ])

    query = f"""
        SELECT {", ".join(expressions)}
        FROM read_parquet({sql_string(SOURCE.as_posix())})
    """

    cursor = con.execute(query)
    values = dict(zip(
        [description[0] for description in cursor.description],
        cursor.fetchone()
    ))

    for index, item in enumerate(batch):
        name = item["name"]

        missing_count = int(values[f"m_{index}"])
        fraud_missing = int(values[f"mf_{index}"])
        observed_count = int(values[f"o_{index}"])
        fraud_observed = int(values[f"of_{index}"])

        if missing_count + observed_count != rows:
            raise AssertionError(f"{name}: row accounting failed.")

        if fraud_missing + fraud_observed != fraud_total:
            raise AssertionError(f"{name}: fraud accounting failed.")

        missing_rate = (
            100.0 * fraud_missing / missing_count
            if missing_count else None
        )

        observed_rate = (
            100.0 * fraud_observed / observed_count
            if observed_count else None
        )

        difference = (
            missing_rate - observed_rate
            if missing_rate is not None
            and observed_rate is not None
            else None
        )

        lift = (
            missing_rate / observed_rate
            if missing_rate is not None
            and observed_rate is not None
            and observed_rate > 0
            else None
        )

        results[name] = {
            "missing_count": missing_count,
            "observed_count": observed_count,
            "missing_prevalence_pct": round(
                100.0 * missing_count / rows, 5
            ),
            "fraud_missing": fraud_missing,
            "fraud_observed": fraud_observed,
            "fraud_rate_when_missing_pct": (
                round(missing_rate, 5)
                if missing_rate is not None else None
            ),
            "fraud_rate_when_observed_pct": (
                round(observed_rate, 5)
                if observed_rate is not None else None
            ),
            "missing_vs_observed_difference_pp": (
                round(difference, 5)
                if difference is not None else None
            ),
            "fraud_rate_lift": (
                round(lift, 5)
                if lift is not None else None
            ),
        }

    print(
        f"Batch {batch_number:>2}/{len(batches)} "
        f"| {len(batch):>2} features | COMPLETE"
    )

# ------------------------------------------------------------
# 3. Rank missingness signals
# ------------------------------------------------------------

print("\nSTEP 3: IDENTIFYING STRONGEST MISSINGNESS DIFFERENCES")
print("-" * 72)

ranked = [
    item for item in results.items()
    if item[1]["missing_vs_observed_difference_pp"] is not None
]

ranked.sort(
    key=lambda item: abs(
        item[1]["missing_vs_observed_difference_pp"]
    ),
    reverse=True
)

for name, item in ranked[:25]:
    difference = item["missing_vs_observed_difference_pp"]

    print(
        f"{name:<24} "
        f"Missing: {item['missing_prevalence_pct']:>8.3f}% | "
        f"Fraud if missing: "
        f"{item['fraud_rate_when_missing_pct']:>8.3f}% | "
        f"Fraud if observed: "
        f"{item['fraud_rate_when_observed_pct']:>8.3f}% | "
        f"Difference: {difference:+8.3f} pp"
    )

# ------------------------------------------------------------
# 4. Examine V107 specifically
# ------------------------------------------------------------

print("\nSTEP 4: V107 CONSTANT-FEATURE INVESTIGATION")
print("-" * 72)

v107 = results["V107"]

print("Missing count:", f"{v107['missing_count']:,}")
print("Observed count:", f"{v107['observed_count']:,}")
print("Missingness:", f"{v107['missing_prevalence_pct']:.5f}%")
print("Fraud rate when missing:",
      v107["fraud_rate_when_missing_pct"])
print("Fraud rate when observed:",
      v107["fraud_rate_when_observed_pct"])
print("Missingness difference:",
      v107["missing_vs_observed_difference_pp"])

# ------------------------------------------------------------
# 5. Summarize
# ------------------------------------------------------------

high_signal = [
    {
        "name": name,
        "difference_pp": item["missing_vs_observed_difference_pp"],
        "missing_prevalence_pct": item["missing_prevalence_pct"],
        "fraud_rate_when_missing_pct": item["fraud_rate_when_missing_pct"],
        "fraud_rate_when_observed_pct": item["fraud_rate_when_observed_pct"],
    }
    for name, item in ranked[:25]
]

report = {
    "dataset": "IEEE-CIS Fraud Detection",
    "source": str(SOURCE),
    "analysis_scope": "training_partition_only",
    "rows": rows,
    "fraud_rows": fraud_total,
    "baseline_fraud_rate_pct": round(baseline_rate, 5),
    "feature_count": len(results),
    "features": results,
    "top_missingness_signals": high_signal,
    "v107_investigation": v107,
    "interpretation": (
        "Univariate descriptive associations only. "
        "Differences do not establish causality or feature usefulness "
        "after multivariate modeling."
    ),
    "validation": {
        "all_features_processed": len(results) == len(features),
        "row_accounting_verified": True,
        "fraud_accounting_verified": True,
        "training_only": True,
    },
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(report, indent=2))

print("\nSTEP 5: FINAL VALIDATION")
print("-" * 72)
print("Features processed:", len(results))
print("Row accounting: VERIFIED")
print("Fraud accounting: VERIFIED")
print("Training-only analysis: VERIFIED")
print("\nReport saved:", OUTPUT)
print("\nMISSINGNESS SIGNAL AUDIT COMPLETE")
print("=" * 72)

con.close()
