from pathlib import Path
import duckdb
import json

SOURCE = Path("dataset/processed/ieee_cis_v1/train.parquet")
MANIFEST = Path("research/experiments/ieee_cis_split_design.json")
OUTPUT = Path("research/experiments/ieee_cis_feature_profile.json")

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

if not MANIFEST.exists():
    raise FileNotFoundError(MANIFEST)

manifest = json.loads(MANIFEST.read_text())
expected = manifest["splits"]["train"]

def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"

def quote_identifier(value):
    return '"' + str(value).replace('"', '""') + '"'

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='4GB'")
con.execute("SET threads=4")

source = SOURCE.as_posix()

print("=" * 72)
print("FRAUDSHIELD AI — IEEE-CIS FEATURE PROFILE")
print("=" * 72)

# ------------------------------------------------------------
# 1. Inspect the training schema
# ------------------------------------------------------------

print("\nSTEP 1: INSPECTING TRAINING SCHEMA")

schema = con.execute(f"""
    DESCRIBE SELECT *
    FROM read_parquet({sql_string(source)})
""").fetchall()

columns = [
    {"name": row[0], "dtype": row[1]}
    for row in schema
]

print("Total columns:", len(columns))

# ------------------------------------------------------------
# 2. Calculate missingness in one aggregate scan
# ------------------------------------------------------------

print("\nSTEP 2: CALCULATING FEATURE MISSINGNESS")
print("Scanning training Parquet dataset...")

aggregates = ["COUNT(*) AS total_rows"]

for index, column in enumerate(columns):
    name = column["name"]
    dtype = column["dtype"].upper()
    quoted = quote_identifier(name)

    if "DOUBLE" in dtype or "FLOAT" in dtype:
        predicate = f"({quoted} IS NULL OR isnan({quoted}))"
    else:
        predicate = f"({quoted} IS NULL)"

    aggregates.append(
        f'COUNT(*) FILTER (WHERE {predicate}) AS "missing_{index}"'
    )

query = f"""
    SELECT
        {", ".join(aggregates)}
    FROM read_parquet({sql_string(source)})
"""

stats = con.execute(query).fetchone()

total_rows = int(stats[0])

if total_rows != expected["rows"]:
    raise AssertionError(
        f"Unexpected training rows: {total_rows}"
    )

fraud_rows = int(con.execute(f"""
    SELECT SUM(CAST(isFraud AS BIGINT))
    FROM read_parquet({sql_string(source)})
""").fetchone()[0])

if fraud_rows != expected["fraud_rows"]:
    raise AssertionError("Training fraud count differs from manifest.")

# ------------------------------------------------------------
# 3. Build feature metadata
# ------------------------------------------------------------

print("\nSTEP 3: CLASSIFYING FEATURE ROLES")

profile = []

for index, column in enumerate(columns):
    name = column["name"]
    dtype = column["dtype"]

    missing = int(stats[index + 1])
    missing_rate = 100.0 * missing / total_rows

    upper_dtype = dtype.upper()

    if name == "isFraud":
        role = "target"
    elif name == "TransactionID":
        role = "identifier_excluded"
    elif name == "TransactionDT":
        role = "raw_timestamp_derive_features"
    else:
        role = "candidate_feature"

    if (
        "VARCHAR" in upper_dtype
        or "BOOLEAN" in upper_dtype
        or "ENUM" in upper_dtype
    ):
        kind = "categorical_candidate"
    elif any(token in upper_dtype for token in (
        "INT", "DOUBLE", "FLOAT", "DECIMAL", "HUGEINT"
    )):
        kind = "numeric_candidate"
    else:
        kind = "other"

    profile.append({
        "name": name,
        "dtype": dtype,
        "role": role,
        "kind": kind,
        "missing_count": missing,
        "missing_rate_pct": round(missing_rate, 5),
        "non_missing_count": total_rows - missing,
    })

candidate_features = [
    item for item in profile
    if item["role"] == "candidate_feature"
]

categorical = [
    item for item in candidate_features
    if item["kind"] == "categorical_candidate"
]

numeric = [
    item for item in candidate_features
    if item["kind"] == "numeric_candidate"
]

other = [
    item for item in candidate_features
    if item["kind"] == "other"
]

all_null = [
    item for item in profile
    if item["missing_count"] == total_rows
]

over_80 = [
    item for item in profile
    if item["missing_rate_pct"] >= 80
]

over_95 = [
    item for item in profile
    if item["missing_rate_pct"] >= 95
]

# ------------------------------------------------------------
# 4. Print feature profile summary
# ------------------------------------------------------------

print("\nSTEP 4: FEATURE PROFILE SUMMARY")
print("-" * 72)

print(f"Training rows:              {total_rows:,}")
print(f"Training fraud rows:        {fraud_rows:,}")
print(f"Training fraud rate:        {100 * fraud_rows / total_rows:.5f}%")
print(f"Total columns:              {len(profile)}")
print(f"Candidate features:         {len(candidate_features)}")
print(f"Numeric candidates:         {len(numeric)}")
print(f"Categorical candidates:     {len(categorical)}")
print(f"Other candidate features:   {len(other)}")
print(f"All-null columns:           {len(all_null)}")
print(f"Columns with >=80% missing: {len(over_80)}")
print(f"Columns with >=95% missing: {len(over_95)}")

# ------------------------------------------------------------
# 5. Show the 25 most-missing columns
# ------------------------------------------------------------

print("\nSTEP 5: TOP 25 FEATURES BY MISSINGNESS")
print("-" * 72)

for item in sorted(
    profile,
    key=lambda x: x["missing_rate_pct"],
    reverse=True
)[:25]:
    print(
        f'{item["name"]:<25} '
        f'{item["missing_rate_pct"]:>9.5f}% '
        f'({item["missing_count"]:,} missing) '
        f'[{item["dtype"]}]'
    )

# ------------------------------------------------------------
# 6. Show categorical candidates
# ------------------------------------------------------------

print("\nSTEP 6: CATEGORICAL FEATURE CANDIDATES")
print("-" * 72)

for item in categorical:
    print(f'{item["name"]:<25} {item["dtype"]}')

# ------------------------------------------------------------
# 7. Confirm leakage-sensitive column roles
# ------------------------------------------------------------

print("\nSTEP 7: FEATURE ROLE VALIDATION")
print("-" * 72)

required_roles = {
    "TransactionID": "identifier_excluded",
    "TransactionDT": "raw_timestamp_derive_features",
    "isFraud": "target",
}

role_map = {item["name"]: item["role"] for item in profile}

for name, expected_role in required_roles.items():
    actual_role = role_map.get(name)

    if actual_role != expected_role:
        raise AssertionError(
            f"{name}: expected {expected_role}, got {actual_role}"
        )

    print(f"{name:<20} {actual_role} — VERIFIED")

if any(item["name"] == "isFraud" for item in candidate_features):
    raise AssertionError("Target leakage: isFraud in candidate features.")

if any(item["name"] == "TransactionID" for item in candidate_features):
    raise AssertionError("Identifier leakage: TransactionID in features.")

if any(item["name"] == "TransactionDT" for item in candidate_features):
    raise AssertionError("Raw timestamp incorrectly included as a feature.")

# ------------------------------------------------------------
# 8. Save profile report
# ------------------------------------------------------------

report = {
    "dataset": "IEEE-CIS Fraud Detection",
    "source": str(SOURCE),
    "rows": total_rows,
    "fraud_rows": fraud_rows,
    "fraud_rate_pct": round(100 * fraud_rows / total_rows, 5),
    "total_columns": len(profile),
    "candidate_feature_count": len(candidate_features),
    "numeric_candidate_count": len(numeric),
    "categorical_candidate_count": len(categorical),
    "other_candidate_count": len(other),
    "all_null_column_count": len(all_null),
    "columns_at_least_80_pct_missing": len(over_80),
    "columns_at_least_95_pct_missing": len(over_95),
    "all_null_columns": [item["name"] for item in all_null],
    "features_at_least_80_pct_missing": [
        item["name"] for item in over_80
    ],
    "features_at_least_95_pct_missing": [
        item["name"] for item in over_95
    ],
    "categorical_candidates": categorical,
    "numeric_candidates": numeric,
    "feature_metadata": profile,
    "leakage_controls": {
        "TransactionID": "excluded_identifier",
        "TransactionDT": "derive_temporal_features_before_modeling",
        "isFraud": "target_only",
    },
    "validation": {
        "training_row_count_verified": True,
        "fraud_count_verified": True,
        "target_exclusion_verified": True,
        "identifier_exclusion_verified": True,
        "raw_timestamp_exclusion_verified": True,
    },
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(report, indent=2))

print("\nProfile saved:", OUTPUT)
print("\nFEATURE PROFILING COMPLETE")
print("ALL FEATURE ROLE CHECKS PASSED")
print("=" * 72)

con.close()
