from pathlib import Path
import duckdb
import json

SOURCE = Path("dataset/processed/ieee_cis_v1/train.parquet")
PROFILE = Path("research/experiments/ieee_cis_feature_profile.json")
OUTPUT = Path("research/experiments/ieee_cis_cardinality_audit.json")

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

if not PROFILE.exists():
    raise FileNotFoundError(PROFILE)

profile = json.loads(PROFILE.read_text())
metadata = profile["feature_metadata"]

def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"

def quote_identifier(value):
    return '"' + str(value).replace('"', '""') + '"'

def is_numeric(dtype):
    dtype = dtype.upper()
    return any(token in dtype for token in (
        "INT", "DOUBLE", "FLOAT", "DECIMAL", "HUGEINT"
    ))

def is_float(dtype):
    dtype = dtype.upper()
    return any(token in dtype for token in (
        "DOUBLE", "FLOAT", "REAL"
    ))

def chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]

EXCLUDED = {
    "TransactionID",
    "TransactionDT",
    "isFraud",
}

# Numeric fields that represent category codes.
SEMANTIC_CATEGORICAL = {
    "card1", "card2", "card3", "card5",
    "addr1", "addr2",
}

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

print("=" * 72)
print("FRAUDSHIELD AI — MEMORY-EFFICIENT CARDINALITY AUDIT")
print("=" * 72)

# ------------------------------------------------------------
# 1. Validate source schema
# ------------------------------------------------------------

print("\nSTEP 1: VALIDATING FEATURE SCHEMA")

schema = con.execute(f"""
    DESCRIBE SELECT *
    FROM read_parquet({sql_string(SOURCE.as_posix())})
""").fetchall()

schema_map = {
    row[0]: row[1]
    for row in schema
}

features = [
    item for item in metadata
    if item["name"] not in EXCLUDED
]

if set(item["name"] for item in features) != (
    set(schema_map) - EXCLUDED
):
    raise AssertionError("Profile and Parquet schemas differ.")

if len(features) != profile["candidate_feature_count"]:
    raise AssertionError("Candidate feature count mismatch.")

print("Training rows:", f'{profile["rows"]:,}')
print("Candidate features:", len(features))

# ------------------------------------------------------------
# 2. Assign categorical and numerical groups
# ------------------------------------------------------------

print("\nSTEP 2: CLASSIFYING FEATURE TYPES")

categorical_names = {
    item["name"]
    for item in features
    if item["kind"] == "categorical_candidate"
}

categorical_names.update(
    SEMANTIC_CATEGORICAL
)

feature_names = {item["name"] for item in features}

if not SEMANTIC_CATEGORICAL.issubset(feature_names):
    raise AssertionError("Expected semantic categorical fields missing.")

categorical_features = [
    item for item in features
    if item["name"] in categorical_names
]

numeric_features = [
    item for item in features
    if item["name"] not in categorical_names
    and is_numeric(schema_map[item["name"]])
]

other_features = [
    item for item in features
    if item["name"] not in categorical_names
    and not is_numeric(schema_map[item["name"]])
]

print("Categorical candidates:", len(categorical_features))
print("Numeric non-categorical:", len(numeric_features))
print("Other features:", len(other_features))

if other_features:
    raise AssertionError(
        "Unexpected non-numeric features require manual inspection."
    )

# ------------------------------------------------------------
# 3. Process small batches
# ------------------------------------------------------------

print("\nSTEP 3: CALCULATING CARDINALITY IN SMALL BATCHES")

total_rows_expected = profile["rows"]
records_by_name = {}

def run_batch(batch, mode, batch_number, total_batches):
    expressions = ["COUNT(*) AS total_rows"]
    keys = {}

    for index, item in enumerate(batch):
        name = item["name"]
        dtype = schema_map[name]
        column = quote_identifier(name)

        if is_float(dtype):
            valid = (
                f"({column} IS NOT NULL AND NOT isnan({column}))"
            )
        else:
            valid = f"({column} IS NOT NULL)"

        missing_key = f"missing_{index}"
        distinct_key = f"distinct_{index}"

        expressions.append(
            f'COUNT(*) FILTER (WHERE NOT {valid}) AS "{missing_key}"'
        )

        if mode == "categorical":
            distinct_sql = (
                f"COUNT(DISTINCT {column}) FILTER (WHERE {valid})"
            )
            method = "exact"

        else:
            distinct_sql = (
                f"approx_count_distinct({column}) "
                f"FILTER (WHERE {valid})"
            )
            method = "approximate"

        expressions.append(
            f'({distinct_sql}) AS "{distinct_key}"'
        )

        keys[name] = {
            "missing": missing_key,
            "distinct": distinct_key,
            "method": method,
        }

        if mode == "numeric":
            expressions.extend([
                f'MIN({column}) FILTER (WHERE {valid}) AS "min_{index}"',
                f'MAX({column}) FILTER (WHERE {valid}) AS "max_{index}"',
                (
                    f'COUNT(*) FILTER '
                    f'(WHERE {valid} AND {column} = 0) AS "zero_{index}"'
                ),
                (
                    f'COUNT(*) FILTER '
                    f'(WHERE {valid} AND {column} < 0) AS "negative_{index}"'
                ),
            ])

            keys[name].update({
                "min": f"min_{index}",
                "max": f"max_{index}",
                "zero": f"zero_{index}",
                "negative": f"negative_{index}",
            })

    query = f"""
        SELECT
            {", ".join(expressions)}
        FROM read_parquet({sql_string(SOURCE.as_posix())})
    """

    cursor = con.execute(query)
    row = cursor.fetchone()

    values = dict(zip(
        [description[0] for description in cursor.description],
        row
    ))

    if int(values["total_rows"]) != total_rows_expected:
        raise AssertionError("Unexpected training row count.")

    for item in batch:
        name = item["name"]
        metric = keys[name]

        missing = int(values[metric["missing"]] or 0)
        distinct = int(values[metric["distinct"]] or 0)
        observed = total_rows_expected - missing

        if observed == 0:
            cardinality_class = "all_missing"
        elif distinct == 1:
            cardinality_class = "constant"
        elif distinct <= 2:
            cardinality_class = "binary_or_two_level"
        elif distinct <= 20:
            cardinality_class = "low_cardinality"
        elif distinct <= 100:
            cardinality_class = "moderate_cardinality"
        elif distinct <= 1000:
            cardinality_class = "high_cardinality"
        else:
            cardinality_class = "very_high_cardinality"

        record = {
            "name": name,
            "dtype": schema_map[name],
            "semantic_categorical": name in SEMANTIC_CATEGORICAL,
            "categorical_candidate": mode == "categorical",
            "cardinality_method": metric["method"],
            "distinct_values": distinct,
            "cardinality_class": cardinality_class,
            "missing_count": missing,
            "missing_rate_pct": round(
                100.0 * missing / total_rows_expected, 5
            ),
            "observed_count": observed,
        }

        if mode == "numeric":
            minimum = values[metric["min"]]
            maximum = values[metric["max"]]

            record.update({
                "minimum": (
                    float(minimum) if minimum is not None else None
                ),
                "maximum": (
                    float(maximum) if maximum is not None else None
                ),
                "zero_count": int(values[metric["zero"]] or 0),
                "negative_count": int(values[metric["negative"]] or 0),
            })

        records_by_name[name] = record

    print(
        f"  {mode.upper():<11} "
        f"Batch {batch_number:>2}/{total_batches:<2} "
        f"Features: {len(batch):>2} — COMPLETE"
    )

# Exact distinct counts: only two categorical fields per batch.
categorical_batches = list(chunks(categorical_features, 2))

# Approximate distinct counts: eight numeric fields per batch.
numeric_batches = list(chunks(numeric_features, 8))

total_batches = len(categorical_batches) + len(numeric_batches)
batch_number = 0

for batch in categorical_batches:
    batch_number += 1
    run_batch(
        batch,
        "categorical",
        batch_number,
        total_batches
    )

for batch in numeric_batches:
    batch_number += 1
    run_batch(
        batch,
        "numeric",
        batch_number,
        total_batches
    )

# ------------------------------------------------------------
# 4. Verify completed profile
# ------------------------------------------------------------

print("\nSTEP 4: VALIDATING CARDINALITY RESULTS")

if len(records_by_name) != len(features):
    missing = sorted(
        feature["name"]
        for feature in features
        if feature["name"] not in records_by_name
    )
    raise AssertionError(f"Unprocessed features: {missing}")

records = [
    records_by_name[item["name"]]
    for item in features
]

constants = [
    item for item in records
    if item["cardinality_class"] == "constant"
]

binary = [
    item for item in records
    if item["cardinality_class"] == "binary_or_two_level"
]

low = [
    item for item in records
    if item["cardinality_class"] == "low_cardinality"
]

high = [
    item for item in records
    if item["cardinality_class"] in (
        "high_cardinality",
        "very_high_cardinality"
    )
]

very_high = [
    item for item in records
    if item["cardinality_class"] == "very_high_cardinality"
]

categorical = [
    item for item in records
    if item["categorical_candidate"]
]

numeric = [
    item for item in records
    if not item["categorical_candidate"]
]

if any(
    item["name"] in EXCLUDED
    for item in records
):
    raise AssertionError("Excluded column found in feature records.")

print("Processed features:", len(records))
print("Categorical features:", len(categorical))
print("Numeric features:", len(numeric))
print("Constant features:", len(constants))
print("Binary/two-level features:", len(binary))
print("Low-cardinality features:", len(low))
print("High-cardinality features:", len(high))
print("Very-high-cardinality features:", len(very_high))

# ------------------------------------------------------------
# 5. Display categorical cardinality
# ------------------------------------------------------------

print("\nSTEP 5: CATEGORICAL FEATURE CARDINALITY")
print("-" * 72)

for item in sorted(
    categorical,
    key=lambda x: x["distinct_values"],
    reverse=True
):
    print(
        f'{item["name"]:<24} '
        f'Unique: {item["distinct_values"]:>8,} | '
        f'Missing: {item["missing_rate_pct"]:>9.5f}%'
    )

print("\nSTEP 6: CONSTANT FEATURES")
print("-" * 72)

if constants:
    for item in constants:
        print(item["name"], item["distinct_values"])
else:
    print("No constant features detected.")

print("\nSTEP 7: VERY-HIGH-CARDINALITY FEATURES")
print("-" * 72)

for item in sorted(
    very_high,
    key=lambda x: x["distinct_values"],
    reverse=True
)[:25]:
    print(
        f'{item["name"]:<24} '
        f'{item["distinct_values"]:>9,} '
        f'[{item["cardinality_method"]}]'
    )

# ------------------------------------------------------------
# 8. Save report
# ------------------------------------------------------------

report = {
    "dataset": "IEEE-CIS Fraud Detection",
    "source": str(SOURCE),
    "rows": total_rows_expected,
    "candidate_feature_count": len(records),
    "categorical_candidate_count": len(categorical),
    "numeric_non_categorical_count": len(numeric),
    "constant_feature_count": len(constants),
    "binary_or_two_level_count": len(binary),
    "low_cardinality_count": len(low),
    "high_cardinality_count": len(high),
    "very_high_cardinality_count": len(very_high),
    "categorical_features": [
        item["name"] for item in categorical
    ],
    "constant_features": [
        item["name"] for item in constants
    ],
    "features": records,
    "cardinality_methods": {
        "categorical_candidates": "exact COUNT DISTINCT",
        "numeric_features": "DuckDB approximate_count_distinct",
        "categorical_batch_size": 2,
        "numeric_batch_size": 8,
    },
    "excluded_from_model_profile": sorted(EXCLUDED),
    "validation": {
        "row_count_verified": True,
        "feature_schema_verified": True,
        "all_features_processed": True,
        "target_exclusion_verified": True,
        "identifier_exclusion_verified": True,
        "timestamp_exclusion_verified": True,
        "batch_processing_completed": True,
    },
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(report, indent=2))

print("\nReport saved:", OUTPUT)
print("\nMEMORY-EFFICIENT CARDINALITY AUDIT COMPLETE")
print("ALL VALIDATION CHECKS PASSED")
print("=" * 72)

con.close()
