from pathlib import Path
import duckdb
import json

SOURCE = Path("dataset/processed/ieee_cis_v1/train.parquet")
REPORT = Path("research/experiments/ieee_cis_cardinality_audit.json")

if not SOURCE.exists() or not REPORT.exists():
    raise FileNotFoundError("Required Parquet or cardinality report missing.")

data = json.loads(REPORT.read_text())
records = data["features"]
by_name = {item["name"]: item for item in records}

official_categorical = (
    {"ProductCD", "P_emaildomain", "R_emaildomain",
     "DeviceType", "DeviceInfo"}
    | {f"card{i}" for i in range(1, 7)}
    | {"addr1", "addr2"}
    | {f"M{i}" for i in range(1, 10)}
    | {f"id_{i}" for i in range(12, 39)}
)

missing = official_categorical - set(by_name)

if missing:
    raise AssertionError(f"Missing expected features: {sorted(missing)}")

def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"

def quote_identifier(value):
    return '"' + str(value).replace('"', '""') + '"'

def cardinality_class(distinct):
    if distinct == 0:
        return "all_missing"
    if distinct == 1:
        return "constant"
    if distinct <= 2:
        return "binary_or_two_level"
    if distinct <= 20:
        return "low_cardinality"
    if distinct <= 100:
        return "moderate_cardinality"
    if distinct <= 1000:
        return "high_cardinality"
    return "very_high_cardinality"

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

schema = con.execute(f"""
    DESCRIBE SELECT *
    FROM read_parquet({sql_string(SOURCE.as_posix())})
""").fetchall()

types = {row[0]: row[1] for row in schema}

identity_names = [f"id_{i}" for i in range(12, 39)]

print("=" * 72)
print("FRAUDSHIELD AI — IDENTITY CATEGORY CORRECTION")
print("=" * 72)
print("Identity fields requiring exact audit:", len(identity_names))

for start in range(0, len(identity_names), 2):
    batch = identity_names[start:start + 2]
    expressions = []

    for index, name in enumerate(batch):
        column = quote_identifier(name)
        dtype = types[name].upper()

        if any(token in dtype for token in (
            "DOUBLE", "FLOAT", "REAL"
        )):
            valid = (
                f"({column} IS NOT NULL AND NOT isnan({column}))"
            )
        else:
            valid = f"({column} IS NOT NULL)"

        expressions.append(
            f"COUNT(DISTINCT {column}) "
            f"FILTER (WHERE {valid}) AS c{index}"
        )

    query = f"""
        SELECT {", ".join(expressions)}
        FROM read_parquet({sql_string(SOURCE.as_posix())})
    """

    values = con.execute(query).fetchone()

    for index, name in enumerate(batch):
        record = by_name[name]
        distinct = int(values[index] or 0)

        record["distinct_values"] = distinct
        record["cardinality_class"] = cardinality_class(distinct)
        record["cardinality_method"] = "exact"
        record["categorical_candidate"] = True
        record["semantic_categorical"] = True

    print(
        f"Exact identity batch "
        f"{start // 2 + 1:>2}/14: "
        f"{', '.join(batch)} — COMPLETE"
    )

# Apply the official semantic classification to all listed categories.
for name in official_categorical:
    by_name[name]["categorical_candidate"] = True
    by_name[name]["semantic_categorical"] = True

categorical = [
    item for item in records
    if item["categorical_candidate"]
]

numeric = [
    item for item in records
    if not item["categorical_candidate"]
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
        "high_cardinality", "very_high_cardinality"
    )
]

very_high = [
    item for item in records
    if item["cardinality_class"] == "very_high_cardinality"
]

if len(categorical) != 49:
    raise AssertionError(
        f"Expected 49 categorical features, got {len(categorical)}"
    )

if len(numeric) != 383:
    raise AssertionError(
        f"Expected 383 numeric features, got {len(numeric)}"
    )

if len(records) != 432:
    raise AssertionError("Feature count changed unexpectedly.")

data.update({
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
    "semantic_categorical_definition": (
        "Official Kaggle IEEE-CIS dataset feature description"
    ),
    "features": records,
    "validation": {
        **data.get("validation", {}),
        "official_categorical_definition_applied": True,
        "all_27_identity_fields_categorical": True,
        "identity_cardinality_exact": True,
        "feature_count_preserved": True,
    },
})

REPORT.write_text(json.dumps(data, indent=2))

print("\nCORRECTED FEATURE CLASSIFICATION")
print("-" * 72)
print("Total features:             ", len(records))
print("Categorical features:       ", len(categorical))
print("Numeric features:           ", len(numeric))
print("Identity categorical fields:", len(identity_names))
print("Constant features:          ", len(constants))

print("\nIDENTITY CARDINALITY")
print("-" * 72)

for name in identity_names:
    item = by_name[name]
    print(
        f'{name:<12} '
        f'Unique: {item["distinct_values"]:>8,} | '
        f'Missing: {item["missing_rate_pct"]:>9.5f}%'
    )

print("\nUpdated report:", REPORT)
print("\nALL CLASSIFICATION CHECKS PASSED")
print("=" * 72)

con.close()
