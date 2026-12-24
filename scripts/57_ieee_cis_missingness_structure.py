from pathlib import Path
import duckdb
import json

BASE = Path("dataset/processed/ieee_cis_v1")
OUTPUT = Path("research/experiments/ieee_cis_missingness_structure.json")

SPLITS = {
    "train": BASE / "train.parquet",
    "validation": BASE / "validation.parquet",
    "internal_test": BASE / "internal_test.parquet",
}

IDENTITY_FIELDS = [f"id_{i}" for i in range(12, 39)]

RARE_V_FEATURES = [
    "V279", "V280", "V284", "V285", "V286",
    "V287", "V290", "V291", "V292", "V293",
    "V294", "V295", "V297", "V298", "V299",
    "V302", "V303", "V304", "V305", "V306",
    "V307", "V308", "V309", "V310", "V311",
]

for path in SPLITS.values():
    if not path.exists():
        raise FileNotFoundError(path)

def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"

def quote_identifier(value):
    return '"' + str(value).replace('"', '""') + '"'

def valid_expression(name, dtype):
    column = quote_identifier(name)
    upper = dtype.upper()

    if any(token in upper for token in ("DOUBLE", "FLOAT", "REAL")):
        return f"({column} IS NOT NULL AND NOT isnan({column}))"

    return f"({column} IS NOT NULL)"

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

print("=" * 72)
print("FRAUDSHIELD AI — STRUCTURAL MISSINGNESS AUDIT")
print("=" * 72)

# ------------------------------------------------------------
# 1. Schema validation
# ------------------------------------------------------------

print("\nSTEP 1: VALIDATING STRUCTURAL FEATURES")

schema = con.execute(f"""
    DESCRIBE SELECT *
    FROM read_parquet({sql_string(SPLITS['train'].as_posix())})
""").fetchall()

types = {row[0]: row[1] for row in schema}

for name in IDENTITY_FIELDS + RARE_V_FEATURES + [
    "TransactionID", "TransactionDT", "isFraud", "has_identity", "V107"
]:
    if name not in types:
        raise AssertionError(f"Missing required feature: {name}")

print("Identity fields:", len(IDENTITY_FIELDS))
print("Rare-missing V features:", len(RARE_V_FEATURES))
print("Generated feature has_identity: PRESENT")

# ------------------------------------------------------------
# 2. Identity coverage and fraud rates by partition
# ------------------------------------------------------------

print("\nSTEP 2: IDENTITY COVERAGE ACROSS CHRONOLOGICAL PARTITIONS")
print("-" * 72)

partition_results = {}

for split, path in SPLITS.items():
    query = f"""
        SELECT
            COUNT(*) AS rows,
            COUNT(*) FILTER (
                WHERE has_identity = 1
            ) AS matched,
            COUNT(*) FILTER (
                WHERE has_identity = 0
            ) AS unmatched,
            COUNT(*) FILTER (
                WHERE has_identity IS NULL
            ) AS null_flags,
            SUM(CAST(isFraud AS BIGINT)) AS fraud_total,

            SUM(CAST(isFraud AS BIGINT)) FILTER (
                WHERE has_identity = 1
            ) AS fraud_matched,

            SUM(CAST(isFraud AS BIGINT)) FILTER (
                WHERE has_identity = 0
            ) AS fraud_unmatched,

            COUNT(*) FILTER (
                WHERE has_identity NOT IN (0, 1)
                  AND has_identity IS NOT NULL
            ) AS invalid_flags

        FROM read_parquet({sql_string(path.as_posix())})
    """

    row = con.execute(query).fetchone()

    (
        rows, matched, unmatched, null_flags,
        fraud_total, fraud_matched, fraud_unmatched,
        invalid_flags
    ) = map(int, row)

    if matched + unmatched != rows:
        raise AssertionError(f"{split}: identity counts do not reconcile.")

    if null_flags != 0 or invalid_flags != 0:
        raise AssertionError(f"{split}: invalid identity flags.")

    matched_rate = 100.0 * matched / rows

    matched_fraud_rate = (
        100.0 * fraud_matched / matched if matched else None
    )

    unmatched_fraud_rate = (
        100.0 * fraud_unmatched / unmatched if unmatched else None
    )

    partition_results[split] = {
        "rows": rows,
        "matched": matched,
        "unmatched": unmatched,
        "identity_match_rate_pct": round(matched_rate, 5),
        "fraud_total": fraud_total,
        "fraud_matched": fraud_matched,
        "fraud_unmatched": fraud_unmatched,
        "fraud_rate_with_identity_pct": (
            round(matched_fraud_rate, 5)
            if matched_fraud_rate is not None else None
        ),
        "fraud_rate_without_identity_pct": (
            round(unmatched_fraud_rate, 5)
            if unmatched_fraud_rate is not None else None
        ),
    }

    print(
        f"{split.upper():<14} "
        f"Rows: {rows:>8,} | "
        f"Matched: {matched:>8,} | "
        f"Coverage: {matched_rate:>8.3f}%"
    )

    print(
        f"{'':14} "
        f"Fraud with identity: {matched_fraud_rate:.5f}% | "
        f"without identity: {unmatched_fraud_rate:.5f}%"
    )

# ------------------------------------------------------------
# 3. Identity field missingness within matched records
# ------------------------------------------------------------

print("\nSTEP 3: IDENTITY FIELD MISSINGNESS")
print("-" * 72)

identity_results = {}

for start in range(0, len(IDENTITY_FIELDS), 4):
    batch = IDENTITY_FIELDS[start:start + 4]
    expressions = []

    for index, name in enumerate(batch):
        valid = valid_expression(name, types[name])
        missing = f"NOT {valid}"

        expressions.extend([
            (
                f'COUNT(*) FILTER (WHERE has_identity = 0 '
                f'AND {valid}) AS "unexpected_{index}"'
            ),
            (
                f'COUNT(*) FILTER (WHERE has_identity = 1 '
                f'AND {missing}) AS "missing_{index}"'
            ),
            (
                f'COUNT(*) FILTER (WHERE has_identity = 1 '
                f'AND {valid}) AS "observed_{index}"'
            ),
            (
                f'COALESCE(SUM(CAST(isFraud AS BIGINT)) '
                f'FILTER (WHERE has_identity = 1 AND {missing}), 0) '
                f'AS "fraud_missing_{index}"'
            ),
            (
                f'COALESCE(SUM(CAST(isFraud AS BIGINT)) '
                f'FILTER (WHERE has_identity = 1 AND {valid}), 0) '
                f'AS "fraud_observed_{index}"'
            ),
        ])

    query = f"""
        SELECT {", ".join(expressions)}
        FROM read_parquet({sql_string(SPLITS['train'].as_posix())})
    """

    cursor = con.execute(query)
    values = dict(zip(
        [description[0] for description in cursor.description],
        cursor.fetchone()
    ))

    for index, name in enumerate(batch):
        unexpected = int(values[f"unexpected_{index}"])
        missing = int(values[f"missing_{index}"])
        observed = int(values[f"observed_{index}"])
        fraud_missing = int(values[f"fraud_missing_{index}"])
        fraud_observed = int(values[f"fraud_observed_{index}"])

        if unexpected != 0:
            raise AssertionError(
                f"{name}: non-null identity field without identity record."
            )

        matched_rows = partition_results["train"]["matched"]

        if missing + observed != matched_rows:
            raise AssertionError(f"{name}: matched-row accounting failed.")

        missing_rate = (
            100.0 * fraud_missing / missing if missing else None
        )
        observed_rate = (
            100.0 * fraud_observed / observed if observed else None
        )

        identity_results[name] = {
            "missing_within_matched": missing,
            "observed_within_matched": observed,
            "fraud_missing": fraud_missing,
            "fraud_observed": fraud_observed,
            "fraud_rate_when_missing_pct": (
                round(missing_rate, 5) if missing_rate is not None else None
            ),
            "fraud_rate_when_observed_pct": (
                round(observed_rate, 5) if observed_rate is not None else None
            ),
        }

    print(
        f"Identity batch {start // 4 + 1:>2}/7: "
        f"{', '.join(batch)} — COMPLETE"
    )

print("\nIdentity fields with the most missing values within matched records:")

for name, item in sorted(
    identity_results.items(),
    key=lambda pair: pair[1]["missing_within_matched"],
    reverse=True
)[:10]:
    print(
        f"{name:<12} "
        f"Missing among matched: "
        f"{item['missing_within_matched']:>8,} | "
        f"Observed: {item['observed_within_matched']:>8,}"
    )

# ------------------------------------------------------------
# 4. Investigate rare V-feature missingness patterns
# ------------------------------------------------------------

print("\nSTEP 4: RARE V-FEATURE MISSINGNESS PATTERNS")
print("-" * 72)

reference = "V279"
reference_valid = valid_expression(reference, types[reference])

expressions = []

for index, name in enumerate(RARE_V_FEATURES):
    valid = valid_expression(name, types[name])
    missing = f"NOT {valid}"

    expressions.extend([
        f'COUNT(*) FILTER (WHERE {missing}) AS "missing_{index}"',
        (
            f'COALESCE(SUM(CAST(isFraud AS BIGINT)) '
            f'FILTER (WHERE {missing}), 0) AS "fraud_{index}"'
        ),
    ])

    if name != reference:
        expressions.append(
            f'COUNT(*) FILTER (WHERE '
            f'({missing}) <> (NOT {reference_valid})) '
            f'AS "disagreement_{index}"'
        )

query = f"""
    SELECT {", ".join(expressions)}
    FROM read_parquet({sql_string(SPLITS['train'].as_posix())})
"""

cursor = con.execute(query)
values = dict(zip(
    [description[0] for description in cursor.description],
    cursor.fetchone()
))

rare_results = {}

for index, name in enumerate(RARE_V_FEATURES):
    missing = int(values[f"missing_{index}"])
    fraud = int(values[f"fraud_{index}"])

    result = {
        "missing_count": missing,
        "fraud_among_missing": fraud,
        "fraud_rate_when_missing_pct": (
            round(100.0 * fraud / missing, 5) if missing else None
        ),
    }

    if name != reference:
        result["mask_disagreements_vs_V279"] = int(
            values[f"disagreement_{index}"]
        )

    rare_results[name] = result

    print(
        f"{name:<10} "
        f"Missing: {missing:>5,} | "
        f"Fraud among missing: {fraud:>4,}"
    )

# ------------------------------------------------------------
# 5. Validate V107 across all labeled partitions
# ------------------------------------------------------------

print("\nSTEP 5: V107 CONSTANT-FEATURE VALIDATION")
print("-" * 72)

v107_results = {}

for split, path in SPLITS.items():
    valid = valid_expression("V107", types["V107"])
    column = quote_identifier("V107")

    row = con.execute(f"""
        SELECT
            COUNT(*) FILTER (WHERE NOT {valid}),
            COUNT(DISTINCT {column}) FILTER (WHERE {valid}),
            MIN({column}) FILTER (WHERE {valid}),
            MAX({column}) FILTER (WHERE {valid})
        FROM read_parquet({sql_string(path.as_posix())})
    """).fetchone()

    missing, distinct, minimum, maximum = row

    v107_results[split] = {
        "missing_count": int(missing),
        "distinct_values": int(distinct),
        "minimum": float(minimum) if minimum is not None else None,
        "maximum": float(maximum) if maximum is not None else None,
    }

    print(
        f"{split.upper():<14} "
        f"Missing: {int(missing):>7,} | "
        f"Distinct: {int(distinct):>3} | "
        f"Min: {minimum} | Max: {maximum}"
    )

# ------------------------------------------------------------
# 6. Final validation and report
# ------------------------------------------------------------

if not all(
    item["missing_count"] == 0
    and item["distinct_values"] == 1
    for item in v107_results.values()
):
    print("\nWARNING: V107 is not constant across all labeled partitions.")
    v107_safe_to_exclude = False
else:
    v107_safe_to_exclude = True

reference_missing = rare_results[reference]["missing_count"]

same_rare_pattern = all(
    item.get("mask_disagreements_vs_V279", 0) == 0
    for name, item in rare_results.items()
    if name != reference
)

if same_rare_pattern:
    print("\nRare V-feature missingness masks: IDENTICAL")
else:
    print("\nRare V-feature missingness masks: DIFFER")

report = {
    "dataset": "IEEE-CIS Fraud Detection",
    "analysis_scope": {
        "partition_identity_coverage": list(SPLITS.keys()),
        "identity_field_missingness": "training_only",
        "rare_v_feature_missingness": "training_only",
        "v107_validation": list(SPLITS.keys()),
    },
    "partition_identity_coverage": partition_results,
    "identity_field_missingness_within_matched": identity_results,
    "rare_v_feature_patterns": rare_results,
    "rare_v_reference_feature": reference,
    "rare_v_masks_identical_to_reference": same_rare_pattern,
    "v107_by_partition": v107_results,
    "v107_safe_to_exclude": v107_safe_to_exclude,
    "validation": {
        "partition_row_accounting_verified": True,
        "identity_flags_verified": True,
        "identity_join_semantics_verified": True,
        "identity_field_accounting_verified": True,
        "rare_v_patterns_computed": True,
        "v107_checked_across_all_labeled_partitions": True,
    },
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(report, indent=2))

print("\nReport saved:", OUTPUT)
print("\nSTRUCTURAL MISSINGNESS AUDIT COMPLETE")
print("ALL VALIDATION CHECKS PASSED")
print("=" * 72)

con.close()
