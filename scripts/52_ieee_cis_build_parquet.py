from pathlib import Path
import duckdb
import json
import shutil

ROOT = Path("dataset/external/ieee_cis/extracted")
PROCESSED = Path("dataset/processed")
OUTPUT = PROCESSED / "ieee_cis_v1"
STAGING = PROCESSED / ".ieee_cis_v1_building"

MANIFEST = Path(
    "research/experiments/ieee_cis_split_design.json"
)
REPORT = Path(
    "research/experiments/ieee_cis_parquet_build.json"
)

FILES = {
    "train_tx": ROOT / "train_transaction.csv",
    "train_id": ROOT / "train_identity.csv",
    "test_tx": ROOT / "test_transaction.csv",
    "test_id": ROOT / "test_identity.csv",
    "sample": ROOT / "sample_submission.csv",
}

for path in FILES.values():
    if not path.exists():
        raise FileNotFoundError(path)

if not MANIFEST.exists():
    raise FileNotFoundError(MANIFEST)

if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. Refusing to overwrite."
    )

PROCESSED.mkdir(parents=True, exist_ok=True)

# Only remove the incomplete staging directory created by this script.
if STAGING.exists():
    shutil.rmtree(STAGING)

STAGING.mkdir(parents=True)

def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"

def quote_identifier(value):
    return '"' + str(value).replace('"', '""') + '"'

def schema_of(relation):
    return con.execute(
        f"DESCRIBE SELECT * FROM {relation}"
    ).fetchall()

manifest = json.loads(MANIFEST.read_text())

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='4GB'")
con.execute("SET threads=4")

print("=" * 72)
print("FRAUDSHIELD AI — IEEE-CIS PARQUET DATASET BUILDER")
print("=" * 72)

# ------------------------------------------------------------
# 1. Create source views
# ------------------------------------------------------------

print("\nSTEP 1: LOADING SOURCE CSV VIEWS")

for name in ["train_tx", "test_tx", "train_id", "test_id", "sample"]:
    path = FILES[name].as_posix()

    con.execute(f"""
        CREATE TEMP VIEW {name}_raw AS
        SELECT *
        FROM read_csv_auto({sql_string(path)}, header=true)
    """)

    print(f"Loaded: {name}")

train_tx_schema = schema_of("train_tx_raw")
test_tx_schema = schema_of("test_tx_raw")

train_tx_cols = [row[0] for row in train_tx_schema]
test_tx_cols = [row[0] for row in test_tx_schema]

if "isFraud" not in train_tx_cols:
    raise AssertionError("Training target is missing.")

if "isFraud" in test_tx_cols:
    raise AssertionError("Official test unexpectedly has target.")

if [c for c in train_tx_cols if c != "isFraud"] != test_tx_cols:
    raise AssertionError("Transaction train/test schemas differ.")

con.execute("""
    CREATE TEMP VIEW transactions_train AS
    SELECT * FROM train_tx_raw
""")

con.execute("""
    CREATE TEMP VIEW transactions_test AS
    SELECT * FROM test_tx_raw
""")

# ------------------------------------------------------------
# 2. Normalize identity column names
# ------------------------------------------------------------

print("\nSTEP 2: NORMALIZING IDENTITY SCHEMAS")

def create_identity_view(raw_view, normalized_view):
    columns = [row[0] for row in schema_of(raw_view)]
    normalized = [name.replace("-", "_") for name in columns]

    if len(normalized) != len(set(normalized)):
        raise AssertionError(
            f"Column name collision in {raw_view}"
        )

    projections = []

    for original, new in zip(columns, normalized):
        projections.append(
            f"{quote_identifier(original)} "
            f"AS {quote_identifier(new)}"
        )

    con.execute(f"""
        CREATE TEMP VIEW {normalized_view} AS
        SELECT {", ".join(projections)}
        FROM {raw_view}
    """)

    return normalized

train_id_cols = create_identity_view(
    "train_id_raw", "identity_train"
)

test_id_cols = create_identity_view(
    "test_id_raw", "identity_test"
)

if train_id_cols != test_id_cols:
    raise AssertionError(
        "Normalized train/test identity schemas differ."
    )

if "TransactionID" not in train_id_cols:
    raise AssertionError("Identity join key is missing.")

identity_columns = [
    name for name in train_id_cols
    if name != "TransactionID"
]

print("Identity columns:", len(identity_columns))
print("Normalized train/test identity schemas: MATCH")

# ------------------------------------------------------------
# 3. Reconstruct the verified chronological split
# ------------------------------------------------------------

print("\nSTEP 3: RECONSTRUCTING CHRONOLOGICAL SPLIT")

con.execute("""
    CREATE TEMP TABLE split_map AS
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

        FROM transactions_train
    )
    SELECT
        transaction_id,
        transaction_dt,
        target,
        CASE
            WHEN row_num <= FLOOR(total_rows * 0.70)
                THEN 'train'
            WHEN row_num <= FLOOR(total_rows * 0.85)
                THEN 'validation'
            ELSE 'internal_test'
        END AS split
    FROM ordered
""")

split_count = con.execute("""
    SELECT COUNT(*) FROM split_map
""").fetchone()[0]

unique_ids = con.execute("""
    SELECT COUNT(DISTINCT transaction_id)
    FROM split_map
""").fetchone()[0]

if split_count != manifest["total_rows"]:
    raise AssertionError("Split row count differs from manifest.")

if unique_ids != split_count:
    raise AssertionError("Duplicate transaction IDs found.")

split_summary = con.execute("""
    SELECT
        split,
        COUNT(*) AS rows,
        SUM(target) AS fraud_rows
    FROM split_map
    GROUP BY split
""").fetchall()

for split, rows, fraud in split_summary:
    expected = manifest["splits"][split]

    if int(rows) != expected["rows"]:
        raise AssertionError(f"{split}: row count mismatch.")

    if int(fraud) != expected["fraud_rows"]:
        raise AssertionError(f"{split}: fraud count mismatch.")

    print(
        f"{split.upper():<14} "
        f"Rows: {int(rows):,} | Fraud: {int(fraud):,}"
    )

# ------------------------------------------------------------
# 4. Build joined Parquet datasets
# ------------------------------------------------------------

print("\nSTEP 4: BUILDING LABELED PARQUET DATASETS")

identity_projection = ", ".join(
    f"i.{quote_identifier(column)}"
    for column in identity_columns
)

select_columns = f"""
    t.*,
    CASE
        WHEN i.TransactionID IS NULL THEN 0
        ELSE 1
    END AS has_identity,
    {identity_projection}
"""

parquet_paths = {}

for split in ["train", "validation", "internal_test"]:
    destination = STAGING / f"{split}.parquet"

    query = f"""
        COPY (
            SELECT {select_columns}
            FROM transactions_train t
            INNER JOIN split_map s
                ON CAST(t.TransactionID AS BIGINT)
                   = s.transaction_id
            LEFT JOIN identity_train i
                ON CAST(t.TransactionID AS BIGINT)
                   = CAST(i.TransactionID AS BIGINT)
            WHERE s.split = {sql_string(split)}
        )
        TO {sql_string(destination.as_posix())}
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """

    con.execute(query)

    parquet_paths[split] = destination
    print(f"Created: {destination}")

# ------------------------------------------------------------
# 5. Build the separate official competition test dataset
# ------------------------------------------------------------

print("\nSTEP 5: BUILDING OFFICIAL UNLABELED TEST DATASET")

official_path = STAGING / "official_test.parquet"

official_query = f"""
    COPY (
        SELECT {select_columns}
        FROM transactions_test t
        LEFT JOIN identity_test i
            ON CAST(t.TransactionID AS BIGINT)
               = CAST(i.TransactionID AS BIGINT)
    )
    TO {sql_string(official_path.as_posix())}
    (FORMAT PARQUET, COMPRESSION ZSTD)
"""

con.execute(official_query)

parquet_paths["official_test"] = official_path

print("Created:", official_path)

# ------------------------------------------------------------
# 6. Validate Parquet outputs
# ------------------------------------------------------------

print("\nSTEP 6: VALIDATING PARQUET DATASETS")

output_stats = {}

for split in ["train", "validation", "internal_test"]:
    path = parquet_paths[split].as_posix()

    stats = con.execute(f"""
        SELECT
            COUNT(*) AS rows,
            SUM(CAST(isFraud AS BIGINT)) AS fraud_rows,
            SUM(CAST(has_identity AS BIGINT)) AS identity_matches,
            COUNT(DISTINCT TransactionID) AS unique_ids,
            COUNT(*) FILTER (
                WHERE isFraud IS NULL
            ) AS null_labels
        FROM read_parquet({sql_string(path)})
    """).fetchone()

    rows, fraud, matches, unique, null_labels = map(int, stats)

    expected = manifest["splits"][split]

    if rows != expected["rows"]:
        raise AssertionError(f"{split}: Parquet row count mismatch.")

    if fraud != expected["fraud_rows"]:
        raise AssertionError(f"{split}: Parquet fraud count mismatch.")

    if unique != rows:
        raise AssertionError(f"{split}: duplicate IDs after join.")

    if null_labels != 0:
        raise AssertionError(f"{split}: null target labels found.")

    output_stats[split] = {
        "rows": rows,
        "fraud_rows": fraud,
        "legitimate_rows": rows - fraud,
        "identity_matches": matches,
        "unique_transaction_ids": unique,
    }

    print(
        f"{split.upper():<14} "
        f"Rows: {rows:,} | "
        f"Fraud: {fraud:,} | "
        f"Identity matches: {matches:,}"
    )

# ------------------------------------------------------------
# 7. Validate official test and sample submission alignment
# ------------------------------------------------------------

official_stats = con.execute(f"""
    SELECT
        COUNT(*),
        COUNT(DISTINCT TransactionID),
        SUM(CAST(has_identity AS BIGINT))
    FROM read_parquet({sql_string(official_path.as_posix())})
""").fetchone()

official_rows, official_unique, official_matches = map(
    int, official_stats
)

sample_rows = con.execute("""
    SELECT COUNT(*) FROM sample_raw
""").fetchone()[0]

sample_unique = con.execute("""
    SELECT COUNT(DISTINCT TransactionID)
    FROM sample_raw
""").fetchone()[0]

missing_from_sample = con.execute("""
    SELECT COUNT(*)
    FROM transactions_test t
    ANTI JOIN sample_raw s
        ON CAST(t.TransactionID AS BIGINT)
           = CAST(s.TransactionID AS BIGINT)
""").fetchone()[0]

missing_from_test = con.execute("""
    SELECT COUNT(*)
    FROM sample_raw s
    ANTI JOIN transactions_test t
        ON CAST(s.TransactionID AS BIGINT)
           = CAST(t.TransactionID AS BIGINT)
""").fetchone()[0]

if official_rows != sample_rows:
    raise AssertionError("Official test/sample row count mismatch.")

if official_unique != official_rows or sample_unique != sample_rows:
    raise AssertionError("Duplicate IDs in official test or sample.")

if missing_from_sample != 0 or missing_from_test != 0:
    raise AssertionError("Official test IDs do not match sample submission.")

official_columns = [
    row[0] for row in schema_of(
        f"read_parquet({sql_string(official_path.as_posix())})"
    )
]

if "isFraud" in official_columns:
    raise AssertionError("Official test contains a target column.")

print(
    f"\nOfficial test rows: {official_rows:,} | "
    f"Identity matches: {official_matches:,}"
)
print("Sample submission ID alignment: VERIFIED")
print("Official test target leakage check: PASSED")

# ------------------------------------------------------------
# 8. Validate schema consistency
# ------------------------------------------------------------

print("\nSTEP 8: VALIDATING PARQUET SCHEMAS")

def parquet_schema(path):
    relation = f"read_parquet({sql_string(path.as_posix())})"
    return [(r[0], r[1]) for r in schema_of(relation)]

train_schema = parquet_schema(parquet_paths["train"])

for split in ["validation", "internal_test"]:
    if parquet_schema(parquet_paths[split]) != train_schema:
        raise AssertionError(
            f"{split} schema differs from training schema."
        )

official_schema = parquet_schema(official_path)

expected_official_schema = [
    column for column in train_schema
    if column[0] != "isFraud"
]

if official_schema != expected_official_schema:
    raise AssertionError(
        "Official test feature schema or data types differ."
    )

print("Training/validation/internal-test schemas: IDENTICAL")
print("Official test feature schema: ALIGNED")
print("Labeled columns:", len(train_schema))
print("Official test columns:", len(official_schema))

# ------------------------------------------------------------
# 9. Write build report and finalize output directory
# ------------------------------------------------------------

report = {
    "dataset": "IEEE-CIS Fraud Detection",
    "split_manifest": str(MANIFEST),
    "output_directory": str(OUTPUT),
    "format": "Parquet",
    "compression": "ZSTD",
    "join_strategy": "LEFT JOIN on TransactionID",
    "identity_column_normalization": "hyphen_to_underscore",
    "split_strategy": "chronological_70_15_15",
    "labeled_datasets": output_stats,
    "official_test": {
        "rows": official_rows,
        "identity_matches": official_matches,
        "unique_transaction_ids": official_unique,
        "sample_submission_rows": int(sample_rows),
        "sample_submission_ids_aligned": True,
        "target_column_present": False,
    },
    "schema": {
        "labeled_columns": len(train_schema),
        "official_test_columns": len(official_schema),
        "labeled_schemas_identical": True,
        "official_test_features_aligned": True,
    },
    "validation": {
        "split_counts_verified": True,
        "fraud_counts_verified": True,
        "identity_left_join_verified": True,
        "unique_ids_verified": True,
        "official_test_alignment_verified": True,
        "target_separation_verified": True,
    },
}

# Move completed staging directory into its final location.
STAGING.replace(OUTPUT)

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(json.dumps(report, indent=2))

print("\nBuild report saved:", REPORT)
print("Final datasets:", OUTPUT)
print("\nALL PARQUET BUILD CHECKS PASSED")
print("=" * 72)

con.close()
