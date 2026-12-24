from pathlib import Path
import duckdb
import json

BASE = Path("dataset/processed/ieee_cis_v1")
AUDIT = Path("research/experiments/ieee_cis_cardinality_audit.json")
OUTPUT = Path("research/experiments/ieee_cis_feature_policy.json")

EXPECTED_ROWS = {
    "train": 413378,
    "validation": 88581,
    "internal_test": 88581,
    "official_test": 506691,
}

EXPECTED_FRAUD = {
    "train": 14538,
    "validation": 3042,
    "internal_test": 3083,
}

EXCLUDED = {
    "TransactionID",
    "TransactionDT",
    "isFraud",
}

print("=" * 72)
print("FRAUDSHIELD AI — IEEE-CIS FEATURE POLICY FREEZE")
print("=" * 72)

if not AUDIT.exists():
    raise FileNotFoundError(AUDIT)

audit = json.loads(AUDIT.read_text())

categorical = list(audit["categorical_features"])
constant = list(audit["constant_features"])

numeric_raw = [
    item["name"]
    for item in audit["features"]
    if not item["semantic_categorical"]
]

if audit["candidate_feature_count"] != 432:
    raise AssertionError("Unexpected candidate feature count")

if len(categorical) != 49:
    raise AssertionError(f"Expected 49 categorical features, got {len(categorical)}")

if len(numeric_raw) != 383:
    raise AssertionError(f"Expected 383 numeric features, got {len(numeric_raw)}")

if constant != ["V107"]:
    raise AssertionError(f"Unexpected constant-feature audit: {constant}")

numeric = [
    name for name in numeric_raw
    if name not in constant
]

if len(numeric) != 382:
    raise AssertionError("Unexpected numeric feature count after V107 exclusion")

if set(categorical) & set(numeric):
    raise AssertionError("Categorical and numeric feature lists overlap")

if not {"TransactionID", "TransactionDT", "isFraud"}.issubset(EXCLUDED):
    raise AssertionError("Leakage exclusions are incomplete")

feature_names = categorical + numeric

if len(feature_names) != len(set(feature_names)):
    raise AssertionError("Duplicate feature names detected")

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=2")

split_report = {}

print("\nSTEP 1: VERIFYING PARQUET SPLITS")
print("-" * 60)

for split, expected_rows in EXPECTED_ROWS.items():
    path = BASE / f"{split}.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    escaped_path = path.as_posix().replace("'", "''")

    schema = {
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{escaped_path}')"
        ).fetchall()
    }

    missing_features = sorted(set(feature_names) - schema)

    if missing_features:
        raise AssertionError(
            f"{split}: missing model features: {missing_features}"
        )

    row = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{escaped_path}')"
    ).fetchone()

    total_rows = int(row[0])

    if total_rows != expected_rows:
        raise AssertionError(
            f"{split}: expected {expected_rows}, found {total_rows}"
        )

    target_present = "isFraud" in schema

    if target_present != (split != "official_test"):
        raise AssertionError(
            f"{split}: unexpected target-column presence"
        )

    fraud_count = None

    if target_present:
        fraud_count = int(
            con.execute(
                f"""
                SELECT SUM(CAST(isFraud AS BIGINT))
                FROM read_parquet('{escaped_path}')
                """
            ).fetchone()[0]
        )

        if fraud_count != EXPECTED_FRAUD[split]:
            raise AssertionError(
                f"{split}: unexpected fraud count {fraud_count}"
            )

    if "has_identity" not in schema:
        raise AssertionError(f"{split}: has_identity is missing")

    invalid_identity = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{escaped_path}')
            WHERE has_identity IS NULL
               OR has_identity NOT IN (0, 1)
            """
        ).fetchone()[0]
    )

    if invalid_identity:
        raise AssertionError(
            f"{split}: invalid has_identity values: {invalid_identity}"
        )

    split_report[split] = {
        "rows": total_rows,
        "fraud_rows": fraud_count,
        "target_present": target_present,
        "schema_columns": len(schema),
        "feature_columns_verified": len(feature_names),
        "invalid_has_identity_rows": invalid_identity,
    }

    print(
        f"{split:<15} Rows: {total_rows:>9,} | "
        f"Fraud: {str(fraud_count):>6} | "
        f"Features verified: {len(feature_names)}"
    )

print("\nSTEP 2: DERIVING TRAINING-TIME ORIGIN")
print("-" * 60)

train_path = (BASE / "train.parquet").as_posix().replace("'", "''")

train_time_origin = int(
    con.execute(
        f"""
        SELECT MIN(TransactionDT)
        FROM read_parquet('{train_path}')
        """
    ).fetchone()[0]
)

print("Training TransactionDT origin:", train_time_origin)

print("\nSTEP 3: FINAL FEATURE POLICY")
print("-" * 60)

policy = {
    "dataset": "IEEE-CIS Fraud Detection",
    "policy_version": "1.0",
    "status": "frozen_for_first_baseline",
    "source_audit": str(AUDIT),
    "splits": split_report,
    "features": {
        "categorical": categorical,
        "numeric": numeric,
        "excluded": {
            "identifiers": ["TransactionID"],
            "raw_timestamp": ["TransactionDT"],
            "target_from_inputs": ["isFraud"],
            "train_constant": constant,
        },
        "derived": [
            {
                "name": "transaction_elapsed_days",
                "source": "TransactionDT",
                "formula": (
                    "(TransactionDT - train_min_TransactionDT) / 86400"
                ),
                "train_min_TransactionDT": train_time_origin,
                "fit_reference": "training_split_only",
            }
        ],
    },
    "feature_counts": {
        "original_candidates": 432,
        "categorical": len(categorical),
        "numeric_before_constant_exclusion": len(numeric_raw),
        "numeric_after_constant_exclusion": len(numeric),
        "original_baseline_inputs": len(feature_names),
        "derived_features": 1,
        "total_baseline_inputs": len(feature_names) + 1,
    },
    "preprocessing": {
        "categorical": {
            "method": "native_xgboost_categorical",
            "pandas_dtype": "category",
            "normalize_values_to_string": True,
            "vocabulary_fit_on": "training_split_only",
            "unseen_validation_or_test_values": "reserved_unknown_category",
            "missing_values": "preserve_as_missing",
        },
        "numeric": {
            "scaling": "none_for_tree_baseline",
            "missing_values": "preserve_as_missing",
        },
        "high_missingness_features": "retain_for_first_baseline",
        "identity_indicator": "retain_has_identity",
        "resampling": "none_for_first_baseline",
    },
    "model_configuration": {
        "estimator": "xgboost.XGBClassifier",
        "tree_method": "hist",
        "enable_categorical": True,
        "max_cat_to_onehot": 4,
        "device": "cpu",
        "serialization": "json",
    },
    "evaluation_protocol": {
        "training": "fit_model_and_preprocessing",
        "validation": "model_selection_and_threshold_tuning",
        "internal_test": "holdout_after_model_freeze_only",
        "official_test": "unlabeled_final_inference_only",
        "primary_metric": "average_precision",
        "secondary_metrics": [
            "ROC-AUC",
            "precision",
            "recall",
            "F1",
        ],
    },
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(policy, indent=2))

print("Categorical features:", len(categorical))
print("Numeric features:", len(numeric))
print("Original model inputs:", len(feature_names))
print("Derived features:", 1)
print("Total baseline inputs:", len(feature_names) + 1)
print("V107 excluded:", "V107" in constant)
print("\nPolicy saved:", OUTPUT)

con.close()

print("\nFEATURE POLICY FREEZE COMPLETE")
print("=" * 72)
