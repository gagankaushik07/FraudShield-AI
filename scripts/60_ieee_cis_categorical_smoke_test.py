from pathlib import Path
import json
import tempfile

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb

BASE = Path("dataset/processed/ieee_cis_v1")
POLICY_PATH = Path("research/experiments/ieee_cis_feature_policy.json")
REPORT = Path("research/experiments/ieee_cis_categorical_smoke.json")

SAMPLE_ROWS = 8192
UNKNOWN_TOKEN = "__FSAI_RESERVED_UNUSED__"

print("=" * 72)
print("FRAUDSHIELD AI — XGBOOST CATEGORICAL COMPATIBILITY TEST")
print("=" * 72)

if not POLICY_PATH.exists():
    raise FileNotFoundError(POLICY_PATH)

policy = json.loads(POLICY_PATH.read_text())

categorical = policy["features"]["categorical"]
numeric = policy["features"]["numeric"]
feature_origin = policy["features"]["derived"][0]["train_min_TransactionDT"]

if len(categorical) != 49 or len(numeric) != 382:
    raise AssertionError("Feature policy counts do not match expected counts")

if tuple(map(int, xgb.__version__.split(".")[:2])) < (3, 1):
    raise RuntimeError(
        "This test expects XGBoost 3.1+ categorical auto-recoding"
    )

print("\nSTEP 1: LOAD SMALL TRAINING AND VALIDATION SAMPLES")
print("-" * 60)

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=2")

columns = (
    ["TransactionID", "TransactionDT", "isFraud"]
    + categorical
    + numeric
)

def quote_identifier(name):
    return '"' + name.replace('"', '""') + '"'

select_sql = ", ".join(quote_identifier(c) for c in columns)

def load_sample(split):
    path = (BASE / f"{split}.parquet").as_posix().replace("'", "''")

    query = f"""
        SELECT {select_sql}
        FROM read_parquet('{path}')
        ORDER BY hash("TransactionID")
        LIMIT {SAMPLE_ROWS}
    """

    frame = con.execute(query).fetchdf()

    if len(frame) < 1000:
        raise AssertionError(f"{split}: insufficient sample rows")

    if frame["isFraud"].nunique() != 2:
        raise AssertionError(f"{split}: sample does not contain both classes")

    return frame

train = load_sample("train")
validation = load_sample("validation")

y_train = train["isFraud"].astype("int8")
y_validation = validation["isFraud"].astype("int8")

print("XGBoost:", xgb.__version__)
print("Pandas:", pd.__version__)
print("Training sample:", len(train))
print("Validation sample:", len(validation))
print("Training fraud rows:", int(y_train.sum()))
print("Validation fraud rows:", int(y_validation.sum()))

print("\nSTEP 2: PREPARE CATEGORICAL AND NUMERIC FEATURES")
print("-" * 60)

X_train = pd.DataFrame(index=train.index)
X_validation = pd.DataFrame(index=validation.index)

unseen_report = {}
all_missing_training_categories = []

for column in categorical:
    train_values = train[column].astype("string")
    validation_values = validation[column].astype("string")

    vocabulary = sorted(train_values.dropna().unique().tolist())

    if UNKNOWN_TOKEN in vocabulary:
        raise AssertionError("Reserved token unexpectedly occurs in data")

    if not vocabulary:
        vocabulary = [UNKNOWN_TOKEN]
        all_missing_training_categories.append(column)

    unseen_mask = (
        validation_values.notna()
        & ~validation_values.isin(vocabulary)
    )

    unseen_count = int(unseen_mask.sum())
    unseen_report[column] = unseen_count

    # XGBoost's automatic recoder needs compatible category vocabularies.
    # New values are converted to missing and counted separately.
    validation_values.loc[unseen_mask] = pd.NA

    X_train[column] = pd.Categorical(
        train_values,
        categories=vocabulary,
    )

    X_validation[column] = pd.Categorical(
        validation_values,
        categories=vocabulary,
    )

for column in numeric:
    X_train[column] = pd.to_numeric(
        train[column], errors="raise"
    ).astype("float32")

    X_validation[column] = pd.to_numeric(
        validation[column], errors="raise"
    ).astype("float32")

X_train["transaction_elapsed_days"] = (
    (
        pd.to_numeric(train["TransactionDT"], errors="raise")
        - feature_origin
    ) / 86400.0
).astype("float32")

X_validation["transaction_elapsed_days"] = (
    (
        pd.to_numeric(validation["TransactionDT"], errors="raise")
        - feature_origin
    ) / 86400.0
).astype("float32")

expected_columns = categorical + numeric + ["transaction_elapsed_days"]

if X_train.columns.tolist() != expected_columns:
    raise AssertionError("Training feature order mismatch")

if X_validation.columns.tolist() != expected_columns:
    raise AssertionError("Validation feature order mismatch")

if len(expected_columns) != 432:
    raise AssertionError("Expected exactly 432 model inputs")

bad_categorical = [
    c for c in categorical
    if not isinstance(X_train[c].dtype, pd.CategoricalDtype)
    or not isinstance(X_validation[c].dtype, pd.CategoricalDtype)
]

if bad_categorical:
    raise AssertionError(
        f"Categorical dtype validation failed: {bad_categorical}"
    )

if X_train.isna().sum().sum() == 0:
    print("Note: no missing values in the sampled training matrix.")

print("Categorical columns:", len(categorical))
print("Numeric columns:", len(numeric))
print("Derived temporal columns: 1")
print("Total model inputs:", X_train.shape[1])
print("Unseen validation category values:", sum(unseen_report.values()))
print(
    "Categorical fields all missing in sample:",
    len(all_missing_training_categories),
)

print("\nSTEP 3: TRAIN SMALL XGBOOST SMOKE MODEL")
print("-" * 60)

model = xgb.XGBClassifier(
    n_estimators=8,
    max_depth=3,
    learning_rate=0.15,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    enable_categorical=True,
    max_cat_to_onehot=4,
    max_bin=64,
    device="cpu",
    n_jobs=2,
    random_state=42,
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_validation, y_validation)],
    verbose=False,
)

probabilities = model.predict_proba(X_validation)[:, 1]

if len(probabilities) != len(validation):
    raise AssertionError("Prediction count mismatch")

if not np.isfinite(probabilities).all():
    raise AssertionError("Non-finite prediction values detected")

print("Training completed.")
print("Predictions:", len(probabilities))
print("Prediction minimum:", float(probabilities.min()))
print("Prediction maximum:", float(probabilities.max()))

print("\nSTEP 4: VERIFY JSON SERIALIZATION AND RELOAD")
print("-" * 60)

with tempfile.TemporaryDirectory() as temp_dir:
    model_path = Path(temp_dir) / "categorical_smoke.json"

    model.save_model(str(model_path))

    reloaded = xgb.XGBClassifier()
    reloaded.load_model(str(model_path))

    reloaded_probabilities = reloaded.predict_proba(
        X_validation
    )[:, 1]

    if not np.allclose(
        probabilities,
        reloaded_probabilities,
        rtol=1e-6,
        atol=1e-7,
    ):
        raise AssertionError("Predictions changed after model reload")

print("JSON model serialization: VERIFIED")
print("Reloaded model predictions: MATCH")

print("\nSTEP 5: UPDATE FROZEN POLICY")
print("-" * 60)

policy["preprocessing"]["categorical"][
    "unseen_validation_or_test_values"
] = "map_to_missing_and_log_unseen_counts"

policy["preprocessing"]["categorical"][
    "unknown_values_monitoring"
] = "record_per_feature_before_mapping_to_missing"

POLICY_PATH.write_text(json.dumps(policy, indent=2))

report = {
    "status": "passed",
    "xgboost_version": xgb.__version__,
    "pandas_version": pd.__version__,
    "training_sample_rows": len(train),
    "validation_sample_rows": len(validation),
    "categorical_features": len(categorical),
    "numeric_features": len(numeric),
    "derived_features": 1,
    "total_model_inputs": X_train.shape[1],
    "unseen_validation_values_total": sum(unseen_report.values()),
    "unseen_validation_values_by_feature": unseen_report,
    "all_missing_training_categories_in_sample": (
        all_missing_training_categories
    ),
    "finite_predictions": bool(np.isfinite(probabilities).all()),
    "json_serialization_verified": True,
    "reload_prediction_match": True,
    "full_model_training_performed": False,
    "internal_test_accessed": False,
}

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(json.dumps(report, indent=2))

con.close()

print("\nReport saved:", REPORT)
print("Policy updated:", POLICY_PATH)
print("\nCATEGORICAL COMPATIBILITY TEST PASSED")
print("=" * 72)
