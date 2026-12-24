from pathlib import Path
import gc
import hashlib
import json

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    log_loss,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
)

BASE = Path("dataset/processed/ieee_cis_v1")

FREEZE_PATH = Path("research/experiments/ieee_cis_model_freeze.json")
POLICY_PATH = Path("research/experiments/ieee_cis_feature_policy.json")

MODEL_PATH = Path("artifacts/models/ieee_cis_xgb_frozen.json")
VOCAB_PATH = Path("artifacts/models/ieee_cis_xgb_frozen_categories.json")

OUTPUT = Path("research/experiments/ieee_cis_internal_test_evaluation.json")
PREDICTIONS = Path(
    "artifacts/predictions/ieee_cis_xgb_frozen_internal_test.parquet"
)

EXPECTED_ROWS = 88581
EXPECTED_FRAUD = 3083
BATCH_VECTORS = 8

print("=" * 76)
print("FRAUDSHIELD AI — FROZEN MODEL INTERNAL TEST EVALUATION")
print("=" * 76)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quote_identifier(name):
    return '"' + name.replace('"', '""') + '"'


def sql_path(path):
    return path.as_posix().replace("'", "''")


def memory_status(label):
    try:
        values = {}
        with open("/proc/self/status", encoding="utf-8") as file:
            for line in file:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    key, value = line.split(":", 1)
                    values[key] = value.strip()

        print(
            f"[MEMORY] {label}: "
            f"RSS={values.get('VmRSS', 'n/a')} | "
            f"Peak={values.get('VmHWM', 'n/a')}"
        )
    except OSError:
        pass


# ---------------------------------------------------------------------
# STEP 1: VERIFY THE FROZEN EXPERIMENT
# ---------------------------------------------------------------------

print("\nSTEP 1: VERIFY FROZEN ARTIFACTS")
print("-" * 64)

for path in (FREEZE_PATH, POLICY_PATH, MODEL_PATH, VOCAB_PATH):
    if not path.exists():
        raise FileNotFoundError(path)

freeze = json.loads(FREEZE_PATH.read_text())
policy = json.loads(POLICY_PATH.read_text())

if freeze["status"] != "frozen_before_internal_test_evaluation":
    raise AssertionError("Model freeze status is invalid")

expected_model_hash = freeze["selected_model"]["model_sha256"]
expected_vocab_hash = freeze["selected_model"]["categories_sha256"]

actual_model_hash = sha256(MODEL_PATH)
actual_vocab_hash = sha256(VOCAB_PATH)

if actual_model_hash != expected_model_hash:
    raise AssertionError("Frozen model SHA-256 does not match freeze record")

if actual_vocab_hash != expected_vocab_hash:
    raise AssertionError("Frozen vocabulary SHA-256 does not match freeze record")

print("Frozen model hash: VERIFIED")
print("Frozen vocabulary hash: VERIFIED")

threshold = float(freeze["primary_threshold"]["value"])

print("Preselected threshold:", threshold)
print("Selection rule:", freeze["primary_threshold"]["selection_rule"])

categorical = policy["features"]["categorical"]
numeric = policy["features"]["numeric"]

if len(categorical) != 49 or len(numeric) != 382:
    raise AssertionError("Feature policy count mismatch")

if "V107" in categorical + numeric:
    raise AssertionError("V107 must remain excluded")

feature_names = categorical + numeric + ["transaction_elapsed_days"]

if len(feature_names) != 432:
    raise AssertionError("Expected exactly 432 model inputs")

train_origin = int(
    policy["features"]["derived"][0]["train_min_TransactionDT"]
)

vocab_data = json.loads(VOCAB_PATH.read_text())
vocabularies = vocab_data["categorical_features"]

if set(vocabularies) != set(categorical):
    raise AssertionError("Saved vocabulary does not match feature policy")

for column in categorical:
    values = vocabularies[column]

    if not values or len(values) != len(set(values)):
        raise AssertionError(f"Invalid category vocabulary: {column}")

print("Categorical features:", len(categorical))
print("Numeric features:", len(numeric))
print("Total features:", len(feature_names))


# ---------------------------------------------------------------------
# STEP 2: LOAD AND VERIFY THE FROZEN MODEL
# ---------------------------------------------------------------------

print("\nSTEP 2: LOAD FROZEN XGBOOST MODEL")
print("-" * 64)

if xgb.__version__ != "3.5.0":
    raise RuntimeError(
        f"Expected XGBoost 3.5.0; found {xgb.__version__}"
    )

model = xgb.XGBClassifier()
model.load_model(str(MODEL_PATH))

feature_count = model.get_booster().num_features()

if feature_count != 432:
    raise AssertionError(
        f"Expected 432 model features, found {feature_count}"
    )

print("XGBoost version:", xgb.__version__)
print("Loaded model features:", feature_count)
print("Model best iteration:", freeze["selected_model"]["best_iteration"])


# ---------------------------------------------------------------------
# STEP 3: VERIFY INTERNAL TEST DATA
# ---------------------------------------------------------------------

print("\nSTEP 3: VERIFY INTERNAL TEST SPLIT")
print("-" * 64)

test_path = BASE / "internal_test.parquet"

if not test_path.exists():
    raise FileNotFoundError(test_path)

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=2")

test_path_sql = sql_path(test_path)

schema = {
    row[0]
    for row in con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{test_path_sql}')"
    ).fetchall()
}

required = set(
    ["TransactionID", "TransactionDT", "isFraud"]
    + categorical
    + numeric
)

missing = sorted(required - schema)

if missing:
    raise AssertionError(f"Internal test schema missing fields: {missing}")

# This is the first access to internal-test labels.
test_summary = con.execute(
    f"""
    SELECT
        COUNT(*) AS rows,
        SUM(CAST(isFraud AS BIGINT)) AS fraud_rows,
        COUNT(DISTINCT TransactionID) AS unique_ids
    FROM read_parquet('{test_path_sql}')
    """
).fetchone()

rows = int(test_summary[0])
fraud_rows = int(test_summary[1])
unique_ids = int(test_summary[2])

if rows != EXPECTED_ROWS:
    raise AssertionError(f"Unexpected internal test row count: {rows}")

if fraud_rows != EXPECTED_FRAUD:
    raise AssertionError(f"Unexpected internal test fraud count: {fraud_rows}")

if unique_ids != rows:
    raise AssertionError("Internal test TransactionIDs are not unique")

print("Rows:", f"{rows:,}")
print("Fraud cases:", f"{fraud_rows:,}")
print("Legitimate cases:", f"{rows - fraud_rows:,}")
print("Unique transaction IDs: VERIFIED")


# ---------------------------------------------------------------------
# STEP 4: CONSTRUCT FEATURES IN BATCHES
# ---------------------------------------------------------------------

print("\nSTEP 4: CONSTRUCT INTERNAL TEST FEATURES")
print("-" * 64)

categorical_sets = {
    column: set(vocabularies[column])
    for column in categorical
}

unseen_counts = {column: 0 for column in categorical}

numeric_columns = numeric + ["transaction_elapsed_days"]

numeric_matrix = np.empty(
    (rows, len(numeric_columns)),
    dtype=np.float32,
)

categorical_codes = np.empty(
    (rows, len(categorical)),
    dtype=np.int32,
)

transaction_ids = np.empty(rows, dtype=np.int64)
y_test = np.empty(rows, dtype=np.int8)

selected_columns = (
    ["TransactionID"]
    + categorical
    + numeric
    + ["TransactionDT", "isFraud"]
)

select_sql = ", ".join(
    quote_identifier(column)
    for column in selected_columns
)

query = con.execute(
    f"""
    SELECT {select_sql}
    FROM read_parquet('{test_path_sql}')
    """
)

offset = 0
batch_number = 0

while True:
    chunk = query.fetch_df_chunk(
        vectors_per_chunk=BATCH_VECTORS
    )

    if chunk is None or chunk.empty:
        break

    batch_number += 1
    batch_rows = len(chunk)
    end = offset + batch_rows

    if end > rows:
        raise AssertionError("More internal test rows than expected")

    transaction_ids[offset:end] = chunk[
        "TransactionID"
    ].to_numpy(dtype=np.int64)

    y_test[offset:end] = chunk["isFraud"].to_numpy(
        dtype=np.int8
    )

    numeric_matrix[offset:end, :len(numeric)] = (
        chunk[numeric].to_numpy(
            dtype=np.float32,
            copy=True,
        )
    )

    transaction_time = pd.to_numeric(
        chunk["TransactionDT"],
        errors="raise",
    ).to_numpy(dtype=np.float64)

    numeric_matrix[offset:end, -1] = (
        (transaction_time - train_origin) / 86400.0
    ).astype(np.float32)

    for index, column in enumerate(categorical):
        values = chunk[column].astype("string")
        known = categorical_sets[column]

        unseen_mask = (
            values.notna()
            & ~values.isin(known)
        )

        unseen_counts[column] += int(unseen_mask.sum())

        codes = pd.Categorical(
            values,
            categories=vocabularies[column],
        ).codes

        categorical_codes[offset:end, index] = codes

    offset = end

    if batch_number % 5 == 0 or end == rows:
        print(f"Processed {end:,}/{rows:,} rows")

    del chunk

if offset != rows:
    raise AssertionError(
        f"Expected {rows:,} rows, constructed {offset:,}"
    )

if not np.isin(y_test, [0, 1]).all():
    raise AssertionError("Invalid internal test target values")

if int(y_test.sum()) != EXPECTED_FRAUD:
    raise AssertionError("Constructed target count mismatch")

if not np.isin(categorical_codes, np.concatenate([
    np.array([-1], dtype=np.int32),
    np.arange(
        max(len(vocabularies[c]) for c in categorical),
        dtype=np.int32,
    ),
])).all():
    raise AssertionError("Invalid categorical codes")

if not (
    np.isfinite(numeric_matrix)
    | np.isnan(numeric_matrix)
).all():
    raise AssertionError("Infinite numeric values detected")

categorical_frame = pd.DataFrame({
    column: pd.Categorical.from_codes(
        categorical_codes[:, index],
        categories=vocabularies[column],
    )
    for index, column in enumerate(categorical)
})

numeric_frame = pd.DataFrame(
    numeric_matrix,
    columns=numeric_columns,
    copy=False,
)

X_test = pd.concat(
    [categorical_frame, numeric_frame],
    axis=1,
    copy=False,
)

if X_test.columns.tolist() != feature_names:
    raise AssertionError("Internal test feature ordering mismatch")

if X_test.shape != (rows, 432):
    raise AssertionError(f"Unexpected matrix shape: {X_test.shape}")

if any(
    not isinstance(X_test[column].dtype, pd.CategoricalDtype)
    for column in categorical
):
    raise AssertionError("Categorical feature dtype mismatch")

print("Internal test matrix:", X_test.shape)
print("Categorical columns:", len(categorical))
print("Numeric columns:", len(numeric))
print("Derived temporal columns: 1")
print("Unseen category values:", sum(unseen_counts.values()))

memory_status("internal test matrix constructed")

del categorical_codes, numeric_matrix
del categorical_frame, numeric_frame
gc.collect()


# ---------------------------------------------------------------------
# STEP 5: GENERATE PREDICTIONS USING FROZEN MODEL
# ---------------------------------------------------------------------

print("\nSTEP 5: GENERATE FROZEN MODEL PREDICTIONS")
print("-" * 64)

probabilities = model.predict_proba(X_test)[:, 1]

if len(probabilities) != rows:
    raise AssertionError("Prediction count mismatch")

if not np.isfinite(probabilities).all():
    raise AssertionError("Non-finite predictions detected")

if ((probabilities < 0) | (probabilities > 1)).any():
    raise AssertionError("Predictions outside probability range")

predictions = (probabilities >= threshold).astype(np.int8)

print("Predictions generated:", len(probabilities))
print("Frozen threshold applied:", threshold)
print("Transactions flagged:", int(predictions.sum()))

memory_status("predictions generated")


# ---------------------------------------------------------------------
# STEP 6: FINAL HOLDOUT METRICS
# ---------------------------------------------------------------------

print("\nSTEP 6: INTERNAL TEST EVALUATION")
print("-" * 64)

average_precision = float(
    average_precision_score(y_test, probabilities)
)

roc_auc = float(
    roc_auc_score(y_test, probabilities)
)

test_log_loss = float(
    log_loss(y_test, probabilities, labels=[0, 1])
)

brier = float(
    brier_score_loss(y_test, probabilities)
)

precision = float(
    precision_score(y_test, predictions, zero_division=0)
)

recall = float(
    recall_score(y_test, predictions, zero_division=0)
)

f1 = float(
    f1_score(y_test, predictions, zero_division=0)
)

f2 = float(
    fbeta_score(y_test, predictions, beta=2, zero_division=0)
)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1],
).ravel()

specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
false_positive_rate = float(fp / (fp + tn)) if (fp + tn) else 0.0

print(f"Average Precision: {average_precision:.6f}")
print(f"ROC-AUC:           {roc_auc:.6f}")
print(f"Log Loss:          {test_log_loss:.6f}")
print(f"Brier Score:       {brier:.6f}")
print(f"Frozen threshold:  {threshold:.9f}")
print(f"Precision:         {precision:.6f}")
print(f"Recall:            {recall:.6f}")
print(f"F1-score:          {f1:.6f}")
print(f"F2-score:          {f2:.6f}")
print(f"Specificity:       {specificity:.6f}")
print(f"False positive rate: {false_positive_rate:.6f}")

print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
print([[int(tn), int(fp)], [int(fn), int(tp)]])

print("\nDetailed counts:")
print("True positives:", int(tp))
print("False positives:", int(fp))
print("False negatives:", int(fn))
print("True negatives:", int(tn))


# ---------------------------------------------------------------------
# STEP 7: SAVE FINAL PREDICTIONS
# ---------------------------------------------------------------------

print("\nSTEP 7: SAVE INTERNAL TEST PREDICTIONS")
print("-" * 64)

PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

prediction_frame = pd.DataFrame({
    "TransactionID": transaction_ids,
    "isFraud": y_test,
    "fraud_probability": probabilities,
    "predicted_fraud": predictions,
})

con.register("frozen_internal_predictions", prediction_frame)

con.execute(
    f"""
    COPY frozen_internal_predictions
    TO '{sql_path(PREDICTIONS)}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
    """
)

con.unregister("frozen_internal_predictions")

print("Predictions saved:", PREDICTIONS)


# ---------------------------------------------------------------------
# STEP 8: SAVE FINAL RESEARCH REPORT
# ---------------------------------------------------------------------

report = {
    "experiment": "IEEE-CIS frozen XGBoost internal test evaluation",
    "status": "completed",
    "evaluation_type": "one_time_chronological_holdout",
    "model": {
        "path": str(MODEL_PATH),
        "sha256": actual_model_hash,
        "best_iteration": freeze["selected_model"]["best_iteration"],
        "validation_average_precision": (
            freeze["selected_model"]["validation_average_precision"]
        ),
        "validation_roc_auc": (
            freeze["selected_model"]["validation_roc_auc"]
        ),
    },
    "data": {
        "split": "internal_test",
        "rows": rows,
        "fraud_rows": fraud_rows,
        "fraud_prevalence": float(y_test.mean()),
        "features": len(feature_names),
        "categorical_features": len(categorical),
        "numeric_features": len(numeric),
        "derived_temporal_features": 1,
        "train_timestamp_origin": train_origin,
    },
    "frozen_threshold": {
        "value": threshold,
        "selection_rule": freeze["primary_threshold"]["selection_rule"],
        "selected_using": "validation_only",
        "changed_after_freeze": False,
    },
    "metrics": {
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "log_loss": test_log_loss,
        "brier_score": brier,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "specificity": specificity,
        "false_positive_rate": false_positive_rate,
    },
    "confusion_matrix": {
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    },
    "unseen_categories": {
        "total": int(sum(unseen_counts.values())),
        "by_feature": unseen_counts,
        "handling": "mapped to missing using training vocabulary",
    },
    "artifacts": {
        "model": str(MODEL_PATH),
        "predictions": str(PREDICTIONS),
        "freeze_record": str(FREEZE_PATH),
    },
    "leakage_controls": {
        "TransactionID_excluded_from_features": True,
        "TransactionDT_raw_excluded_from_features": True,
        "isFraud_excluded_from_features": True,
        "V107_excluded": True,
        "categorical_vocabulary_from_training_only": True,
        "model_frozen_before_internal_test": True,
        "threshold_frozen_before_internal_test": True,
        "threshold_reselected_on_internal_test": False,
        "model_retuned_on_internal_test": False,
        "official_test_accessed": False,
    },
}

OUTPUT.write_text(json.dumps(report, indent=2))

con.close()

print("Final evaluation report:", OUTPUT)
print("\nINTERNAL TEST EVALUATION COMPLETE")
print("=" * 76)
