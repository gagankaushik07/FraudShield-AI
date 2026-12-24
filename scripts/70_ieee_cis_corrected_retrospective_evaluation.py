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

FREEZE_PATH = Path(
    "research/experiments/ieee_cis_corrected_model_freeze.json"
)
POLICY_PATH = Path(
    "research/experiments/ieee_cis_feature_policy.json"
)

REPORT_PATH = Path(
    "research/experiments/ieee_cis_corrected_internal_test_retrospective.json"
)
PREDICTIONS_PATH = Path(
    "artifacts/predictions/ieee_cis_corrected_internal_test_retrospective.parquet"
)

EXPECTED_ROWS = 88581
EXPECTED_FRAUD = 3083
BATCH_VECTORS = 8

print("=" * 76)
print("FRAUDSHIELD AI — CORRECTED MODEL RETROSPECTIVE EVALUATION")
print("=" * 76)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sql_path(path):
    return path.as_posix().replace("'", "''")


def quote_identifier(name):
    return '"' + name.replace('"', '""') + '"'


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
# STEP 1: VERIFY FROZEN ARTIFACTS
# ---------------------------------------------------------------------

print("\nSTEP 1: VERIFY CORRECTED FROZEN ARTIFACTS")
print("-" * 64)

for path in (FREEZE_PATH, POLICY_PATH):
    if not path.exists():
        raise FileNotFoundError(path)

freeze = json.loads(FREEZE_PATH.read_text())
policy = json.loads(POLICY_PATH.read_text())

MODEL_PATH = Path(freeze["selected_model"]["model_path"])
VOCAB_PATH = Path(freeze["selected_model"]["vocabulary_path"])

for path in (MODEL_PATH, VOCAB_PATH):
    if not path.exists():
        raise FileNotFoundError(path)

if freeze["status"] != (
    "frozen_before_retrospective_internal_test_diagnostic"
):
    raise AssertionError("Unexpected corrected model freeze status")

if sha256(MODEL_PATH) != freeze["selected_model"]["model_sha256"]:
    raise AssertionError("Corrected model hash mismatch")

if sha256(VOCAB_PATH) != freeze["selected_model"]["vocabulary_sha256"]:
    raise AssertionError("Corrected vocabulary hash mismatch")

threshold = float(freeze["primary_threshold"]["value"])

if not 0 < threshold < 1:
    raise AssertionError("Invalid frozen threshold")

categorical = policy["features"]["categorical"]
numeric = policy["features"]["numeric"]

feature_names = categorical + numeric + [
    "transaction_elapsed_days"
]

if len(categorical) != 49 or len(numeric) != 382:
    raise AssertionError("Feature policy count mismatch")

if len(feature_names) != 432:
    raise AssertionError("Expected 432 model features")

boolean_features = set(
    freeze["categorical_normalization"]["boolean_features"]
)

if len(boolean_features) != 12:
    raise AssertionError("Expected 12 normalized Boolean features")

train_origin = int(
    policy["features"]["derived"][0]["train_min_TransactionDT"]
)

print("Model hash: VERIFIED")
print("Vocabulary hash: VERIFIED")
print("Categorical features:", len(categorical))
print("Numeric features:", len(numeric))
print("Boolean-normalized features:", len(boolean_features))
print("Total features:", len(feature_names))
print("Frozen threshold:", threshold)

# ---------------------------------------------------------------------
# STEP 2: LOAD MODEL AND TRAINING VOCABULARIES
# ---------------------------------------------------------------------

print("\nSTEP 2: LOAD CORRECTED FROZEN MODEL")
print("-" * 64)

if xgb.__version__ != "3.5.0":
    raise RuntimeError(
        f"Expected XGBoost 3.5.0, found {xgb.__version__}"
    )

model = xgb.XGBClassifier()
model.load_model(str(MODEL_PATH))

if model.get_booster().num_features() != 432:
    raise AssertionError("Frozen model feature count mismatch")

vocab_data = json.loads(VOCAB_PATH.read_text())
vocabularies = vocab_data["categorical_features"]

if set(vocabularies) != set(categorical):
    raise AssertionError("Vocabulary and feature policy mismatch")

for column in categorical:
    vocab = vocabularies[column]

    if not vocab or len(vocab) != len(set(vocab)):
        raise AssertionError(f"Invalid vocabulary for {column}")

    if column in boolean_features:
        if set(vocab) != {"true", "false"}:
            raise AssertionError(
                f"Unexpected Boolean vocabulary for {column}"
            )

categorical_sets = {
    column: set(vocabularies[column])
    for column in categorical
}

print("XGBoost:", xgb.__version__)
print("Model best iteration:", freeze["selected_model"]["best_iteration"])
print("All categorical vocabularies verified")

# ---------------------------------------------------------------------
# STEP 3: VERIFY PREVIOUSLY INSPECTED INTERNAL TEST
# ---------------------------------------------------------------------

print("\nSTEP 3: VERIFY RETROSPECTIVE DATA")
print("-" * 64)

test_path = BASE / "internal_test.parquet"

if not test_path.exists():
    raise FileNotFoundError(test_path)

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=2")

test_path_sql = sql_path(test_path)

summary = con.execute(
    f"""
    SELECT
        COUNT(*) AS rows,
        SUM(CAST(isFraud AS BIGINT)) AS fraud_rows,
        COUNT(DISTINCT TransactionID) AS unique_ids
    FROM read_parquet('{test_path_sql}')
    """
).fetchone()

rows = int(summary[0])
fraud_rows = int(summary[1])

if rows != EXPECTED_ROWS or fraud_rows != EXPECTED_FRAUD:
    raise AssertionError("Internal test integrity check failed")

if int(summary[2]) != rows:
    raise AssertionError("Duplicate transaction identifiers detected")

print("Rows:", f"{rows:,}")
print("Fraud:", f"{fraud_rows:,}")
print("Legitimate:", f"{rows - fraud_rows:,}")
print("Status: previously inspected holdout")
print("Evaluation designation: RETROSPECTIVE ONLY")

# ---------------------------------------------------------------------
# STEP 4: BATCH FEATURE CONSTRUCTION WITH BOOLEAN NORMALIZATION
# ---------------------------------------------------------------------

print("\nSTEP 4: BUILD CORRECTED INTERNAL TEST FEATURES")
print("-" * 64)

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

unseen_counts = {column: 0 for column in categorical}
unseen_distinct = {column: set() for column in categorical}
boolean_matched = {column: 0 for column in boolean_features}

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
        raise AssertionError("Unexpected excess rows")

    transaction_ids[offset:end] = (
        chunk["TransactionID"].to_numpy(dtype=np.int64)
    )

    y_test[offset:end] = (
        chunk["isFraud"].to_numpy(dtype=np.int8)
    )

    numeric_matrix[offset:end, :len(numeric)] = (
        chunk[numeric].to_numpy(dtype=np.float32, copy=True)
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

        # Critical correction: normalize Boolean string case.
        if column in boolean_features:
            values = values.str.lower()

        known = categorical_sets[column]

        unseen_mask = (
            values.notna()
            & ~values.isin(known)
        )

        unseen_count = int(unseen_mask.sum())
        unseen_counts[column] += unseen_count

        if unseen_count:
            unseen_distinct[column].update(
                values.loc[unseen_mask].unique().tolist()
            )

        if column in boolean_features:
            boolean_matched[column] += int(
                (values.notna() & values.isin(known)).sum()
            )

        # Explicitly convert unseen values to missing before
        # constructing pandas categorical codes.
        values = values.mask(unseen_mask, pd.NA)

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

if int(y_test.sum()) != EXPECTED_FRAUD:
    raise AssertionError("Target count mismatch")

if not np.isfinite(
    numeric_matrix[~np.isnan(numeric_matrix)]
).all():
    raise AssertionError("Infinite numeric values detected")

for column in boolean_features:
    if boolean_matched[column] == 0:
        raise AssertionError(
            f"Boolean normalization failed for {column}"
        )

    if unseen_counts[column] != 0:
        raise AssertionError(
            f"Unexpected Boolean unseen values in {column}"
        )

print("\nBOOLEAN NORMALIZATION")
for column in sorted(boolean_features):
    print(
        f"{column:<10} "
        f"matched rows={boolean_matched[column]:,}"
    )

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
)

X_test = pd.concat(
    [categorical_frame, numeric_frame],
    axis=1,
)

if X_test.columns.tolist() != feature_names:
    raise AssertionError("Feature ordering mismatch")

if X_test.shape != (rows, 432):
    raise AssertionError("Feature matrix shape mismatch")

print("\nCorrected test matrix:", X_test.shape)
print("Unseen categorical occurrences:", sum(unseen_counts.values()))

memory_status("corrected internal test matrix")

del categorical_codes, numeric_matrix
del categorical_frame, numeric_frame
gc.collect()

# ---------------------------------------------------------------------
# STEP 5: GENERATE CORRECTED MODEL PREDICTIONS
# ---------------------------------------------------------------------

print("\nSTEP 5: GENERATE CORRECTED MODEL PREDICTIONS")
print("-" * 64)

probabilities = model.predict_proba(X_test)[:, 1]

if len(probabilities) != rows:
    raise AssertionError("Prediction count mismatch")

if not np.isfinite(probabilities).all():
    raise AssertionError("Non-finite probabilities detected")

predictions = (probabilities >= threshold).astype(np.int8)

print("Predictions:", len(probabilities))
print("Frozen threshold:", threshold)
print("Flagged transactions:", int(predictions.sum()))

memory_status("corrected predictions generated")

# ---------------------------------------------------------------------
# STEP 6: RETROSPECTIVE METRICS
# ---------------------------------------------------------------------

print("\nSTEP 6: RETROSPECTIVE PERFORMANCE")
print("-" * 64)

ap = float(average_precision_score(y_test, probabilities))
auc = float(roc_auc_score(y_test, probabilities))
ll = float(log_loss(y_test, probabilities, labels=[0, 1]))
brier = float(brier_score_loss(y_test, probabilities))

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

specificity = float(tn / (tn + fp)) if tn + fp else 0.0
fpr = float(fp / (fp + tn)) if fp + tn else 0.0

print(f"Average Precision: {ap:.6f}")
print(f"ROC-AUC:           {auc:.6f}")
print(f"Log Loss:          {ll:.6f}")
print(f"Brier Score:       {brier:.6f}")
print(f"Frozen threshold:  {threshold:.9f}")
print(f"Precision:         {precision:.6f}")
print(f"Recall:            {recall:.6f}")
print(f"F1-score:          {f1:.6f}")
print(f"F2-score:          {f2:.6f}")
print(f"Specificity:       {specificity:.6f}")
print(f"False positive rate: {fpr:.6f}")

print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
print([[int(tn), int(fp)], [int(fn), int(tp)]])

print("\nUNSEEN CATEGORY SUMMARY")
for column, count in sorted(
    unseen_counts.items(),
    key=lambda item: item[1],
    reverse=True,
):
    if count:
        print(
            f"{column:<18} "
            f"occurrences={count:>9,} "
            f"distinct_values={len(unseen_distinct[column]):>6,}"
        )

# ---------------------------------------------------------------------
# STEP 7: SAVE RETROSPECTIVE PREDICTIONS
# ---------------------------------------------------------------------

print("\nSTEP 7: SAVE RETROSPECTIVE ARTIFACTS")
print("-" * 64)

PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

prediction_frame = pd.DataFrame({
    "TransactionID": transaction_ids,
    "isFraud": y_test,
    "fraud_probability": probabilities,
    "predicted_fraud": predictions,
})

con.register("corrected_retrospective_predictions", prediction_frame)

con.execute(
    f"""
    COPY corrected_retrospective_predictions
    TO '{sql_path(PREDICTIONS_PATH)}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
    """
)

con.unregister("corrected_retrospective_predictions")

unseen_report = {
    column: {
        "occurrences": int(unseen_counts[column]),
        "distinct_values": len(unseen_distinct[column]),
        "row_percentage": round(
            100 * unseen_counts[column] / rows, 6
        ),
    }
    for column in categorical
}

report = {
    "experiment": "IEEE-CIS corrected XGBoost retrospective internal-test evaluation",
    "status": "completed_retrospective_diagnostic",
    "evaluation_type": "retrospective_not_independent",
    "reason": (
        "The same internal-test holdout was inspected in an earlier "
        "evaluation using the legacy Boolean categorical preprocessing."
    ),
    "model": {
        "path": str(MODEL_PATH),
        "sha256": sha256(MODEL_PATH),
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
        "categorical_features": len(categorical),
        "numeric_features": len(numeric),
        "derived_features": 1,
        "total_features": len(feature_names),
    },
    "preprocessing_correction": {
        "boolean_features_normalized": sorted(boolean_features),
        "normalization": "lowercase before category matching",
        "boolean_matching_verified": True,
        "unseen_values_mapped_to_missing": True,
    },
    "threshold": {
        "value": threshold,
        "selection_rule": "maximum_validation_f1",
        "changed_after_freeze": False,
    },
    "metrics": {
        "average_precision": ap,
        "roc_auc": auc,
        "log_loss": ll,
        "brier_score": brier,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "specificity": specificity,
        "false_positive_rate": fpr,
    },
    "confusion_matrix": {
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    },
    "unseen_categories": {
        "total_occurrences": int(sum(unseen_counts.values())),
        "by_feature": unseen_report,
    },
    "artifacts": {
        "model": str(MODEL_PATH),
        "predictions": str(PREDICTIONS_PATH),
        "freeze_record": str(FREEZE_PATH),
    },
    "evaluation_controls": {
        "model_modified": False,
        "threshold_modified": False,
        "threshold_selected_using_internal_test": False,
        "model_selected_using_internal_test": False,
        "designation": "retrospective diagnostic only",
    },
}

REPORT_PATH.write_text(json.dumps(report, indent=2))

con.close()

print("\nRetrospective predictions:", PREDICTIONS_PATH)
print("Retrospective report:", REPORT_PATH)
print("\nCORRECTED RETROSPECTIVE EVALUATION COMPLETE")
print("=" * 76)
