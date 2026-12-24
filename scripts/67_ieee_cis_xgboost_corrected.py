from pathlib import Path
import gc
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
    confusion_matrix,
)

BASE = Path("dataset/processed/ieee_cis_v1")
POLICY_PATH = Path("research/experiments/ieee_cis_feature_policy.json")

MODEL_PATH = Path("artifacts/models/ieee_cis_xgb_corrected.json")
VOCAB_PATH = Path("artifacts/models/ieee_cis_xgb_corrected_categories.json")
REPORT_PATH = Path("research/experiments/ieee_cis_xgb_corrected.json")
PREDICTION_PATH = Path(
    "artifacts/predictions/ieee_cis_xgb_corrected_validation.parquet"
)

EXPECTED_ROWS = {
    "train": 413378,
    "validation": 88581,
}

EXPECTED_FRAUD = {
    "train": 14538,
    "validation": 3042,
}

BATCH_VECTORS = 8
EARLY_STOPPING_ROUNDS = 120

print("=" * 76)
print("FRAUDSHIELD AI — IEEE-CIS FULL XGBOOST BASELINE")
print("=" * 76)


def memory_status(label):
    """Print current process memory from Linux /proc."""
    try:
        values = {}
        with open("/proc/self/status", "r", encoding="utf-8") as file:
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
        print(f"[MEMORY] {label}: unavailable")


def quote_identifier(name):
    return '"' + name.replace('"', '""') + '"'


def sql_path(path):
    return path.as_posix().replace("'", "''")


def build_category_vocabularies(con, train_path, categorical):
    """Obtain complete categorical vocabularies from training only."""
    vocabularies = {}

    print("\nSTEP 1: BUILD TRAINING-ONLY CATEGORICAL VOCABULARIES")
    print("-" * 64)

    for index, column in enumerate(categorical, start=1):
        identifier = quote_identifier(column)

        rows = con.execute(
            f"""
            SELECT DISTINCT CAST({identifier} AS VARCHAR)
            FROM read_parquet('{train_path}')
            WHERE {identifier} IS NOT NULL
            ORDER BY 1
            """
        ).fetchall()

        vocabulary = [row[0] for row in rows if row[0] is not None]

        if not vocabulary:
            raise AssertionError(
                f"Categorical training feature has no observed values: {column}"
            )

        vocabularies[column] = vocabulary

        print(
            f"{index:02d}/{len(categorical)} "
            f"{column:<18} categories={len(vocabulary):>8,}"
        )

    return vocabularies


def load_split(
    con,
    split,
    categorical,
    numeric,
    vocabularies,
    train_origin,
    is_training,
):
    """Read a split in batches and construct compact model features."""
    path = BASE / f"{split}.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    expected_rows = EXPECTED_ROWS[split]
    path_sql = sql_path(path)

    print(f"\nSTEP: LOAD {split.upper()} FEATURES")
    print("-" * 64)

    categorical_sets = {
        column: set(vocabularies[column])
        for column in categorical
    }

    numeric_columns = numeric + ["transaction_elapsed_days"]

    numeric_matrix = np.empty(
        (expected_rows, len(numeric_columns)),
        dtype=np.float32,
    )

    categorical_codes = np.empty(
        (expected_rows, len(categorical)),
        dtype=np.int32,
    )

    labels = np.empty(expected_rows, dtype=np.int8)

    unseen_counts = {column: 0 for column in categorical}

    selected_columns = (
        categorical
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
        FROM read_parquet('{path_sql}')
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

        if end > expected_rows:
            raise AssertionError(
                f"{split}: more rows than expected"
            )

        # Numeric columns are stored in a compact float32 matrix.
        numeric_matrix[offset:end, :len(numeric)] = (
            chunk[numeric].to_numpy(dtype=np.float32, copy=True)
        )

        transaction_time = pd.to_numeric(
            chunk["TransactionDT"], errors="raise"
        ).to_numpy(dtype=np.float64)

        numeric_matrix[offset:end, -1] = (
            (transaction_time - train_origin) / 86400.0
        ).astype(np.float32)

        labels[offset:end] = chunk["isFraud"].to_numpy(
            dtype=np.int8
        )

        # Convert categorical values using the training vocabulary.
        for index, column in enumerate(categorical):
            values = chunk[column].astype("string")
            known_values = categorical_sets[column]

            # DuckDB/Pandas Boolean string conversion can change case.
            # Normalize only features whose training vocabulary is
            # exactly the Boolean strings "true" and "false".
            if set(vocabularies[column]) == {"true", "false"}:
                values = values.str.lower()

            if not is_training:
                unseen_mask = (
                    values.notna()
                    & ~values.isin(known_values)
                )
                unseen_counts[column] += int(unseen_mask.sum())

            codes = pd.Categorical(
                values,
                categories=vocabularies[column],
            ).codes

            categorical_codes[offset:end, index] = codes

        offset = end

        if batch_number % 5 == 0 or end == expected_rows:
            print(
                f"{split}: processed {end:,}/{expected_rows:,} rows"
            )

        del chunk

    if offset != expected_rows:
        raise AssertionError(
            f"{split}: expected {expected_rows:,} rows, loaded {offset:,}"
        )

    if not np.isin(labels, [0, 1]).all():
        raise AssertionError(f"{split}: target is not binary")

    fraud_count = int(labels.sum())

    if fraud_count != EXPECTED_FRAUD[split]:
        raise AssertionError(
            f"{split}: expected {EXPECTED_FRAUD[split]} fraud rows, "
            f"found {fraud_count}"
        )

    print(f"{split} rows:", offset)
    print(f"{split} fraud rows:", fraud_count)

    if not is_training:
        print(
            "Unseen validation category values:",
            sum(unseen_counts.values()),
        )

    print("\nConstructing pandas categorical columns...")

    boolean_columns = [
        column for column in categorical
        if set(vocabularies[column]) == {"true", "false"}
    ]

    if len(boolean_columns) != 12:
        raise AssertionError(
            f"Expected 12 Boolean categorical fields, found {len(boolean_columns)}"
        )

    if is_training:
        for column in boolean_columns:
            index = categorical.index(column)
            matched = int(np.count_nonzero(categorical_codes[:, index] >= 0))

            if matched == 0:
                raise AssertionError(
                    f"Boolean feature still entirely missing: {column}"
                )

            print(f"Verified Boolean feature {column}: {matched:,} matched rows")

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

    # Combine in the exact order defined by the frozen feature policy.
    features = pd.concat(
        [categorical_frame, numeric_frame],
        axis=1,
        copy=False,
    )

    expected_columns = (
        categorical + numeric + ["transaction_elapsed_days"]
    )

    if features.columns.tolist() != expected_columns:
        raise AssertionError(f"{split}: feature order mismatch")

    if features.shape != (expected_rows, 432):
        raise AssertionError(
            f"{split}: unexpected feature matrix shape {features.shape}"
        )

    del categorical_codes, numeric_matrix
    del categorical_frame, numeric_frame
    gc.collect()

    memory_status(f"{split} features constructed")

    return features, labels, unseen_counts


# ---------------------------------------------------------------------
# INITIAL VALIDATION
# ---------------------------------------------------------------------

if not POLICY_PATH.exists():
    raise FileNotFoundError(POLICY_PATH)

policy = json.loads(POLICY_PATH.read_text())

categorical = policy["features"]["categorical"]
numeric = policy["features"]["numeric"]
train_origin = int(
    policy["features"]["derived"][0]["train_min_TransactionDT"]
)

feature_columns = categorical + numeric + ["transaction_elapsed_days"]

if len(categorical) != 49:
    raise AssertionError("Expected 49 categorical features")

if len(numeric) != 382:
    raise AssertionError("Expected 382 numeric features")

if len(feature_columns) != 432:
    raise AssertionError("Expected 432 model inputs")

if "has_identity" not in feature_columns:
    raise AssertionError("has_identity is missing from model inputs")

if "V107" in feature_columns:
    raise AssertionError("V107 must remain excluded")

if xgb.__version__ != "3.5.0":
    raise RuntimeError(
        f"Expected XGBoost 3.5.0, found {xgb.__version__}"
    )

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
VOCAB_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
PREDICTION_PATH.parent.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=2")

train_path = sql_path(BASE / "train.parquet")

memory_status("start")

# ---------------------------------------------------------------------
# TRAINING-ONLY CATEGORY VOCABULARIES
# ---------------------------------------------------------------------

vocabularies = build_category_vocabularies(
    con,
    train_path,
    categorical,
)

# ---------------------------------------------------------------------
# LOAD TRAINING DATA
# ---------------------------------------------------------------------

X_train, y_train, _ = load_split(
    con=con,
    split="train",
    categorical=categorical,
    numeric=numeric,
    vocabularies=vocabularies,
    train_origin=train_origin,
    is_training=True,
)

# ---------------------------------------------------------------------
# LOAD VALIDATION DATA
# ---------------------------------------------------------------------

X_validation, y_validation, unseen_counts = load_split(
    con=con,
    split="validation",
    categorical=categorical,
    numeric=numeric,
    vocabularies=vocabularies,
    train_origin=train_origin,
    is_training=False,
)

print("\nSTEP 3: VERIFY MODEL MATRICES")
print("-" * 64)

print("Training matrix:", X_train.shape)
print("Validation matrix:", X_validation.shape)
print("Training fraud rate:", round(float(y_train.mean()), 6))
print("Validation fraud rate:", round(float(y_validation.mean()), 6))

if X_train.columns.tolist() != feature_columns:
    raise AssertionError("Training feature order differs from policy")

if X_validation.columns.tolist() != feature_columns:
    raise AssertionError("Validation feature order differs from policy")

if X_train.isna().sum().sum() == 0:
    print("Note: no missing values found in training matrix.")

if not np.isfinite(X_train[numeric_columns := numeric + [
    "transaction_elapsed_days"
]].to_numpy()).all() and not X_train[numeric_columns].isna().any().any():
    raise AssertionError("Unexpected non-finite numeric values")

memory_status("before XGBoost training")

# ---------------------------------------------------------------------
# FULL XGBOOST TRAINING
# ---------------------------------------------------------------------

print("\nSTEP 4: TRAIN FULL XGBOOST BASELINE")
print("-" * 64)

model = xgb.XGBClassifier(
    n_estimators=2400,
    max_depth=5,
    learning_rate=0.05,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    enable_categorical=True,
    max_cat_to_onehot=4,
    max_cat_threshold=32,
    max_bin=128,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    reg_alpha=0.0,
    scale_pos_weight=1.0,
    n_jobs=2,
    device="cpu",
    random_state=42,
    early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    verbosity=1,
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_validation, y_validation)],
    verbose=50,
)

print("\nTraining completed.")
print("Best iteration:", int(model.best_iteration))
print("Best validation aucpr:", float(model.best_score))

memory_status("after XGBoost training")

# Release the training matrix before validation prediction.
del X_train, y_train
gc.collect()

# ---------------------------------------------------------------------
# VALIDATION PREDICTIONS AND METRICS
# ---------------------------------------------------------------------

print("\nSTEP 5: VALIDATION EVALUATION")
print("-" * 64)

probabilities = model.predict_proba(X_validation)[:, 1]

if not np.isfinite(probabilities).all():
    raise AssertionError("Non-finite validation predictions")

average_precision = float(
    average_precision_score(y_validation, probabilities)
)

roc_auc = float(
    roc_auc_score(y_validation, probabilities)
)

validation_log_loss = float(
    log_loss(y_validation, probabilities, labels=[0, 1])
)

brier = float(
    brier_score_loss(y_validation, probabilities)
)

threshold = 0.5
predicted_labels = (probabilities >= threshold).astype(np.int8)

precision = float(
    precision_score(
        y_validation, predicted_labels, zero_division=0
    )
)

recall = float(
    recall_score(
        y_validation, predicted_labels, zero_division=0
    )
)

f1 = float(
    f1_score(
        y_validation, predicted_labels, zero_division=0
    )
)

confusion = confusion_matrix(
    y_validation,
    predicted_labels,
    labels=[0, 1],
).tolist()

print(f"Average Precision: {average_precision:.6f}")
print(f"ROC-AUC:           {roc_auc:.6f}")
print(f"Log Loss:          {validation_log_loss:.6f}")
print(f"Brier Score:       {brier:.6f}")
print(f"Precision @ 0.5:   {precision:.6f}")
print(f"Recall @ 0.5:      {recall:.6f}")
print(f"F1 @ 0.5:          {f1:.6f}")
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(confusion)

# ---------------------------------------------------------------------
# SAVE MODEL AND CATEGORY VOCABULARIES
# ---------------------------------------------------------------------

print("\nSTEP 6: SAVE MODEL AND ARTIFACTS")
print("-" * 64)

model.save_model(str(MODEL_PATH))

VOCAB_PATH.write_text(
    json.dumps(
        {
            "dataset": "IEEE-CIS Fraud Detection",
            "source_split": "train",
            "categorical_features": vocabularies,
        },
        indent=2,
    )
)

print("Model saved:", MODEL_PATH)
print("Category vocabularies saved:", VOCAB_PATH)

# ---------------------------------------------------------------------
# SAVE VALIDATION PREDICTIONS
# ---------------------------------------------------------------------

validation_path = sql_path(BASE / "validation.parquet")

validation_ids = con.execute(
    f"""
    SELECT TransactionID
    FROM read_parquet('{validation_path}')
    """
).fetchdf()["TransactionID"].to_numpy()

if len(validation_ids) != len(probabilities):
    raise AssertionError("Validation ID and prediction counts differ")

prediction_frame = pd.DataFrame({
    "TransactionID": validation_ids,
    "isFraud": y_validation,
    "fraud_probability": probabilities,
})

prediction_path_sql = sql_path(PREDICTION_PATH)

con.register("baseline_validation_predictions", prediction_frame)

con.execute(
    f"""
    COPY baseline_validation_predictions
    TO '{prediction_path_sql}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
    """
)

con.unregister("baseline_validation_predictions")

print("Validation predictions saved:", PREDICTION_PATH)

# ---------------------------------------------------------------------
# FEATURE IMPORTANCE AND EXPERIMENT REPORT
# ---------------------------------------------------------------------

importance_values = model.feature_importances_

top_features = sorted(
    zip(feature_columns, importance_values.tolist()),
    key=lambda item: item[1],
    reverse=True,
)[:30]

report = {
    "experiment": "IEEE-CIS XGBoost native categorical baseline",
    "status": "completed",
    "model": {
        "library": "xgboost",
        "version": xgb.__version__,
        "estimator": "XGBClassifier",
        "tree_method": "hist",
        "device": "cpu",
        "enable_categorical": True,
        "scale_pos_weight": 1.0,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "best_iteration": int(model.best_iteration),
        "best_validation_aucpr": float(model.best_score),
    },
    "categorical_normalization": {
        "method": "lowercase_boolean_string_values_before_category_matching",
        "boolean_features": [
            column for column in categorical
            if set(vocabularies[column]) == {"true", "false"}
        ],
        "verified_training_features": 12,
    },
    "data": {
        "training_rows": EXPECTED_ROWS["train"],
        "training_fraud_rows": EXPECTED_FRAUD["train"],
        "validation_rows": EXPECTED_ROWS["validation"],
        "validation_fraud_rows": EXPECTED_FRAUD["validation"],
        "categorical_features": len(categorical),
        "numeric_features": len(numeric),
        "derived_temporal_features": 1,
        "total_model_inputs": len(feature_columns),
        "train_timestamp_origin": train_origin,
    },
    "validation_metrics": {
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "log_loss": validation_log_loss,
        "brier_score": brier,
        "threshold_0_5": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix_tn_fp_fn_tp": confusion,
        },
    },
    "unseen_validation_categories": {
        "total": int(sum(unseen_counts.values())),
        "by_feature": unseen_counts,
        "handling": "mapped to missing; counted before mapping",
    },
    "top_30_feature_importance": [
        {"feature": name, "importance": float(value)}
        for name, value in top_features
    ],
    "artifacts": {
        "model": str(MODEL_PATH),
        "category_vocabularies": str(VOCAB_PATH),
        "validation_predictions": str(PREDICTION_PATH),
    },
    "leakage_controls": {
        "TransactionID_excluded": True,
        "TransactionDT_raw_excluded": True,
        "isFraud_excluded_from_features": True,
        "V107_excluded": True,
        "categorical_vocabularies_fit_on_train_only": True,
        "validation_used_for_early_stopping": True,
        "internal_test_accessed": False,
        "official_test_accessed": False,
    },
    "class_weighting": {
        "scale_pos_weight": 1.0,
        "resampling": "none",
        "purpose": "unweighted reference baseline",
    },
}

REPORT_PATH.write_text(json.dumps(report, indent=2))

print("Experiment report saved:", REPORT_PATH)

con.close()

print("\n" + "=" * 76)
print("IEEE-CIS FULL XGBOOST BASELINE COMPLETE")
print("=" * 76)
