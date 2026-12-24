
import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# FRAUDSHIELD AI
# RANDOM FOREST BASELINE - EXPERIMENT 08
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "dataset" / "processed" / "features"
SAMPLE_DIR = ROOT / "dataset" / "processed" / "model_samples"
MODEL_DIR = ROOT / "artifacts" / "checkpoints"
REPORT_DIR = ROOT / "research" / "experiments"

TRAIN_FILE = SAMPLE_DIR / "rf_train_sample_1to50.parquet"
VALIDATION_FILE = FEATURE_DIR / "validation_features.parquet"

MODEL_FILE = MODEL_DIR / "random_forest_baseline.joblib"
REPORT_FILE = REPORT_DIR / "random_forest_baseline_metrics.json"

BATCH_SIZE = 50_000

RANDOM_SEED = 42

MODEL_PARAMS = {
    "n_estimators": 200,
    "max_depth": 18,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "bootstrap": True,
    "class_weight": None,
    "n_jobs": 2,
    "random_state": RANDOM_SEED,
}

NUMERIC_FEATURES = [
    "amount_log1p",
    "hour_of_day",
    "simulation_day",
    "hour_sin",
    "hour_cos",
    "sender_prev_out_count",
    "sender_prev_in_count",
    "sender_prev_out_amount",
    "sender_prev_in_amount",
    "sender_prev_avg_out_amount",
    "sender_prev_avg_in_amount",
    "sender_has_prior_activity",
    "sender_steps_since_last_activity",
    "receiver_prev_in_count",
    "receiver_prev_out_count",
    "receiver_prev_in_amount",
    "receiver_prev_out_amount",
    "receiver_prev_avg_in_amount",
    "receiver_prev_avg_out_amount",
    "receiver_has_prior_activity",
    "receiver_steps_since_last_activity",
]

TYPE_CATEGORIES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]

FEATURE_NAMES = (
    NUMERIC_FEATURES
    + [f"type_{value}" for value in TYPE_CATEGORIES]
)

GAP_FEATURES = {
    "sender_steps_since_last_activity",
    "receiver_steps_since_last_activity",
}

LOG1P_FEATURES = {
    "sender_prev_out_count",
    "sender_prev_in_count",
    "receiver_prev_in_count",
    "receiver_prev_out_count",
    "sender_prev_out_amount",
    "sender_prev_in_amount",
    "receiver_prev_in_amount",
    "receiver_prev_out_amount",
    "sender_prev_avg_out_amount",
    "sender_prev_avg_in_amount",
    "receiver_prev_avg_in_amount",
    "receiver_prev_avg_out_amount",
    "sender_steps_since_last_activity",
    "receiver_steps_since_last_activity",
}

BATCH_COLUMNS = [
    "isFraud",
    "type",
    *NUMERIC_FEATURES,
]


# ============================================================
# 1. FEATURE EXTRACTION
# ============================================================

def extract_batch(batch):

    n = batch.num_rows

    numeric = np.empty(
        (n, len(NUMERIC_FEATURES)),
        dtype=np.float32,
    )

    for j, name in enumerate(NUMERIC_FEATURES):

        array = batch.column(
            batch.schema.get_field_index(name)
        )

        if array.null_count:

            if name not in GAP_FEATURES:
                raise ValueError(
                    f"Unexpected NULL values in {name}"
                )

            array = pc.fill_null(
                array,
                pa.scalar(0, type=array.type),
            )

        values = np.asarray(
            array.to_numpy(zero_copy_only=False),
            dtype=np.float64,
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values found in {name}"
            )

        if name in LOG1P_FEATURES:

            if np.any(values < 0):
                raise ValueError(
                    f"Negative values found in {name}"
                )

            values = np.log1p(values)

        numeric[:, j] = values.astype(
            np.float32,
            copy=False,
        )

    # One-hot encode transaction type.
    type_array = batch.column(
        batch.schema.get_field_index("type")
    )

    if type_array.null_count:
        raise ValueError("NULL transaction type found.")

    categorical = np.empty(
        (n, len(TYPE_CATEGORIES)),
        dtype=np.float32,
    )

    for j, category in enumerate(TYPE_CATEGORIES):

        matches = pc.equal(
            type_array,
            category,
        ).to_numpy(zero_copy_only=False)

        categorical[:, j] = matches.astype(
            np.float32,
            copy=False,
        )

    if not np.all(categorical.sum(axis=1) == 1):
        raise ValueError(
            "Unknown or invalid transaction type encountered."
        )

    X = np.concatenate(
        [numeric, categorical],
        axis=1,
    )

    target_array = batch.column(
        batch.schema.get_field_index("isFraud")
    )

    if target_array.null_count:
        raise ValueError("NULL target labels found.")

    y = target_array.to_numpy(
        zero_copy_only=False
    ).astype(np.int8, copy=False)

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid target labels found.")

    return X, y


# ============================================================
# 2. LOAD TRAINING SAMPLE
# ============================================================

def load_training_sample():

    print("\nSTEP 1: LOADING RANDOM FOREST TRAINING SAMPLE")
    print("-" * 65)

    parquet = pq.ParquetFile(TRAIN_FILE)

    X_batches = []
    y_batches = []

    processed = 0

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=BATCH_COLUMNS,
    ):

        X, y = extract_batch(batch)

        X_batches.append(X)
        y_batches.append(y)

        processed += len(y)

        if processed % 50_000 == 0:
            print(f"Loaded: {processed:,} rows")

    X_train = np.concatenate(
        X_batches,
        axis=0,
    )

    y_train = np.concatenate(
        y_batches,
        axis=0,
    )

    fraud_count = int(np.sum(y_train == 1))
    legitimate_count = int(np.sum(y_train == 0))

    print(f"\nTraining rows: {len(y_train):,}")
    print(f"Fraud transactions: {fraud_count:,}")
    print(f"Legitimate transactions: {legitimate_count:,}")
    print(
        f"Fraud prevalence: "
        f"{np.mean(y_train):.6%}"
    )

    print(f"Feature matrix shape: {X_train.shape}")
    print(
        f"Feature matrix memory: "
        f"{X_train.nbytes / 1024**2:.2f} MB"
    )

    return X_train, y_train, fraud_count, legitimate_count


# ============================================================
# 3. TRAIN RANDOM FOREST
# ============================================================

def train_model(X_train, y_train):

    print("\nSTEP 2: TRAINING RANDOM FOREST")
    print("-" * 65)

    print("Model parameters:")

    for key, value in MODEL_PARAMS.items():
        print(f"{key:25}: {value}")

    model = RandomForestClassifier(
        **MODEL_PARAMS
    )

    model.fit(
        X_train,
        y_train,
    )

    print("\nRandom Forest training completed.")

    return model


# ============================================================
# 4. STREAM FULL VALIDATION DATASET
# ============================================================

def evaluate_validation(model):

    print("\nSTEP 3: VALIDATION EVALUATION")
    print("-" * 65)

    parquet = pq.ParquetFile(VALIDATION_FILE)

    all_targets = []
    all_scores = []

    processed = 0

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=BATCH_COLUMNS,
    ):

        X, y = extract_batch(batch)

        probabilities = model.predict_proba(X)[:, 1]

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Non-finite prediction probabilities found."
            )

        all_targets.append(y)
        all_scores.append(probabilities)

        processed += len(y)

        if processed % 200_000 < BATCH_SIZE:
            print(f"Evaluated: {processed:,} rows")

        del X

    y_true = np.concatenate(all_targets)
    y_score = np.concatenate(all_scores)

    if np.unique(y_true).size != 2:
        raise ValueError(
            "Validation must contain both classes."
        )

    average_precision = average_precision_score(
        y_true,
        y_score,
    )

    roc_auc = roc_auc_score(
        y_true,
        y_score,
    )

    print("\nRANKING PERFORMANCE")
    print(f"Average Precision / PR-AUC: {average_precision:.8f}")
    print(f"ROC-AUC: {roc_auc:.8f}")

    # --------------------------------------------------------
    # Best validation F1 threshold
    # --------------------------------------------------------

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        y_score,
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-12
        )
    )

    best_index = int(np.argmax(f1_values))

    best_threshold = float(
        thresholds[best_index]
    )

    predictions = (
        y_score >= best_threshold
    ).astype(np.int8)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    best_metrics = {
        "threshold": best_threshold,
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "true_negatives": int(cm[0, 0]),
        "false_positives": int(cm[0, 1]),
        "false_negatives": int(cm[1, 0]),
        "true_positives": int(cm[1, 1]),
        "confusion_matrix": cm.tolist(),
    }

    print("\nBEST F1 OPERATING POINT")
    print(f"Threshold: {best_threshold:.10f}")
    print(f"Precision: {best_metrics['precision']:.6f}")
    print(f"Recall: {best_metrics['recall']:.6f}")
    print(f"F1: {best_metrics['f1']:.6f}")
    print("Confusion matrix:")
    print(cm)

    # --------------------------------------------------------
    # Precision-constrained operating points
    # --------------------------------------------------------

    print("\nPRECISION-CONSTRAINED OPERATING POINTS")

    constrained = {}

    for target_precision in [0.01, 0.02, 0.05, 0.10]:

        eligible = np.flatnonzero(
            precision[:-1] >= target_precision
        )

        if len(eligible) == 0:

            print(
                f"No threshold achieved "
                f"{target_precision:.0%} precision"
            )

            continue

        selected = eligible[
            np.argmax(recall[eligible])
        ]

        threshold = float(
            thresholds[selected]
        )

        selected_predictions = (
            y_score >= threshold
        ).astype(np.int8)

        matrix = confusion_matrix(
            y_true,
            selected_predictions,
            labels=[0, 1],
        )

        result = {
            "required_precision": target_precision,
            "threshold": threshold,
            "precision": float(
                precision_score(
                    y_true,
                    selected_predictions,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_true,
                    selected_predictions,
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    y_true,
                    selected_predictions,
                    zero_division=0,
                )
            ),
            "false_positives": int(matrix[0, 1]),
            "true_positives": int(matrix[1, 1]),
            "false_negatives": int(matrix[1, 0]),
        }

        constrained[str(target_precision)] = result

        print(
            f"Required precision: {target_precision:.0%} | "
            f"Actual: {result['precision']:.4f} | "
            f"Recall: {result['recall']:.4f} | "
            f"F1: {result['f1']:.4f}"
        )

    # --------------------------------------------------------
    # Default threshold comparison
    # --------------------------------------------------------

    default_predictions = (
        y_score >= 0.5
    ).astype(np.int8)

    default_matrix = confusion_matrix(
        y_true,
        default_predictions,
        labels=[0, 1],
    )

    default_metrics = {
        "threshold": 0.5,
        "precision": float(
            precision_score(
                y_true,
                default_predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                default_predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                default_predictions,
                zero_division=0,
            )
        ),
        "confusion_matrix": default_matrix.tolist(),
    }

    return {
        "validation_rows": int(len(y_true)),
        "fraud_count": int(np.sum(y_true == 1)),
        "legitimate_count": int(np.sum(y_true == 0)),
        "fraud_prevalence": float(np.mean(y_true)),
        "average_precision": float(average_precision),
        "roc_auc": float(roc_auc),
        "best_f1_operating_point": best_metrics,
        "precision_constrained_operating_points": constrained,
        "default_0_5_threshold": default_metrics,
    }


# ============================================================
# 5. FEATURE IMPORTANCE
# ============================================================

def get_feature_importance(model):

    values = model.feature_importances_

    result = [
        {
            "feature": name,
            "importance": float(value),
        }
        for name, value in zip(
            FEATURE_NAMES,
            values,
        )
    ]

    return sorted(
        result,
        key=lambda item: item["importance"],
        reverse=True,
    )


# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("FRAUDSHIELD AI")
    print("RANDOM FOREST BASELINE - EXPERIMENT 08")
    print("=" * 65)

    print("scikit-learn version:", sklearn.__version__)

    for path in [TRAIN_FILE, VALIDATION_FILE]:

        if not path.exists():
            raise FileNotFoundError(path)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    X_train, y_train, fraud_count, legitimate_count = (
        load_training_sample()
    )

    model = train_model(
        X_train,
        y_train,
    )

    metrics = evaluate_validation(model)

    importance = get_feature_importance(model)

    print("\nTOP 15 FEATURES BY IMPURITY IMPORTANCE")
    print("-" * 65)

    for item in importance[:15]:

        print(
            f"{item['feature']:42} "
            f"{item['importance']:.8f}"
        )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    artifact = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "numeric_features": NUMERIC_FEATURES,
        "type_categories": TYPE_CATEGORIES,
        "gap_features": sorted(GAP_FEATURES),
        "log1p_features": sorted(LOG1P_FEATURES),
        "best_validation_threshold": (
            metrics["best_f1_operating_point"]["threshold"]
        ),
        "model_parameters": MODEL_PARAMS,
        "training_rows": int(len(y_train)),
        "training_fraud_count": fraud_count,
        "training_legitimate_count": legitimate_count,
        "model_type": "RandomForestClassifier",
    }

    joblib.dump(
        artifact,
        MODEL_FILE,
        compress=3,
    )

    # --------------------------------------------------------
    # Save experiment report
    # --------------------------------------------------------

    report = {
        "project": "FraudShield AI",
        "experiment": "Random Forest Baseline - Experiment 08",
        "model_type": "RandomForestClassifier",
        "sklearn_version": sklearn.__version__,
        "training": {
            "rows": int(len(y_train)),
            "fraud_count": fraud_count,
            "legitimate_count": legitimate_count,
            "fraud_prevalence": float(np.mean(y_train)),
            "negative_positive_ratio": (
                legitimate_count / fraud_count
            ),
            "sampling_method": "Deterministic hash sampling",
            "additional_class_weighting": False,
        },
        "parameters": MODEL_PARAMS,
        "features": FEATURE_NAMES,
        "transformations": {
            "historical_counts": "log1p",
            "historical_amounts": "log1p",
            "activity_gaps": "NULL to 0, then log1p",
            "prior_activity_flags": "Retained",
            "transaction_type": "One-hot encoded",
            "standard_scaling": "Not applied",
        },
        "validation_metrics": metrics,
        "feature_importance": importance,
        "sampling_warning": (
            "The training prevalence differs from the full "
            "training and validation prevalences. Raw predicted "
            "probabilities must not be interpreted as calibrated "
            "fraud probabilities without further calibration."
        ),
        "test_dataset_used": False,
        "model_file": str(MODEL_FILE),
    }

    with open(REPORT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("RANDOM FOREST BASELINE COMPLETED")
    print("=" * 65)

    print("Model:", MODEL_FILE)
    print("Report:", REPORT_FILE)
    print("Test dataset used: False")


if __name__ == "__main__":
    main()