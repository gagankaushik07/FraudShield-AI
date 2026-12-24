
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xgboost as xgb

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
# XGBOOST BASELINE - EXPERIMENT 05
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "dataset" / "processed" / "features"
MODEL_DIR = ROOT / "artifacts" / "checkpoints"
REPORT_DIR = ROOT / "research" / "experiments"
TEMP_DIR = ROOT / "logs" / "xgboost_temp"

TRAIN_FILE = FEATURE_DIR / "train_features.parquet"
VALIDATION_FILE = FEATURE_DIR / "validation_features.parquet"

MODEL_FILE = MODEL_DIR / "xgboost_eta_003.json"
REPORT_FILE = REPORT_DIR / "xgboost_eta_003_metrics.json"

BATCH_SIZE = 100_000
NTHREAD = 2
MAX_BIN = 128
MAX_ROUNDS = 500
EARLY_STOPPING_ROUNDS = 40

POSITIVE_CLASS_WEIGHT = 25.0
RANDOM_SEED = 42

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
# 1. FEATURE CONVERSION
# ============================================================

def extract_batch(batch):
    """Convert one Parquet batch to XGBoost-compatible arrays."""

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

            # A genuine historical gap is >= 1.
            # Zero therefore represents missing history.
            array = pc.fill_null(
                array,
                pa.scalar(0, type=array.type),
            )

        values = np.asarray(
            array.to_numpy(zero_copy_only=False),
            dtype=np.float32,
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values found in {name}"
            )

        if name in LOG1P_FEATURES:

            if np.any(values < 0):
                raise ValueError(
                    f"Negative values in log1p feature: {name}"
                )

            values = np.log1p(values)

        numeric[:, j] = values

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
            "Unknown or invalid transaction type found."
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
    ).astype(np.float32, copy=False)

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid target labels found.")

    return X, y


# ============================================================
# 2. PARQUET DATA ITERATOR
# ============================================================

class ParquetBatchIterator(xgb.DataIter):
    """Stream feature batches from Parquet into XGBoost."""

    def __init__(self, file_path, cache_prefix):

        self.file_path = Path(file_path)
        self.parquet = pq.ParquetFile(
            str(self.file_path)
        )

        self.batch_number = 0
        self.total_rows = 0

        super().__init__(
            cache_prefix=str(cache_prefix),
            release_data=True,
        )

        self.reset()

    def reset(self):
        """Restart reading from the first Parquet batch."""

        self.reader = iter(
            self.parquet.iter_batches(
                batch_size=BATCH_SIZE,
                columns=BATCH_COLUMNS,
            )
        )

        self.batch_number = 0
        self.total_rows = 0

    def next(self, input_data):
        """Supply the next batch to XGBoost."""

        try:
            batch = next(self.reader)
        except StopIteration:
            return False

        X, y = extract_batch(batch)

        input_data(
            data=X,
            label=y,
            feature_names=FEATURE_NAMES,
        )

        self.batch_number += 1
        self.total_rows += len(y)

        if self.batch_number % 10 == 0:
            print(
                f"{self.file_path.stem}: "
                f"{self.total_rows:,} rows streamed"
            )

        return True


# ============================================================
# 3. CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(y_true, predictions):

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    return {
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
        "true_negatives": int(matrix[0, 0]),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_positives": int(matrix[1, 1]),
        "confusion_matrix": matrix.tolist(),
    }


# ============================================================
# 4. MODEL EVALUATION
# ============================================================

def evaluate_model(model, dvalidation):

    print("\nSTEP 4: VALIDATION EVALUATION")
    print("-" * 65)

    all_targets = []

    parquet = pq.ParquetFile(VALIDATION_FILE)

    for batch_number, batch in enumerate(
        parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["isFraud"],
        ),
        start=1,
    ):

        y = batch.column(0).to_numpy(
            zero_copy_only=False
        ).astype(np.int8, copy=False)

        all_targets.append(y)

    y_true = np.concatenate(all_targets)

    # Model was trained using validation data for early stopping.
    # No test data is involved.
    probabilities = model.predict(dvalidation)

    if len(probabilities) != len(y_true):
        raise ValueError(
            "Prediction and validation row counts differ."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite predictions found.")

    if not np.unique(y_true).size == 2:
        raise ValueError(
            "Validation data must contain both classes."
        )

    print(f"Validation rows: {len(y_true):,}")
    print(f"Fraud transactions: {np.sum(y_true == 1):,}")
    print(
        f"Validation fraud rate: {np.mean(y_true):.6%}"
    )

    # --------------------------------------------------------
    # Ranking metrics
    # --------------------------------------------------------

    average_precision = average_precision_score(
        y_true,
        probabilities,
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities,
    )

    print("\nRANKING PERFORMANCE")
    print(
        f"Average Precision / PR-AUC: "
        f"{average_precision:.8f}"
    )
    print(f"ROC-AUC: {roc_auc:.8f}")

    # --------------------------------------------------------
    # F1 threshold optimization
    # --------------------------------------------------------

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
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

    best_predictions = (
        probabilities >= best_threshold
    ).astype(np.int8)

    best_metrics = calculate_metrics(
        y_true,
        best_predictions,
    )

    print("\nBEST F1 OPERATING POINT")
    print(f"Threshold: {best_threshold:.10f}")
    print(f"Precision: {best_metrics['precision']:.6f}")
    print(f"Recall: {best_metrics['recall']:.6f}")
    print(f"F1: {best_metrics['f1']:.6f}")
    print("Confusion matrix:")
    print(best_metrics["confusion_matrix"])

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

        predictions = (
            probabilities >= threshold
        ).astype(np.int8)

        result = calculate_metrics(
            y_true,
            predictions,
        )

        constrained[str(target_precision)] = {
            "required_precision": target_precision,
            "threshold": threshold,
            **result,
        }

        print(
            f"Required precision: {target_precision:.0%} | "
            f"Actual: {result['precision']:.4f} | "
            f"Recall: {result['recall']:.4f} | "
            f"F1: {result['f1']:.4f}"
        )

    # --------------------------------------------------------
    # Default probability threshold
    # --------------------------------------------------------

    default_predictions = (
        probabilities >= 0.5
    ).astype(np.int8)

    default_metrics = calculate_metrics(
        y_true,
        default_predictions,
    )

    return {
        "validation_rows": int(len(y_true)),
        "fraud_count": int(np.sum(y_true == 1)),
        "legitimate_count": int(np.sum(y_true == 0)),
        "fraud_rate": float(np.mean(y_true)),
        "average_precision": float(average_precision),
        "roc_auc": float(roc_auc),
        "best_f1_operating_point": {
            "threshold": best_threshold,
            **best_metrics,
        },
        "precision_constrained_operating_points": constrained,
        "default_0_5_threshold": default_metrics,
    }


# ============================================================
# 5. MAIN TRAINING PIPELINE
# ============================================================

def main():

    print("=" * 65)
    print("FRAUDSHIELD AI")
    print("XGBOOST LEARNING RATE EXPERIMENT - ETA 0.03")
    print("=" * 65)

    print("XGBoost version:", xgb.__version__)

    for path in [
        TRAIN_FILE,
        VALIDATION_FILE,
    ]:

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

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "device": "cpu",
        "max_depth": 5,
        "eta": 0.03,
        "max_bin": MAX_BIN,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "lambda": 1.0,
        "alpha": 0.0,
        "scale_pos_weight": POSITIVE_CLASS_WEIGHT,
        "nthread": NTHREAD,
        "seed": RANDOM_SEED,
        "verbosity": 1,
    }

    print("\nMODEL CONFIGURATION")
    for key, value in params.items():
        print(f"{key:25}: {value}")

    # --------------------------------------------------------
    # Create temporary external-memory cache
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory(
        prefix="fraudshield_xgb_",
        dir=str(TEMP_DIR),
    ) as temporary_directory:

        temp_root = Path(temporary_directory)

        train_iter = ParquetBatchIterator(
            TRAIN_FILE,
            temp_root / "train_cache",
        )

        print("\nSTEP 1: BUILDING TRAINING QUANTILE MATRIX")
        print("-" * 65)

        dtrain = xgb.ExtMemQuantileDMatrix(
            train_iter,
            max_bin=MAX_BIN,
            nthread=NTHREAD,
        )

        print("\nSTEP 2: BUILDING VALIDATION QUANTILE MATRIX")
        print("-" * 65)

        validation_iter = ParquetBatchIterator(
            VALIDATION_FILE,
            temp_root / "validation_cache",
        )

        dvalidation = xgb.ExtMemQuantileDMatrix(
            validation_iter,
            max_bin=MAX_BIN,
            nthread=NTHREAD,
            ref=dtrain,
        )

        # ----------------------------------------------------
        # Training with validation early stopping
        # ----------------------------------------------------

        print("\nSTEP 3: TRAINING XGBOOST")
        print("-" * 65)

        booster = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=MAX_ROUNDS,
            evals=[
                (dtrain, "train"),
                (dvalidation, "validation"),
            ],
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            maximize=True,
            verbose_eval=25,
        )

        best_iteration = int(
            booster.best_iteration
        )

        best_score = float(
            booster.best_score
        )

        print("\nEARLY STOPPING RESULTS")
        print("Best iteration:", best_iteration)
        print("Best validation XGBoost AUC-PR:", best_score)

        # xgb.train can retain trees after the best iteration.
        # Save only the best validation-selected tree range.
        best_model = booster[
            :best_iteration + 1
        ]

        # Save model while external-memory matrices are still alive.
        best_model.save_model(
            str(MODEL_FILE)
        )

        # ----------------------------------------------------
        # Evaluate best model on validation
        # ----------------------------------------------------

        metrics = evaluate_model(
            best_model,
            dvalidation,
        )

        # Gain-based feature importance
        importance_raw = best_model.get_score(
            importance_type="gain"
        )

        importance = sorted(
            [
                {
                    "feature": name,
                    "gain": float(value),
                }
                for name, value in importance_raw.items()
            ],
            key=lambda item: item["gain"],
            reverse=True,
        )

        print("\nTOP 15 FEATURES BY GAIN")
        print("-" * 65)

        for item in importance[:15]:
            print(
                f"{item['feature']:42} "
                f"{item['gain']:.6f}"
            )

        report = {
            "project": "FraudShield AI",
            "experiment": "XGBoost Learning Rate Experiment - Eta 0.03",
            "xgboost_version": xgb.__version__,
            "model_type": "XGBoost binary classification",
            "training": {
                "rows": pq.ParquetFile(str(TRAIN_FILE)).metadata.num_rows,
                "batch_size": BATCH_SIZE,
                "max_boosting_rounds": MAX_ROUNDS,
                "best_iteration": best_iteration,
                "best_xgboost_validation_aucpr": best_score,
                "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
                "scale_pos_weight": POSITIVE_CLASS_WEIGHT,
                "random_seed": RANDOM_SEED,
            },
            "parameters": params,
            "features": FEATURE_NAMES,
            "feature_transformations": {
                "historical_counts": "log1p",
                "historical_amounts": "log1p",
                "activity_gaps": "NULL to 0, then log1p",
                "prior_activity_flags": "Retained",
                "transaction_type": "One-hot encoded",
                "standard_scaling": "Not applied; tree-based model",
            },
            "validation_metrics": metrics,
            "top_feature_importance_gain": importance[:15],
            "test_dataset_used": False,
            "model_file": str(MODEL_FILE),
        }

        with open(REPORT_FILE, "w") as file:
            json.dump(report, file, indent=4)

        # Release XGBoost external-memory objects before the
        # temporary cache directory is removed.
        del dvalidation
        del dtrain
        del validation_iter
        del train_iter
        del best_model
        del booster

        import gc
        gc.collect()

    print("\n" + "=" * 65)
    print("XGBOOST ETA 0.03 COMPLETED")
    print("=" * 65)
    print("Model:", MODEL_FILE)
    print("Report:", REPORT_FILE)
    print("Test dataset used: False")


if __name__ == "__main__":
    main()