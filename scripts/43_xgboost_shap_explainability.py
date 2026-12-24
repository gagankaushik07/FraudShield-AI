
from pathlib import Path
import json
import time
import gc

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xgboost as xgb


# ============================================================
# FRAUDSHIELD AI
# STEP 43 — XGBOOST TREE SHAP EXPLAINABILITY
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = (
    ROOT / "artifacts/checkpoints/xgboost_eta_005.json"
)

RANKED_FILE = (
    ROOT / "logs/hybrid_validation/"
    "validation_ranked_features.parquet"
)

PREDICTION_FILE = (
    ROOT / "artifacts/predictions/"
    "xgboost_validation_predictions.parquet"
)

OUTPUT_DIR = ROOT / "artifacts/explainability"

GLOBAL_FILE = (
    OUTPUT_DIR / "xgboost_eta005_global_shap.json"
)

LOCAL_FILE = (
    OUTPUT_DIR / "xgboost_eta005_top20_local_shap.json"
)

REPORT_FILE = (
    ROOT / "research/experiments/"
    "xgboost_eta005_explainability.json"
)

EXPECTED_ROWS = 943_289
EXPECTED_FEATURES = 26
EXPECTED_ROUNDS = 175

BATCH_SIZE = 50_000
TOP_LOCAL_EXAMPLES = 20
TOP_FEATURES_PER_DIRECTION = 5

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
    + [f"type_{category}" for category in TYPE_CATEGORIES]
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

INPUT_COLUMNS = [
    "edge_id",
    "type",
    *NUMERIC_FEATURES,
]


# ============================================================
# 1. LOAD MODEL
# ============================================================

def load_model():

    print("\nSTEP 1: LOADING XGBOOST MODEL")
    print("=" * 70)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    booster = xgb.Booster()
    booster.load_model(str(MODEL_FILE))

    if booster.num_features() != EXPECTED_FEATURES:
        raise RuntimeError("Model feature count mismatch.")

    if booster.num_boosted_rounds() != EXPECTED_ROUNDS:
        raise RuntimeError("Model boosting round count mismatch.")

    if booster.feature_names != FEATURE_NAMES:
        raise RuntimeError("Model feature ordering mismatch.")

    print(f"Model: {MODEL_FILE.name}")
    print(f"Boosted rounds: {booster.num_boosted_rounds()}")
    print(f"Features: {booster.num_features()}")
    print("Feature ordering: VERIFIED")

    return booster


# ============================================================
# 2. REPRODUCE ORIGINAL FEATURE TRANSFORMATION
# ============================================================

def extract_features(batch):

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
                    f"Unexpected NULL in {name}"
                )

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
                f"Non-finite values in {name}"
            )

        if name in LOG1P_FEATURES:

            if np.any(values < 0):
                raise ValueError(
                    f"Negative value in log1p feature {name}"
                )

            values = np.log1p(values)

        numeric[:, j] = values

    type_array = batch.column(
        batch.schema.get_field_index("type")
    )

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
        raise ValueError("Invalid transaction category.")

    X = np.concatenate(
        [numeric, categorical],
        axis=1,
    )

    if X.shape != (n, EXPECTED_FEATURES):
        raise RuntimeError("Feature shape mismatch.")

    if not np.isfinite(X).all():
        raise ValueError("Non-finite input features.")

    return X


# ============================================================
# 3. LOAD VALIDATION PREDICTION INDEX
# ============================================================

def load_prediction_index():

    print("\nSTEP 2: VERIFYING VALIDATION PREDICTION INDEX")
    print("=" * 70)

    prediction_table = pq.read_table(
        PREDICTION_FILE,
        columns=[
            "edge_id",
            "step",
            "isFraud",
            "xgb_eta005_probability",
        ],
    )

    edge_ids = prediction_table["edge_id"].to_numpy(
        zero_copy_only=False
    ).astype(np.int64)

    steps = prediction_table["step"].to_numpy(
        zero_copy_only=False
    ).astype(np.int32)

    labels = prediction_table["isFraud"].to_numpy(
        zero_copy_only=False
    ).astype(np.int8)

    probabilities = prediction_table[
        "xgb_eta005_probability"
    ].to_numpy(
        zero_copy_only=False
    ).astype(np.float64)

    if len(edge_ids) != EXPECTED_ROWS:
        raise RuntimeError("Prediction row count mismatch.")

    if not np.array_equal(
        edge_ids,
        np.arange(EXPECTED_ROWS, dtype=np.int64),
    ):
        raise RuntimeError(
            "Prediction edge IDs are not sequential."
        )

    if not np.isfinite(probabilities).all():
        raise RuntimeError("Non-finite prediction scores.")

    if not np.isin(labels, [0, 1]).all():
        raise RuntimeError("Invalid validation labels.")

    # Select the 20 highest-risk validation examples.
    top_indices = np.argpartition(
        probabilities,
        -TOP_LOCAL_EXAMPLES,
    )[-TOP_LOCAL_EXAMPLES:]

    top_indices = top_indices[
        np.argsort(
            probabilities[top_indices]
        )[::-1]
    ]

    local_targets = {}

    for index in top_indices:

        edge_id = int(edge_ids[index])

        local_targets[edge_id] = {
            "edge_id": edge_id,
            "step": int(steps[index]),
            "true_label": int(labels[index]),
            "predicted_probability": float(
                probabilities[index]
            ),
        }

    print(f"Validation rows: {len(edge_ids):,}")
    print(f"Fraud cases: {int(labels.sum()):,}")
    print(f"Local examples selected: {len(local_targets)}")
    print("Prediction ID index: PASS")

    return probabilities, labels, local_targets


# ============================================================
# 4. CALCULATE TREE SHAP CONTRIBUTIONS
# ============================================================

def calculate_shap(booster, expected_probabilities, expected_labels, local_targets):

    print("\nSTEP 3: CALCULATING TREE SHAP CONTRIBUTIONS")
    print("=" * 70)

    parquet = pq.ParquetFile(RANKED_FILE)

    if parquet.metadata.num_rows != EXPECTED_ROWS:
        raise RuntimeError(
            "Ranked validation dataset size mismatch."
        )

    sum_abs = np.zeros(
        EXPECTED_FEATURES,
        dtype=np.float64,
    )

    sum_signed = np.zeros(
        EXPECTED_FEATURES,
        dtype=np.float64,
    )

    sum_squared = np.zeros(
        EXPECTED_FEATURES,
        dtype=np.float64,
    )

    local_results = {}

    cursor = 0
    previous_id = -1
    max_prediction_difference = 0.0
    max_additivity_error = 0.0

    started = time.perf_counter()

    local_ids = set(local_targets.keys())

    for batch_number, batch in enumerate(
        parquet.iter_batches(
            columns=INPUT_COLUMNS + ["isFraud", "step"],
            batch_size=BATCH_SIZE,
        ),
        start=1,
    ):

        count = batch.num_rows
        end = cursor + count

        ids = batch.column(
            batch.schema.get_field_index("edge_id")
        ).to_numpy(
            zero_copy_only=False
        ).astype(np.int64, copy=False)

        if len(ids) and (
            ids[0] <= previous_id
            or np.any(np.diff(ids) <= 0)
        ):
            raise RuntimeError(
                "Ranked edge IDs are not strictly increasing."
            )

        if ids[-1] >= EXPECTED_ROWS:
            raise RuntimeError("Invalid validation edge ID.")

        previous_id = int(ids[-1])

        labels = batch.column(
            batch.schema.get_field_index("isFraud")
        ).to_numpy(
            zero_copy_only=False
        ).astype(np.int8, copy=False)

        if not np.array_equal(
            labels,
            expected_labels[ids],
        ):
            raise RuntimeError(
                "Validation labels do not match prediction index."
            )

        X = extract_features(batch)

        dmatrix = xgb.DMatrix(
            X,
            feature_names=FEATURE_NAMES,
        )

        # Reproduce model probabilities.
        reproduced = booster.predict(
            dmatrix,
            iteration_range=(0, EXPECTED_ROUNDS),
        )

        difference = np.max(
            np.abs(
                reproduced.astype(np.float64)
                - expected_probabilities[ids]
            )
        )

        max_prediction_difference = max(
            max_prediction_difference,
            float(difference),
        )

        if difference > 1e-6:
            raise RuntimeError(
                "SHAP input preprocessing does not reproduce "
                "the saved XGBoost predictions."
            )

        # Native exact tree SHAP contributions.
        contributions = booster.predict(
            dmatrix,
            pred_contribs=True,
            approx_contribs=False,
            iteration_range=(0, EXPECTED_ROUNDS),
        )

        if contributions.shape != (
            count,
            EXPECTED_FEATURES + 1,
        ):
            raise RuntimeError(
                "Unexpected SHAP contribution shape."
            )

        if not np.isfinite(contributions).all():
            raise RuntimeError(
                "Non-finite SHAP contribution."
            )

        # Verify SHAP additivity against raw model margin.
        if cursor == 0:

            margins = booster.predict(
                dmatrix,
                output_margin=True,
                iteration_range=(0, EXPECTED_ROUNDS),
            )

            reconstructed = contributions.sum(axis=1)

            additivity_error = np.max(
                np.abs(
                    reconstructed - margins
                )
            )

            max_additivity_error = float(
                additivity_error
            )

            if additivity_error > 1e-4:
                raise RuntimeError(
                    "SHAP additive consistency check failed."
                )

            print(
                f"Initial batch SHAP additivity error: "
                f"{additivity_error:.8f}"
            )

        # Exclude the final bias contribution.
        feature_contributions = contributions[
            :, :EXPECTED_FEATURES
        ].astype(np.float64)

        sum_abs += np.abs(
            feature_contributions
        ).sum(axis=0)

        sum_signed += feature_contributions.sum(axis=0)

        sum_squared += np.square(
            feature_contributions
        ).sum(axis=0)

        # Store individual explanations for top-risk examples.
        for row_position, edge_id in enumerate(ids):

            edge_id = int(edge_id)

            if edge_id not in local_ids:
                continue

            values = feature_contributions[
                row_position
            ]

            top_positive = np.argsort(
                values
            )[-TOP_FEATURES_PER_DIRECTION:][::-1]

            top_negative = np.argsort(
                values
            )[:TOP_FEATURES_PER_DIRECTION]

            metadata = local_targets[edge_id]

            local_results[str(edge_id)] = {
                **metadata,

                "raw_model_margin": float(
                    contributions[row_position, :].sum()
                ),

                "mean_baseline_value": float(
                    contributions[row_position, -1]
                ),

                "top_positive_contributions": [
                    {
                        "feature": FEATURE_NAMES[int(index)],
                        "shap_value": float(values[index]),
                    }
                    for index in top_positive
                    if values[index] > 0
                ],

                "top_negative_contributions": [
                    {
                        "feature": FEATURE_NAMES[int(index)],
                        "shap_value": float(values[index]),
                    }
                    for index in top_negative
                    if values[index] < 0
                ],
            }

        cursor = end

        if batch_number % 5 == 0 or cursor == EXPECTED_ROWS:

            print(
                f"SHAP batches: {batch_number} | "
                f"Rows processed: {cursor:,}/{EXPECTED_ROWS:,}"
            )

        del X, dmatrix, contributions
        gc.collect()

    if cursor != EXPECTED_ROWS:
        raise RuntimeError("Incomplete SHAP evaluation.")

    if len(local_results) != TOP_LOCAL_EXAMPLES:
        raise RuntimeError(
            f"Expected {TOP_LOCAL_EXAMPLES} explanations, "
            f"generated {len(local_results)}."
        )

    elapsed = time.perf_counter() - started

    mean_absolute = sum_abs / cursor
    mean_signed = sum_signed / cursor

    mean_squared = sum_squared / cursor
    std_deviation = np.sqrt(
        np.maximum(
            mean_squared - mean_signed**2,
            0,
        )
    )

    importance = []

    for i, name in enumerate(FEATURE_NAMES):

        importance.append({
            "feature": name,
            "mean_absolute_shap": float(mean_absolute[i]),
            "mean_signed_shap": float(mean_signed[i]),
            "shap_standard_deviation": float(std_deviation[i]),
        })

    importance.sort(
        key=lambda item: item["mean_absolute_shap"],
        reverse=True,
    )

    print("\nSHAP SUMMARY")
    print("-" * 70)
    print(f"Rows processed: {cursor:,}")
    print(f"Features explained: {EXPECTED_FEATURES}")
    print(f"Local explanations: {len(local_results)}")
    print(f"Maximum prediction difference: {max_prediction_difference:.10f}")
    print(f"SHAP additivity error: {max_additivity_error:.10f}")
    print(f"Elapsed seconds: {elapsed:.2f}")

    return {
        "feature_importance": importance,
        "local_explanations": local_results,
        "rows_processed": cursor,
        "elapsed_seconds": elapsed,
        "max_prediction_difference": max_prediction_difference,
        "max_additivity_error": max_additivity_error,
    }


# ============================================================
# 5. SAVE EXPLAINABILITY ARTIFACTS
# ============================================================

def save_results(results):

    print("\nSTEP 4: SAVING SHAP EXPLANATIONS")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    GLOBAL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    global_report = {
        "project": "FraudShield AI",
        "model": "XGBoost eta 0.05",
        "method": "Native XGBoost TreeSHAP",
        "explanation_dataset": "Validation",
        "rows_explained": results["rows_processed"],
        "feature_count": EXPECTED_FEATURES,
        "feature_importance": results["feature_importance"],
        "prediction_reproduction_max_difference": (
            results["max_prediction_difference"]
        ),
        "shap_additivity_max_error": (
            results["max_additivity_error"]
        ),
        "test_data_used": False,
        "interpretation": (
            "Mean absolute SHAP measures average contribution magnitude. "
            "Mean signed SHAP shows the average direction in raw model-margin space."
        ),
    }

    with GLOBAL_FILE.open("w") as f:
        json.dump(
            global_report,
            f,
            indent=2,
        )

    local_report = {
        "project": "FraudShield AI",
        "model": "XGBoost eta 0.05",
        "method": "Native XGBoost TreeSHAP",
        "example_selection": (
            "Twenty highest predicted-risk validation transactions."
        ),
        "examples": list(
            results["local_explanations"].values()
        ),
        "test_data_used": False,
        "interpretation": (
            "Positive SHAP values increase the model's raw fraud score; "
            "negative values decrease it. These are model explanations, "
            "not causal explanations."
        ),
    }

    with LOCAL_FILE.open("w") as f:
        json.dump(
            local_report,
            f,
            indent=2,
        )

    experiment_report = {
        "project": "FraudShield AI",
        "experiment": "XGBoost global and local explainability",
        "model_checkpoint": str(
            MODEL_FILE.relative_to(ROOT)
        ),
        "method": "Native XGBoost TreeSHAP",
        "rows_explained": results["rows_processed"],
        "top_10_features": results["feature_importance"][:10],
        "global_shap_file": str(
            GLOBAL_FILE.relative_to(ROOT)
        ),
        "local_shap_file": str(
            LOCAL_FILE.relative_to(ROOT)
        ),
        "prediction_reproduction_max_difference": (
            results["max_prediction_difference"]
        ),
        "shap_additivity_max_error": (
            results["max_additivity_error"]
        ),
        "test_data_used": False,
    }

    with REPORT_FILE.open("w") as f:
        json.dump(
            experiment_report,
            f,
            indent=2,
        )

    print(f"Global SHAP: {GLOBAL_FILE.relative_to(ROOT)}")
    print(f"Local SHAP: {LOCAL_FILE.relative_to(ROOT)}")
    print(f"Experiment report: {REPORT_FILE.relative_to(ROOT)}")

    print("Explainability artifacts saved: PASS")


# ============================================================
# 6. DISPLAY TOP FEATURES
# ============================================================

def display_top_features(importance):

    print("\nTOP 15 GLOBAL SHAP FEATURES")
    print("=" * 85)

    print(
        f"{'Rank':<7}"
        f"{'Feature':<40}"
        f"{'Mean |SHAP|':>16}"
        f"{'Mean Signed SHAP':>20}"
    )

    print("-" * 85)

    for rank, item in enumerate(
        importance[:15],
        start=1,
    ):

        print(
            f"{rank:<7}"
            f"{item['feature']:<40}"
            f"{item['mean_absolute_shap']:>16.6f}"
            f"{item['mean_signed_shap']:>20.6f}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("FRAUDSHIELD AI")
    print("XGBOOST TREE SHAP EXPLAINABILITY")
    print("=" * 75)

    start_time = time.perf_counter()

    for path in [
        MODEL_FILE,
        RANKED_FILE,
        PREDICTION_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    booster = load_model()

    (
        expected_probabilities,
        expected_labels,
        local_targets,
    ) = load_prediction_index()

    results = calculate_shap(
        booster,
        expected_probabilities,
        expected_labels,
        local_targets,
    )

    display_top_features(
        results["feature_importance"]
    )

    save_results(results)

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 75)
    print("XGBOOST SHAP EXPLAINABILITY COMPLETE")
    print("=" * 75)

    print(f"Validation rows explained: {results['rows_processed']:,}")
    print(f"Features explained: {EXPECTED_FEATURES}")
    print(f"Local explanations: {len(results['local_explanations'])}")
    print(f"Total elapsed seconds: {elapsed:.2f}")
    print("Prediction reproduction: PASS")
    print("SHAP additivity: PASS")
    print("Test data used: NO")


if __name__ == "__main__":
    main()
