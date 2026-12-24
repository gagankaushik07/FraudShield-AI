from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Literal

import duckdb
import joblib
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "artifacts/checkpoints/xgboost_eta_005.json"
CALIBRATOR_PATH = ROOT / "artifacts/calibration/xgboost_eta005_platt.joblib"

TEST_PREDICTIONS_PATH = (
    ROOT / "artifacts/predictions/xgboost_eta005_final_test_predictions.parquet"
)

FINAL_TEST_REPORT_PATH = (
    ROOT / "research/experiments/xgboost_eta005_final_test_metrics.json"
)

GLOBAL_SHAP_PATH = (
    ROOT / "artifacts/explainability/xgboost_eta005_global_shap.json"
)

LOCAL_SHAP_PATH = (
    ROOT / "artifacts/explainability/xgboost_eta005_top20_local_shap.json"
)


# ============================================================
# MODEL FEATURE CONTRACT
# The feature order must match the trained XGBoost model.
# ============================================================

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

FEATURE_NAMES = NUMERIC_FEATURES + [
    f"type_{transaction_type}" for transaction_type in TYPE_CATEGORIES
]


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="FraudShield AI API",
    description=(
        "Financial transaction fraud intelligence API. "
        "Provides model evaluation, transaction predictions, "
        "SHAP explainability, and model scoring."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# COMMON HELPERS
# ============================================================

def read_json_file(path: Path) -> dict:
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Required artifact is missing: {path.name}",
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Invalid JSON artifact: {path.name}",
        ) from exc

    if not isinstance(data, dict):
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected JSON structure in: {path.name}",
        )

    return data


def require_file(path: Path) -> None:
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Required artifact is unavailable: {path.name}",
        )


def get_frozen_threshold() -> tuple[float, dict]:
    report = read_json_file(FINAL_TEST_REPORT_PATH)
    policy = report.get("threshold_policy", {})

    threshold = policy.get("threshold")
    if threshold is None:
        raise HTTPException(
            status_code=500,
            detail="Frozen decision threshold is missing from the test report.",
        )

    return float(threshold), policy


@lru_cache(maxsize=1)
def load_xgboost_model() -> xgb.Booster:
    require_file(MODEL_PATH)

    booster = xgb.Booster()
    booster.load_model(str(MODEL_PATH))

    loaded_names = booster.feature_names
    if loaded_names is not None and loaded_names != FEATURE_NAMES:
        raise RuntimeError(
            "XGBoost feature ordering does not match the API feature contract."
        )

    return booster


@lru_cache(maxsize=1)
def load_platt_calibrator():
    require_file(CALIBRATOR_PATH)
    calibrator = joblib.load(CALIBRATOR_PATH)

    if not hasattr(calibrator, "predict_proba"):
        raise RuntimeError("The saved calibrator has no predict_proba method.")

    if getattr(calibrator, "n_features_in_", 1) != 1:
        raise RuntimeError(
            "Expected a Platt calibrator fitted on one model-score input."
        )

    return calibrator


def query_test_predictions(
    sql: str,
    parameters: list,
) -> tuple[list[str], list[tuple]]:
    require_file(TEST_PREDICTIONS_PATH)

    connection = duckdb.connect(database=":memory:")
    try:
        cursor = connection.execute(sql, parameters)
        column_names = [column[0] for column in cursor.description]
        rows = cursor.fetchall()
        return column_names, rows
    finally:
        connection.close()


# ============================================================
# REQUEST SCHEMA FOR NEW TRANSACTION SCORING
# ============================================================

class TransactionScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_type: Literal[
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER",
    ]

    features: dict[str, float] = Field(
        description=(
            "Exactly the 21 numeric model features, in model-ready form. "
            "Apply the same feature engineering and transformations used "
            "by scripts/20_train_xgboost_baseline.py before submitting them."
        )
    )

    @model_validator(mode="after")
    def validate_feature_contract(self):
        supplied = set(self.features.keys())
        required = set(NUMERIC_FEATURES)

        missing = sorted(required - supplied)
        extra = sorted(supplied - required)

        if missing or extra:
            raise ValueError(
                f"Feature contract mismatch. Missing: {missing}; extra: {extra}"
            )

        invalid = [
            name
            for name, value in self.features.items()
            if not math.isfinite(value)
        ]

        if invalid:
            raise ValueError(
                f"Feature values must be finite numbers. Invalid: {invalid}"
            )

        return self


# ============================================================
# ROOT AND HEALTH
# ============================================================

@app.get("/", tags=["System"])
def root():
    return {
        "project": "FraudShield AI",
        "service": "FraudShield AI API",
        "version": app.version,
        "status": "running",
        "documentation": "/docs",
        "health": "/api/health",
    }


@app.get("/api/health", tags=["System"])
def health_check():
    assets = {
        "xgboost_model": MODEL_PATH,
        "platt_calibrator": CALIBRATOR_PATH,
        "test_predictions": TEST_PREDICTIONS_PATH,
        "final_test_report": FINAL_TEST_REPORT_PATH,
        "global_shap": GLOBAL_SHAP_PATH,
        "local_shap": LOCAL_SHAP_PATH,
    }

    asset_status = {
        name: path.is_file()
        for name, path in assets.items()
    }

    return {
        "status": "healthy" if all(asset_status.values()) else "degraded",
        "project": "FraudShield AI",
        "assets": asset_status,
    }


# ============================================================
# MODEL INFORMATION AND EVALUATION
# ============================================================

@app.get("/api/v1/model", tags=["Model"])
def model_information():
    report = read_json_file(FINAL_TEST_REPORT_PATH)

    return {
        "project": report.get("project", "FraudShield AI"),
        "selected_model": report.get("selected_model"),
        "model_checkpoint": report.get("model_checkpoint"),
        "boosted_rounds": report.get("boosted_rounds"),
        "calibrator": report.get("calibrator"),
        "calibration_parameters": report.get("calibration_parameters"),
        "threshold_policy": report.get("threshold_policy"),
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
    }


@app.get("/api/v1/overview", tags=["Evaluation"])
def evaluation_overview():
    report = read_json_file(FINAL_TEST_REPORT_PATH)

    return {
        "project": report.get("project"),
        "experiment": report.get("experiment"),
        "selected_model": report.get("selected_model"),
        "prediction_rows": report.get("prediction_rows"),
        "inference_seconds": report.get("inference_seconds"),
        "test_metrics": report.get("test_metrics", {}),
        "threshold_policy": report.get("threshold_policy", {}),
        "test_data_policy": report.get("test_data_policy", {}),
        "limitations": report.get("limitations", []),
    }


@app.get("/api/v1/metrics", tags=["Evaluation"])
def final_test_metrics():
    report = read_json_file(FINAL_TEST_REPORT_PATH)

    return {
        "test_metrics": report.get("test_metrics", {}),
        "threshold_policy": report.get("threshold_policy", {}),
        "test_data_policy": report.get("test_data_policy", {}),
    }


# ============================================================
# SHAP EXPLAINABILITY
# ============================================================

@app.get("/api/v1/explainability/global", tags=["Explainability"])
def global_explainability():
    return read_json_file(GLOBAL_SHAP_PATH)


@app.get("/api/v1/explainability/local", tags=["Explainability"])
def local_explainability(
    limit: int = Query(default=20, ge=1, le=20),
    min_probability: float = Query(default=0.0, ge=0.0, le=1.0),
):
    data = read_json_file(LOCAL_SHAP_PATH)
    examples = data.get("examples", [])

    filtered = [
        example
        for example in examples
        if float(example.get("predicted_probability", 0.0))
        >= min_probability
    ]

    return {
        "model": data.get("model"),
        "method": data.get("method"),
        "example_selection": data.get("example_selection"),
        "test_data_used": data.get("test_data_used"),
        "count": min(len(filtered), limit),
        "examples": filtered[:limit],
        "interpretation": data.get("interpretation"),
    }


# ============================================================
# TEST PREDICTION EXPLORER
# These are retrospective test-set records, not live transactions.
# ============================================================

@app.get("/api/v1/transactions", tags=["Transactions"])
def list_test_transactions(
    limit: int = Query(default=50, ge=1, le=500),
    step: int | None = Query(default=None, ge=1),
    min_probability: float | None = Query(default=None, ge=0.0, le=1.0),
    max_probability: float | None = Query(default=None, ge=0.0, le=1.0),
    flagged_only: bool = Query(default=False),
):
    if (
        min_probability is not None
        and max_probability is not None
        and min_probability > max_probability
    ):
        raise HTTPException(
            status_code=422,
            detail="min_probability cannot exceed max_probability.",
        )

    where_clauses = ["TRUE"]
    parameters: list = [str(TEST_PREDICTIONS_PATH)]

    if step is not None:
        where_clauses.append("step = ?")
        parameters.append(step)

    if min_probability is not None:
        where_clauses.append("calibrated_probability >= ?")
        parameters.append(min_probability)

    if max_probability is not None:
        where_clauses.append("calibrated_probability <= ?")
        parameters.append(max_probability)

    if flagged_only:
        where_clauses.append("frozen_threshold_prediction = 1")

    parameters.append(limit)

    sql = f"""
        SELECT
            test_row_index,
            step,
            isFraud AS actual_label,
            xgb_eta005_probability AS raw_probability,
            calibrated_probability,
            frozen_threshold_prediction AS flagged
        FROM read_parquet(?)
        WHERE {" AND ".join(where_clauses)}
        ORDER BY calibrated_probability DESC, test_row_index ASC
        LIMIT ?
    """

    column_names, rows = query_test_predictions(sql, parameters)
    records = [dict(zip(column_names, row)) for row in rows]

    return {
        "dataset": "final_test",
        "count": len(records),
        "limit": limit,
        "filters": {
            "step": step,
            "min_probability": min_probability,
            "max_probability": max_probability,
            "flagged_only": flagged_only,
        },
        "records": records,
        "label_note": (
            "actual_label is the known synthetic dataset label for retrospective "
            "evaluation. It is not available for a genuinely new transaction."
        ),
    }


@app.get("/api/v1/transactions/{test_row_index}", tags=["Transactions"])
def get_test_transaction(test_row_index: int):
    sql = """
        SELECT
            test_row_index,
            step,
            isFraud AS actual_label,
            xgb_eta005_probability AS raw_probability,
            calibrated_probability,
            frozen_threshold_prediction AS flagged
        FROM read_parquet(?)
        WHERE test_row_index = ?
        LIMIT 1
    """

    column_names, rows = query_test_predictions(
        sql,
        [str(TEST_PREDICTIONS_PATH), test_row_index],
    )

    if not rows:
        raise HTTPException(
            status_code=404,
            detail=f"Test row {test_row_index} was not found.",
        )

    return dict(zip(column_names, rows[0]))


# ============================================================
# NEW TRANSACTION SCORING
#
# Input values must already be engineered and transformed using
# the exact training preprocessing contract.
# ============================================================

@app.post("/api/v1/score", tags=["Scoring"])
def score_transaction(request: TransactionScoreRequest):
    try:
        booster = load_xgboost_model()
        calibrator = load_platt_calibrator()
        threshold, threshold_policy = get_frozen_threshold()

        numeric_values = [
            float(request.features[name])
            for name in NUMERIC_FEATURES
        ]

        type_values = [
            1.0 if request.transaction_type == category else 0.0
            for category in TYPE_CATEGORIES
        ]

        model_values = np.asarray(
            [numeric_values + type_values],
            dtype=np.float32,
        )

        dmatrix = xgb.DMatrix(
            model_values,
            feature_names=FEATURE_NAMES,
        )

        raw_probability = float(booster.predict(dmatrix)[0])

        # Match the exact Platt calibration transformation from Step 41.
        epsilon = 1e-7
        clipped_probability = float(
            np.clip(raw_probability, epsilon, 1.0 - epsilon)
        )

        probability_logit = math.log(
            clipped_probability / (1.0 - clipped_probability)
        )

        calibration_input = np.asarray(
            [[probability_logit]],
            dtype=np.float64,
        )

        calibrated_array = calibrator.predict_proba(calibration_input)

        positive_class_indices = np.where(
            np.asarray(calibrator.classes_) == 1
        )[0]

        if len(positive_class_indices) != 1:
            raise RuntimeError(
                "Could not identify the positive class in the calibrator."
            )

        calibrated_probability = float(
            calibrated_array[0, positive_class_indices[0]]
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Transaction scoring failed: {type(exc).__name__}: {exc}",
        ) from exc

    flagged = calibrated_probability >= threshold

    return {
        "model": "XGBoost eta=0.05",
        "calibration": "Platt scaling",
        "transaction_type": request.transaction_type,
        "raw_probability": raw_probability,
        "calibrated_probability": calibrated_probability,
        "frozen_threshold": threshold,
        "threshold_source": threshold_policy.get("source"),
        "flagged": flagged,
        "decision": "FLAGGED_FOR_REVIEW" if flagged else "NOT_FLAGGED",
        "input_contract": (
            "The 21 numeric inputs must already be engineered and transformed "
            "exactly as in scripts/20_train_xgboost_baseline.py. "
            "Transaction type is one-hot encoded by the API."
        ),
        "warning": (
            "This endpoint scores supplied model-ready features. It does not "
            "calculate account history or temporal features from raw banking "
            "events, and it is not a production banking integration."
        ),
    }


# ============================================================
# TEMPORAL GRAPH INTELLIGENCE
# Validation-only graph explorer.
# Prediction artifacts are aligned using exact edge_id joins.
# ============================================================

GRAPH_EDGE_PATH = (
    ROOT / "dataset/processed/graph/edges/validation_edges.parquet"
)

GRAPH_XGB_PATH = (
    ROOT / "artifacts/predictions/xgboost_validation_predictions.parquet"
)

GRAPH_CALIBRATED_PATH = (
    ROOT / "artifacts/predictions/xgboost_eta005_calibrated_validation.parquet"
)

GRAPH_SAGE_PATH = (
    ROOT / "artifacts/predictions/temporal_graphsage_validation_predictions.parquet"
)

GRAPH_XGB_THRESHOLD = 0.3937314150659141
GRAPH_SAGE_THRESHOLD = 0.97526294


@app.get("/api/v1/graph/summary", tags=["Graph Intelligence"])
def graph_summary():
    required_files = {
        "validation_edges": GRAPH_EDGE_PATH,
        "xgboost_predictions": GRAPH_XGB_PATH,
        "calibrated_predictions": GRAPH_CALIBRATED_PATH,
        "graphsage_predictions": GRAPH_SAGE_PATH,
    }

    assets = {
        name: path.is_file()
        for name, path in required_files.items()
    }

    return {
        "dataset": "PaySim validation transaction graph",
        "validation_rows": 943289,
        "validation_fraud_cases": 560,
        "global_account_nodes": 9073900,
        "node_id_note": (
            "Node IDs are internal integer identifiers from the project node mapping."
        ),
        "prediction_alignment": {
            "join_key": "edge_id",
            "xgboost": "Verified against the validation graph edge store",
            "graphsage": "Verified against the validation graph edge store",
            "calibrated_xgboost": "Aligned validation prediction artifact",
        },
        "models": {
            "xgboost": {
                "name": "XGBoost eta 0.05",
                "role": "Primary detection model",
                "score": "Platt-calibrated probability",
                "threshold": GRAPH_XGB_THRESHOLD,
            },
            "graphsage": {
                "name": "Temporal GraphSAGE",
                "role": "Complementary research model",
                "score": "Model probability; not separately calibrated",
                "threshold": GRAPH_SAGE_THRESHOLD,
                "validation_metrics": {
                    "average_precision": 0.217628,
                    "roc_auc": 0.964833,
                    "best_f1": 0.302964,
                },
                "live_inference_available": False,
            },
        },
        "assets": assets,
        "limitations": [
            "The explorer uses validation graph transactions, not live banking data.",
            "GraphSAGE values are stored validation predictions, not live inference.",
            "A displayed edge's actual fraud label is retrospective ground truth.",
            "A requested network is a bounded risk-ranked subgraph, not the entire graph.",
        ],
    }


@app.get("/api/v1/graph/network", tags=["Graph Intelligence"])
def graph_network(
    model: Literal["xgboost", "graphsage"] = Query(default="xgboost"),
    limit: int = Query(default=300, ge=25, le=1000),
    min_score: float = Query(default=0.0, ge=0.0, le=1.0),
    step_min: int | None = Query(default=None, ge=1),
    step_max: int | None = Query(default=None, ge=1),
    center_node: int | None = Query(default=None, ge=0),
):
    """
    Return a bounded transaction subgraph.

    XGBoost sorting/filtering uses calibrated validation probabilities.
    GraphSAGE sorting/filtering uses its stored validation probabilities.
    """

    for path in (
        GRAPH_EDGE_PATH,
        GRAPH_XGB_PATH,
        GRAPH_CALIBRATED_PATH,
        GRAPH_SAGE_PATH,
    ):
        require_file(path)

    if step_min is not None and step_max is not None:
        if step_min > step_max:
            raise HTTPException(
                status_code=422,
                detail="step_min cannot be greater than step_max.",
            )

    selected_score_sql = (
        "c.xgb_eta005_calibrated_probability"
        if model == "xgboost"
        else "g.fraud_probability"
    )

    selected_threshold = (
        GRAPH_XGB_THRESHOLD
        if model == "xgboost"
        else GRAPH_SAGE_THRESHOLD
    )

    conditions = [
        "e.src_node = x.src_node",
        "e.dst_node = x.dst_node",
        "e.step = x.step",
        "e.isFraud = x.isFraud",
        "e.step = c.step",
        "e.isFraud = c.isFraud",
        "e.src_node = g.src_node",
        "e.dst_node = g.dst_node",
        "e.step = g.step",
        "e.isFraud = g.isFraud",
        f"{selected_score_sql} >= ?",
    ]

    parameters = [
        str(GRAPH_EDGE_PATH),
        str(GRAPH_XGB_PATH),
        str(GRAPH_CALIBRATED_PATH),
        str(GRAPH_SAGE_PATH),
        min_score,
    ]

    if step_min is not None:
        conditions.append("e.step >= ?")
        parameters.append(step_min)

    if step_max is not None:
        conditions.append("e.step <= ?")
        parameters.append(step_max)

    if center_node is not None:
        conditions.append("(e.src_node = ? OR e.dst_node = ?)")
        parameters.extend([center_node, center_node])

    parameters.append(limit)

    sql = f"""
        SELECT
            e.edge_id,
            e.src_node,
            e.dst_node,
            e.step,
            e.edge_time,
            e.type_code,
            e.amount_log1p,
            e.isFraud,
            x.xgb_eta005_probability,
            c.xgb_eta005_calibrated_probability,
            g.fraud_probability
        FROM read_parquet(?) AS e
        INNER JOIN read_parquet(?) AS x USING (edge_id)
        INNER JOIN read_parquet(?) AS c USING (edge_id)
        INNER JOIN read_parquet(?) AS g USING (edge_id)
        WHERE {" AND ".join(conditions)}
        ORDER BY {selected_score_sql} DESC, e.edge_id ASC
        LIMIT ?
    """

    connection = duckdb.connect(database=":memory:")

    try:
        rows = connection.execute(sql, parameters).fetchall()
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Graph query failed: {type(exc).__name__}: {exc}",
        ) from exc
    finally:
        connection.close()

    nodes_by_id = {}
    edge_records = []

    actual_fraud_edges = 0
    flagged_edges = 0

    for row in rows:
        (
            edge_id,
            src_node,
            dst_node,
            step,
            edge_time,
            type_code,
            amount_log1p,
            is_fraud,
            xgb_raw,
            xgb_calibrated,
            graphsage_probability,
        ) = row

        src_id = str(int(src_node))
        dst_id = str(int(dst_node))

        actual_fraud = int(is_fraud)
        xgb_raw = float(xgb_raw)
        xgb_calibrated = float(xgb_calibrated)
        graphsage_probability = float(graphsage_probability)

        selected_score = (
            xgb_calibrated
            if model == "xgboost"
            else graphsage_probability
        )

        flagged = selected_score >= selected_threshold

        if actual_fraud == 1:
            actual_fraud_edges += 1

        if flagged:
            flagged_edges += 1

        for node_id in (src_id, dst_id):
            if node_id not in nodes_by_id:
                nodes_by_id[node_id] = {
                    "id": node_id,
                    "label": f"Node {node_id}",
                    "degree": 0,
                    "flagged_incident_edges": 0,
                }

            nodes_by_id[node_id]["degree"] += 1

            if flagged:
                nodes_by_id[node_id]["flagged_incident_edges"] += 1

        edge_records.append({
            "data": {
                "id": str(int(edge_id)),
                "source": src_id,
                "target": dst_id,
                "step": int(step),
                "edge_time": int(edge_time),
                "type_code": int(type_code),
                "amount_log1p": float(amount_log1p),
                "actual_label": actual_fraud,
                "xgb_raw_probability": xgb_raw,
                "xgb_calibrated_probability": xgb_calibrated,
                "graphsage_probability": graphsage_probability,
                "selected_model_score": selected_score,
                "flagged": flagged,
            }
        })

    node_records = [
        {"data": node}
        for node in nodes_by_id.values()
    ]

    returned_steps = [edge["data"]["step"] for edge in edge_records]

    return {
        "dataset": "validation",
        "selected_model": model,
        "selected_model_threshold": selected_threshold,
        "min_score": min_score,
        "center_node": center_node,
        "count": {
            "nodes": len(node_records),
            "edges": len(edge_records),
            "flagged_edges": flagged_edges,
            "known_fraud_edges": actual_fraud_edges,
        },
        "step_range": {
            "minimum_returned": min(returned_steps) if returned_steps else None,
            "maximum_returned": max(returned_steps) if returned_steps else None,
        },
        "nodes": node_records,
        "edges": edge_records,
        "interpretation": (
            "Edges are selected from stored validation predictions, joined by "
            "edge_id and ranked by the chosen model score. Actual labels are "
            "retrospective validation ground truth."
        ),
    }
