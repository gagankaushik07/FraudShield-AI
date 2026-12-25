from __future__ import annotations

import json
import ipaddress
import logging
from collections import OrderedDict, deque
from time import monotonic
import math
from functools import lru_cache
import os
import hashlib
import hmac
import secrets
from pathlib import Path
from typing import Literal

import duckdb
import joblib
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .public_intelligence import (
    PublicDataUnavailable,
    get_country_profile,
    get_coverage,
    get_global_map_data,
)
from .ecb_intelligence import ECBDataUnavailable, get_ecb_payment_fraud


# Public graph identifiers: HMAC pseudonyms, never raw account IDs.
_GRAPH_ID_SECRET = os.getenv("FRAUDSHIELD_GRAPH_ID_SECRET")

if not _GRAPH_ID_SECRET:
    if os.getenv("FRAUDSHIELD_ENV", "").lower() in {"production", "prod"}:
        raise RuntimeError("FRAUDSHIELD_GRAPH_ID_SECRET is required in production.")
    _GRAPH_ID_SECRET = secrets.token_urlsafe(32)

_GRAPH_ID_KEY = _GRAPH_ID_SECRET.encode("utf-8")


def public_graph_id(kind: str, value: int) -> str:
    message = f"{kind}:{value}".encode("utf-8")
    digest = hmac.new(
        _GRAPH_ID_KEY, message, hashlib.sha256
    ).hexdigest()[:24]
    return f"{kind}_{digest}"



# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.getenv(
    "FRAUDSHIELD_ASSET_ROOT",
    str(PROJECT_ROOT / "deployment" / "assets"),
)).resolve()
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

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


logger = logging.getLogger("fraudshield.api")
ALLOWED_HOSTS = ["localhost", "127.0.0.1", "testserver"]

render_hostname = os.getenv("RENDER_EXTERNAL_HOSTNAME", "").strip()
if render_hostname:
    ALLOWED_HOSTS.append(render_hostname)

extra_hosts = os.getenv("FRAUDSHIELD_ALLOWED_HOSTS", "")
ALLOWED_HOSTS.extend(
    host.strip()
    for host in extra_hosts.split(",")
    if host.strip() and host.strip() not in ALLOWED_HOSTS
)


def get_rate_limit_client_ip(request: Request) -> str:
    if os.getenv("RENDER_EXTERNAL_HOSTNAME"):
        forwarded_ip = request.headers.get("cf-connecting-ip", "").strip()
        try:
            if forwarded_ip:
                return str(ipaddress.ip_address(forwarded_ip))
        except ValueError:
            logger.warning("Invalid CF-Connecting-IP header.")

    return request.client.host if request.client else "unknown"


# Lightweight single-worker request limits for the public research demo.
_RATE_LIMIT_RULES = {
    ("POST", "/api/v1/score"): (8, 60),
    ("GET", "/api/v1/graph/network"): (20, 60),
    ("GET", "/api/v1/transactions"): (60, 60),
}

_RATE_LIMIT_BUCKETS = OrderedDict()
_RATE_LIMIT_MAX_KEYS = 4096


@app.middleware("http")
async def public_api_rate_limit(request: Request, call_next):
    method = request.method.upper()
    path = request.url.path

    rule = _RATE_LIMIT_RULES.get((method, path))

    if rule is None and method == "GET" and path.startswith(
        "/api/v1/transactions/"
    ):
        rule = (60, 60)
        path = "/api/v1/transactions"

    if rule is None:
        return await call_next(request)

    limit, window = rule
    client_ip = get_rate_limit_client_ip(request)
    key = (client_ip, path)
    now = monotonic()

    bucket = _RATE_LIMIT_BUCKETS.setdefault(key, deque())

    while bucket and now - bucket[0] >= window:
        bucket.popleft()

    if len(bucket) >= limit:
        retry = max(1, int(window - (now - bucket[0]) + 0.999))
        return JSONResponse(
            status_code=429,
            content={"detail": "Request limit reached. Please retry later."},
            headers={"Retry-After": str(retry)},
        )

    bucket.append(now)
    _RATE_LIMIT_BUCKETS.move_to_end(key)

    while len(_RATE_LIMIT_BUCKETS) > _RATE_LIMIT_MAX_KEYS:
        _RATE_LIMIT_BUCKETS.popitem(last=False)

    return await call_next(request)


CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "FRAUDSHIELD_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:4173,http://127.0.0.1:4173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
    max_age=600,
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=ALLOWED_HOSTS,
)

@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault(
        "Referrer-Policy", "strict-origin-when-cross-origin"
    )
    response.headers.setdefault(
        "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
    )
    return response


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

    connection = duckdb.connect(
        database=":memory:",
        config={
            "memory_limit": os.getenv(
                "FRAUDSHIELD_DUCKDB_MEMORY_LIMIT", "128MB"
            ),
            "threads": os.getenv("FRAUDSHIELD_DUCKDB_THREADS", "1"),
            "preserve_insertion_order": "false",
        },
    )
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
    index_file = FRONTEND_DIST / "index.html"

    if index_file.is_file():
        return FileResponse(index_file)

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
        "prejoined_graph": GRAPH_JOINED_PATH,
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
# GLOBAL PUBLIC FRAUD INTELLIGENCE (UNODC)
# ============================================================

@app.get("/api/v1/intelligence/coverage", tags=["Global Intelligence"])
def public_intelligence_coverage():
    """Return country and year coverage in the public UNODC fraud report."""
    try:
        return get_coverage()
    except PublicDataUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/v1/intelligence/countries", tags=["Global Intelligence"])
def public_intelligence_map(
    indicator: Literal["fraud", "cyber_fraud"] = Query(default="fraud"),
    unit: Literal["rate", "count"] = Query(default="rate"),
    year: str = Query(default="latest"),
):
    """Return country-level published observations for the global map."""
    try:
        return get_global_map_data(indicator=indicator, unit=unit, year=year)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PublicDataUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/v1/intelligence/countries/{iso3}", tags=["Global Intelligence"])
def public_intelligence_country(iso3: str):
    """Return published count and rate time series for one ISO-3 country."""
    try:
        return get_country_profile(iso3)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PublicDataUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/v1/intelligence/ecb/payment-fraud", tags=["Global Intelligence"])
def ecb_payment_fraud_map():
    """Return ECB PAY half-yearly fraudulent credit-transfer values by EU country."""
    try:
        return get_ecb_payment_fraud()
    except ECBDataUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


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
            CAST(NULL AS INTEGER) AS actual_label,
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
        "label_note": "Individual ground-truth labels are withheld from public responses.",
    }


@app.get("/api/v1/transactions/{test_row_index}", tags=["Transactions"])
def get_test_transaction(test_row_index: int):
    sql = """
        SELECT
            test_row_index,
            step,
            CAST(NULL AS INTEGER) AS actual_label,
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
    except Exception:
        logger.exception("Transaction scoring failed")
        raise HTTPException(
            status_code=500,
            detail="Transaction scoring failed. Please try again.",
        ) from None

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

GRAPH_JOINED_PATH = ROOT / "graph/validation_graph_joined.parquet"

GRAPH_XGB_THRESHOLD = 0.3937314150659141
GRAPH_SAGE_THRESHOLD = 0.97526294


@app.get("/api/v1/graph/summary", tags=["Graph Intelligence"])
def graph_summary():
    required_files = {
        "prejoined_validation_graph": GRAPH_JOINED_PATH,
    }

    assets = {
        name: path.is_file()
        for name, path in required_files.items()
    }

    return {
        "dataset": "PaySim validation transaction graph",
        "validation_rows": 943289,
        "validation_fraud_cases": None,
        "global_account_nodes": None,
        "node_id_note": (
            "Public graph identifiers are pseudonymized; internal account identifiers are withheld."
        ),
        "prediction_alignment": {
            "join_key": "precomputed edge_id alignment",
            "xgboost": "Prejoined validation predictions",
            "graphsage": "Prejoined validation predictions",
            "calibrated_xgboost": "Prejoined calibrated validation predictions",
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
            "Individual ground-truth labels are withheld from public responses.",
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
):
    """
    Return a bounded transaction subgraph.

    XGBoost sorting/filtering uses calibrated validation probabilities.
    GraphSAGE sorting/filtering uses its stored validation probabilities.
    """

    require_file(GRAPH_JOINED_PATH)

    if step_min is not None and step_max is not None:
        if step_min > step_max:
            raise HTTPException(
                status_code=422,
                detail="step_min cannot be greater than step_max.",
            )

    selected_score_sql = (
        "e.xgb_eta005_calibrated_probability"
        if model == "xgboost"
        else "e.fraud_probability"
    )

    selected_threshold = (
        GRAPH_XGB_THRESHOLD
        if model == "xgboost"
        else GRAPH_SAGE_THRESHOLD
    )

    conditions = [
        f"{selected_score_sql} >= ?",
    ]

    parameters = [
        str(GRAPH_JOINED_PATH),
        min_score,
    ]

    if step_min is not None:
        conditions.append("e.step >= ?")
        parameters.append(step_min)

    if step_max is not None:
        conditions.append("e.step <= ?")
        parameters.append(step_max)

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
            e.xgb_eta005_probability,
            e.xgb_eta005_calibrated_probability,
            e.fraud_probability
        FROM read_parquet(?) AS e
        WHERE {" AND ".join(conditions)}
        ORDER BY {selected_score_sql} DESC, e.edge_id ASC
        LIMIT ?
    """

    connection = duckdb.connect(
        database=":memory:",
        config={
            "memory_limit": os.getenv(
                "FRAUDSHIELD_DUCKDB_MEMORY_LIMIT", "128MB"
            ),
            "threads": os.getenv("FRAUDSHIELD_DUCKDB_THREADS", "1"),
            "preserve_insertion_order": "false",
        },
    )

    try:
        rows = connection.execute(sql, parameters).fetchall()
    except Exception:
        logger.exception("Graph query failed")
        raise HTTPException(
            status_code=500,
            detail="Graph query failed. Please try again.",
        ) from None
    finally:
        connection.close()

    nodes_by_id = {}
    edge_records = []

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
            xgb_raw,
            xgb_calibrated,
            graphsage_probability,
        ) = row

        src_id = public_graph_id("node", int(src_node))
        dst_id = public_graph_id("node", int(dst_node))

        xgb_raw = float(xgb_raw)
        xgb_calibrated = float(xgb_calibrated)
        graphsage_probability = float(graphsage_probability)

        selected_score = (
            xgb_calibrated
            if model == "xgboost"
            else graphsage_probability
        )

        flagged = selected_score >= selected_threshold

        if flagged:
            flagged_edges += 1

        for node_id in (src_id, dst_id):
            if node_id not in nodes_by_id:
                nodes_by_id[node_id] = {
                    "id": node_id,
                    "label": f"Entity {node_id[-6:]}",
                    "degree": 0,
                    "flagged_incident_edges": 0,
                }

            nodes_by_id[node_id]["degree"] += 1

            if flagged:
                nodes_by_id[node_id]["flagged_incident_edges"] += 1

        edge_records.append({
            "data": {
                "id": public_graph_id("edge", int(edge_id)),
                "source": src_id,
                "target": dst_id,
                "step": int(step),
                "edge_time": int(edge_time),
                "type_code": int(type_code),
                "amount_log1p": float(amount_log1p),
                "actual_label": None,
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
        "center_node": None,
        "count": {
            "nodes": len(node_records),
            "edges": len(edge_records),
            "flagged_edges": flagged_edges,
            "known_fraud_edges": None,
        },
        "step_range": {
            "minimum_returned": min(returned_steps) if returned_steps else None,
            "maximum_returned": max(returned_steps) if returned_steps else None,
        },
        "nodes": node_records,
        "edges": edge_records,
        "interpretation": "Graph identifiers are pseudonymized and ground-truth labels are withheld.",
    }


# Serve the Vite production build from the same public web service.
if FRONTEND_DIST.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIST), html=True),
        name="frontend",
    )
