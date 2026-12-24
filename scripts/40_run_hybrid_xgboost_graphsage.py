
from pathlib import Path
import json
import time
import gc

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xgboost as xgb

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)


# ============================================================
# FRAUDSHIELD AI
# STEP 40 — HYBRID XGBOOST + GRAPHSAGE
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    ROOT / "dataset/processed/features/validation_features.parquet"
)

NODE_FILE = (
    ROOT / "dataset/processed/graph/account_nodes.parquet"
)

GRAPH_EDGE_FILE = (
    ROOT / "dataset/processed/graph/edges/validation_edges.parquet"
)

GRAPHSAGE_FILE = (
    ROOT / "artifacts/predictions/"
    "temporal_graphsage_validation_predictions.parquet"
)

XGB_003_FILE = (
    ROOT / "artifacts/checkpoints/xgboost_eta_003.json"
)

XGB_005_FILE = (
    ROOT / "artifacts/checkpoints/xgboost_eta_005.json"
)

WORK_DIR = ROOT / "logs/hybrid_validation"

PREDICTION_DIR = ROOT / "artifacts/predictions"

RANKED_FILE = WORK_DIR / "validation_ranked_features.parquet"

XGB_PREDICTION_FILE = (
    PREDICTION_DIR / "xgboost_validation_predictions.parquet"
)

ALIGNED_FILE = (
    PREDICTION_DIR / "hybrid_validation_aligned_predictions.parquet"
)

BEST_BLEND_FILE = (
    PREDICTION_DIR / "hybrid_validation_best_blend.parquet"
)

REPORT_FILE = (
    ROOT / "research/experiments/"
    "hybrid_xgboost_graphsage_validation.json"
)

EXPECTED_ROWS = 943_289
EXPECTED_FRAUD = 560

BATCH_SIZE = 100_000

DUCKDB_MEMORY = "2GB"
DUCKDB_THREADS = 2

XGB_MODELS = {
    "eta_003": XGB_003_FILE,
    "eta_005": XGB_005_FILE,
}

TYPE_CATEGORIES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]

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
    "step",
    "src_node",
    "dst_node",
    "isFraud",
    "type",
    *NUMERIC_FEATURES,
]


# ============================================================
# UTILITIES
# ============================================================

def sql_path(path):
    return "'" + str(path).replace("'", "''") + "'"


def ensure_inputs():

    files = [
        FEATURE_FILE,
        NODE_FILE,
        GRAPH_EDGE_FILE,
        GRAPHSAGE_FILE,
        XGB_003_FILE,
        XGB_005_FILE,
    ]

    for path in files:
        if not path.exists():
            raise FileNotFoundError(path)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)


def connect_duckdb():

    con = duckdb.connect()

    con.execute(
        f"SET memory_limit = '{DUCKDB_MEMORY}'"
    )

    con.execute(
        f"SET threads = {DUCKDB_THREADS}"
    )

    con.execute(
        f"SET temp_directory = {sql_path(WORK_DIR)}"
    )

    con.execute(
        "SET preserve_insertion_order = false"
    )

    return con


# ============================================================
# 1. RECONSTRUCT EXACT GRAPH EDGE IDS
# ============================================================

def create_ranked_validation():

    print("\nSTEP 1: RECONSTRUCTING VALIDATION EDGE IDS")
    print("=" * 70)

    if RANKED_FILE.exists():
        RANKED_FILE.unlink()

    con = connect_duckdb()

    feature_path = sql_path(FEATURE_FILE)
    node_path = sql_path(NODE_FILE)
    output_path = sql_path(RANKED_FILE)

    query = f"""
    COPY (

        WITH ranked AS (

            SELECT

                (
                    ROW_NUMBER() OVER (
                        ORDER BY
                            t.step,
                            s.node_id,
                            d.node_id,
                            t.amount_log1p,
                            t.type,
                            t.isFraud
                    ) - 1
                )::BIGINT AS edge_id,

                t.step::INTEGER AS step,

                s.node_id::BIGINT AS src_node,

                d.node_id::BIGINT AS dst_node,

                t.isFraud::TINYINT AS isFraud,

                CASE t.type
                    WHEN 'CASH_IN' THEN 0
                    WHEN 'CASH_OUT' THEN 1
                    WHEN 'DEBIT' THEN 2
                    WHEN 'PAYMENT' THEN 3
                    WHEN 'TRANSFER' THEN 4
                    ELSE -1
                END::TINYINT AS type_code,

                t.type,

                {", ".join("t." + name for name in NUMERIC_FEATURES)}

            FROM read_parquet({feature_path}) AS t

            LEFT JOIN read_parquet({node_path}) AS s
                ON t.nameOrig = s.account_id

            LEFT JOIN read_parquet({node_path}) AS d
                ON t.nameDest = d.account_id
        )

        SELECT *
        FROM ranked
        ORDER BY edge_id

    )
    TO {output_path}
    (
        FORMAT PARQUET,
        COMPRESSION ZSTD
    )
    """

    print("Joining original account identifiers to node mapping...")
    print("Reconstructing ROW_NUMBER ordering from script 28...")
    print("Writing ranked validation features...")

    try:
        con.execute(query)

        stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS rows,
                COUNT(DISTINCT edge_id) AS unique_ids,
                MIN(edge_id) AS minimum_id,
                MAX(edge_id) AS maximum_id,
                COUNT_IF(
                    src_node IS NULL OR dst_node IS NULL
                ) AS missing_nodes
            FROM read_parquet({output_path})
            """
        ).fetchone()

        rows, unique_ids, minimum_id, maximum_id, missing_nodes = stats

        print(f"\nRanked rows: {rows:,}")
        print(f"Unique edge IDs: {unique_ids:,}")
        print(f"Minimum edge ID: {minimum_id}")
        print(f"Maximum edge ID: {maximum_id:,}")
        print(f"Missing node mappings: {missing_nodes:,}")

        if (
            rows != EXPECTED_ROWS
            or unique_ids != EXPECTED_ROWS
            or minimum_id != 0
            or maximum_id != EXPECTED_ROWS - 1
            or missing_nodes != 0
        ):
            raise RuntimeError(
                "Reconstructed edge ID validation failed."
            )

        print("Ranked edge ID integrity: PASS")

    finally:
        con.close()

    gc.collect()


# ============================================================
# 2. VERIFY RANKED DATA AGAINST GRAPH EDGE STORE
# ============================================================

def verify_edge_alignment():

    print("\nSTEP 2: VERIFYING GRAPH EDGE ALIGNMENT")
    print("=" * 70)

    con = connect_duckdb()

    ranked = sql_path(RANKED_FILE)
    graph = sql_path(GRAPH_EDGE_FILE)

    comparisons = [
        "r.src_node IS DISTINCT FROM e.src_node",
        "r.dst_node IS DISTINCT FROM e.dst_node",
        "r.step IS DISTINCT FROM e.step",
        "r.isFraud IS DISTINCT FROM e.isFraud",
        "r.type_code IS DISTINCT FROM e.type_code",
    ]

    comparisons.extend([
        f"r.{name} IS DISTINCT FROM e.{name}"
        for name in NUMERIC_FEATURES
    ])

    mismatch_expression = " OR ".join(comparisons)

    query = f"""
    SELECT
        COUNT(*) AS joined_rows,

        COUNT_IF(
            r.edge_id IS NULL
            OR e.edge_id IS NULL
            OR ({mismatch_expression})
        ) AS mismatches

    FROM read_parquet({ranked}) AS r

    FULL OUTER JOIN read_parquet({graph}) AS e
        USING (edge_id)
    """

    try:
        joined_rows, mismatches = con.execute(
            query
        ).fetchone()

        print(f"Joined rows: {joined_rows:,}")
        print(f"Alignment mismatches: {mismatches:,}")

        if joined_rows != EXPECTED_ROWS:
            raise RuntimeError("Graph alignment row count mismatch.")

        if mismatches != 0:
            raise RuntimeError(
                "XGBoost feature ordering does not match graph edge IDs. "
                "Stop before generating hybrid predictions."
            )

        print("\nOriginal XGBoost features: VERIFIED")
        print("Source and destination node IDs: VERIFIED")
        print("Simulation steps: VERIFIED")
        print("Fraud labels: VERIFIED")
        print("Transaction type codes: VERIFIED")
        print("Graph edge ID alignment: PASS")

    finally:
        con.close()


# ============================================================
# 3. VERIFY XGBOOST MODEL METADATA
# ============================================================

def load_xgb_models():

    print("\nSTEP 3: LOADING XGBOOST CHECKPOINTS")
    print("=" * 70)

    boosters = {}

    for name, path in XGB_MODELS.items():

        booster = xgb.Booster()
        booster.load_model(str(path))

        rounds = booster.num_boosted_rounds()

        if booster.num_features() != len(FEATURE_NAMES):
            raise RuntimeError(
                f"{name}: expected 26 model features."
            )

        if booster.feature_names != FEATURE_NAMES:
            raise RuntimeError(
                f"{name}: feature names/order differ "
                "from the training pipeline."
            )

        boosters[name] = {
            "model": booster,
            "rounds": rounds,
        }

        print(f"\n{name}")
        print(f"Model file: {path.name}")
        print(f"Boosted rounds: {rounds}")
        print(f"Feature count: {booster.num_features()}")
        print("Feature ordering: VERIFIED")

    print("\nXGBoost model metadata: PASS")

    return boosters


# ============================================================
# 4. REPRODUCE ORIGINAL XGBOOST FEATURE EXTRACTION
# ============================================================

def extract_xgb_features(batch):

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
            dtype=np.float32,
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values in {name}"
            )

        if name in LOG1P_FEATURES:

            if np.any(values < 0):
                raise ValueError(
                    f"Negative values in log1p feature {name}"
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
            "Unknown or invalid transaction type."
        )

    X = np.concatenate(
        [numeric, categorical],
        axis=1,
    )

    if X.shape != (n, 26):
        raise RuntimeError(
            f"Invalid XGBoost feature shape: {X.shape}"
        )

    if not np.isfinite(X).all():
        raise ValueError("Non-finite XGBoost feature matrix.")

    return X


# ============================================================
# 5. GENERATE VALIDATION PREDICTIONS FOR BOTH MODELS
# ============================================================

def generate_xgb_predictions(boosters):

    print("\nSTEP 4: GENERATING XGBOOST VALIDATION PREDICTIONS")
    print("=" * 70)

    parquet = pq.ParquetFile(RANKED_FILE)

    total_rows = parquet.metadata.num_rows

    if total_rows != EXPECTED_ROWS:
        raise RuntimeError("Ranked feature count mismatch.")

    names = ["eta_003", "eta_005"]

    prediction_arrays = {
        name: np.empty(total_rows, dtype=np.float32)
        for name in names
    }

    edge_ids = np.empty(total_rows, dtype=np.int64)
    steps = np.empty(total_rows, dtype=np.int32)
    src_nodes = np.empty(total_rows, dtype=np.int64)
    dst_nodes = np.empty(total_rows, dtype=np.int64)
    labels = np.empty(total_rows, dtype=np.int8)

    cursor = 0
    previous_edge_id = -1

    start_time = time.perf_counter()

    columns = INPUT_COLUMNS

    for batch_number, batch in enumerate(
        parquet.iter_batches(
            columns=columns,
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
            ids[0] <= previous_edge_id
            or np.any(np.diff(ids) <= 0)
        ):
            raise RuntimeError(
                "Ranked edge IDs are not strictly increasing."
            )

        previous_edge_id = int(ids[-1])

        X = extract_xgb_features(batch)

        dmatrix = xgb.DMatrix(
            X,
            feature_names=FEATURE_NAMES,
        )

        edge_ids[cursor:end] = ids

        steps[cursor:end] = batch.column(
            batch.schema.get_field_index("step")
        ).to_numpy(
            zero_copy_only=False
        ).astype(np.int32, copy=False)

        src_nodes[cursor:end] = batch.column(
            batch.schema.get_field_index("src_node")
        ).to_numpy(
            zero_copy_only=False
        ).astype(np.int64, copy=False)

        dst_nodes[cursor:end] = batch.column(
            batch.schema.get_field_index("dst_node")
        ).to_numpy(
            zero_copy_only=False
        ).astype(np.int64, copy=False)

        labels[cursor:end] = batch.column(
            batch.schema.get_field_index("isFraud")
        ).to_numpy(
            zero_copy_only=False
        ).astype(np.int8, copy=False)

        for name in names:

            model_data = boosters[name]

            probabilities = model_data["model"].predict(
                dmatrix,
                iteration_range=(
                    0,
                    model_data["rounds"],
                ),
            )

            if not np.isfinite(probabilities).all():
                raise RuntimeError(
                    f"Non-finite prediction from {name}."
                )

            prediction_arrays[name][cursor:end] = (
                probabilities.astype(np.float32)
            )

        cursor = end

        if batch_number % 3 == 0 or cursor == total_rows:

            print(
                f"Batch {batch_number} | "
                f"Predictions: {cursor:,}/{total_rows:,}"
            )

        del X, dmatrix

    elapsed = time.perf_counter() - start_time

    if cursor != total_rows:
        raise RuntimeError("Prediction row count mismatch.")

    if not np.array_equal(
        edge_ids,
        np.arange(total_rows, dtype=np.int64),
    ):
        raise RuntimeError("Invalid sequential edge IDs.")

    if int(np.count_nonzero(labels == 1)) != EXPECTED_FRAUD:
        raise RuntimeError("XGBoost validation label count mismatch.")

    prediction_table = pa.table({
        "edge_id": edge_ids,
        "step": steps,
        "src_node": src_nodes,
        "dst_node": dst_nodes,
        "isFraud": labels,
        "xgb_eta003_probability": prediction_arrays["eta_003"],
        "xgb_eta005_probability": prediction_arrays["eta_005"],
    })

    pq.write_table(
        prediction_table,
        XGB_PREDICTION_FILE,
        compression="zstd",
    )

    print(f"\nPrediction rows: {cursor:,}")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print(f"Saved: {XGB_PREDICTION_FILE.relative_to(ROOT)}")
    print("XGBoost inference: PASS")

    return prediction_arrays, labels


# ============================================================
# 6. ALIGN XGBOOST WITH GRAPHSAGE PREDICTIONS
# ============================================================

def align_predictions():

    print("\nSTEP 5: ALIGNING XGBOOST AND GRAPHSAGE")
    print("=" * 70)

    con = connect_duckdb()

    xgb_path = sql_path(XGB_PREDICTION_FILE)
    graphsage_path = sql_path(GRAPHSAGE_FILE)
    aligned_path = sql_path(ALIGNED_FILE)

    if ALIGNED_FILE.exists():
        ALIGNED_FILE.unlink()

    verification = f"""
    SELECT
        COUNT(*) AS joined_rows,

        COUNT_IF(
            x.edge_id IS NULL
            OR g.edge_id IS NULL
            OR x.src_node IS DISTINCT FROM g.src_node
            OR x.dst_node IS DISTINCT FROM g.dst_node
            OR x.step IS DISTINCT FROM g.step
            OR x.isFraud IS DISTINCT FROM g.isFraud
            OR g.fraud_probability IS NULL
        ) AS mismatches

    FROM read_parquet({xgb_path}) AS x

    FULL OUTER JOIN read_parquet({graphsage_path}) AS g
        USING (edge_id)
    """

    try:
        joined_rows, mismatches = con.execute(
            verification
        ).fetchone()

        print(f"Matched rows checked: {joined_rows:,}")
        print(f"Alignment mismatches: {mismatches:,}")

        if joined_rows != EXPECTED_ROWS or mismatches != 0:
            raise RuntimeError(
                "XGBoost and GraphSAGE predictions do not align."
            )

        con.execute(
            f"""
            COPY (

                SELECT

                    x.edge_id,
                    x.step,
                    x.src_node,
                    x.dst_node,
                    x.isFraud,

                    x.xgb_eta003_probability,
                    x.xgb_eta005_probability,

                    g.fraud_probability AS graphsage_probability

                FROM read_parquet({xgb_path}) AS x

                INNER JOIN read_parquet({graphsage_path}) AS g
                    USING (edge_id)

                ORDER BY x.edge_id

            )
            TO {aligned_path}
            (
                FORMAT PARQUET,
                COMPRESSION ZSTD
            )
            """
        )

        print("\nTransaction identity alignment: PASS")
        print("Label alignment: PASS")
        print("XGBoost / GraphSAGE join: PASS")
        print(f"Aligned file: {ALIGNED_FILE.relative_to(ROOT)}")

    finally:
        con.close()


# ============================================================
# 7. METRICS
# ============================================================

def evaluate_scores(labels, scores):

    ap = float(
        average_precision_score(
            labels,
            scores,
        )
    )

    roc = float(
        roc_auc_score(
            labels,
            scores,
        )
    )

    precision, recall, thresholds = precision_recall_curve(
        labels,
        scores,
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(
            precision[:-1] + recall[:-1],
            1e-15,
        )
    )

    best_index = int(np.argmax(f1_values))

    best_threshold = float(
        thresholds[best_index]
    )

    predictions = scores >= best_threshold

    tp = int(np.count_nonzero(
        (labels == 1) & predictions
    ))

    fp = int(np.count_nonzero(
        (labels == 0) & predictions
    ))

    fn = int(np.count_nonzero(
        (labels == 1) & ~predictions
    ))

    tn = int(np.count_nonzero(
        (labels == 0) & ~predictions
    ))

    best_precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    best_recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    best_f1 = (
        2 * best_precision * best_recall
        / (best_precision + best_recall)
        if best_precision + best_recall else 0.0
    )

    return {
        "pr_auc_average_precision": ap,
        "roc_auc": roc,
        "best_f1_threshold": best_threshold,
        "best_f1": float(best_f1),
        "precision_at_best_f1": float(best_precision),
        "recall_at_best_f1": float(best_recall),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
    }


# ============================================================
# 8. TEST PROBABILITY BLENDING
# ============================================================

def run_blending_experiments():

    print("\nSTEP 6: HYBRID MODEL BLENDING EXPERIMENT")
    print("=" * 70)

    table = pq.read_table(
        ALIGNED_FILE,
        columns=[
            "isFraud",
            "xgb_eta003_probability",
            "xgb_eta005_probability",
            "graphsage_probability",
        ],
    )

    labels = table["isFraud"].to_numpy(
        zero_copy_only=False
    ).astype(np.int8)

    xgb003 = table["xgb_eta003_probability"].to_numpy(
        zero_copy_only=False
    ).astype(np.float64)

    xgb005 = table["xgb_eta005_probability"].to_numpy(
        zero_copy_only=False
    ).astype(np.float64)

    graphsage = table["graphsage_probability"].to_numpy(
        zero_copy_only=False
    ).astype(np.float64)

    if len(labels) != EXPECTED_ROWS:
        raise RuntimeError("Unexpected aligned validation row count.")

    if int(np.count_nonzero(labels == 1)) != EXPECTED_FRAUD:
        raise RuntimeError("Aligned label count mismatch.")

    if not (
        np.isfinite(xgb003).all()
        and np.isfinite(xgb005).all()
        and np.isfinite(graphsage).all()
    ):
        raise RuntimeError("Non-finite aligned probabilities.")

    if (
        np.any((xgb003 < 0) | (xgb003 > 1))
        or np.any((xgb005 < 0) | (xgb005 > 1))
        or np.any((graphsage < 0) | (graphsage > 1))
    ):
        raise RuntimeError("Probability outside [0, 1].")

    base_scores = {
        "XGBoost eta 0.03": xgb003,
        "XGBoost eta 0.05": xgb005,
        "Temporal GraphSAGE": graphsage,
    }

    individual = {}

    print("\nINDIVIDUAL VALIDATION PERFORMANCE")
    print("-" * 70)

    for name, scores in base_scores.items():

        metrics = evaluate_scores(labels, scores)
        individual[name] = metrics

        print(
            f"{name:<24} "
            f"PR-AUC={metrics['pr_auc_average_precision']:.6f} | "
            f"ROC-AUC={metrics['roc_auc']:.6f} | "
            f"F1={metrics['best_f1']:.6f}"
        )

    # Historical values are used as reproducibility checks.
    expected_ap = {
        "XGBoost eta 0.03": 0.4757530593,
        "XGBoost eta 0.05": 0.4757672996,
        "Temporal GraphSAGE": 0.217628,
    }

    print("\nPREVIOUS VALIDATION RESULT REPRODUCIBILITY")
    print("-" * 70)

    for name, expected in expected_ap.items():

        actual = individual[name]["pr_auc_average_precision"]
        difference = abs(actual - expected)

        print(
            f"{name}: current={actual:.6f}, "
            f"previous={expected:.6f}, "
            f"absolute difference={difference:.6f}"
        )

        if difference > 0.003:
            print(
                "WARNING: Investigate preprocessing or "
                "prediction reproduction."
            )

    # Convex probability blends.
    weights = np.round(
        np.linspace(0.0, 1.0, 21),
        2,
    )

    xgb_candidates = {
        "eta_003": xgb003,
        "eta_005": xgb005,
    }

    blend_results = []

    best_by_ap = None
    best_by_f1 = None

    print("\nBLENDING GRID")
    print("-" * 70)
    print("XGBoost weight | GraphSAGE weight | PR-AUC | ROC-AUC | Best F1")

    for model_name, xgb_scores in xgb_candidates.items():

        for xgb_weight in weights:

            graphsage_weight = 1.0 - float(xgb_weight)

            blended_scores = (
                float(xgb_weight) * xgb_scores
                + graphsage_weight * graphsage
            )

            metrics = evaluate_scores(
                labels,
                blended_scores,
            )

            result = {
                "xgboost_model": model_name,
                "xgboost_weight": float(xgb_weight),
                "graphsage_weight": float(graphsage_weight),
                **metrics,
            }

            blend_results.append(result)

            print(
                f"{xgb_weight:>13.2f} | "
                f"{graphsage_weight:>16.2f} | "
                f"{metrics['pr_auc_average_precision']:.6f} | "
                f"{metrics['roc_auc']:.6f} | "
                f"{metrics['best_f1']:.6f}"
            )

            if (
                best_by_ap is None
                or metrics["pr_auc_average_precision"]
                > best_by_ap["metrics"]["pr_auc_average_precision"]
            ):
                best_by_ap = {
                    "result": result,
                    "metrics": metrics,
                    "scores": blended_scores.copy(),
                }

            if (
                best_by_f1 is None
                or metrics["best_f1"]
                > best_by_f1["metrics"]["best_f1"]
            ):
                best_by_f1 = {
                    "result": result,
                    "metrics": metrics,
                    "scores": blended_scores.copy(),
                }

    best_xgb_ap = max(
        individual["XGBoost eta 0.03"]["pr_auc_average_precision"],
        individual["XGBoost eta 0.05"]["pr_auc_average_precision"],
    )

    ap_improvement = (
        best_by_ap["metrics"]["pr_auc_average_precision"]
        - best_xgb_ap
    )

    print("\nBEST HYBRID BY PR-AUC")
    print("-" * 70)

    print(json.dumps(
        best_by_ap["result"],
        indent=2,
    ))

    print("\nBEST HYBRID BY F1")
    print("-" * 70)

    print(json.dumps(
        best_by_f1["result"],
        indent=2,
    ))

    print("\nHYBRID IMPROVEMENT OVER BEST INDIVIDUAL XGBOOST")
    print("-" * 70)
    print(f"Best individual XGBoost PR-AUC: {best_xgb_ap:.6f}")
    print(
        f"Best hybrid PR-AUC: "
        f"{best_by_ap['metrics']['pr_auc_average_precision']:.6f}"
    )
    print(f"Absolute PR-AUC change: {ap_improvement:+.6f}")

    return {
        "labels": labels,
        "individual": individual,
        "blend_results": blend_results,
        "best_by_ap": best_by_ap,
        "best_by_f1": best_by_f1,
        "ap_improvement_over_best_xgb": float(ap_improvement),
    }


# ============================================================
# 9. SAVE BEST BLEND PREDICTIONS
# ============================================================

def save_blend_predictions(experiment):

    print("\nSTEP 7: SAVING HYBRID PREDICTIONS")
    print("=" * 70)

    table = pq.read_table(
        ALIGNED_FILE,
        columns=[
            "edge_id",
            "step",
            "src_node",
            "dst_node",
            "isFraud",
            "xgb_eta003_probability",
            "xgb_eta005_probability",
            "graphsage_probability",
        ],
    )

    best = experiment["best_by_ap"]

    scores = best["scores"]

    output = table.append_column(
        "best_blend_probability",
        pa.array(
            scores.astype(np.float32),
            type=pa.float32(),
        ),
    )

    pq.write_table(
        output,
        BEST_BLEND_FILE,
        compression="zstd",
    )

    print(f"Rows saved: {output.num_rows:,}")
    print(
        f"Best blend file: "
        f"{BEST_BLEND_FILE.relative_to(ROOT)}"
    )

    return output.num_rows


# ============================================================
# 10. SAVE EXPERIMENT REPORT
# ============================================================

def save_report(experiment, prediction_rows):

    best_ap = experiment["best_by_ap"]["result"]
    best_f1 = experiment["best_by_f1"]["result"]

    report = {
        "project": "FraudShield AI",
        "experiment": "XGBoost plus Temporal GraphSAGE hybrid",
        "stage": "validation_model_selection",

        "validation_rows": EXPECTED_ROWS,
        "validation_fraud_cases": EXPECTED_FRAUD,

        "validation_prevalence": (
            EXPECTED_FRAUD / EXPECTED_ROWS
        ),

        "test_data_used": False,

        "alignment": {
            "method": (
                "Reconstructed edge_id using the exact graph "
                "edge-store ROW_NUMBER ordering, then joined "
                "predictions by edge_id."
            ),
            "mismatch_count": 0,
        },

        "individual_models": experiment["individual"],

        "blend_method": (
            "Convex weighted average of XGBoost probability "
            "and GraphSAGE probability."
        ),

        "grid_step": 0.05,

        "blend_candidates": experiment["blend_results"],

        "best_hybrid_by_pr_auc": best_ap,
        "best_hybrid_by_f1": best_f1,

        "best_individual_xgboost_pr_auc": max(
            experiment["individual"]["XGBoost eta 0.03"][
                "pr_auc_average_precision"
            ],
            experiment["individual"]["XGBoost eta 0.05"][
                "pr_auc_average_precision"
            ],
        ),

        "pr_auc_improvement_over_best_xgboost": (
            experiment["ap_improvement_over_best_xgb"]
        ),

        "prediction_rows_saved": prediction_rows,

        "decision_policy": (
            "Do not promote a hybrid unless it improves the "
            "selected validation metric and remains competitive "
            "on operational precision/recall. Final selection "
            "must precede untouched test evaluation."
        ),

        "caveats": [
            "Validation is used for model selection.",
            "The 560 positive validation cases create threshold and blend-weight uncertainty.",
            "Probability blending is exploratory; model probabilities are not assumed calibrated.",
            "The test partition remains untouched.",
        ],
    }

    with REPORT_FILE.open("w") as f:
        json.dump(report, f, indent=2)

    print(f"\nExperiment report: {REPORT_FILE.relative_to(ROOT)}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("FRAUDSHIELD AI")
    print("HYBRID XGBOOST + TEMPORAL GRAPHSAGE EXPERIMENT")
    print("=" * 75)

    print(f"XGBoost version: {xgb.__version__}")

    start = time.perf_counter()

    ensure_inputs()

    # Reconstruct exact transaction rank.
    create_ranked_validation()

    # Confirm that reconstructed IDs represent the graph edges.
    verify_edge_alignment()

    # Load both candidates.
    boosters = load_xgb_models()

    # Generate XGBoost prediction artifacts.
    generate_xgb_predictions(boosters)

    # Verify one-to-one alignment with GraphSAGE.
    align_predictions()

    # Explore individual and blended model scores.
    experiment = run_blending_experiments()

    # Save the best PR-AUC blend.
    prediction_rows = save_blend_predictions(experiment)

    # Save research report.
    save_report(
        experiment,
        prediction_rows,
    )

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 75)
    print("HYBRID VALIDATION EXPERIMENT COMPLETE")
    print("=" * 75)

    print(f"Validation transactions: {EXPECTED_ROWS:,}")
    print(f"Validation fraud cases: {EXPECTED_FRAUD}")
    print("XGBoost predictions: SAVED")
    print("GraphSAGE alignment: VERIFIED")
    print("Hybrid blend experiments: COMPLETE")
    print("Test dataset used: NO")
    print(f"Total elapsed seconds: {elapsed:.2f}")

    print("\nNEXT: REVIEW HYBRID RESULTS AND SELECT MODEL")


if __name__ == "__main__":
    main()
