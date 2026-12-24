from pathlib import Path
import json

import duckdb
import numpy as np
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
)

BASELINE = Path("research/experiments/ieee_cis_xgb_baseline.json")
EXTENDED = Path("research/experiments/ieee_cis_xgb_baseline_extended.json")

SOURCE = Path(
    "artifacts/predictions/ieee_cis_xgb_baseline_extended_validation.parquet"
)
OUTPUT = Path(
    "research/experiments/ieee_cis_extended_threshold_analysis.json"
)

print("=" * 72)
print("FRAUDSHIELD AI — EXTENDED MODEL EVALUATION")
print("=" * 72)

# Compare both saved experiment reports.
for file in (BASELINE, EXTENDED):
    if not file.exists():
        raise FileNotFoundError(file)

original = json.loads(BASELINE.read_text())
extended = json.loads(EXTENDED.read_text())

print("\nMODEL COMPARISON")
print("-" * 60)
print(f"{'Metric':<22} {'Original':>13} {'Extended':>13}")

for key in ("average_precision", "roc_auc", "log_loss", "brier_score"):
    a = original["validation_metrics"][key]
    b = extended["validation_metrics"][key]
    print(f"{key:<22} {a:>13.6f} {b:>13.6f}")

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

# Load extended validation predictions only.
con = duckdb.connect(":memory:")
path = SOURCE.as_posix().replace("'", "''")

data = con.execute(
    f"""
    SELECT isFraud, fraud_probability
    FROM read_parquet('{path}')
    """
).fetchdf()

con.close()

y = data["isFraud"].to_numpy(dtype=np.int8)
scores = data["fraud_probability"].to_numpy(dtype=np.float64)

if len(y) != 88581 or int(y.sum()) != 3042:
    raise AssertionError("Extended validation integrity check failed")

if not np.isfinite(scores).all():
    raise AssertionError("Non-finite predictions detected")

ap = float(average_precision_score(y, scores))
auc = float(roc_auc_score(y, scores))

precision, recall, thresholds = precision_recall_curve(y, scores)
p = precision[:-1]
r = recall[:-1]

f1 = 2 * p * r / np.maximum(p + r, 1e-15)
f2 = 5 * p * r / np.maximum(4 * p + r, 1e-15)


def evaluate(threshold):
    predicted = scores >= threshold

    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))

    pr = tp / (tp + fp) if tp + fp else 0
    rc = tp / (tp + fn) if tp + fn else 0

    return {
        "threshold": float(threshold),
        "precision": pr,
        "recall": rc,
        "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0,
        "f2": 5 * pr * rc / (4 * pr + rc) if 4 * pr + rc else 0,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "predicted_fraud": tp + fp,
    }


def select_point(mask, objective):
    indices = np.flatnonzero(mask)

    if len(indices) == 0:
        return None

    index = indices[np.argmax(objective[indices])]
    return evaluate(thresholds[index])


results = {
    "threshold_0_50": evaluate(0.50),
    "maximum_f1": select_point(np.ones(len(thresholds), dtype=bool), f1),
    "maximum_f2": select_point(np.ones(len(thresholds), dtype=bool), f2),
}

for floor in (0.80, 0.90, 0.95):
    results[f"max_recall_precision_at_least_{int(floor * 100)}"] = (
        select_point(p >= floor, r)
    )

for floor in (0.50, 0.60, 0.70):
    results[f"max_precision_recall_at_least_{int(floor * 100)}"] = (
        select_point(r >= floor, p)
    )

print("\nEXTENDED MODEL VALIDATION")
print("-" * 60)
print("Rows:", len(y))
print("Fraud cases:", int(y.sum()))
print(f"Average Precision: {ap:.6f}")
print(f"ROC-AUC: {auc:.6f}")

print("\nOPERATING POINTS")
print("-" * 60)

for name, result in results.items():
    print(f"\n{name}")

    if result is None:
        print("No feasible threshold.")
        continue

    print(
        f"Threshold: {result['threshold']:.6f} | "
        f"Precision: {result['precision']:.4f} | "
        f"Recall: {result['recall']:.4f} | "
        f"F1: {result['f1']:.4f} | "
        f"F2: {result['f2']:.4f}"
    )

    print(
        f"TP: {result['TP']:,} | FP: {result['FP']:,} | "
        f"FN: {result['FN']:,} | TN: {result['TN']:,}"
    )

report = {
    "experiment": "IEEE-CIS extended XGBoost threshold analysis",
    "model": "ieee_cis_xgb_baseline_extended",
    "validation_rows": len(y),
    "validation_fraud_rows": int(y.sum()),
    "average_precision": ap,
    "roc_auc": auc,
    "threshold_selection_dataset": "validation_only",
    "operating_points": results,
    "internal_test_accessed": False,
    "official_test_accessed": False,
    "note": "Thresholds are validation-derived candidates, not final deployment settings.",
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(report, indent=2))

print("\nReport saved:", OUTPUT)
print("EXTENDED THRESHOLD ANALYSIS COMPLETE")
print("=" * 72)
