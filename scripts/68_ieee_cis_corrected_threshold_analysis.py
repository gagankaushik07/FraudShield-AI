from pathlib import Path
import json
import duckdb
import numpy as np

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
)

SOURCE = Path(
    "artifacts/predictions/ieee_cis_xgb_corrected_validation.parquet"
)
REPORT = Path(
    "research/experiments/ieee_cis_xgb_corrected.json"
)
OUTPUT = Path(
    "research/experiments/ieee_cis_corrected_threshold_analysis.json"
)

print("=" * 72)
print("FRAUDSHIELD AI — CORRECTED MODEL THRESHOLD ANALYSIS")
print("=" * 72)

for path in (SOURCE, REPORT):
    if not path.exists():
        raise FileNotFoundError(path)

con = duckdb.connect(":memory:")
source = SOURCE.as_posix().replace("'", "''")

data = con.execute(
    f"""
    SELECT isFraud, fraud_probability
    FROM read_parquet('{source}')
    """
).fetchdf()

con.close()

y = data["isFraud"].to_numpy(dtype=np.int8)
scores = data["fraud_probability"].to_numpy(dtype=np.float64)

if len(y) != 88581 or int(y.sum()) != 3042:
    raise AssertionError("Validation integrity check failed")

if not np.isfinite(scores).all():
    raise AssertionError("Non-finite predictions")

ap = float(average_precision_score(y, scores))
auc = float(roc_auc_score(y, scores))

precision, recall, thresholds = precision_recall_curve(y, scores)
p, r = precision[:-1], recall[:-1]

f1 = 2 * p * r / np.maximum(p + r, 1e-15)
f2 = 5 * p * r / np.maximum(4 * p + r, 1e-15)


def evaluate(t):
    pred = scores >= t
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))

    pr = tp / (tp + fp) if tp + fp else 0
    rc = tp / (tp + fn) if tp + fn else 0

    return {
        "threshold": float(t),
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


def select(mask, objective):
    indexes = np.flatnonzero(mask)
    if len(indexes) == 0:
        return None
    index = indexes[np.argmax(objective[indexes])]
    return evaluate(thresholds[index])


results = {
    "threshold_0_50": evaluate(0.5),
    "maximum_f1": select(np.ones(len(thresholds), dtype=bool), f1),
    "maximum_f2": select(np.ones(len(thresholds), dtype=bool), f2),
}

for floor in (0.80, 0.90, 0.95):
    results[f"max_recall_precision_at_least_{int(floor * 100)}"] = (
        select(p >= floor, r)
    )

for floor in (0.50, 0.60, 0.70):
    results[f"max_precision_recall_at_least_{int(floor * 100)}"] = (
        select(r >= floor, p)
    )

print("\nVALIDATION METRICS")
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
        print("No feasible threshold")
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

output = {
    "experiment": "IEEE-CIS corrected XGBoost threshold analysis",
    "model": "ieee_cis_xgb_corrected",
    "validation_rows": len(y),
    "validation_fraud_rows": int(y.sum()),
    "average_precision": ap,
    "roc_auc": auc,
    "threshold_selection_dataset": "validation_only",
    "operating_points": results,
    "internal_test_used_for_threshold_selection": False,
    "note": (
        "The internal test had previously been inspected with the "
        "legacy preprocessing pipeline. Any later corrected-model "
        "test evaluation is retrospective, not an untouched independent test."
    ),
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(output, indent=2))

print("\nReport saved:", OUTPUT)
print("CORRECTED THRESHOLD ANALYSIS COMPLETE")
print("=" * 72)
