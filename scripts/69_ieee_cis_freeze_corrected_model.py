from pathlib import Path
import hashlib
import json
import shutil

REPORT = Path("research/experiments/ieee_cis_xgb_corrected.json")
THRESHOLDS = Path(
    "research/experiments/ieee_cis_corrected_threshold_analysis.json"
)

MODEL = Path("artifacts/models/ieee_cis_xgb_corrected.json")
VOCAB = Path("artifacts/models/ieee_cis_xgb_corrected_categories.json")

FROZEN_MODEL = Path(
    "artifacts/models/ieee_cis_xgb_corrected_frozen.json"
)
FROZEN_VOCAB = Path(
    "artifacts/models/ieee_cis_xgb_corrected_frozen_categories.json"
)

OUTPUT = Path(
    "research/experiments/ieee_cis_corrected_model_freeze.json"
)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def preserve(source, destination):
    if not source.exists():
        raise FileNotFoundError(source)

    if destination.exists():
        if sha256(source) != sha256(destination):
            raise RuntimeError(f"Frozen artifact conflict: {destination}")
    else:
        shutil.copy2(source, destination)


print("=" * 72)
print("FRAUDSHIELD AI — CORRECTED MODEL FREEZE")
print("=" * 72)

for path in (REPORT, THRESHOLDS, MODEL, VOCAB):
    if not path.exists():
        raise FileNotFoundError(path)

report = json.loads(REPORT.read_text())
threshold_report = json.loads(THRESHOLDS.read_text())

if report["status"] != "completed":
    raise AssertionError("Corrected experiment is incomplete")

if threshold_report["threshold_selection_dataset"] != "validation_only":
    raise AssertionError("Threshold was not selected using validation only")

normalization = report["categorical_normalization"]

if normalization["verified_training_features"] != 12:
    raise AssertionError("Boolean normalization audit incomplete")

if len(normalization["boolean_features"]) != 12:
    raise AssertionError("Expected 12 normalized Boolean features")

if report["data"]["total_model_inputs"] != 432:
    raise AssertionError("Unexpected model feature count")

primary = threshold_report["operating_points"]["maximum_f1"]
secondary = threshold_report["operating_points"][
    "max_recall_precision_at_least_80"
]

if primary is None or secondary is None:
    raise AssertionError("Required threshold candidate missing")

preserve(MODEL, FROZEN_MODEL)
preserve(VOCAB, FROZEN_VOCAB)

model_hash = sha256(FROZEN_MODEL)
vocab_hash = sha256(FROZEN_VOCAB)

freeze = {
    "experiment": "IEEE-CIS corrected XGBoost model freeze",
    "status": "frozen_before_retrospective_internal_test_diagnostic",
    "selected_model": {
        "name": "XGBoost corrected native categorical model",
        "model_path": str(FROZEN_MODEL),
        "vocabulary_path": str(FROZEN_VOCAB),
        "model_sha256": model_hash,
        "vocabulary_sha256": vocab_hash,
        "best_iteration": report["model"]["best_iteration"],
        "validation_average_precision": (
            report["validation_metrics"]["average_precision"]
        ),
        "validation_roc_auc": (
            report["validation_metrics"]["roc_auc"]
        ),
    },
    "categorical_normalization": normalization,
    "feature_count": 432,
    "primary_threshold": {
        "value": float(primary["threshold"]),
        "selection_rule": "maximum_validation_f1",
        "validation_metrics": primary,
    },
    "secondary_threshold": {
        "value": float(secondary["threshold"]),
        "selection_rule": "maximum_recall_with_precision_at_least_80_percent",
        "validation_metrics": secondary,
    },
    "evaluation_protocol": {
        "model_selection": "validation_only",
        "threshold_selection": "validation_only",
        "internal_test_previous_exposure": True,
        "future_internal_test_evaluation": (
            "retrospective_diagnostic_only"
        ),
        "official_test": "unlabeled_inference_only",
    },
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(freeze, indent=2))

print("\nFrozen model:", FROZEN_MODEL)
print("Frozen vocabulary:", FROZEN_VOCAB)
print("Model SHA-256:", model_hash)
print("Vocabulary SHA-256:", vocab_hash)

print("\nPrimary threshold:", primary["threshold"])
print("Validation F1:", primary["f1"])
print("Secondary threshold:", secondary["threshold"])

print("\nBoolean features corrected:", len(normalization["boolean_features"]))
print("Total model inputs:", freeze["feature_count"])

print("\nFreeze record:", OUTPUT)
print("CORRECTED MODEL FREEZE COMPLETE")
print("=" * 72)
