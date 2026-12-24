from pathlib import Path
import hashlib
import json
import shutil

EXTENDED_REPORT = Path(
    "research/experiments/ieee_cis_xgb_baseline_extended.json"
)
THRESHOLD_REPORT = Path(
    "research/experiments/ieee_cis_extended_threshold_analysis.json"
)

MODEL_SOURCE = Path(
    "artifacts/models/ieee_cis_xgb_baseline_extended.json"
)
VOCAB_SOURCE = Path(
    "artifacts/models/ieee_cis_xgb_baseline_extended_categories.json"
)
PREDICTIONS = Path(
    "artifacts/predictions/ieee_cis_xgb_baseline_extended_validation.parquet"
)

MODEL_FROZEN = Path("artifacts/models/ieee_cis_xgb_frozen.json")
VOCAB_FROZEN = Path(
    "artifacts/models/ieee_cis_xgb_frozen_categories.json"
)
OUTPUT = Path("research/experiments/ieee_cis_model_freeze.json")


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preserve_artifact(source, destination):
    if not source.exists():
        raise FileNotFoundError(source)

    if destination.exists():
        if sha256(source) != sha256(destination):
            raise RuntimeError(
                f"Existing frozen artifact differs: {destination}"
            )
    else:
        shutil.copy2(source, destination)


print("=" * 72)
print("FRAUDSHIELD AI — MODEL AND THRESHOLD FREEZE")
print("=" * 72)

extended = load_json(EXTENDED_REPORT)
thresholds = load_json(THRESHOLD_REPORT)

if extended["status"] != "completed":
    raise AssertionError("Extended experiment is not completed")

controls = extended["leakage_controls"]

if controls["internal_test_accessed"]:
    raise AssertionError("Internal test was accessed during training")

if controls["official_test_accessed"]:
    raise AssertionError("Official test was accessed during training")

primary = thresholds["operating_points"]["maximum_f1"]
secondary = thresholds["operating_points"][
    "max_recall_precision_at_least_80"
]

if primary is None or secondary is None:
    raise AssertionError("Required threshold candidate is missing")

primary_threshold = float(primary["threshold"])

if not 0.0 < primary_threshold < 1.0:
    raise AssertionError("Invalid primary threshold")

if thresholds["threshold_selection_dataset"] != "validation_only":
    raise AssertionError("Threshold was not selected on validation only")

if thresholds["internal_test_accessed"]:
    raise AssertionError("Internal test was accessed during threshold selection")

if thresholds["official_test_accessed"]:
    raise AssertionError("Official test was accessed during threshold selection")

if not PREDICTIONS.exists():
    raise FileNotFoundError(PREDICTIONS)

print("\nSTEP 1: PRESERVE SELECTED MODEL")
print("-" * 60)

preserve_artifact(MODEL_SOURCE, MODEL_FROZEN)
preserve_artifact(VOCAB_SOURCE, VOCAB_FROZEN)

model_hash = sha256(MODEL_FROZEN)
vocab_hash = sha256(VOCAB_FROZEN)

print("Frozen model:", MODEL_FROZEN)
print("Frozen categories:", VOCAB_FROZEN)
print("Model SHA-256:", model_hash)
print("Vocabulary SHA-256:", vocab_hash)

print("\nSTEP 2: FREEZE VALIDATION DECISIONS")
print("-" * 60)

print("Primary threshold:", primary_threshold)
print("Selection rule: maximum validation F1")
print("Validation precision:", primary["precision"])
print("Validation recall:", primary["recall"])
print("Validation F1:", primary["f1"])

print("\nSecondary candidate:")
print("Threshold:", secondary["threshold"])
print("Precision:", secondary["precision"])
print("Recall:", secondary["recall"])

freeze = {
    "experiment": "FraudShield AI IEEE-CIS model freeze",
    "status": "frozen_before_internal_test_evaluation",
    "selected_model": {
        "name": "XGBoost IEEE-CIS extended baseline",
        "model_path": str(MODEL_FROZEN),
        "categories_path": str(VOCAB_FROZEN),
        "model_sha256": model_hash,
        "categories_sha256": vocab_hash,
        "best_iteration": extended["model"]["best_iteration"],
        "validation_average_precision": (
            extended["validation_metrics"]["average_precision"]
        ),
        "validation_roc_auc": (
            extended["validation_metrics"]["roc_auc"]
        ),
    },
    "primary_threshold": {
        "value": primary_threshold,
        "selection_rule": "maximum_validation_f1",
        "validation_metrics": primary,
    },
    "secondary_threshold_candidate": {
        "value": float(secondary["threshold"]),
        "selection_rule": "maximum_recall_with_precision_at_least_80_percent",
        "validation_metrics": secondary,
    },
    "validation_prediction_artifact": str(PREDICTIONS),
    "feature_count": 432,
    "evaluation_protocol": {
        "threshold_selected_on": "validation",
        "model_selected_on": "validation",
        "internal_test_status": "untouched_and_reserved_for_final_evaluation",
        "official_test_status": "unlabeled_and_reserved_for_inference",
        "no_threshold_adjustment_after_internal_test": True,
    },
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(freeze, indent=2))

print("\nFreeze record saved:", OUTPUT)
print("\nMODEL FREEZE COMPLETE")
print("=" * 72)
