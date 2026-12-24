from pathlib import Path
import json

ROOT = Path("research/experiments")
OUTPUT = Path("research/reports/IEEE_CIS_BENCHMARK_REPORT.md")
SUMMARY = ROOT / "ieee_cis_benchmark_summary.json"

FILES = {
    "original": "ieee_cis_xgb_baseline.json",
    "extended": "ieee_cis_xgb_baseline_extended.json",
    "corrected": "ieee_cis_xgb_corrected.json",
    "thresholds": "ieee_cis_corrected_threshold_analysis.json",
    "freeze": "ieee_cis_corrected_model_freeze.json",
    "legacy_test": "ieee_cis_internal_test_evaluation.json",
    "retrospective": "ieee_cis_corrected_internal_test_retrospective.json",
}

print("=" * 76)
print("FRAUDSHIELD AI — FINAL IEEE-CIS BENCHMARK REPORT")
print("=" * 76)

data = {}

for key, filename in FILES.items():
    path = ROOT / filename

    if not path.exists():
        raise FileNotFoundError(path)

    data[key] = json.loads(path.read_text())
    print("Verified:", path)

original = data["original"]
extended = data["extended"]
corrected = data["corrected"]
thresholds = data["thresholds"]
freeze = data["freeze"]
legacy = data["legacy_test"]
retrospective = data["retrospective"]

# ------------------------------------------------------------
# Verify critical experiment values before publication.
# ------------------------------------------------------------

assert corrected["status"] == "completed"
assert corrected["data"]["training_rows"] == 413378
assert corrected["data"]["validation_rows"] == 88581
assert corrected["data"]["total_model_inputs"] == 432

assert len(
    corrected["categorical_normalization"]["boolean_features"]
) == 12

assert freeze["feature_count"] == 432
assert freeze["status"] == (
    "frozen_before_retrospective_internal_test_diagnostic"
)

assert retrospective["status"] == (
    "completed_retrospective_diagnostic"
)
assert retrospective["evaluation_type"] == (
    "retrospective_not_independent"
)

assert retrospective["evaluation_controls"]["model_modified"] is False
assert retrospective["evaluation_controls"]["threshold_modified"] is False

primary = freeze["primary_threshold"]
secondary = freeze["secondary_threshold"]

original_metrics = original["validation_metrics"]
extended_metrics = extended["validation_metrics"]
corrected_metrics = corrected["validation_metrics"]
test_metrics = retrospective["metrics"]
legacy_metrics = legacy["metrics"]

# ------------------------------------------------------------
# Formatting helpers.
# ------------------------------------------------------------

def fmt(value, digits=6):
    return f"{float(value):.{digits}f}"


def pct(value):
    return f"{100 * float(value):.2f}%"


def confusion_table(matrix):
    return (
        f"| Actual legitimate | {matrix['true_negatives']:,} | "
        f"{matrix['false_positives']:,} |\n"
        f"| Actual fraud | {matrix['false_negatives']:,} | "
        f"{matrix['true_positives']:,} |"
    )


# ------------------------------------------------------------
# Consolidated machine-readable summary.
# ------------------------------------------------------------

summary = {
    "experiment": "FraudShield AI — IEEE-CIS Fraud Detection",
    "status": "completed_with_retrospective_holdout_limitation",
    "dataset": {
        "training_rows": 413378,
        "validation_rows": 88581,
        "internal_test_rows": 88581,
        "official_test_rows": 506691,
        "training_fraud_rows": 14538,
        "validation_fraud_rows": 3042,
        "internal_test_fraud_rows": 3083,
        "split_method": "chronological TransactionDT split",
    },
    "feature_policy": {
        "categorical": 49,
        "numeric": 382,
        "derived_temporal": 1,
        "total": 432,
        "excluded": [
            "TransactionID",
            "raw TransactionDT",
            "isFraud from model inputs",
            "V107",
        ],
        "boolean_categorical_features_normalized": (
            corrected["categorical_normalization"]["boolean_features"]
        ),
    },
    "validation_models": {
        "original": original_metrics,
        "extended": extended_metrics,
        "corrected": corrected_metrics,
    },
    "selected_model": {
        "name": "Corrected XGBoost native categorical model",
        "best_iteration": corrected["model"]["best_iteration"],
        "average_precision": corrected_metrics["average_precision"],
        "roc_auc": corrected_metrics["roc_auc"],
        "model_path": freeze["selected_model"]["model_path"],
        "model_sha256": freeze["selected_model"]["model_sha256"],
    },
    "threshold": primary,
    "secondary_threshold": secondary,
    "legacy_internal_test": legacy_metrics,
    "corrected_retrospective_internal_test": {
        "metrics": test_metrics,
        "confusion_matrix": retrospective["confusion_matrix"],
        "unseen_categories": retrospective["unseen_categories"],
        "designation": "retrospective_not_independent",
    },
    "research_limitations": [
        "The internal test was inspected before the corrected model was evaluated.",
        "The corrected internal-test evaluation is retrospective, not an untouched independent test.",
        "A temporal validation-to-test generalization gap remains.",
        "The official Kaggle test is unlabeled and was not used for evaluation.",
    ],
}

SUMMARY.parent.mkdir(parents=True, exist_ok=True)
SUMMARY.write_text(json.dumps(summary, indent=2))

# ------------------------------------------------------------
# Research report.
# ------------------------------------------------------------

report = f"""# FraudShield AI
# IEEE-CIS Fraud Detection Benchmark Report

- **Project:** FraudShield AI
- **Experiment:** IEEE-CIS XGBoost native categorical benchmark
- **Report status:** Completed with retrospective holdout limitation
- **Primary framework:** XGBoost {corrected['model']['version']}
- **Evaluation platform:** CPU, Python 3.12, DuckDB and pandas

---

## Abstract

This experiment evaluates gradient-boosted tree models for
financial fraud detection using the IEEE-CIS Fraud Detection dataset.
The workflow includes chronological data splitting, identity-table
integration, feature auditing, native categorical modelling,
temporal validation, threshold selection and retrospective holdout
analysis.

An initial categorical preprocessing defect was identified in
12 Boolean-like categorical fields. The corrected pipeline normalizes
these values before category matching and was retrained using the same
chronological training and validation partitions.

The corrected model achieved validation Average Precision of
**{fmt(corrected_metrics['average_precision'])}** and ROC-AUC of
**{fmt(corrected_metrics['roc_auc'])}**.

The subsequent internal-test evaluation is explicitly classified as
retrospective because the same holdout had been inspected during the
earlier legacy-model evaluation.

## 1. Dataset and experimental design

The benchmark uses the IEEE-CIS Fraud Detection dataset.

| Partition | Rows | Fraud cases |
|---|---:|---:|
| Training | 413,378 | 14,538 |
| Validation | 88,581 | 3,042 |
| Internal test | 88,581 | 3,083 |
| Official unlabeled test | 506,691 | Not available |

The labelled dataset was divided chronologically using
`TransactionDT`, with `TransactionID` used as a deterministic
secondary ordering key.

The training split was used for model fitting and categorical
vocabulary construction. Validation was used for model selection,
early stopping and threshold selection. The internal test was reserved
for final holdout analysis, although it was subsequently exposed to
an earlier model evaluation. The Kaggle official test was not used
for labelled evaluation.

The transaction and identity tables were joined using a left join.
The transaction-level rows were preserved, and `has_identity` was
retained as a model feature.

## 2. Feature engineering and leakage controls

The frozen feature policy contains:

| Feature group | Count |
|---|---:|
| Categorical | 49 |
| Numeric | 382 |
| Derived temporal | 1 |
| **Total model inputs** | **432** |

The derived temporal feature is elapsed time in days relative to the
minimum training `TransactionDT`.

The following fields were excluded from model inputs:

- `TransactionID`, as an identifier.
- Raw `TransactionDT`, while retaining the derived elapsed-time feature.
- `isFraud`, as the prediction target.
- `V107`, because it was constant in training and exhibited variation
  in subsequent chronological partitions.

Missing values were preserved for native tree handling. Features were
not automatically removed solely because of high missingness.
High-cardinality categorical variables were retained through native
XGBoost categorical handling.

## 3. Categorical preprocessing correction

A training-only vocabulary audit detected a case mismatch between
lowercase Boolean-like strings in the Parquet data and capitalized
string representations produced by pandas.

The following 12 categorical features were affected:

{", ".join(sorted(corrected['categorical_normalization']['boolean_features']))}.

The mismatch caused legitimate observed values to fail vocabulary
matching and be treated as missing.

The corrected pipeline lowercases the values in these Boolean-like
fields before category matching. Other categorical values are not
globally lowercased.

The corrected training run verified non-missing category matches for
all 12 fields.

Unseen validation and inference categories are counted and mapped to
missing rather than silently introducing categories outside the
training vocabulary.

## 4. Model configuration

The final corrected model uses XGBoost's histogram tree method with
native categorical feature support.

Key training configuration:

| Parameter | Configuration |
|---|---|
| Estimator | XGBClassifier |
| Tree method | hist |
| Categorical support | Enabled |
| Maximum estimators | 2,400 |
| Maximum depth | 5 |
| Learning rate | 0.05 |
| Maximum category one-hot threshold | 4 |
| Early stopping patience | 120 rounds |
| Class weighting | Unweighted baseline |
| Device | CPU |
| Random seed | 42 |
| Best iteration | {corrected['model']['best_iteration']:,} |

Training and preprocessing were performed using the training partition.
Validation Average Precision was monitored during early stopping.

## 5. Validation results

Three model runs were recorded.

| Model | Average Precision | ROC-AUC | Log Loss | Brier Score |
|---|---:|---:|---:|---:|
| Original baseline | {fmt(original_metrics['average_precision'])} | {fmt(original_metrics['roc_auc'])} | {fmt(original_metrics['log_loss'])} | {fmt(original_metrics['brier_score'])} |
| Extended legacy model | {fmt(extended_metrics['average_precision'])} | {fmt(extended_metrics['roc_auc'])} | {fmt(extended_metrics['log_loss'])} | {fmt(extended_metrics['brier_score'])} |
| **Corrected model** | **{fmt(corrected_metrics['average_precision'])}** | **{fmt(corrected_metrics['roc_auc'])}** | **{fmt(corrected_metrics['log_loss'])}** | **{fmt(corrected_metrics['brier_score'])}** |

The corrected model achieved the strongest Average Precision,
ROC-AUC and Brier Score among the three recorded runs. The original
baseline had lower (better) Log Loss (0.082264 versus 0.083543 for
the corrected model).

The corrected validation precision-recall trade-off at threshold
0.5 was:

- Precision: {pct(corrected_metrics['threshold_0_5']['precision'])}
- Recall: {pct(corrected_metrics['threshold_0_5']['recall'])}
- F1-score: {fmt(corrected_metrics['threshold_0_5']['f1'])}

## 6. Validation threshold selection

The primary operating threshold was selected by maximizing validation
F1-score.

**Primary threshold: {fmt(primary['value'], 9)}**

| Metric | Validation result |
|---|---:|
| Precision | {pct(primary['validation_metrics']['precision'])} |
| Recall | {pct(primary['validation_metrics']['recall'])} |
| F1-score | {fmt(primary['validation_metrics']['f1'])} |
| F2-score | {fmt(primary['validation_metrics']['f2'])} |
| True positives | {primary['validation_metrics']['TP']:,} |
| False positives | {primary['validation_metrics']['FP']:,} |
| False negatives | {primary['validation_metrics']['FN']:,} |
| True negatives | {primary['validation_metrics']['TN']:,} |

A secondary operating point was retained for a precision-constrained
scenario.

**Secondary threshold: {fmt(secondary['value'], 9)}**

Its validation precision was
{pct(secondary['validation_metrics']['precision'])}, and its recall
was {pct(secondary['validation_metrics']['recall'])}.

The primary threshold was frozen before retrospective evaluation.
No threshold was selected using internal-test labels.

## 7. Retrospective internal-test evaluation

The corrected frozen model was subsequently evaluated on all
88,581 internal-test rows using the frozen primary threshold.

**This is a retrospective diagnostic, not an independent test result.**

The same internal-test holdout had already been inspected during an
earlier evaluation with legacy categorical preprocessing.

| Metric | Corrected retrospective result |
|---|---:|
| Average Precision | {fmt(test_metrics['average_precision'])} |
| ROC-AUC | {fmt(test_metrics['roc_auc'])} |
| Precision | {pct(test_metrics['precision'])} |
| Recall | {pct(test_metrics['recall'])} |
| F1-score | {fmt(test_metrics['f1'])} |
| F2-score | {fmt(test_metrics['f2'])} |
| Log Loss | {fmt(test_metrics['log_loss'])} |
| Brier Score | {fmt(test_metrics['brier_score'])} |
| Specificity | {pct(test_metrics['specificity'])} |
| False-positive rate | {pct(test_metrics['false_positive_rate'])} |

### Confusion matrix

| Actual class | Predicted legitimate | Predicted fraud |
|---|---:|---:|
{confusion_table(retrospective['confusion_matrix'])}

The corrected model detected
{retrospective['confusion_matrix']['true_positives']:,} fraud cases
and generated
{retrospective['confusion_matrix']['false_positives']:,} false alarms.

## 8. Temporal generalization and categorical drift

Validation Average Precision was
{fmt(corrected_metrics['average_precision'])}, while retrospective
internal-test Average Precision was
{fmt(test_metrics['average_precision'])}.

This is a material temporal generalization gap. It warrants further
investigation into temporal distribution shift, category drift and
changes in transaction behaviour.

After Boolean normalization, the retrospective categorical audit
recorded
{retrospective['unseen_categories']['total_occurrences']:,}
unseen category-value occurrences across all categorical feature
columns.

The most prominent remaining unseen categories included:

| Feature | Unseen occurrences |
|---|---:|
| id_31 | 8,068 |
| id_13 | 3,667 |
| card1 | 1,210 |
| DeviceInfo | 500 |
| id_30 | 143 |
| id_33 | 125 |

These are feature-value occurrences, not unique transactions.
They are counted before unseen values are mapped to missing.

## 9. Reproducibility artifacts

### Frozen corrected model

- Model: `{freeze['selected_model']['model_path']}`
- Categorical vocabulary:
  `{freeze['selected_model']['vocabulary_path']}`
- Freeze record: `research/experiments/ieee_cis_corrected_model_freeze.json`
- Model SHA-256:
  `{freeze['selected_model']['model_sha256']}`
- Vocabulary SHA-256:
  `{freeze['selected_model']['vocabulary_sha256']}`

### Experiment reports

- `research/experiments/ieee_cis_xgb_baseline.json`
- `research/experiments/ieee_cis_xgb_baseline_extended.json`
- `research/experiments/ieee_cis_xgb_corrected.json`
- `research/experiments/ieee_cis_corrected_threshold_analysis.json`
- `research/experiments/ieee_cis_corrected_internal_test_retrospective.json`

### Prediction artifacts

- `artifacts/predictions/ieee_cis_xgb_corrected_validation.parquet`
- `artifacts/predictions/ieee_cis_corrected_internal_test_retrospective.parquet`

## 10. Limitations and future work

1. The corrected internal-test result is retrospective because the
   same holdout was previously inspected. It must not be described as
   an untouched independent evaluation.

2. The validation-to-internal-test performance gap indicates that
   temporal generalization requires further research.

3. The remaining unseen categorical values should be monitored and
   investigated, particularly for `id_31`, `id_13`, `card1` and
   `DeviceInfo`.

4. The current benchmark is a tabular XGBoost baseline. It does not
   establish that graph-based fraud detection will improve performance.

5. The official Kaggle test is unlabeled and has not been evaluated.

Future work should include temporal drift analysis, calibration,
cost-sensitive operating-point analysis, graph-based modelling and
comparison against suitable alternative tabular learners.

## 11. Conclusion

The IEEE-CIS experiment establishes a reproducible tabular fraud
detection baseline with a chronological split and a corrected native
categorical preprocessing pipeline.

The corrected XGBoost model achieved validation Average Precision
of **{fmt(corrected_metrics['average_precision'])}** and ROC-AUC of
**{fmt(corrected_metrics['roc_auc'])}**.

The experiment also identified and corrected a Boolean category
encoding defect affecting 12 fields. The corrected model and
validation-derived threshold have been frozen with recorded hashes.

The internal-test results provide useful retrospective evidence, but
not a fresh independent estimate of generalization performance.
That limitation is retained explicitly in this report.
"""

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(report, encoding="utf-8")

print("\nREPORT GENERATED")
print("-" * 60)
print("Research report:", OUTPUT)
print("Machine-readable summary:", SUMMARY)
print("Report size:", f"{OUTPUT.stat().st_size:,}", "bytes")
print("Summary size:", f"{SUMMARY.stat().st_size:,}", "bytes")
print("\nAll source reports and critical values verified.")
print("FINAL IEEE-CIS REPORT GENERATION COMPLETE")
print("=" * 76)
