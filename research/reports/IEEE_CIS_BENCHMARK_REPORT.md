# FraudShield AI
# IEEE-CIS Fraud Detection Benchmark Report

- **Project:** FraudShield AI
- **Experiment:** IEEE-CIS XGBoost native categorical benchmark
- **Report status:** Completed with retrospective holdout limitation
- **Primary framework:** XGBoost 3.5.0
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
**0.634969** and ROC-AUC of
**0.922317**.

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

M1, M2, M3, M5, M6, M7, M8, M9, id_35, id_36, id_37, id_38.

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
| Best iteration | 1,526 |

Training and preprocessing were performed using the training partition.
Validation Average Precision was monitored during early stopping.

## 5. Validation results

Three model runs were recorded.

| Model | Average Precision | ROC-AUC | Log Loss | Brier Score |
|---|---:|---:|---:|---:|
| Original baseline | 0.620180 | 0.920306 | 0.082264 | 0.019418 |
| Extended legacy model | 0.624705 | 0.917752 | 0.084259 | 0.019365 |
| **Corrected model** | **0.634969** | **0.922317** | **0.083543** | **0.019208** |

The corrected model achieved the strongest Average Precision,
ROC-AUC and Brier Score among the three recorded runs. The original
baseline had lower (better) Log Loss (0.082264 versus 0.083543 for
the corrected model).

The corrected validation precision-recall trade-off at threshold
0.5 was:

- Precision: 90.02%
- Recall: 39.15%
- F1-score: 0.545704

## 6. Validation threshold selection

The primary operating threshold was selected by maximizing validation
F1-score.

**Primary threshold: 0.163896322**

| Metric | Validation result |
|---|---:|
| Precision | 71.40% |
| Recall | 54.08% |
| F1-score | 0.615413 |
| F2-score | 0.568339 |
| True positives | 1,645 |
| False positives | 659 |
| False negatives | 1,397 |
| True negatives | 84,880 |

A secondary operating point was retained for a precision-constrained
scenario.

**Secondary threshold: 0.244274944**

Its validation precision was
80.00%, and its recall
was 49.18%.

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
| Average Precision | 0.529132 |
| ROC-AUC | 0.889237 |
| Precision | 61.28% |
| Recall | 45.54% |
| F1-score | 0.522516 |
| F2-score | 0.480066 |
| Log Loss | 0.102036 |
| Brier Score | 0.022537 |
| Specificity | 98.96% |
| False-positive rate | 1.04% |

### Confusion matrix

| Actual class | Predicted legitimate | Predicted fraud |
|---|---:|---:|
| Actual legitimate | 84,611 | 887 |
| Actual fraud | 1,679 | 1,404 |

The corrected model detected
1,404 fraud cases
and generated
887 false alarms.

## 8. Temporal generalization and categorical drift

Validation Average Precision was
0.634969, while retrospective
internal-test Average Precision was
0.529132.

This is a material temporal generalization gap. It warrants further
investigation into temporal distribution shift, category drift and
changes in transaction behaviour.

After Boolean normalization, the retrospective categorical audit
recorded
13,987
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

- Model: `artifacts/models/ieee_cis_xgb_corrected_frozen.json`
- Categorical vocabulary:
  `artifacts/models/ieee_cis_xgb_corrected_frozen_categories.json`
- Freeze record: `research/experiments/ieee_cis_corrected_model_freeze.json`
- Model SHA-256:
  `b327e719ea849eca84766844b5ad772eb9d6a2d1ce28b09c4394fa794c8e80b5`
- Vocabulary SHA-256:
  `df028a0df6ed1661e2afcaa26beb4213015f8a14ff6be80fdc25d73123c235ab`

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
of **0.634969** and ROC-AUC of
**0.922317**.

The experiment also identified and corrected a Boolean category
encoding defect affecting 12 fields. The corrected model and
validation-derived threshold have been frozen with recorded hashes.

The internal-test results provide useful retrospective evidence, but
not a fresh independent estimate of generalization performance.
That limitation is retained explicitly in this report.
