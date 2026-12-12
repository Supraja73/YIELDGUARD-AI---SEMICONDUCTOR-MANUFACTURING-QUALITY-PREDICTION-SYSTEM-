# Measured results: run `7d1448b7`

Generated from `artifacts/` by `python -m yieldguard_ml report-md`. Created 2026-10-27T18:54:05.884467+00:00. Seed 42. Environment: {'numpy': '2.5.4', 'pandas': '3.1.0', 'python': '3.12.3', 'scikit-learn': '1.9.1'}.

## Data

- Source of the files used: **mirror**. UCI unreachable from build sandbox; GitHub copy aimwts/ai_semicon-Data-Analysis verified against documented SECOM invariants
- Data fingerprint (sha256 over both raw files): `33d883a4dadaa7776c84a9e54d2e5d5a382954dc3eb7c9e0f024b170b524b9df`
- 1567 samples, 590 features, 104 failures (6.6%), time span 2008-07-19 11:55:00 to 2008-10-17 06:07:00
- Missing values: 41,951 cells (4.5%); 28 columns over 50% missing; 116 constant columns
- Duplicate feature rows: 0 (conflicting labels: 0)

## Split

Stratified random hold-out, seed 42. Train 1253 (83 failures); test 314 (21 failures). The test set was evaluated once, after model, calibration and threshold decisions were fixed.

## Cross-validation on the training portion (model comparison)

5-fold x 3 repeats, identical folds for every candidate. Mean ± standard deviation across folds.

| Candidate | Family | Avg. precision (PR-AUC) | ROC-AUC |
|---|---|---|---|
| `rf_leaf3_balanced_subsample` **(selected)** | random_forest | 0.210 ± 0.046 | 0.729 ± 0.037 |
| `rf_leaf1_balanced_subsample` | random_forest | 0.205 ± 0.046 | 0.710 ± 0.037 |
| `rf_leaf3_none` | random_forest | 0.199 ± 0.061 | 0.711 ± 0.040 |
| `hgb_d5_none` | hist_gradient_boosting | 0.194 ± 0.064 | 0.705 ± 0.048 |
| `hgb_d5_balanced` | hist_gradient_boosting | 0.193 ± 0.062 | 0.692 ± 0.033 |
| `hgb_d3_none` | hist_gradient_boosting | 0.184 ± 0.051 | 0.693 ± 0.055 |
| `rf_leaf1_none` | random_forest | 0.178 ± 0.042 | 0.702 ± 0.035 |
| `hgb_d3_balanced` | hist_gradient_boosting | 0.176 ± 0.039 | 0.701 ± 0.030 |
| `lr_C0.003_balanced` | logistic_regression | 0.143 ± 0.036 | 0.659 ± 0.041 |
| `lr_C0.003_none` | logistic_regression | 0.143 ± 0.033 | 0.672 ± 0.044 |
| `lr_C0.3_balanced` | logistic_regression | 0.141 ± 0.036 | 0.643 ± 0.048 |
| `lr_C0.03_none` | logistic_regression | 0.139 ± 0.036 | 0.645 ± 0.036 |
| `lr_C0.3_none` | logistic_regression | 0.138 ± 0.035 | 0.633 ± 0.038 |
| `lr_C0.03_balanced` | logistic_regression | 0.137 ± 0.033 | 0.640 ± 0.044 |
| `baseline` | baseline | 0.066 ± 0.002 | 0.500 ± 0.000 |

Selection rule (fixed before the test set was used): one-standard-error on mean CV average precision, ties to the simplest family. Best family by mean AP: `random_forest`; eligible within one standard error (0.0118): random_forest; chosen: **random_forest**.

Validation gate (cross-validation only): **passed**. mean CV average precision 0.210 vs baseline 0.066; margin 0.144 > 2 SE (0.024)

## Calibration (out-of-fold, selected model)

| | Brier | Brier skill | ECE |
|---|---|---|---|
| raw | 0.0590 | 0.047 | 0.029 |
| sigmoid | 0.0582 | 0.060 | 0.014 |

use sigmoid calibration only if out-of-fold Brier improves; scores are called calibrated only if ECE <= 0.03 and Brier skill > 0.0; the published label also requires the hold-out ECE and Brier skill to meet the same bounds (reporting only). Sigmoid calibration applied: **True**. Scores declared calibrated: **False**.

## Hold-out test results (each model at its own cross-validated threshold)

No-skill PR-AUC on the test set equals its failure rate, 0.067.

| Version | Status | Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | Bal. acc. | Accuracy | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `secom-rf-7d1448b7` | active | 0.0784 | 0.184 | 0.429 | 0.257 | 0.234 | 0.785 | 0.646 | 0.834 | 253 | 40 | 12 | 9 |
| `secom-baseline-7d1448b7` | candidate | 0.0668 | n/a | 0.000 | 0.000 | 0.067 | 0.500 | 0.500 | 0.933 | 293 | 0 | 21 | 0 |
| `secom-hgb-7d1448b7` | candidate | 0.0212 | 0.138 | 0.429 | 0.209 | 0.178 | 0.707 | 0.619 | 0.783 | 237 | 56 | 12 | 9 |
| `secom-lr-7d1448b7` | candidate | 0.4327 | 0.119 | 0.714 | 0.204 | 0.168 | 0.717 | 0.668 | 0.627 | 182 | 111 | 6 | 15 |

### Uncertainty for the selected model `secom-rf-7d1448b7`

The test set has only 21 failures, so estimates are imprecise. 95% stratified-bootstrap intervals over the test set:

| Metric | Estimate | 95% interval |
|---|---|---|
| PR-AUC | 0.234 | 0.142 to 0.443 |
| Failure precision | 0.184 | 0.102 to 0.273 |
| Failure recall | 0.429 | 0.238 to 0.619 |
| F1 | 0.257 | 0.141 to 0.373 |
| ROC-AUC | 0.785 | 0.693 to 0.865 |
| Balanced accuracy | 0.646 | 0.542 to 0.750 |
| Accuracy | 0.834 | 0.793 to 0.873 |

### Threshold policy

`min_expected_cost` on out-of-fold training scores; missed failure = 10.0 units, false alarm = 1.0 unit. Costs are documented assumptions, not measured plant costs. On training folds it flagged 22.5% of samples with recall 0.566 and precision 0.167.

## Reading these results

These numbers describe one random hold-out split of one dataset from one fab period. They do not establish performance on future production data.
