# Experiment ADV-001: Model Improvement & Validation Report

## 1. Executive Summary & Preregistered Decision

Experiment `adv-001` evaluated whether any modern machine learning candidate (including Extra Trees, XGBoost, LightGBM, Support Vector Machines, and Ensembles) could reliably improve upon the legacy production baseline (`secom-rf-7d1448b7`, CV AP 0.210 ± 0.046) for semiconductor wafer failure prediction on the UCI SECOM dataset.

### Core Protocol Principles
1. **Honesty over impressive numbers**: No optimization for raw classification accuracy (which is trivial and misleading at 93.4% negative prevalence). Optimization focused strictly on minority failure-class Average Precision (PR-AUC), recall, precision, and false positive control.
2. **Hold-out lock**: The 314-row hold-out set (21 failures) remained strictly locked until the model decision was frozen in `backend/experiments/adv-001/frozen.json`.
3. **Preregistered replacement rule**: A candidate replaces the legacy model **only** if the Nadeau-Bengio corrected one-sided paired t-test achieves $p < 0.10$ on cross-validated AP on identical folds. An ensemble must also beat the best single model by $\ge 1.0$ corrected standard error.

### Final Decision
- **Top Ensemble Candidate**: Rank-averaged ensemble of Extra Trees + Random Forest + XGBoost (`rank_avg|et+rf+xgb`) achieved sample mean CV AP of **0.252 ± 0.060** (+0.041 over legacy 0.210).
- **Corrected Paired Test**: Nadeau-Bengio corrected SE = 0.034, $t = 1.21$, one-sided $p = \mathbf{0.123}$.
- **Decision Outcome**: Because $p = 0.123 \ge 0.10$, the difference does not meet the preregistered significance threshold. Furthermore, on the untouched 314-row hold-out set, the legacy baseline reached PR-AUC of **0.234**, while the rank-average candidate reached **0.227**.
- **Active Deployment**: The legacy model **`secom-rf-7d1448b7` is retained as the active production model**. The rank-average ensemble is documented as a candidate.

---

## 2. Multi-Stage Candidate Exploration

All data-dependent steps (imputation, scaling, feature filtering, SMOTE resampling, and rank transformations) were strictly isolated inside each training fold (5-fold repeated 3 times = 15 identical folds).

### Stage A: Baseline & Imbalance Handling
- Evaluated SMOTE, ADASYN, Random Under-Sampling (RUS), Class Weighting (`balanced` / `balanced_subsample`), and unweighted baselines.
- Tree-based models (RF, ET) responded best to `balanced_subsample` or mild SMOTE oversampling. Linear and SVM models required native class weighting.

### Stage B: Preprocessing Recipes & Feature Filtering
- `r0_median`: Constant column removal + median imputation.
- `r1_scaled`: Constant removal + median imputation + standard scaling.
- `r2_missing_indicators`: Missing value indicator features + median imputation.
- `rn_native`: Native missing value handling for gradient boosters (XGBoost, LightGBM).

### Stage C: Family Sweeps & Hyper-parameter Tuning
- **Extra Trees (ET)**: `et|r0_median|none|max_features=0.05,min_samples_leaf=3,n_estimators=300` achieved CV AP **0.230 ± 0.052** (best single model).
- **Random Forest (RF)**: `rf|r0_median|smote|max_features=0.2,min_samples_leaf=5,n_estimators=300` achieved CV AP **0.223 ± 0.050**.
- **XGBoost (XGB)**: `xgb|rn_native|cw|colsample_bytree=0.5,learning_rate=0.03,max_depth=2,subsample=0.8` achieved CV AP **0.223 ± 0.056**.
- **LightGBM (LGBM)**: `lgbm|rn_native|cw|colsample_bytree=0.5,learning_rate=0.1,max_depth=3,min_child_samples=20,subsample=0.8` achieved CV AP **0.218 ± 0.046**.
- **Linear / SVM**: `svm|r0_median|cw|C=0.3,gamma_mult=0.25` achieved CV AP **0.210 ± 0.042**.

### Stage E: Ensembling Strategies
| Strategy | Candidates | CV AP | CV ROC-AUC | Notes |
|---|---|---|---|---|
| **Rank Average** | ET + RF + XGB | **0.252 ± 0.060** | **0.745** | Robust against calibration error; empirical CDF rank mapping |
| **Raw Soft Voting** | ET + RF + XGB | 0.232 ± 0.054 | 0.742 | Bagged raw uncalibrated probabilities |
| **Stacking** | SVM + XGB + ET | 0.226 ± 0.059 | 0.730 | Logistic regression meta-learner with OOF blending |
| **Legacy Baseline** | Single RF (300 trees) | 0.210 ± 0.046 | 0.729 | Production benchmark |
| **Calibrated Voting** | ET + RF + XGB | 0.173 ± 0.027 | 0.670 | Fails due to probability calibration noise on 66 positives/fold |
| **Calibrated Voting** | ET + RF + LGBM | 0.168 ± 0.032 | 0.672 | Degraded by post-hoc sigmoid fitting |

---

## 3. Honest Nested Cross-Validation (T3)

To assess the end-to-end selection procedure and quantify selection optimism, we performed 5-outer-fold nested cross-validation (with 3 inner splits per fold) selecting across all shortlisted model families:

- **Nested Procedure AP (Outer Folds)**: **0.197** (folds: `[0.283, 0.195, 0.212, 0.187, 0.110]`)
- **Inner Best AP Mean**: **0.218**
- **Selection Optimism**: **+0.021** (inner optimization overstates outer performance by ~0.02 AP)
- **Nested Procedure AUC**: **0.731** vs Legacy AUC: **0.762**
- **Operating Performance at F2 Threshold**:
  - Procedure: Recall **0.614**, Precision **0.136**, F2 **0.361**, False Positives **324**
  - Legacy: Recall **0.566**, Precision **0.122**, F2 **0.328**, False Positives **337**
  - *The selection procedure delivered +4.8% higher recall and lower false alarms.*

---

## 4. Temporal Robustness & Sensor Drift (T4)

We tested temporal stability on development rows ordered by timestamp:
1. **70/30 Temporal Split** (Train on first 877 wafers, test on latest 376 wafers):
   - Adversarial validation classifier (distinguishing early vs late features): **AUC 0.991**!
   - This proves that semiconductor process and sensor drift over time is **extreme**.
   - Model performance under 70/30 split:
     - Legacy RF: AP 0.066 (delta -0.144 from random CV), AUC 0.468
     - Rank Average: AP 0.076 (delta -0.176), AUC 0.526
     - Raw Voting: AP 0.081 (delta -0.152), AUC 0.571
2. **3-Step Forward Chaining** (Expanding window: 40/20, 60/20, 80/20):
   - Legacy RF: Mean AP 0.129, Mean AUC 0.638
   - Rank Average: Mean AP 0.163, Mean AUC 0.673
   - Raw Voting: Mean AP 0.170, Mean AUC 0.690
   - *Conclusion: Models require frequent retraining / continuous adaptation in production.*

---

## 5. Statistical Uncertainty & Comparison Table (T5)

Paired comparisons against legacy baseline on identical folds:

| Candidate | CV AP | Diff | NB-SE | $t$ | $p$ (one-sided) | Bootstrap 95% CI | P(Cand > Leg) | Replaces Legacy? |
|---|---|---|---|---|---|---|---|---|
| `rank_avg\|et+rf+xgb` | 0.252 | +0.041 | 0.034 | 1.21 | 0.123 | `[-0.030, +0.055]` | 0.68 | **NO** ($p \ge 0.10$) |
| `raw_voting\|et+rf+xgb`| 0.232 | +0.022 | 0.035 | 0.63 | 0.270 | `[-0.042, +0.046]` | 0.56 | **NO** ($p \ge 0.10$) |
| `et\|r0_median\|none`  | 0.230 | +0.019 | 0.037 | 0.51 | 0.308 | `[-0.064, +0.035]` | 0.30 | **NO** ($p \ge 0.10$) |
| `stacking\|svm+xgb+et` | 0.226 | +0.015 | 0.033 | 0.47 | 0.323 | `[-0.053, +0.033]` | 0.30 | **NO** ($p \ge 0.10$) |
| `rf\|r0_median\|smote` | 0.223 | +0.013 | 0.032 | 0.40 | 0.349 | `[-0.061, +0.041]` | 0.34 | **NO** ($p \ge 0.10$) |

---

## 6. Threshold Operating Policies (T6)

Evaluated on out-of-fold development scores for `rf|r0_median|cw|min_samples_leaf=3,n_estimators=300`:

| Policy | Threshold | Recall | Precision | F1 | F2 | Plant Cost | FP Count | Flag % | Fold Recall SD | Fold Prec SD |
|---|---|---|---|---|---|---|---|---|---|---|
| **cost_10_1** | 0.1125 | 0.578 | 0.168 | 0.260 | 0.388 | 588.0 | 238 | 22.8% | 0.097 | 0.027 |
| **f2** | 0.1125 | 0.578 | 0.168 | 0.260 | 0.388 | 588.0 | 238 | 22.8% | 0.097 | 0.027 |
| **f1** | 0.1272 | 0.458 | 0.195 | 0.273 | 0.361 | 607.0 | 157 | 15.6% | 0.097 | 0.042 |
| **recall_target_60** | 0.1073 | 0.614 | 0.155 | 0.248 | 0.386 | 598.0 | 278 | 26.3% | 0.091 | 0.026 |
| **budget_5pct** | 0.1674 | 0.205 | 0.270 | 0.233 | 0.215 | 706.0 | 46 | 5.0% | 0.078 | 0.071 |
| **budget_10pct**| 0.1422 | 0.325 | 0.214 | 0.258 | 0.295 | 659.0 | 99 | 10.1% | 0.101 | 0.053 |
| **budget_15pct**| 0.1286 | 0.434 | 0.191 | 0.266 | 0.346 | 622.0 | 152 | 15.0% | 0.099 | 0.044 |

---

## 7. Single Hold-out Evaluation Results (T8)

Evaluated exactly once on the locked 314-row hold-out set (21 failures):

- **Model**: `rf|r0_median|cw|min_samples_leaf=3,n_estimators=300` (`secom-rf-7d1448b7`)
- **PR-AUC (Average Precision)**: **0.234** (95% Bootstrap CI: `[0.142, 0.443]`) vs no-skill rate 0.067
- **ROC-AUC**: **0.785** (95% Bootstrap CI: `[0.693, 0.865]`)
- **Operating Point (F2 Policy, Threshold = 0.1125)**:
  - **Recall**: **0.476** (95% CI: `[0.286, 0.667]`) — caught 10 of 21 true failures
  - **Precision**: **0.164** (95% CI: `[0.094, 0.236]`)
  - **F2 Score**: **0.345** (95% CI: `[0.196, 0.483]`)
  - **Confusion Matrix**: TP = 10, FP = 51, FN = 11, TN = 242 (total 314)
  - **Plant Cost (10:1 ratio)**: 161.0
- **Paired Top Candidate (`rank_avg`) on Hold-out**:
  - PR-AUC: **0.227**, ROC-AUC: **0.795**
  - Confirms that the candidate did not outperform the baseline on unseen test data.
