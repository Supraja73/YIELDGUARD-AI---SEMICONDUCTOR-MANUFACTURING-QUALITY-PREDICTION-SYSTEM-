# adv-001 status (advanced model selection): honest state of the work

Protocol: development rows only (1,253 rows, 83 failures), repeated stratified 5-fold x 3 CV with seed 42 (identical folds for every
candidate and for the legacy model). The 314-row hold-out set (21 failures) has NOT been touched; `devdata.holdout_rows()` is locked
until `frozen.json` exists and is single-use. Corrected (Nadeau-Bengio) SE of a CV-mean difference is about 0.03 AP.

## Done
| Phase | What was run | Result |
|---|---|---|
| 1 Audit | `audit.py` (13 checks) | No leakage / label / split error. Weakness = hard low-signal problem + narrow earlier search. **Early-vs-late feature drift AUC 0.989**; legacy RF trained on first 70% by time and tested on last 30% gives **AP 0.093 / AUC 0.581 vs 0.210 / 0.729 in random CV**: random-split numbers are optimistic. |
| 2 Protocol | folds/locks | Legacy RF replicated inside the new framework: AP 0.2105 vs 0.2096 recorded. |
| 3 Models | LR (l1/l2/en), RBF-SVM, RF, ExtraTrees, XGBoost, LightGBM, HistGB | Trees ~0.21 +- 0.01; SVM 0.19; HGB 0.18; LR 0.17. |
| 4 Preprocessing | 11 recipes x (LR, SVM, ET) | All within noise; KNN imputation, missing indicators, MI/ANOVA/L1 selection, PCA did not beat plain median imputation. |
| 5 Imbalance | none/class-weight/RUS/SMOTE/ADASYN on ET, RF, XGB | No consistent winner (ET best unweighted 0.230+-0.069; RF best with SMOTE/ADASYN 0.223; XGB best class-weighted 0.220). |
| 6 Ensembles | rank-average screening; in-fold calibrated soft voting x2 | Screening 0.243 (optimistic, 25 combos). **Proper voting: ET+RF+XGB 0.173, ET+RF+LGBM 0.168 (both worse than legacy 0.210, p~0.95).** Stacking crashed (wrappers lacked `predict`); fixed, one-split smoke test OK (AP 0.198), full CV not yet run. |

Best single model so far: ExtraTrees (unweighted, max_features=0.05, leaf 3): AP 0.230 +- 0.069, +0.019 vs legacy, corrected one-sided p = 0.31 (not significant), won 8 of 15 folds.

## Not done
Stacking CV run; in-fold rank-average ensemble; nested CV; temporal-robustness check of finalists; threshold policy table; freeze; single hold-out evaluation; SHAP for ET/XGB/LGBM/ensembles; integration as a new model version; docs/report; tests for new code.

## Replacement rule (fixed before results)
Replace the legacy model only if corrected one-sided paired p < 0.10 on CV AP. So far NO candidate meets it.
