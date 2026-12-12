# Known Limitations & Empirical Findings

## Model and Evaluation
- **Minority class sample size limits statistical power**: The development set contains only 83 failures out of 1,253 wafers, and the hold-out set contains 21 failures out of 314 wafers. With ~16 failures per validation fold, standard errors of CV differences are approximately 0.030 to 0.035. An observed mean CV improvement of +0.041 (achieved by rank averaging) does not achieve statistical significance ($p = 0.123 \ge 0.10$).
- **Severe sensor drift over time**: Adversarial validation comparing the earliest 70% of wafers to the latest 30% by timestamp achieved an AUC of **0.991**, indicating nearly complete separation of sensor distributions over time. Under a 70/30 time-ordered split, minority PR-AUC dropped from ~0.21–0.25 down to ~0.07–0.08 across all models. In an operating fab, models cannot rely on static batch training; they require continuous online updating and sensor drift recalibration.
- **Selection optimism quantified**: In nested 5-outer-fold cross-validation, inner optimization CV mean AP was 0.218, whereas untouched outer fold AP was 0.197, demonstrating a measured selection optimism of +0.021.
- **Threshold transfer across splits**: Scores from models refitted on the entire development set occupy a slightly different scale than cross-validation out-of-fold scores. Operating metrics (precision, recall, false positive counts) vary across folds; on the hold-out set at threshold 0.1125, the model achieved recall 0.476 (10 of 21 failures caught) with 51 false alarms.
- **Scores are not declared calibrated**: Calibrating probabilities on 83 positives is imprecise (out-of-fold ECE ~0.03, hold-out ECE ~0.036). The user interface therefore presents raw model risk scores rather than true posterior probabilities.
- **Explanations describe the model, not the physical process**: Sensor features are anonymized (`feature_001` through `feature_590`), so SHAP feature attributions indicate which sensor signals the tree model weighted most heavily, not underlying physical semiconductor causality.

## Data Provenance
- Raw data files are downloaded and verified directly from the official **UCI Machine Learning Repository** (`archive.ics.uci.edu/static/public/179/secom.zip`). Both files match the official SHA-256 fingerprint (`33d883a4dadaa7776c84a9e54d2e5d5a382954dc3eb7c9e0f024b170b524b9df`), documented in `backend/data/provenance.json`.

## Engineering and Operations
- **Access control is coarse**: The nginx edge uses one shared basic-auth credential and per-IP rate limits. The API itself has no user accounts or roles; keep its port unpublished.
- **Single-use hold-out lock**: The hold-out set access in `backend/yieldguard_ml/exp/devdata.py` is permanently locked once evaluated to preserve scientific validity.
- **Client-side parsing**: CSV datasets uploaded via the web interface are validated in browser memory before transmission (limit 40 MB client-side, 25 MB server-side).
