# Dataset: UCI SECOM

## Source

- **UCI Machine Learning Repository, SECOM (dataset 179):** https://archive.ics.uci.edu/dataset/179/secom
- Donated by Michael McCann and Adrian Johnston (2008). Suggested citation: McCann, M. & Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository. The UCI page lists a DOI; copy the current citation from the dataset page.
- **License:** UCI datasets are distributed under the license stated on each dataset page (recent UCI listings use CC BY 4.0). **This could not be confirmed from the build sandbox, which cannot reach UCI.** Check the license on the dataset page before redistributing the data. This repository does not commit the data.

## What the files contain

| File | Content |
|---|---|
| `secom.data` | 1,567 rows x 590 whitespace-separated numeric columns. `NaN` marks a missing value. |
| `secom_labels.data` | One line per row: label (`-1` pass, `1` fail) and a quoted timestamp `dd/mm/yyyy hh:mm:ss`. |

Measured from the files used in this build (see `docs/RESULTS.md`): 1,567 samples, 590 features, 1,463 pass and 104 fail (6.6% failures), 41,951 missing cells (4.5%), 28 columns over 50% missing, 116 constant columns, 0 duplicate rows, collected 2008-07-19 to 2008-10-17.

The UCI description says "591 features". The data matrix has 590 columns; the 591st counted there is the label. The loader enforces the 590-column structure and fails loudly if the files differ.

## Feature naming

The 590 columns are anonymised sensor signals with no published names or units. This project names them `feature_001` to `feature_590` in file order. **No physical meaning is assigned to any feature**, and explanations describe model behaviour, not process causes.

## Labels

`1` (fail) / `-1` (pass) is a pass/fail result of in-house line testing, per the UCI description. It is a proxy for yield, not a classification of defect type.

## Limitations of the data

- Only 104 failures. A random 80/20 split leaves 83 failures for training and **21 for testing**, so every test metric is imprecise (confidence intervals are reported).
- One process, one period (about three months in 2008). Results do not show performance on later data or other fabs.
- Heavy missingness and many uninformative columns, with no documentation of why values are missing.
- Rows are time-ordered; the primary evaluation uses a stratified random split. A random split can be optimistic when behaviour drifts over time.

## Obtaining the data

Preferred (official source):

```bash
cd backend
python -m yieldguard_ml data download          # fetches secom.zip from UCI into backend/data/raw
```

If your network blocks UCI, download `secom.zip` manually from the dataset page, extract `secom.data` and `secom_labels.data` into `backend/data/raw/`, then run `python -m yieldguard_ml data status`.

Whatever the route, `load_secom` validates the documented structure (1,567 x 590, labels in {-1, 1}, 104 failures, parseable timestamps, no infinite values, no fully-missing rows) before anything is trained.

## Provenance of the files used for the reported results

The build sandbox could not reach UCI (outbound access was restricted to a short allow-list). The two files were fetched from a public GitHub copy and **not** from UCI:

- `https://raw.githubusercontent.com/aimwts/ai_semicon-Data-Analysis/main/wafer_dataset/secom.data`: sha256 `20f0e7ee434f7dcbae0eea9ffff009a2b57f42d6b0dc9a5bd4f00782c0a3374c`
- `https://raw.githubusercontent.com/aimwts/ai_semicon-Data-Analysis/main/wafer_dataset/secom_labels.data`: sha256 `126884cf453705c9e61a903fe906f0665a3b45ce3639e621edc5c93c89627e03`

They were verified against every structural property the UCI documentation states (shape, label counts, missing-value count, timestamp range). I could not compare checksums with UCI's own files, so byte-for-byte equality is **not** proven. To close that gap, download from UCI, run `sha256sum` on both files, and compare with the values above; if they differ, retrain with the official files (`python -m yieldguard_ml train`).

The raw files are git-ignored. `backend/data/provenance.json` records which route was used and is embedded in the run report.

## Using the web interface with SECOM

```bash
python -m yieldguard_ml data export-csv --out data/secom_holdout.csv --split test
```

writes the hold-out rows in the CSV format the Predict page accepts (`Time`, `feature_001` ... `feature_590`, `label`). Use **test** rows to try predictions: training rows were seen by the model and would give flattering results.
