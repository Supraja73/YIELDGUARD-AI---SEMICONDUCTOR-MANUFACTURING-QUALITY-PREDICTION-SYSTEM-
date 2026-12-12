# API reference

Base path `/api`. Interactive documentation (OpenAPI/Swagger) is served at `/api/docs` and the schema at `/api/openapi.json`. JSON uses camelCase. Every response carries an `X-Request-ID` header, repeated as `requestId` in error bodies and in the server logs.

## Errors

All errors have the form `{ "detail": "plain-language message", "requestId": "…", "errors": [ … ]? }`. Stack traces, file paths and secrets are never returned.

| Status | Meaning |
|---|---|
| 400 | Upload is unreadable (not `.csv`, empty, not UTF-8, binary, too many rows/columns) |
| 404 | Unknown model version or prediction |
| 413 | Upload larger than `MAX_UPLOAD_BYTES` |
| 422 | Invalid request or a sample incompatible with the model (missing/unexpected features, non-finite values, too many missing values) |
| 503 | Database unavailable or not configured, or a model artifact failed verification |
| 500 | Unexpected server error (details are in the logs only) |

## Endpoints

### `GET /api/health`
Liveness plus dependency state. Always 200 while the process is up.
`{ "status": "ok", "service": "yieldguard-api", "version": "1.0.0", "database": "connected|unconfigured|unreachable", "models": 4, "activeModel": "secom-rf-…" | null }`

### `GET /api/health/ready`
Readiness. 200 only if the database answers and at least one model is registered, else 503 with the same fields.

### `GET /api/models`
All registered versions: `version, family, label, selectedFinal, status (candidate|validated|active), config, trainedAt, evaluatedAt, evaluationDatasetId, features[] (exact order), preprocessing[], threshold, probabilityCalibrated (true|false|null), explanationSupported, maxMissingFraction, metrics, validationGate, thresholdPolicy`.
`status` is registry state. It is never inferred from metrics.

### `GET /api/models/{version}` · `GET /api/models/{version}/evaluation`
One version, or its saved hold-out evaluation report exactly as written by training (metrics, confusion matrix, PR/ROC curves, threshold sweep, bootstrap intervals, calibration, class counts).

### `GET /api/metrics[?version=…]`
Metrics read from the saved evaluation reports, with each report's sha256.

### `POST /api/datasets/validate`  (multipart: `file`, optional `modelVersion`)
Validates a CSV against a model's feature schema. The file is analysed in memory and **not stored**; only summary metadata (name, sha256, counts) is saved.
Returns `valid, rows, columns, sensorColumns, missingCells, labelColumn, labelFail, labelPass, matchedFeatures, missingFeatures[≤20], missingFeatureCount, extraColumns, eligibleRows, issues[], stored`.

### `POST /api/predictions` (alias `POST /api/predict`)
```json
{ "modelVersion": "secom-rf-1a2b3c4d", "sampleId": "42", "datasetName": "secom_holdout.csv",
  "features": { "feature_001": 3030.93, "feature_002": null, "...": 0.0 }, "groundTruth": "fail" }
```
`features` must contain **every** feature the model expects, by exact name, and nothing else. Order is irrelevant: the server orders values by the model's schema. `null` means missing. `groundTruth` is optional and is stored only if sent.
Response (201): `id, createdAt, modelVersion, sampleId, datasetName, predictedClass (fail|pass), probability, probabilityCalibrated, threshold, contributions[{feature,value,contribution}]|null, groundTruth|null, evaluationRunId, explanationUnit, explanationNote, missingCount`.
`predictedClass` is `fail` when `probability >= threshold`. `probability` is the model's score for the failure class and is a calibrated probability **only** when `probabilityCalibrated` is `true`.

### `GET /api/predictions`
Query: `q` (id, sample or dataset substring), `outcome=fail|pass`, `model`, `from`, `to` (YYYY-MM-DD, UTC), `page` (≥1), `pageSize` (1–100). Returns `{ items, total, page, pageSize }`, newest first.

### `GET /api/predictions/{id}`
One saved prediction.

### `GET /api/overview`
Counts and summaries derived from saved predictions and the active model's evaluation. `predictedFailures` counts model outputs, not confirmed failures.

### `GET /api/sensors/summary[?model=…]` · `GET /api/sensors/{name}/reference[?model=…]`
Training-set statistics per feature, and one feature's training histogram. `name` is a model feature name.
