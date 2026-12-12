# YieldGuard AI

Explainable failure prediction for semiconductor manufacturing, built on the public UCI **SECOM** dataset: a reproducible scikit-learn pipeline, a FastAPI service with PostgreSQL history, and a React web app with an interactive 3D wafer.

> **Read this first.** The model is a working, honestly evaluated *baseline*, not a production-ready detector. On the 21 hold-out failures it catches 9 and raises 40 false alarms. See [Measured results](#measured-results) and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## What it does

1. **Upload** a SECOM-style CSV. It is validated and inspected in the browser (rows, columns, missing values, labels). The file stays local unless you press "Check this file with the server".
2. **Match** columns to the model's 590 expected features by exact name (or explicit, confirmed mapping). Nothing is reordered or filled silently.
3. **Select** an eligible row and **run the analysis**. The real fitted model returns a predicted class, a score, the decision threshold, a risk category and the top SHAP feature contributions. The prediction is saved to PostgreSQL.
4. **Review** hold-out metrics, curves, uncertainty and the model comparison, per-sensor statistics against the training reference, registered model versions, and prediction history.

When a service is missing the interface says so ("Model not yet available", "History not available"). It never substitutes example results.

## Quick start (local)

```bash
git clone <this repo> && cd yieldguard-ai
cd backend && python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m yieldguard_ml data download      # SECOM from UCI (docs/DATASET.md if blocked)
.venv/bin/python -m yieldguard_ml train              # ~15 min on one CPU core; resumable
.venv/bin/python -m yieldguard_ml promote secom-rf-<run id>    # `list` shows versions

export DATABASE_URL=postgresql+psycopg://USER:PASSWORD@127.0.0.1:5432/yieldguard
.venv/bin/alembic upgrade head
CORS_ORIGINS=http://localhost:5173 .venv/bin/uvicorn app.main:app --port 8000     # docs: /api/docs

cd ../frontend && npm ci && npm run dev              # http://localhost:5173
```

Docker Compose, configuration variables, retraining and hosting notes: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). A `Makefile` wraps the same commands. Requires Node 22.12+ and Python 3.12.

## Measured results

Run `7d1448b7`, seed 42, UCI SECOM files (see [provenance caveat](docs/DATASET.md#provenance-of-the-files-used-for-the-reported-results)). Full tables: [docs/RESULTS.md](docs/RESULTS.md), generated from the saved artifacts by `python -m yieldguard_ml report-md`.

**Data:** 1,567 samples, 590 features, 104 failures (6.6%), 4.5% missing, 116 constant columns, 0 duplicate rows. Stratified 80/20 split: train 1,253 (83 failures), **hold-out 314 (21 failures)**.

**Model selection (cross-validation on the training portion only, 5-fold x 3 repeats):** 15 candidates across four families. Mean average precision: random forest 0.210 ± 0.046 (selected), histogram gradient boosting 0.194 ± 0.064, logistic regression 0.143 ± 0.033, class-prior baseline 0.066. The selection rule (one standard error, ties to the simplest family) and the threshold policy (minimise expected cost, assuming a missed failure costs 10x a false alarm) were fixed before the hold-out set was used. It was evaluated once.

| Hold-out, each model at its own cross-validated threshold | Precision | Recall | PR-AUC | ROC-AUC | Bal. acc. | Accuracy |
|---|---|---|---|---|---|---|
| **Random forest (selected), threshold 0.078** | 0.184 | 0.429 | **0.234** | **0.785** | 0.646 | 0.834 |
| Histogram gradient boosting | 0.138 | 0.429 | 0.178 | 0.707 | 0.619 | 0.783 |
| Logistic regression | 0.119 | 0.714 | 0.168 | 0.717 | 0.668 | 0.627 |
| Baseline (class prior) | n/a | 0.000 | 0.067 | 0.500 | 0.500 | 0.933 |

Selected model confusion matrix: TN 253, FP 40, FN 12, **TP 9**. 95% bootstrap intervals: PR-AUC 0.142 to 0.443, ROC-AUC 0.693 to 0.865, precision 0.102 to 0.273, recall 0.238 to 0.619. **These intervals are wide because only 21 hold-out failures exist.** The baseline's 93.3% accuracy shows why accuracy is not the headline. Scores are **not declared calibrated** (see limitations); treat them as a risk ranking.

The selected model is clearly better than chance (cross-validated margin over the baseline is about 12 standard errors) and is the best of the four here, but it misses more than half of failures at a threshold that already flags roughly one sample in five. Do not read it as validated for plant use.

## Tests (run on the final code)

| Suite | Result |
|---|---|
| Backend `pytest` (ML, API, PostgreSQL persistence) | **101 passed**, 0 skipped |
| Frontend `vitest` (API errors, CSV parsing, mapping, statistics, risk policy) | **48 passed** |
| `tsc --noEmit`, production build | clean |
| `alembic check` | models and migrations agree |
| `ruff` (syntax, undefined names, unused code), `pip check` | clean |
| `npm audit` (all dependencies) | 0 vulnerabilities |
| Fuzzing: 50 malformed uploads, bodies and queries against the live API | 0 server errors (2 bugs found and fixed along the way) |

Coverage includes train/test separation and leakage guard, reproducibility, preprocessing fitted on training rows only, metric calculations against hand-computed values, threshold selection, feature ordering, missing/invalid inputs, response schemas, artifact checksum and unsafe-type refusal, model promotion, API validation, database outage behaviour, upload limits, error bodies that leak nothing, and that saved predictions trace to a model version and evaluation report. Browser end-to-end checks, including through a real nginx reverse proxy with basic auth and rate limiting in front of the real API and database (not committed as a suite), confirmed that the UI score equals a direct API call, a double-click saves one prediction, and the UI shows clear unavailable states when the API is stopped. Median prediction latency is 35 ms (one CPU core, including SHAP and the database write).

## Security posture

The bundled nginx edge requires HTTP basic auth for everything except `/healthz`, rate-limits `/api` (10 req/s per IP; 2 req/s on uploads), caps uploads at 26 MB, sets security headers and hides the server version; the API and database ports are not published by Compose. This is one shared credential, not user accounts or roles, and **TLS is not included**: terminate HTTPS in front of the web container before exposing it (credentials are otherwise sent in clear text). See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Documentation

| | |
|---|---|
| [docs/DATASET.md](docs/DATASET.md) | source, structure, license caveat, provenance, how to obtain |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | ADV-001 multi-model sweep, nested CV, temporal check, statistical tests |
| [docs/RESULTS.md](docs/RESULTS.md) | every measured number, generated from artifacts |
| [docs/API.md](docs/API.md) | endpoints, schemas, status codes |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | diagram, boundaries, code map |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | local, Docker Compose, configuration, retraining |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | what is not done or not trustworthy |
| [PROJECT_CONTRACT.md](PROJECT_CONTRACT.md) | design decisions across all four parts |

## Repository layout

```
backend/yieldguard_ml/   data, EDA, splits, pipelines, CV, metrics, thresholds, calibration, SHAP, artifacts, CLI
backend/app/             FastAPI: routers, schemas, ORM, registry, services
backend/migrations/      Alembic
backend/tests/           pytest
frontend/                React + TypeScript + Vite + React Three Fiber
docs/  docker-compose.yml  Makefile  .env.example
```

Data (`backend/data/raw`) and models (`backend/artifacts`) are git-ignored and reproducible with the commands above.
