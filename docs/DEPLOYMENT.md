# Deployment guide

Two supported routes: **local development** (verified in the build sandbox) and **Docker Compose** (written but *not built or run* in the sandbox, which has no Docker). Nothing has been deployed to an external host. Neither route needs a paid service.

## Prerequisites

Python 3.12, Node 22.12+, PostgreSQL 16 (or Docker). The ML pipeline needs about 4 GB RAM and, on one CPU core, roughly 15 minutes for the full training run (results are cached per candidate, so an interrupted run resumes).

## A. Local development

```bash
# 1. Backend environment
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt

# 2. Dataset (see docs/DATASET.md; add --allow-mirror only if UCI is blocked for you)
.venv/bin/python -m yieldguard_ml data download

# 3. Train, evaluate once on the hold-out set, write versioned artifacts to backend/artifacts
.venv/bin/python -m yieldguard_ml train
.venv/bin/python -m yieldguard_ml list                         # shows each version and its status
.venv/bin/python -m yieldguard_ml promote <version>            # only versions that passed the CV gate unless --force
.venv/bin/python -m yieldguard_ml report-md --out ../docs/RESULTS.md

# 4. Database
createdb yieldguard   # or any empty PostgreSQL database
export DATABASE_URL=postgresql+psycopg://USER:PASSWORD@127.0.0.1:5432/yieldguard
.venv/bin/alembic upgrade head

# 5. API (http://127.0.0.1:8000, docs at /api/docs)
CORS_ORIGINS=http://localhost:5173 .venv/bin/uvicorn app.main:app --port 8000

# 6. Web app (new terminal; http://localhost:5173, proxies /api to :8000)
cd frontend && npm ci && npm run dev
```

To try predictions with real SECOM rows: `python -m yieldguard_ml data export-csv --out data/secom_holdout.csv --split test`, then upload that file on the Predict page. Use the **test** split; training rows were seen by the model.

## B. Docker Compose

```bash
cp .env.example .env            # set POSTGRES_PASSWORD; never commit .env
./deploy/make-htpasswd.sh admin  # creates deploy/htpasswd (basic-auth login for the site; 12+ character password)
# Put secom.data and secom_labels.data in backend/data/raw/ (docs/DATASET.md)
docker compose --profile train run --rm trainer        # writes backend/artifacts
docker compose up --build                              # db + api (migrations run on start) + web on :8080
cd backend && python -m yieldguard_ml promote <version>      # run on the host; it only edits backend/artifacts/registry.json
```

The web container (nginx) serves the build and proxies `/api` to the API, so no CORS configuration is needed for the bundled setup. The API image contains no data and no models: `backend/artifacts` is mounted read-only into it, which is why `promote` runs on the host.

## Access control and TLS

`frontend/nginx.conf` protects the whole site with HTTP basic auth (`deploy/htpasswd`), rate-limits the API, and leaves only `/healthz` open for health checks. Without the password file every request returns 401 (checked against real nginx 1.24; the image uses 1.27 with the same directives). Basic auth sends credentials in clear text over HTTP, so put TLS in front of the web container, for example a Caddy or Traefik reverse proxy, or your host's managed HTTPS. Neither was run here. For a more granular model (users, roles) add real authentication to the API; none exists.

## Configuration

| Variable | Used by | Purpose |
|---|---|---|
| `DATABASE_URL` | api, alembic | `postgresql+psycopg://user:pass@host:5432/db`. Unset: API runs but predictions/history return 503 |
| `YG_ARTIFACT_DIR` | api, cli | trusted directory of versioned models |
| `YG_DATA_DIR` | cli | where `data/raw` lives |
| `CORS_ORIGINS` | api | comma-separated browser origins allowed to call the API directly |
| `MAX_UPLOAD_BYTES`, `MAX_UPLOAD_ROWS`, `MAX_UPLOAD_COLUMNS` | api | upload limits (25 MB, 50,000, 2,000) |
| `LOG_LEVEL`, `LOG_JSON` | api | structured JSON logs by default |
| `MLFLOW_TRACKING_URI` | cli | optional; logs params/metrics per version when set and `mlflow` is installed |
| `VITE_API_BASE_URL` | web build | API base path (default `/api`) |
| `VITE_ENABLE_DEMO` | web dev build | enables simulated demo data. **Never set in production builds** |

## Running the tests

```bash
cd backend && .venv/bin/python -m pytest                 # 97 tests; PostgreSQL tests use TEST_DATABASE_URL
cd frontend && npm test && npm run build
cd backend && .venv/bin/alembic check                    # models and migrations agree
```
`TEST_DATABASE_URL` defaults to `postgresql+psycopg://yieldguard:yieldguard_dev_only@127.0.0.1:5432/yieldguard_test` (create that role and database, or point it elsewhere). PostgreSQL tests are skipped, and reported as skipped, if the database is unreachable.

## Retraining and promotion

`train` never activates a model. It writes new versions as `candidate` (or `validated` if the selected model beat the baseline by more than two standard errors in cross-validation). `promote` makes one active and appends to the history in `registry.json`. The API reads the registry on each request, so promotion needs no restart. Roll back by promoting the previous version.

## Hosting externally

Not done here. A typical setup is the two images on any container host, a managed PostgreSQL instance for `DATABASE_URL`, `backend/artifacts` on a persistent volume, and TLS terminated in front of nginx. **The API has no authentication or rate limiting**; put it behind your own access control before exposing it beyond a trusted network.
