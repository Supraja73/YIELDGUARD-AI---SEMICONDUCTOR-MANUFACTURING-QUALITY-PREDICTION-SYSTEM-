# Architecture

```mermaid
flowchart LR
  subgraph Browser
    UI["React + R3F web app<br/>CSV parsed locally"]
  end
  subgraph Edge["nginx (web container)"]
    STATIC["static build"]
    PROXY["/api reverse proxy"]
  end
  subgraph API["FastAPI (api container)"]
    ROUTERS["routers + Pydantic schemas"]
    REG["model registry<br/>sha256 + type allow-list"]
    PRED["predictor<br/>schema-ordered vectors, SHAP / linear explanations"]
  end
  DB[("PostgreSQL<br/>datasets, model_versions,<br/>evaluation_runs, predictions")]
  ART[("artifacts/ (read-only for the API)<br/>models/&lt;version&gt;/model.skops<br/>manifest.json, evaluation.json<br/>runs/&lt;id&gt;/run_report.json, reference.json<br/>registry.json")]
  subgraph ML["yieldguard_ml (CLI, offline)"]
    TRAIN["data → EDA → split → CV → select → calibrate → threshold → hold-out eval"]
  end
  RAW[("data/raw/secom.*<br/>git-ignored")]
  UI --> STATIC
  UI -->|"/api"| PROXY --> ROUTERS
  ROUTERS --> REG --> ART
  ROUTERS --> PRED
  ROUTERS --> DB
  RAW --> TRAIN --> ART
  ART -. "model metadata synced at startup" .-> DB
```

## Boundaries and decisions

- **Training is offline.** The API never trains. It only loads versioned artifacts written by `python -m yieldguard_ml train`, and the browser contains no model code.
- **Artifacts are the source of truth** for models, evaluation reports and reference distributions. PostgreSQL mirrors model and evaluation metadata so every prediction row can reference the exact model version and evaluation report that produced it (`predictions.model_version`, `predictions.evaluation_run_id`).
- **Safe loading.** Models are stored with `skops`, not pickle. The registry verifies the file's SHA-256 against the manifest and refuses any file referencing types outside scikit-learn, numpy and scipy. Callers choose a version name (validated against `^[a-z0-9][a-z0-9._-]{2,63}$`), never a path.
- **Promotion is explicit.** Training never activates a model. `promote` requires the version's validation gate (cross-validation only) to have passed, unless forced and logged.
- **Uploads are not retained.** CSVs are validated in memory; only summary metadata is stored. Predictions store an input hash and missing count, not raw sensor values.
- **Failure semantics.** No database → predictions and history return 503 (no unsaved results). No active model → the UI shows "model not available". Nothing substitutes hard-coded results.

## Code map

| Path | Responsibility |
|---|---|
| `backend/yieldguard_ml/` | data loading and validation, EDA, splits, pipelines, CV, metrics, thresholds, calibration, explanation, artifacts, CLI |
| `backend/app/` | FastAPI app: settings, logging, DB, ORM, schemas, routers, services |
| `backend/migrations/` | Alembic migrations (`alembic check` verifies they match the ORM) |
| `backend/tests/` | pytest suite (ML, API, PostgreSQL persistence) |
| `frontend/src/` | web app; `api/` typed client, `features/` dataset parsing and mapping, `components/`, `pages/` |
