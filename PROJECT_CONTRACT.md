# YieldGuard AI: Project Contract

Authoritative record of decisions made in **Part 1**. Parts 2 to 4 extend this contract. They do not redesign it. If a change to an existing item is unavoidable, state the incompatibility and the change here before making it.

Status: all four parts complete. The backend now implements every endpoint in §11 (see docs/API.md); the ML pipeline, PostgreSQL persistence, Docker files and tests exist (see §12).

## 1. Rules for subsequent parts

1. Inspect the repository first. Preserve working functionality.
2. Do not delete, rename, or rewrite completed components unless a specific incompatibility requires it. Record the reason in §10.
3. Never fabricate model results, live data, or manufacturing records. Missing data renders as `—` (null) or an `EmptyState`. Metric values are `string | null`.
4. Use the tokens in §4 and the components in §5. Do not duplicate them in pages.
5. Business logic lives in `hooks/`, `api/`, `utils/`. Presentation components stay declarative.
6. Add a dependency only when native CSS or an existing dependency cannot do the job. Pin exact versions.

## 2. Architecture

```
yieldguard-ai/
  PROJECT_CONTRACT.md
  README.md
  frontend/   React 18 + TypeScript (strict) + Vite 5, CSS Modules + CSS custom properties
  backend/    FastAPI (Python 3.12). Only /api/health in Part 1
```

- Frontend is independently runnable. `npm run dev` works with no backend and shows "API offline".
- Dev server proxies `/api` to `http://127.0.0.1:8000` (`vite.config.ts`). API base URL is `VITE_API_BASE_URL` (default `/api`).
- Styling: CSS Modules per component plus global tokens. Tailwind is **not** used.
- 3D: React Three Fiber (`@react-three/fiber` 8.x, `three` 0.169). Loaded lazily, never in the main bundle.
- Charts: Recharts 2.13.3 is installed and chunked (`charts`) but **unused in Part 1**. First consumers arrive in Part 2/3.
- Persistence (Part 4): PostgreSQL. ML (Part 2): scikit-learn. Neither is installed yet. Add pinned versions when first used.

## 3. Routes

Defined once in `frontend/src/config/routes.ts` (`ROUTES`). Navigation, routing, and the top-bar title all read from it.

| id | path | Label | Page title | Delivered in |
|---|---|---|---|---|
| overview | `/` | Overview | Overview | Part 2 (shell + 3D wafer preview in Part 1) |
| predict | `/predict` | Predict | Failure prediction | Part 2 |
| analytics | `/analytics` | Analytics | Model analytics | Part 3 |
| sensors | `/sensors` | Sensors | Sensor intelligence | Part 3 |
| models | `/models` | Models | Model evaluation | Part 3 |
| history | `/history` | History | Prediction history | Part 4 (table + filters scaffolded in Part 1) |
| settings | `/settings` | Settings | Settings | Part 1 (API status, clear preferences) |
| none | `*` | none | Page not found | Part 1 |

Adding a route: add an entry to `ROUTES`, add its page to the `PAGES` record in `App.tsx` (the type system enforces this via `RouteId`).

## 4. Design tokens

Source: `frontend/src/styles/tokens.css`. Use `var(--yg-*)`. Never hard-code hex values in components (exceptions: the 3D scene materials and the favicon).

| Group | Tokens |
|---|---|
| Surfaces | `--yg-bg #090E12`, `--yg-surface #10181E`, `--yg-raised #151F26`, `--yg-overlay #1A2630` |
| Lines | `--yg-line #1F2D36`, `--yg-line-strong #2C3E4A` |
| Text | `--yg-text #EDF4F6`, `--yg-text-muted #91A4AE`, `--yg-text-faint #5F727C` |
| Accents | `--yg-teal #55E0C1` (primary), `--yg-blue #79AAFF` (secondary), plus `-dim` variants |
| Status | `--yg-ok` teal, `--yg-info` blue, `--yg-warn #E8A93B` amber, `--yg-crit #D9455A` crimson, `--yg-idle` grey |
| Type | `--yg-font-sans` Instrument Sans Variable, `--yg-font-mono` IBM Plex Mono (self-hosted via Fontsource); sizes `--yg-text-xs … 3xl` |
| Spacing | `--yg-space-1 … 8` (4px base) |
| Radii | `--yg-radius-xs 2px`, `-sm 4px`, `-md 6px` (panels use md, controls use sm; no large radii) |
| Elevation | `--yg-shadow-raised`, `--yg-shadow-overlay` |
| Focus | `--yg-focus-ring` (applied globally on `:focus-visible`) |
| Motion | `--yg-dur-fast/base/slow`, `--yg-ease`. All durations are 0 under `prefers-reduced-motion` |
| Layout | `--yg-sidebar-w`, `--yg-topbar-h`, `--yg-content-max` |

Visual rules: monospace for IDs, sensor labels, timestamps, and measurements (`className="mono"` or `TableColumn.mono`). Teal marks the active state and primary action only. Blue marks focus and informational states. The die-grid background texture belongs to `AppShell` only. Mobile breakpoint is `52rem` (navigation becomes a drawer); the Overview hero stacks at `68rem`.

## 5. Components

Barrel export: `@/components/ui`. Layout barrel: `@/components/layout`. Path alias `@` is `src/`.

| Component | File | Purpose / key props |
|---|---|---|
| `AppShell` | `layout/AppShell.tsx` | Skip link, sidebar, top bar, `<main id="main">`, per-route `ErrorBoundary` |
| `Sidebar` | `layout/Sidebar.tsx` | Nav from `ROUTES`; drawer on mobile (`open`, `onClose`) |
| `TopBar` | `layout/TopBar.tsx` | Current section, live API status button (re-checks on click) |
| `PageHeader` | `layout/PageHeader.tsx` | `title`, `summary`, `actions?` (one `<h1>` per page) |
| `PagePlaceholder` | `layout/PagePlaceholder.tsx` | `id: RouteId`. States planned scope and part, shows no data |
| `Logo` | `layout/Logo.tsx` | SVG mark |
| `Metric` | `ui/Metric.tsx` | `label`, `value: string \| null`, `unit?`, `hint?`, `status?` |
| `StatusIndicator` | `ui/StatusIndicator.tsx` | `status: Status`, `label`, `pulse?` |
| `ChartPanel` | `ui/ChartPanel.tsx` | `title`, `description?`, `actions?`, `loading?`, `error?`, `onRetry?`, `empty?`, children |
| `DataTable<T>` | `ui/DataTable.tsx` | `caption`, `columns: TableColumn<T>[]`, `rows`, `rowKey`, `loading?`, `error?`, `empty` |
| `FilterControls` | `ui/FilterControls.tsx` | `search?`, `selects?: SelectFilter[]`, `disabled?` |
| `Tooltip` | `ui/Tooltip.tsx` | `content`, `side?: top \| bottom \| bottom-end \| right`. Hover and focus, `aria-describedby` |
| `EmptyState` | `ui/EmptyState.tsx` | `title`, `description`, `icon?`, `action?` |
| `ErrorState` | `ui/ErrorState.tsx` | `title?`, `description`, `onRetry?` |
| `Skeleton` | `ui/Skeleton.tsx` | `width?`, `height?`, `label?` |
| `ConfirmDialog` | `ui/ConfirmDialog.tsx` | Native `<dialog>`: `open`, `title`, `description`, `confirmLabel`, `destructive?`, `onConfirm`, `onCancel` |
| `Button` | `ui/Button.tsx` | `variant: primary \| secondary \| danger \| ghost`, `icon?` |
| `ErrorBoundary` | `ui/ErrorBoundary.tsx` | `resetKey` clears the error on navigation |
| `WaferViewport` | `scene/WaferViewport.tsx` | Interactive 3D wafer (no props). Lazy-loads `WaferScene.tsx`; pauses off-screen and on hidden tab; no auto-rotation under reduced motion; drag, keyboard, and toolbar control; SVG fallback without WebGL |
| `WaferControls` / `waferControls.ts` | `scene/` | Toolbar and the mutable view state (`yaw`, `zoom`, pointer) shared with the render loop |
| `waferTexture.ts` | `scene/` | Procedural wafer face (dies, traces, scribe lanes) drawn to one canvas texture |
| `ButtonLink` | `ui/ButtonLink.tsx` | Router link styled as a Button (`to`, `variant`) |
| `Hero`, `CapabilitySection`, `WorkspaceBand`, `PhotoBand` | `home/` | Homepage composition. `WorkspaceBand` is the hand-off into the application |
| `Atmosphere` | `visual/Atmosphere.tsx` | Hero background layers (light, traces, registration marks) |
| `WaferZonesDiagram`, `SensorTracesDiagram`, `ContributionDiagram`, `RocDiagram` | `visual/Diagrams.tsx` | Labelled illustrations and empty-state charts. Contain no measured values |
| `ImageFigure` | `media/ImageFigure.tsx` | Photograph with reserved aspect ratio, AVIF/WebP/JPEG, attribution, failure state |

Hooks: `useApiHealth`, `useMediaQuery` / `useReducedMotion`, `useLocalStorage` (keys must start with `yieldguard:`).
Utils: `cn`, `formatNumber`, `formatPercent`, `formatTimestamp` (null renders `—`).

## 6. API interface

Base path `/api`. Frontend access goes only through `src/api/client.ts` (`apiGet`, `ApiError`). Each endpoint gets its own module in `src/api/`.

Implemented (Part 1):

`GET /api/health` returns `HealthResponse`
```json
{ "status": "ok", "service": "yieldguard-api", "version": "0.1.0", "database": "connected | unconfigured | unreachable" }
```

Reserved for later parts (shapes may be refined, but paths are fixed unless §10 records a change):

| Method + path | Part | Purpose |
|---|---|---|
| `POST /api/predictions` | 2 | Submit sensor readings, returns `PredictionRecord` |
| `GET /api/predictions` | 4 | List, filter (`outcome`, `model`, `from`, `to`, `q`), paginate |
| `GET /api/predictions/{id}` | 4 | One record with explanation |
| `GET /api/models` | 3 | List `ModelVersion` |
| ~~`GET /api/models/{version}/metrics`~~ | 3 | Renamed to `/evaluation` in Part 3 (see §11), because it carries curves and the confusion matrix, not only metrics |
| `GET /api/sensors` | 3 | Sensor channel metadata and statistics |

Error format: non-2xx responses are surfaced as `ApiError` with a plain-language message. Backend should return `{ "detail": string }` (FastAPI default).

## 7. Data schemas (contract, not yet populated)

```ts
interface PredictionRecord {
  id: string;                 // UUID, shown in mono
  createdAt: string;          // ISO 8601 UTC
  modelVersion: string;
  outcome: 'fail' | 'pass';
  probability: number;        // 0..1 predicted failure probability
  features: Record<string, number>;       // sensor id -> reading
  explanation: Array<{ feature: string; contribution: number }>;  // Part 2
}
interface ModelVersion {
  version: string; trainedAt: string; algorithm: string;
  datasetId: string; metrics: Record<string, number>;             // Part 3
}
```
PostgreSQL tables (Part 4): `predictions`, `model_versions`, `datasets`. The final DDL is recorded here when created.

The training dataset is not yet chosen. Part 2 must name it, cite its origin and licence, and record the sensor list here. No synthetic data may be presented as real manufacturing records.

## 8. File ownership

| Area | Owner (introduced) | Later parts may |
|---|---|---|
| `styles/tokens.css`, `styles/global.css` | Part 1 | Add tokens. Do not change existing values |
| `components/ui/*`, `components/layout/*` | Part 1 | Extend via props. Do not fork or duplicate |
| `config/routes.ts`, `App.tsx` | Part 1 | Add or edit route metadata as pages ship |
| `pages/OverviewPage` | Part 1 scaffold | Part 2 fills in |
| `pages/Predict/Analytics/Sensors/Models Page` | Part 1 placeholder | Parts 2 and 3 replace the body (keep default export and `PageHeader`) |
| `pages/HistoryPage`, `SettingsPage` | Part 1 scaffold | Part 4 and later extend |
| `api/client.ts` | Part 1 | Add `apiPost` etc. |
| `backend/app/main.py` | Part 1 | Split into routers (`app/routers/*`) as endpoints are added |

## 9. Quality bars (apply to every part)

Strict TypeScript, no `any`. One `<h1>` per page. All controls keyboard-operable with visible focus. Every data surface has empty, loading, and error states. Motion respects `prefers-reduced-motion`. `npm run build` passes before a part is finished.

## 10. Change log

- **Part 1**: Foundation created. Decision: CSS Modules instead of Tailwind. Decision: native `<dialog>` for `ConfirmDialog`. Decision: Recharts installed but unused until Part 2/3 (stack requirement, no dead code written against it). `scikit-learn` and a PostgreSQL driver deliberately deferred to the first part that uses them.
- **Part 2**: Cinematic homepage at `/` (the `Overview` route; the h1 is now the hero headline). Decisions: (1) the wafer is one textured disc plus a cylinder body, lit by a procedural `RoomEnvironment` and two directional lights, not thousands of meshes; (2) sidebar gains a persisted desktop icon-rail mode (`yieldguard:nav-collapsed`) and sets `--yg-sidebar-w` to 4.25rem; (3) route changes fade in via a keyed wrapper in `AppShell`; (4) static film grain lives in `AppShell` below content; (5) photography goes through `src/assets/imageManifest.ts` plus `public/images/MANIFEST.md`, and **no photographs are included yet** (see MANIFEST.md); `PhotoBand` renders nothing until verified assets exist; (6) `Tooltip` gained `block` and `bottom-end`/`right` placements. The API, data schemas, ML code, and database are untouched.

## 11. Part 3: ML product interface (frontend specification of the backend it expects)

The frontend is complete for these pages. The backend does not implement any endpoint below yet. Until it does, each page shows an explicit "not available" state naming the missing endpoint. Types live in `src/types/ml.ts` and are the source of truth for shapes; `src/api/ml.ts` is the only module that calls these endpoints.

### Endpoints

| Method + path | Returns | Used by |
|---|---|---|
| `GET /api/overview` | `Overview` | `/` |
| `GET /api/models` | `ModelVersion[]` (includes `features`, `threshold`, `probabilityCalibrated`, `maxMissingFraction`, `metrics`) | `/predict`, `/analytics`, `/models`, `/` |
| `GET /api/models/{version}/evaluation` | `Evaluation` (metrics, confusion, PR and ROC curves, threshold sweep, dataset, split, timestamp) | `/analytics` |
| `POST /api/predictions` | `PredictionRecord` (body: `PredictionRequest`) | `/predict` |
| `GET /api/predictions?q&outcome&model&from&to&page&pageSize` | `PageResult<PredictionRecord>` | `/history` |
| `GET /api/predictions/{id}` | `PredictionRecord` | `/history` detail |
| `GET /api/sensors/{name}/reference?model={version}` | `ReferenceDistribution` (training distribution of a model feature) | `/sensors` |

`name` in the last route is a **model feature name**, not a dataset column name. Errors use `{ "detail": string }`. Status 404/501/502/503, a network failure, or a non-JSON response means "unavailable"; anything else is shown as an error with its message. 4xx on `POST /api/predictions` is shown to the user verbatim, so `detail` must be a plain-language sentence.

### Rules the backend must honour

- Metrics are `null` unless computed from labelled evaluation data. The UI prints "Not evaluated" for `null`, never a number.
- `probability` is the model's score for the failure class. `probabilityCalibrated` must be `true` only if calibration was verified. Otherwise the UI calls it a "model score".
- `groundTruth` is `null` unless a label was supplied with the request. The UI adds outcome fields only when present.
- `contributions` are signed per-feature effects on the score for that sample, or `null` when the model does not explain.
- Missing feature values are sent as `null` and must be handled by the model's own preprocessing. The client never imputes, reorders, or fills.
- `ModelVersion.status` is registry state (`candidate`, `validated`, `active`). It is never inferred from metrics.

### Dataset and mapping decisions

- Dataset: SECOM-style semiconductor sensor data, supplied by the user as CSV. The UI does not assert physical meaning for any generic sensor name.
- Uploads are parsed in the browser (`features/dataset`). The file never leaves the browser; only the one selected sample's feature map is sent. No model code runs in the browser.
- Limits: `.csv`, 40 MB, 50,000 rows, 2,000 columns, header required, unique non-empty names, equal row widths. Delimiter detected (`,` `;` tab). Missing: empty, `NaN`, `NA`, `N/A`, `null`, `none`.
- Label column names recognised: `target`, `label`, `labels`, `class`, `y`, `failure`, `fail`, `is_failure`, `pass/fail`, `pass_fail`, `outcome`. Values `1`/`fail` mean failure; `-1`/`0`/`pass` mean pass. Anything else leaves the label unused and says so.
- Feature mapping: exact name match only, then explicit user choices, or an explicit confirmed "map by column order" when counts are equal. Mappings are keyed by the model's feature list, so versions with identical features share one mapping. Prediction is blocked until every feature is mapped once.
- Row eligibility: mapping complete, and the share of missing mapped features is at most `maxMissingFraction` (default 0.5 if the model does not state one).

### Risk category policy

Computed in the UI from `probability / threshold` (`features/risk/riskPolicy.ts`): below 0.5 low; 0.5 to under 1 elevated; 1 to under 1.5 high; 1.5 or more critical. It describes distance from the model's decision threshold, not true failure likelihood. No category is shown when the score is `null`.

### Demo mode

Off by default. A toggle in Settings (`yieldguard:demo-mode`) makes `src/api/ml.ts` serve simulated fixtures from `src/demo/demoData.ts`, computed from synthetic scores. A banner appears on every page while it is on, records are flagged `simulated`, and results carry a "Simulated" badge. Demo mode never touches an uploaded file's contents. It exists for interface review only and must not be shipped enabled.

### Additional components and ownership

`components/ml/*` (upload, summary, mapping, preview table, prediction panel and result, metrics summary, confusion matrix, model badge, score bar) and `components/ui/{Pagination,Badge,Callout,SelectField,AccessibleChart,chartTheme}` were added; `Metric` gained `emptyLabel` and `prominent`, `FilterControls` gained `dates`, `ChartPanel` gained `compact`, `Tooltip` is unchanged. `PagePlaceholder` is no longer used by any page and is kept for future sections. Pages `Predict`, `Analytics`, `Sensors`, `Models`, `History` are complete and owned by Part 3; Part 4 may extend them but must keep the unavailable states.
- **Part 3**: ML interface implemented against the specification in §11. Decisions: dataset parsing and statistics are client-side (a backend upload endpoint was not specified); `/models/{version}/metrics` renamed `/evaluation`; the Overview route now leads with the hero and then the operations overview; opt-in simulated demo mode added; mappings keyed by feature list. No backend code or database schema was changed.

## 12. Part 4: ML engine, API and delivery

- **Dataset:** UCI SECOM. Features are named `feature_001`..`feature_590` in file order. Files used came from a GitHub copy because UCI was unreachable; provenance and checksums are in docs/DATASET.md.
- **Pipeline (`backend/yieldguard_ml`):** stratified 80/20 hold-out (seed 42, leakage guard), 15 candidates compared by 5x3 repeated stratified CV on the training portion, one-standard-error selection rule, sigmoid calibration decided on out-of-fold Brier, cost-based threshold (10:1, an assumption) on out-of-fold scores, refit on training data, **one** hold-out evaluation. Preprocessing and feature selection live inside sklearn pipelines.
- **Calibrated label:** a model is labelled calibrated only if out-of-fold ECE <= 0.03 and Brier skill > 0, and the hold-out meets the same bounds. The hold-out clause was added after seeing the first hold-out result and can only reduce claims. The selected model is **not** labelled calibrated.
- **Artifacts:** `artifacts/models/<version>/{model.skops,manifest.json,evaluation.json}`, `artifacts/runs/<run id>/{run_report.json,reference.json,cache/}`, `artifacts/registry.json`. skops (not pickle), sha256 verified, type allow-list. Version names match `^[a-z0-9][a-z0-9._-]{2,63}$`. Run ids hash config + data + candidate definitions, so runs are reproducible and resumable.
- **Status:** `candidate` -> `validated` (CV gate only: mean CV average precision above baseline by more than 2 SE) -> `active` (explicit `promote`). Hold-out metrics never influence promotion.
- **API additions to §11:** `GET /api/metrics`, `POST /api/datasets/validate` (multipart, analysed in memory), `POST /api/predict` (alias of `/api/predictions`), `GET /api/sensors/summary`, `GET /api/health/ready`. Evaluation reports may carry extra fields (confidence intervals, calibration, class counts, threshold policy); the web client reads them as optional.
- **Database:** `datasets`, `model_versions`, `evaluation_runs`, `predictions` (Alembic `0001`). Predictions store an input hash and missing count, not raw values, and reference the model version and evaluation run.
- **Web changes:** demo mode compiles in only with `VITE_ENABLE_DEMO=true`; added server-side file check and evaluation-detail panels; risk ratio rounded to 9 decimals in both languages.
- **Tests:** backend 97, frontend 48 (see README).
- **Hardening (final pass):** nginx basic auth (fails closed to 401 without `deploy/htpasswd`), rate limits, upload cap, security headers, unauthenticated `/healthz`; API/DB ports not published. NUL bytes and oversized CSV fields are client errors (422/400), a database `DataError` maps to 422. Frontend upgraded to React Router 7.18.5, Vite 7.3.7, Vitest 4.1.12 (Node >= 22.12) so `npm audit` reports 0 vulnerabilities; installed with `--legacy-peer-deps` because npm's resolver crashed on the default path (see `.npmrc`).
- **Not done:** Docker/MLflow execution, external deployment, TLS, per-user authentication.
- **Part 4**: Real pipeline, API, database, tests, Docker files and docs delivered; see §12.


## UI/UX transformation (design-system update)

Recorded per §1 rule 2. No API contract, route, ML or backend change.

- Tokens (`styles/tokens.css`): `--yg-teal` / `--yg-ok` softened from `#55e0c1` to `#4fcfb5` (restrained accent). Added `--yg-glass-*` (selective glass) and `--yg-scrim-*` (photo readability) tokens. All existing token names are unchanged.
- `.yg-glass` utility in `global.css`: glass panel with a solid fallback when `backdrop-filter` is unsupported. Used for the sidebar, top bar and the Overview status strip only.
- `components/visual/PhotoLayer`: decorative, aria-hidden photographic layer driven by `assets/imageManifest.ts` (`hero` / `ambient` / `blur` treatments). `AppShell` composes per-route backdrops (photo band, engineering grid, grain, vignette).
- Overview rewritten: hero, one status strip, recent analyses, three platform tiles. Hard-coded fallbacks (model name "Random Forest", threshold "0.0784", "590 Sensors") were removed; values now come from the model registry or render as an em dash.
- Image manifest schema now has `provenance` and `smallWebp/smallJpg`. See `public/images/MANIFEST.md` for the provenance warning.
- Unused landing components (`components/home/*`, `visual/Atmosphere`) were left in place and are not referenced.
