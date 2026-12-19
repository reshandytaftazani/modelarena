# ModelArena

**Fair comparisons. Reproducible experiments. Honest evaluation.**

![Status: G4 PASS — Local Release](https://img.shields.io/badge/status-G4_PASS_local_release-16a34a?style=flat-square) ![Design: Local-first](https://img.shields.io/badge/design-local--first-2563eb?style=flat-square) ![Compute: CPU only](https://img.shields.io/badge/compute-CPU%20only-0f766e?style=flat-square)

ModelArena is a local-first, CPU-only ML experimentation and evaluation platform for students and developers working with tabular data. It combines scikit-learn models and a PyTorch CPU MLP with leakage-safe cross-validation, locked one-time holdout evaluation, local MLflow tracking, and a React dashboard — with zero GPU, cloud, or paid LLM dependencies.

> **Release status (2026-12-19 — Gate G4 PASS):** All 13 P0 requirements and Definition of Done criteria are implemented and verified on Windows CPU (`774` backend pytest + `56` Playwright E2E passed with `0` skips, clean frontend build, both named demos `breast-cancer` in `40.3s` and `california-housing` in `3m26s`, 27-trial Light G3 CPU benchmark, 5-minute 3-terminal live responsiveness/headroom check, offline ZIP reports, and clean Git hygiene). See [docs/VALIDATION.md](docs/VALIDATION.md) for full measured evidence and [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for post-G4 P1/P2 backlog items.

## Why ModelArena

A high score is only useful when the evaluation is sound. Preprocessing before cross-validation, choosing models against test results, or skipping a simple baseline can make an experiment look better than it is.

ModelArena teaches the full protocol: isolate data partitions, compare against Dummy baselines, interpret fold variability, record complete provenance, and reserve the holdout for a single audited final evaluation.

## Capabilities

- **CSV to experiment:** Streaming bounded CSV validation, raw/canonical SHA-256 fingerprints, explicit target/positive-label/feature selection, duplicate acknowledgement, and training-only profiling with heuristic leakage/imbalance warnings.
- **Comparable models:** Binary classification (`DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, PyTorch CPU MLP) and regression (`DummyRegressor`, `Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, PyTorch CPU MLP) on shared frozen outer CV folds.
- **Leakage prevention:** Fold-local imputation, scaling, and categorical encoding inside every fit; MLP early stopping uses an inner split inside each training fold, never outer validation or holdout.
- **Transparent evaluation:** CV-only leaderboard ranked by preselected primary metric (`F1`/`AP` for classification; `RMSE`/`MAE` for regression), fold mean/std, baseline delta, durations, explicit null reasons, and per-fold loss/diagnostic charts.
- **Reproducible records:** Local MLflow SQLite/artifact tracking and checksummed immutable manifests capturing seeds, hashes, fold IDs, hyperparameters, library versions, and metrics.
- **Reliable local execution:** Separate Windows-safe spawned worker process, single active job, heartbeat/RSS/timeout monitoring, cooperative/forced cancellation, and restart reconciliation.
- **Auditable finalization & deletion:** Freeze one CV-selected candidate, refit on full training data (frozen `ceil(median(best_epoch))` for MLP), evaluate locked holdout once, download an offline HTML/JSON/SVG ZIP report, and purge dataset artifacts while retaining only a minimal keyed scope-lock tombstone.

## Architecture

```mermaid
flowchart LR
  UI[React dashboard] --> API[FastAPI]
  API --> DB[(Application SQLite)]
  Worker[Worker supervisor] --> DB
  Worker --> Child[One CPU execution child]
  Child --> ML[ML protocol modules]
  ML --> Tracking[Local MLflow]
  ML --> Artifacts[Private artifacts and reports]
  API --> Artifacts
```

FastAPI validates requests and enqueues jobs; training always runs in a separate spawned execution child managed by `apps.api.workers.runner`. Application SQLite owns metadata, queue leases, and holdout locks; MLflow uses a separate local SQLite store and artifact directory. User uploads, databases, models, and reports live outside Git in `%LOCALAPPDATA%/ModelArena` (override via an absolute local `MODELARENA_HOME`).

## Technology stack

| Layer | Technologies |
|---|---|
| Dashboard | React 18, TypeScript, Vite, Tailwind CSS, shadcn/ui primitives, Recharts |
| API & validation | FastAPI, Pydantic, Uvicorn |
| Data & classical ML | pandas, NumPy, scikit-learn |
| Neural networks | PyTorch CPU |
| State & tracking | SQLite, local MLflow |
| Verification | pytest, httpx, Playwright |
| Dependency locking | `uv` (`uv.lock`), `npm` (`apps/web/package-lock.json`) |

## Quick start (Windows PowerShell)

Prerequisites: Python 3.12 (`uv`), Node 22/24 (`npm`).

```powershell
# 1. Install locked Python and frontend dependencies
uv sync --locked
npm --prefix apps/web ci

# 2. Run the app in three terminals from the project root
# Terminal 1 — API (binds 127.0.0.1:8765 and prints the per-session token)
uv run --locked python -m apps.api.server --ui-origin http://127.0.0.1:5173

# Terminal 2 — Local training worker
uv run --locked python -m apps.api.workers.runner

# Terminal 3 — React dashboard
npm --prefix apps/web run dev -- --host 127.0.0.1
```

Copy the session token printed by Terminal 1 into the dashboard UI (kept in memory only; never stored in `localStorage` or the URL).

## Example datasets & reproducible demos

ModelArena never downloads remote datasets during training or demos. Prepare offline example caches explicitly first (exported CSVs and SHA-256 manifests are stored in gitignored `data/examples/`):

```powershell
# Bundled offline dataset (569 rows, 30 numeric features, binary classification; no network required)
uv run --locked python -m scripts.fetch_examples --dataset breast-cancer

# Explicit opt-in one-time download for California Housing (~20,640 rows, 8 numeric features, regression)
# Also populates scikit-learn's local cache for scripts/benchmark.py
uv run --locked python -m scripts.fetch_examples --dataset california-housing --accept-download
```

Run the frozen end-to-end demos (5-fold CV across all 5 required families, Dummy baseline comparison, MLP loss curves, local MLflow + manifest checksums, CV-only winner selection, full-train refit, one-time holdout evaluation, and offline ZIP report under gitignored `artifacts/demos/`):

```powershell
# Frozen configs live in experiments/configs/breast_cancer.json and california_housing.json
uv run --locked python -m scripts.demo --dataset breast-cancer
uv run --locked python -m scripts.demo --dataset california-housing
```

## Educational evaluation protocol

1. **Select the primary metric up front:** `F1` (or `average_precision` for strong imbalance) for binary classification; `RMSE` or `MAE` for regression.
2. **Isolate the holdout immediately:** Default 80/20 split (stratified for classification). Dataset profiling, preprocessing, model selection, and MLP early stopping never touch the holdout partition.
3. **Compare fairly on shared CV folds:** All 5 families (Dummy baseline + 3 classical families + PyTorch CPU MLP) run on identical frozen folds with fold-local preprocessing.
4. **Evaluate holdout once:** Freeze a single CV-selected candidate, refit on the full training partition (`ceil(median(best_epoch))` for MLP), evaluate once on the locked holdout with a durable audit trail, and inspect confusion matrices / residuals alongside offline reports.

## Running tests

Run heavy suites sequentially (one at a time) to respect the 4 GiB system RAM headroom:

```powershell
# All backend unit + integration + E2E tests (single command)
uv run --locked --no-sync pytest

# Backend end-to-end local workflow test only (binary classification + regression)
uv run --locked --no-sync pytest tests/e2e/test_local_flow.py -q

# Frontend production build
npm --prefix apps/web run build

# Frontend Playwright E2E tests (install Chromium once if needed: npx --prefix apps/web playwright install chromium)
npm --prefix apps/web run test:e2e
```

## Resource policy & limitations

- **Resource defaults:** `T=4` compute threads (`MODELARENA_COMPUTE_THREADS` accepts `2`, `4`, or `6`), `4 GiB` execution-child RSS soft cap, `4 GiB` system free-RAM reserve, one active training job. Verified on Windows reference hardware (Ryzen 5 5500U, 15.33 GiB RAM) across 27 serial CPU trials (`L-G3b`: peak RSS `396.65 MiB`, min avail RAM `7.70 GiB`, max API p95 `51.79 ms`, medians within `2.1%` across `T=2/4/6`) and a 5-minute 3-terminal live training check (`D28a`: API p95 `16.92 ms`, UI p95 `3.93 ms`, min avail RAM `7.73 GiB`, peak worker tree RSS `785.55 MiB`); conservatively labelled **provisional** per `scripts/benchmark_policy.py`.
- **Input bounds:** Initial upload cap 20 MB (`20,000,000` bytes) and `50,000` rows.
- **Scope limits:** Independent tabular rows for binary classification and regression only. Multiclass, grouped/temporal splitting, multi-user operation, distributed training, cloud deployment, live inference hosting, and autonomous LLM agents are out of MVP scope.
- **Docs:** See [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md), [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md), [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md), [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md), and [docs/VALIDATION.md](docs/VALIDATION.md).
