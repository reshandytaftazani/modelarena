# ModelArena

**Fair comparisons. Reproducible experiments. Honest evaluation.**

[![Release: v1.0.0](https://img.shields.io/badge/release-v1.0.0-16a34a?style=flat-square)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab?style=flat-square)](pyproject.toml)
[![Compute: CPU only](https://img.shields.io/badge/compute-CPU%20only-0f766e?style=flat-square)](docs/VALIDATION.md)
[![Design: Local-first](https://img.shields.io/badge/design-local--first-2563eb?style=flat-square)](SECURITY.md)

ModelArena is a local-first, CPU-only machine learning experimentation and evaluation platform for tabular binary classification, multiclass classification, and regression. It combines scikit-learn baselines and a PyTorch CPU MLP with strict leakage-safe cross-validation (IID, grouped, and forward-only temporal splits), opt-in fold-local nested tuning, validation-only permutation importance, a durable one-time holdout lock, authenticated JSON model export/import (no pickle), deterministic observed-metric explanations, local MLflow tracking, standalone offline HTML/JSON/SVG reports, and a React dashboard — with zero GPU, cloud, or paid LLM dependencies.

> **Release status (`v1.0.0`, 2026-12-20):** All P0 requirements and post-G4 roadmap stages (`V01X-1`–`V01X-3`, `P1.1`–`P1.5`, `P2.1`–`P2.2`, `V100-1`) are implemented and verified sequentially on Windows CPU (`912` backend `pytest` tests + `50` Playwright E2E tests = `962 passed, 0 failed, 0 skipped`, warning-free `uv build`, `ruff` + `mypy` clean, code-split frontend build `85.21 kB` initial JS, and verified `breast-cancer` (`35.5s`), `california-housing` (`101.9s`), and `bank-marketing` (`136.6s`) end-to-end demos). See [docs/VALIDATION.md](docs/VALIDATION.md) for raw measured evidence.

## Table of contents

- [Why ModelArena](#why-modelarena)
- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Example datasets & reproducible demos](#example-datasets--reproducible-demos)
- [Verified reference results](#verified-reference-results)
- [Educational evaluation protocol](#educational-evaluation-protocol)
- [Running tests & build checks](#running-tests--build-checks)
- [Resource policy & limitations](#resource-policy--limitations)
- [Documentation](#documentation)
- [Contributing & license](#contributing--license)

## Why ModelArena

A high metric score only matters when the evaluation protocol is honest. Preprocessing before cross-validation, tuning on test results, leaking future timestamps or shared groups across folds, or omitting a Dummy baseline can make weak workflows look strong.

ModelArena enforces sound tabular ML discipline by construction: isolate the holdout immediately, profile training data only, fit preprocessing, inner hyperparameter search, and MLP early stopping strictly inside each training fold, compare all models on shared frozen folds, record complete provenance, and unlock the holdout for a single audited final evaluation.

## Capabilities

- **Bounded CSV ingestion & training-only profiling:** Streaming CSV validation (`<= 20 MB`, `<= 50,000` rows), raw/canonical SHA-256 fingerprints, explicit target/positive-label/feature selection, duplicate-row risk acknowledgement, and training-only profiling with heuristic leakage and imbalance warnings.
- **Leakage-safe splitting & task protocols:**
  - Tasks: `binary_classification` (`f1`, `average_precision`), `multiclass` (`macro_f1`, `log_loss`), and `regression` (`rmse`, `mae`).
  - Splits: default 80/20 locked holdout + 5-fold CV (validated 4/3/2 fallback), plus explicit `group_kfold` (group-disjoint folds) and `time_series_split` (strict forward-only temporal splits) with zero silent fallback to random splits.
- **Comparable classical & neural models (CPU-only):**
  - Classification (binary & multiclass): `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, and PyTorch CPU MLP (`64/32/ReLU`, Adam `1e-3`, batch `32`, patience `10`, max `100` epochs).
  - Regression: `DummyRegressor`, `Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, and PyTorch CPU MLP (`MSELoss`).
  - Optional fold-local nested `RandomizedSearchCV` (`<= 12` configurations per family, closed typed grids) and in-process parallel RandomForest tree fitting (`n_jobs=compute_threads` with BLAS/OpenMP at `1`).
- **Transparent CV comparison, importance & explanations:** CV-only leaderboard ranked by preselected primary metric, fold mean/std, baseline delta, fit/score durations, explicit null reasons, per-fold loss/diagnostic charts, validation-only permutation feature importance, and deterministic rule-based commentary (with optional opt-in local-only Ollama verification requiring `cloud.disabled === true`).
- **Reproducible records & trusted local export:** Local MLflow SQLite/artifact tracking, checksummed immutable manifests, and authenticated JSON model package export/import (`X-ModelArena-SHA256`, zero `pickle`/`joblib` deserialization).
- **Durable local worker execution:** Separate Windows-safe spawned worker process, single active job, heartbeat/RSS/timeout monitoring, cooperative/forced cancellation, and restart reconciliation.
- **Audited finalization, offline reports & deletion:** Freeze one CV-selected candidate, refit on full training data (`ceil(median(best_epoch))` for MLP), evaluate locked holdout once, download an offline HTML/JSON/SVG ZIP report (zero external URLs or scripts), and delete datasets across stores while retaining only a minimal keyed scope-lock tombstone.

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

FastAPI validates requests and enqueues jobs; training always executes in a separate spawned child managed by `apps.api.workers.runner`. Application SQLite owns metadata, queue leases, and holdout locks; MLflow uses a separate local SQLite store and artifact directory. User uploads, databases, models, and reports live outside Git in `%LOCALAPPDATA%/ModelArena` on Windows or `$XDG_DATA_HOME/modelarena` on Linux/macOS (override via an absolute local `MODELARENA_HOME`).

### Technology stack

| Layer | Technologies |
|---|---|
| Dashboard | React 18, TypeScript, Vite, Tailwind CSS, shadcn/ui primitives, Recharts |
| API & CLI | FastAPI, Pydantic, Uvicorn, stdlib `modelarena` console script |
| Data & classical ML | pandas, NumPy, scikit-learn |
| Neural networks | PyTorch CPU |
| State & tracking | SQLite (v9 schema), local MLflow |
| Verification | pytest, httpx, Playwright, ruff, mypy |
| Dependency locking | `uv` (`uv.lock`), `npm` (`apps/web/package-lock.json`) |

## Quick start

Prerequisites: Python 3.12 ([`uv`](https://docs.astral.sh/uv/)) and Node 22/24 (`npm`). Commands below are verified on Windows PowerShell.

```powershell
# 1. Install locked Python (including the `modelarena` console script) and frontend dependencies
uv sync --locked
npm --prefix apps/web ci

# Verify CLI installation
uv run --locked --no-sync modelarena --version
uv run --locked --no-sync modelarena --help

# 2. Option A (1-command launcher) — starts the three loopback processes together
# Prints the per-session token and tears down the entire process tree on Ctrl+C
uv run --locked --no-sync modelarena run

# 2. Option B (manual 3 terminals) — start each process separately from the repo root
# Terminal 1 — Loopback API (binds 127.0.0.1:8765 and prints the per-session token)
uv run --locked --no-sync modelarena server --ui-origin http://127.0.0.1:5173

# Terminal 2 — Local training worker
uv run --locked --no-sync modelarena worker

# Terminal 3 — React dashboard (http://127.0.0.1:5173)
npm --prefix apps/web run dev -- --host 127.0.0.1
```

Direct module invocations (`uv run --locked python -m scripts.run_local`, `apps.api.server`, `apps.api.workers.runner`) remain equally supported.

Paste the session token printed at startup into the dashboard UI. The token stays in browser memory only (never stored in `localStorage`, cookies, or the URL).

## Example datasets & reproducible demos

ModelArena never downloads remote datasets during training or demos. Prepare offline example caches explicitly first (CSVs and SHA-256 manifests are written under gitignored `data/examples/`):

```powershell
# Bundled offline dataset (569 rows, 30 numeric features, binary classification; no network required)
uv run --locked --no-sync modelarena fetch-examples --dataset breast-cancer

# Explicit opt-in one-time download for California Housing (20,640 rows, 8 numeric features, regression)
# Also populates scikit-learn's local data_home cache for scripts/benchmark.py
uv run --locked --no-sync modelarena fetch-examples --dataset california-housing --accept-download

# Explicit opt-in one-time download for UCI Bank Marketing (45,211 rows, 15 mixed features; `duration` excluded)
uv run --locked --no-sync modelarena fetch-examples --dataset bank-marketing --accept-download
```

Run the frozen end-to-end demos (5-fold CV across all 5 required families, Dummy baseline check, MLP loss curves, local MLflow + manifest checksums, CV-only winner selection, full-train refit, one-time holdout evaluation, and verified offline ZIP report under gitignored `artifacts/demos/`):

```powershell
# Frozen configs live in experiments/configs/*.json
uv run --locked --no-sync modelarena demo --dataset breast-cancer
uv run --locked --no-sync modelarena demo --dataset california-housing
uv run --locked --no-sync modelarena demo --dataset bank-marketing
```

## Verified reference results

Measured on reference hardware (AMD Ryzen 5 5500U 6C/12T, 15.33 GiB RAM, Windows 11, CPU-only, `T=4` / `4 GiB` provisional cap):

| Check | Result | Key Metrics |
|---|---|---|
| Breast Cancer demo (`569 × 31`, `f1`) | **Passed** (`35.5s`) | CV winner `logistic` `0.9808` vs Dummy `0.7703`; Holdout `F1 = 0.9861`, `ROC-AUC = 0.9954` |
| California Housing demo (`20,640 × 9`, `rmse`) | **Passed** (`101.9s`) | CV winner `hist_gradient_boosting` `0.4701` vs Dummy `1.1564` (`rf = 0.5108`, `mlp = 0.5344`); Holdout `RMSE = 0.4620`, `R² = 0.8371` |
| Bank Marketing demo (`45,211 × 17`, `average_precision`, `duration` excluded) | **Passed** (`136.6s`) | CV winner `random_forest` `0.4441` vs Dummy `0.1170`; Holdout `AP = 0.4537`, `ROC-AUC = 0.8041` |
| Full automated test suite (`v1.0.0`) | **962 passed, 0 failed, 0 skipped** | `912` backend `pytest` (`15m25s`) + `50` Playwright E2E (`3.2m`) + frontend build (`7.74s`, `85.21 kB` initial JS) |
| Packaging & static gates (`v1.0.0`) | **Passed** | `uv lock --check`, warning-free `uv build` (wheel + sdist), `ruff check .`, `mypy` (`10` files), `git diff --check` |
| 27-trial CPU benchmark (`L-G3b`, `T=2/4/6`) | **Completed** (`25m55s`) | `work_equivalence = true`, peak RSS `396.65 MiB`, min avail RAM `7.70 GiB`, max API p95 `51.79 ms` |
| 5-min 3-terminal live check (`D28a`) | **Passed** (`301.0s`) | `444` probes / `0` failed; API p95 `16.92 ms`, UI p95 `3.93 ms`, min avail RAM `7.73 GiB`, worker tree RSS `785.55 MiB` |

## Educational evaluation protocol

1. **Select the primary metric and split protocol up front:** `f1` or `average_precision` (binary), `macro_f1` or `log_loss` (multiclass), or `rmse` / `mae` (regression); choose IID, `group_kfold`, or `time_series_split` explicitly.
2. **Isolate the holdout immediately:** Default 80/20 split (stratified, group-disjoint, or tail temporal holdout). Dataset profiling, preprocessing, nested tuning, permutation importance, and MLP early stopping never touch holdout rows.
3. **Compare fairly on shared CV folds:** All 5 families (Dummy baseline + 3 classical families + PyTorch CPU MLP) train and score on identical frozen folds with fold-local preprocessing.
4. **Evaluate holdout once:** Freeze one CV-selected candidate, refit on the full training partition (`ceil(median(best_epoch))` for MLP), score once on the locked holdout with a durable audit trail, export the authenticated JSON model package if needed, and download the offline ZIP report.

## Running tests & build checks

Run heavy test suites **sequentially** (one at a time) to respect the 4 GiB system RAM headroom:

```powershell
# Lockfile, package build, lint, and static type checks
uv lock --check
uv build
uv run --locked --no-sync ruff check .
uv run --locked --no-sync mypy

# All backend unit + integration + backend E2E tests (single command)
uv run --locked --no-sync pytest -q

# Fast CLI & packaging unit tests only
uv run --locked --no-sync pytest tests/unit/test_cli.py -q

# Backend end-to-end local workflow test only
uv run --locked --no-sync pytest tests/e2e/test_local_flow.py -q

# Frontend type-check and production build
npm --prefix apps/web run build

# Frontend Playwright E2E tests (install Chromium once if needed: npx --prefix apps/web playwright install chromium)
npm --prefix apps/web run test:e2e
```

## Resource policy & limitations

- **Resource defaults:** `T=4` compute threads (`MODELARENA_COMPUTE_THREADS` accepts `2`, `4`, or `6`), `4 GiB` execution-child RSS soft cap, `4 GiB` system free-RAM reserve, and one active training job. Conservatively labelled **provisional** per `scripts/benchmark_policy.py` alongside the measured `L-G3b` and `D28a` evidence in [docs/VALIDATION.md](docs/VALIDATION.md).
- **Input bounds:** Upload limit `20 MB` (`20,000,000` bytes) and `50,000` rows; dense encoded matrix budget `512 MiB` (`<= 100` categories/column, `<= 2,048` encoded features).
- **Scope limits:** Single-user, local CPU-only tabular experimentation. Multi-user auth, distributed training, GPU orchestration, cloud deployment, paid/remote LLM APIs, live inference serving, and untrusted `pickle`/`joblib` model loading are intentionally out of scope.

## Documentation

| Document | Purpose |
|---|---|
| [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) | Product scope, P0 requirements, and Definition of Done |
| [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | Leakage rules, split/fold contract, metrics, and determinism tolerances |
| [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md) | Model families, intended use, provenance, and limitations |
| [docs/VALIDATION.md](docs/VALIDATION.md) | Raw verification outputs, benchmark metrics, and release audits |
| [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) | Delivery history, Decision Log, and completed roadmap |
| [CHANGELOG.md](CHANGELOG.md) | Versioned release history |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contributor setup, invariants, and PR workflow |
| [SECURITY.md](SECURITY.md) | Threat model, security boundaries, and vulnerability reporting |
| [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) | Community participation guidelines |

## Contributing & license

Contributions that preserve ModelArena's leakage-safety and local-first guarantees are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Released under the [MIT License](LICENSE).
