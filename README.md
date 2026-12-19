# ModelArena

**Fair comparisons. Reproducible experiments. Honest evaluation.**

[![Release: v0.1.0](https://img.shields.io/badge/release-v0.1.0_(G4_PASS)-16a34a?style=flat-square)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab?style=flat-square)](pyproject.toml)
[![Compute: CPU only](https://img.shields.io/badge/compute-CPU%20only-0f766e?style=flat-square)](docs/VALIDATION.md)
[![Design: Local-first](https://img.shields.io/badge/design-local--first-2563eb?style=flat-square)](SECURITY.md)

ModelArena is a local-first, CPU-only machine learning experimentation and evaluation platform for tabular binary classification and regression. It combines scikit-learn baselines and a PyTorch CPU MLP with strict leakage-safe cross-validation, a durable one-time holdout lock, local MLflow tracking, standalone offline HTML/JSON/SVG reports, and a React dashboard — with zero GPU, cloud, or paid LLM dependencies.

> **Release status (`v0.1.0` — Gate G4 PASS, 2026-12-19):** All 13 P0 requirements are implemented, optimized, and verified on Windows CPU (`711` backend `pytest` tests + `49` Playwright E2E tests passed with `0` skips, code-split frontend production build, verified `breast-cancer` (`28.5s`) and `california-housing` (`1m50s`) end-to-end demos, 27-trial CPU benchmark, and 5-minute 3-terminal live check). See [docs/VALIDATION.md](docs/VALIDATION.md) for raw measured evidence.

## Table of contents

- [Why ModelArena](#why-modelarena)
- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Example datasets & reproducible demos](#example-datasets--reproducible-demos)
- [Verified reference results](#verified-reference-results)
- [Educational evaluation protocol](#educational-evaluation-protocol)
- [Running tests](#running-tests)
- [Resource policy & limitations](#resource-policy--limitations)
- [Documentation](#documentation)
- [Contributing, roadmap & license](#contributing-roadmap--license)

## Why ModelArena

A high metric score only matters when the evaluation protocol is honest. Preprocessing before cross-validation, tuning on test results, or omitting a Dummy baseline can make weak workflows look strong.

ModelArena enforces sound tabular ML discipline by construction: isolate the holdout immediately, profile training data only, fit preprocessing and MLP early stopping inside each training fold, compare all models on shared frozen folds, record complete provenance, and unlock the holdout for a single audited final evaluation.

## Capabilities

- **Bounded CSV ingestion & training-only profiling:** Streaming CSV validation (`<= 20 MB`, `<= 50,000` rows), raw/canonical SHA-256 fingerprints, explicit target/positive-label/feature selection, duplicate-row risk acknowledgement, and training-only profiling with heuristic leakage and imbalance warnings.
- **Comparable classical & neural models (CPU-only):**
  - Binary classification: `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, and PyTorch CPU MLP (`64/32/ReLU`, Adam `1e-3`, batch `32`, `BCEWithLogitsLoss`, patience `10`, max `100` epochs).
  - Regression: `DummyRegressor`, `Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, and PyTorch CPU MLP (`MSELoss`).
- **Leakage prevention:** Fold-local imputation, scaling, and one-hot encoding inside every fit; MLP early stopping uses an inner split inside each outer training fold, never outer validation or holdout.
- **Transparent CV comparison:** CV-only leaderboard ranked by preselected primary metric (`F1`/`average_precision` or `RMSE`/`MAE`), fold mean/std, baseline delta, fit/score durations, explicit null metric reasons, and per-fold loss/diagnostic charts.
- **Reproducible records:** Local MLflow SQLite/artifact tracking and checksummed immutable manifests capturing seeds, hashes, fold IDs, hyperparameters, library versions, and metrics.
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
| API & validation | FastAPI, Pydantic, Uvicorn |
| Data & classical ML | pandas, NumPy, scikit-learn |
| Neural networks | PyTorch CPU |
| State & tracking | SQLite, local MLflow |
| Verification | pytest, httpx, Playwright |
| Dependency locking | `uv` (`uv.lock`), `npm` (`apps/web/package-lock.json`) |

## Quick start

Prerequisites: Python 3.12 ([`uv`](https://docs.astral.sh/uv/)) and Node 22/24 (`npm`). Commands below are verified on Windows PowerShell.

```powershell
# 1. Install locked Python and frontend dependencies
uv sync --locked
npm --prefix apps/web ci

# 2. Option A (1-command launcher) — starts the same three loopback processes together
# Prints the per-session token and tears down the entire process tree on Ctrl+C
uv run --locked python -m scripts.run_local

# 2. Option B (manual 3 terminals) — start each process separately from the repo root
# Terminal 1 — Loopback API (binds 127.0.0.1:8765 and prints the per-session token)
uv run --locked python -m apps.api.server --ui-origin http://127.0.0.1:5173

# Terminal 2 — Local training worker
uv run --locked python -m apps.api.workers.runner

# Terminal 3 — React dashboard (http://127.0.0.1:5173)
npm --prefix apps/web run dev -- --host 127.0.0.1
```

Paste the session token printed at startup into the dashboard UI. The token stays in browser memory only (never stored in `localStorage`, cookies, or the URL).

## Example datasets & reproducible demos

ModelArena never downloads remote datasets during training or demos. Prepare offline example caches explicitly first (CSVs and SHA-256 manifests are written under gitignored `data/examples/`):

```powershell
# Bundled offline dataset (569 rows, 30 numeric features, binary classification; no network required)
uv run --locked python -m scripts.fetch_examples --dataset breast-cancer

# Explicit opt-in one-time download for California Housing (~20,640 rows, 8 numeric features, regression)
# Also populates scikit-learn's local data_home cache for scripts/benchmark.py
uv run --locked python -m scripts.fetch_examples --dataset california-housing --accept-download
```

Run the frozen end-to-end demos (5-fold CV across all 5 required families, Dummy baseline check, MLP loss curves, local MLflow + manifest checksums, CV-only winner selection, full-train refit, one-time holdout evaluation, and verified offline ZIP report under gitignored `artifacts/demos/`):

```powershell
# Frozen configs live in experiments/configs/breast_cancer.json and california_housing.json
uv run --locked python -m scripts.demo --dataset breast-cancer
uv run --locked python -m scripts.demo --dataset california-housing
```

## Verified reference results

Measured on reference hardware (AMD Ryzen 5 5500U 6C/12T, 15.33 GiB RAM, Windows 11, CPU-only, `T=4` / `4 GiB` cap):

| Check | Result | Key Metrics |
|---|---|---|
| Breast Cancer demo (`569 × 31`, `f1`) | **Passed** (`28.5s`) | CV winner `logistic` `0.9808` vs Dummy `0.7703`; Holdout `F1 = 0.9861`, `ROC-AUC = 0.9954` |
| California Housing demo (`20,640 × 9`, `rmse`) | **Passed** (`1m50s`) | CV winner `hist_gradient_boosting` `0.4701` vs Dummy `1.1564` (`mlp = 0.5310`); Holdout `RMSE = 0.4620`, `R² = 0.8371` |
| 27-trial CPU benchmark (`T=2/4/6`) | **Completed** (`25m55s`) | `work_equivalence = true`, peak RSS `396.65 MiB`, min avail RAM `7.70 GiB`, max API p95 `51.79 ms` |
| 5-min 3-terminal live check | **Passed** (`301.0s`) | `444` probes / `0` failed; API p95 `16.92 ms`, UI p95 `3.93 ms`, min avail RAM `7.73 GiB`, worker tree RSS `785.55 MiB` |
| Full automated test suite | **760 passed, 0 skipped** | `711` backend `pytest` (`9m32s`) + `49` Playwright E2E (`3.2m`) + frontend build (`84.58 kB` initial JS) |

## Educational evaluation protocol

1. **Select the primary metric up front:** `F1` (or `average_precision` for strong class imbalance) for binary classification; `RMSE` or `MAE` for regression.
2. **Isolate the holdout immediately:** Default 80/20 split (stratified for classification). Dataset profiling, preprocessing, model selection, and MLP early stopping never touch holdout rows.
3. **Compare fairly on shared CV folds:** All 5 families (Dummy baseline + 3 classical families + PyTorch CPU MLP) train and score on identical frozen folds with fold-local preprocessing.
4. **Evaluate holdout once:** Freeze one CV-selected candidate, refit on the full training partition (`ceil(median(best_epoch))` for MLP), score once on the locked holdout with a durable audit trail, and inspect confusion matrices or residuals alongside offline reports.

## Running tests

Run heavy test suites **sequentially** (one at a time) to respect the 4 GiB system RAM headroom:

```powershell
# All backend unit + integration + backend E2E tests (single command)
uv run --locked --no-sync pytest

# Backend end-to-end local workflow test only (binary classification + regression)
uv run --locked --no-sync pytest tests/e2e/test_local_flow.py -q

# Frontend type-check and production build
npm --prefix apps/web run build

# Frontend Playwright E2E tests (install Chromium once if needed: npx --prefix apps/web playwright install chromium)
npm --prefix apps/web run test:e2e
```

## Resource policy & limitations

- **Resource defaults:** `T=4` compute threads (`MODELARENA_COMPUTE_THREADS` accepts `2`, `4`, or `6`), `4 GiB` execution-child RSS soft cap, `4 GiB` system free-RAM reserve, and one active training job. Conservatively labelled **provisional** per `scripts/benchmark_policy.py` alongside the measured `L-G3b` and `D28a` evidence in [docs/VALIDATION.md](docs/VALIDATION.md).
- **Input bounds:** Upload limit `20 MB` (`20,000,000` bytes) and `50,000` rows; dense encoded matrix budget `512 MiB` (`<= 100` categories/column, `<= 2,048` encoded features).
- **Scope limits:** Single-user, local CPU-only binary classification and regression on approximately independent tabular rows. Multiclass, grouped/temporal splitting, multi-user operation, distributed training, cloud deployment, live inference hosting, untrusted pickle deserialization, and autonomous LLM agents are out of MVP scope.

## Documentation

| Document | Purpose |
|---|---|
| [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) | Product scope, P0 requirements, and Definition of Done |
| [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | Leakage rules, split/fold contract, metrics, and determinism tolerances |
| [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md) | Model families, intended use, provenance, and limitations |
| [docs/VALIDATION.md](docs/VALIDATION.md) | Raw verification outputs, benchmark metrics, and 13-item G4 audit |
| [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) | Delivery history, Decision Log, and post-G4 P1/P2 backlog |
| [CHANGELOG.md](CHANGELOG.md) | Versioned release history |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contributor setup, invariants, and PR workflow |
| [SECURITY.md](SECURITY.md) | Threat model, security boundaries, and vulnerability reporting |
| [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) | Community participation guidelines |

## Contributing, roadmap & license

ModelArena is designed to grow cleanly beyond `v0.1.0` (nested tuning, validation-only permutation importance, trusted local model export/import, new tabular model families, and optional local-only explanations). See the post-G4 extensibility roadmap in [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) and module extension points in [CONTRIBUTING.md](CONTRIBUTING.md).

Contributions that preserve ModelArena's leakage-safety and local-first guarantees are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Released under the [MIT License](LICENSE).
