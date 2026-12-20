<div align="center">

# ModelArena

**Fair comparisons. Reproducible experiments. Honest evaluation.**

*A local-first, CPU-only tabular ML experimentation and evaluation platform that enforces leakage-safe cross-validation, one-time holdout locks, and reproducible offline reports by construction.*

[![CI](https://github.com/reshandytaftazani/modelarena/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/reshandytaftazani/modelarena/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/reshandytaftazani/modelarena?style=flat-square&color=16a34a)](https://github.com/reshandytaftazani/modelarena/releases/tag/v1.0.0)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Compute: CPU only](https://img.shields.io/badge/compute-CPU%20only-0f766e?style=flat-square)](docs/VALIDATION.md)
[![Design: Local-first](https://img.shields.io/badge/design-local--first-2563eb?style=flat-square)](SECURITY.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

[Quick Start](#quick-start) · [Why ModelArena](#why-modelarena) · [Features](#key-features) · [Benchmarks & Demos](#verified-benchmarks--demos) · [Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md)

</div>

---

ModelArena combines **scikit-learn** classical baselines and a **PyTorch CPU MLP** inside a single local workflow: bounded CSV ingestion, training-only profiling, frozen IID / grouped / temporal splits, fold-local preprocessing and nested hyperparameter tuning, validation-only permutation importance, deterministic observed-metric explanations, local MLflow tracking, authenticated JSON model export (**no pickle**), and standalone offline HTML/JSON/SVG ZIP reports — all behind a React dashboard and a stdlib `modelarena` CLI with **zero GPU, cloud, or paid API dependencies**.

## Why ModelArena

A great metric score means nothing if the evaluation protocol leaked information. Most notebooks make it effortless to preprocess before splitting, tune hyperparameters against test results, leak shared groups or future timestamps across folds, or forget a Dummy baseline.

ModelArena makes honest tabular evaluation the default path:

| Common Tabular ML Pitfall | ModelArena Guarantee |
|---|---|
| Fitting scalers/encoders on the full dataset | **Fold-local `FoldPreprocessor`** fitted strictly inside each outer/inner training fold with a 512 MiB dense guard. |
| Repeatedly peeking at the test set | **Durable one-time holdout lock** in SQLite (`evaluation_scopes`) — holdout is isolated at configuration time and unlocked once for an audited final evaluation. |
| Random splits on grouped or temporal data | **Explicit split protocols** (`group_kfold`, `time_series_split`, or stratified/KFold IID) with fail-closed validation and zero silent fallback to random splits. |
| Tuning on outer validation or holdout | **Strictly inner-fold `RandomizedSearchCV`** (`<= 12` configs/family, closed typed grids) and inner-split MLP early stopping. |
| Comparing models on different folds or omitting baselines | **Shared frozen folds + mandatory `Dummy` baseline** with baseline deltas, fold mean/std, durations, and explicit `null` metric reasons (never fabricated zeros). |
| Unsafe `pickle`/`joblib` model sharing | **Authenticated JSON model packages** (`X-ModelArena-SHA256`) decoding fixed numeric layouts only — zero arbitrary object deserialization. |
| Broken external links or cloud lock-in | **100% local & offline** — loopback API with per-session memory-only token, private local storage, zero-script offline ZIP reports, and opt-in local-only Ollama (`cloud.disabled === true`). |

## Key Features

- **Three task types & three split protocols:**
  - **Binary classification** (`f1`, `average_precision`), **multiclass classification** (`macro_f1`, `log_loss`), and **regression** (`rmse`, `mae`).
  - **IID** (stratified/KFold), **GroupKFold** (group-disjoint holdout and folds), and **TimeSeriesSplit** (strict forward-only temporal holdout and expanding prefixes).
- **Five comparable model families per task (CPU-only):**
  - `Dummy`, `LogisticRegression` / `Ridge`, `RandomForest` (in-process parallel tree fitting with BLAS/OpenMP pinned to `1`), `HistGradientBoosting`, and **PyTorch CPU MLP** (`64/32/ReLU`, Adam `1e-3`, batch `32`, inner-split early stopping, `ceil(median(best_epoch))` final refit).
- **Honest diagnostics & explainability:**
  - Per-fold loss curves, ROC/PR curves, confusion matrices, bounded regression residual samples, **validation-only permutation feature importance**, and a **deterministic rule-based explainer** (with optional opt-in local-only Ollama narrative).
- **Durable local execution & provenance:**
  - Loopback FastAPI server + separate Windows-safe spawned worker process (`single active job`, heartbeat/RSS/timeout watchdogs, cooperative & forced cancellation, restart reconciliation) + local SQLite (v9 schema) and MLflow tracking with SHA-256 manifests.
- **Portable outputs & complete deletion:**
  - Download standalone offline HTML/JSON/SVG ZIP reports, export authenticated JSON model packages (`LocalModel.predict()`), and delete datasets across stores while preserving only a minimal keyed scope-lock tombstone.

## Quick Start

> **Prerequisites:** Python 3.12 ([`uv`](https://docs.astral.sh/uv/)) and Node.js 22/24 (`npm`).

### 1. Install locked dependencies

```powershell
git clone https://github.com/reshandytaftazani/modelarena.git
cd modelarena

uv sync --locked
npm --prefix apps/web ci

uv run --locked --no-sync modelarena --version
# modelarena 1.0.0
```

### 2. Launch the local stack (1 command)

```powershell
uv run --locked --no-sync modelarena run
```

This starts the loopback API (`http://127.0.0.1:8765`), separate training worker, and React dashboard (`http://127.0.0.1:5173`), prints your fresh per-session token, and cleanly tears down the entire process tree on `Ctrl+C`.

<details>
<summary><b>Alternative: Manual 3-terminal startup</b></summary>

```powershell
# Terminal 1 — Loopback FastAPI server (prints per-session token)
uv run --locked --no-sync modelarena server --ui-origin http://127.0.0.1:5173

# Terminal 2 — Local training worker
uv run --locked --no-sync modelarena worker

# Terminal 3 — React dashboard
npm --prefix apps/web run dev -- --host 127.0.0.1
```

Direct module calls (`uv run --locked python -m scripts.run_local`, `apps.api.server`, `apps.api.workers.runner`) remain equally supported.

</details>

### 3. Run a 35-second offline end-to-end demo

Prepare an offline example dataset and run the full production pipeline (upload → training-only profile → frozen 5-fold CV across all 5 families → MLflow + manifest checksums → CV winner selection → full-train refit → one-time holdout evaluation → verified offline ZIP report):

```powershell
uv run --locked --no-sync modelarena fetch-examples --dataset breast-cancer
uv run --locked --no-sync modelarena demo --dataset breast-cancer
```

<details>
<summary><b>Sample verified output (`breast-cancer`)</b></summary>

```json
{
  "dataset_key": "breast-cancer",
  "baseline_check": {
    "primary_metric": "f1",
    "direction": "maximize",
    "winner_family": "logistic",
    "winner_mean": 0.9808,
    "dummy_mean": 0.7703,
    "baseline_delta": 0.2106,
    "beats_dummy": true
  },
  "final_evaluation": {
    "selected_family": "logistic",
    "sample_count": 114,
    "metrics": { "f1": 0.9861, "roc_auc": 0.9954, "average_precision": 0.9971 },
    "confusion_matrix": [[41, 1], [1, 71]],
    "state": "evaluated"
  },
  "report_verification": { "status": "evaluated" },
  "total_wall_seconds": 35.514
}
```

</details>

For larger datasets, explicitly opt in to a one-time offline cache download (ModelArena never downloads data during training or demos):

```powershell
uv run --locked --no-sync modelarena fetch-examples --dataset california-housing --accept-download
uv run --locked --no-sync modelarena demo --dataset california-housing

uv run --locked --no-sync modelarena fetch-examples --dataset bank-marketing --accept-download
uv run --locked --no-sync modelarena demo --dataset bank-marketing
```

## Architecture at a Glance

```mermaid
flowchart LR
  UI["React Dashboard (Vite)"] -->|X-ModelArena-Token| API["FastAPI (127.0.0.1)"]
  API --> DB[("App SQLite (v9)")]
  Worker["Worker Supervisor"] --> DB
  Worker -->|Spawned Child| ML["Pure ML Protocol Modules (ml/)"]
  ML --> MLflow["Local MLflow SQLite + Artifacts"]
  ML --> Reports["Offline ZIP Reports & JSON Models"]
  API --> Reports
```

`ml/` has zero FastAPI or React imports. User uploads, SQLite databases, MLflow runs, and reports live strictly outside Git in `%LOCALAPPDATA%/ModelArena` (Windows) or `$XDG_DATA_HOME/modelarena` (Linux/macOS), configurable via an absolute local `MODELARENA_HOME`. See [docs/ARCHITECTURE_OVERVIEW.md](docs/ARCHITECTURE_OVERVIEW.md) for process isolation, leakage firewalls, and storage layout.

## Verified Benchmarks & Demos

Measured on reference hardware (**AMD Ryzen 5 5500U 6C/12T, 15.33 GiB RAM, Windows 11, CPU-only, `T=4` / `4 GiB` provisional cap**):

| Verification Gate | Result | Measured Metrics |
|---|---|---|
| **Breast Cancer demo** (`569 × 31`, `f1`) | **Passed** (`35.5s`) | CV winner `logistic` `0.9808` vs Dummy `0.7703` (`+0.2106`); Holdout `F1 = 0.9861`, `ROC-AUC = 0.9954` |
| **California Housing demo** (`20,640 × 9`, `rmse`) | **Passed** (`101.9s`) | CV winner `hist_gradient_boosting` `0.4701` vs Dummy `1.1564` (`rf = 0.5108`, `mlp = 0.5344`); Holdout `RMSE = 0.4620`, `R² = 0.8371` |
| **Bank Marketing demo** (`45,211 × 17`, `average_precision`, `duration` excluded) | **Passed** (`136.6s`) | CV winner `random_forest` `0.4441` vs Dummy `0.1170` (`+0.3271`); Holdout `AP = 0.4537`, `ROC-AUC = 0.8041` |
| **Automated test suite (`v1.0.0`)** | **962 passed, 0 failed, 0 skipped** | `912` backend `pytest` (`15m25s`) + `50` Playwright E2E (`3.2m`) + Vite build (`7.74s`, `85.21 kB` initial JS) |
| **Packaging & static gates** | **Passed** | `uv lock --check`, warning-free `uv build` (wheel + sdist), `ruff check .`, `mypy` (`10` files), `git diff --check` |
| **27-trial CPU thread benchmark (`L-G3b`)** | **Completed** (`25m55s`) | `work_equivalence = true`, peak RSS `396.65 MiB`, min avail RAM `7.70 GiB`, max API p95 `51.79 ms` |
| **5-min 3-terminal live check (`D28a`)** | **Passed** (`301.0s`) | `444/444` probes succeeded; API p95 `16.92 ms`, UI p95 `3.93 ms`, min avail RAM `7.73 GiB`, worker RSS `785.55 MiB` |

Full raw evidence and command logs live in [docs/VALIDATION.md](docs/VALIDATION.md).

## Documentation

ModelArena's documentation is organized around the [Diátaxis](https://diataxis.fr/) framework — start at the **[Documentation Hub](docs/README.md)** or jump directly to what you need:

| Quadrant | Document | What you'll find |
|---|---|---|
| **Start Here** | [docs/README.md](docs/README.md) | Complete documentation map and reading paths by role |
| **Tutorial** | [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | Step-by-step walkthrough: setup, dashboard workflow, offline demos, portable model import |
| **Reference** | [docs/CLI_AND_API_REFERENCE.md](docs/CLI_AND_API_REFERENCE.md) | `modelarena` CLI subcommands, environment variables, `/api/v1` endpoints & error codes |
| **Reference** | [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md) | All 5 model families, hyperparameters, nested tuning, MLP refit policy & limitations |
| **Explanation** | [docs/ARCHITECTURE_OVERVIEW.md](docs/ARCHITECTURE_OVERVIEW.md) | Process isolation, leakage firewalls, SQLite v9 schema & artifact boundaries |
| **Explanation** | [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | Scientific rules for splitting, fold-local preprocessing, metrics, determinism & seeds |
| **Evidence** | [docs/VALIDATION.md](docs/VALIDATION.md) | Raw benchmark numbers, release audits & sequential test evidence |
| **Project** | [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) | Version history, contributor invariants & security policy |

## Resource Policy & Non-Goals

- **Resource bounds:** `T=4` compute threads (`MODELARENA_COMPUTE_THREADS` accepts `2`, `4`, or `6`), `4 GiB` child RSS soft cap, `4 GiB` system free-RAM reserve, and one active training job (`provisional` policy per `scripts/benchmark_policy.py`).
- **Input bounds:** Uploads up to `20 MB` (`20,000,000` bytes) and `50,000` rows; `512 MiB` dense encoded matrix budget (`<= 100` categories/column, `<= 2,048` encoded features).
- **Explicit non-goals:** Multi-user auth, distributed clusters, GPU orchestration, cloud deployment, paid/remote LLM APIs, live inference serving, and untrusted `pickle`/`joblib` deserialization.

## Contributing & License

Contributions that preserve ModelArena's leakage-safety, reproducibility, and local-first guarantees are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) before opening a pull request.

Released under the [MIT License](LICENSE).
