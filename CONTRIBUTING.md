# Contributing to ModelArena

Thank you for your interest in contributing to ModelArena. This project prioritizes scientific honesty, leakage prevention, reproducibility, and lean local-first engineering over feature volume.

## Core Invariants (Non-Negotiable)

Before proposing or implementing any change, verify that it preserves these guarantees:

1. **Zero holdout or outer-fold leakage:** Profiling, preprocessing, tuning, and MLP early stopping must fit exclusively on the appropriate training partition. Holdout data must never influence model selection and must remain gated by the one-time evaluation lock.
2. **Deterministic, audited experiments:** Preserve explicit seeds (`split_seed` vs `model_seed`), persisted split/fold identities, checksummed manifests, and explicit null metric reasons (never silently substitute `0`).
3. **Local CPU-only execution:** No paid AI/cloud dependencies, no GPU requirement, no Redis/Celery/Kubernetes, single active training job by default, and bounded CPU threads and RAM.
4. **Safe artifacts and clean Git hygiene:** Never deserialize untrusted pickle/joblib/model files. Never commit user datasets, SQLite databases, MLflow runs, reports, or secrets.

## Local Development Setup

Prerequisites: Python 3.12 (`uv`) and Node 22/24 (`npm`).

```powershell
# Install locked Python and frontend dependencies
uv sync --locked
npm --prefix apps/web ci

# Install Chromium once if you plan to run Playwright E2E tests
npx --prefix apps/web playwright install chromium
```

## Running Tests

Run heavy suites **sequentially** (one at a time) to respect the 4 GiB system RAM headroom:

```powershell
# Fast targeted backend test
uv run --locked --no-sync pytest tests/unit/test_metrics.py -q

# Full backend test suite (unit + integration + backend E2E)
uv run --locked --no-sync pytest

# Frontend type-check and production build
npm --prefix apps/web run build

# Frontend Playwright E2E suite
npm --prefix apps/web run test:e2e

# Lockfile and whitespace hygiene
uv lock --check
git diff --check
```

## Architecture Extension Points

The codebase keeps pure ML, API/SQLite orchestration, worker execution, and React UI strictly separated so future P1/P2 features can plug in without rewriting the core:

- **New model families & hyperparameter tuning:** Register families in `ml/models/classical.py` (`classical_families`, `model_families`, `make_classical`) or `ml/models/mlp.py`; custom PyTorch `DataLoader`/`nn.Module`/`loss_fn` inputs work out of the box in `ml/training/mlp_loop.py` (fast-path slicing automatically falls back to standard PyTorch iteration).
- **Preprocessing & feature policies:** Extend `ml/preprocessing/factory.py` behind `FoldPreprocessor` so every transformation remains strictly fold-local and memory-guarded.
- **Metrics, splits & post-CV diagnostics:** Add metrics in `ml/evaluation/metrics.py` and new splitters (e.g., grouped/temporal) in `ml/data/splits.py` alongside frozen dataclasses in `ml/contracts.py`. Validation-only diagnostics (such as P1 permutation importance) must consume outer-validation folds only, never holdout.
- **Database & worker workloads:** Add forward SQLite schema migrations via `SCHEMA_VERSION` in `apps/api/database/schema.py`, and dispatch new isolated child workloads in `apps/api/workers/execute.py`.
- **Frontend views & E2E tests:** Add feature modules under `apps/web/src/features/` using `React.lazy` for heavy chart/report views, and reuse `apps/web/tests/e2e/helpers.ts` for Playwright tests.

## Pull Request Guidelines

- Keep changes focused and minimal; prefer standard library and existing helpers over new dependencies or abstractions.
- Add or update behavioral tests for every bug fix or feature. Never weaken an existing test to make a change pass.
- Update relevant documentation (`README.md`, `docs/EXPERIMENT_PROTOCOL.md`, `docs/MODEL_CARDS.md`, `CHANGELOG.md`) when public behavior or contracts change.
- Follow conventional commit prefixes (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`).
- Fill out `.github/PULL_REQUEST_TEMPLATE.md` with exact commands run and raw pass/fail results.
