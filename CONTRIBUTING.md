# Contributing to ModelArena

Thank you for your interest in contributing to ModelArena. This project prioritizes scientific honesty, leakage prevention, reproducibility, and lean local-first engineering over feature volume.

## Core Invariants (Non-Negotiable)

Before proposing or implementing any change, verify that it preserves these guarantees:

1. **Zero holdout or outer-fold leakage:** Profiling, preprocessing, nested hyperparameter tuning, validation-only permutation importance, and MLP early stopping must fit exclusively on the appropriate training partition. Holdout data must never influence model selection and must remain gated by the one-time evaluation lock.
2. **Deterministic, audited experiments:** Preserve explicit seeds (`split_seed` vs `model_seed`), persisted split/fold identities, checksummed manifests, fast-path parity tests, and explicit null metric reasons (never silently substitute `0`).
3. **Local CPU-only execution:** No paid AI/cloud dependencies, no GPU requirement, no Redis/Celery/Kubernetes, single active training job by default, and bounded CPU threads and RAM.
4. **Safe artifacts and clean Git hygiene:** Never deserialize untrusted `pickle`/`joblib` model files. Never commit user datasets, SQLite databases, MLflow runs, reports, `dist/` archives, or secrets.

## Local Development Setup

Prerequisites: Python 3.12 ([`uv`](https://docs.astral.sh/uv/)) and Node.js 22/24 (`npm`).

```powershell
# Install locked Python packages (including the `modelarena` console script) and frontend deps
uv sync --locked
npm --prefix apps/web ci

# Install Chromium once if you plan to run Playwright E2E tests
npx --prefix apps/web playwright install chromium
```

## Running Verification Gates

Run heavy suites **sequentially** (one at a time) to respect the 4 GiB system RAM headroom:

```powershell
# Fast lockfile, lint, static type, and CLI checks
uv lock --check
uv run --locked --no-sync ruff check .
uv run --locked --no-sync mypy
uv run --locked --no-sync pytest tests/unit/test_cli.py -q

# Package build hygiene check (wheel + sdist)
uv build

# Full backend test suite (unit + integration + backend E2E)
uv run --locked --no-sync pytest -q

# Frontend type-check and production build
npm --prefix apps/web run build

# Frontend Playwright E2E suite
npm --prefix apps/web run test:e2e

# Whitespace and conflict-marker hygiene
git diff --check
```

## Architecture Extension Points

The codebase keeps pure ML (`ml/`), API/SQLite orchestration (`apps/api/`), CLI/scripts (`apps/cli.py`, `scripts/`), and React UI (`apps/web/`) strictly separated:

- **Model families & nested tuning:** Register families and closed typed parameter grids in `ml/models/classical.py` or `ml/models/mlp.py`; custom PyTorch `DataLoader`/`nn.Module`/`loss_fn` inputs work out of the box in `ml/training/mlp_loop.py` while preserving fast-path shuffle parity.
- **Preprocessing & feature policies:** Extend `ml/preprocessing/factory.py` behind `FoldPreprocessor` so every transformation stays strictly fold-local and memory-guarded.
- **Metrics, split protocols & diagnostics:** Add metrics in `ml/evaluation/metrics.py`, splitters in `ml/data/splits.py`, validation-only importance in `ml/evaluation/importance.py`, and observed-metric rules in `ml/evaluation/explainer.py` alongside frozen dataclasses in `ml/contracts.py`.
- **Portable model export/import:** Extend `ml/training/model_export.py` using explicit numeric JSON schemas only — never `pickle` or arbitrary code execution.
- **Database & worker workloads:** Add forward SQLite schema migrations via `SCHEMA_VERSION` in `apps/api/database/schema.py` (currently v9, tested from v1..latest), and dispatch isolated child workloads in `apps/api/workers/execute.py`.
- **Frontend views & E2E tests:** Add feature modules under `apps/web/src/features/` using `React.lazy` for heavy chart/report views, and reuse `apps/web/tests/e2e/helpers.ts` for Playwright tests.

## Pull Request Guidelines

- Keep changes focused and minimal; prefer standard library and existing helpers over new dependencies or abstractions.
- Add or update behavioral tests (RED/GREEN) for every bug fix or feature. Never weaken an existing test to make a change pass.
- Update relevant documentation (`README.md`, `docs/GETTING_STARTED.md`, `docs/CLI_AND_API_REFERENCE.md`, `docs/EXPERIMENT_PROTOCOL.md`, `docs/MODEL_CARDS.md`, `CHANGELOG.md`) when public behavior or contracts change.
- Follow conventional commit prefixes (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`).
- Fill out `.github/PULL_REQUEST_TEMPLATE.md` with exact commands run and raw pass/fail results.
