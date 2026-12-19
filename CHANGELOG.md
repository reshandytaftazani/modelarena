# Changelog

All notable changes to ModelArena are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned (Post-MVP P1/P2 Backlog)
- Nested `RandomizedSearchCV` (capped at 12 configurations per model, strictly fold-local).
- Validation-only permutation feature importance.
- Trusted local model export/import with schema metadata and versioning.
- UCI Bank Marketing mixed-type imbalanced integration example (excluding post-call `duration`).
- Optional rule-based or local-only observed-metric explanation (no paid APIs).

## [0.1.0] - 2026-12-19

First verified local release (**Gate G4 PASS**): a complete local-first, CPU-only,
leakage-safe tabular ML experimentation and evaluation platform.

### Added
- **Data Ingestion & Training-Only Profiling:** Bounded streaming CSV validation (`<= 20 MB`, `<= 50,000` rows), raw/canonical SHA-256 fingerprints, explicit target/positive-label/feature selection, duplicate-row risk acknowledgement, and training-only profiling with heuristic leakage and class-imbalance warnings.
- **Leakage-Safe Splitting & Preprocessing:** Default 80/20 locked holdout split (stratified for binary classification), 5-fold CV with validated 4/3/2 fallback, immutable checksummed split manifests, and fold-local `FoldPreprocessor` (numeric median imputation + scaling, categorical missing-value imputation + one-hot encoding with unknown handling, 512 MiB dense matrix guard).
- **Comparable Classical & Neural Models (CPU-Only):**
  - Binary classification: `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, and PyTorch CPU MLP (`64/32/ReLU`, Adam `1e-3`, batch `32`, `BCEWithLogitsLoss`, patience `10`, max `100` epochs).
  - Regression: `DummyRegressor`, `Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, and PyTorch CPU MLP (`MSELoss`).
  - Strict inner-fold early stopping for MLP with per-fold training/validation loss curves and deterministic fold seeds.
- **CV Leaderboard, One-Time Holdout Gate & Offline Reports:** CV-only leaderboard ranked by preselected primary metric (`F1`/`average_precision` or `RMSE`/`MAE`) with baseline delta, fold mean/std, durations, and explicit null reasons; full-train refit (`ceil(median(best_epoch))` for MLP); durable one-time holdout evaluation lock with audit trail; standalone offline HTML/JSON/SVG ZIP report generator (zero external network assets or scripts); confirmed cross-store dataset deletion with minimal keyed scope-lock tombstone.
- **Durable Local Execution & Tracking:** Loopback-only FastAPI v1 server with per-session header token, separate Windows-safe spawned worker process (`apps.api.workers.runner`), single active training job, heartbeat/RSS/timeout monitoring, cooperative/forced cancellation, restart reconciliation, and local SQLite + MLflow tracking.
- **React Dashboard:** Full local UI (`upload → configure → train → monitor → compare → inspect → finalize → report`) built with React 18, TypeScript, Vite, Tailwind CSS, shadcn/ui primitives, and Recharts.
- **Reproducible Offline Demos & Light G3 Benchmark:** Explicit opt-in dataset fetcher (`scripts/fetch_examples.py`), frozen configs (`experiments/configs/`), end-to-end demo runner (`scripts/demo.py`), and Light G3 CPU benchmark collector (`scripts/benchmark.py`) using local SQLite/file locking.
- **Verification & Documentation:** 774 backend `pytest` tests (unit, integration, and `tests/e2e/test_local_flow.py`), 56 Playwright browser E2E tests, verified `breast-cancer` and `california-housing` demos, 27-trial CPU benchmark evidence, 5-minute 3-terminal live check, and complete protocol/model-card/validation documentation.
