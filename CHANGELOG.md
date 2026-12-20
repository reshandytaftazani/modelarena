# Changelog

All notable changes to ModelArena are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Advanced experiment protocols (`P2.2`)**. The configuration API supports multiclass classification with macro F1 and log loss, group-disjoint folds and forward-only time splits. The protocols apply through nested tuning, early stopping, validation importance, finalization and portable model export. SQLite v9 preserves existing experiments.
- **Observed-metric educational explainer (`P2.1`):** Pure stdlib `ml/evaluation/explainer.py` generating deterministic rule-based commentary over persisted CV/profile/split summaries (ranking, Dummy baseline delta, inter-fold variance, leakage/imbalance/duplicate warnings, state-aware holdout status, and post-finalization holdout metrics read strictly from `metrics.metrics` with pre-finalization zero-disclosure), optional opt-in local-only Ollama adapter (`127.0.0.1`/`localhost`, non-cloud models only, daemon `GET /api/status` `cloud.disabled === true` verified before any `POST /api/generate`, zero cloud APIs, graceful offline/protocol fallback), backward-compatible `GET /api/v1/experiments/{experiment_id}/explanation`, and lazy-loaded UI panel (`ExperimentExplanationPanel`).

### Changed
- Random forests now build trees in parallel within the existing job process, using the frozen compute thread limit. BLAS and OpenMP stay at one thread during forest work. Predictions retain a fixed tree order for reproducible scores.
- **Performance optimizations (CPU/I/O/IPC/UI):**
  - Accelerated CSV parsing (`ml/data/csv_io.py`, `5.8x`), dataset validation/configuration (`ml/data/validation.py`), single-pass `FoldPreprocessor` fit/transform DataFrame reuse (`ml/preprocessing/factory.py`), and frozen-split `workflow.create_experiment` (`62x`) / `load_experiment` (`3.3x`).
  - Batched MLflow metric/param writes with `client.log_batch` + SQLite WAL mode (`ml/tracking/mlflow_store.py`, `~15x–19x` faster warm tracking) and silenced noisy agent-hint banners.
  - Accelerated PyTorch CPU MLP training (`~2.6x` faster per fold on California Housing via direct tensor batch slicing, single-pass `inference_mode` validation, fused Adam, `zero_grad(set_to_none=True)`, and small-matrix single-thread guard), made `import torch` lazy on classical/finalization paths, and enabled OpenMP `T` (BLAS `1`) for `hist_gradient_boosting`.
  - Replaced `sleep(0.1)` supervisor polling with `multiprocessing.connection.wait` (`<0.2 ms` wakeup) and shortened worker idle poll interval from `2s` to `0.2s`.
  - Split heavy frontend chart/icon bundles (`recharts`, `lucide-react`) via Vite `manualChunks`, lazy-loaded `CandidateInspection` and `FinalEvaluation`, and memoized API client/inspection renders (`701 kB` → `84.58 kB` initial JS chunk, `8.3x` smaller).
  - Reduced end-to-end demo runtime from `40.3s` → `28.5s` (Breast Cancer) and `204.2s` → `110.2s` (California Housing, `1.85x` faster) with identical verified metrics.
- **Test suite streamlining:** Consolidated redundant backend and Playwright tests (`774` → `711` full-suite pytest in `9m32s` vs `16m57s`, plus 5 new fast-path parity tests = `716` collected; `56` → `49` Playwright E2E in `3.2m` vs `4.4m`) with shared `apps/web/tests/e2e/helpers.ts` while preserving 100% P0.1–P0.13 coverage and zero skips.
- **Fast-path parity hardening:** Scoped `FoldPreprocessor` fit-frame reuse strictly to `fit_transform()` (no retained DataFrame on standalone `fit()`), aligned `workflow.create_experiment` fast-path `payload_sha256` with `register_experiment`, and matched `train_mlp` fast-path shuffling bit-for-bit to PyTorch's `DataLoader` sampler.

### Removed
- Stripped retired OS-level host-admission dead hooks from `apps/api/database/{schema,repository}.py`, `apps/api/services/retention.py`, and `apps/api/workers/{supervisor,execute}.py`.
- Removed unused frontend compatibility shims (`apps/web/lib/`).
- Removed 3 redundant ad-hoc review test files (`test_review_watchdog.py`, `test_d19a_independent_review.py`, `test_review_finalization_regressions.py`) after merging all unique safety checks into their canonical P0 test owners.

### Planned (Post-MVP P1/P2 Backlog)
- Nested `RandomizedSearchCV` (capped at 12 configurations per model, strictly fold-local).
- Validation-only permutation feature importance.
- Trusted local model export/import with schema metadata and versioning.
- UCI Bank Marketing mixed-type imbalanced integration example (excluding post-call `duration`).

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
