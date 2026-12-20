# Changelog

All notable changes to ModelArena are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-20

First public stable release (**v1.0.0**): extends the verified `v0.1.0` leakage-safe MVP with multiclass/grouped/temporal protocols, fold-local nested tuning, validation-only permutation importance, authenticated JSON model export/import, an observed-metric explainer, UCI Bank Marketing mixed-type demo, parallel RandomForest tree fitting, operational CI/launcher tooling, and clean console-script packaging.

### Added
- **Console script CLI & clean Python packaging (`V100-1`):**
  - Added stdlib-only `modelarena` console script (`apps/cli.py`, registered in `pyproject.toml`) with lightweight lazy dispatch to `run`, `server`, `worker`, `demo`, and `fetch-examples`, plus `--version` and `--help`.
  - Configured PEP 639 SPDX `license = "MIT"` / `license-files = ["LICENSE"]`, `setuptools.build_meta`, scoped `[tool.setuptools.packages.find]`, and `MANIFEST.in` so `uv build` produces warning-free wheel and sdist archives excluding local data, artifacts, SQLite databases, tests, and frontend `node_modules`.
  - Added CLI and packaging hygiene unit tests (`tests/unit/test_cli.py`).
- **Advanced experiment protocols (`P2.2`):**
  - Added `multiclass` classification (`macro_f1` and `log_loss`), `group_kfold` (group-disjoint splits), and `time_series_split` (strict forward-only temporal splits) with fail-closed validation and zero silent fallback to random splits.
  - Propagated protocol boundaries through nested tuning, PyTorch MLP early stopping, validation-only permutation importance, full-train refit, one-time holdout finalization, and portable model export.
  - Added backward-compatible SQLite v9 schema migration preserving legacy v1–v8 experiments, jobs, and scope locks.
- **Observed-metric educational explainer (`P2.1`):**
  - Added pure stdlib `ml/evaluation/explainer.py` generating deterministic rule-based commentary over persisted CV/profile/split summaries (ranking, Dummy baseline delta, inter-fold variance, leakage/imbalance/duplicate warnings, state-aware holdout status, and post-finalization holdout metrics read strictly from `metrics.metrics` with pre-finalization zero-disclosure).
  - Added optional opt-in local-only Ollama adapter (`127.0.0.1`/`localhost`, non-cloud models only, daemon `GET /api/status` `cloud.disabled === true` verified before any `POST /api/generate`, zero cloud APIs, graceful offline/protocol fallback), `GET /api/v1/experiments/{experiment_id}/explanation`, and lazy-loaded `ExperimentExplanationPanel`.
- **UCI Bank Marketing mixed-type imbalanced demo (`P1.4`):**
  - Added explicit opt-in `--accept-download` UCI Dataset 222 fetcher (`scripts/fetch_examples.py`), frozen mixed numeric/categorical config (`experiments/configs/bank_marketing.json`, 15 features, `excluded_columns: ["duration"]`, `primary_metric: "average_precision"`, `acknowledge_duplicates: true`), and `excluded_columns` contract verification in `scripts/demo.py`.
- **Trusted local model export & import (`P1.3`):**
  - Added authenticated JSON model package export (`GET /api/v1/experiments/{experiment_id}/model`, `X-ModelArena-SHA256`) and checksum-verified local import (`ml/training/model_export.py`) covering frozen `FeatureSchema`, `FoldPreprocessor` vocabularies/parameters, and safe model parameters without `pickle`/`joblib` deserialization.
- **Opt-in nested hyperparameter tuning (`P1.1`):**
  - Added strictly inner-fold `RandomizedSearchCV` (`<= 12` distinct configurations per family, closed typed parameter grids) recorded in manifests, MLflow, and candidate responses while preserving pre-P1.1 default fixed-baseline parity.
- **Validation-only permutation feature importance (`P1.2`):**
  - Added deterministic outer-validation permutation importance (`ml/evaluation/importance.py`) with zero holdout access, persisted in candidate diagnostics, displayed in lazy-loaded `CandidateInspection`, and embedded in offline ZIP reports.
- **Operational DX & CI tooling (`V01X-1`–`V01X-3`):**
  - Added GitHub Actions CI workflow (`.github/workflows/ci.yml`), optional 1-command local stack launcher (`scripts/run_local.py` with Windows-safe owned process-tree teardown), and scoped `ruff` + `mypy` static gates.

### Changed
- **RandomForest parallel tree fitting (`P1.5`):** RandomForest models build trees in parallel within the existing spawned job child using the frozen `compute_threads` budget while holding BLAS and OpenMP at `1` and preserving fixed tree-order scoring for reproducible metrics.
- **Performance optimizations (CPU/I/O/IPC/UI):**
  - Accelerated CSV parsing (`ml/data/csv_io.py`, `5.8x`), dataset validation/configuration (`ml/data/validation.py`), single-pass `FoldPreprocessor` fit/transform DataFrame reuse (`ml/preprocessing/factory.py`), and frozen-split `workflow.create_experiment` (`62x`) / `load_experiment` (`3.3x`).
  - Batched MLflow metric/param writes with `client.log_batch` + SQLite WAL mode (`ml/tracking/mlflow_store.py`, `~15x–19x` faster warm tracking) and silenced noisy agent-hint banners.
  - Accelerated PyTorch CPU MLP training (`~2.6x` faster per fold on California Housing via direct tensor batch slicing, single-pass `inference_mode` validation, fused Adam, `zero_grad(set_to_none=True)`, and small-matrix single-thread guard), made `import torch` lazy on classical/finalization paths, and enabled OpenMP `T` (BLAS `1`) for `hist_gradient_boosting`.
  - Replaced `sleep(0.1)` supervisor polling with `multiprocessing.connection.wait` (`<0.2 ms` wakeup) and shortened worker idle poll interval from `2s` to `0.2s`.
  - Split heavy frontend chart/icon bundles (`recharts`, `lucide-react`) via Vite `manualChunks`, lazy-loaded `CandidateInspection`, `FinalEvaluation`, and `ExperimentExplanationPanel`, and memoized API client/inspection renders (`701 kB` → `85.21 kB` initial JS chunk).
- **Fast-path parity hardening & test consolidation:** Scoped `FoldPreprocessor` fit-frame reuse strictly to `fit_transform()`, aligned `workflow.create_experiment` fast-path `payload_sha256` with `register_experiment`, matched `train_mlp` fast-path shuffling bit-for-bit to PyTorch's `DataLoader` sampler, and shared Playwright harness utilities (`apps/web/tests/e2e/helpers.ts`).
- **Release verification (`v1.0.0`):** Verified sequentially on Windows CPU with `912` backend `pytest` tests + `50` Playwright E2E tests (`962 passed, 0 failed, 0 skipped`), warning-free `uv build`, `ruff`, `mypy`, frontend production build, and all three end-to-end demos (`breast-cancer`, `california-housing`, `bank-marketing`).

### Removed
- Stripped retired OS-level host-admission dead hooks from `apps/api/database/{schema,repository}.py`, `apps/api/services/retention.py`, and `apps/api/workers/{supervisor,execute}.py`.
- Removed unused frontend compatibility shims (`apps/web/lib/`).
- Removed 3 redundant ad-hoc review test files (`test_review_watchdog.py`, `test_d19a_independent_review.py`, `test_review_finalization_regressions.py`) after merging all unique safety checks into their canonical P0 test owners.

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
