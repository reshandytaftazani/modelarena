# ModelArena Implementation Plan

> **CURRENT STATUS — 2026-12-30 (`v1.0.0` RELEASE READY — `V100-1` COMPLETE & VERIFIED)**
> - [x] **DOCS-1** (2026-12-30) Simplify documentation navigation, provide a tracked architecture reference for fresh clones, and review the files published on GitHub.
> - **`V100-1` verified on `main` at `7c29c06` plus local changes (2026-12-20):** Added stdlib-only `modelarena` console script (`apps/cli.py` registered in `pyproject.toml` dispatching lazily to `run`, `server`, `worker`, `demo`, and `fetch-examples`) with behavioral & packaging unit tests (`tests/unit/test_cli.py`, `11 passed`), bumped package metadata to `1.0.0` (PEP 639 SPDX `license = "MIT"`, `setuptools.build_meta`, `MANIFEST.in`, synced `uv.lock` without touching third-party versions, aligned `apps/web/package.json` & `package-lock.json`), finalized `CHANGELOG.md` and `README.md`, and completed the full sequential `v1.0.0` release verification gate: `uv lock --check`, warning-free `uv build` (clean wheel & sdist with zero data/artifacts/DB/`node_modules`/tests), `ruff check .`, `mypy` (`10` files), full backend `pytest -q` (**912 passed, 0 failed, 0 skipped** in `925.72s`), `npm --prefix apps/web run build` (`7.74s`, `85.21 kB` initial JS), full Playwright E2E (**50 passed, 0 failed, 0 skipped** in `3.2m`), all 3 real demos via `modelarena demo` (`breast-cancer` `35.514s`, `california-housing` `101.937s`, `bank-marketing` `136.615s`), `git diff --check`, and Git hygiene verification. See [validation evidence](VALIDATION.md#v100-1).
> - **P2.2 verified on `main` at `5c3e196` plus local changes (2026-12-20).** The API accepts `multiclass` with macro F1 or log loss, `group_kfold` and `time_series_split`. The chosen boundaries apply through nested tuning, MLP stopping, validation importance, refit and one-time evaluation. SQLite v9 preserves legacy splits. Sequential verification covered the nine requested files (243 passed) and related regression checks (260 passed), with zero failures or skips. Default binary/regression configuration, split manifest and payload digests matched `5c3e196` on both parity fixtures. See [validation evidence](VALIDATION.md#p22).
> - **P2.1 verified on `main` @ `47a35b3` + local changes after second independent review fixes (2026-12-20):** Pure stdlib `ml/evaluation/explainer.py` produces deterministic rule-based commentary over persisted CV/profile/split summaries (CV ranking, Dummy baseline delta, fold variance, leakage/imbalance/duplicate warnings, state-aware holdout status, and post-finalization holdout evaluation sourced strictly from `metrics.metrics` — never frozen CV `primary_score` — with direction-first shift logic and strict pre-finalization zero-disclosure guard). Optional local-only Ollama adapter requires strict loopback HTTP, non-cloud local model names, daemon-side `GET /api/status` verification (`cloud.disabled === true`) BEFORE any `POST /api/generate`, proxy/redirect blocking, remote-metadata rejection, and HTTP protocol/timeout/size fallbacks (zero cloud APIs, zero default network calls). Service `apps/api/services/explanation.py` reuses validated `get_leaderboard()`, projects only needed split fields via SQLite `json_extract`, and strips residuals/unused finalization fields before calling the explainer; `ExperimentExplanationPanel.tsx` (`4.83 kB` lazy chunk) binds opt-in and response validation to `(experimentId, jobId)` and clears on error/409. Sequential verification: `test_explainer.py` + `test_api.py` + `test_leaderboard.py` (**64 passed, 0 failed, 0 skipped**), `npm --prefix apps/web run build` (`5.57s`), full Playwright `comparison.spec.ts` (**13 passed, 0 failed, 0 skipped**, including all 10 mocked + 3 real-worker tests), `ruff`, `mypy` (9 project + 2 P2.1 files), `uv lock --check`, and `git diff --check`.
> - **P1.5 lever A verified on `main` @ `5cf0a40` plus local changes.** Forests build trees with `n_jobs=compute_threads`, BLAS=1 and OpenMP=1. Ordered scoring preserves exact results. Lever B skipped, one fresh child per job. Three valid paired training-only comparisons per dataset reduced median CV wall time from 103.686 to 87.069 s for California Housing and 130.950 to 116.438 s for Bank Marketing. Full demos and ZIP verification passed. Backend 831 passed, frontend build passed, Playwright 49 passed. See `docs/VALIDATION.md` for measurements and the worker stderr observation.
> - **P1.4 verified on `main` @ `b3f966e` + local changes (2026-12-20):** Added opt-in offline UCI Bank Marketing (`bank-marketing`) fetcher (`scripts/fetch_examples.py`, bounded HTTPS download of UCI Dataset 222 `bank+marketing.zip#bank.zip/bank-full.csv`, deterministic semicolon-to-comma UTF-8 export with SHA-256 manifest, `--accept-download` required), frozen mixed-type config (`experiments/configs/bank_marketing.json`: 15 mixed numeric/categorical features, explicit `excluded_columns: ["duration"]`, `primary_metric: "average_precision"`, `acknowledge_duplicates: true`, closed 5-family suite without unapproved model-family changes), and `excluded_columns` contract verification in `scripts/demo.py`. End-to-end `scripts/demo.py --dataset bank-marketing` completed in `146.701s` (`45,211` rows, `36,168` train / `9,043` holdout, `duration` excluded): CV winner `random_forest` (`0.4441 ± 0.0109` vs Dummy `0.1170 ± 0.0001`, `+0.3271` delta), holdout `average_precision = 0.4537` / `roc_auc = 0.8041`, all 5 MLP fold curves, MLflow + manifest checksums, and verified offline ZIP report. Sequential verification: `test_demo_scripts.py` + fast-path parity (`80 passed`), `test_api.py` (`19 passed`), `ruff`, `mypy` (9 core files), `git diff --check` (`99 passed, 0 failed, 0 skipped`).
> - **P1.3 verified on `main` @ `bcffc29` plus local changes after the second review.** Authenticated JSON export and checksum-verified import passed all 10 family/task round trips and large-target Ridge parity with numeric, constant-category and two-category inputs (`rtol=0, atol=1e-6`). Publication and recovery verify declared artifacts and support legacy bundles. If validation rejects a staged model, `run_once()` fails the job, marks the finalization `locked_failed` and releases the lease without another holdout read. Sequential runs covered export/import (27), parity/API/reports (104), refit/finalization/leakage (97) and worker lifecycle/spawn (36) with **264 passed, 0 failed, 0 skipped**.
> - **Verified Baseline (`main` @ `29eaa39` + Stage 2 `P1.1`):** All P0 requirements (P0.1–P0.13), Stage 1 operational polish (`V01X-1`–`V01X-3`), Stage 2 `P1.2` (Validation-Only Permutation Feature Importance), and Stage 2 `P1.1` (Opt-in Nested `RandomizedSearchCV` `<= 12` distinct configurations per family across all outer folds and final refit with closed typed parameter grids respecting Section 10 ceilings, pre-P1.1 SQLite hash parity, per-fold tuning split seeds in the manifest and MLflow, reproducible ranking after publication, owner-approved optional tuning fields and legacy HTTP hash parity, and leakage-free tuned refit) are complete and verified on Windows CPU (`ruff check .`, `mypy` [9 core files], `20 passed` in `test_nested_tuning.py` including spawned `WorkerSupervisor` CV/finalization E2E [`0` skips], `7 passed` in `test_classical_suite.py` [`0` skips], `132 passed` in owning unit + fast-path parity suites [`0` skips], `112 passed` in owning integration + leakage/reproducibility suites [`0` skips], and `59 passed` in `test_finalization.py` [`0` skips]).
> - **Decision (2026-12-19): Light G3 adopted; OS-level Host Admission retired.** Uncommitted G3-2 OS-admission work was archived on local branch `archive/g3-admission` (`302593c`), and retired admission hooks/shims were removed from `main`.
> - **Completed & accepted:** Days 1–28 (`G1`, `G2`, Light `G3`, `D26`, `D27`, `D28` / **G4 PASS**) + Post-G4 performance optimization, redundant-test consolidation, and fast-path parity hardening (`3422330`) + Stage 1 `v0.1.x` (`V01X-1`, `V01X-2`, `V01X-3`) + Stage 2 `P1.2`, `P1.1`, `P1.3`, `P1.4`, `P1.5` lever A + Stage 3 `P2.1`, `P2.2`, `V100-1` (**v1.0.0 release-ready**).
> - **Resource defaults:** `T=4` compute threads and `4 GiB` child RSS soft cap remain conservatively labelled **provisional** per `scripts/benchmark_policy.py` (27-trial `L-G3b` peak RSS `396.65 MiB`, min avail RAM `7.70 GiB`, max API p95 `51.79 ms`; `D28a` 5-min live check API p95 `16.92 ms`, UI p95 `3.93 ms`, min avail RAM `7.73 GiB`, peak worker tree RSS `785.55 MiB`).
> - **Next up:** All planned post-G4 tasks (`v0.1.x` → `v0.2.0` → `v1.0.0`) are complete and verified. Awaiting owner approval to commit, tag `v1.0.0`, and publish.

*(Full historical plan and legacy Day 1–25 prompts are preserved in Git history, local branch `archive/g3-admission`, and local gitignored `docs/archive/`.)*

## Goal & Architecture Summary

- **Goal:** Deliver an educational, local Windows/CPU tool for leakage-safe binary classification and regression experiments, CV comparison, one-time holdout evaluation, and downloadable offline reports.
- **Stack:** React, TypeScript, Vite, Tailwind, shadcn/ui, Recharts; FastAPI/Pydantic; pandas/NumPy/scikit-learn/PyTorch CPU; local MLflow + SQLite; pytest/httpx/Playwright; locked `uv` and `npm`.
- **Reference hardware:** AMD Ryzen 5 5500U (6 physical / 12 logical cores), 15.33 GiB RAM, Windows 11 Home Single Language build 22621, CPU-only.
- **Core constraints:** Default 80/20 locked holdout, 5-fold CV (or validated 4/3/2 fallback), zero holdout/outer-fold leakage in preprocessing/tuning/MLP early stopping, single active training job, no paid AI/cloud services, no untrusted model deserialization, user data/artifacts excluded from Git.

## Completed Delivery Summary (Days 1–25)

| Scope | Status | Summary |
|---|---|---|
| Days 1–7 (**G1**) | **Done & passed** | Locked Windows CPU env, bounded CSV loader, task validation, training-only profiling, immutable splits/folds, fold-local preprocessing & memory guards, exact metrics, Dummy CV, SQLite durable queue. |
| Days 8–14 (**G2**) | **Done & passed** | Spawned Windows worker supervisor, RSS/time monitoring, native-fit cancellation & restart reconciliation, 4 classical families × 2 tasks, comparable CV & diagnostics, local MLflow & atomic publication, FastAPI v1 workflow, durable holdout reservation gate. |
| Days 15–20 | **Done & accepted** | PyTorch CPU MLP (64/32/ReLU, Adam 1e-3, batch 32, patience 10, max 100), strict inner-fold early stopping, per-fold loss curves, hard fold watchdog, full-train refit with frozen median epoch budget, one-time holdout execution & crash recovery, offline ZIP report generator, deterministic replay (`max dev 0.0`) & 3-seed study. |
| `D21-W` | **Done & accepted** | Application worker (`apps/api/workers/runner.py`) decoupled from OS-level admission (`059f18d`). |
| Days 22–24 | **Done & accepted** | Locked React/TS/Vite/Tailwind/Recharts frontend: upload/config/training profile (`upload.spec.ts`), experiment enqueue & job monitoring (`jobs.spec.ts`, `monitor.spec.ts`), CV leaderboard & per-fold loss/diagnostic charts (`comparison.spec.ts`). |
| Day 25 (`D25a-prep`, `D25a`, `D25b`) | **Done & accepted** | Candidate digest & bounded regression residual sample, final evaluation & offline ZIP report UI (`finalization.spec.ts`), confirmed cross-store deletion with minimal keyed scope-lock tombstone (`test_retention.py`, `151c823`). |

---

## Remaining Ordered Tasks (Straight Path to G4)

Work strictly in order, one task at a time.

### Task 1 — Light G3: CPU Thread & Memory Benchmark (`L-G3`)

**Dependencies:** Clean test suite + owner-prepared offline California Housing cache (`scripts/fetch_examples.py` from `D26a`, or pre-cached sklearn dataset).
**Files:** `scripts/benchmark.py`, `scripts/benchmark_policy.py`, `apps/api/settings.py` (only if measured settings change), `tests/unit/test_benchmark.py`, `tests/unit/test_benchmark_policy.py`, `docs/VALIDATION.md`.

- [x] **L-G3a (1–1.5 h):** Verify `scripts/benchmark.py` work-equivalence instrumentation (actual `optimizer.step()` count, real loopback `ApiProbeServer` latency, 30s settling, zero holdout access) and allow `--authorized-full-batch` to execute cleanly under local SQLite/file locking (replacing the old permanent `FullCollectorGuardError` block once verified, while keeping `authorized=False` rejected).
  - Acceptance: `uv run --locked --no-sync pytest tests/unit/test_benchmark.py tests/unit/test_benchmark_policy.py -q` passes with zero skips; mutation tests fail the work-equivalence audit.
- [x] **L-G3b (1 h focused + unattended runtime):** Run serial CPU comparison across `T=2, 4, 6` (3 repetitions × 3 workloads = 27 measured trials, rotated order, AC power, low background load) using offline Breast Cancer + cached California Housing, plus 5-minute desktop responsiveness check. Apply policy selection rules in `scripts/benchmark_policy.py` (lower-T tie/5%/10%/15% gain rules, memory margin formula). Record actual medians, IQR, peak RSS, min available RAM, API p95 latency, and decision (`selected` or `provisional T=4 / 4 GiB`) in `docs/VALIDATION.md`.
  - Command: `uv run --locked python -m scripts.benchmark --stage full --threads 2 4 6 --repetitions 3 --authorized-full-batch`
  - Note: If owner prefers to finish Days 26–28 first using labelled provisional `T=4 / 4 GiB`, `D26a/D26b` may proceed immediately and `L-G3b` can run right before `D28b`.

### Task 2 — Day 26: Named Demos, Local E2E Flow & Verified README (`D26`)

**Dependencies:** D25 accepted (done); for real California Housing demo, explicit one-time fetch via `scripts/fetch_examples.py`.
**Files:** `scripts/fetch_examples.py`, `scripts/demo.py`, `experiments/configs/breast_cancer.json`, `experiments/configs/california_housing.json`, `tests/e2e/test_local_flow.py`, `README.md`, `docs/VALIDATION.md`.

- [x] **D26a (1.5 h + demo runtime):** Implement explicit opt-in offline dataset preparation (`uv run --locked python -m scripts.fetch_examples --dataset california-housing --accept-download`, never called during training) and reproducible demo runner (`scripts/demo.py`) with frozen configs in `experiments/configs/`. Run both named full-suite demos (`breast-cancer` and `california-housing`) at the measured (or labelled provisional `T=4 / 4 GiB`) settings: 5-fold CV across all 5 required families, Dummy baseline beaten on primary CV metric, MLP curves, MLflow + manifest checksums, full-train refit, one-time holdout evaluation, and offline ZIP report. Never tune on holdout or reevaluate a consumed scope.
  - Commands:
    - `uv run --locked python -m scripts.fetch_examples --dataset california-housing --accept-download`
    - `uv run --locked python -m scripts.demo --dataset breast-cancer`
    - `uv run --locked python -m scripts.demo --dataset california-housing`
- [x] **D26b (1 h):** Implement `tests/e2e/test_local_flow.py` exercising the full backend workflow (`upload → configure → train → monitor → compare → inspect → freeze → final evaluate → report`) for both binary classification and regression fixtures. Update `README.md` with only commands verified on Windows, offline cache instructions, accurate current status, known limits, and educational protocol.
  - Acceptance: `uv run --locked --no-sync pytest tests/e2e/test_local_flow.py -q` passes cleanly with zero skips; every README command verified on Windows.

### Task 3 — Day 27: Full Regression Gate & P0 Fixes (`D27`)

**Dependencies:** D26 complete.
**Files:** Only failing P0 owners + `docs/VALIDATION.md`.

- [x] **D27a (1.5 h reserve):** Fix any discovered P0 defect (leakage, worker, finalization, tracking, deletion, UI, or demo) with a regression test. If none fail, verify split/fold manifests, finalization audit records, and Windows native-fit cancellation/restart.
- [x] **D27b (1 h reserve):** Execute the full regression gate sequentially (one suite at a time) and record raw counts, durations, environment, and `skips = 0` for critical tests in `docs/VALIDATION.md`:
  - `uv run --locked --no-sync pytest`
  - `npm --prefix apps/web run build`
  - `npm --prefix apps/web run test:e2e`

### Task 4 — Day 28: Final Release Verification & G4 Decision (`D28`)

**Dependencies:** D27 complete.
**Files:** `README.md`, `docs/VALIDATION.md`, `docs/EXPERIMENT_PROTOCOL.md`, `docs/MODEL_CARDS.md`.

- [x] **D28a (1.5 h):** Verify clean Windows three-terminal start/stop (API + worker + Vite UI), offline cached examples, offline ZIP report inspection, clean Git hygiene (no user data/artifacts/secrets), and 5-minute dashboard responsiveness/headroom check while running a training-only job (never reevaluating a consumed holdout).
- [x] **D28b (1 h):** Complete the 13-item P0 traceability & Definition of Done audit table in `docs/VALIDATION.md`, record actual tolerances/performance/limitations, and update `README.md` to reflect verified release status. Declare **G4 PASS** only when all 13 P0 requirements and Definition of Done evidence are recorded.

---

## Mandatory P0 Traceability (G4 Checklist)

| P0 Feature | Primary Evidence | Current State |
|---|---|---|
| P0.1 Upload / validation / hash / selection | `test_csv_io.py`, `test_validation.py`, `test_api.py`, `upload.spec.ts` | Verified |
| P0.2 Training-only profiling | `test_profile.py`, `upload.spec.ts` | Verified |
| P0.3 Holdout split & isolation | `test_splits.py`, `test_holdout_gate.py`, `test_finalization.py` | Verified |
| P0.4 Fold-local preprocessing & guards | `test_preprocessing.py`, `test_resource_estimates.py`, `test_mlp_leakage.py` | Verified |
| P0.5 Classical model families (4 × 2 tasks) | `test_classical_models.py`, `test_classical_suite.py` + `D26a` demos | Verified |
| P0.6 CPU PyTorch MLP & curves | `test_mlp.py`, `test_mlp_leakage.py`, `test_mlp_cv.py`, `comparison.spec.ts` + `D26a` demos | Verified |
| P0.7 Evaluation metrics, null reasons & timing | `test_metrics.py`, `test_cv_protocol.py`, `comparison.spec.ts` | Verified |
| P0.8 Local MLflow & immutable manifests | `test_tracking.py`, `test_reproducibility.py` + `D26a` demos | Verified |
| P0.9 CV-only leaderboard | `test_leaderboard.py`, `comparison.spec.ts` | Verified |
| P0.10 Separate durable Windows worker | `test_job_repository.py`, `test_worker_spawn.py`, `test_worker_lifecycle.py`, `test_local_runtime.py`, `jobs.spec.ts`, `monitor.spec.ts` | Verified |
| P0.11 Final refit, one-time holdout & audit | `test_refit.py`, `test_finalization.py`, `test_retention.py`, `finalization.spec.ts` + `D26a` demos | Verified |
| P0.12 Full local dashboard & offline report | `test_reports.py`, all 5 Playwright specs + `tests/e2e/test_local_flow.py` | Verified |
| P0.13 Critical tests, demos & docs | Full sequential `pytest` (`711 passed`, `0` skips) + Playwright (`49 passed`, `0` skips) + `D26–D28` | Verified (**G4 PASS**) |

## Key Decision Log

| Date | Decision | Effect |
|---|---|---|
| 2026-10-22 | Core ML & architecture decisions (D01–D12) | 80/20 locked holdout, training-only profiles, 5..2 feasible folds, fold-local preprocessing/MLP early stopping, `ceil(median(best_epoch))` final refit, one-time holdout gate, local SQLite + local MLflow, offline HTML/JSON ZIP report, Ryzen 5 5500U / 15.33 GiB reference hardware, provisional `T=4` / `4 GiB`. |
| 2026-11-08 | `D21-W` application worker decoupling | Application worker (`apps/api/workers/runner.py`) runs directly on Windows via local SQLite lease without OS-level host admission (`059f18d`). |
| 2026-11-10 | `D25a-prep` contract | `candidate_digest` added to `GET /candidates/{id}`; bounded deterministic regression final residual sample (max 2,000 pairs) persisted in `results.json` and offline report. |
| 2026-12-19 | **Light G3 adopted; OS-level Host Admission retired** | Owner stopped the Windows HKLM/ProgramData/DACL/boot-ceremony admission path (archived on branch `archive/g3-admission` at `302593c`, legacy tests moved to `tests/legacy_admission/`, legacy Day-21 docs moved to `docs/archive/`). `scripts/benchmark.py` and `JobRepository` collector locks use local SQLite + file locking. Single-command `pytest` restored. Straight execution path: `L-G3` → `D26` → `D27` → `D28 (G4)`. |
| 2026-12-19 | **Post-G4 performance optimization, test consolidation & parity hardening (`3422330`)** | Removed retired OS-admission hooks and dead `apps/web/lib/` shims; optimized CSV/validation/`FoldPreprocessor`/`workflow`/batched MLflow WAL/PyTorch CPU MLP/supervisor IPC/Vite chunks (`1.85x` faster California Housing demo, `8.3x` smaller initial JS bundle, `-44%` pytest runtime); added 5 permanent fast-path parity tests (`test_preprocessing.py`, `test_mlp.py`, `test_csv_io.py`, `test_api.py`). |
| 2026-12-20 | **Post-G4 Professionalization Plan locked (`v0.1.x` → `v0.2.0` → `v1.0.0`)** | Ordered post-G4 execution plan and anti-hallucination context-steering guardrails persisted in `docs/IMPLEMENTATION_PLAN.md` so any future session or agent continues from the exact verified baseline without scope drift. |
| 2026-12-20 | **P1.1 owner approval for additive candidate fields** | Only tuned candidates may include optional `tuning` in `run_config` and individual folds of `GET /api/v1/candidates/{id}`. Untuned responses retain the pre-P1.1 shape and configuration hash. |
| 2026-12-20 | **P1.5 owner approval, lever A only** | RandomForestClassifier and RandomForestRegressor use the frozen `compute_threads` as `n_jobs` with in-process threads and BLAS/OpenMP both at 1. Keep serial folds, search and preprocessing, provisional T=4 / 4 GiB, and one disposable spawned child per job. Lever B (warm worker) skipped. |

---

## Post-G4 Context Steering & Anti-Hallucination Guardrails

Read this section first in every new session or agent handoff before proposing or editing code.

### 1. Verified Baseline Reality (Do NOT Hallucinate Missing Work)
- **Already complete at `3422330`:** All 13 P0 requirements, 5 model families × 2 tasks, one-time holdout lock, offline HTML/JSON/SVG ZIP reports, confirmed cross-store deletion with minimal keyed scope-lock tombstone, Light G3 benchmark, both real demos (`breast-cancer`, `california-housing`), batched MLflow WAL tracking, PyTorch CPU MLP fast-path + exact `DataLoader` shuffle parity, `workflow.create_experiment` fast-path + `payload_sha256` parity, Vite `manualChunks` + `React.lazy`, and shared Playwright harness (`apps/web/tests/e2e/helpers.ts`).
- **Do NOT re-audit or rebuild completed P0 tasks (`L-G3`, `D26`, `D27`, `D28`)** unless a fresh test run reveals a concrete regression.

### 2. Hard Architectural Prohibitions (Never Violate Silently)
- **Never reintroduce OS-level Host Admission** (`admission*.py`, HKLM/ProgramData/DACL/boot ceremony). ModelArena uses **Light G3** (local SQLite lease + file locking).
- **Never weaken leakage isolation:** profiling, preprocessing (`FoldPreprocessor`), hyperparameter tuning (`P1.1`), permutation importance (`P1.2`), and MLP early stopping must NEVER access holdout rows or outer-validation labels during fitting.
- **Never break fast-path parity:** any change to `ml/training/mlp_loop.py`, `apps/api/services/workflow.py`, `ml/data/csv_io.py`, or `ml/preprocessing/factory.py` must keep the fast-path parity tests passing with zero divergence (`test_mlp.py`, `test_api.py`, `test_csv_io.py`, `test_preprocessing.py`).
- **Never add forbidden dependencies or unsafe patterns:** no paid AI/cloud SDKs, no Redis/Celery/Docker requirements, no GPU requirement, no untrusted `pickle`/`joblib` loading of user-supplied files, no user data/SQLite/artifacts committed to Git.
- **Never change locked contracts without explicit owner sign-off in the Decision Log:** specifically `RandomForest n_jobs=compute_threads` (`P1.5`), `T=4 / 4 GiB` provisional policy, and existing `/api/v1` response schemas.

### 3. Session Handoff Protocol (Mandatory for Any Agent)
1. Run `git branch --show-current`, `git log -1 --oneline`, and `git status --short`.
2. Pick **exactly ONE** unchecked task ID below that the owner requested (never batch multiple stages unasked).
3. State **Task ID**, **Target files**, and **Acceptance test** before editing.
4. Implement the smallest clean change (RED/GREEN behavioral tests).
5. Run heavy test suites **sequentially** (never in parallel, respecting the 4 GiB free-RAM reserve) and report raw results honestly.
6. Check off `[x]` on the completed task, update `CURRENT STATUS` at the top of this file, and append a dated entry in `docs/VALIDATION.md`.

### 4. Code Quality & Independent Review Bar
Every fresh-session review (mandatory for `P1.x`/`P2.x` tasks) audits both **correctness** and **code quality** with severity labels (`Blocker` / `Should Fix` / `Nit`):
- **Safety & contracts:** zero holdout/outer-fold leakage, fast-path parity preserved, safe errors (no raw paths/user data), no unsafe deserialization or forbidden deps.
- **Clarity & modularity:** cohesive small functions, clear names and type annotations, no dead code or copy-pasted logic across fast/slow paths.
- **Minimalism & maintainability:** smallest clean diff matching existing module boundaries (`ml/` independent of FastAPI/React), no speculative abstractions or out-of-scope churn.
- **Test quality:** behavioral assertions covering real edge/failure cases (not brittle mocks or tautologies), zero skips, deterministic seeds.

---

## Post-G4 Ordered Execution Plan (`v0.1.x` → `v0.2.0` → `v1.0.0`)

Execute strictly **one task ID at a time** on owner request, in priority order unless the owner explicitly selects a different ID.

### Stage 1 — `v0.1.x`: Operational Polish & Developer Experience

- [x] **V01X-1 — GitHub Actions CI workflow (Fast & Locked):**
  - **Goal:** Prevent accidental regressions on every push/PR automatically.
  - **Target files:** `.github/workflows/ci.yml`, `README.md` (optional CI badge only after first green run).
  - **Requirements:** Runs on push/PR to `main`; uses locked `uv sync --locked` & `npm --prefix apps/web ci`; executes `uv lock --check`, fast backend unit suite (`uv run --locked --no-sync pytest tests/unit -q`), `npm --prefix apps/web run build`, and `git diff --check`. CPU-only; no heavy E2E/demo timeouts inside fast CI.
  - **Acceptance:** Workflow YAML valid, all CI commands verified locally with exit code `0`.

- [x] **V01X-2 — Optional 1-Command Local Launcher (`scripts/run_local.py`):**
  - **Goal:** Eliminate 3-terminal onboarding friction for local users while keeping the 3-process architecture intact.
  - **Target files:** `scripts/run_local.py`, `tests/unit/test_run_local.py`, `README.md`.
  - **Requirements:** Launches loopback API (`127.0.0.1`), local worker (`apps.api.workers.runner`), and Vite UI (`127.0.0.1`) as separate child processes; prints the session token clearly; cleanly terminates the entire owned process tree on `Ctrl+C` or child crash (Windows-safe, zero orphan processes); manual 3-terminal commands remain fully supported.
  - **Acceptance:** `uv run --locked --no-sync pytest tests/unit/test_run_local.py -q` passes + live local startup/Ctrl+C teardown verified cleanly.

- [x] **V01X-3 — Automated Lint & Static Type Gate:**
  - **Goal:** Keep code style and type contracts consistent across contributors and agents without noisy mass rewrites.
  - **Target files:** `pyproject.toml`, `.github/workflows/ci.yml` (plus minimal targeted fixes if needed).
  - **Requirements:** Configure scoped `ruff` checks (bugs/unused imports/syntax hygiene) and optional static type checking (`pyright`/`mypy` on core contracts) aligned with existing code style; zero formatting churn across unrelated files.
  - **Acceptance:** Configured lint/type commands pass cleanly on the repo and run inside CI.

### Stage 2 — `v0.2.0`: High-Value ML Capabilities

- [x] **P1.2 — Validation-Only Permutation Feature Importance:**
  - **Goal:** Explain which features drive each model's CV score honestly without touching holdout data.
  - **Target files:** `ml/evaluation/importance.py`, `ml/contracts.py`, `apps/api/workers/execute.py`, `apps/api/services/reports.py`, `apps/web/src/features/inspection/`, `tests/unit/test_importance.py`, `tests/integration/test_importance_leakage.py`.
  - **Requirements:** Computed exclusively on outer-validation folds using each fold's fitted pipeline/model (`PoisonHoldout`-verified zero holdout access); deterministic seed; bounded repeat count; persisted in candidate diagnostics, displayed in lazy-loaded `CandidateInspection`, and included in offline ZIP reports (zero external assets).
  - **Acceptance:** Unit + leakage tests pass with `0` skips; verified in both binary classification and regression fixtures.

- [x] **P1.1 — Nested `RandomizedSearchCV` (`<= 12` Configs / Model):**
  - **Goal:** Teach and execute leakage-free hyperparameter tuning inside each outer training fold.
  - **Target files:** `ml/models/classical.py`, `ml/training/cv.py`, `ml/contracts.py`, `apps/api/schemas/`, `tests/integration/test_nested_tuning.py`.
  - **Requirements:** Strictly inner-fold search inside each outer training fold (never outer validation or holdout); hard cap `<= 12` configurations per model family; typed closed parameter grids only (no arbitrary eval/code); best inner params + inner CV scores recorded in manifests and MLflow; opt-in via frozen `RunConfig` so default P0 fixed-baseline runs stay fast and deterministic.
  - **Acceptance:** Nested tuning integration + leakage + determinism tests pass with `0` skips.

- [x] **P1.3 — Trusted Local Model Export / Import (No Unsafe Pickle):**
  - **Goal:** Let users take their finalized model out of ModelArena safely for local reuse.
  - **Target files:** `ml/training/refit.py`, `ml/tracking/manifest.py`, `apps/api/services/reports.py`, `apps/api/routers/`, `tests/integration/test_model_export.py`.
  - **Requirements:** Versioned local package containing frozen `FeatureSchema`, `FoldPreprocessor` parameters/vocabularies, safe model weights/parameters (e.g., `safetensors`/JSON, **never** untrusted `pickle`/`joblib` deserialization), and SHA-256 manifest checksum; verified round-trip prediction parity (`<= 1e-6`) against in-memory `TrustedModel`.
  - **Acceptance:** Round-trip export/import parity + tamper-rejection tests pass with `0` skips.

- [x] **P1.4 — UCI Bank Marketing Mixed-Type Demo & Additional Tabular Families:**
  - **Goal:** Demonstrate mixed numeric/categorical imbalanced classification with explicit pre-call leakage exclusion (`duration`).
  - **Target files:** `scripts/fetch_examples.py`, `experiments/configs/bank_marketing.json`, `ml/models/classical.py` (optional new closed family if approved), `tests/unit/test_demo_scripts.py`, `docs/VALIDATION.md`.
  - **Requirements:** Explicit `--accept-download` opt-in fetch (never downloaded during training); frozen config explicitly excludes `duration` and selects `average_precision` or `f1`; passes full CV + Dummy baseline beat + one-time holdout + offline ZIP report.
  - **Acceptance:** `scripts/demo.py --dataset bank-marketing` completes end-to-end with verified manifest and offline ZIP.

- [x] **P1.5 — RandomForest parallel tree fitting (lever A approved 2026-12-20, lever B skipped).**
  - Use the frozen thread budget for in-process tree building during CV, inner tuning and refit. Limit BLAS and OpenMP to one, keep scoring in tree order, and spawn one disposable child per job.
  - Verified the owner decision, spawned thread ownership at T=2/4/6, reproducibility within `1e-6`, RSS and API bounds, full regression, and fresh before/after measurements in [VALIDATION.md](VALIDATION.md#p15).

### Stage 3 — `v1.0.0`: Platform Expansion & Public Release Standards

- [x] **P2.1 — Rule-Based / Optional Local-LLM Observed-Metric Explainer:**
  - **Goal:** Turn CV metrics, baseline deltas, variance, and leakage warnings into plain-language educational commentary.
  - **Target files:** `ml/evaluation/explainer.py`, `apps/api/services/`, `apps/web/src/features/comparison/`, `tests/unit/test_explainer.py`.
  - **Requirements:** Pure module consuming persisted CV/finalization manifests only (never raw rows or holdout before finalization); deterministic rule-based engine by default; optional local-only Ollama/llama.cpp adapter with explicit opt-in and zero paid/cloud API calls.
  - **Acceptance:** Unit tests verify deterministic rule explanations, graceful offline fallback, and zero holdout disclosure before finalization.

- [x] **P2.2 — Advanced Splitting & Task Protocols (Multiclass / Grouped / Temporal):**
  - **Goal:** Lift MVP binary/IID-only boundaries safely for broader real-world tabular datasets.
  - **Target files:** `ml/contracts.py`, `ml/data/splits.py`, `ml/evaluation/metrics.py`, `apps/api/database/schema.py` (forward SQLite migration), `tests/unit/test_splits.py`, `tests/unit/test_metrics.py`.
  - **Requirements:** Explicit protocol selection (`GroupKFold` with group column, `TimeSeriesSplit` with ordered timestamp column, or multiclass `macro_f1`/`log_loss`); zero silent fallback to random split when group/time column is declared; backward-compatible SQLite `SCHEMA_VERSION` migration tested from v1..latest.
  - **Acceptance:** Split-leakage (group disjointness / strict temporal ordering) + migration + metric tests pass with `0` skips.

- [x] **V100-1 — Public Packaging & Release Automation:**
  - **Goal:** Make ModelArena effortless to install, run, and verify as an open-source release.
  - **Target files:** `pyproject.toml`, `CHANGELOG.md`, `README.md`, `.github/workflows/release.yml` (optional).
  - **Requirements:** Expose clean console scripts (`modelarena` CLI), verify clean wheel/sdist build (`uv build`), finalize `CHANGELOG.md` and `README.md`, and complete full sequential release verification gate (`pytest`, `npm run build`, Playwright E2E, real demos, Git hygiene).
  - **Acceptance:** Clean `uv build`, full sequential verification passes with `0` skips, release checklist logged in `docs/VALIDATION.md`.
