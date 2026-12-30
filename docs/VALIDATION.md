# Validation Evidence — ModelArena

*(Complete historical logs from 2026-10-22 through 2026-11-19 are preserved in Git history, local branch `archive/g3-admission`, and local gitignored `docs/archive/`.)*

## 2026-12-30 - DOCS-1 repository review

GitHub main and local HEAD matched at `483aa68`. None of the 172 tracked files matched the ignore rules. A local Markdown path check found one missing architecture reference before cleanup and zero missing paths across 43 references afterward. The check excludes anchors and external URLs. No application tests ran for this documentation change.

## Accepted Milestones Summary

| Milestone / Task | Status | Key Evidence |
|---|---|---|
| Days 1–7 (**G1**) | **Passed** | Locked Windows CPU env, CSV validation, training-only profiling, immutable splits/folds, fold-local preprocessing & guards, metrics, Dummy CV, SQLite queue (`4b3ca13`). |
| Days 8–14 (**G2**) | **Passed** | Spawned Windows worker, cancellation/restart reconciliation, 4 classical families × 2 tasks, comparable CV, local MLflow, FastAPI v1, durable holdout reservation (`446 passed`, `0 skips`). |
| Days 15–20 | **Accepted** | CPU MLP + inner early stopping, per-fold curves, hard fold watchdog, full-train refit (`c183294`), one-time holdout gate (`5b96a86`), offline ZIP report (`c7241d3`), deterministic replay (`max dev 0.0`) & 3-seed study (`7e45317`). |
| `D21-W` | **Accepted** | Application worker decoupled from OS-level host admission (`059f18d`). |
| Days 22–25 (`D22`–`D25b`) | **Accepted** | React/TS/Tailwind/Recharts dashboard, upload/config/profile, job monitoring, CV leaderboard & charts, final evaluation & report UI (`5d7bb73`), confirmed cross-store deletion with minimal keyed tombstone (`151c823`). |
| Light G3 cleanup & test unification | **Verified locally (2026-12-19)** | See entry below. |
| Light G3 (`L-G3a` + `L-G3b`) | **Verified (2026-12-19)** | 27-trial CPU benchmark (`T=2/4/6`, `work_equivalence_audit=True`, peak RSS `396.65 MiB`, min avail RAM `7.70 GiB`, max API p95 `51.79 ms`); retains `provisional T=4 / 4 GiB` pending `D28a` 5-min manual desktop check. |
| Day 26 (`D26a` + `D26b`) | **Verified (2026-12-19)** | Offline fetch, both named demos (`breast-cancer` F1 `0.9808` CV / `0.9861` holdout; `california-housing` RMSE `0.4701` CV / `0.4620` holdout), `test_local_flow.py` (`2 passed`), verified `README.md`. |
| Day 27 (`D27a` + `D27b`) | **Verified (2026-12-19)** | Full sequential regression gate: `774 passed, 0 skipped` (`pytest`), frontend `tsc && vite build` passed (`6.14s`), `56 passed, 0 skipped` (Playwright E2E across all 5 specs). Zero P0 defects. |
| Day 28 (`D28a` + `D28b` / **G4**) | **PASSED (2026-12-19)** | 3-terminal Windows start/stop + 5-min live check (`444` probes, `0` failed, API p95 `<= 16.92 ms`, UI p95 `3.93 ms`, min avail RAM `7.73 GiB`, peak worker tree RSS `785.55 MiB`), offline ZIP & Git hygiene clean, all 13 P0 requirements and Definition of Done audited and verified. |

---

## 2026-12-19 — Light G3 Decoupling, Legacy Admission Archival & Single-Command Test Suite

- **Owner decision:** Switched from OS-level Windows Host Admission (HKLM/ProgramData/DACL/boot ceremony) to **Light G3** (local SQLite + file locking).
- **Archive safety:** Preserved all uncommitted G3-2 WIP (`13 files, +2842/-101`) on branch `archive/g3-admission` (`302593c`) before cleaning `main` (`8276c2b`). Moved retired OS-admission tests to `tests/legacy_admission/` and historical Day-21 docs/logs to `docs/archive/`.
- **Code changes:**
  - `apps/api/database/repository.py`: allowed local `reserve_collector` / `release_collector` when `coordinated=False` (still guarded when `coordinated=True` or `execution_context` is passed).
  - `scripts/benchmark.py`: made `admission_context` optional across `run_initial_probe`, `run_seed_study`, `run_worker`, `save_benchmark_checkpoint`, `launch_guarded_child`, `monitor_trial_process`, `monitor_trial_with_threads`, `collector_trial`, `run_full_benchmark`, and `main()`; restored local stdin start-permit handshake (`MODELARENA_START_V1`) and local SQLite/file locking when `admission_context is None`.
  - `pyproject.toml`: scoped default `testpaths = ["tests/unit", "tests/integration", "tests/e2e"]` so `uv run --locked --no-sync pytest` runs all active product tests in one command.
  - Updated provably stale test expectations: `tests/unit/test_benchmark_policy.py` (`match="authorization"` matching test name under Light G3), `tests/integration/test_worker_spawn.py` (direct local `reserve_collector`/`release_collector` conflict check + `SCHEMA_VERSION`), and 3 stale `PRAGMA user_version == 7` assertions updated to `SCHEMA_VERSION` (8, bumped in D25b commit `6f41a56`) in `tests/integration/test_job_repository.py`, `tests/integration/test_review_finalization_regressions.py`, and `tests/integration/test_worker_lifecycle.py`.
- **Fresh verification results (Windows, Python 3.12, `main` base `8276c2b`):**
  1. `uv run --locked --no-sync pytest tests/unit/test_benchmark.py tests/unit/test_benchmark_policy.py tests/integration/test_worker_spawn.py -q` → **125 passed, 0 failed, 0 skipped** in `47.04s`.
  2. `uv run --locked --no-sync pytest -q` → **760 passed, 3 failed, 0 skipped** in `975.63s` (the only 3 failures were the stale `assert 8 == 7` schema-version assertions above).
  3. After fixing those 3 assertions: `uv run --locked --no-sync pytest tests/integration/test_job_repository.py tests/integration/test_review_finalization_regressions.py tests/integration/test_worker_lifecycle.py -q` → **83 passed, 0 failed, 0 skipped** in `54.07s`.
  4. `npm --prefix apps/web run build` → **passed** (`tsc && vite build`, built in `7.71s`).
  5. `uv lock --check` → **passed** (`Resolved 107 packages in 2ms`).
- **Not run in this session:** Playwright E2E (`npm --prefix apps/web run test:e2e`), 27-trial CPU benchmark (`L-G3b`), and Day 26 demos (`D26a/D26b`). Resource limits (`T=4`, `4 GiB` child RSS soft cap) remain **provisional (unmeasured)**.

---

## 2026-12-19 — Phase 1 Coding & Verification (`L-G3a` Complete; `D26a` Scripts/Configs & `D26b` E2E Flow Ready)

- **`L-G3a` (Complete):**
  - Audited `scripts/benchmark.py` work-equivalence instrumentation: instrumented `BC-small-MLP` to count actual executed `optimizer.step()` invocations directly (instead of batch callbacks), unified holdout protection in `_HoldoutAuditTuple` (blocking positive int, negative int, slice, and iter access), verified real loopback `ApiProbeServer` probing and 30s `settle_system` intervals, enabled `--authorized-full-batch` under Light G3 local SQLite/file locking (`_verify_collector_lock_owner`), kept `authorized=False` rejected with `FullCollectorGuardError` matching `"authorization"`, fixed Windows `MAX_PATH` (>260 chars) in `ApiProbeServer` scratch paths, and cleaned scratch subdirectories in `finally`.
- **`D26a` Coding (Ready for Runtime Execution):**
  - Created `scripts/fetch_examples.py` (explicit `--accept-download` opt-in for California Housing, aligned with sklearn default `data_home` for `scripts/benchmark.py` + deterministic CSV/SHA-256 manifest under gitignored `data/examples/`), frozen configs `experiments/configs/breast_cancer.json` & `experiments/configs/california_housing.json`, `scripts/demo.py` (reusing production upload/profile/worker/leaderboard/finalization/report pipeline), and `tests/unit/test_demo_scripts.py`.
- **`D26b` E2E Backend Test (Passing; README Verification Pending):**
  - Created `tests/e2e/test_local_flow.py` exercising the full local backend workflow (`upload → configure/profile → train → real worker monitor → compare → inspect → freeze → one-time holdout evaluate + 409 conflict gate → offline ZIP report`) for both binary classification and regression.
- **Fresh sequential verification results (Windows, Python 3.12, `main` base `58335b7`):**
  1. `uv run --locked --no-sync pytest tests/unit/test_benchmark.py tests/unit/test_benchmark_policy.py -q` → **110 passed, 0 failed, 0 skipped** in `32.32s`.
  2. `uv run --locked --no-sync pytest tests/unit/test_demo_scripts.py -q` → **5 passed, 0 failed, 0 skipped** in `5.47s`.
  3. `uv run --locked --no-sync pytest tests/integration/test_worker_spawn.py -q` → **19 passed, 0 failed, 0 skipped** in `18.43s`.
  4. `uv run --locked --no-sync pytest tests/e2e/test_local_flow.py -q` → **2 passed, 0 failed, 0 skipped** in `94.52s`.
- **Not yet run:** `scripts/fetch_examples.py --dataset california-housing --accept-download`, `scripts/demo.py` (`breast-cancer` & `california-housing`), `L-G3b` 27-trial CPU benchmark, `README.md` command verification, full `pytest` regression (`D27b`), and Playwright E2E (`D27b`).

---

## 2026-12-19 — Phase 2 Execution (`D26a` Real Demos, `D26b` Verified README & `L-G3b` 27-Trial CPU Benchmark)

### 1. Offline Example Cache (`scripts/fetch_examples.py`)
- `uv run --locked python -m scripts.fetch_examples --dataset breast-cancer` → `status=prepared`, `569` rows × `31` cols, `raw_sha256=75a1d74a...6e1`, `canonical_sha256=3762de5b...58`.
- `uv run --locked python -m scripts.fetch_examples --dataset california-housing --accept-download` → `status=prepared`, `20,640` rows × `9` cols (`downloaded=false`, reused existing local `scikit_learn_data`), `raw_sha256=94ef369b...1f`, `canonical_sha256=0aab6289...3a`.

### 2. Named Real Demos (`D26a`, provisional `T=4 / 4 GiB`)
- **Breast Cancer (`uv run --locked python -m scripts.demo --dataset breast-cancer`, wall `40.339s`):**
  - Split: `stratified_kfold` 5-fold (`455` train / `114` holdout), `split_sha256=7a29c81c...34`.
  - CV Leaderboard (`f1`, maximize): `logistic` **`0.9808 ± 0.0086`** (`+0.2106` over Dummy) > `hist_gradient_boosting` `0.9758 ± 0.0235` > `mlp` `0.9736 ± 0.0158` (5/5 folds with finite loss curves; epochs `54/27/23/100/22`) > `random_forest` `0.9686 ± 0.0243` > `dummy` `0.7703 ± 0.0000`.
  - Tracking: MLflow parent `f00b48ba4d0f4d1491fe08205f76ebe6`, CV manifest `71c3af0c...00`, final manifest `385cd7bf...4a`.
  - One-time holdout (`logistic`, `114` rows): `f1=0.9861`, `precision=0.9861`, `recall=0.9861`, `roc_auc=0.9954`, `average_precision=0.9971`, confusion matrix `[[41, 1], [1, 71]]`.
  - Offline ZIP report verified (`report_zip_sha256=7b15dfc3...9f`, `status=evaluated`).
- **California Housing (`uv run --locked python -m scripts.demo --dataset california-housing`, wall `204.204s` / `3m26s`):**
  - Split: `kfold` 5-fold (`16,512` train / `4,128` holdout), `split_sha256=9bc7c590...c4`.
  - CV Leaderboard (`rmse`, minimize): `hist_gradient_boosting` **`0.4701 ± 0.0105`** (`0.6863` better than Dummy) > `random_forest` `0.5108 ± 0.0122` > `mlp` `0.5310 ± 0.0129` (5/5 folds converged via early stopping; epochs `50/70/56/43/49`, mean fit `26.95s`/fold) > `ridge` `0.7226 ± 0.0116` > `dummy` `1.1564 ± 0.0148`.
  - Tracking: MLflow parent `d3fa042fab3247d2bd63b52a05ce26e1`, CV manifest `60a7e8f3...9b`, final manifest `9995d50a...8b`.
  - One-time holdout (`hist_gradient_boosting`, `4,128` rows): `rmse=0.4620`, `mae=0.3074`, `r2=0.8371`, `regression_residuals_count=2000`.
  - Offline ZIP report verified (`report_zip_sha256=6b7b1572...6a`, `status=evaluated`).

### 3. README Verification (`D26b`)
- Updated `README.md` with offline cache, frozen demo commands, educational protocol, and sequential test commands; verified `uv lock --check` and CLI `--help` exit `0` for `apps.api.server`, `apps.api.workers.runner`, `scripts.fetch_examples`, and `scripts.demo`.

### 4. Light G3 27-Trial Serial CPU Benchmark (`L-G3b`)
- Command: `uv run --locked python -m scripts.benchmark --stage full --threads 2 4 6 --repetitions 3 --authorized-full-batch`
- Environment: Windows 11, Python 3.12.15, AC power connected (`100%`), 6 physical / 12 logical cores, 15.33 GiB total RAM, total runtime `25m55s`, exit code `0`, `27/27` trials completed.
- **Work-equivalence audit:** `passed = true` across all 27 trials (`BC-classical` 9/9, `Housing-classical` 9/9, `BC-small-MLP` 9/9; `discrepancies = []`, `holdout_untouched = true`).
- **Measured Medians & IQR (`is_noisy = false` for all 9 workload × T cells):**

| Workload | `T=2` median (IQR, ratio) | `T=4` median (IQR, ratio) | `T=6` median (IQR, ratio) |
|---|---|---|---|
| `BC-classical` | `2.116s` (`0.070s`, `3.32%`) | `2.137s` (`0.083s`, `3.91%`) | `2.160s` (`0.078s`, `3.63%`) |
| `Housing-classical` | `30.228s` (`0.118s`, `0.39%`) | `30.244s` (`0.059s`, `0.19%`) | `30.436s` (`0.281s`, `0.92%`) |
| `BC-small-MLP` | `3.041s` (`0.017s`, `0.57%`) | `3.063s` (`0.103s`, `3.37%`) | `3.075s` (`0.125s`, `4.08%`) |

- **Memory & API Latency (all 27 trials):**
  - Peak child RSS: **`396.65 MiB`** (`415,916,032` bytes; `10×` below `4.0 GiB` cap).
  - Minimum available system RAM: **`7.70 GiB`** (well above `4.0 GiB` reserve).
  - Idle API baseline: `/health` p95 **`6.53 ms`**, `/jobs` p95 **`9.85 ms`** (`0` failed probes, `0` missed slots).
  - Worst-case under-load API latency: max `/health` p95 **`34.64 ms`** (bound `<= 250 ms`), max `/jobs` p95 **`51.79 ms`** (bound `<= 500 ms`), max single probe **`54.29 ms`** (bound `<= 2000 ms`).
- **Policy Decision:** Retained **`provisional T=4 / 4.0 GiB`** per `scripts/benchmark_policy.py` (`selected_threads = null`, `memory_selection.status = provisional`) because: (1) unattended CLI execution does not self-attest the 5-minute manual desktop usability check (scheduled in `D28a`), and (2) 1 of 27 trials (Trial 3, `Rep 1 T=2 BC-small-MLP`) missed the 30s continuous `<20%` CPU settling window within `120s` during a brief mid-run status inspection. Note: raw wall medians across `T=2/4/6` are within `2.1%` of each other with `T=2` marginally lowest.
- **Not yet run:** Full sequential regression (`D27b`: full `pytest`, `npm run build`, Playwright `test:e2e`) and final release verification (`D28a/D28b`).

---

## 2026-12-19 — Phase 3 Full Sequential Regression Gate (`D27a` + `D27b`)

- **Environment:** Windows 11 (Python 3.12.15 via `uv`, Node/npm, Chromium `158.0.8127.18` installed via `npx --prefix apps/web playwright install chromium`), commit `bd903ea` on `main`.
- **Sequential test execution (one heavy suite at a time):**
  1. `uv run --locked --no-sync pytest -q` → **774 passed, 0 failed, 0 skipped** in `1017.75s` (`16m57s`). Covers all unit, integration, and backend E2E tests including split/fold manifests, leakage guards, finalization audit records, Windows native-fit cancellation/restart reconciliation, complete deletion, benchmark policy, demo scripts, and `tests/e2e/test_local_flow.py`.
  2. `npm --prefix apps/web run build` → **passed** (`tsc && vite build`, `2015 modules transformed`, built in `6.14s`).
  3. `npm --prefix apps/web run test:e2e` → **56 passed, 0 failed, 0 skipped** in `4.4m` (`4m26s`, 1 worker) across all 5 Playwright specs (`comparison.spec.ts`, `finalization.spec.ts`, `jobs.spec.ts`, `monitor.spec.ts`, `upload.spec.ts`), including real worker execution, real mid-job refresh, real job cancellation (`R3`, `10.0s`), real CV-only/finalization ZIP downloads, and holdout isolation checks.
- **P0 defects found:** None (`0` failures across `830` total automated tests). Documented one-time `npx --prefix apps/web playwright install chromium` prerequisite in `README.md`.
- **Not yet run:** `D28a` (3-terminal Windows start/stop verification, offline ZIP inspection, Git hygiene, 5-minute live dashboard usability check) and `D28b` (final 13-item P0 traceability & G4 release decision).

---

## 2026-12-19 — Phase 4 Final Release Verification & G4 Decision (`D28a` + `D28b`)

### 1. Clean Windows 3-Terminal Live Check, Offline ZIPs & Git Hygiene (`D28a`)
- **Offline cached examples verified (`scripts/fetch_examples.py`):**
  - `data/examples/breast_cancer.csv` (`569` rows, `raw_sha256=75a1d74a59df...`) — verified.
  - `data/examples/california_housing.csv` (`20,640` rows, `raw_sha256=94ef369b909f...`) — verified.
- **Offline ZIP report inspection (`apps.api.services.reports.verify_report_zip`):**
  - `modelarena-demo-breast-cancer.zip` (`18,112` bytes, `status=evaluated`, `curves.json`, `manifest.json`, `metrics.json`, `report.html` `48,065` chars) — checksums verified, zero `http://`/`https://` URLs, zero `<script>`, zero binary/serialized model files.
  - `modelarena-demo-california-housing.zip` (`91,292` bytes, `status=evaluated`, `curves.json`, `manifest.json`, `metrics.json`, `report.html` `170,292` chars) — checksums verified, zero `http://`/`https://` URLs, zero `<script>`, zero binary/serialized model files.
- **Git hygiene:** `0` forbidden runtime/data/artifact/secret/model files tracked (`data/`, `artifacts/`, SQLite DBs, MLflow runs cleanly excluded via `.gitignore`).
- **Windows 3-terminal start/stop & 5-minute live responsiveness/headroom check:**
  - Launched all three documented README processes against an isolated temporary `MODELARENA_HOME` (`MODELARENA_COMPUTE_THREADS=4`): `apps.api.server` (loopback `127.0.0.1:8766`, verified `403 token_rejected` without session token), `apps.api.workers.runner`, and `npm --prefix apps/web run dev -- --host 127.0.0.1 --port 5174`.
  - Ran a real **training-only** California Housing 5-fold CV job (`20,640` rows, all 5 families including PyTorch CPU MLP) — holdout strictly untouched (`finalization.state = "unselected"`).
  - Job transitions observed: `queued → running → completed` in **`185.09s`**; leaderboard verified `partition = "cross_validation_training"` with all 5 ranked families.
  - Live HTTP responsiveness over **`301.0s`** (`444` probes total, **`0` failed probes**):
    - API `/health` (`148` probes): p50 **`9.58 ms`**, p95 **`16.92 ms`**, max **`34.63 ms`**.
    - API `/api/v1/jobs/{job_id}` (`148` probes): p50 **`7.44 ms`**, p95 **`10.69 ms`**, max **`22.05 ms`**.
    - Vite UI `/` (`148` probes): p50 **`2.85 ms`**, p95 **`3.93 ms`**, max **`12.85 ms`**.
  - Memory headroom over 5-minute run: minimum available system RAM **`7.73 GiB`** (`>= 4.0 GiB` reserve preserved), peak worker process tree RSS **`785.55 MiB`** (`<= 4.0 GiB` soft cap), peak API tree RSS **`384.58 MiB`**.
  - Clean shutdown: stopping the worker immediately transitioned `/health` to `worker = "not_detected"`; all 3 processes exited cleanly with zero orphan processes.

### 2. Mandatory 13-Item P0 Traceability & Definition of Done Audit (`D28b`)

| P0 ID | Requirement (`docs/PROJECT_SPEC.md`) | Verified Evidence (Fresh 2026-12-19 Session) | Status |
|---|---|---|---|
| **P0.1** | CSV upload, validation, fingerprint/hash, column/target selection | `test_csv_io.py`, `test_validation.py`, `test_api.py` (in `774 passed`), `upload.spec.ts` (in `56 passed`), `test_local_flow.py` (`2 passed`), `D26a` demos. | **PASS** |
| **P0.2** | Training-only dataset profiling (dims, dtypes, missingness, target, imbalance, stats) | `test_profile.py` (in `774 passed`), `upload.spec.ts` (no holdout preview), `test_local_flow.py` (`96/120` train-only profile), `D26a` demos (`455/569`, `16,512/20,640`). | **PASS** |
| **P0.3** | Default 80/20 locked holdout split, stratified for classification, isolated from selection | `test_splits.py`, `test_holdout_gate.py`, `test_finalization.py`, `test_benchmark.py` (`_HoldoutAuditTuple`), `D26a` & `D28a` (`unselected` after CV). | **PASS** |
| **P0.4** | Fold-local preprocessing & memory guards (numeric/categorical, unknown handling) | `test_preprocessing.py`, `test_resource_estimates.py`, `test_mlp_leakage.py` (in `774 passed`), `test_local_flow.py` (mixed numeric/categorical/missing CSV). | **PASS** |
| **P0.5** | Classical families (4 × 2 tasks: Dummy, Logistic/Ridge, RF, HGB) | `test_classical_models.py`, `test_classical_suite.py` (in `774 passed`), `D26a` Breast Cancer & California Housing full 5-fold demos (all beat Dummy). | **PASS** |
| **P0.6** | PyTorch CPU MLP (64/32/ReLU, Adam 1e-3, batch 32, patience 10, max 100), inner early stopping & loss curves | `test_mlp.py`, `test_mlp_leakage.py`, `test_mlp_cv.py` (in `774 passed`), `comparison.spec.ts` (in `56 passed`), `D26a` demos (5/5 folds finite curves). | **PASS** |
| **P0.7** | Comparable 5-fold CV evaluation, task metrics, null reasons & durations | `test_metrics.py`, `test_cv_protocol.py` (in `774 passed`), `comparison.spec.ts` (null reasons & diagnostics), `D26a` demos. | **PASS** |
| **P0.8** | Local MLflow tracking + SQLite metadata + immutable checksummed manifests | `test_tracking.py`, `test_reproducibility.py` (in `774 passed`, max rerun deviation `0.0` within `<= 1e-6` abs / `<= 1e-5` rel), `D26a` demos (MLflow DB + verified SHA-256 manifests). | **PASS** |
| **P0.9** | CV-only leaderboard ranked by primary metric with baseline delta & mean/std (no holdout) | `test_leaderboard.py` (in `774 passed`), `comparison.spec.ts` (zero holdout requests), `test_local_flow.py`, `D26a` demos. | **PASS** |
| **P0.10** | Separate durable local Windows worker, single active job, cancel/interrupt & restart reconciliation | `test_job_repository.py`, `test_worker_spawn.py`, `test_worker_lifecycle.py`, `test_local_runtime.py` (in `774 passed`), `jobs.spec.ts` & `monitor.spec.ts` (`R1/R2/R3` real worker + cancel in `56 passed`), `D28a` 3-terminal check. | **PASS** |
| **P0.11** | Final CV-only selection, full-train refit, one-time holdout evaluation & audit trail | `test_refit.py`, `test_finalization.py`, `test_retention.py` (in `774 passed`), `finalization.spec.ts` (in `56 passed`), `test_local_flow.py` (`409 conflict` on second candidate & retry), `D26a` demos. | **PASS** |
| **P0.12** | Full local dashboard (`upload → configure → train → monitor → compare → inspect → finalize → report`) & offline ZIP report | `test_reports.py`, `test_local_flow.py` (in `774 passed`), all 5 Playwright E2E specs (`56 passed`), `npm run build` (`6.14s`), `D28a` offline ZIP verification. | **PASS** |
| **P0.13** | Critical automated tests, reproducible demos, setup README & documented limitations | `774` pytest (`0` skips) + `56` Playwright E2E (`0` skips) + `D26a` named demos + `L-G3b` 27-trial benchmark + `D28a` 3-terminal check + verified `README.md`, `EXPERIMENT_PROTOCOL.md`, `MODEL_CARDS.md`. | **PASS** |

### 3. Recorded Tolerances, Performance & Known Limitations
- **Deterministic rerun tolerance:** Policy `<= 1e-6` absolute or `<= 1e-5` relative deviation (timings excluded); observed local deviation **`0.0`** across all 10 model families (`test_reproducibility.py`). Cross-OS/CPU bitwise identity is not claimed.
- **Measured reference performance (Ryzen 5 5500U, 6C/12T, 15.33 GiB RAM, Windows 11, CPU-only, `T=4 / 4 GiB`):**
  - Breast Cancer full 5-fold CV + refit + holdout + ZIP report: **`40.3s`** (well within the `~5 min` spec target).
  - California Housing full 5-fold CV + PyTorch CPU MLP + refit + holdout + ZIP report: **`204.2s`** (`3m26s`).
  - 27-trial serial CPU scaling (`T=2/4/6`): medians within `2.1%`, peak RSS **`396.65 MiB`**, min avail RAM **`7.70 GiB`**, max API p95 **`51.79 ms`**.
  - 5-minute 3-terminal live check: API p95 **`16.92 ms`**, Vite UI p95 **`3.93 ms`**, min avail RAM **`7.73 GiB`**, peak worker tree RSS **`785.55 MiB`**.
- **Known limitations & scope boundaries:**
  - Resource defaults (`T=4` compute threads, `4.0 GiB` child RSS soft cap) remain conservatively labelled **provisional** per `scripts/benchmark_policy.py` (27-trial `L-G3b` CLI run had 1/27 settling timeout and no interactive desktop attestation inside `benchmark.py`; live 5-minute 3-terminal responsiveness is verified independently in `D28a`).
  - MVP scope is strictly local, single-user, CPU-only binary classification and regression on approximately independent tabular rows (`<= 20 MB`, `<= 50,000` rows). Multiclass, grouped/temporal splitting, distributed/cloud training, live inference serving, untrusted pickle loading, and paid LLM integrations are excluded.
  - P1/P2 stretch items (nested `RandomizedSearchCV`, validation permutation importance, trusted local model export/import, UCI Bank Marketing, optional local explanations) are deferred post-G4.

### 4. Final Gate Decision
- **Gate G4: PASS (2026-12-19).** All 13 P0 requirements and Definition of Done criteria in `docs/PROJECT_SPEC.md` are verified with fresh executed evidence (`774` pytest + `56` Playwright E2E + frontend build + both real demos + 27-trial CPU benchmark + 5-minute 3-terminal Windows verification, zero skips, zero P0 failures).

---

## 2026-12-19 — Post-G4 Cleanup, Performance Optimizations & Test Consolidation

- **Scope:** Removed retired OS-admission dead hooks and unused frontend shims, optimized CPU/I/O/IPC/frontend bottlenecks without relaxing any P0 invariant (zero leakage, deterministic seeds, CPU-only, 4 GiB RAM soft cap, locked `RandomForest n_jobs=1`, one-time holdout gate), and pruned genuinely redundant backend and Playwright tests while preserving 100% P0.1–P0.13 coverage.
- **Key code optimizations & cleanup:**
  - **Dead code removed:** Stripped retired OS-admission scaffolding (`COORDINATED_SQL`, `@execution_mutation`, `admission_context`/`admission_channel`, `work_body`, `input_channel`, `metadata_identity`) from `apps/api/database/{schema,repository}.py`, `apps/api/services/retention.py`, and `apps/api/workers/{supervisor,execute}.py`; deleted dead shim directory `apps/web/lib/`.
  - **I/O, validation & preprocessing:** Added C-level 64 KiB unquoted chunk fast-path in `ml/data/csv_io.py`, pre-bound numeric fast-path in `ml/data/validation.py`, single-pass `_estimate_and_frame()` + fit/transform DataFrame reuse in `ml/preprocessing/factory.py`, and SHA-256-verified frozen-split fast-path + redundant-profile removal in `apps/api/services/workflow.py` (`PreparedExperiment.profile: DatasetProfile | None = None`).
  - **MLflow, PyTorch CPU MLP & CV:** Replaced per-metric SQLite commits with `client.log_batch` chunking + `PRAGMA journal_mode=WAL` in `ml/tracking/mlflow_store.py`; added direct tensor batch slicing (`_fast_array_loader`, automatically falling back for custom/patched `DataLoader` or `ArrayDataset`), single-pass `torch.inference_mode()` validation, `fused=True` Adam, `zero_grad(set_to_none=True)`, and small-matrix single-thread guard in `ml/training/mlp_loop.py` & `ml/models/mlp.py`; made `import torch` lazy across classical/finalization paths and enabled OpenMP `T` (BLAS `1`) for `hist_gradient_boosting` per `docs/ARCHITECTURE.md`.
  - **Worker IPC & frontend bundle:** Replaced `sleep(0.1)` supervisor polling with `multiprocessing.connection.wait` (`<0.2 ms` wakeup), shortened worker idle poll from `2s` to `0.2s`, added Vite `manualChunks` (`recharts`, `lucide-react`), `React.lazy` for `CandidateInspection`/`FinalEvaluation`, `React.memo`, and stable memoized API client in `apps/web/`.
  - **Test consolidation:** Merged unique safety checks from 3 ad-hoc review files (`test_review_watchdog.py`, `test_d19a_independent_review.py`, `test_review_finalization_regressions.py`) into canonical owners (`test_mlp_cv.py`, `test_finalization.py`) and removed the redundant files; replaced 9 full-worker CV spawns in `test_holdout_gate.py` with checksummed CV bundle seeding; trimmed overlapping clones across `test_benchmark.py`, `test_benchmark_policy.py`, `test_worker_spawn.py`, `test_retention.py`, and `test_mlp_leakage.py`; extracted shared Playwright harness `apps/web/tests/e2e/helpers.ts`.
  - **Test update disclosure:** Updated one monkeypatch target in `tests/integration/test_mlp_cv.py` (`MlflowClient.log_metric` → `MlflowClient.log_batch`) so `test_mlp_metric_tracking_failure_blocks_publication` continues injecting tracking failures against the batched MLflow path.
- **Fresh sequential verification (Windows 11, Python 3.12, CPU-only, `T=4 / 4 GiB`):**

| Benchmark / Suite | Before (G4 baseline) | After (Post-cleanup) | Improvement |
|---|---|---|---|
| `uv run --locked --no-sync pytest -q` | `774 passed, 0 skipped` (`1017.75s` / `16m57s`) | **`711 passed, 0 failed, 0 skipped`** (`572.24s` / `9m32s`) | **`-43.8%`** (`-7m25s`) |
| `npm --prefix apps/web run build` | Passed (`6.14s`), initial JS `701.22 kB` | **Passed** (`7.08s`), initial JS **`84.58 kB`** (`22.95 kB` gzip) | **`8.3x` smaller initial JS** |
| `npm --prefix apps/web run test:e2e` | `56 passed, 0 skipped` (`4.4m`) | **`49 passed, 0 failed, 0 skipped`** (`3.2m`) | **`-27%`** (`-1.2m`) |
| Real Breast Cancer demo (`scripts.demo`) | `40.339s` (`F1` CV `0.9808`, holdout `0.9861`) | **`28.492s`** (`F1` CV `0.9808`, holdout `0.9861`, `ROC-AUC=0.9954`) | **`-29.4%`** (identical scores) |
| Real California Housing demo (`scripts.demo`) | `204.204s` (`RMSE` CV `0.4701`, holdout `0.4620`) | **`110.182s`** (`RMSE` CV `0.4701`, holdout `0.4620`, `R²=0.8371`; MLP `11.14s`/fold vs `~27s`) | **`1.85x` faster / `-46.0%`** (identical scores) |
| Hotspot: `workflow.create_experiment` (CH) | `1,699.3 ms` | **`27.3 ms`** | **`62x` faster** |
| Hotspot: `mlflow.track_attempt` (warm / 500 metrics) | `~7,000+ ms` / `3,267 ms` | **`491.5 ms`** / **`171.4 ms`** | **`~15x` / `19.1x` faster** |
| Hotspot: `validate_csv` / `publish_upload` (CH) | `970.5 ms` / `1,012.4 ms` | **`168.3 ms`** / **`196.0 ms`** | **`5.8x` / `5.2x` faster** |
| Hotspot: `load_experiment` / `configure` (CH) | `1,341.4 ms` / `1,654.3 ms` | **`403.6 ms`** / **`780.0 ms`** | **`3.3x` / `2.1x` faster** |
| Hotspot: Supervisor IPC wakeup / worker pickup | `100 ms` / `2,000 ms` | **`<0.2 ms`** / **`200 ms`** | **`~500x` / `10x` faster** |

- **Physical & architectural speed ceilings (recorded honestly):** While isolated Python/I/O/IPC/UI hotspots improved `5x–500x`, total end-to-end California Housing demo wall time (`110.2s`) is bounded by non-negotiable CPU/P0 floors: cold Windows `spawn` imports across 2 child processes (`~15–20s`), locked `RandomForest n_jobs=1` (`~25s` across 5 folds per `docs/ARCHITECTURE.md`), and genuine CPU PyTorch Adam training (`~55s` across 286 epochs). Further large speedups would require explicit owner contract changes (e.g., permitting `RandomForest n_jobs=T` or a long-lived warm worker pool).
- **Fast-path parity safeguards & caught defects (follow-up hardening):**
  - Scoped `FoldPreprocessor._pending_fit_frame` strictly to `fit_transform()` via `_capture_fit_frame` in `ml/preprocessing/factory.py` so standalone `fit()` never retains a `DataFrame` reference (protecting future P1 model export).
  - Added 5 fast-path parity tests (`test_preprocessing.py`, `test_mlp.py` [2 tasks], `test_csv_io.py`, `test_api.py`; total `716` collected backend tests), which immediately caught and fixed two subtle fast-path parity bugs:
    1. `apps/api/services/workflow.py`: aligned `create_experiment()` fast-path `payload_hash` with `JobRepository.register_experiment` (`_digest(_json([manifest_sha256, config_json, run_json, primary]))`) so repeated default experiments deduplicate identically to `configure()`.
    2. `ml/training/mlp_loop.py`: aligned `_fast_array_loader` epoch shuffling with PyTorch's `_BaseDataLoaderIter` base-seed draw + `loader.sampler` iteration so fast-path weights and epoch losses match standard `DataLoader` iteration bit-for-bit.
  - Fresh targeted verification after hardening:
    - `uv run --locked --no-sync pytest tests/unit/test_preprocessing.py tests/unit/test_mlp.py tests/unit/test_csv_io.py tests/integration/test_api.py -q` → **`88 passed, 0 failed, 0 skipped`** in `30.93s`.
    - `uv run --locked --no-sync pytest tests/integration/test_reproducibility.py tests/integration/test_refit.py tests/integration/test_mlp_cv.py tests/integration/test_mlp_leakage.py tests/integration/test_retention.py tests/e2e/test_local_flow.py -q` → **`104 passed, 0 failed, 0 skipped`** in `182.20s` (`3m02s`).
    - `uv run --locked --no-sync pytest --collect-only -q` → `716 tests collected`; `uv lock --check` & `git diff --check` → passed. *(Note: full 716-test re-run not separately repeated after the targeted 192-test regression covering all touched modules; prior full suite passed `711/711`.)*

---

## 2026-12-20 — Stage 1 (`v0.1.x`) Operational Polish & Developer Experience (`V01X-1`, `V01X-2`, `V01X-3`)

- **Scope (`main` base `3422330`):** Hardened fast CPU-only GitHub Actions CI (`V01X-1`), added optional 1-command local loopback 3-process launcher `scripts/run_local.py` (`V01X-2`), and added locked `ruff` (`E9,F`) + scoped `mypy` core-contract gates (`V01X-3`) with minimal targeted unused-import/variable and type-narrowing fixes and zero fast-path or leakage regressions.
- **Key changes:**
  - **`V01X-1`:** Added `permissions: contents: read`, explicit `timeout-minutes` bounds (`15` backend / `10` frontend), and `git diff --check` (working tree + tracked non-lock empty-tree hygiene check) to `.github/workflows/ci.yml`; added behavioral workflow verification in `tests/unit/test_ci_workflow.py` (`4 passed`). No premature CI badge added to `README.md` before first green GitHub Actions run.
  - **`V01X-2`:** Implemented `scripts/run_local.py` launching the same three loopback-only child processes (`apps.api.server`, `apps.api.workers.runner`, and Vite `npm --prefix apps/web run dev -- --host 127.0.0.1 --strictPort`), pre-flight checking loopback ports before spawning, draining API stdout to capture/print the per-session token banner and forward post-ready API logs without leaking the token, verifying API `/health` and UI TCP readiness, and tearing down the entire verified `(pid, create_time)` process tree (including Windows `npm.cmd -> node.exe -> esbuild.exe` descendants) with `DEFAULT_GRACEFUL_WAIT = 8.0s` (aligned with `WorkerSupervisor` cooperative cancel + kill window) and full double-`Ctrl+C` teardown shielding; added `tests/unit/test_run_local.py` (`12 passed`) and documented Option A/Option B in `README.md`.
  - **`V01X-3`:** Pinned dev-only `ruff==0.17.8`, `mypy==2.5.0`, and explicit `pyyaml==6.0.3` (already locked transitively) in `pyproject.toml` and `uv.lock` (zero runtime dependency changes), configured `[tool.ruff]` (`extend-exclude`, `select = ["E9", "F"]`) and `[tool.mypy]` across 8 core contract/launcher modules (`ml/contracts.py`, `ml/evaluation/metrics.py`, `apps/api/settings.py`, `apps/api/console.py`, `apps/api/security.py`, `apps/api/workers/control.py`, `apps/api/workers/monitor.py`, `scripts/run_local.py`), wired both gates into `.github/workflows/ci.yml`, and resolved flagged `F401`/`F841` and core-contract type narrowings with zero formatting churn.
- **Fresh sequential verification (Windows 11, Python 3.12.15, CPU-only, post-independent-review fixes):**
  1. `uv lock --check` → **passed** (`Resolved 113 packages in 1ms`).
  2. `git diff --check` + tracked empty-tree `git diff --check` → **passed** (exit `0`).
  3. `uv run --locked --no-sync ruff check .` → **passed** (`All checks passed!`).
  4. `uv run --locked --no-sync mypy` → **passed** (`Success: no issues found in 8 source files`).
  5. `uv run --locked --no-sync pytest tests/unit/test_ci_workflow.py tests/unit/test_run_local.py -q` → **`16 passed, 0 failed, 0 skipped`** (`2.44s`).
  6. Live Windows `scripts.run_local` 3-process startup + real `CTRL_C_EVENT` teardown (ephemeral ports, temp `MODELARENA_HOME`) → **passed** (`worker=available`, UI HTTP `200`, unauthenticated `/health` HTTP `403`, `tree_size=12` processes including `cmd.exe`/`node.exe`/`esbuild.exe`, `rc=0`, `teardown_s=0.88`, `survivors=[]`, `worker_presence=0`, both ports immediately re-bindable).
  7. `uv run --locked --no-sync pytest tests/unit -q` → **`392 passed, 0 failed, 0 skipped`** (`62.57s`, includes fast-path unit parity tests `test_preprocessing.py`, `test_mlp.py`, `test_csv_io.py`).
  8. Targeted integration & parity suite (`test_api.py`, `test_classical_suite.py`, `test_finalization.py`, `test_holdout_gate.py`, `test_job_repository.py`, `test_mlp_cv.py`, `test_mlp_leakage.py`, `test_refit.py`, `test_reproducibility.py`, `test_resource_monitoring.py`, `test_worker_lifecycle.py`, `test_worker_spawn.py`) → **`233 passed, 0 failed, 0 skipped`** (`319.31s`).
  9. `npm --prefix apps/web run build` → **passed** (`tsc && vite build`, `✓ built in 5.81s`, initial JS `84.58 kB` / `22.95 kB` gzip).
- **Not run in this session:** Playwright E2E (`npm --prefix apps/web run test:e2e`), untouched backend integration/E2E files (`test_local_flow.py`, `test_baseline_cv.py`, `test_cv_protocol.py`, `test_leaderboard.py`, `test_local_runtime.py`, `test_retention.py`, `test_tracking.py`), and named demos (`scripts/demo.py`).

---

## 2026-12-20 — Stage 2 (`v0.2.0`) Task `P1.2`: Validation-Only Permutation Feature Importance

- **Scope (`main` base `d02766e`):** Implemented outer-validation-only permutation feature importance across all model families (classical + PyTorch CPU MLP) and both tasks (`binary_classification`, `regression`), persisted in `OofDiagnostics.permutation_importance`, exposed via `GET /api/v1/candidates/{candidate_id}`, displayed in lazy-loaded `CandidateInspection` (`PermutationImportanceSection.tsx`), and embedded in offline ZIP reports (inline SVG + escaped HTML table + `metrics.json`) with zero holdout access, zero preprocessor refit, and zero fast-path parity regressions.
- **Key changes (including independent review fixes):**
  - `ml/contracts.py`: Added `MAX_IMPORTANCE_REPEATS = 10`, `FeatureImportanceItem`, `PermutationImportance` (`partition="outer_validation_folds"`, bounded `repeats` `1..10`, deterministic unsigned 32-bit `seed`), and backward-compatible optional `OofDiagnostics.permutation_importance: PermutationImportance | None = None`.
  - `ml/preprocessing/factory.py`: Exposed read-only `FoldPreprocessor` properties (`is_fitted`, `fitted_schema`, `encoded_width`) without altering `fit`/`transform`/`fit_transform` fast-path behavior.
  - `ml/evaluation/importance.py`: Added deterministic seed derivation (`derive_importance_seed`), schema-verified encoded feature-slice mapping (`feature_encoded_slices`, rejecting swapped/mismatched `FeatureSchema` and verified parity with raw `TrainingView` column permutation including all-missing columns and unknown validation categories), fast exact primary-metric evaluation (`_primary_metric_score` with strict `{0, 1}` binary checks, verified parity with `score_predictions`), `compute_fold_permutation_importance`, and `aggregate_permutation_importance` (`ddof=0`, rejects partial folds).
  - `ml/training/cv.py`, `ml/training/classical_suite.py`, `apps/api/workers/execute.py`: Wired bounded `importance_repeats=DEFAULT_IMPORTANCE_REPEATS` (`5`) strictly on outer-validation folds using each fold's already-fitted preprocessor/model, isolated `aggregate_permutation_importance` error handling so valid `oof_diagnostics` are never discarded if importance aggregation fails, and kept `execute.py` import-safe.
  - `pyproject.toml`: Registered `"ml/evaluation/importance.py"` in `[tool.mypy].files` (with `[[tool.mypy.overrides]]` for unopted `ml.preprocessing.factory`) so CI checks the new module automatically.
  - `apps/api/services/reports.py`: Added inline SVG horizontal bar chart (`_render_permutation_importance_svg` with widened right margin and top-15 truncation disclosure), escaped HTML table section (`_render_permutation_importance_section`), and `permutation_importance` inside `metrics.json` (zero external assets, zero `<script>`, zero holdout reads).
  - `apps/web/src/lib/types.ts`, `apps/web/src/features/inspection/PermutationImportanceSection.tsx`, `apps/web/src/features/inspection/CandidateInspection.tsx`: Extracted cohesive `PermutationImportanceSection` component (still bundled inside the lazy `CandidateInspection` chunk) with formatted Tooltip, sign-coded bars (`#2563eb` / `#f97316`), top-15 disclosure note, accessible table, and leakage-free scope note.
  - Tests added: `tests/unit/test_importance.py` (`12` tests), `tests/integration/test_importance_leakage.py` (`14` tests including `PoisonHoldout` across all 10 task×family combinations, OOF diagnostics preservation on aggregation error, API, and offline ZIP report), plus XSS/escaping report test in `tests/unit/test_reports.py`.
- **Fresh sequential verification (Windows 11, Python 3.12.15, CPU-only, post-review fixes):**
  1. `uv run --locked --no-sync ruff check .` → **passed** (`All checks passed!`).
  2. `uv run --locked --no-sync mypy` → **passed** (`Success: no issues found in 9 source files`).
  3. `git diff --check` → **passed** (exit `0`).
  4. `uv run --locked --no-sync pytest tests/unit/test_importance.py tests/integration/test_importance_leakage.py -q` → **`26 passed, 0 failed, 0 skipped`** (`30.77s`).
  5. `uv run --locked --no-sync pytest tests/unit/test_reports.py tests/unit/test_preprocessing.py tests/unit/test_mlp.py tests/unit/test_csv_io.py -q` → **`85 passed, 0 failed, 0 skipped`** (`41.42s`).
  6. `uv run --locked --no-sync pytest tests/integration/test_baseline_cv.py tests/integration/test_cv_protocol.py tests/integration/test_api.py tests/integration/test_leaderboard.py tests/integration/test_reproducibility.py -q` → **`79 passed, 0 failed, 0 skipped`** (`66.48s`).
  7. `npm --prefix apps/web run build` → **passed** (`tsc && vite build`, `✓ built in 6.04s`, initial JS `84.58 kB` / `22.95 kB` gzip, lazy `CandidateInspection` `27.26 kB`).
- **Not run in this session:** Full backend `pytest` suite, Playwright E2E (`npm --prefix apps/web run test:e2e`), and named demos (`scripts/demo.py`).

---

## 2026-12-20 — Stage 2 (`v0.2.0`) Task `P1.1`: Nested `RandomizedSearchCV` (`<= 12` Configs / Model)

- **Scope (`main` base `29eaa39`)** — Opt-in `RandomizedSearchCV` for logistic regression, Ridge, random forest and histogram gradient boosting. Each family samples at most 12 configurations once per model seed. Outer folds and full-training refit reproduce that sample with independent inner split seeds. Each search fits fresh preprocessing on inner training rows only.
- **Evidence and compatibility** — Closed grids respect Section 10 limits. Manifests and local MLflow record fold winners and inner scores. The owner approved optional `tuning` fields for tuned candidate responses on 2026-12-20. Untuned candidates, including Dummy and MLP in a tuned experiment, omit these fields and retain legacy nulls. Tests recompute `config_sha256` from HTTP `run_config` and exercise pre-P1.1 SQLite loading, deduplication and reservation.
- **Review regression tests** — Initial targeted run recorded `5 failed, 3 passed, 12 deselected` in `42.79s` (16 unique configurations, extra null fields, legacy HTTP hash mismatch and two non-callable controls). The final suite checks all four control forms before and during refit and through completion, separate deadlines after search and real outer fit, leakage isolation, reproducibility, fast-path parity, and spawned worker CV through one-time finalization and offline ZIP verification.
- **2026-12-20 reproduction review** — Targeted tests went from `2 failed, 18 deselected` (31.69s) to `2 passed, 18 deselected` (32.73s). Published Dummy and MLP records preserve the experiment tuning policy separately from their public configuration. Reloading all five candidates reproduced the ranking, scores, baseline deltas and ties. A different tuning budget was rejected. All 15 tuning split seeds observed in the classification fixture matched the reloaded folds, manifest and MLflow. Earlier development bundles missing the required `inner_split_seed` were not migrated. Pre-P1.1 untuned runs remain covered.
- **Sequential verification on Windows CPU, Python 3.12.15** — `330 passed, 0 failed, 0 skipped` across the five pytest runs below.
  1. `uv run --locked --no-sync ruff check .` → **passed** (`All checks passed!`).
  2. `uv run --locked --no-sync mypy` → **passed** (`Success: no issues found in 9 source files`).
  3. `git diff --check` → **passed** (exit `0`).
  4. `uv run --locked --no-sync pytest tests/integration/test_nested_tuning.py -q` → **`20 passed, 0 failed, 0 skipped`** (`151.97s`).
  5. `uv run --locked --no-sync pytest tests/unit/test_classical_models.py tests/unit/test_settings.py tests/unit/test_preprocessing.py tests/unit/test_mlp.py tests/unit/test_csv_io.py -q` → **`132 passed, 0 failed, 0 skipped`** (`8.84s`).
  6. `uv run --locked --no-sync pytest tests/integration/test_classical_suite.py -q` → **`7 passed, 0 failed, 0 skipped`** (`48.02s`).
  7. `uv run --locked --no-sync pytest tests/integration/test_api.py tests/integration/test_baseline_cv.py tests/integration/test_cv_protocol.py tests/integration/test_leaderboard.py tests/integration/test_tracking.py tests/integration/test_refit.py tests/integration/test_reproducibility.py tests/integration/test_importance_leakage.py -q` → **`112 passed, 0 failed, 0 skipped`** (`190.20s`).
  8. `uv run --locked --no-sync pytest tests/integration/test_finalization.py -q` → **`59 passed, 0 failed, 0 skipped`** (`118.54s`).
- **Warnings** — Starlette TestClient/httpx and MLflow/SQLAlchemy deprecations. Git reported CRLF to LF normalization for `apps/api/database/repository.py`.
- **Not run in this session:** Full backend `pytest` suite, frontend build (`npm --prefix apps/web run build`), Playwright E2E (`npm --prefix apps/web run test:e2e`), and named demos (`scripts/demo.py`).

### 2026-12-20 — P1.3 trusted local model export and import

- The worker snapshots the training-only refit before requesting holdout access. The final bundle pins the SHA-256 of the JSON model manifest. Save the bytes and trusted `X-ModelArena-SHA256` from authenticated `GET /api/v1/experiments/{experiment_id}/model` separately. Use `ml.training.model_export.import_model(package_bytes, expected_sha256).predict(rows)` in schema order for positive-label probabilities or regression values. Earlier finalizations without a model return 404 and are never rerun.
- **Security boundary:** Export/import uses a closed versioned JSON format without `pickle`/`joblib` deserialization. Provenance metadata and SHA-256 checksums verify integrity for known ModelArena packages and never make pickle files from unknown or untrusted sources safe to load.
- **Independent review fixes (B1, B2, S1, S2, N1):**
  - `B1` covered pure-numeric Ridge targets at `1e10` scale across 4, 11 and 30 numeric features. The second review extended coverage to categorical inputs.
  - `B2`: Verified every artifact declared in `manifest["artifact_sha256"]` (including `model.json` presence, non-symlink path, size cap, and SHA-256) in both `JobRepository.publish_finalization()` and `_try_recover_staged_final_bundle()`, failing closed (`locked_failed`) on corrupt/missing `model.json` while keeping legacy bundles without `model.json` compatible.
  - `S1`: Enforced `[0, 1]` probability bounds in `import_model()` for binary classification `dummy` constants and `random_forest` tree values even with a matching checksum.
  - `S2`: Narrowed estimator types, numpy boolean checks, and numeric guards in `ml/training/model_export.py` so `mypy --follow-imports=silent ml/training/model_export.py` passes with 0 errors.
- RED reproduced B1 (`3 failed` on 4/11/30 pure-numeric `1e10` Ridge parity), S1 (`2 failed` on `-0.1`/`1.5` binary probabilities), and B2 (`2 failed` on corrupt/missing `model.json` publication/recovery).
- First review fixes yielded **223 passed, 0 failed, 0 skipped** on Windows CPU (Python 3.12.15).
  - `test_model_export.py` — `22 passed, 0 failed, 0 skipped` (`41.86s`).
  - `test_mlp.py`, `test_csv_io.py`, `test_preprocessing.py`, `test_reports.py`, `test_api.py` — `104 passed, 0 failed, 0 skipped` (`63.40s`).
  - `test_refit.py`, `test_finalization.py`, `test_holdout_gate.py`, `test_mlp_leakage.py`, `test_importance_leakage.py` — `97 passed, 0 failed, 0 skipped` (`130.52s`).
- Static checks: `uv run --locked --no-sync ruff check .` (`All checks passed!`), `uv run --locked --no-sync mypy` (`Success: no issues found in 9 source files`), and `uv run --locked --no-sync mypy --follow-imports=silent ml/training/model_export.py` (`Success: no issues found in 1 source file`). Starlette/httpx and MLflow/SQLAlchemy emitted deprecation warnings. Full backend suite, frontend build, Playwright E2E, and demos were not run.

### 2026-12-20 — P1.3 second review

- RED reproduced three constant-category Ridge mismatches and an uncaught checksum error in a spawned worker (`4 failed, 4 passed, 19 deselected`).
- B1 preserves F-order for multiple numeric features with zero or one one-hot column. All seven large-target Ridge cases passed at `rtol=0, atol=1e-6`.
- B2 routes rejected bundles through `finish_job()`. Corrupting the staged model before publication made `run_once()` return a failed job with `locked_failed`, no result path, both lease fields cleared and exactly one authorized holdout read.
- Sequential `uv run --locked --no-sync pytest ... -q` runs yielded **264 passed, 0 failed, 0 skipped**. Export/import passed 27 (64.37s), parity/API/reports 104 (69.03s), refit/finalization/leakage 97 (127.37s) and worker lifecycle/spawn 36 (57.17s).
- Ruff, project mypy (9 files) and direct mypy on `model_export.py` passed. Starlette/httpx and MLflow/SQLAlchemy emitted deprecation warnings. Full backend, separate nested tuning, frontend build, Playwright and demos were not rerun.


### 2026-12-20 — P1.4 UCI Bank Marketing mixed-type demo

- **Scope (`main` base `b3f966e`):** Added opt-in offline preparation for `bank-marketing` in `scripts/fetch_examples.py` (bounded HTTPS download of UCI Dataset 222 `bank+marketing.zip#bank.zip/bank-full.csv`, strict 17-column header validation, deterministic semicolon-to-comma UTF-8 export with SHA-256 manifest, `--accept-download` consent required), frozen config `experiments/configs/bank_marketing.json` (15 mixed numeric/categorical features, explicit `excluded_columns: ["duration"]`, `primary_metric: "average_precision"`, `positive_label: "yes"`, `acknowledge_duplicates: true`), and `excluded_columns` contract verification in `scripts/demo.py`. Kept the locked 5-family closed registry (no unapproved model family added to `ml/models/classical.py`).
- **RED → GREEN behavioral tests (`tests/unit/test_demo_scripts.py`):** Initial RED run failed `6 failed, 5 passed` (`5.76s`) on `bank-marketing` config contract, `excluded_columns` overlap rejection, opt-in download refusal, nested ZIP extraction/verification, missing-cache refusal, and missing-excluded-column rejection. GREEN run passed `11 passed, 0 failed, 0 skipped` (`5.55s`).
- **End-to-end offline fetch & demo (`Windows CPU, Python 3.12.15, T=4 / 4 GiB provisional`):**
  1. `uv run --locked python -m scripts.fetch_examples --dataset bank-marketing --accept-download` → **passed** (`13s`; `45,211` rows × `17` columns, `3,706,094` bytes, `raw_sha256: b44507c2...`, `canonical_sha256: ee7bc1e4...`).
  2. `uv run --locked python -m scripts.demo --dataset bank-marketing` → **passed** (`146.701s`; `36,168` train / `9,043` holdout, `stratified_kfold` 5 folds, `duration` verified excluded from training profile/features):
     - CV leaderboard (`average_precision`, maximize): `random_forest` `0.4441 ± 0.0109` (`+0.3271` vs Dummy), `hist_gradient_boosting` `0.4425 ± 0.0129`, `mlp` `0.4315 ± 0.0122` (5 fold curves, early stopping at epochs `7/6/9/9/6`), `logistic` `0.4041 ± 0.0117`, `dummy` `0.1170 ± 0.0001`.
     - One-time holdout (`random_forest`, `9,043` rows): `average_precision = 0.4537`, `roc_auc = 0.8041`, `f1 = 0.2995` (`precision = 0.6942`, `recall = 0.1909`, confusion matrix `[[7896, 89], [856, 202]]`), 4-event audit trail, MLflow + manifest checksums, and verified offline ZIP report (`report_zip_sha256: 9726bf95...`).
- **Sequential verification & static gates (`99 passed, 0 failed, 0 skipped`):**
  1. `uv run --locked --no-sync pytest tests/unit/test_demo_scripts.py tests/unit/test_preprocessing.py tests/unit/test_mlp.py tests/unit/test_csv_io.py -q` → **`80 passed, 0 failed, 0 skipped`** (`8.44s`).
  2. `uv run --locked --no-sync pytest tests/integration/test_api.py -q` → **`19 passed, 0 failed, 0 skipped`** (`27.18s`; Starlette/httpx & MLflow/SQLAlchemy deprecation warnings).
  3. `uv run --locked --no-sync ruff check .` → **passed** (`All checks passed!`).
  4. `uv run --locked --no-sync mypy` → **passed** (`Success: no issues found in 9 source files`).
  5. `git diff --check` → **passed** (exit `0`).
- **Not run in this session:** Full backend `pytest` suite, frontend build (`npm --prefix apps/web run build`), and Playwright E2E (`npm --prefix apps/web run test:e2e`).

<a id="p15"></a>
## 2026-12-20 — P1.5, RandomForest lever A

Owner-approved on `main` at `5cf0a40` plus local changes. Lever B skipped. Each job still has its own spawned execution child. Forests use the frozen `compute_threads` for parallel tree fitting. BLAS and OpenMP stay at one during forest work. Search, folds and preprocessing remain serial. Predictions sum trees in order to keep tuning, validation, permutation importance and final scoring reproducible. The CV manifest records the effective forest width. Benchmark evidence checks that width per fold separately from the exact prediction digest.

### Serial verification on Windows CPU

- RED produced 13 failed, 0 passed, 0 skipped. The first implementation produced 16 passed, 1 failed, 4 deselected (exact regression tuning standard deviation differed by about 7e-17). Ordered scoring produced 17 passed, 0 failed, 4 deselected. The separate RF importance check produced 1 passed, 1 failed, 12 deselected (last-bit drift). Extending ordered scoring to permutations produced 7 passed, 0 failed, 8 deselected. No existing tolerance or equality assertion was relaxed. The new spawn test checks parallel tree fitting and ordered prediction, including permutations.
- Six requested files passed separately as a group (106 passed in 322.83 s) and again in the final full suite. Final counts were 16 classical models, 7 classical suite, 17 worker spawn, 18 reproducibility, 21 nested tuning and 27 model export. Spawned T=2/4/6 tests sampled native pools inside actual tree methods, observed T fit threads, no descendant processes and restored pool settings. Serial vs parallel RF CV met the absolute 1e-6 limit on both tasks.
- `uv run --locked --no-sync pytest -v --tb=short` produced **831 passed, 0 failed, 0 skipped** in 825.19 s. Includes 88 fast-path file cases (32 CSV, 25 MLP, 12 preprocessing, 19 API), 14 importance/leakage, 61 finalization and both local end-to-end flows. Two deprecation warnings came from Starlette/httpx and MLflow/SQLAlchemy.
- Frontend production build passed (Vite 8.08 s, charts chunk size warning). Playwright produced **49 passed, 0 failed, 0 skipped** in 3.1 min. Ruff, project mypy (9 files), `uv lock --check` and `git diff --check` passed.
- OUT-OF-SCOPE — Windows Playwright teardown logged `sqlite3.OperationalError: no such table: worker_lease` after the real monitoring cases on both the full run and the focused rerun (3 passed, 0 failed, 0 skipped in 55.0 s). The existing `monitor.spec.ts` calls an unimported `execSync` in a catch-all block and clears the worker handle before temporary storage cleanup. No frontend changes made.

### Fresh training-only comparison

Used local frozen demo data, five families, five folds, split/model seeds 42, T=4, unchanged dependency lock, Bank `duration` excluded. The local measurement driver ran the demo through CV publication and checksum verification, stopping before finalization. Baseline used a source copy from before the code edits. All baseline jobs ran before the revised jobs, one at a time. Each row shows three valid repetitions, with startup and MLflow included in CV wall time. RF total includes importance. Times in seconds.

| Dataset | RF jobs | CV runs | CV median (IQR) | RF total median | RF fit median | RF score median | RF CV mean |
|---|---:|---|---:|---:|---:|---:|---:|
| California Housing | 1 | 107.320, 103.686, 100.366 | 103.686 (3.477) | 35.741 | 25.476 | 0.377 | RMSE 0.510772995 |
| California Housing | 4 | 87.573, 84.548, 87.069 | 87.069 (1.513) | 18.526 | 8.574 | 0.383 | RMSE 0.510772995 |
| Bank Marketing | 1 | 130.950, 127.248, 133.677 | 130.950 (3.215) | 42.051 | 15.814 | 0.941 | AP 0.444106785 |
| Bank Marketing | 4 | 116.457, 116.438, 115.086 | 116.438 (0.686) | 33.571 | 7.463 | 0.847 | AP 0.444106785 |

Median CV time fell 16.03% on Housing and 11.08% on Bank. RF fit speedups were 2.97x and 2.12x. All recorded splits, RF fold metrics, persisted RF diagnostics including permutation importance, candidate metric summaries and MLP epoch counts matched exactly. Standalone training-only RF refit times (one observation per version) were 6.901 → 2.288 s on Housing and 3.602 → 1.807 s on Bank. Hashes of ordered tree features, thresholds, child indices and values matched for each dataset.

- Across valid trials, maximum sampled CV child RSS was 489.41 MiB, minimum available RAM 7.68 GiB, maximum system CPU p95 69.0%. At two combined loopback probes/s, maximum health and job-status p95 were 12.38 and 21.44 ms, slowest request 318.69 ms, zero failures or missed slots. One additional Bank baseline (120.465 s, slowest request 542.10 ms) missed a probe slot and was retained locally but excluded and repeated. A separate 40,000 × 199 synthetic binary RF fit/predict at T=4 peaked at 527.21 MiB process working set. The 4 GiB child RSS soft cap and T=4 remain provisional.
- Separately ran `scripts.demo` once per dataset in isolated demo homes, with one final evaluation and verified offline ZIP each. Housing completed in **103.985 s**, HGB CV RMSE 0.470147230, holdout RMSE 0.462002108. Bank completed in **138.724 s**, RF CV AP 0.444106785, holdout AP 0.453682989 and ROC-AUC 0.804128784. Earlier full-demo observations were 110.182 s and 146.701 s respectively. The controlled comparison above uses fresh CV times only.
- Raw console logs, isolated benchmark outputs and measurements remain local under ignored `artifacts/p15/`. No runtime data or models added to Git.

<a id="p21"></a>
## 2026-12-20 — P2.1 Observed-Metric Explainer (Rule-Based + Optional Local Ollama)

- **Scope (`main` base `47a35b3`):**
  - Added pure stdlib `ml/evaluation/explainer.py` (zero FastAPI/React/ML/cloud dependencies) consuming strictly persisted CV/profile/split manifests and (only when `finalization_state == "evaluated"`) verified finalization results. Generates 5 deterministic sections (`ranking`, `baseline_delta`, `fold_variance`, `leakage_and_imbalance`, `holdout`), rejects non-training profile partitions, never discloses holdout data prior to finalization (even if a payload is passed), and makes zero network calls by default.
  - Added explicit opt-in loopback-only local Ollama adapter (`LocalLlmConfig`, strictly `http://127.0.0.1` or `http://localhost` with proxy bypass and redirect rejection) with graceful fallback to deterministic rule-based commentary when offline or returning invalid responses.
  - Added read-only service `apps/api/services/explanation.py` and backward-compatible `GET /api/v1/experiments/{experiment_id}/explanation` (`?use_local_llm=false` default) in `apps/api/main.py` without altering any existing `/api/v1` response schemas.
  - Added lazy-loaded UI panel `apps/web/src/features/comparison/ExperimentExplanationPanel.tsx` (`4.53 kB` / `1.79 kB` gzip chunk) wired into `apps/web/src/App.tsx`, `apps/web/src/lib/types.ts`, and `apps/web/src/lib/api.ts`.
- **RED → GREEN & Sequential Verification (Windows CPU, Python 3.12.15):**
  1. RED unit test `tests/unit/test_explainer.py`: failed on missing module (`ModuleNotFoundError`); RED API test `tests/integration/test_api.py -k explanation`: failed on missing route (`KeyError: ('/api/v1/experiments/{experiment_id}/explanation', 'GET')`).
  2. `uv run --locked --no-sync pytest tests/unit/test_explainer.py tests/integration/test_api.py tests/integration/test_leaderboard.py -q` → **`50 passed, 0 failed, 0 skipped`** (`47.36s`; `20` explainer unit + `21` API + `9` leaderboard; Starlette/httpx & MLflow/SQLAlchemy deprecation warnings).
  3. `npm --prefix apps/web run build` → **passed** (`tsc && vite build`, `5.81s`; `ExperimentExplanationPanel` split to `4.53 kB`, initial `index` chunk `85.17 kB`).
  4. `uv run --locked --no-sync ruff check .` → **passed** (`All checks passed!`).
  5. `uv run --locked --no-sync mypy` (`9` files) + `mypy --follow-imports=silent ml/evaluation/explainer.py apps/api/services/explanation.py` (`2` files) → **passed** (`0` issues).
  6. `uv lock --check` → **passed** (`Resolved 113 packages in 1ms`); `git diff --check` → **passed** (exit `0`).
- **Not run in this session:** Full backend `pytest` suite, Playwright E2E (`npm --prefix apps/web run test:e2e`), and named demos (`scripts/demo.py`).

### 2026-12-20 — P2.1 independent review fixes

- Addressed all 2 Blockers, 5 Should Fixes, and 2 Nits from independent review on `main` @ `47a35b3`:
  - **Blocker 1 (holdout metric source):** `_extract_holdout_primary_metric()` now reads exclusively from `metrics.metrics` by primary metric name and preserves `null` + `reason`, never falling back to top-level `primary_score` (which holds the frozen CV mean in production worker payloads).
  - **Blocker 2 (strict local-only Ollama):** Added `validate_local_llm_model()` rejecting cloud-tagged (`:cloud`, `-cloud`, etc.) and registry-pathed models, fail-closed `ollama_no_cloud` check requiring `OLLAMA_NO_CLOUD=1` (`fallback_reason="local_llm_cloud_not_disabled"`) before invoking transport, and rejection of Ollama responses containing `remote_host`/`remote_model`.
  - **Should Fix 1–5 + Nits 1–2:** Evaluated directional shift sign before magnitude across maximize/minimize; replaced full `manifest_json` load with SQLite `json_extract` for `fold_count`/`fold_warning`, projected only aggregate final metrics (stripping `regression_residuals`, `confusion_matrix`, `primary_score`), and reused validated `get_leaderboard()`; differentiated `unselected`, `reserved`/`refitting`/`evaluating`, `retryable_pre_evaluation`, `locked_failed`, `consumed`, and `evaluated` with missing bundle; caught `http.client.HTTPException` (`IncompleteRead`) alongside `URLError`/`TimeoutError`/`OSError`; bound React `ExperimentExplanationPanel` local-LLM opt-in and response identity validation synchronously to `(experimentId, jobId)` and cleared stale commentary on 409/error; expanded unit zero-network guard to block `OpenerDirector.open`, `_open_loopback`, and `socket.create_connection`.
- **RED → GREEN & Sequential Verification (Windows CPU, Python 3.12.15):**
  1. RED unit test `tests/unit/test_explainer.py`: `18 failed, 12 passed` reproducing all findings.
  2. `uv run --locked --no-sync pytest tests/unit/test_explainer.py tests/integration/test_api.py tests/integration/test_leaderboard.py -q` → **`60 passed, 0 failed, 0 skipped`** (`48.53s`; `30` explainer unit + `21` API + `9` leaderboard; Starlette/httpx & MLflow/SQLAlchemy deprecation warnings).
  3. `npm --prefix apps/web run build` → **passed** (`tsc && vite build`, `5.85s`; `ExperimentExplanationPanel` lazy chunk `4.79 kB` / `1.92 kB` gzip).
  4. `npm --prefix apps/web run test:e2e -- tests/e2e/comparison.spec.ts -g "D24a: Mocked Leaderboard Tests"` → **`10 passed, 0 failed, 0 skipped`** (`15.9s`, including new `P2.1` `ExperimentExplanationPanel` 409-clearing, mismatch-rejection, and opt-in-reset test).
  5. `uv run --locked --no-sync ruff check .`, `uv run --locked --no-sync mypy` (`9` files), `uv run --locked --no-sync mypy --follow-imports=silent ml/evaluation/explainer.py apps/api/services/explanation.py` (`2` files), `uv lock --check`, and `git diff --check` → all **passed** (exit `0`).
- **Not run in this session:** Full backend `pytest` suite, real-worker Playwright specs, named demos, and live Ollama daemon inference.

### 2026-12-20 — P2.1 second independent review fixes

- Resolved the remaining Blocker and real-worker Playwright regression on `main` @ `47a35b3`:
  - **Blocker (daemon-side local-only verification):** Replaced API-process `OLLAMA_NO_CLOUD` env check with live loopback daemon verification `_verify_ollama_cloud_disabled()` calling `GET http://<loopback>/api/status` and requiring strict boolean `cloud.disabled is True` **before** sending any `POST /api/generate` prompt. Unavailable, malformed, or cloud-enabled status falls back deterministically to `rule_based` with zero `POST /api/generate` traffic.
  - **Should Fix (real-worker Playwright route allowlists):** Added `GET /api/v1/experiments/{id}/explanation` to `allowedApiRegexes` in `(T2) REAL` and `(R1) REAL` of `apps/web/tests/e2e/comparison.spec.ts` while keeping all holdout/finalization prohibitions and asserting `use_local_llm=true` is never sent by default.
- **RED → GREEN & Sequential Verification (Windows CPU, Python 3.12.15):**
  1. RED unit test `tests/unit/test_explainer.py`: `13 failed, 21 passed` (`0.38s`) reproducing missing `GET /api/status` check.
  2. `uv run --locked --no-sync pytest tests/unit/test_explainer.py tests/integration/test_api.py tests/integration/test_leaderboard.py -q` → **`64 passed, 0 failed, 0 skipped`** (`47.47s`; `34` explainer unit + `21` API + `9` leaderboard; Starlette/httpx & MLflow/SQLAlchemy deprecation warnings).
  3. `npm --prefix apps/web run build` → **passed** (`tsc && vite build`, `5.57s`; `ExperimentExplanationPanel` lazy chunk `4.83 kB` / `1.93 kB` gzip).
  4. `npm --prefix apps/web run test:e2e -- tests/e2e/comparison.spec.ts` → **`13 passed, 0 failed, 0 skipped`** (`41.3s`; `10` mocked + `3` real-worker tests including `(T2) REAL` and `(R1) REAL`).
  5. `uv run --locked --no-sync ruff check .`, `uv run --locked --no-sync mypy` (`9` files), `uv run --locked --no-sync mypy --follow-imports=silent ml/evaluation/explainer.py apps/api/services/explanation.py` (`2` files), `uv lock --check`, and `git diff --check` → all **passed** (exit `0`).
- **Not run in this session:** Full backend `pytest` suite, Playwright specs outside `comparison.spec.ts`, named demos, and live Ollama daemon inference.

<a id="p22"></a>
## 2026-12-20 — P2.2 advanced experiment protocols

- Tested on Windows CPU, `main` at `5c3e196` plus local changes. Initial RED cases exposed missing multiclass support and SQLite protocol metadata. Further negative tests caught acceptance of insufficient temporal history for tuning and a non-normalized forest leaf. Both now fail closed.
- Sequential `uv run --locked --no-sync pytest … -q` results for the requested files, in order, were `test_splits.py` 59, `test_metrics.py` 38, `test_preprocessing.py` 12, `test_mlp.py` 25, `test_classical_models.py` 20, `test_retention.py` 42, `test_api.py` 21, `test_reproducibility.py` 19 and `test_advanced_protocols.py` 7. **243 passed, 0 failed, 0 skipped**.
- Additional sequential runs covered portable export (33), CSV, validation, profile, importance and explainer (125), baseline, data flow, CV, refit and leakage (77), nested tuning (21) and multiclass worker/finalization cases (4 selected, 95 deselected). **260 passed, 0 failed, 0 skipped**. Dependency warnings came from Starlette/httpx and MLflow/SQLAlchemy.
- Verified group separation, strict time ordering, actual fold-local preprocessor fit IDs, validation-only importance and rejection without random fallback. Spawned workers ran all five families and finalized grouped logistic and temporal CPU MLP. Reimported predictions reproduced holdout log loss within `1e-6`. SQLite v1–v8 fixtures migrated to v9 with jobs and scope records preserved. Default binary and regression config, manifest and payload digests matched the baseline at seeds 42 and 71.
- `ruff check .`, `mypy` (9 core files), `uv lock --check` and `git diff --check` passed. UI unchanged. Frontend build, Playwright, full backend suite and named demos were not run.

<a id="v100-1"></a>
## 2026-12-20 — V100-1 public packaging & v1.0.0 release verification

- Tested on Windows 11 CPU (AMD Ryzen 5 5500U 6C/12T, 15.33 GiB RAM, Python 3.12, `uv 0.13.5`, Node/npm), `main` at `7c29c06` plus local changes.
- **Packaging & CLI entrypoint:**
  - Added stdlib-only `modelarena` console script (`apps/cli.py`, registered under `[project.scripts]` in `pyproject.toml`) dispatching lazily to `run`, `server`, `worker`, `demo`, and `fetch-examples` without eager heavy ML imports.
  - Updated `pyproject.toml` to `version = "1.0.0"`, PEP 639 SPDX `license = "MIT"` / `license-files = ["LICENSE"]`, `setuptools>=77.0` (`setuptools.build_meta`), explicit `[tool.setuptools.packages.find]`, `[tool.uv] package = true`, and `MANIFEST.in`; synced `uv.lock` (`modelarena` `0.1.0` → `1.0.0` editable, zero third-party dependency changes) and aligned `apps/web/package.json` + `apps/web/package-lock.json` to `1.0.0`.
- **Sequential release verification gate (all run one at a time):**
  1. `uv lock --check`: **passed** (`Resolved 113 packages in 1ms`).
  2. `uv build`: **passed** (zero warnings) producing:
     - `dist/modelarena-1.0.0-py3-none-any.whl`: `69` files, `246,218` bytes, `0` forbidden paths/extensions (`apps/`, `ml/`, `scripts/`, `modelarena-1.0.0.dist-info/` including `entry_points.txt` and `licenses/LICENSE`).
     - `dist/modelarena-1.0.0.tar.gz`: `79` files, `232,445` bytes, `0` forbidden paths/extensions (excludes `data/`, `artifacts/`, `mlruns/`, `apps/web/`, `tests/`, `dist/`, `.venv/`, `*.db`, `*.sqlite*`, `*.csv`, `*.zip`).
  3. `uv run --locked --no-sync ruff check .` & `uv run --locked --no-sync mypy`: **passed** (`All checks passed!`; `Success: no issues found in 10 source files`).
  4. `uv run --locked --no-sync pytest tests/unit/test_cli.py -q`: **`11 passed, 0 failed, 0 skipped`** (`0.52s`).
  5. `uv run --locked --no-sync pytest -q`: **`912 passed, 0 failed, 0 skipped`** in `925.72s` (`0:15:25`; `2` upstream Starlette/httpx and MLflow/SQLAlchemy deprecation warnings).
  6. `npm --prefix apps/web run build`: **passed** (`modelarena-web@1.0.0`, `tsc && vite build`, `built in 7.74s`, total `13s`; initial JS chunk `85.21 kB` / `23.09 kB` gzip; `ExperimentExplanationPanel` `4.83 kB`).
  7. `npm --prefix apps/web run test:e2e`: **`50 passed, 0 failed, 0 skipped`** in `3.2m` (`3m13s`, 1 Chromium worker; includes real-worker comparison, finalization, jobs, monitor, and upload specs).
  8. Real end-to-end demos via `uv run --locked --no-sync modelarena demo --dataset <name>` (`T=4` / `4 GiB` provisional):
     - `breast-cancer` (`569 × 31`, `f1`): **passed** (`35.514s` wall / `37s` CLI); CV winner `logistic` `0.9808 ± 0.0086` vs Dummy `0.7703` (`+0.2106`); holdout (`114` rows) `F1 = 0.9861`, `ROC-AUC = 0.9954`, `AP = 0.9971`, confusion matrix `[[41, 1], [1, 71]]`; verified offline ZIP (`70b66103...`) + MLflow + manifest checksums.
     - `california-housing` (`20,640 × 9`, `rmse`): **passed** (`101.937s` wall / `1m44s` CLI); CV winner `hist_gradient_boosting` `0.4701 ± 0.0105` vs Dummy `1.1564` (`0.6863` gain; `random_forest = 0.5108`, `mlp = 0.5344`, `ridge = 0.7226`); holdout (`4,128` rows) `RMSE = 0.4620`, `MAE = 0.3074`, `R² = 0.8371`, `2,000` bounded residual pairs; verified offline ZIP (`102303ce...`) + MLflow + manifest checksums.
     - `bank-marketing` (`45,211 × 17`, `duration` excluded, `average_precision`): **passed** (`136.615s` wall / `2m18s` CLI); CV winner `random_forest` `0.4441 ± 0.0109` vs Dummy `0.1170 ± 0.0001` (`+0.3271`; `hist_gradient_boosting = 0.4425`, `mlp = 0.4315`, `logistic = 0.4041`); holdout (`9,043` rows) `AP = 0.4537`, `ROC-AUC = 0.8041`, `F1 = 0.2995`, confusion matrix `[[7896, 89], [856, 202]]`; verified offline ZIP (`146878f7...`) + MLflow + manifest checksums.
  9. `git diff --check` & Git hygiene: **passed** (`0` whitespace/conflict issues, `dist/` verified gitignored via `git check-ignore -v dist`, `0` tracked files under `data/`, `artifacts/`, `dist/`, `mlruns/`, `*.db`, or `*.sqlite*`).
- **Release decision (`v1.0.0`):** All release gates passed (`962` automated tests with `0` failures and `0` skips, clean wheel/sdist build, and all three named demos verified). Ready for owner commit, tag `v1.0.0`, and publication.
