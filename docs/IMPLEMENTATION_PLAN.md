# ModelArena Implementation Plan

> **CURRENT STATUS — 2026-12-19 (G4 PASS — LOCAL RELEASE VERIFIED & OPTIMIZED)**
> - **Gate G4: PASS (2026-12-19).** All P0 requirements (P0.1–P0.13) and Definition of Done criteria in `docs/PROJECT_SPEC.md` are complete and verified on Windows CPU. Following post-G4 cleanup, performance optimization, and redundant-test consolidation: **`711` backend `pytest` passed** (`9m32s`, `0` skips), frontend build passed (`84.58 kB` initial JS chunk), **`49` Playwright E2E passed** (`3.2m`, `0` skips), both real demos passed with identical scores (`breast-cancer` `28.5s`, `california-housing` `110.2s` / `1.85x` faster), alongside the 27-trial Light G3 CPU benchmark, 5-minute 3-terminal Windows live check, offline ZIPs, and Git hygiene verification.
> - **Decision (2026-12-19): Light G3 adopted; OS-level Host Admission retired.** Uncommitted G3-2 OS-admission work was safely archived on branch `archive/g3-admission` (`302593c`), and historical Day-21 admission docs/logs were moved to `docs/archive/` and `tests/legacy_admission/`.
> - **Completed & accepted:** Days 1–28 (`G1`, `G2`, Light `G3`, `D26`, `D27`, `D28` / **G4 PASS**).
> - **Resource defaults:** `T=4` compute threads and `4 GiB` child RSS soft cap remain conservatively labelled **provisional** per `scripts/benchmark_policy.py` (27-trial `L-G3b` observed peak RSS `396.65 MiB`, min avail RAM `7.70 GiB`, max API p95 `51.79 ms`; `D28a` 5-minute 3-terminal live check observed API p95 `16.92 ms`, UI p95 `3.93 ms`, min avail RAM `7.73 GiB`, peak worker tree RSS `785.55 MiB`).
> - **Next up:** Local MVP release is complete. Optional P1/P2 backlog items below may begin only on owner request.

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

## P1 / P2 Backlog & Extensibility Roadmap (Post-G4)

ModelArena's architecture is intentionally modular so post-MVP features can be added incrementally without weakening any P0 leakage or reproducibility invariant:

| Phase | Planned Capability | Primary Extension Point |
|---|---|---|
| **P1.1** | Nested `RandomizedSearchCV` (`<= 12` configs/model, strictly inner-fold) | `ml/models/classical.py` (typed search spaces) + `ml/training/cv.py` + `ml/contracts.py` (`RunConfig`) |
| **P1.2** | Validation-only permutation feature importance | `ml/evaluation/` (outer-validation folds only, never holdout) + `apps/api/workers/execute.py` |
| **P1.3** | Trusted local model export/import (versioned schema + SHA-256, no unsafe pickle) | `ml/training/refit.py` (`TrustedModel`) + `ml/tracking/manifest.py` + `apps/api/services/reports.py` |
| **P1.4** | Additional classical/tabular model families & UCI Bank Marketing example | `ml/models/classical.py` (`classical_families` / `make_classical`) + `scripts/fetch_examples.py` |
| **P1.5** | Optional speed levers (if owner approves contract changes) | `RandomForest n_jobs=T` (`ml/models/classical.py` + `ml/training/cv.py`) or warm reusable execution worker |
| **P2.1** | Rule-based or optional local-LLM observed-metric explanation (no paid APIs) | New pure explanation module consuming persisted CV/finalization manifests only |
| **P2.2** | Multiclass / grouped / temporal splitting protocols | `ml/contracts.py` (`TaskType`) + `ml/data/splits.py` + `ml/evaluation/metrics.py` + `apps/api/database/schema.py` (forward SQLite migration) |

New frontend tabs and charts follow the feature-sliced pattern under `apps/web/src/features/` with `React.lazy` code splitting and shared E2E fixtures in `apps/web/tests/e2e/helpers.ts`.
