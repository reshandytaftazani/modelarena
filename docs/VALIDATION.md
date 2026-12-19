# Validation Evidence — ModelArena

*(Complete historical logs from 2026-10-22 through 2026-11-19 are preserved in Git history, local branch `archive/g3-admission`, and local gitignored `docs/archive/`.)*

## Accepted Milestones Summary

| Milestone / Task | Status | Key Evidence |
|---|---|---|
| Days 1–7 (**G1**) | **Passed** | Locked Windows CPU env, CSV validation, training-only profiling, immutable splits/folds, fold-local preprocessing & guards, metrics, Dummy CV, SQLite queue (`4b3ca13`). |
| Days 8–14 (**G2**) | **Passed** | Spawned Windows worker, cancellation/restart reconciliation, 4 classical families × 2 tasks, comparable CV, local MLflow, FastAPI v1, durable holdout reservation (`446 passed`, `0 skips`). |
| Days 15–20 | **Accepted** | CPU MLP + inner early stopping, per-fold curves, hard fold watchdog, full-train refit (`c183294`), one-time holdout gate (`5b96a86`), offline ZIP report (`c7241d3`), deterministic replay (`max dev 0.0`) & 3-seed study (`7e45317`). |
| `D21-W` | **Accepted** | Application worker decoupled from OS-level host admission (`059f18d`). |
| Days 22–25 (`D22`–`D25b`) | **Accepted** | React/TS/Tailwind/Recharts dashboard, upload/config/profile, job monitoring, CV leaderboard & charts, final evaluation & report UI (`5d7bb73`), confirmed cross-store deletion with minimal keyed tombstone (`151c823`). |
| Light G3 cleanup & test unification | **Verified locally (2026-12-19)** | See entry below. |
| `L-G3` / `D26` / `D27` / `D28 (G4)` | **Pending** | Next ordered tasks in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). |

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
