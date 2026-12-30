# Agent Instructions — ModelArena

## Order of authority

1. `docs/PROJECT_SPEC.md` — product requirements and P0 Definition of Done.
2. `docs/IMPLEMENTATION_PLAN.md` — `CURRENT STATUS` at the top, Decision Log, and the remaining ordered tasks. Dated owner decisions override older text.
3. Use the local `ARCHITECTURE.md` in `docs/` when available. For fresh clones, see the [Architecture Overview](docs/ARCHITECTURE_OVERVIEW.md) for module boundaries, leakage rules, and worker/finalization contracts.
4. This file (`AGENTS.md`).

If sources conflict or are unclear, stop, name the conflict, and ask the owner. Never discard a P0 requirement silently.

## Current phase & scope

- **MVP v0.1.0 (`Gate G4 PASS`, 2026-12-19; optimized & parity-hardened @ `3422330`):** Days 1–28 (core ML, classical & PyTorch CPU MLP CV, finalization, complete deletion, Light G3 benchmark, named demos, full regression, 3-terminal release verification, CPU/I/O/UI optimization, and fast-path parity hardening) are complete and verified.
- **Retired subsystem (removed from `main`; preserved on local branch `archive/g3-admission` `302593c`):** OS-level Windows Host Admission (`admission*.py`, `provision_admission.py`, `tests/legacy_admission/`, `docs/archive/`). Per the 2026-12-19 owner decision, ModelArena uses **Light G3** (local SQLite/file locking for single-user execution). Do not reintroduce OS-level host admission.
- **Post-G4 execution plan (`v0.1.x` → `v0.2.0` → `v1.0.0`):** **v1.0.0 complete & verified (2026-12-20)** — all Stages 1–3 (`V01X-1`–`V01X-3`, `P1.1`–`P1.5`, `P2.1`–`P2.2`, `V100-1`) are complete in `docs/IMPLEMENTATION_PLAN.md`. Always read **Post-G4 Context Steering & Anti-Hallucination Guardrails** first, preserve all fast-path parity tests, and execute future changes strictly **one task at a time** on owner request.

## Workflow (keep it straight and simple)

1. Read `docs/IMPLEMENTATION_PLAN.md` (`CURRENT STATUS` + your task) and the relevant code.
2. Check `git branch --show-current` and `git status --short`.
3. State your task ID, target files, and acceptance test before editing.
4. Implement the smallest clean change with behavioral tests (RED/GREEN).
5. Run the owning tests yourself and report raw results honestly.
6. Update the task checkbox and `CURRENT STATUS` in `docs/IMPLEMENTATION_PLAN.md`, plus a short dated entry in `docs/VALIDATION.md`.

## Scope discipline (anti-drift, anti-overengineering)

- Make the smallest change that satisfies the acceptance test or P0 requirement. When two solutions are both correct, pick the smaller diff.
- Do not add features, flags, abstractions, dependencies, retries, or new subsystems unless a failing test or P0 requirement demands it.
- Prefer the standard library and existing helpers over new modules or classes.
- Note any issue outside the current task as one `OUT-OF-SCOPE` line; do not fix it unasked.
- Do not reopen decisions already recorded in the Decision Log.

## Stop and ask

Stop and ask the owner when:
- the same test still fails after two genuinely different fix attempts;
- a fix requires changing a P0 requirement, public API contract, or recorded owner decision;
- the work appears to need a new subsystem or >5 files outside the task's scope.

## Verification honesty

- Never claim a task passed, finished, or is accepted without fresh test output from this session.
- Say "not run" when not run. Show failures with full output.
- Never weaken or edit a test to make it pass unless it is provably stale/wrong, and explain why.

## Git and file safety

- Never run `git restore`, `checkout`, `reset`, `stash`, `clean`, `rebase`, force push, or delete files/branches unless the owner explicitly asks.
- Do not commit or push unless asked.
- Edit files in place and show `git diff --stat` when done.

## Technical priorities

1. **No test-set leakage** — fold-local preprocessing, tuning, and MLP early stopping; holdout untouched until one-time finalization.
2. **Reproducible, audited experiments** — deterministic seeds, persisted split/fold identities, clear metrics and null reasons.
3. **CPU-friendly local execution** — single active training job, bounded threads/RAM, clean cancellation and failure recovery.
4. **Correct tests before polish.**
5. **Minimal complexity** — no paid AI/cloud dependencies, no untrusted serialized model loading, no user data or artifacts in Git.

## Standard commands (Windows PowerShell)

Run heavy test suites one at a time (never in parallel) to respect the 4 GiB system RAM headroom:

- Backend unit + integration tests: `uv run --locked --no-sync pytest`
- Single test file: `uv run --locked --no-sync pytest tests/unit/test_benchmark.py -q`
- Frontend production build: `npm --prefix apps/web run build`
- Frontend Playwright E2E: `npm --prefix apps/web run test:e2e`
- Local runtime (3 terminals):
  - API: `uv run --locked python -m apps.api.server`
  - Worker: `uv run --locked python -m apps.api.workers.runner`
  - Web UI: `npm --prefix apps/web run dev -- --host 127.0.0.1`
