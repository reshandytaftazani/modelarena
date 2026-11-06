# Codex instructions — ModelArena

## Order of authority

1. `docs/PROJECT_[SPEC.md](http://SPEC.md)` — product requirements. Read it completely before proposing work.
2. `docs/IMPLEMENTATION_[PLAN.md](http://PLAN.md)` — the CURRENT STATUS block at the top, then the current day's tasks. Dated owner decisions override older text; superseded text is marked historical.
3. `docs/[ARCHITECTURE.md](http://ARCHITECTURE.md)`, then this file. If sources conflict or are unclear, stop, name the conflict and propose a decision. Never silently pick a side and never discard a P0 requirement.

## Current phase

Planning is finished and implementation is approved and in progress. Work only on the task(s) the owner names, taken from the plan. Do not start later days, later gates or P2 work early, and do not reorder the schedule.

## Scope discipline (anti-drift, anti-overengineering)

- Before the first edit, state in three lines: the task id, the files you will touch, and its acceptance test. If a file outside the task's listed paths needs to change, ask first.
- Make the smallest change that satisfies the acceptance test or the finding. When two solutions are both correct, choose the one with the smaller diff.
- Do not add features, flags, configuration, abstractions, dependencies, retries, extra logging, recovery paths or "hardening" unless a failing test or a P0/P1 requirement demands it. No refactors, renames or formatting sweeps.
- Prefer the standard library and existing helpers over new modules or classes.
- A problem outside the current task gets one line labelled `OUT-OF-SCOPE` in your report. Do not fix it.
- Do not reopen decisions already recorded in the plan's decision log or in a dated owner decision.

## Stop and ask

Stop and ask the owner, instead of continuing, when any of these happens:

- a task exceeds its estimate by 50%;
- the same test still fails after two genuinely different fix attempts;
- the fix needs a change to a design, protocol, public interface or the plan;
- the work seems to need a new subsystem or more than five files outside the task's list. Report what you tried, the evidence, the options with their cost, and one recommendation. A decision is worth more than more code.

## Review loops

- Fixing review findings works from a closed list. New concerns become `OUT-OF-SCOPE` notes for the next review, not new blocking requirements.
- Do not grow an evidence or test matrix beyond what the finding needs.
- Prove a safety property at the boundary the owner approved. Document what lies outside that boundary instead of building enforcement for every conceivable bypass.

## Verification honesty

Do not claim a task passed, finished or is accepted without test output from this session. Say "not run" when it was not run. Show failures with their full output. Never edit a test to make it pass unless it is provably wrong, and then show the proof.

## Git and file safety

- Never run `git restore`, `checkout`, `reset`, `stash`, `clean`, `rebase`, a force push, or delete files or branches unless the owner explicitly asks.
- Do not commit or push unless asked.
- Before the first edit, report `git branch --show-current` and `git status --short`. After editing, show `git diff --stat`.
- Edit files in place. Never rewrite a file from memory. If expected content is missing, stop and report.

## Docs hygiene

Record status in one place: the CURRENT STATUS block in `IMPLEMENTATION_[PLAN.md](http://PLAN.md)` plus a short dated entry in `docs/[VALIDATION.md](http://VALIDATION.md)`. Update the existing block instead of adding new banners, and mark replaced text as historical. Do not create new documents unless asked. Keep entries short and do not restate earlier entries.

## Technical priorities

1. No test-set leakage, including preprocessing, tuning and MLP early stopping.
2. Reproducible, audited experiments and clear metrics.
3. CPU-friendly resource bounds and failure recovery.
4. Correct tests before polish.
5. Minimal complexity and no paid AI provider dependencies.

## Engineering rules

Use typed interfaces, deterministic seeds where supported, dependency locking, meaningful logging, unit/integration tests and concise docs. Never run training on the FastAPI request thread. Never load untrusted serialized models. Never introduce cloud or paid LLM requirements. Keep user data and artifacts out of Git.

## Commands (Windows)

Run tests with `uv run --locked --no-sync pytest ...`, one suite at a time, never in parallel.

## If asked to plan

Only then: write `docs/[ARCHITECTURE.md](http://ARCHITECTURE.md)` and `docs/IMPLEMENTATION_[PLAN.md](http://PLAN.md)` (28-day schedule, ordered small tasks with dependencies, file paths, acceptance tests, commands, estimates, risks, decision log, P0/P1/P2 gates), end with open questions, and ask for approval before implementing.
