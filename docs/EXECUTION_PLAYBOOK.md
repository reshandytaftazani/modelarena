# ModelArena — Execution Playbook: Day 21 to completion, Days 23–28, models, prompts and debugging

> **Date:** 2026-11-07. **Extends** `docs/SUPERVISOR_PLAN.md` (sections 4–5 there are superseded by this file).
> **Authority order:** `docs/PROJECT_SPEC.md` → `docs/IMPLEMENTATION_PLAN.md` (CURRENT STATUS + Decision Log) → `docs/ARCHITECTURE.md` → `AGENTS.md` → this file. If this file conflicts with a recorded owner decision, the Decision Log wins; report the conflict.
> **Hours are estimates, not measurements.** Anything marked **[OWNER]** needs an explicit owner decision first. Model labels are user-provided names, not verified provider IDs or a measured capability comparison.
>
> **Status as of 2026-11-08:** D22 (a, b, fix) accepted. **L0 done** (UI standardized to English, commit `a606847`; O1 resolved). **D21-W accepted**: independent review verdict `D21-W ACCEPT`; W2 is commit `059f18d` (tags `w2-base`, `w2-pre-review`); regression evidence: four isolated admission invocations 118/138/56/102 passed, `test_local_runtime.py` 9 passed, real-worker test 5/5, Path 2 = 33 failures that all match the known-failures register in `docs/VALIDATION.md` (~line 3601). The application worker now runs real jobs on Windows; collector/benchmark remain fail-closed. **Re-coupling debt:** before any G3 collector batch while application jobs exist, those jobs must be re-coupled to admission or proven idle by a written procedure. **Next:** record the decision in the Decision Log (docs-only session), then D23a.

## 1. How to use this file

1. Work **one task at a time, in the order of section 3**. Do not start a task whose dependency is not done.
2. For each task: paste the **shared header** (SH-G for GPT sessions, SH-F for Gemini), then the **task prompt** from sections 5–7. Use a session already set to the model and effort listed for that task.
3. The **implementer never accepts its own work.** Review runs in a fresh session, preferably on the *other* model family (rules in section 2).
4. When anything fails, follow **section 8 (debugging)** before asking anyone for help. Paste the failure report that section 8 defines.
5. The **owner commits** and records milestone tags. After every file copy, verify size or a marker string; uncommitted work has been lost in this project before.

## 2. Models, effort levels and assignment rules

**Effort scale used below:** Medium / High / XHigh — map to your tool's setting names. The plan's own defaults are *Gemini 3.8 Flash High* (main implementer) and *6.1 Terra XHigh* (safety-critical implementation and milestone review). *6.1 Sol* is not in the plan's ownership matrix; it has been used in this project as the Codex supervisor, read-only analyst, reviewer and remediator. Its assignments below are **proposals** to record in the Decision Log (O7).

| Model | Effort | Use for | Do **not** use for |
|---|---|---|---|
| **Gemini 3.8 Flash** | High (Medium for pure string/doc edits) | Frontend days (D22–D25a), Playwright e2e, README/docs edits, running specified demos and regression commands, routine fixes that stay inside a task's file list | Admission/ownership, leakage, refit, holdout/finalization boundaries, deletion/retention, publication integrity, resource limits, any G3/G4 decision |
| **6.1 Sol** | High; **XHigh** for reviews and for scoping that decides a boundary | Supervision, read-only scoping, cross-reviews, failure triage, evidence/instrumentation engineering (equal-work audit, comparability), `VALIDATION.md` entries, routine backend fixes outside safety boundaries | Final G3/G4 decisions; the sole review of its own work |
| **6.1 Terra** | XHigh (always) | Admission/authority/ownership code, D21-W implementation, D25b deletion/retention, holdout/finalization/leakage issues, G3 decision, final release audit and G4 decision | Routine UI work (wasteful) |

**Rules**

1. **Implementer ≠ reviewer.** Flash work → reviewed by Sol (Terra for D25a finalization UI, as the plan requires). Terra work → reviewed by Sol XHigh. Sol work on safety-adjacent code → reviewed by Terra XHigh. Different model families reduce correlated blind spots.
2. **Flash never decides a safety boundary.** If a task touches one, Flash captures a reproduction and hands off to Terra.
3. **Observed track record in this project (use it to calibrate trust, not as a benchmark):** Flash twice missed things it did not search for itself (a hard-coded illustrative chart that a keyword search missed; an unvalidated `?api=` URL). Sol's scoping missed two admission-coupling points (`supervisor.py:273`, `repository.py:47`) that a repository-wide search found. Therefore: **every scoping or classification result is cross-checked with a grep by the supervisor, and every Flash UI result gets a search for fake data and a token-handling review.**
4. No model may weaken an acceptance test, skip a critical case, raise a cap, or waive a P0 criterion to get a pass.
5. Prompt format: **Gemini** uses the owner's three sections (GOAL / CONSTRAINTS & REQUIREMENTS / AUTONOMOUS VERIFICATION). GPT prompts use SH-G plus the task block.

## 3. Execution order and checkpoints

```
BL0  full-suite baseline (owner)                           ── DONE (superseded by the two-path protocol, section 4)
L0   UI language unification (Flash Medium)               ── DONE (a606847)
W1→W2→W3  D21-W: application worker runnable on Windows    ── DONE, `D21-W ACCEPT` (059f18d)
BT   known-failures register and test hygiene (Sol High)  ── next, short (card in section 5)
D23a → D23b → D24a → D24b → D25a (+ review)                 (Flash High; Terra reviews D25a)
          └── C3 checkpoint after D24: choose D21-G3 path (Full / Light / Abandon)  [OWNER]
D25b  deletion/retention                                    (Terra XHigh → Sol XHigh review)
G3-1 … G3-7  D21-G3 measurement (Full path)                 (see section 6)
D26a → D26b → D27a → D27b → D28a → D28b                     (Flash High; Terra owns D28 audit and G4)
```

D23a needs no worker and may start right after L0. D23b onward needs D21-W. D26a needs the Housing cache (H0) and the G3 outcome (measured settings, or the documented provisional label).

| Checkpoint | After | Output |
|---|---|---|
| C1 | W1 | Classification table approved by owner |
| C2 | W3 | D21-W accepted; Decision Log records decoupling and the re-coupling debt |
| C3 | D24b | Owner picks Full / Light / Abandon for D21-G3; plan wording revised (section 9) |
| C4 | before D26a | H0 done, D21-W done, G3 outcome known |
| C5 | D27b | Full regression recorded; release audit may start |

### Hours (estimates; GPT's 35–71 h for G3 is itself unmeasured)

| Block | Hours |
|---|---:|
| BL0 + L0 | 1–1.5 (+ unattended suite runtime) |
| D21-W (W1–W3) | 5–10 |
| D23–D25 (7.5 h tasks + reviews) | ≈ 9.5 |
| D21-G3 Full (G3-1…G3-7, incl. original D21a/D21b 2.5 h) | ≈ 36–73 |
| D26–D28 | 7.5 |
| **Total, Full path** | **≈ 59–101 h → about 20–50 working days at 2–3 h/day** |
| Total, Abandon path (no G3 measurement, documented provisional T=4 / 4 GiB) | ≈ 23–28 h → about 8–14 days |
| Total, Light path | scoped at C3; between the two |

The owner records actual hours per task from now on; the supervisor re-baselines the calendar at every checkpoint and reports it plainly. Add per full regression: about 44 minutes of unattended runtime (two-path protocol, section 4), plus Playwright e2e.

## 4. Shared headers (paste first)

### SH-G — for Sol and Terra sessions

```text
Follow AGENTS.md and the shared execution contract in docs/IMPLEMENTATION_PLAN.md ("Model ownership and ready-to-use
prompts — Days 17–28"). Authority order: PROJECT_SPEC -> plan CURRENT STATUS + Decision Log -> ARCHITECTURE ->
AGENTS.md -> docs/EXECUTION_PLAYBOOK.md.

PHASE 0 (report before any edit): git branch --show-current; git status --short; git log --oneline -5; git tag.
Stop if the tree is dirty unless the task says otherwise. Then state in three lines: task id, files you will touch,
acceptance test.

RULES: smallest change that satisfies the acceptance test; no new flags, abstractions, dependencies, retries or
"hardening" unless a failing test or a P0/P1 requirement demands it; one problem, one fix; an issue outside the task is
one line labelled OUT-OF-SCOPE and is not fixed; never reopen a Decision Log entry; review work uses a CLOSED finding list.
FORBIDDEN: git restore/checkout/reset/stash/clean/rebase, deleting files, commit, push. Edit in place; never rewrite a
file from memory; if expected content is missing, stop and report.
HONESTY: no "passed/done" without raw output from this session; say "not run" when not run; show failures in full;
never edit a test to make it pass unless it is provably wrong (show the proof). Classify every failure as
environment / flaky / real bug / spec conflict, with evidence. Calling a failure OUT-OF-SCOPE needs owner agreement.
STOP AND ASK when: >150% of the estimate; the same failure survives two genuinely different fix attempts; the fix needs a
design, protocol, interface or plan change; a new subsystem seems needed; >5 files outside the list. Report what you tried,
evidence, options with cost, one recommendation.
REPORT: Phase 0 output, task statement, changed paths, raw verification output, git diff --stat, findings split into
PROVEN vs SUSPECTED (file:line), and a last line "<TASK> READY FOR REVIEW" or "<TASK> BLOCKED".
```

### SH-F — for Gemini sessions (goes at the top of CONSTRAINTS & REQUIREMENTS; the task block supplies the rest)

```text
STANDING CONSTRAINTS (apply to every task)
- Follow AGENTS.md. Read the plan section named in the task and the backend code it uses. Never invent endpoints, fields,
  schemas, auth schemes or types; write "NOT FOUND" when something is absent. List the backend routes you use with file:line
  before coding.
- Dependencies: only what the task allows (already in apps/web/package.json: react, react-dom, typescript, vite, tailwindcss,
  shadcn/ui helpers clsx + tailwind-merge + lucide-react, @playwright/test; recharts is allowed only in D24b). No router, state
  library, axios or UI kit. Lockfile stays locked.
- UI text language: English. No performance, thread or hardware claims. No fabricated, illustrative or hard-coded metrics.
  Server error messages are shown as-is. The session token lives in memory only: never localStorage/sessionStorage and never
  in the URL; only non-secret IDs may live in the URL hash. API base URL accepts only http(s)://localhost or 127.0.0.1.
- FROZEN (read allowed, edit forbidden): apps/api/workers/admission*.py, scripts/benchmark*.py, tests/admission_support.py,
  tests/integration/test_admission_*.py, tests/unit/test_admission*.py, docs/DAY21_*. Do not change the backend unless the task
  says so. Forbidden: git restore/checkout/reset/stash/clean; commit.
- Start only if `git status --short` is clean. Stop and report at 150% of the estimate or after two different failed fixes.

STANDING VERIFICATION (run it yourself, paste raw output, never summarize)
- npm --prefix apps/web ci ; npm --prefix apps/web run build.
- The task's e2e command THREE times consecutively; every case passes every time.
- Isolation: tests use a temporary MODELARENA_HOME under %TEMP%; record Count and Maximum LastWriteTime of ALL files in
  %LOCALAPPDATA%\ModelArena before and after (must be unchanged).
- Search src/ and tests/ for fake data and claims: ILLUSTRATIVE|mock|fake|dummy|sample|thread|faster|speed|recharts (outside D24b)
  and report every hit with a justification.
- Endpoint-to-route proof (file:line) for every API call in new code; package.json diff; `git status --short` and
  `git diff --stat` showing changes only under apps/web; frozen folders untouched; no leftover processes or ports.
- Final line: "<TASK> READY FOR REVIEW" or "<TASK> BLOCKED".
```

### Standard regression protocol (two paths) — replaces any single `pytest tests/unit tests/integration` run

Six test files assert `no_ml()` (`tests/admission_support.py`): the pytest *process* must not already contain `numpy`, `sklearn`, `torch` or `mlflow`. In one full-suite process they fail by test order, although they pass in their own process (proved: the same test passes alone and fails after `import numpy` in the same interpreter). Therefore run them separately. Nothing else heavy may run, memory minimum is sampled, and the real-worker test needs about 4 GiB of reserve free (the worker refuses to start a fit below it).

**Path 1 — isolated admission invocations (expected 118 / 138 / 56 / 102 passed):**
```
uv run --locked --no-sync pytest tests/unit/test_admission_context.py tests/integration/test_admission_local_fencing.py tests/unit/test_process_job.py -q
uv run --locked --no-sync pytest tests/integration/test_admission_launchers.py tests/integration/test_admission_crash_ordering.py -q
uv run --locked --no-sync pytest tests/unit/test_admission.py -q
uv run --locked --no-sync pytest tests/integration/test_host_admission.py -q
```
**Path 2 — everything else (expected 778 passed + the 33 registered failures, about 31 minutes):**
```
uv run --locked --no-sync pytest tests/unit tests/integration -q -p no:cacheprovider --ignore=tests/unit/test_admission.py --ignore=tests/unit/test_admission_context.py --ignore=tests/unit/test_process_job.py --ignore=tests/integration/test_admission_launchers.py --ignore=tests/integration/test_admission_crash_ordering.py --ignore=tests/integration/test_admission_local_fencing.py
```
A full regression costs about 44 minutes (12.5 + 31) before Playwright e2e. The only failures allowed in Path 2 are the 33 in the known-failures register (31 in `tests/unit/test_benchmark.py`, 2 in `tests/integration/test_worker_spawn.py`: collector real-CLI tests that cannot pass until a production authority exists). Any other failure is reported by name; none is classified out-of-scope without owner agreement.

**Review prerequisites:** a reviewer prompt that requires a clean tree stops on a dirty one. Before review: commit, tag the base and head (`w?-base`, `w?-pre-review`), confirm `git status --short` is empty and `git diff --stat <base> <head>` shows only the intended files.

## 5. Task cards — Phases A to C

Each card: **Model/effort · Reviewer · Estimate · Depends**, then the prompt. Paste SH-G or SH-F first.

### BL0 — full-suite baseline — DONE

Completed during W2 (one single-process run: 227 failed / 896 passed, of which about 190 were `no_ml` order-dependence and 33 the known collector tests). Superseded by the two-path protocol in section 4. For any later full regression use that protocol, not a single `pytest tests/unit tests/integration`.

### L0 — UI language unification — DONE (`a606847`)

**Flash Medium · reviewer Sol High · 0.75 h · depends on O1**

```text
1. GOAL
- Make all user-visible text in apps/web one language: English. Strings only; no behavior change.

2. CONSTRAINTS & REQUIREMENTS
- (SH-F applies.) Change labels, buttons, messages, placeholders, aria-labels, titles and every string that
  apps/web/tests/e2e/upload.spec.ts asserts. Element ids (#upload-button etc.) stay. Server error text is shown as-is.
- Forbidden: i18n library, translation files, refactors, features, dependency changes. Estimate 45 min; stop at 70.

3. AUTONOMOUS VERIFICATION
- (SH-F standing verification.) Plus: search src/ and tests/ for common words of the NOT-chosen language and paste the
  hits; none may remain in UI text (code comments are allowed). All 7 e2e tests pass three times.
- Final line: "L0 READY FOR REVIEW" or "L0 BLOCKED".
```

### W1 — D21-W stage 1: classify every Windows-forced admission coupling (read-only)

**Terra XHigh · reviewer: supervisor grep cross-check, then owner approval (C1) · 1–2 h · depends on BL0**

```text
(SH-G.) TASK W1 — READ-ONLY. Owner decision (2026-11-07): the APPLICATION worker is decoupled from host admission;
collector/benchmark stay fail-closed. Day 21/G3 stays frozen.

Known facts (verified by reading code; confirm each by execution or grep, do not trust this list as complete):
- python -m apps.api.workers.runner on Windows calls production_preflight() (runner.py:20-22), which raises
  Blocked("PRODUCTION_UNQUALIFIED") because Admission.for_production() has no authority. The test
  tests/integration/test_local_runtime.py::test_worker_once_entrypoint_starts_and_unregisters_on_windows fails with
  assert 1 == 0. tests/integration/test_admission_launchers.py:76-92 expects the runner to refuse.
- Windows-forced coupling points found so far: runner.py:20-22; supervisor.py:143, 195, 273 (_publish), 374; execute.py:152;
  apps/api/database/repository.py:47 (execution_mutation raises Blocked("ADMISSION_REQUIRED") on Windows when no
  execution_context). Methods decorated with @execution_mutation (13): reserve_collector, release_collector, claim_next,
  record_child, reconcile_worker, heartbeat, record_work_progress, record_progress, finish_job, start_evaluation,
  consume_fixture_authorization, consume_holdout_authorization, publish_finalization.
- scripts/benchmark.py (lines ~130, 138, 1417-1748, 2290-2292) is the collector side and must NOT change.

DELIVERABLE (one page, no edits): a table of EVERY Windows-forced admission point you can find (grep os.name == "nt",
sys.platform, require_context, production_preflight, ADMISSION_REQUIRED, PRODUCTION_UNQUALIFIED across apps/ and scripts/):
file:line | what it forces | class: APPLICATION or COLLECTOR-ONLY | proposed treatment | reason (file:line).
For the 13 decorated methods give one row each. COLLECTOR-ONLY methods must keep requiring admission. Also list the tests
that assert the old behavior (names) and which must change, with the reason. State the re-coupling debt: what must be true
before any G3 collector batch runs while application jobs exist.
STOP at the end and wait for owner approval. Time-box 2 h.
```

### W2 — D21-W stage 2: implement the approved table

**Terra XHigh · reviewer Sol XHigh (W3) · 3–6 h (stop at 9 h) · depends on C1**

```text
(SH-G.) TASK W2. Implement exactly the owner-approved W1 table, nothing else. The application worker runs on Windows
without a production authority; collector/benchmark entry points still refuse unconditionally.

FORBIDDEN additionally: any fabricated or "test-like" authority, automatic bootstrap, new flag/switch, change to
scripts/benchmark.py, change to a COLLECTOR-ONLY row, weakening an assertion that protects the collector.
TESTS: update only tests the approved table lists, justify each. Add (a) a Windows test where runner --once runs under a
temporary absolute MODELARENA_HOME and completes one queued fixture experiment; (b) a test that the collector/benchmark
entry points still refuse; (c) a test that every COLLECTOR-ONLY decorated method still raises without a context.
VERIFY (raw output, sequential): tests/integration/test_local_runtime.py; tests/integration/test_admission_launchers.py;
the four P2 suites (last reported 115/137/56/102, list every intentionally changed assertion); full baseline before vs
after (BL0 file vs new run). Re-run any test that was ever flaky five times.
Record the re-coupling debt in your report. Estimate 3-6 h; stop at 9 h.
```

### W3 — D21-W independent review

**Sol XHigh (fresh session) · 1–2 h · depends on W2**

```text
(SH-G.) TASK W3 — INDEPENDENT REVIEW, READ-ONLY. Finding list is CLOSED to the approved W1 table and the W2 diff
(git diff <base>..HEAD; the owner gives <base>). Judge: (1) every APPLICATION point in the table is handled and no other
Windows-forced point remains (grep it yourself); (2) every COLLECTOR-ONLY point and benchmark entry still refuses
(show test output); (3) no fabricated authority, new flag or unrelated change; (4) each changed or removed test is
justified; (5) BL0 baseline vs new run: no new failure; (6) the re-coupling debt is stated.
Run: test_local_runtime.py, test_admission_launchers.py, the four P2 suites, then repeat the worker test 5 times.
Output: table per criterion (MET/PARTIAL/NOT MET + file:line or raw output), PROVEN vs SUSPECTED findings, and one line
"D21-W ACCEPT" or "D21-W CHANGES REQUIRED" (blockers only from criteria 1-6).
```

### BT — known-failures register and test hygiene

**Sol High · reviewer Terra XHigh only if a safety test is touched · 1–2 h · depends on W3 ACCEPT** (run once, then maintained at every checkpoint)

```text
(SH-G.) TASK BT. Docs and test-hygiene only; no product code. (1) Make `docs/VALIDATION.md` the single known-failures register:
for each of the 33 collector tests give name, observed cause (ADMISSION_REQUIRED / PRIVATE_CHANNEL_REQUIRED /
PRODUCTION_UNQUALIFIED / marker missing = inferred), evidence level (run on day21-frozen / identical source / inference),
and resolution (G3-x if the Full path is chosen at C3; rewrite or retire with owner approval if Abandon). (2) Apply the
owner-approved wording for the two-path regression to the Decision Log, plan task text (D21b, D27b) and README — use the
text from the supervisor, change nothing else. (3) Propose, do not apply, two test-hygiene fixes: replace the sys.settrace
scaffold in tests/integration/test_worker_spawn.py (~line 230) by `caught.value.__context__`; capture subprocess stderr /
future exceptions for the two inferred cases. Show git diff --stat and finish with "BT READY FOR REVIEW".
```

### D23a — experiment configuration and enqueue

**Flash High · reviewer Sol High · 1.25 h · depends on L0** (no worker needed)

```text
1. GOAL
- D23a only: a page that, for a configured dataset, lets the user choose the primary metric (direction preselected from the
  task), bounded model options/seeds/defaults, shows resource warnings, and enqueues an immutable experiment.

2. CONSTRAINTS & REQUIREMENTS
- (SH-F applies.) Read apps/api/main.py: POST /api/v1/experiments (:367, ExperimentInput: configuration_id, primary_metric,
  model_seed), POST /api/v1/experiments/{id}/jobs (:379, QueueInput: idempotency_key), GET /health (:314, field "worker").
  Find where allowed metrics/directions/limits are validated in the backend and use THOSE values; do not invent options.
- Immutable: after enqueue, changing the metric in the UI must not rewrite an existing result. Double-click yields ONE job
  (disable the control and reuse one idempotency key per user intent). Infeasible settings cannot be queued.
- Worker offline is shown honestly from /health; jobs may stay "queued". No ETA, no fabricated progress.
- Keep experiment/configuration/job IDs in memory and in the URL hash (non-secret); never the token.
- Add tests/e2e/jobs.spec.ts (reuse the existing harness: temporary MODELARENA_HOME, own API process, teardown of the process
  tree). Cases: changed metric does not rewrite an existing result; double-click -> one job; invalid feasibility cannot
  queue; worker-offline state is shown. Estimate 1.25 h; stop at 1.9 h.

3. AUTONOMOUS VERIFICATION
- (SH-F standing verification.) E2E command: npm --prefix apps/web run test:e2e -- jobs.spec.ts (three consecutive runs;
  the earlier upload.spec.ts must still pass).
- Final line: "D23a READY FOR REVIEW" or "D23a BLOCKED".
```

### D23b — job monitoring, cancel, retry

**Flash High · reviewer Sol High · 1.25 h · depends on D21-W accepted and D23a**

```text
1. GOAL
- D23b only: poll a job's stage/fold/epoch, persistent cancel, views for queued/interrupted/failed/completed, explicit retry.

2. CONSTRAINTS & REQUIREMENTS
- (SH-F applies.) Read main.py: GET /api/v1/jobs/{id} (:387, JobResponse: state, cancel_requested, stage, heartbeat_at,
  safe_error, progress...), POST .../cancel (:391; the body MUST be empty, a body returns 422 unexpected_body),
  POST .../retry (:403; QueueInput idempotency_key). Use the real field names from the code.
- Never start training from a component lifecycle effect. No fabricated ETA. Polling stops at a terminal state; an API
  error or disconnect shows a usable reconnect state. A page refresh reconstructs state from the IDs in the URL hash (the user
  re-enters the token).
- The e2e harness must now ALSO start the real worker (read README.md and tests/integration/test_local_runtime.py for the
  exact start command) under the same temporary MODELARENA_HOME, and tear down both process trees. Use the smallest fixture
  that satisfies the cases; do not change caps or ML policy to make a test faster. Record the measured runtime.
- Cases (extend jobs.spec.ts): refresh reconstructs state; cancel stops polling at the terminal result; no fabricated ETA;
  API error/reconnect usable. Estimate 1.25 h; stop at 1.9 h.

3. AUTONOMOUS VERIFICATION
- (SH-F standing verification.) E2E: npm --prefix apps/web run test:e2e -- jobs.spec.ts three times. Also show that no
  python/node process or port is left behind (Get-CimInstance Win32_Process for apps.api; Get-NetTCPConnection for ports used).
- Final line: "D23b READY FOR REVIEW" or "D23b BLOCKED".
```

### D24a — CV-only leaderboard

**Flash High · reviewer Sol High · 1.25 h · depends on D23b**

```text
1. GOAL
- D24a only: a CV-only leaderboard (mean/std, direction, improvement over baseline, complete vs failed candidates, timing).

2. CONSTRAINTS & REQUIREMENTS
- (SH-F applies.) Read main.py: GET /api/v1/experiments/{id}/leaderboard (:411; Leaderboard: ranked, unranked, partition,
  direction...) and GET /api/v1/candidates/{id} (:415). Display what the backend returns; never re-rank, and never rank by
  holdout. Null/failed reasons are readable. Candidates with incompatible splits are never combined.
- Add tests/e2e/comparison.spec.ts using a real completed fixture experiment (real worker, smallest fixture). Cases: order
  equals the backend order; no holdout ranking; null reasons readable; incompatible splits not combined. Estimate 1.25 h.

3. AUTONOMOUS VERIFICATION
- (SH-F standing verification.) npm --prefix apps/web run test:e2e -- comparison.spec.ts three times.
- Final line: "D24a READY FOR REVIEW" or "D24a BLOCKED".
```

### D24b — diagnostics and charts

**Flash High · reviewer Sol High · 1.25 h · depends on D24a** (first legitimate use of Recharts)

```text
1. GOAL
- D24b only: per-fold train/validation loss curves; binary confusion/ROC/PR or regression residual/prediction plots; short
  explanations of CV vs holdout and seed variability. Real data from the backend only.

2. CONSTRAINTS & REQUIREMENTS
- (SH-F applies; recharts is allowed in this task.) Read the CandidateResponse model and its fold/diagnostic fields; use the
  real names. Cap the number of plotted points; no chart polish beyond usability.
- Folds are labeled separately; axes and units are accessible; "AP" (average precision) is named correctly; empty or failed
  curves show an honest state; every chart has a keyboard/table equivalent.
- Cases in comparison.spec.ts: folds labeled separately; axes/units accessible; AP named correctly; empty/failed state;
  keyboard/table equivalent. Estimate 1.25 h.

3. AUTONOMOUS VERIFICATION
- (SH-F standing verification.) npm --prefix apps/web run test:e2e -- comparison.spec.ts three times. Report bundle size
  before/after. The search for fake data must show NO hard-coded series.
- Final line: "D24b READY FOR REVIEW" or "D24b BLOCKED".
```

### D25a — finalization UI and report download

**Flash High · reviewer Terra XHigh (plan requires Terra for this review) · 1.25 h · depends on D24b**

```text
1. GOAL
- D25a only: explicit final-selection acknowledgement, frozen candidate summary, pre-access retry vs post-start lock states,
  final confusion/residual diagnostics, and a real report download.

2. CONSTRAINTS & REQUIREMENTS
- (SH-F applies.) Read main.py: POST /api/v1/experiments/{id}/finalization (:420; candidate_id, expected_digest, acknowledge,
  idempotency_key), GET same path (:457), POST .../finalization/retry (:461), GET .../report (:470; zip). Use real fields.
- Repeated clicks must never re-evaluate (one idempotency key per intent, disabled control). A pre-start retry cannot switch
  the selection. After the post-start lock there is NO retry action. The final result never replaces the CV ordering.
- ZIP check without a new dependency: assert the download event, the PK\x03\x04 header, and list it offline via
  `uv run python -m zipfile -l <file>` from the test.
- Add tests/e2e/finalization.spec.ts with the plan's five cases. This is a consumed-holdout flow: the harness uses a
  fresh temporary home per run and never reuses a finalized scope. Estimate 1.25 h.

3. AUTONOMOUS VERIFICATION
- (SH-F standing verification.) npm --prefix apps/web run test:e2e -- finalization.spec.ts three times.
- Final line: "D25a READY FOR REVIEW" or "D25a BLOCKED".
```

Reviewer prompt (Terra XHigh, fresh session):

```text
(SH-G.) TASK D25a-REVIEW — READ-ONLY. Closed list: does the finalization UI respect the backend safety states?
Check with code and raw test output: (1) repeated clicks never reevaluate; (2) pre-start retry cannot switch the selection;
(3) post-start lock exposes no retry; (4) the final result never replaces the CV ordering; (5) the downloaded ZIP is a real
zip; (6) no holdout data is displayed or requested outside the finalization routes; (7) token handling unchanged.
Output a per-criterion table and one line "D25a ACCEPT" or "D25a CHANGES REQUIRED".
```

### D25b — complete deletion and retention (backend)

**Terra XHigh · reviewer Sol XHigh · 1.25 h plus fixes (stop at 3 h) · depends on D25a**

```text
(SH-G.) TASK D25b — implement complete deletion per the plan: explain the retained keyed tombstone before deletion; purge
raw and derived rows, models/predictions/reports, MLflow artifact and run metadata, and identifying application records/logs.
Read docs/ARCHITECTURE.md retention sections, apps/api/main.py deletion routes (:338, :345) and the existing retention code.
Acceptance: uv run pytest tests/integration/test_retention.py -q — inspect EVERY controlled store after success; no raw data
remains; only minimal HMAC/version/lock state remains for reserved or evaluated scopes; unreserved scopes leave no
tombstone; a locked-file failure stays pending; repeated cleanup is safe; a matching re-upload keeps the lock.
Risk gate: confirm that the pinned MLflow (mlflow==3.17.2) supports the purge you need. If it does not, report BLOCKED;
never mark soft deletion as complete. Do not weaken any retention assertion. Estimate 1.25 h plus fixes; stop at 3 h.
```

Reviewer (Sol XHigh): closed list = the acceptance bullets above; independently inspect each controlled store listing and run `test_retention.py` three times.

## 6. D21-G3 to completion (Full path) — work packages G3-1 … G3-7

Runs only if the owner chooses **Full** at C3. Entry condition: D21-W accepted. Scope source: GPT's 13-item remaining-work list (items 2–13), grouped into packages. **Items 2, 3, 4 and 8 need an elevated, owner-run setup step (ProgramData, HKLM marker, ACLs) [OWNER, O8]: the model writes the script and instructions, the owner runs it elevated; a model never runs elevated commands itself.** Cross-session evidence (item 8) needs a second Windows session; the owner performs the operator steps.

Read for every G3 package: `docs/DAY21_ADMISSION_PROTOCOL.md`, `docs/DAY21_P2_PLAN.md`, `docs/DAY21_P2_CONTRACT.md`, `docs/DAY21_SESSION_HANDOFF.md`, `docs/ARCHITECTURE.md` §10, `docs/VALIDATION.md` (latest entries). Key code: `apps/api/workers/admission.py` (`for_production`, ~627), `admission_context.py`, `scripts/benchmark.py` (~2290–2358 CLI, ~1748–1754 unconditional refusal), `scripts/benchmark_policy.py`.

| Package | Content (GPT item) | Implementer | Reviewer | Hours |
|---|---|---|---|---:|
| G3-1 | Production authority provisioning and home/database enrollment (2, 3) | Terra XHigh | Sol XHigh | 11–22 |
| G3-2 | Boot source/validation, Windows qualification, legacy inventory/disposition, interval evidence, collector/full-CLI launcher wiring (4, 5) | Terra XHigh | Sol XHigh | 8–16 |
| G3-3 | Real OS evidence, synthetic full-collector orchestration, bounded waits, regression suites, native-fit cancel proof (8, 9, 10, 11) | Sol XHigh | Terra XHigh | 6–12 |
| G3-4 | Independent Stage 1 readiness review (12a) | — | cross-review (below) | 1–3 |
| G3-5 | Stage 2 comparability and worker→audit evidence (6, 7) | Sol XHigh | Terra XHigh | 7–14 |
| G3-6 | Stage 2 review and reviewed change to the unconditional collector refusal; batch-gate checklist (12b, 13 prep) | Terra XHigh | Sol XHigh | 2–5 |
| G3-7 | Batch run, analysis, D21b regression/usability, G3 decision (original D21a/D21b) | Flash High executes; Terra XHigh decides | Sol XHigh monitors | ≈ 2.5 focused + runtime |

Order: G3-1 → G3-2 → G3-3 → G3-4 → G3-5 → G3-6 → G3-7. Split any package that passes 12 h into two sessions with their own acceptance.

### G3-1 — production authority and enrollment

**Terra XHigh · Sol XHigh review · 11–22 h in two sessions (G3-1a authority 8–16 h, G3-1b enrollment 3–6 h)**

```text
(SH-G.) TASK G3-1a, then G3-1b (separate sessions, separate acceptance). Goal: Admission.for_production() obtains a real,
validated production authority instead of an empty one.
G3-1a: ProgramData authority directory, HKLM marker, manifest and genesis witness, ACLs, validation of loss/replacement,
SQLite/sidecar access WITHOUT elevation at runtime. G3-1b: enrollment of the application home/database, identity/schema
binding, whole-home blocker check, and the decision on API/worker v7/v8 coexistence before activation.
Constraints: every elevated action is a script plus instructions for the OWNER; you never run one. Fail closed on every
ambiguity. No automatic repair of ambiguous ownership (P3 stays unimplemented). The collector refusal in
scripts/benchmark.py stays untouched in this task. The application worker path decoupled in D21-W stays decoupled.
Acceptance: unit and integration tests for each validation branch (missing, replaced, wrong ACL, wrong SID, stale genesis,
unenrolled home), raw output; the four P2 suites and test_local_runtime.py stay green. Stop and ask at 150% or on any
change to the accepted P2 contract.
```

### G3-2 — boot qualification, inventory, launcher wiring

**Terra XHigh · Sol XHigh review · 8–16 h**

```text
(SH-G.) TASK G3-2. Implement: production boot source and validation; qualification of this Windows target; inventory and
disposition of legacy ownership (retained locks) without automatic repair; control of launch sources; interval evidence and
its observation; wiring of the production launcher into ExecutionContext for the COLLECTOR/full CLI (acquire, local claim,
release; scripts/benchmark.py ~2290-2358). Keep the unconditional refusal at ~1748-1754 in place.
Constraints: no new subsystem; reuse existing admission primitives; every unclear state blocks. Operator steps (reboot,
interval observation) are written as numbered instructions for the OWNER.
Acceptance: tests per branch with raw output; four P2 suites and test_local_runtime.py green; a collector dry run that
reaches the refusal for the intended reason only. Stop at 150%.
```

### G3-3 — OS evidence, orchestration, regression, cancellation

**Sol XHigh · Terra XHigh review · 6–12 h**

```text
(SH-G.) TASK G3-3. Produce real-OS and orchestration evidence: Global namespace, ACLs, same-SID cross-session, unenrolled
principal refusal, contention and real identity/access failures (operator performs the second-session steps); synthetic
full-collector orchestration with bounded waits, lock order, crash/cleanup/probe timeout and NO next trial under
uncertainty (scripts/benchmark.py ~1691-1754); real regression suites for ML, tracking, repository, lifecycle and
finalization transport; native-fit cancellation proven for both heartbeats (reaches fitting, honors the deadline, exits, no
publication; previous attempt stopped under RAM pressure — close other applications, do not change caps).
Acceptance: raw output per bullet, each flaky-prone test repeated five times, skips = 0 for critical tests, full baseline
equal to or better than BL0. Closed scope; defects found in G3-1/G3-2 are reported, not fixed here.
```

### G3-4 — independent Stage 1 review

Two fresh sessions: **Sol XHigh** reviews the Terra-written G3-1/G3-2; **Terra XHigh** reviews the Sol-written G3-3.

```text
(SH-G.) TASK G3-4 — READ-ONLY REVIEW. Closed list: the acceptance bullets of the packages you review, plus
docs/DAY21_P2_CONTRACT.md. For each bullet: MET/PARTIAL/NOT MET with file:line or raw test output. Run the owning suites
sequentially and repeat race-prone tests five times. Find real holes (race, TOCTOU, uncovered crash cut, handle leak, release
while a descendant lives) with a concrete scenario; otherwise label DUGAAN/SUSPECTED. Check for unnecessary code. End with
"STAGE 1 ACCEPT" or "STAGE 1 CHANGES REQUIRED" (blockers only from the closed list).
```

### G3-5 — Stage 2 comparability and worker→audit evidence

**Sol XHigh · Terra XHigh review · 7–14 h** — this is the part whose absence got the first run rejected (invented p95, hard-coded desktop figures, a 0.5 s settling window instead of the protocol's 30 s, no workload identity).

```text
(SH-G.) TASK G3-5. Make the benchmark's evidence real and comparable: actual data/task/schema, effective preprocessing and
fit, model, split/fold/inner split, predictions and coverage, metrics and provenance; observe parameters and count work on
the ACTUAL optimizer.step() (not initial/final snapshots or a batch callback; see scripts/benchmark_policy.py ~113 and
the MLP loop ~151); worker->audit tests for the three workloads including mutation, missing fields, leakage and unequal work;
measure instrumentation overhead on a separate fixture, consistent across thread counts.
Hard rule: NO value may be hard-coded, derived from another measured value, or substituted by a fixture. Every measured
field must come from real instrumentation and carry the workload identity. A missing measurement stays missing.
Acceptance: uv run pytest tests/unit/test_benchmark_policy.py -q plus the new owning tests, raw output; mutation tests fail
the audit. Do NOT run the 27-trial batch and do not touch the collector refusal.
```

### G3-6 — Stage 2 review and the reviewed guard change

**Terra XHigh · Sol XHigh review · 2–5 h**

```text
(SH-G.) TASK G3-6. (1) Independently review G3-5 against its acceptance bullets (closed list). (2) Prepare, but do not
apply without owner approval, the reviewed change that lets the collector proceed past the unconditional refusal
(scripts/benchmark.py ~1748-1754): an authorization flag alone must NOT open it; list the exact conditions (Stage 1 ACCEPT,
Stage 2 ACCEPT, prepared offline Housing cache, headroom, idle API baseline, per-T desktop observation, AC power,
background load, settling period, serial-batch authorization). (3) Produce the owner's batch-gate checklist (GPT item 13).
Output: review table, the guard-change diff proposal with tests, and "STAGE 2 ACCEPT" / "CHANGES REQUIRED".
```

### G3-7 — batch, analysis and the G3 decision

**Flash High executes (owner at the keyboard for operator steps) · Sol XHigh monitors · Terra XHigh decides**

```text
1. GOAL
- Execute exactly the plan's D21a and D21b with real measurements, retain every failure, and prepare evidence for the G3 decision.

2. CONSTRAINTS & REQUIREMENTS
- Read docs/IMPLEMENTATION_PLAN.md D21a/D21b and docs/ARCHITECTURE.md §10 first. Run only: uv run pytest
  tests/unit/test_benchmark_policy.py -q ; uv run python -m scripts.benchmark --stage full --threads 2 4 6 --repetitions 3 ;
  then uv run pytest tests/unit tests/integration -q and the D21b usability/regression checks at the selected T and RSS cap.
- Preconditions the OWNER confirms before you start: Stage 1 and Stage 2 ACCEPT, guard change applied by an approved diff,
  prepared offline Housing cache (never fetched here), AC power, no background load, idle API baseline, serial-batch
  authorization. If any is missing: report BLOCKED. Do not fetch, substitute a workload or fixture, or read holdout.
- 27 measured trials (3 workloads x 3 thread counts x 3 repetitions), rotate order, protocol settling period between
  trials, at most two extra repeats per noisy cell, keep every failure. No assumed T=4 winner; apply the policy's lower-thread
  and gain rules; justify the memory margin; no automatic cap increase. Several elapsed hours across sessions are allowed;
  all existing caps remain.
- Never edit numbers, rerun to improve a result, or tune on holdout outcomes.

3. AUTONOMOUS VERIFICATION
- Paste raw command output; write the measured table (medians, IQR, RSS, CPU, latency, config) and the selection rationale into
  docs/VALIDATION.md; list unresolved limits. Final line: "G3-7 READY FOR DECISION" or "G3-7 BLOCKED".
```

Terra XHigh decision prompt: *"(SH-G.) READ-ONLY. Using only the recorded evidence, decide G3: PASS / BLOCKED / PROVISIONAL with the reason for each criterion in the plan's D21a/D21b text (usable API/desktop, full comparison evidence, selected T and RSS cap, regression at the selected setting). Missing measurements stay missing; you may not waive P0 criteria."*

### If the owner chooses Abandon or Light at C3

- **Abandon:** record the decision; keep T=4 / 4 GiB as documented, unmeasured defaults; G3 stays BLOCKED; revise D26a, D28a and G4 wording (section 9). G3-1…G3-7 do not run.
- **Light** (needs explicit owner approval, Terra scoping and independent review; it relaxes the Stage 1 gate): keep G3-5 and G3-7 in full, replace G3-1…G3-3 with a reviewed lighter qualification. The measurement bar does not drop: real instrumentation, equal-work audit, no fabricated numbers.

## 7. Phase E — Days 26–28

### D26a — real demos

**Flash High executes · evidence inspected in the D28 audit · 1.5 h plus recorded runtime · depends on H0, D21-W, C4**

```text
1. GOAL
- D26a only: run both real named demos end to end and record the evidence.

2. CONSTRAINTS & REQUIREMENTS
- (SH-F applies.) Read the plan's D26a and the README setup commands. Prerequisite: an authorized, prepared California
  Housing cache. If it is missing, report BLOCKED. Never download Housing implicitly. The only fetch command is the
  separately authorized `uv run python -m scripts.fetch_examples --dataset california-housing --accept-download`, which the
  OWNER runs.
- Run: `uv run python -m scripts.demo --dataset breast-cancer` and `uv run python -m scripts.demo --dataset california-housing`
  (real default full suite per task, five folds, MLP curves, MLflow/manifest/checksums, final refit, one-time holdout and
  report). Settings: the G3-selected T and RSS cap, or — if G3 is not completed — T=4 / 4 GiB labelled "provisional, unmeasured".
- Freeze configs before finalization; never tune using holdout outcomes; never rerun a consumed holdout. Do not substitute
  fixtures for real demos. Report scores exactly as recorded; if the baseline is not beaten by the selected primary CV
  metric, say so (no tuning to win). Record the runtime.

3. AUTONOMOUS VERIFICATION
- Paste raw output, per-demo CV table, baseline vs selected scores, manifest/checksum listing, report path, and the holdout
  consumption record. Final line: "D26a READY FOR REVIEW" or "D26a BLOCKED".
```

### D26b — fixture end-to-end and Windows docs

**Flash High · reviewer Sol High · 1 h · depends on D26a**

```text
1. GOAL
- D26b only: tests/e2e/test_local_flow.py passes for both task fixtures through the full UI/API workflow; README setup lists only
  commands verified on Windows.

2. CONSTRAINTS & REQUIREMENTS
- (SH-F applies.) Workflow: upload -> configure -> train -> monitor -> compare -> inspect -> freeze -> final evaluate -> report.
  Separate offline cache preparation in the README; list known limits and the educational protocol. Never assert a baseline win
  without recorded scores. Mark README checkboxes complete only for items implemented and tested. Estimate 1 h.

3. AUTONOMOUS VERIFICATION
- `uv run pytest tests/e2e/test_local_flow.py -q` three times, raw output. Each README command executed once on this machine
  with its result pasted. Final line: "D26b READY FOR REVIEW" or "D26b BLOCKED".
```

### D27a / D27b — reserve and full regression

**Flash High for routine work; Terra XHigh owns safety-critical remediation and reviews the regression evidence · 1.5 h + 1 h**

```text
1. GOAL
- D27a: repair the highest-priority failing criterion (leakage, worker, evaluation, tracking, deletion or demo) with a
  regression test, or, if nothing fails, inspect split/fold manifests and finalization audit and run an adversarial native-fit
  cancel/restart on Windows. D27b: full regression evidence.

2. CONSTRAINTS & REQUIREMENTS
- (SH-F applies; GPT sessions use SH-G.) No stretch features or visual redesign. For leakage, refit, holdout gate, stale-worker
  ownership, publication integrity or deletion issues: capture a reproduction and hand off to Terra; do not redesign.
- Never weaken a test or relax a cap.

3. AUTONOMOUS VERIFICATION
- Raw output of: uv run pytest tests/unit tests/integration tests/e2e -q ; npm --prefix apps/web run build ;
  npm --prefix apps/web run test:e2e. Record environment, counts, and skips = 0 for critical tests. If blocked, name the test or
  data and request a schedule extension. Final line: "D27 READY FOR REVIEW" or "D27 BLOCKED".
```

### D28a / D28b — release verification, G4

**Flash High prepares · Terra XHigh owns the final audit and the G4 decision · 1.5 h + 1 h**

```text
1. GOAL
- D28a: fresh locked-environment setup check; Windows three-terminal start/stop; offline cached examples; report inspection;
  no untracked user artifacts or secrets; no mandatory external service. D28b: publish the local evidence summary and limitations.

2. CONSTRAINTS & REQUIREMENTS
- (SH-F applies.) Training-only workloads; never reevaluate a consumed holdout. Latency/headroom and the five-minute usability
  check run with the real dashboard while training at the selected T, or at the labelled provisional T=4 if G3 was not completed.
  Any resource-setting change requires the affected regression/benchmark checks. Mark only implemented-and-tested README items.
  Record actual effort, performance, tolerances and unresolved blockers. Do not call it released, and do not quietly drop a P0.

3. AUTONOMOUS VERIFICATION
- Raw output for each check; a table of all thirteen P0 features and the Definition-of-Done items with the evidence for each.
  Final line: "D28 READY FOR AUDIT" or "D28 BLOCKED".
```

Terra XHigh audit prompt: *"(SH-G.) READ-ONLY. Final release audit. Verify, from recorded raw evidence and your own reruns where cheap, all thirteen P0 requirements and every Definition-of-Done item. State G4 PASS or G4 BLOCKED with a per-item table; if blocked, list exact remaining tasks and the time extension for owner approval. You may not waive a P0 or accept a fixture as real evidence."*

## 8. Debugging playbook

### 8.1 Escalation ladder

| Level | Who | When | Limit |
|---|---|---|---|
| 0 | The executing model | Any failure | Two genuinely different fix attempts, using 8.2 |
| 1 | **Sol High** triage (fresh session) | After level 0 fails, or a failure is unexplained | Classify, minimal repro, proposed smallest fix; may fix non-safety code inside the task's file list |
| 2 | **Terra XHigh** | The failure touches admission, ownership, leakage, holdout, refit, deletion or publication | Safety-boundary fixes only |
| 3 | Owner | The fix needs a design, protocol, interface, plan, dependency or cap change | Decision recorded in the Decision Log |

Flash never changes a test expectation in a safety area, never raises a timeout blindly, and never skips a test to make a run green.

### 8.2 Universal protocol

1. **Capture** the full failing output (not a summary), the exact command, `git status --short`, and the environment line (Python, Node, npm, OS).
2. **Classify**: *environment* (missing browser, port in use, wrong folder, memory pressure), *flaky* (passes sometimes), *real bug*, or *spec/test conflict* (two tests demand opposite behavior). Run the failing test alone, then its module, then the suite, to see whether it depends on order or shared state.
3. **Reproduce minimally** (one test, one command). Repeat it 5–10 times to learn whether it is deterministic.
4. **Hypothesize with evidence**: write at most two hypotheses, each with the file:line or output that supports it and a cheap check that would refute it. Do not fix before one hypothesis survives a check.
5. **Fix minimally** and add a **regression test that fails on the old code and passes on the new** (prove both on this machine). Example: the closed-pipe test failed with `BrokenPipeError` on the old `_receive` and passed after the fix.
6. **Verify by repetition**: the failing test 10×, then its suite, then the owning suites sequentially. One green run is not evidence.
7. **Record** what failed, the cause, the fix, and the evidence in `docs/VALIDATION.md`. If two different attempts fail, stop and escalate with the report below.

### 8.3 Failure report (paste this when escalating)

```text
TASK / COMMAND:
OBSERVED (full output, last 60 lines at least):
EXPECTED:
CLASSIFICATION (environment / flaky / real bug / spec conflict) and why:
REPRODUCTION (minimal command, how often it fails out of N runs):
HYPOTHESES (max 2) with evidence and the check that would refute each:
ATTEMPTS TRIED (what, result):
git status --short / git log --oneline -3:
ENVIRONMENT (python --version; node --version; npm --version; OS):
WHAT I WILL NOT DO WITHOUT APPROVAL: change tests, caps, timeouts, dependencies, or the admission gate
```

### 8.4 Debug prompt (any model)

```text
(SH-G or SH-F.) TASK DEBUG. Input: the failure report below. Follow docs/EXECUTION_PLAYBOOK.md section 8.2 exactly.
1) Classify the failure with evidence. 2) Give a minimal reproduction and the failure rate over 10 runs. 3) State at most
two hypotheses with the check that would refute each, run the checks, and report which survives. 4) Propose the smallest
fix and a regression test that fails on the old code and passes on the new; show both runs. 5) Repeat the fixed test 10 times,
then run the owning suites sequentially. FORBIDDEN: weakening or deleting assertions, raising timeouts or caps, skipping tests,
bypassing the admission gate, git restore/checkout/reset/stash/clean, commit. If the fix needs a design, protocol, dependency or
plan change, STOP and report options with cost.
FAILURE REPORT: <paste section 8.3 filled in>
```

### 8.5 Error catalog (known in this project)

| Symptom | Likely cause | First checks | Fix pattern | Who |
|---|---|---|---|---|
| `Blocked: PRODUCTION_UNQUALIFIED` / `ADMISSION_REQUIRED` | No production authority, or no `ExecutionContext`, on Windows | Which entry point raised it (application worker vs collector/benchmark)? `grep os.name == "nt"` | Never bypass. Application worker: D21-W. Collector: refusal is intended until G3 | Terra |
| `DESCENDANTS_ALIVE` / `DESCENDANTS_UNVERIFIED` / `DESCENDANT_CONTAINMENT_UNVERIFIED` | Job accounting sees a live descendant, or job assignment failed | Is the job still non-zero? Was the child already exited at assignment? | Wait for real exit; do not zero the count; assignment failure is fail-closed by design | Terra |
| `BrokenPipeError: [WinError 109]` from `poll()` | A Windows pipe peer closed before `poll`; an unprotected `poll` leaks a raw OS error | Traceback through `_receive`; other bare `.poll(` sites (`admission_context.py:88`, `execute.py:157` are suspected, unproven) | Map `OSError` to `Blocked("PERMIT_CHANNEL")`; add a test that fails on the old code | Sol/Terra |
| `assert a < b` fails with equal `observed_ns` | Windows `time.monotonic` has ~15.6 ms resolution | `python -c "import time;print(time.get_clock_info('monotonic'))"` | Use `<=` for timestamps; keep strict ordering on sequence numbers/handshakes | Sol |
| `assert 3 == 1` on process counts | A venv `python.exe` is a launcher plus an interpreter (two processes) | `Get-CimInstance Win32_Process` tree | Assert `>= 1`; never assert exact process counts | Sol |
| `no tests ran` for an existing test file | The file is empty or truncated (a script opened it for writing before reading) | `(Get-Item <file>).Length` | Recopy from a known-good source; verify size or a marker string | any |
| `IndentationError` after a manual edit | Hand-edited Python with misaligned indentation | `uv run python -m py_compile <file>` | Apply edits with a tested script, not by hand; or restore only that file with owner approval | any |
| Working-tree change vanished | A restore/overwrite, or a stale zip copied over newer files | `git status`, `git log --oneline -8`, `git tag`, `git reflog` | Recover from the last commit or tag (`day21-frozen`); commit before the next task | owner |
| `?api=` page cannot reach the API (browser console CORS error) | `--ui-origin` does not match the page origin exactly (`localhost` vs `127.0.0.1`, port) | Console message, API start command | Start the API with the exact origin: `--ui-origin http://localhost:5173` | Flash |
| 401/403 from the API | Session token changed (new token on every API start) or Host header not loopback | Token printed in the API console | Re-enter the token; never store it | Flash |
| Playwright: `Executable doesn't exist` | Browser not installed | — | `npx playwright install chromium` | Flash |
| e2e cannot capture the session token | API slow start or changed stdout format | Run the API alone and read its output | Wait for the printed line, then `/health`; do not hard-code a token | Flash |
| e2e hangs or ports stay busy | Leftover `vite`/`apps.api.server`/`runner` processes | `Get-NetTCPConnection -LocalPort 5173`; `Get-CimInstance Win32_Process -Filter "CommandLine LIKE '%apps.api%'"` | Kill the whole tree in teardown (`taskkill /pid <pid> /T /F`); never leave processes | Flash |
| e2e test passes alone, fails in the suite | Shared state, ports, timing, or leftover files | Run the previous test first; `npx playwright test --trace on`; `npx playwright show-trace` | Isolate state per test or per run; do not just add sleeps | Sol |
| Test touched the real app home | `MODELARENA_HOME` unset or not absolute | Print the value; compare recursive `LastWriteTime` of `%LOCALAPPDATA%\ModelArena` before/after (directory time alone is not enough) | Always a temporary absolute folder under `%TEMP%`, not a synchronized folder | Flash |
| `npm ci` fails on lockfile | `package.json` and lock out of step | `git diff apps/web/package*.json` | Do not run an unreviewed `npm install`; report the mismatch | owner |
| `npm warn install-scripts ... esbuild` | npm blocks a postinstall script | Does `npm run build` pass? | Benign if the build passes; do not run `npm install-scripts approve` without a reason | Flash |
| `uv run --locked` fails | Lock file out of date | `git diff uv.lock` | Never drop `--locked`; report | owner |
| Job stuck in `running` | Worker died or publication failed; lease/reconcile logic | Worker presence, `heartbeat_at`, `supervisor.py` `_publish` path | Use the product's reconcile path; never edit the database by hand | Terra |
| Native-fit test killed or very slow | RAM pressure | Free memory, other apps, browser | Close apps and rerun; never change caps to pass | Sol |
| Housing dataset missing | Cache not prepared | H0 result | Report BLOCKED; never fetch implicitly | owner |
| MLflow purge unsupported (D25b) | Pinned MLflow lacks a purge capability | The day-1/day-12 compatibility check | BLOCKED; never mark soft deletion complete | Terra |
| `resource_pressure` / job fails with `minimum_available_bytes` below the reserve | Free RAM under 4 GiB while a real fit runs (parallel suites, browser, Vite, Playwright) | The job's persisted audit row; free-memory sampling | Close everything else; never change the reserve; run heavy suites one at a time | owner |
| Hundreds of failures in a full run that pass on their own | `no_ml()` asserts a process-wide `sys.modules` property; earlier tests already imported numerical modules | `uv run --locked --no-sync python -c "import numpy, sys, pytest; sys.exit(pytest.main([...single test...]))"` fails while the plain run passes | Use the two-path protocol (section 4); do not edit `no_ml()` without approval | Sol |
| Collector real-CLI test fails with `PRODUCTION_UNQUALIFIED`, `ADMISSION_REQUIRED` or `PRIVATE_CHANNEL_REQUIRED` | The collector entry point is intentionally fail-closed and cannot pass preflight without a production authority | Is the test in the known-failures register? Did it already fail on `day21-frozen` (use a worktree)? | Leave failing and registered until G3-x or an approved rewrite; never loosen the guard | Terra |
| Comparing against an old commit | Another working tree imports the wrong package, or an old suite hangs (no timeout plugin in the lock) | `git worktree add "$env:TEMP\ma-x" <tag>`; `$env:UV_PROJECT_ENVIRONMENT="<repo>\.venv"`; run `python -c "import apps.api.workers.runner as r; print(r.__file__)"` and confirm the path is inside the worktree; run named test ids only | `git worktree remove ... --force`; stop and ask if the import path is the main repo | any |
| Reviewer stops at Phase 0 | Tree is dirty, or the diff range is empty because the work was not committed | `git status --short`; `git diff --stat <base> <head>` | Commit, tag base and head, retry; the stop is correct behavior, not a review verdict | owner |
| PowerShell diff file unreadable as UTF-8 | `>` writes UTF-16 | — | `git diff ... \| Out-File -Encoding utf8 file.diff` | any |
| Git CRLF/LF warnings | Line-ending normalization | — | Benign; do not mass-convert files | any |

### 8.6 Never do while debugging

Weaken or delete an assertion; raise a timeout, cap or retry count to get green; skip or `xfail` a critical test; bypass or "temporarily disable" the admission gate; edit the database or lock files by hand; `git restore/checkout/reset/stash/clean`; rewrite a file from memory; accept a single green run of a previously flaky test; label a failure `OUT-OF-SCOPE` without owner agreement.

## 9. Plan wording and Decision Log entries awaiting owner approval (O3, O7, O8)

Revise only after approval, in the Decision Log and the affected task text:

1. Day 22 prompt (~line 572 of the plan): "Implement D22a/D22b only after confirming G3 passed" → superseded by the 2026-11-06 Decision Log entry.
2. D26a: "measured selected thread/cap settings" → "G3-selected settings, or provisional T=4 / 4 GiB labelled unmeasured if D21-G3 does not complete".
3. D28a: "Repeat day-21 latency/headroom … check" → "if D21-G3 is not completed, record a fresh usability/headroom observation at T=4, labelled an unmeasured baseline".
4. G4 / Definition of Done: state whether G3 evidence is required or replaced by documented limitations (decided at C3).
5. **New entries to add:** (a) the D21-W decoupling of the application worker from host admission, with the **re-coupling debt** (before any G3 collector batch, application jobs must be re-coupled to admission or proven idle by a written procedure); (b) the model/effort assignments of section 2 (O7); (c) the elevated-setup rule for G3-1/G3-2 (O8); (d) the C3 outcome.

## 10. Definition of done

**D21-W (ACCEPTED 2026-11-08, `059f18d`):** the application worker runs real jobs on this Windows laptop; collector/benchmark entry points still refuse; `test_local_runtime.py`, `test_admission_launchers.py`, the four P2 suites and the full baseline are green or have explained, justified differences; fresh-session review `D21-W ACCEPT`; re-coupling debt recorded.

**D21-G3 (Full):** Stage 1 and Stage 2 `ACCEPT`; 27 real measured trials with every failure retained; selection by the policy's rules (no assumed winner); a justified memory margin; usable API/desktop and full comparison evidence at the selected setting; no automatic cap increase; Terra's decision `PASS`, `BLOCKED` or `PROVISIONAL` written with per-criterion evidence.

**G4:** all thirteen P0 features and every Definition-of-Done item proven with recorded evidence, or an explicit blocked status with remaining tasks and a requested schedule extension. Nothing is called released otherwise.

## Appendix — VALIDATION.md entry template

```text
## <task id> — <YYYY-MM-DD>
Environment: <python/node/npm/OS, branch, HEAD short hash>
Commands and raw results: <command -> counts, skips, durations>   (repeat counts for flaky-prone tests)
Failures and causes: <test -> classification -> fix -> evidence>
Deviations and limitations: <what was not run, what is provisional or unmeasured>
Reviewer and verdict: <model/effort/session, ACCEPT or CHANGES REQUIRED>
```
