# ModelArena Implementation Plan

> **CURRENT STATUS — 2026-11-14 (read this first; the older banners below are historical).**
> - **G3-1a ACCEPTED — scoped bootstrap and storage qualification:** Independent Sol Medium accepted code `22c651a46c094a55feb417754c35a410fefe62b6` (`g3-1a-ab-pre-review`) for the tested Windows host and SID ending `-1001`. Evidence includes 599 owner-run A/B passes and the owner-run C1–C3 chain; 25 A/B and 15 C indexed artifacts were verified, with two pre-command C2 blocks preserved. See VALIDATION and the [acceptance archive](<C:/Users/Reshandy Taftazani A/Documents/ModelArena-Evidence/G3/orchestration-20261113T104736Z/g3-1a-accept-sol-medium-20261114.txt>). G3-1b enrollment, boot/interval and launcher qualification, production work admission, G3 and recovery remain unaccepted; production remains PRODUCTION_UNQUALIFIED, collector refusal and D21-W unchanged. The earlier A/B candidate status is historical.
> - **G3-1a.5 ACCEPTED — 2026-11-13:** Owner-supplied independent Sol XHigh verdict accepts `e98eb68692ccd37cb13930b8b6e9ca787fdccdf1` (`g3-1a5-pre-review`) against all five criteria, with no findings. Two sequential owner-run suites passed 181/102, total 283, zero failures/errors/skips; the native conversion produced a preserved 112-byte descriptor accepted by the unchanged parser. Sol verified all 19 indexed hashes and sampled/boundary operational records. Acceptance covers this generated fixture on the tested Windows environment only; existing-object acquisition, effective access, general compatibility and whole G3-1a qualification remain unproved. Earlier prepared/pending status is historical; see VALIDATION. Prior acceptances remain; G3 frozen/BLOCKED; production PRODUCTION_UNQUALIFIED.
> - **G3-1a.4 ACCEPTED — 2026-11-13:** Owner-supplied independent Sol XHigh verdict accepts `75ee9252c4751c226f2495ec9be9ff7fdc32e725` (`g3-1a4-pre-review`) against all seven criteria, with no findings. Two sequential owner-run suites passed 180/102, total 282, zero failures/errors/skips; Sol verified all 19 indexed hashes and sampled/boundary operational records. Acceptance covers the approved synthetic descriptor subset only; actual acquisition/compatibility, effective rights and whole G3-1a/later qualification remain outside scope. Earlier prepared/pending status is historical; see VALIDATION. Prior acceptances remain; G3 frozen/BLOCKED; production PRODUCTION_UNQUALIFIED.
> - **G3-1a.3 ACCEPTED — 2026-11-11:** Owner-supplied independent Sol XHigh verdict accepts `6d7b187d26cb6c99d8085f43aab3e2162bb1e7bb` (`g3-1a3-pre-review`) against all five criteria, with no findings. Two sequential owner-run suites passed 128/102, total 230, zero failures/errors/skips; Sol verified all 19 indexed hashes and sampled/boundary operational records. Acceptance covers the supplied simulated DACL policy profile only; real descriptor/effective-rights checks, full G3-1a qualification and later gates remain unaccepted. Earlier prepared/pending status is historical; see VALIDATION. D25, G3-1a.1 and G3-1a.2 remain accepted; G3 frozen/BLOCKED; production PRODUCTION_UNQUALIFIED.
> - **G3-1a.2 ACCEPTED — 2026-11-11:** Owner-supplied independent Sol XHigh verdict accepts `5ce2bab93bac8eb834cc8442e82962f100281d4a` (`g3-1a2-pre-review`) against all five criteria, with no findings. Two sequential owner-run suites passed 100/102, total 202, zero failures/errors/skips; Sol verified all 19 indexed hashes and sampled/boundary operational records. Acceptance covers the mocked, private, unwired marker observation adapter only; real HKLM/ACL behavior, full G3-1a regressions and production qualification remain outside this package. Earlier prepared/pending status is historical; see VALIDATION. D25 and G3-1a.1 remain accepted; G3 frozen/BLOCKED; production PRODUCTION_UNQUALIFIED.
> - **G3-1a.1 ACCEPTED — 2026-11-11:** Owner-supplied independent Sol XHigh verdict accepts `e7495629b935f0d953dea9c0d4c0b9838babe941` (`g3-1a1-fix1-pre-review`) against the original eight and fix1's four criteria. All five owner-run invocations passed on that revision: 88/102/129/138/9, total 466, zero skips. Sol verified 25 current and 38 historical indexed hashes and sampled/boundary operational records; prior failures remain preserved. Acceptance covers only simulated initial-genesis validation and the approved exact-schema compatibility correction; G3-1a as a whole and later gates remain unaccepted. Earlier prepared/pending statuses are historical; see VALIDATION. D25 remains accepted; G3 remains frozen/BLOCKED; production remains PRODUCTION_UNQUALIFIED.
> - **G3 FULL PATH SELECTED — FIRST-PACKAGE SCOPING ONLY (owner decision, 2026-11-11):** Owner chose the existing full G3 path as the target and authorized scoping the smallest first work package only: exact files, acceptance criteria, owner-run verification, effort and required permissions. This is not implementation or whole-program budget approval. No Gate 1 relaxation, P3 recovery/migration, retained-lock disposition, privileged setup, Restart, benchmark, guard change or Day 26 execution is authorized. D25 remains accepted; G3 remains frozen/BLOCKED; T=4 and the 4 GiB child RSS cap remain provisional, the 4 GiB system reserve unchanged, and production PRODUCTION_UNQUALIFIED.
> - **D25b ACCEPTED — 2026-11-11:** Owner-supplied independent Sol XHigh verdict accepts `fc271d56b7e52f98d6b54c9c5cb650db2a82609f` (`d25b-fix2-pre-review`); F1 closed and the prior full acceptance audit stands. Sol verified the owner-run fix2 retention suite (41 passed, no skips, including the report read-error/retry and real Windows lock cases), all 17 new and 46 earlier indexed hashes, and operational records. Other suites/build retain their verified results at recorded revisions; this was a retention-only rerun. Earlier D25b prepared/pending statements are historical; see VALIDATION. D25a remains accepted; G3 remains frozen/BLOCKED; production remains PRODUCTION_UNQUALIFIED.
> - **D25a UI ACCEPTED ? 2026-11-11**: Owner-supplied independent Terra verdict on `7aafdbdc5875d1d026873ac9b9477fd49ccbe736` (`d25a-ui-fix6-pre-review`); complete audit finished, F1?F3 and T1/T2 closed. Terra verified the permanent owner-run M6/R2 evidence (2 passed), all 16 indexed hashes, and operational snapshots. Earlier TEMP collections remain unavailable; their prior review history is distinct from this new run. Earlier UI prepared/pending status is historical; see VALIDATION. D25b remains pending; G3 remains frozen/BLOCKED and production PRODUCTION_UNQUALIFIED.
> - **D25a-prep ACCEPTED — 2026-11-10**, independent Sol XHigh verdict on `d1936460235fca8b152265728e12a8df2697676b`: criteria 1–8 MET; E1 closed by the owner-approved instrumented repeat. Owner-run owning suites 114 passed; isolated P2 118/138/56/102 passed; Path 2 801 passed / 33 registered failures, not fully passing, with two causes still inferred. Minimum sampled RAM 7,134,900,224 bytes (6.6449 GiB); 14 production-home files unchanged; saved cleanup snapshots clear; 167 sampled Git checks and 22 command-boundary checks frozen/clean. Recorded repeat wall time 1,712.125 s. Original parser-false summary/logs preserved with separate correction; Sol verified all 24 indexed hashes. See VALIDATION for evidence locations. Prep contract prerequisites for D25a UI are satisfied; UI and D25b remain unstarted and require their own implementation authorization. G3 remains frozen/BLOCKED and production PRODUCTION_UNQUALIFIED. Earlier pending/restriction text is historical.
> - D24b ACCEPTED by independent re-review: F1 and F2 closed. Effective-token changes invalidate inspection state while whitespace-only edits preserve requests; R1 now requires nonempty real loss/diagnostic evidence. Session verification: build passed (5.88s), comparison 16/16 (54.7s, including 3 real-worker cases), jobs 10/10 (20.4s), upload 7/7 (13.8s). All 14 production-home files unchanged; no dangling test processes or listeners. Submitted build transcript differs from this checkout; actual script is `tsc && vite build`, Vite 6.4.5; this session's output is the review evidence. The earlier blanket Day 25 restriction is superseded only for D25a-prep; G3 remains BLOCKED and production PRODUCTION_UNQUALIFIED. Earlier status below is historical.
> - D24b independent review (historical): REQUEST CHANGES. F1: pending candidate inspection can publish an obsolete response after a token change and replacement leaderboard; reproduced in Chromium. F2: R1 conditionally skips required loss/diagnostic comparisons when evidence is absent. Review build passed; comparison mocked 11/11 passed, initial real setup blocked at 6.16 GiB, separate real-worker run 3/3 passed; jobs 10/10 and upload 7/7 passed. Implementation and earlier RED/GREEN evidence remain recorded in VALIDATION.md; D24b not accepted. Day 25 not authorized. Earlier status below is historical.
> - D24a-fix2 implemented and verified: aligned leaderboard effect dependencies with `token.trim()` so whitespace-only edits cannot strand pending leaderboard requests, allowing effective credentials to continue to completion while preserving token-change replacement and obsolete-response rejection. Regression test `(F1-whitespace)` added to `comparison.spec.ts` (RED proved on initial code, GREEN on fix). Full test suite `comparison.spec.ts` passes 9/9 (7 mocked, 2 real-worker at 7.46 GiB free RAM); production build passes cleanly. D24a review-pending. Earlier status below is historical.
> - D24a-fix1 implemented and verified: fixed leaderboard fetch lifecycle so token changes during pending fetches initiate replacement requests while obsolete responses are discarded via generation tracking, and fixed baseline delta formatting so only `dummy` receives `(baseline)` while non-dummy candidates with delta 0 display `0.0000`. Regression tests `(F1)` and `(F2)` added to `comparison.spec.ts` (RED proved on initial code, GREEN on fix). D24a review-pending. Day 24b not authorized. Earlier status below is historical.
> - D23b-fix1 implemented and verified: fixed refresh metadata reconstruction to show "Unavailable after refresh" instead of invented seed/metric values (M6), and fixed disconnection state resetting upon newly enqueued experiments to resume polling cleanly (M7). Verified with `monitor.spec.ts` (10/10, 3 consecutive runs passed), `jobs.spec.ts` (10/10), and `upload.spec.ts` (7/7). D23b review-pending. Day 24 not authorized. Earlier status below is historical.
> - D21-W accepted by independent W3 review: **D21-W ACCEPT**, commit `059f18d`; tags `w2-base` / `w2-pre-review` / `w2-accepted`. Application worker decoupled from host admission; collector/benchmark remain fail-closed.
> - Day 21 / G3 DIBEKUKAN pada HEAD 4b30eb5 (tag day21-frozen). P1-P2 diterima, R1-R5 closed. G3 tetap BLOCKED, produksi tetap PRODUCTION_UNQUALIFIED, guard collector tetap aktif.
> - Sisa pekerjaan sebelum batch G3 DITUNDA. P3 (recovery/migrasi) tetap tidak diimplementasikan; state lama yang tertahan tetap blocked.
> - Day 22-28 berjalan dengan T=4 dan RSS 4 GiB provisional, tertulis sebagai default yang belum terukur; tidak ada klaim performa yang bergantung padanya.
> - Tinjau ulang G3 saat UI dasar (Day 22-24: upload, konfigurasi eksperimen, monitoring job) berjalan end-to-end.

> **P2 authority at implementation start — 2026-11-02 (historical; superseded by the status block above):** The user approved DAY21_P2_PLAN P2.0–P2.4, fresh-only lifecycle/schema integration and isolated non-training tests, at the revised 12?20 focused-hour estimate. Local implementation is pending verification/independent review; this is not P2 acceptance. See DAY21_P2_CONTRACT and the latest VALIDATION/handoff. Earlier planning-only permissions below are historical. Production remains PRODUCTION_UNQUALIFIED; full guard and provisional T=4/4 GiB remain; Stage 1/G3 stay blocked. Real provisioning, migration/recovery, state disposition and ML runtime remain excluded.

> **Day 21 decision — 2026-11-02 (historical; its "no P2 code/tests are authorized" wording was superseded the same day by the approval in the next banner):** Independent re-review accepted P1 for its bounded primitives/test-authority revision. Production remains unqualified. Current permission is P2 planning documentation only; [DAY21_P2_PLAN.md](DAY21_P2_PLAN.md) proposes isolated integration scope, dependencies and revised 12–20 h effort for separate approval. No P2 code/tests or real provisioning/migration/recovery are authorized. Stage 1 and G3 remain **BLOCKED**. The approved trusted-operator boundary and additional 20–40 focused-hour planning allowance remain; no claim is made that the revised remaining work fits that allowance.

> **Review status as of Day 19 (historical; G3 is now BLOCKED, see status block above):** Day 14–17 safety remediation and its local unit/integration verification are complete: the final suite passed 522 tests after a nondeterministic test fixture was corrected. Day 18 refit and internal-artifact modules have separate local fixture verification; durable finalization integration and the real holdout reader remain Day 19. See [VALIDATION.md](VALIDATION.md) for evidence and limitations. G3–G4 remain pending.

**Goal:** Deliver an educational, local Windows/CPU tool for leakage-safe binary classification and regression experiments, CV comparison, one-time holdout evaluation and downloadable reports.

**Architecture:** Thin FastAPI transport, ordinary typed ML functions, SQLite metadata/queue and a separate supervisor with one spawned execution child. Local MLflow uses a separate SQLite store and local artifacts; React polls persisted results. No enterprise workflow framework or required infrastructure service.

**Tech stack:** React, TypeScript, Vite, Tailwind, shadcn/ui, Recharts; FastAPI/Pydantic; pandas/NumPy/scikit-learn/PyTorch CPU; MLflow/SQLite; pytest/httpx; uv with locked versions; npm package lock. Proposed small extra dependencies: psutil for child-memory monitoring, Playwright for browser acceptance tests. Compatibility is to be checked, not assumed.

**Sources:** [PROJECT_SPEC.md](PROJECT_SPEC.md), [ARCHITECTURE.md](ARCHITECTURE.md), [../AGENTS.md](../AGENTS.md), and the user's architecture decision/revisions of 2026-10-22. Where the original proposal differs from that decision, the revised architecture and recorded decision govern.

**Reference hardware update:** User-confirmed AMD Ryzen 5 5500U with Radeon Graphics, 6 physical cores/12 logical processors, 15.33 GiB installed RAM, Windows 11 Home Single Language build 22621. CPU-only; the integrated GPU is not required. These are confirmed specifications, not benchmark results. (Historical: written before Day 2. A 27-trial run was later collected and independently rejected; G3 is BLOCKED, see VALIDATION.md.)

## Global constraints and scope control

- Implementation requires explicit approval; the current request authorizes Day 13. Later days, dependency changes, app scaffolding and other training remain subject to their own scope and approvals.
- Both binary classification and regression must complete all four specified classical families and the PyTorch MLP. All thirteen P0 features remain mandatory.
- Default 80/20 locked holdout; 5-fold CV when feasible, otherwise explicitly validated 4/3/2 folds. Preprocessing, tuning and MLP early stopping never use holdout or outer validation for fitting/selection.
- CPU only, local-first, one active training job. No paid AI/cloud/model provider, required GPU, Redis, Celery or Kubernetes.
- Initial resource candidate: 4 compute threads and a 4 GiB execution-child RSS soft cap; compare 2/4/6 threads before final selection. Serial CV, estimator n_jobs=1, torch inter-op=1 and DataLoader num_workers=0; one T-wide compute layer at a time, subordinate pools=1. Preserve all existing input/model/epoch/timeout/matrix limits until evidence justifies a reviewed change.
- MLP defaults: 64/32 hidden units, ReLU, Adam 1e-3, batch 32, max 100 epochs, patience 10; BCEWithLogitsLoss or MSELoss. Persist per-fold training/validation losses.
- Preserve explicit duplicate detection/acknowledgement, safe pre-holdout retry with immutable selection, fail-closed post-start policy, and minimal retained evaluation tombstones after confirmed deletion.
- Initial input cap 20,000,000 bytes / 50,000 rows. Other architecture caps are conservative proposals until hardware profiling and benchmark evidence supports them.
- User data/artifacts stay out of Git; typed contracts, meaningful safe logs, pinned dependencies and test evidence are required.
- Timebox is 28 days at approximately 75 focused hours; calendar extension is permitted when necessary. Remove P1/P2 first. Request approval before removing any P0 requirement.

## Review focus

Five easy-to-miss conditions have explicit owners below: duplicate observations with different labels (day 3); validation-only categories and all-missing columns (day 5); cancellation during native fitting and stale owners (days 8–9); failure immediately before/after the durable holdout-start event (days 14/19); deletion of raw/derived rows and MLflow copies despite Windows file locks (days 13/25). These are in addition to the full leakage and metrics checks.

## Schedule, estimates, dependencies and critical path

Days mean focused work sessions, not a commitment to specific calendar dates. Days 1–10 budget 3 h each, days 11–28 budget 2.5 h each: **75 h total**. Days 27–28 are **5 h of protected contingency/release verification**, leaving 70 h scheduled feature/test/document work. Day 26 demo runtime may exceed its human effort budget; record unattended runtime separately. Estimates include test writing, implementation and local review, and have substantial uncertainty for a solo intermediate developer.

| Milestone | Days / effort | Exit evidence | Schedule consequence |
|---|---|---|---|
| G1 Data correctness | 1–7 / 21 h | Upload/validation/profile, immutable splits, leakage-safe baseline, durable queue tests | Do not build candidate comparison on an unsafe data path. |
| G2 Classical reliable experiments | 8–14 / 19 h | Windows child recovery/cancel, all classical candidates, tracking, ranking, final gate tests | If late, defer all stretch work and simplify UI scope to required screens. |
| G3 PyTorch and resource evidence | 15–21 / 17.5 h | Both MLP tasks, curves, full-training refit, guarded finalization, deterministic rerun, 2/4/6-thread comparison and usable-system evidence | Hardware is known; measured throughput, responsiveness and CPU-wheel compatibility can still extend timeline. |
| G4 Usable local release | 22–28 / 17.5 h | Dashboard, downloadable report, deletion, all critical tests and two named demos | P0 release only when evidence passes; no deadline-based waiver. |

Critical path: dependency/wheel check -> valid data -> frozen partitions -> preprocessing -> CV baseline -> complete candidate evaluation/tracking -> MLP inner validation -> final full-train refit -> one-time evaluation -> integrated dashboard/report -> release demos. Durable queue -> Windows worker -> cancellation/recovery is a second path that must join before actual integrated training. User-confirmed hardware is recorded on day 1, benchmark instrumentation starts on day 2, actual spawn/thread monitoring is checked on days 8–9, and day 21 compares 2/4/6 threads after classical/MLP integration. Housing cache/explicit download authorization must now be ready before day 21, not first considered on day 26. UI uses simple native polling and a small number of combined pages so ML work receives most of the time.

Compared with the original delivery order, worker risk and finalization contracts move earlier. Complexity is reduced by direct local MLflow SDK access, sqlite3 instead of another application ORM/service, one fixed P0 preprocessing policy, no generic estimator plugin system, HTML/JSON instead of PDF, and no model import/inference UI. The child supervisor, early-stopping boundaries and durable final lock remain because they directly support required safety/recovery tests.

If a daily task exceeds its allocation, stop adding scope, record remaining work and revise dependent dates. Use days 27–28 only for P0 remediation/release verification, not tuning or visual polish. If those hours are insufficient, present an extended schedule; no mandatory task disappears.

**Feasibility reassessment:** Retain the 28-day/~75-hour target as conditionally feasible and aggressive, not a delivery/performance guarantee. Confirmed 15.33 GiB RAM and a six-core CPU remove the inventory uncertainty but do not demonstrate throughput, usable free memory or stable Windows wheels. Spread the benchmark work across existing days 1/2/8/12/20/21 instead of adding a subsystem. Three repetitions at all thread/workload combinations require 27 measured child runs (360 classical fold fits plus 9 small-MLP fits, excluding warm-ups); allow several elapsed hours across serial batches, with actual runtime unknown. Existing per-job caps still apply; do not fit all trials inside a 2.5-hour session by truncating work. Focused implementation/review effort remains separate from recorded machine runtime. If instrumentation, unstable results or cache preparation cannot fit existing allocations, budget an estimated additional 2–4 focused hours and move affected sessions beyond day 28 rather than consume correctness checks or remove P0. Days 27–28 retain five hours of contingency; benchmark runtime need not occupy interactive development continuously, but only one training job may run at any moment. Available daily hours still need confirmation.

## Resource benchmark work package — planning only

The normative protocol and exact selection rules are in [ARCHITECTURE.md, section 10](ARCHITECTURE.md#10-proposed-resource-constraints). Future owner: `scripts/benchmark.py` plus existing worker monitoring/configuration; tests: `tests/unit/test_benchmark_policy.py`, `tests/integration/test_worker_spawn.py`, `tests/integration/test_resource_monitoring.py`. No new service or production implementation is created during planning.

| Comparison | Required future execution and evidence |
|---|---|
| Fixed workload matrix | Breast Cancer 5-fold Dummy + LogisticRegression/RandomForestClassifier/HGBClassifier; cached California Housing 5-fold Dummy + Ridge/RandomForestRegressor/HGBRegressor; one small Breast Cancer MLP on a frozen inner split with existing default 64/32/max-100/patience-10 config. Training data only, no holdout reads/finalization. |
| Trials | T=2,4,6; three repetitions/workload/T, serial fresh Windows-spawned children; identical hashes/seeds/config/limits. Rotate T order 2/4/6 -> 4/6/2 -> 6/2/4. Exclude and separately record warm-up/spawn/import; record end-to-end too. Warm-up resets state before measured work. Unequal MLP epochs/steps cannot masquerade as speedup. |
| Metrics | 0.5 s samples of child peak RSS/CPU, normalized system CPU, available memory and parent/API RSS; monotonic wall time, CPU-seconds, per-family/fold time, epochs/steps, effective pools, failures, median/IQR, power/background conditions and exact experiment/lock hashes. Record Dummy separately. |
| Eligibility / usability | Every repeat completes correctly within existing caps; peak sampled child RSS <=4 GiB; system available RAM >=4 GiB; p95 total CPU <=85%; probes at combined 2 requests/s have p95 health <=250 ms and status <=500 ms, none >2 s. Verify idle baseline first. Five-minute editor/browser check at each T has no repeated >1 s freezes; repeat on actual dashboard at day 28. |
| Thread selection | Equal-workload geometric mean of median times normalized to the smallest eligible T; choose smallest eligible T within 5% of best. Increasing above smallest eligible T additionally requires >=10% aggregate gain and no workload >15% slower. IQR/median <=10%; at most two extra repeats/cell for noise, otherwise keep setting provisional. Missing/failed T=2 speedups are unavailable, never fabricated. Higher T is never assumed faster. |
| Memory selection | Start at 4 GiB; proposed reduced cap is ceil to 0.5 GiB of max(1 GiB, 1.25*maximum observed child peak + 0.25 GiB). Adopt <=4 GiB only after all representative/near-limit stress and usability checks pass with >=4 GiB system headroom; otherwise retain provisional 4 GiB or replan. No automatic cap increase or input/model-limit change. |
| Windows acceptance | Real spawn/import/limit inheritance at all T, native-fit cancellation, restart/orphan handling, one active child, no nested pools, test-only reduced RSS threshold, responsive API and clean Ctrl+C. |

Future policy unit tests must check geometric-mean normalization/weighting including failed T=2, lower-T ties, <10% gains rejected, >15% per-workload regression rejected, noisy/incomplete/confounded/OOM trials ineligible, exact memory rounding/margin and no invented result for missing Housing. Test admission requiring predicted incremental memory plus 4 GiB system reserve and resource-pressure interruption when available RAM stays below reserve for 10 s, using injected measurements rather than actual exhaustion. Do not alter threads/model/data silently during a run. `uv run pytest tests/unit/test_benchmark_policy.py tests/integration/test_resource_monitoring.py -q` must pass before trusting automated summaries. Benchmark evidence is local, not committed user data; docs/VALIDATION.md gets safe summary and measured final limits. No result or final thread count is available during planning.

## File map and shared contracts

All paths below are future files unless already present. Tests mirror behavioral boundaries rather than library internals.

| Area | Proposed files / purpose |
|---|---|
| Setup | `pyproject.toml`, `uv.lock`, `.gitignore`, `apps/web/{package.json,package-lock.json}`, `tests/conftest.py`; lock/test configuration only after approval. |
| ML types | `ml/contracts.py`: DatasetConfig, FeatureSchema, ValidatedDataset, TrainingView, TrainingContext, SplitManifest, RunConfig, ResourceLimits, FoldResult, CandidateResult, FrozenSelection, TrustedModel, HoldoutCapability, FinalResult, MetricBundle. |
| Data | `ml/data/{csv_io,validation,profile,splits}.py`; bounded loading, training profiles, immutable identities/indices. |
| Models | `ml/preprocessing/factory.py`, `ml/models/{classical,mlp}.py`, `ml/training/{cv,mlp_loop,refit}.py`, `ml/evaluation/{metrics,finalize}.py`. |
| Tracking/reports | `ml/tracking/{manifest,mlflow_store}.py`, `apps/api/services/reports.py`; MLflow records, canonical manifests and standalone HTML/JSON ZIP. |
| API/state | `apps/api/{main,settings,security}.py`, `database/{schema,repository}.py`, `schemas/{datasets,experiments,jobs,results}.py`, `routers/{datasets,experiments,jobs,reports}.py`, `services/{datasets,jobs,leaderboard,finalization,retention}.py`. |
| Worker | `apps/api/workers/{supervisor,execute,control}.py`; one slot, owned child, durable transition/restart handling. |
| Frontend | `apps/web/src/{App.tsx,lib/api.ts,lib/types.ts}`, `components/`, `features/{datasets,experiments,jobs,comparison,inspection,finalization,reports}/`; no generated artifacts committed. |
| Evidence | `tests/{unit,integration,e2e,fixtures}/`, `experiments/configs/{breast_cancer,california_housing}.json`, `scripts/{profile_hardware,benchmark,demo,fetch_examples}.py`, `docs/{EXPERIMENT_PROTOCOL,VALIDATION,MODEL_CARDS}.md`, `README.md`. Generated evidence remains outside Git; docs contain safe summaries. |

Key contracts (names remain consistent across tasks):

- `validate_csv(path: Path, limits: ResourceLimits) -> ValidatedDataset`; contains content identity and parsed data, never a client-selected path.
- `create_split(data: ValidatedDataset, config: DatasetConfig) -> SplitManifest`; immutable training/holdout/outer-fold/inner-fold row IDs and hashes.
- `profile_training(data: TrainingView) -> DatasetProfile`; no holdout data argument.
- `make_preprocessor(schema: FeatureSchema) -> ColumnTransformer`; new unfitted instance on every call.
- `make_classical(task: TaskType, family: str, seed: int) -> BaseEstimator` and `make_mlp(input_dim: int, task: TaskType, config: MLPConfig) -> torch.nn.Module`.
- `train_mlp(fit: EncodedPartition, validation: EncodedPartition, config: MLPConfig, control: RunControl) -> MLPFitResult`; result includes best weights/epoch, curves and stop reason.
- `evaluate_candidate(context: TrainingContext, config: RunConfig) -> CandidateResult`; TrainingContext supplies only training rows, persisted fold indices and RunControl.
- `refit_selected(context: TrainingContext, selection: FrozenSelection) -> TrustedModel`; trained on all training rows, no holdout access.
- `score_predictions(task, truth, prediction, score) -> MetricBundle`; typed vectors with nullable metric values and reasons.
- `reserve_finalization(scope_id: str, candidate_id: str, digest: str) -> FrozenSelection`; repository operation checks the persisted eligible candidate, not client scores.
- `evaluate_holdout(model: TrustedModel, capability: HoldoutCapability) -> FinalResult`; only issued after durable evaluation-start; no public arbitrary-path constructor.
- `enqueue_cv(experiment_id: str, idempotency_key: str) -> JobRecord`, `claim_next(owner: WorkerIdentity) -> JobRecord | None`, `request_cancel(job_id: str) -> JobRecord`; ordinary SQLite repository functions with guarded state transitions.
- `retry_pre_evaluation(finalization_id: str) -> JobRecord`; previous child must be dead, no evaluation-start event, matching selection/config/split digest; same selection only.
- `build_report(experiment_id: str) -> Path` and `delete_dataset(dataset_id: str, acknowledgement: bool) -> DeletionResult`; use persisted records, never retrain.

Transport schemas wrap these types; no FastAPI dependency enters ML modules. Small data classes required by these signatures (DatasetProfile, MLPConfig, EncodedPartition, MLPFitResult, RunControl, JobRecord, WorkerIdentity, DeletionResult) are defined alongside the owning day and exported through `ml/contracts.py` or API schemas/repository as appropriate. Avoid additional abstraction layers.

## Execution and verification conventions

Every day below contains two independently checkable deliverables. After approval, for each deliverable: write the named behavioral tests, run the stated command and confirm the expected failure, implement the smallest change, rerun and require PASS, then review the diff and record evidence before the next task. Setup/docs steps use their own smoke/manual checks; do not write tests that simply duplicate configuration. Make small logical commits only after repository initialization and passing relevant checks. Do not commit data, models or generated reports.

All commands below are **future execution instructions**, not commands run during planning. Run from the project root in PowerShell; `uv run` avoids shell activation. Referenced modules/tests/scripts will be created by the owning day. Test PASS means all listed assertions pass with no unexpected skips; slow named demos are separate from fixture tests. A missing test is not a passed test.

### Day 1 — Reproducible setup and hardware inventory (3 h)

Dependencies: explicit implementation approval. Files: setup files above, `ml/contracts.py`, `apps/api/settings.py`, `scripts/profile_hardware.py`, `tests/unit/test_settings.py`.





- [x] D1a (1.5 h): Verify a compatible Windows Python/Node and CPU-only torch wheel set, then lock Python/frontend versions with uv/npm; initialize Git only after approval, ignore all runtime directories. Acceptance: clean locked install imports FastAPI/sklearn/torch/MLflow, torch sees no required GPU, secrets/data ignored. Commands: `uv sync --locked`; `uv run python -c "import fastapi, sklearn, torch, mlflow; print(torch.__version__)"`; `npm --prefix apps/web ci` once the frontend lock exists on day 22 (do not scaffold early just to run it). Dependency resolution to create the initial uv lock precedes locked sync.
- [x] D1b (1.5 h): Define frozen configs/local app-home/versioned limits with initial T=4 and child RSS=4 GiB. `uv run python -m scripts.profile_hardware` records runtime inventory/free memory against the confirmed Ryzen 5 5500U, 6-core/12-logical, 15.33 GiB, Windows 11 build 22621 reference, plus power mode/locks; do not equate installed with available RAM. `uv run pytest tests/unit/test_settings.py -q`: correct initial limits, allowed benchmark T=2/4/6, inter-op=1/n_jobs=1/num_workers=0, invalid settings rejected. Ask/record hours. Risk: unavailable wheels; re-estimate before replacing required stack.

### Day 2 — Bounded CSV loader and initial benchmark (3 h)

Dependencies: D1. Files: `ml/data/{csv_io,validation}.py`, `scripts/benchmark.py`, `tests/unit/test_csv_io.py`, `tests/fixtures/`.





- [x] D2a (2 h): Implement `validate_csv` structural phase with streaming bounds, UTF-8/BOM, preserved duplicate-header detection and deterministic content hashes. `uv run pytest tests/unit/test_csv_io.py -q`: reject empty/corrupt/irregular/binary CSV, duplicate names, path substitution, oversized file/row/cell/column counts; accept missing feature values, stable same-byte hash and equivalent-format canonical hash.
- [x] D2b (1 h): Begin reusable monotonic-time/0.5 s RSS/CPU/free-memory recording and trial-config manifests; initial parser/Breast Cancer Dummy probe after approval using training-only scratch data. `uv run python -m scripts.benchmark --stage initial --threads 4`: emit actual wall time/peak RSS/normalized CPU/config, label T=4/4 GiB provisional, no final cap claim. Add benchmark-policy test cases for day 21; complete sampler with worker on day 8. Risk: parsed memory exceeds input bytes. No benchmark/install occurs during current planning.

### Day 3 — Task validation, duplicate policy and training profiles (3 h)

Dependencies: D2; profile partition tests finalized after D4. Files: `ml/data/{validation,profile}.py`, `ml/contracts.py`, `tests/unit/test_validation.py`, `tests/unit/test_profile.py`.





- [x] D3a (1.5 h): Define DatasetConfig/FeatureSchema and explicit label mapping/feature selection. `uv run pytest tests/unit/test_validation.py -q`: reject missing/inf labels, one-class/multiclass target, nonnumeric/constant regression target and nonfinite numeric features; accept identical features with different labels. Distinguish feature-only and full-row repeats; require acknowledgement, never silently deduplicate or blanket-reject. Invalid records remain rejected even with acknowledgement.
- [x] D3b (1.5 h): Implement training-only dimensions, dtype/missingness/stats/distribution and bounded warnings; preconfiguration response is structural only. `uv run pytest tests/unit/test_profile.py -q`: held-out sentinel values cannot change profile stats; imbalance/ID/post-outcome warnings labeled heuristic; detailed duplicate counts training-only. Output contains no held-out row examples. Risk: target/profile leakage via a convenience full-data summary.

### Day 4 — Immutable splits, fold identities and feasibility (3 h)

Dependencies: D3. Files: `ml/data/splits.py`, `ml/contracts.py`, `tests/unit/test_splits.py`, `docs/EXPERIMENT_PROTOCOL.md`.





- [x] D4a (1.5 h): Implement default 80/20 split, stratified binary labels, fixed row IDs/hash and persisted indices. `uv run pytest tests/unit/test_splits.py -q`: disjoint/exhaustive train/holdout, deterministic byte-identical split manifest, same labels in binary partitions, no row reorder drift; unsupported counts fail clearly.
- [x] D4b (1.5 h): Persist outer folds and MLP inner folds using architecture feasibility rules. Assert 5 preferred, 4/3/2 adaptation with reason, no feasible k -> reject, regression R2 sample minima, each inner/outer set disjoint from holdout and each other, stratification rounding safe. Same command. Document the row independence assumption and that duplicate acknowledgement cannot guarantee it. Risk: small minority counts pass outer CV but fail inner validation.

### Day 5 — Fold-local preprocessing and memory guards (3 h)

Dependencies: D4. Files: `ml/preprocessing/factory.py`, `tests/unit/test_preprocessing.py`, `tests/unit/test_resource_estimates.py`.





- [x] D5a (1.5 h): Fresh numeric impute/scale and categorical impute/one-hot transformer, unknown handling, stable all-missing/constant behavior. `uv run pytest tests/unit/test_preprocessing.py -q`: validation-only category absent from fitted vocabulary; extreme validation values do not affect mean/median/scaler; output remains finite; unseen categories transform successfully; target never appears in feature matrix.
- [x] D5b (1.5 h): Training-only width/cardinality estimates and preallocation guards, including float64/copies. `uv run pytest tests/unit/test_resource_estimates.py -q`: excessive width/matrix projected bytes rejected before dense allocation, actual-width recheck enforced, all-missing features handled, no usable feature fails safely. Risk: hidden dense allocations by HGB/torch; all paths consume the guarded output.

### Day 6 — Metrics and Dummy CV reference path (3 h)

Dependencies: D5. Files: `ml/evaluation/metrics.py`, `ml/models/classical.py`, `ml/training/cv.py`, `tests/unit/test_metrics.py`, `tests/integration/test_baseline_cv.py`.





- [x] D6a (1.5 h): Implement MetricBundle and exact task metrics/directions; fixed positive label/0.5 threshold. `uv run pytest tests/unit/test_metrics.py -q`: hand-computed precision/recall/F1/confusion matrix, AP distinguished from trapezoidal PR area, AUC label order, MAE/RMSE/R2 reference values; constant/small-target R2 and zero-denominator metrics null with reasons; nonfinite scores fail. A no-positive prediction with actual positives has F1=0 and null precision, not null F1.
- [x] D6b (1.5 h): Evaluate DummyClassifier(prior)/DummyRegressor(mean) on frozen folds with timings/mean/std. `uv run pytest tests/integration/test_baseline_cv.py -q`: identical fold IDs, ddof=0, no holdout reader call, reproducible baseline, every fold accounted for, partial scores not eligible; minority-positive Dummy baseline remains comparable via valid F1=0. Risk: conflating undefined secondary precision with primary F1 invalidates a useful baseline.

### Day 7 — SQLite metadata, durable queue and G1 (3 h)

Dependencies: D4/D6. Files: `apps/api/database/{schema,repository}.py`, `services/jobs.py`, `tests/integration/test_job_repository.py`, `tests/integration/test_data_flow.py`.





- [x] D7a (2 h): Versioned schema for identities, immutable configs, jobs, lease, candidates and audit. Implement enqueue/claim/cancel transactions with bound SQL, unique idempotency keys, one active slot, bounded queue. `uv run pytest tests/integration/test_job_repository.py -q`: duplicate requests reuse job, changed payload 409-equivalent, two claimants yield one owner, rollback leaves no running orphan, SQLite busy timeout/retry bounded.
- [x] D7b (1 h): Complete data-to-Dummy integration through temporary stores, warnings/acknowledgement included. `uv run pytest tests/unit tests/integration/test_data_flow.py tests/integration/test_baseline_cv.py tests/integration/test_job_repository.py -q`. G1: every data/leakage/split assertion passes; document actual initial benchmark/cap decision. Risk: setup/data work slips; correct G1 before candidate expansion.

### Day 8 — Windows-safe separate process worker (3 h)

Dependencies: D7. Files: `apps/api/workers/{supervisor,execute,control}.py`, `tests/integration/test_worker_spawn.py`.





- [x] D8a (1.5 h): Module entrypoints, singleton owner token/generation, guarded atomic claim, one spawned execution child and progress/heartbeat. `uv run pytest tests/integration/test_worker_spawn.py -q`: real spawn child completes toy job, second supervisor cannot start a concurrent fit, API remains responsive, no training runs in API PID, heartbeat continues during a silent fit.
- [x] D8b (1.5 h): Child wall/RSS/CPU and system-available-memory monitoring, scoped non-nested thread pools, safe logs. Same spawn-test command at T=2/4/6 proves effective settings in actual Windows-spawned children, no nested active compute pools and no import-time spawn. `uv run pytest tests/integration/test_resource_monitoring.py -q`: 4 GiB production soft cap, reduced test-only threshold triggers safe failure, normalized CPU definitions, sampler lifecycle and partial/error records correct; time breach/startup errors persisted, no raw rows logged. Risk: Windows import/handle inheritance; do not substitute mocked fork.

### Day 9 — Cancellation, interruption and restart reconciliation (3 h)

Dependencies: D8. Files: worker control/supervisor/repository, `tests/integration/test_worker_lifecycle.py`.





- [x] D9a (1.5 h): Queued/running cancel with Event, 5 s grace then owned-child terminate/join and 2 s kill fallback. `uv run pytest tests/integration/test_worker_lifecycle.py -q`: queued cancel never spawns; native blocking fit terminates within 10 s; cancel-versus-result race has one winner; partial bundles cannot rank.
- [x] D9b (1.5 h): Reconcile killed child/supervisor, fence stale owners, verify PID creation identity, preserve queue and mark interrupted jobs; unknown live ownership blocks new fitting. Same command: supervisor restart never overlaps old execution; stale child cannot publish; API restart does not kill fit; explicit CV retry preserves splits and creates new attempt. Risk: stale heartbeat alone must not justify duplicate work.

### Day 10 — Complete classical task registries (3 h)

Dependencies: D6/D9. Files: `ml/models/classical.py`, `tests/unit/test_classical_models.py`, `tests/integration/test_classical_suite.py`.





- [x] D10a (1.5 h): Add LogisticRegression/Ridge, RandomForest and HistGradientBoosting with architecture defaults and fixed seeds, HGB early_stopping=False, no arbitrary estimator input. `uv run pytest tests/unit/test_classical_models.py -q`: exactly four families/task including Dummy, dense guarded preprocessing, classifier probabilities/positive mapping and regression outputs finite.
- [x] D10b (1.5 h): Worker runs all four families for tiny binary/regression fixtures on shared folds; record fit/score durations and failures. `uv run pytest tests/integration/test_classical_suite.py -q`: complete fold coverage and no holdout access, single active fit, cancellation between candidates, failed family visible without invalid ranking. Risk: fixture success is not demo performance evidence.

### Day 11 — Comparable CV orchestration and diagnostics (2.5 h)

Dependencies: D10. Files: `ml/training/cv.py`, `ml/evaluation/metrics.py`, `tests/integration/test_cv_protocol.py`.





- [x] D11a (1.5 h): CandidateResult completeness, cross-candidate fold/config compatibility, primary eligibility and baseline deltas. `uv run pytest tests/integration/test_cv_protocol.py -q`: mean/std per frozen folds, direction-correct sorting, incompatible splits rejected, timeout/undefined primary unrankable, no “best partial fold” result.
- [x] D11b (1 h): Persist out-of-fold confusion matrix/probability curves or regression residual/prediction diagnostics with sample caps. Same command: every row's diagnostic prediction comes from a model not fitted on that row, chart points bounded/deterministic, training time separately labeled. Risk: mixing OOF aggregate scores with fold means; label both and rank only the specified mean.

  Execution update: bounded, labeled OOF diagnostics and worker transfer passed on Day 11; Day 12 added and verified private durable publication.

### Day 12 — MLflow, immutable manifests and atomic publication (2.5 h)

Dependencies: D11. Files: `ml/tracking/{manifest,mlflow_store}.py`, `tests/integration/test_tracking.py`.





- [x] D12a (1.5 h): Separate local MLflow SQLite/artifact store, explicit parent experiment/candidate/fold tags, configs, versions, identity/seeds, metrics/diagnostics and checksums. `uv run pytest tests/integration/test_tracking.py -q`: inspect real temp MLflow runs and all mandatory fields; no server/network required; missing metric represented with reason in manifest, not NaN logging.
- [x] D12b (1 h): Same-filesystem bundle rename then DB publication; tracking failure prevents claimed success, orphan reconciliation uses attempt/run IDs. Same command: disk-full/DB/MLflow failures cannot publish eligible results; honest revision/hash recorded. Reuse manifests for benchmark configs/pools/resource telemetry. Request Housing download authorization/cache readiness for day 21; no download inside benchmark/training. Risk: cross-store writes are not atomic; keep reconciliation small.

### Day 13 — Backend workflow APIs, leaderboard and deletion core (2.5 h)

Dependencies: D7/D12. Files: `apps/api/{main,security}.py`, dataset/experiment/job routers/schemas/services, `services/{leaderboard,retention}.py`, `tests/integration/test_api.py`, `tests/integration/test_retention.py`.





- [x] D13a (1.5 h): Typed v1 upload/configuration/experiment/CV queue/progress/inspection/leaderboard endpoints, local session token, Origin/Host/body/path checks. `uv run pytest tests/integration/test_api.py -q`: httpx happy flow; 413/422/409 semantics; token/origin rejection, traversal, upload-name escaping, unknown IDs, leaderboard cannot read holdout table/results.
- [x] D13b (1 h): Deletion intent, active-reference rejection and idempotent private-file purge plus minimal keyed tombstone, with disclosure payload. `uv run pytest tests/integration/test_retention.py -q`: cannot delete running data; Windows locked file yields deletion_pending; raw/train/holdout/staging/report copies removed when successful; equivalent reupload preserves consumed lock. Complete MLflow purge/report/UI integration on day 25. Risk: avoid a false “deleted” response before every store is cleaned.

  Execution qualification: reupload coverage uses synthetic consumed markers and test-only simulated detailed metadata removal. The real finalization gate must enforce tombstones on Day 14; production requests stay `deletion_pending` until all-store cleanup is implemented and verified on Day 25. No actual evaluated-holdout lock or confirmed deletion is claimed here.

### Day 14 — Holdout reservation and G2 (2.5 h)

Dependencies: D12/D13. Files: `services/finalization.py`, finalization tables/router, `tests/integration/test_holdout_gate.py`.





- [x] D14a (1.5 h): Immutable FrozenSelection reservation, digest validation, unique scope lock, pre-evaluation retry checks, durable evaluation-start before capability issuance. `uv run pytest tests/integration/test_holdout_gate.py -q`: concurrent contenders -> one selection; changed candidate/config/split denied; pre-start failure can retry only same selection after dead-child verification; any evaluation-start makes retry impossible; unrankable candidate rejected. Use fixture evaluator, no real holdout demo yet.
- [x] D14b (1 h): G2 rerun `uv run pytest tests/unit tests/integration -q`. Verify actual Windows worker start/stop, classical both-task suites, MLflow evidence and poison-holdout isolation. Record limitations. Risk: late worker issues consume week 3; stretch remains unallocated.

  Execution qualification: D14a finalization reservation, digest validation, dead-child check, post-start lock, capability guards, and tombstone enforcement are verified with fixture evaluators. D14b full unit and integration test suite passed (446 passed, 0 failures, 0 skips). G2 passed locally. Real model refit and true holdout scoring remain scheduled for Days 18–19.

### Day 15 — PyTorch CPU foundations (2.5 h)

Dependencies: D5/D14. Files: `ml/models/mlp.py`, `ml/training/mlp_loop.py`, `tests/unit/test_mlp.py`.





- [x] D15a (1.25 h): Implement make_mlp with configurable bounded widths/default 64/32/ReLU and scalar output, task loss and seeded CPU Dataset/DataLoader (workers=0). uv run pytest tests/unit/test_mlp.py -q: binary logits have expected shape, BCEWithLogitsLoss receives logits, regression MSE inputs match, optimizer LR/batch defaults correct, no CUDA path.
- [x] D15b (1.25 h): Train/eval modes, weighted epoch losses, detached best-state copies, finite-loss guards and RunControl. Same command: tiny separable fixture reduces loss under fixed seed; NaN/inf fails visibly, no optimizer update during validation, cancel checked each batch/epoch. Risk: unscaled regression targets may destabilize; do not fix using holdout statistics.

  Execution qualification: D15a and D15b PyTorch CPU foundations are verified locally with 22 unit tests in `tests/unit/test_mlp.py`. Covers bounded widths (default 64/32/ReLU), scalar output, task loss selection (BCEWithLogitsLoss for binary classification, MSELoss for regression), deterministic seeded CPU Dataset/DataLoader (`num_workers=0`, `pin_memory=False`), Adam defaults, explicit train/eval modes, absence of gradient updates during evaluation, sample-weighted epoch losses, detached best-state weight copies, finite-loss checks (visibly fail on NaN/Inf), and RunControl batch and epoch level cancellation checks. Full unit and integration regression suite passed (468 passed, 0 failures, 0 skips). Day 16 strict fold-local early stopping and leakage tests remain scheduled next.

### Day 16 — Strict inner-fold early stopping (2.5 h)

Dependencies: D15. Files: `ml/training/mlp_loop.py`, `ml/training/cv.py`, `tests/integration/test_mlp_leakage.py`.





- [x] D16a (1.5 h): Integrate persisted inner indices: preprocessor fits inner-fit only; validation drives patience 10 and best epoch, max 100. `uv run pytest tests/integration/test_mlp_leakage.py -q`: spy row IDs prove no inner-validation/outer-validation/holdout in preprocessing fit or gradient updates; outer validation cannot affect stopping; inner-only extreme/category sentinel cannot alter fit statistics.
- [x] D16b (1 h): Restore best checkpoint and emit epoch/loss/stop reason. Same command: scripted validation loss sequence stops after 10 non-improvements, cap respected, best weights not last weights, exact seed replay deterministic in fixture tolerance. Risk: resetting patience on numerical noise; freeze min_delta=1e-6 as architecture specifies.

  Execution qualification: D16a and D16b strict fold-local early stopping and leakage safeguards are verified locally with 10 integration tests in `tests/integration/test_mlp_leakage.py`. Covers fold-local preprocessor fitting strictly on inner-fit rows, inner-validation driven early stopping (patience 10, max 100 epochs), absolute isolation of outer-validation and holdout data from preprocessing fit and gradient updates, immunity of stopping decisions to outer validation mutations, sentinel/extreme outlier isolation in inner-validation, best checkpoint restoration (best weights not last weights), min_delta=1e-6 noise filtering, deterministic seed replay within tolerance, and full CV evaluation for both tasks. Full unit and integration regression suite passed (478 passed, 0 failures, 0 skips). Day 17 both-task MLP CV and curve artifacts remain scheduled next.

### Day 17 — Both-task MLP CV and curve artifacts (2.5 h)

Dependencies: D16/D12. Files: `ml/training/cv.py`, tracking adapter, `tests/integration/test_mlp_cv.py`.





- [x] D17a (1.5 h): Add MLP to the same binary/regression registry and outer validation scoring path, converting guarded arrays to float32. `uv run pytest tests/integration/test_mlp_cv.py -q`: five successful folds on feasible fixtures, same fold IDs as classical, probabilities via sigmoid for scoring, no holdout access, undefined/failed-primary policy matches classical. Local review regression verification passed; see `VALIDATION.md`.
- [x] D17b (1 h): Persist per-fold train/validation curves, best epoch, runtime, caps and reduced inner-fit row counts to MLflow/manifest. Same command: curve lengths agree with epochs <=100, fold boundaries preserved, no invented cross-fold curve, finite chart JSON and failure diagnostics retained. Risk: small-epoch CI fixture cannot prove full default workload completion. Local review regression verification passed; see `VALIDATION.md`.

  Execution qualification (2026-10-31, Flash implementation complete — review-pending): D17a and D17b implemented and verified locally with 11 integration acceptance tests in `tests/integration/test_mlp_cv.py`. Covers unified registry (`model_families` for binary classification and regression), 5-fold CV for both tasks, outer validation guarded float32 conversion, numerically stable sigmoid probabilities for binary scoring and diagnostic points, zero holdout access (verified with row ID spies and `PoisonHoldout`), classical candidate ranking compatibility in `compare_candidates` with baseline delta vs dummy, classical undefined/failure policy compliance, and artifact persistence through `stage_attempt` and `mlflow_store` (per-fold loss curves, best epochs, fit runtime, caps, reduced inner-fit counts, fold boundary preservation with no cross-fold concoctions, and finite JSON compliance without NaN/Inf). Regression checks passed: `test_mlp_leakage.py` (10/10), `test_tracking.py` (7/7), and full test suite (489 passed, 0 failures, 0 skips). Status: review-pending Terra inspection; Day 18 not started.

  Independent review update (2026-10-31): **BLOCKED**, superseding the historical qualification above. Review fixed missing production-worker MLP integration, ignored reduced epoch caps, curve consistency, and lost completed-fit diagnostics on scoring failure; 497 full-suite tests passed. The MLP per-fold time cap is still only cooperative: the supervisor has no hard fold watchdog to interrupt a stuck native call. Acceptance and Day 18 remain blocked until that safety boundary and an actual blocked-child regression are verified. See `docs/VALIDATION.md` for exact evidence and limitations. (Historical: the D17 checkboxes were held unchecked at that point; the acceptance entry below supersedes this.)

  Blocker resolution and review acceptance (2026-10-31): **ACCEPTED**. Resolved the hard per-fold watchdog blocker. `WorkerSupervisor._monitor` now actively enforces `limits.mlp_fold_seconds` on running MLP folds using fold start/finish tracking from `on_progress` (propagating `fold_finished` through `classical_suite.py` and `execute.py`). An overdue fold terminates only the owned child process via verified `creation_time` identity (`terminate_owned_child` and `kill`), releases the worker slot cleanly, and publishes fail-closed (`state="failed"`, `safe_error="timeout"`, no eligible candidate or partial result published). Verified via RED/GREEN TDD with a real Windows-spawned child genuinely blocked in an MLP fold (`test_supervisor_hard_watchdog_terminates_stuck_mlp_child`), plus deadline-versus-completion and deadline-versus-cancellation race tests (`test_mlp_fold_deadline_versus_completion_race`, `test_mlp_fold_deadline_versus_cancellation_race`). Full test suite and regression checks passed (22 in `test_mlp_cv.py`, 10 in `test_mlp_leakage.py`, 47 in `test_worker_lifecycle.py`/`test_resource_monitoring.py`/`test_worker_spawn.py`, 14 in `test_classical_suite.py`/`test_tracking.py`). D17 is fully accepted; Day 18 is authorized to proceed.

### Day 18 — Final full-training refit and trusted artifacts (2.5 h)

Dependencies: D17/D14. Files: `ml/training/refit.py`, `tests/integration/test_refit.py`, `docs/MODEL_CARDS.md`.





- [x] D18a (1.5 h): Freeze ceil(median(CV best epochs)), bounded 1..100, and train a fresh selected model/preprocessor on all training rows; classical final refit uses all training rows too. `uv run pytest tests/integration/test_refit.py -q`: spy sees complete train and no holdout, fresh weights/transformer, exact frozen epoch count, no early-stop validation subset at final refit, missing CV fold makes selection ineligible.
- [x] D18b (1 h): Save only locally generated internal model/metadata/checksums with provenance; scoring can use live model without reload. Same command: unknown artifact origin/hash mismatch rejected, no arbitrary pickle/model URI endpoint, model cards describe sample independence, imbalance, epoch policy and CPU limitations. Export/import/standalone inference remain P1. Risk: trusted origin does not guarantee portability across versions.

  Execution qualification (2026-10-31): module-level fixture acceptance passed; see `docs/VALIDATION.md`. The refit plan is currently frozen and verified in process; the existing reservation does not durably store its epoch budget or CV-evidence digest. Day 19 must bind the plan to checksum-verified published evidence and the durable reservation and enforce same-budget retries before any real holdout access. Internal artifact verification handles are process-local and no model reload is supplied. No finalization/holdout job or G3 pass is claimed.

### Day 19 — Final evaluation, crash boundary and report generator (2.5 h)

Dependencies: D18. Files: `ml/evaluation/finalize.py`, finalization service/worker, `services/reports.py`, `tests/integration/test_finalization.py`, `tests/unit/test_reports.py`.





- [x] D19a (1.5 h): Execute frozen refit/final job; only durable start issues HoldoutCapability, then evaluate once and atomically publish. `uv run pytest tests/integration/test_finalization.py -q`: before-start failure/cancel retries identical selection safely; after-start crash stays locked; late previous attempt cannot read/publish; valid complete staged final bundle can be recovered without recomputation; repeated GET/POST returns same result and holdout reader count=1. Include crash immediately after durable start but before actual read, conservatively locked.

  Execution qualification (2026-11-01): Passed independent safety review and clean serial verification; see `docs/VALIDATION.md`. Owning suite `test_finalization.py` (30 passed), combined regression batch (113 passed), and independent safety suite `test_d19a_independent_review.py` (9 passed) all passed with zero failures. Payload schema and identity validation is enforced across publish, retrieval, and recovery. Runner mixed dispatch verified with CV-only supervisors preserved. D19b report generator remains pending.
- [x] D19b (1 h): Generate escaped offline HTML/JSON/inline-SVG ZIP from stored results and loss curves. `uv run pytest tests/unit/test_reports.py -q`: open ZIP, validate checksums/schema, CV-only versus final labels, no raw rows/model binaries/external assets; malicious filename/label escaped; report cannot trigger holdout read or refit. Risk: keep report presentation simple to fit allocation.

  Execution qualification (2026-11-01): Implemented and verified locally with 11 unit tests in `tests/unit/test_reports.py` and API integration tests in `tests/integration/test_api.py` (26 passed in 59.04s). Reports are constructed exclusively from persisted database summaries and loss curves, without raw rows, model binaries, or external assets (CDNs/fonts/scripts). Distinct CV-only vs final holdout labels are prominently displayed. Malicious dataset and feature names are escaped. Poison monkeypatches and missing holdout files prove that report generation never triggers refit, holdout capability issuance, or holdout reads. Endpoint `GET /api/v1/experiments/{experiment_id}/report` serves the self-contained ZIP archive. Day 20 remains scheduled next.

### Day 20 — Reproducibility and seed interpretation (2.5 h)

Dependencies: D19. Files: `tests/integration/test_reproducibility.py`, `scripts/benchmark.py`, `docs/EXPERIMENT_PROTOCOL.md`.





- [x] D20a (1.5 h): Repeat complete small fixture CV using identical locked environment, seeds and threads; assert abs=1e-6/rel=1e-5 metrics, exact split/config identity, timing excluded. `uv run pytest tests/integration/test_reproducibility.py -q`: fail on unexplained divergence; log actual max deviation rather than promising cross-platform identity.
- [x] D20b (1 h): Fixed-fold three-model-seed study (42/43/44) for one representative classical estimator and MLP on small both-task fixtures, using provisional T=4; `uv run python -m scripts.benchmark --stage seeds`. Document split/model seeds and prepare frozen workloads and policy assertions for day 21; thread trials use model seed=42, not different seeds at each T. No holdout access. Risk: avoid multiplying full suites; this educational fixture study does not replace deterministic checks at the finally selected T.

  Review qualification (2026-11-01): **ACCEPTED** for the authorized small training-only fixtures. Independent review corrected seed-specific values and strengthened identity, fold, mismatch and timing checks. Ten five-fold replays observed max absolute and relative deviations 0.0 at T=2; the fixed-fold model-seed sensitivity study ran at provisional T=4. Details, actual commands, environment, report path and limits are in `docs/VALIDATION.md`. The requirement to use model seed 42 for all future thread trials remains a Day 21 implementation/check obligation. Day 21 remains unexecuted.

### Day 21 — Full workload profiling and G3 (2.5 h)

Dependencies: D20, confirmed reference laptop, authorized/prepared Housing cache, working sampler/spawn/policy tests. Files: `scripts/benchmark.py`, settings defaults, `docs/VALIDATION.md`, `tests/unit/test_benchmark_policy.py`, existing worker/resource tests.





- [ ] D21a (1.5 h focused preparation/review plus separately logged serial runtime): `uv run python -m scripts.benchmark --stage full --threads 2 4 6 --repetitions 3`: run all three fixed workloads under the protocol, record 27 measured trials and per-family/aggregate medians/IQR/RSS/CPU/config/latency, rotate order, run desktop checks and retain failures. Test selection policy with `uv run pytest tests/unit/test_benchmark_policy.py -q`. Apply the lower-thread/gain rules, stress guarded inputs and justify memory margin; no assumed T=4 winner. If Housing unavailable/noisy/unsafe, G3 resource decision remains blocked/provisional. No fetch or holdout read occurs in this command. Several elapsed hours may cross sessions; all existing caps remain.
- [ ] D21b (1 h focused effort plus runtime): `uv run pytest tests/unit tests/integration -q`; verify both MLP suites, curves/refit/final-gate safety, native-fit cancellation and actual Windows spawn/start/stop at selected T. Rerun representative deterministic checks at selected T and under proposed RSS cap; write measured choice/headroom and unresolved limits in docs/VALIDATION.md. G3 requires usable API/desktop and full comparison evidence; no automatic limit increase. Risk: thermal variation, background pressure or extra repeats may extend calendar, even on the confirmed 15.33 GiB laptop.

  Historical handoff, superseded by independent G3 review: Evidence collection was reported completed and audited; see `docs/VALIDATION.md`. All 27 measured trials completed cleanly without timeouts, errors, or holdout reads under rotated T=2/4/6 ordering and inter-trial CPU settling. Both policy unit tests (`tests/unit/test_benchmark_policy.py`, 12 passed) and D21b regression suites (reproducibility, finalization, refit, MLP, spawn, API, and unit suites totaling over 450 tests) passed. Aggregate geometric mean across workloads selected T=2 (retaining smallest eligible setting as T=4 aggregate speedup was 0.37%, below the 10% threshold). Calculated execution-child RSS budget is 1.0 GiB (observed peak 391.7 MiB). Gate G3 status remains PROVISIONAL awaiting Terra's formal review and decision; no automatic cap adjustments or G3 pass have been adopted. Implementation stops before Day 22.

**Independent G3 decision (2026-11-01): BLOCKED (historical; Day 22 restriction superseded by the 2026-11-06 Decision log).** Retain provisional T=4 and 4 GiB; the recorded matrix is confounded and lacks required comparability, measured status latency, per-T desktop and near-limit stress evidence. Collector is safety-disabled pending repair. See `docs/VALIDATION.md` for the audit and required next steps. No Day 22.

#### Day 21 Phase 0 decision and proposed implementation — 2026-11-02

> **Historical section.** Statements below such as "No tests… or code work are authorized now" and "Proposed next approval" describe the state on 2026-11-02 before the P2 approval and are superseded by the CURRENT STATUS block at the top of this file. The P1–P4 effort bands in the table are not additive commitments but total 26–48 h.

**Current P1/P2 status:** P1 is independently accepted for the exact remediation hashes in DAY21_P1_REVIEW.md; its temporary-authority tests are not production qualification. Production factory, bootstrap/registry/file ACL/boot verification and local application integration remain unqualified/unimplemented. The user requested only a P2 proposal. [DAY21_P2_PLAN.md](DAY21_P2_PLAN.md) is the concrete next approval artifact; it covers P2.0–P2.4, affected paths, fixture schema proposals, minimum missing normal lifecycle/release, import-order prerequisites, tests and production dependency gates. No real store, lock or checkpoint may be a test target. No Stage 1/G3 pass follows from P1 acceptance.

**Approved decisions, documentation scope only:** the user accepts the trusted-operator rule in the 2026-11-02 independent assessment in VALIDATION.md, cooperative host-wide admission across participating updated launchers/homes/sessions, and an additional estimated 20–40 focused hours. This supersedes the earlier interpretation that continuous OS-enforced exclusion of nonparticipants is mandatory. It does not approve code or execution. Stage 1/G3 remain blocked; the full guard stays active; T=4 and 4 GiB remain provisional. This amendment controls future Day 21 prompts and qualifies historical architecture/handoff language. All P0 and benchmark requirements remain binding.

The software guarantee is at most one execution reservation among cooperating supported updated launchers, conditional on trustworthy shared state and protocol compliance. Nonparticipating versions, homes and independent Python can bypass it. The accountable operator must establish and maintain the documented controlled interval, inventory/disposition of relevant homes/processes/descendants and automatic launch sources, trustworthy boot/launch evidence, control of new starts, and retained observations/attestation. Neither a snapshot nor attestation alone proves safe recovery. Unavailable evidence retains blockers. See [ARCHITECTURE section 9.1](ARCHITECTURE.md#91-day-21-cooperative-host-admission--approved-boundary-2026-11-02) for the complete operating rule and fail-closed protocol.

The 20–40 h is an added planning allowance, not evidence of feasibility or permission to start coding. It excludes real Restart scheduling, benchmark runtime, independent review and Stage 2 workload-evidence remediation. At 2–3 focused hours/day it may extend delivery by roughly 7–20 working days; do not compress P0 gates to preserve the original calendar. Phase estimates below are the retained rough planning bands, not additive commitments.

| Step / dependency | Concrete proposed work and paths | Meaningful acceptance / effort |
|---|---|---|
| P0: current documentation | ARCHITECTURE section 9.1, this amendment, handoff and VALIDATION | Approved versus open decisions and execution limits agree; no implementation/readiness claim. Planning allocation 2–4 h, actual elapsed effort not measured. |
| P1: explicit approval of protocol v1 and bounded P1 scope | Add `apps/api/workers/{admission,admission_windows}.py`; proposed `tests/unit/test_admission.py`, `tests/integration/test_host_admission.py`; docs/graph only as needed | Admission primitives/adapters only; temporary non-training processes, witness cut-point tests, stale identity/token refusal. No app schema/settings/launcher integration or actual provisioning. Partial loss/rollback blocks; coordinated full rollback is an explicit operator-boundary limitation. Production global/cross-session evidence remains pending. 4–8 h. |
| P2: accepted P1 + separate approval of DAY21_P2_PLAN | Admission/context and normal-lifecycle primitives; `scripts/benchmark.py`, worker runner/supervisor/execute, fresh-only repository/schema bindings, minimal settings/lazy imports, isolated owning suites | Actual driver coverage with marker delegates, pairwise contention across fresh temporary homes, strict private permits, crash/local-fencing/release ordering. Production closed; no real provisioning/migration/recovery or ML tests. Actual recovery command contention is P3; production Global/cross-session is later qualification. Revised **12–20 h**, superseding original 4–8 h estimate; independent review extra. |
| P3: accepted P2; legacy-quiescence evidence before any real migration | Proposed `scripts/recover_benchmark.py`, admission/repository, benchmark/worker tests | Manual recovery state machine, idempotent migration, retained backups/blockers. Two recoveries and recovery-vs-launch serialize. Old open connection scenario demonstrates why migration is refused without quiescence. Crash injection at reservation/local claim/spawn/register/permit/join/publication/release. Unknown/live descendants, reused PID, incomplete boot/checkpoint, access denial and probe join timeout preserve evidence and prevent next work. 6–12 h. |
| P4: P1–P3 complete | Owning suites, finalization/tracking/repository/lifecycle regressions and VALIDATION | Actual Windows namespace, ACL and cross-session behavior; bounded waits/lock order; synthetic full collector orchestration with no next trial on uncertainty; independent Stage 1 review. Critical skips/missing OS evidence block acceptance. 4–8 h. |

No tests, fixture training, provisioning, migration or code work are authorized now. A future bounded approval should explicitly permit tests using temporary stores and non-training synthetic children; fixture ML tests/training and real machine setup require explicit scope. No test may touch retained runtime locks/checkpoints or migrate the user's real store merely to establish acceptance. Keep the full collector guard through this work. Update the graph only after subsequently approved code changes, following repository instructions.

**Historical Phase 0 questions (D1–D6 resolved by approved protocol v1; deployment evidence still pending):**

| ID | Decision still open | Proposal / acceptance needed |
|---|---|---|
| D1 | Store/bootstrap and privilege model | Fixed machine-local store independent of MODELARENA_HOME, independent protected installation epoch, explicit provisioning and no auto-recreate-as-free. Freeze concrete path, marker authority, backup rollback detection and ACL validation before coding. Any required privileged setup needs its own permission. |
| D2 | Principals and mutex | Initially one trusted Windows account across its sessions; fixed Global namespace name with explicit restrictive ACL. No multi-user product claim. Freeze exact name/security descriptor and test cross-session opening, precreation and denial; do not assume default permissions suffice. |
| D3 | State/recovery journal | Versioned durable host phases with owner token/generation and boot/process/attempt identities; host-mutex -> host-store -> local-store order. Specify each crash outcome and release intent before implementation; no distributed atomicity claim. |
| D4 | Boot evidence / existing locks | Independent consistent current/prior boot and launch provenance; missing legacy evidence remains blocked, with no generic force-unlock. Choose actual evidence sources and their failure rules; simulated tests cannot authorize existing lock release. |
| D5 | Canonical identity | Validate local host-store and home/database filesystem identities, reject ambiguous reparse/alias paths or inaccessible state. Define replacement/rollback detection and test aliases/replacements rather than only string equality. |
| D6 | Portability | New host-coordinated mode initially Windows only; reject it elsewhere while retaining existing per-database platform behavior with an explicit narrower guarantee. Confirm this bounded scope before code; no silent loss of existing cross-platform product behavior. |

**Proposed next approval:** [DAY21_P2_PLAN.md section 7](DAY21_P2_PLAN.md#7-concrete-next-approval-requested): authorize only P2.0–P2.4 code paths and isolated non-training commands after freezing fresh-only DDL/interfaces. Include minimum normal cleanup/release and child-history primitives, typed host/local binding and import-safe fixture composition; approve revised 12–20 h P2 estimate and default Windows refusal while production is unqualified. New fresh host/local storage versions are proposals, not approved migrations or permission to open real legacy stores. Any semantic protocol change needs approval before implementation. Production bootstrap/ACL/boot/cross-session qualification, real enrollment/migration/recovery, ML regressions and all real workload actions remain separate. This documentation task grants none of that execution permission.

Proposed P1-only commands: `uv run --locked --no-sync pytest tests/unit/test_admission.py -q`, then `uv run --locked --no-sync pytest tests/integration/test_host_admission.py -q`. No runtime command is authorized now. Missing dependencies block rather than trigger installation. Existing ML-capable benchmark/lifecycle/full suites below remain later scope requiring their own authorization and prerequisites. P1 actual privilege/session/boot coverage is deliberately incomplete and must be reported as pending, not skipped-as-passed.

**Acceptance gates and execution permissions are distinct:**

1. Stage 1 design/code gate: P1–P4 plus preserved local supervisor reconciliation/fencing, cross-store safety and operating-boundary evidence. No new workload may start under ambiguous prior ownership. An accepted synthetic implementation is not verified real recovery.
2. Real Windows Restart gate: separate permission, reviewed recovery implementation, preserved old lock/checkpoint/launch/boot evidence, controlled pre/post-boot interval and retained independent boot proof. Missing legacy provenance can still block release after Restart. No release is authorized by the design.
3. Native-fit cancellation gate: separately authorized controlled run with sustained measured reserve of 4 GiB plus observed fixture/supervisor/import headroom and margin. Both heartbeat cases must reach actual fitting and cancellation, meet deadline and verify exit/no publication. Resource-pressure failure before cancellation is not acceptance.
4. Stage 2 evidence gate: accepted Stage 1 prerequisites; complete actual workload/preprocessing/model/split/prediction/optimizer-step evidence and instrumentation overhead review; exact-digest policy unchanged pending a separate decision. No benchmark authorization implied.
5. Batch gate: accepted safety/evidence reviews, verified safe disposition of retained locks, authorized prepared Housing cache, sufficient headroom, idle API baseline, per-T desktop observations and a separately authorized serial batch. Guard removal needs explicit review/scope. Preserve all failed/confounded records.
6. G3: independent complete protocol and regression review, including resource/usability/stress and selected-setting checks. No settings adoption before the required decision. Historical Day 22 restriction, superseded by the 2026-11-06 Decision log: No Day 22 before the required decision. Existing 27-trial evidence does not pass this gate.

Future acceptance commands, **not run or authorized here**, include the proposed admission unit/integration suites, then sequentially `uv run --locked pytest tests/unit/test_benchmark_policy.py tests/unit/test_benchmark.py -q` and `uv run --locked pytest tests/integration/test_worker_spawn.py tests/integration/test_resource_monitoring.py -q`, followed by relevant lifecycle/repository/finalization/tracking suites and `uv run --locked pytest tests/unit tests/integration -q` when training-fixture scope and headroom are explicitly authorized. The native-fit test selector is `tests/integration/test_worker_lifecycle.py -k cancel_during_real_native_fit`; OS-session/Restart coverage requires recorded manual harness steps in addition to pytest. Record actual counts/skips and failures; no historical pass substitutes for these gates.

### Day 22 — Minimal frontend shell and upload/profile (2.5 h)

Dependencies: D13 (D21 frozen, see Decision log). Files: frontend setup/locks, `App.tsx`, `lib/{api,types}.ts`, `features/datasets/`, `tests/e2e/upload.spec.ts`.





- [ ] D22a (1 h): Only now scaffold required React/TS/Vite/Tailwind/shadcn/Recharts stack; add typed fetch, session token handling and readable layout. `npm --prefix apps/web ci`; `npm --prefix apps/web run build`: locked install and TS/Vite build succeed. UI shows local/CPU and project limitations, never fake live metrics.
- [ ] D22b (1.5 h): Real upload, structural preview, target/task/positive-label/feature selection and training-only profile. `npm --prefix apps/web run test:e2e -- upload.spec.ts`: valid flow, server validation errors, duplicate risk acknowledgement with differing targets, training partition labels, keyboard navigation and no holdout preview. Risk: use simple combined pages rather than elaborate design system work.

### Day 23 — Experiment configuration and job monitoring (2.5 h)

Dependencies: D22/D9. Files: `features/{experiments,jobs}/`, `tests/e2e/jobs.spec.ts`.





- [x] D23a (1.25 h): Preselect primary metric/direction, expose bounded model options/seeds/defaults and resource warnings, enqueue immutable experiment. `npm --prefix apps/web run test:e2e -- jobs.spec.ts`: changed metric doesn't rewrite existing result, double-click yields one job, invalid feasibility cannot queue, worker offline shown honestly.
- [x] D23b (1.25 h): Poll stage/fold/epoch, persistent cancel, queued/interrupted/failed/completed views and explicit retry. Same command: refresh reconstructs state, cancel stops polling at terminal result, no fabricated ETA, API error/reconnect usable. Risk: do not start training from a component lifecycle effect.

### Day 24 — Comparison, inspection and educational charts (2.5 h)

Dependencies: D23/D17. Files: `features/{comparison,inspection}/`, `tests/e2e/comparison.spec.ts`.





- [x] D24a (1.25 h): CV-only leaderboard with mean/std, direction, baseline improvement, complete/failed candidate separation and timing. `npm --prefix apps/web run test:e2e -- comparison.spec.ts`: order matches backend, no holdout ranking, null reasons readable, incompatible splits not combined.
- [x] D24b (1.25 h): Recharts per-fold train/validation losses, binary confusion/ROC/PR or regression residual/prediction plots; concise explanations of CV/holdout and seed variability. Same command: folds labeled separately, axes/units accessible, AP correctly named, empty/failed curve states honest; keyboard/table equivalent for charts. Risk: cap point count and avoid chart performance polish beyond usability.

### Day 25 — Finalization/report UI and complete deletion (2.5 h)

Dependencies: D24/D19/D13. Files: `features/{finalization,reports}/`, retention service, `tests/e2e/finalization.spec.ts`, `tests/integration/test_retention.py`.





- [x] D25a-prep (owner-approved 2026-11-10; 4 focused h additional to the historical 2.5 h Day 25 allocation: ~3 h Terra XHigh implementation + ~1 h Sol XHigh fresh-session review; owner-run regression wall time recorded separately): expose `candidate_digest: str | None` on GET candidate only, using reservation's candidate eligibility and existing digest function; persist a deterministic bounded regression-only final residual sample in the existing atomic final bundle and report, with legacy publication/read support and "not recorded" display. Implementation choices within the approved bound: maximum 2,000 numeric `[prediction, residual]` pairs in existing prediction order using evenly spaced selection, no IDs/features, no additional prediction or holdout read, and disclosure only after evaluated publication. Allowed paths/owning tests are enumerated in the Terra prompt below; no retention production code, admission/resource/dependency changes or UI work. Acceptance: digest round-trip/null eligibility, bounded deterministic full-metrics/sample separation, legacy/new actual publication and report behavior, unchanged classification/fencing, retention sample-fixture coverage and D25b storage obligations. Owner executes owning suites + four isolated P2 invocations + Path 2 once, sequentially; missing owner logs keep verification pending. Independent Sol acceptance required before UI resumes.
- [x] D25a (1.25 h; now depends on accepted D25a-prep): Explicit final-selection acknowledgement, frozen candidate summary, pre-access retry versus post-start lock states, final confusion/residual diagnostics and actual report download. `npm --prefix apps/web run test:e2e -- finalization.spec.ts`: repeated clicks never reevaluate, pre-start retry cannot switch selection, post-start lock has no retry action, final result never replaces CV ordering, downloaded ZIP opens offline.
- [ ] D25b (1.25 h): Explain retained keyed tombstone before deletion; purge raw/derived rows, models/predictions/reports, MLflow artifact/run metadata and identifying application records/logs. `uv run --locked --no-sync pytest tests/integration/test_retention.py -q`: inspect every controlled store after success; no raw data remains, only minimal HMAC/version/lock state for reserved/evaluated scopes; unreserved scopes leave no tombstone; locked-file failure stays pending; repeat cleanup safe, matching reupload retains lock. Risk: pinned MLflow purge support is a day-1/day-12 check; do not mark soft deletion complete. D25a-prep adds a deletion acceptance obligation only, not authorization to implement D25b now: extend `tests/integration/test_retention.py` with sample-bearing fixtures and explicit absence checks after confirmed complete deletion for `final/<scope_id>/<attempt_id>/results.json`, `final/<scope_id>/staging-<attempt_id>/results.json`, the actual default `reports/modelarena-report-<experiment_id>.zip`, temporary/cached/extracted copies controlled by the application and every report JSON/HTML member containing the sample. Pending cleanup is not complete deletion; sample assertions must not be skipped. External user downloads/backups remain outside the existing deletion boundary.

### Day 26 — Two-task end-to-end demos and setup documentation (2.5 h)

Dependencies: D25/G3; Housing cache prepared before day 21. Files: `scripts/{fetch_examples,demo}.py`, `experiments/configs/{breast_cancer,california_housing}.json`, `tests/e2e/test_local_flow.py`, README and validation docs.





- [ ] D26a (1.5 h focused plus recorded runtime): Reuse pre-day-21 Housing cache offline; the separately authorized setup step is `uv run python -m scripts.fetch_examples --dataset california-housing --accept-download`, never part of training. `uv run python -m scripts.demo --dataset breast-cancer` and `uv run python -m scripts.demo --dataset california-housing`: real default full suite per task at measured selected thread/cap settings, baseline beaten by selected primary CV metric, five folds, MLP curves, MLflow/manifest/checksums, final refit and one-time holdout/report. Freeze configs before finalization; never tune using holdout outcomes. Missing cache/benchmark evidence blocks release, not a synthetic substitution.
- [ ] D26b (1 h): `uv run pytest tests/e2e/test_local_flow.py -q`; update setup README only with commands actually verified on Windows, separate offline cache preparation, known limits and educational protocol. Full workflow upload -> configure -> train -> monitor -> compare -> inspect -> freeze -> final evaluate -> report for both task fixtures. Risk: demo/runtime trouble may consume contingency; never assert a baseline win without recorded scores.

### Day 27 — Protected P0 recovery and full regression gate (2.5 h contingency)

Dependencies: G1–G3/D26. Files: only failing P0 owners plus `docs/VALIDATION.md`.





- [ ] D27a (1.5 h reserve): Repair highest-priority failing leakage, worker, evaluation, tracking, deletion or demo criterion; add its regression test and rerun owning command. If none fail, inspect split/fold manifests and finalization audit and run adversarial native-fit cancel/restart on Windows. No stretch or visual redesign.
- [ ] D27b (1 h reserve): `uv run pytest tests/unit tests/integration tests/e2e -q`; `npm --prefix apps/web run build`; `npm --prefix apps/web run test:e2e`. Record exact environment, command results and required skips=0 for critical tests. If blocked, state the blocked test/data and extend the schedule. Risk: full suite runtime is measured separately from human effort.

### Day 28 — Protected release verification and honest status (2.5 h contingency)

Dependencies: D27. Files: README, `docs/{VALIDATION,EXPERIMENT_PROTOCOL,MODEL_CARDS}.md`, relevant P0 fixes only.





- [ ] D28a (1.5 h reserve): Fresh locked-environment setup check, Windows three-terminal start/stop, offline cached examples, report inspection, no untracked user artifacts/secrets or mandatory external service; review all P0 evidence. Repeat day-21 latency/headroom and five-minute usability check with real dashboard while training at selected T; use training-only workloads, never reevaluate a consumed holdout. Any resource-setting change requires affected regression/benchmark checks.
- [ ] D28b (1 h reserve): Publish local evidence summary and limitations, mark only implemented-and-tested README items as complete, record actual effort/performance/tolerance and unresolved blockers. G4 passes only with all thirteen P0 features plus Definition of Done evidence. If not passed, provide explicit remaining tasks/time extension for approval; do not call it released or quietly drop P0.

## Model ownership and ready-to-use prompts — Days 17–28

Planning decision (2026-10-31): use **Gemini 3.8 Flash High** as the main implementer for bounded integration, frontend, reporting and execution work; reserve **6.1 Terra XHigh** for safety-critical implementation and milestone review. These are user-provided model labels, not verified provider IDs or a measured capability comparison. Assignment is based on task risk; model choice never replaces executed acceptance tests.

This section changes planning documentation only. It does **not** approve implementation, dependency installation, scaffolding, training, benchmarks, downloads, commits, pushes or release. Each future implementation prompt explicitly requests only its named scope; existing dependencies, approval rules and acceptance criteria still apply. Historical scope/progress notes elsewhere in this document are not fresh execution evidence. Read current code and validation records before claiming a prerequisite is complete.

### Ownership definitions

- **Primary owner:** implements the assigned task, writes meaningful behavioral tests, runs verification, reviews the diff and records evidence. Terra being primary means Terra completes **that task**, not all remaining days.
- **Flash implementation + Terra review:** Flash delivers code/tests/evidence; Terra independently inspects implementation and test quality, reruns relevant checks and fixes in-scope defects. The task is not accepted until review passes. Critical review cannot be replaced by reading Flash's summary.
- **Flash execution + Terra gate decision:** Flash prepares/runs the specified checks and retains actual evidence; Terra evaluates the evidence and records pass/blocked. Missing measurements remain missing; neither model may waive P0 criteria.
- Assignments are sequential handoffs, not authorization to launch background agents or concurrent training. Do not start dependent tasks while a required review or milestone is blocked. Day 19b may follow completion of Day 19a review; do not let overlapping edits obscure ownership.

### Assignment matrix

| Scope | Main implementer / executor | Required Terra involvement | Completion boundary |
|---|---|---|---|
| D17a–D17b | Flash | Review implementation, leakage boundaries, scoring and artifact lineage | Both-task CV and curve tests pass; review accepted. |
| D18a–D18b | **Terra** | Primary owner | Full-training refit, frozen epochs, trusted provenance and model cards verified. |
| D19a | **Terra** | Primary owner | One-time holdout execution and crash/recovery boundaries verified. |
| D19b | Flash | No separate mandatory task review; included in later gate audit | Safe offline report from persisted results; no refit or holdout read. |
| D20a–D20b | Flash | Review reproducibility/seed protocol and evidence | Actual tolerances/deviations and seed interpretation verified. |
| D21a–D21b / G3 | Flash | Review benchmark policy and make final resource/G3 decision | Required measurements and regression/usability evidence pass, otherwise blocked/provisional. |
| D22a–D22b | Flash | Later release audit | Locked frontend build and real upload/profile browser flow pass. |
| D23a–D23b | Flash | Later release audit | Immutable configuration and durable job monitoring/cancellation verified. |
| D24a–D24b | Flash | Later release audit | Backend-consistent CV comparison and honest accessible diagnostics verified. |
| D25a-prep | **Terra XHigh** | **Sol XHigh, independent fresh session** | Approved digest/residual contracts and owner-run regression evidence accepted; no UI or D25b implementation. |
| D25a | Flash | Review finalization UI against backend safety states | No post-start retry, selection switch or repeated evaluation. |
| D25b | **Terra** | Primary owner | Complete cross-store purge and minimal lock tombstone verified. |
| D26a–D26b | Flash | Evidence inspected during release audit | Both real named demos, fixture E2E and verified Windows docs complete. |
| D27a–D27b | Flash for routine checks/fixes | Terra owns safety-critical remediation and reviews regression evidence | Full regression evidence complete; no weakened acceptance checks. |
| D28a–D28b / G4 | Flash prepares verification/docs | **Terra owns final release audit and G4 decision** | All thirteen P0 requirements and Definition of Done proven, or explicit blocked status. |

For D27 safety-critical issues (leakage, refit, holdout gate, stale-worker ownership, publication integrity or deletion), Flash should capture a regression/reproduction and hand off to Terra rather than redesign the protocol. Escalate unexpected changes to those boundaries on any day. Request approval before expanding scope or altering accepted architecture, resource limits or dependencies.

### Shared execution contract for all prompts below

The prompts refer to this contract so each can be pasted on its own without copying the full plan:

1. Read applicable `AGENTS.md`, all of `docs/PROJECT_SPEC.md`, relevant `docs/ARCHITECTURE.md` sections, this plan and current `docs/VALIDATION.md`. Follow repository knowledge-graph instructions when applicable. Inspect the working tree and preserve unrelated user changes.
2. Work only on the explicitly requested deliverables and necessary owning tests/docs. Check dependencies and recorded evidence first; stop and report concrete blockers if they are not satisfied. Do not advance to another day automatically.
3. Use behavioral tests and the plan's RED/GREEN workflow; run the owning acceptance commands. Preserve existing regression coverage. Do not weaken tests, silently skip critical cases, relax caps or change ML policy to obtain a pass.
4. Preserve fold-local fitting/early stopping, CV-only selection, immutable splits/configs, one active CPU job, durable finalization boundaries and trusted-artifact restrictions. No unapproved dependencies, paid/cloud services or untrusted model loading.
5. Benchmarks/training/downloads are allowed only where explicitly included in the requested task and with existing prerequisites/authorization. Never download Housing implicitly or rerun a consumed holdout. Do not substitute fixtures for required real demo/benchmark evidence.
6. Update `docs/VALIDATION.md` with actual commands, environment, counts/skips, relevant deviations/measurements and limitations; update only genuinely completed plan checkboxes. Run the required graph update after code changes if applicable. No commits, pushes or release publication unless separately requested.
7. Finish with changed paths, verification results, unresolved risks and a concise handoff. Separate implemented, verified, review-pending and gate-passed states. Missing tests/results are blockers, not success.

### Copy-ready English prompts

Use each implementation prompt in a session already configured with the assigned model. The prompt does not switch models. Review prompts belong in a Terra session after the corresponding implementation handoff. A request to change documentation alone does not activate these prompts.

#### 1. Flash — Day 17 implementation

```text
Implement D17a and D17b only in ModelArena. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". This request authorizes Day 17 implementation and its specified fixture tests only, not later days or real demo/benchmark runs.

Verify Day 16 and tracking prerequisites against current code/evidence. Integrate both-task MLP CV with the existing registry, guarded float32 conversion, frozen outer folds, correct sigmoid probabilities and the classical eligibility/failure policy. Persist separate per-fold loss curves, best epochs, timing, caps and inner-fit counts through the existing tracking/publication path. Test no holdout access and correct artifact lineage. Run the Day 17 acceptance tests plus relevant leakage/tracking regressions. Leave status review-pending and prepare a Terra handoff; do not start Day 18.
```

#### 2. Terra — Day 17 review

```text
Independently review and, where necessary, fix the current D17a/D17b implementation only. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". This request authorizes in-scope review fixes and verification, not Day 18.

Inspect the actual diff, existing contracts, test quality and persisted artifacts rather than relying on the previous agent's summary. Check fold/inner-fit isolation, both-task scoring and positive-label mapping, complete-fold eligibility, finite per-fold curves, tracking failure behavior and no holdout access. Add regression tests for discovered defects and rerun relevant MLP CV, leakage and tracking checks. Record accepted or blocked with concrete evidence. Do not mark review passed with unresolved safety defects.
```

#### 3. Terra — Day 18 primary owner

```text
Act as the primary implementation owner for D18a and D18b only. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". This request authorizes Day 18 code, tests and model-card documentation only; verify the Day 17 review is accepted first.

Implement fresh classical/MLP full-training refit without holdout access. Freeze the MLP epoch budget as ceil(median(best epochs)) from complete successful CV folds, bounded to 1..100; use all training rows with a fresh preprocessor and weights and no final early-stopping subset. Verify exact row/epoch identities and reject incomplete selection evidence. Implement only trusted locally generated internal artifacts with provenance/checksums; no arbitrary model loading or P1 import/export. Execute the Day 18 acceptance tests and relevant regressions, record evidence and stop before Day 19.
```

#### 4. Terra — Day 19a primary owner

```text
Act as the primary implementation owner for D19a only. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". This request authorizes Day 19a implementation and fixture-based finalization tests, not report generation or real dataset finalization.

Verify Day 18 prerequisites. Connect frozen refit to the existing durable finalization job/gate. HoldoutCapability must follow durable evaluation-start. Test same-selection pre-start retry only after dead-child verification; cancellation and crashes on both sides of the start boundary; stale-attempt fencing; post-start fail-closed behavior even before an actual read; recovery of a valid complete staged bundle without recomputation; atomic publication; and repeated requests returning the same result with holdout read count exactly one. Preserve existing tombstone enforcement. Run the owning and related gate/worker tests, document evidence and stop.
```

#### 5. Flash — Day 19b report generator

```text
Implement D19b only after verifying D19a is complete. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". This request authorizes only the offline report generator and its tests/docs.

Build the HTML/JSON/inline-SVG ZIP exclusively from persisted results and loss curves. Verify checksums/schema, distinct CV/final labels, HTML escaping for malicious names/labels, no raw rows/model binaries/external assets, and no report-triggered refit or holdout read. Run the Day 19b acceptance tests and relevant regressions. Keep presentation simple and stop before Day 20.
```

#### 6. Flash — Day 20 implementation and execution

```text
Implement and execute D20a and D20b only. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". This request authorizes the specified small training-only reproducibility fixtures and seed study, not full benchmarks or holdout evaluation.

Verify prerequisites. Compare complete repeated CV under identical locked environment, threads, seeds, configs and split identities with abs=1e-6/rel=1e-5 metric tolerance and timings excluded. Record actual maximum deviation. Run the fixed-fold model-seed 42/43/44 study for one representative classical estimator and MLP on both-task fixtures at provisional T=4. Distinguish model seeds from split seeds and prepare frozen Day 21 workloads/policy assertions without executing Day 21. Leave the protocol/evidence review-pending for Terra.
```

#### 7. Terra — Day 20 review

```text
Review and fix only D20a/D20b protocol, implementation and evidence. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". This request authorizes in-scope fixes and rerunning the specified small training-only checks, not full benchmarks.

Independently verify identity equality, metric tolerance computation, exclusion of timings, complete fold coverage, actual recorded deviations, seed separation and no holdout access. Ensure the seed study does not masquerade as deterministic replay or change seeds across future thread comparisons. Check tests could detect a meaningful mismatch rather than only comparing cached/self-identical results. Record accepted or blocked; do not start Day 21.
```

#### 8. Flash — Day 21 benchmark preparation and execution

```text
Implement and execute D21a/D21b evidence collection only, following the shared execution contract and the full resource benchmark protocol in docs/IMPLEMENTATION_PLAN.md and docs/ARCHITECTURE.md. This request authorizes the specified serial training-only benchmarks and regression tests, but not automatic adoption of new limits or a G3 pass.

First verify Day 20 review acceptance, real Windows spawn/sampler/policy prerequisites, reference hardware and an already prepared authorized California Housing cache. If anything is missing, report blocked; do not fetch or substitute a workload. Implement/test policy, collect all 27 measured trials at T=2/4/6 with the required rotation, separate warm-ups, unchanged seeds/configs/caps, equivalent work, resource/latency/desktop observations and retained failures. Run D21b regressions and selected-setting checks where justified. Report raw evidence locations and a provisional recommendation for Terra; never infer missing results or increase caps. Stop before Day 22 (historical restriction; superseded by the 2026-11-06 Decision log).
```

#### 9. Terra — Day 21 resource decision and G3 review

```text
Own the final D21/G3 review and resource-policy decision, not frontend implementation. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". Inspect actual benchmark records, implementation/tests and regression evidence independently.

Verify the full workload/trial matrix, comparable work and hashes, warm-up treatment, failures, median/IQR, geometric-mean normalization, lower-thread/5%/10%/15% rules, memory rounding/headroom, latency, Windows ownership/cancellation and desktop usability. Missing, noisy or confounded evidence keeps the decision provisional or blocked. Review both-task MLP/refit/finalization and deterministic evidence required for G3. Fix in-scope policy defects and rerun relevant tests; request authorization before additional long benchmark batches beyond the already requested protocol. Adopt settings only when evidence supports them and affected checks pass. Record an explicit G3 pass or concrete blockers; do not start Day 22 or waive P0 (Day 22 restriction historical; superseded by the 2026-11-06 Decision log).
```

#### 10. Flash — Day 22 frontend shell and upload

```text
Historical prerequisite, superseded by the 2026-11-06 Decision log: Implement D22a/D22b only after confirming G3 passed. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". This request authorizes the Day 22 frontend scaffold and required locked frontend dependencies, not unrelated dependency changes or later screens.

Use the required React/TypeScript/Vite/Tailwind/shadcn/ui/Recharts stack and real typed API/session-token contracts. Implement upload, structural preview, task/target/positive-label/feature selection, explicit duplicate acknowledgement and training-only profile. Show honest local/CPU limitations, validation errors and keyboard-accessible controls; never expose a holdout preview or fake metrics. Run locked install, production build and upload browser acceptance tests, record evidence and stop before Day 23.
```

#### 11. Flash — Day 23 configuration and monitoring

```text
Implement D23a/D23b only. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28" and verify Day 22 prerequisites.

Use real backend contracts for preselected primary metric/direction, bounded options/seeds and immutable enqueue requests. Implement persisted stage/fold/epoch polling, offline-worker status, cancellation, terminal states and explicit supported retry. Verify double-click idempotency, refresh reconstruction, reconnect/errors, no training from component lifecycle effects, and no fabricated ETA. Run the jobs browser acceptance tests and frontend build. Do not modify worker/finalization safety protocols to simplify the UI; escalate contract conflicts. Stop before Day 24.
```

#### 12. Flash — Day 24 comparison and charts

```text
Implement D24a/D24b only. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28" and verify prerequisites.

Render the backend's CV-only ranking, mean/std, metric direction, baseline deltas, timing, null reasons and failed/incompatible states without introducing client-side holdout ranking. Add separate per-fold MLP loss curves and the required task-specific persisted diagnostics. Correctly label AP versus PR area and CV versus final data; provide accessible axes, keyboard/table equivalents and honest empty/error states with bounded chart points. Run comparison browser acceptance tests and build. Stop before Day 25.
```

#### D25a-prep — Terra XHigh implementation (owner-approved 2026-11-10)

```text
ROLE: Implementer Terra XHigh. Follow AGENTS.md. Implement D25a-prep only.
Owner decision: 2026-11-10, Decision Log row "D25a-prep". No delegation or automatic handoff.
Reviewer: Sol XHigh in a fresh session. Do not implement D25a UI or D25b retention.
No commits, pushes, tag changes, destructive git commands, deleted files, dependencies, admission changes or resource-cap changes.

1. GOAL AND START
- Close only two contract gaps: candidate_digest on GET candidate, and a bounded REGRESSION final residual sample.
- Read all PROJECT_SPEC, CURRENT STATUS, the D25a-prep task/decision, relevant ARCHITECTURE and VALIDATION.
- Show branch/status/recent log, HEAD and owner-created d25a-prep-base, and initial diff. Start from the clean base.
  The owner commits the documentation and creates this base first; do not create it yourself.
- Before editing state task, exact paths, acceptance tests. Estimate: 3 h implementation + 1 h independent review
  = 4 focused h, additional to the UI estimate. Record owner regression wall time separately; it is not measured yet.
  Stop at the AGENTS 50% overrun limit (6 focused h total), after two different failed fixes for the same test,
  or if a new protocol/subsystem or an unlisted path is needed. Do not reopen this owner decision.

2. ALLOWED PATHS AND CLOSED CONTRACT
Implementation:
  apps/api/services/leaderboard.py
  apps/api/main.py
  apps/web/src/lib/types.ts (candidate_digest type only)
  ml/contracts.py
  ml/evaluation/finalize.py
  apps/api/workers/execute.py
  apps/api/services/reports.py
Owning tests:
  tests/integration/test_leaderboard.py
  tests/integration/test_api.py
  tests/integration/test_finalization.py
  tests/integration/test_review_finalization_regressions.py
  tests/unit/test_reports.py
  tests/integration/test_retention.py (sample fixtures/coverage only; no D25b implementation)
Documentation: existing CURRENT STATUS, D25b storage/test acceptance wording, short VALIDATION entry.
Read repository.py and services/finalization.py; do not change their reservation/publication/fencing protocol.
Do not edit services/retention.py, admission code/tests, benchmarks, ResourceLimits, package files or lockfiles.
No new storage subsystem, sidecar, endpoint, migration, flag, configuration or generic refactor.

(a) Candidate digest:
- Add candidate_digest: string | null to GET /api/v1/candidates/{candidate_id} and its transport/frontend types ONLY.
  Do not add it to LeaderboardEntry, GET leaderboard, reports or any other response as part of this item.
- Use the existing compute_candidate_digest with the same persisted inputs reservation uses, including the
  persisted split manifest hash, config hash and primary CV summary mean. Never substitute another hash.
- Return null when the candidate fails the reservation's candidate-eligibility rule: completed candidate,
  verified published eligible candidate and finite defined primary CV mean. Do not invent a stronger rule
  such as beating Dummy or being top-ranked. Preserve existing missing/corrupt/deleting-data errors.
- A digest identifies a candidate; it is not a promise the scope is unlocked. Preserve all reservation,
  acknowledgement, ownership and consumed-scope checks. GET must not reserve, refit, score or read holdout.
- No client-side digest algorithm, float rounding or canonical JSON implementation.

(b) Regression final residual sample:
- Fixed, documented maximum: 2,000 numeric pairs. Wire field: regression_residuals, each pair
  [prediction, residual], with residual = truth - prediction. No row IDs, indices, fold IDs, feature values
  or raw-record payloads. Finite numbers only; no booleans or nonnumeric entries.
- Deterministic selection from the existing holdout prediction order: evenly spaced indices including
  endpoints when capped; for n <= 2,000 retain all pairs. Reuse the existing deterministic policy where practical.
  This is a fixed display-sample bound, not a change to ResourceLimits or the ML/resource policy.
- Construct from the arrays already computed during the existing authorized final evaluation. Sample construction
  must not call predict/predict_proba/forward again, reread/reopen holdout, obtain another capability or create
  a new scoring pass. Scalar metrics still cover the full holdout population.
- REGRESSION ONLY. Classification gains no new field, sample, curve or probability output; retain its confusion matrix.
- Persist inside the existing checksummed final/<scope_id>/<attempt_id>/results.json and its atomic bundle staging.
  No sidecar, SQLite sample column, log output or extra artifact store. Existing staging stays under
  final/<scope_id>/staging-<attempt_id>/results.json.
- Release only from the verified published final result after state evaluated. No API/report exposure from
  reserved/refitting/evaluating/locked_failed or a merely staged bundle. Do not change the one-shot state machine.
- Extend payload validation used by publish_finalization/read/recovery to accept legacy results without this
  field and the bounded regression shape, preserving every existing identity/checksum/fencing check.
  Invalid new samples must not be published. Do not require legacy reserialization, migration or reevaluation.
- Legacy regression reports show exactly "not recorded"; the later D25a UI must do the same. Missing legacy
  evidence is not an empty/zero sample. Do not backfill old results or touch classification output.
- Include the persisted pairs and an honest full-metrics versus bounded-display disclosure in the existing
  offline report JSON/HTML. Choose the existing appropriate JSON member; document every duplicated copy.
  Report generation reads persisted output only: no predictions or holdout access.

3. DELETION AND OWNING TESTS
- Carry the sample into tests/integration/test_retention.py fixtures and exercise its removal under the
  existing final-bundle cleanup boundary. Do not change retention production code or claim complete deletion
  while the backend still returns deletion_pending.
- D25b's complete-deletion acceptance must explicitly cover:
  final/<scope_id>/<attempt_id>/results.json, final/<scope_id>/staging-<attempt_id>/results.json,
  reports/modelarena-report-<experiment_id>.zip, its temporary/cache/extracted copies under application control,
  and every JSON/HTML member containing the sample. Its retention test must assert those actual paths/copies
  are absent after confirmed complete deletion; that future D25b assertion is not permission to implement D25b now.
  Do not rename report paths to make today's cleanup pass. Pre-existing deletion gaps belong to D25b.
- Tests must prove digest parity/round-trip reservation and null eligibility, unchanged leaderboard shape,
  and GET candidate isolation from holdout/reservation side effects.
- For regression prove cap, deterministic pair selection, full-population scalar metrics, exact persisted
  prediction/residual values, no extra prediction/read, no IDs/features, and no disclosure before publication.
- Exercise both legacy and extended shapes through actual publication/retrieval, not only a validator unit test;
  retain stale-owner/attempt, checksum, one-shot and post-start-lock regression coverage.
- Prove classification unchanged, legacy report "not recorded", new offline report inclusion, report no-read/no-score,
  and sample fixture cleanup. No optional presence guards that silently skip mandatory new-fixture assertions.
- Keep the test matrix limited to these criteria. Unrelated concerns: one OUT-OF-SCOPE line.

4. OWNER-RUN REGRESSION AND HANDOFF
- Owner alone launches all regression, one command/process at a time. Do NOT start pytest, benchmarks or a
  background test/worker yourself. Prepare tests/commands and freeze the candidate for owner execution.
- Use the exact subsection "D25a-prep — Owner-run regression protocol" in this playbook:
  six owning invocations, four isolated P2 invocations, and Path 2 once. No combined no_ml suites.
- Owner commits/tags the frozen candidate d25a-prep-pre-review before runs. No source/test edits while owner
  regression runs. A corrective edit needs a new frozen revision and affected checks rerun; old logs are not
  evidence for changed code. Any additional Path 2 run requires the owner to initiate it; do not launch one.
- Collect owner logs with revision, commands, counts/skips, full failures, durations, minimum available RAM,
  isolated MODELARENA_HOME locations, production-home before/after manifests and owned-process/port cleanup.
- All owning and isolated P2 tests must pass. For Path 2 compare every failure node ID and cause with the
  owner-approved known-failures register; no new/unclassified failure is accepted. Never call a baseline-excepted
  run fully passing. Record evidence grades: actual frozen run, identical source, or inference.
- Do not lower the 4 GiB system reserve, falsify production qualification, edit known failures away or repeat
  an already consumed real scope. Use disposable fixtures only; no named demos or network downloads.
- Record implementation/verification-pending status in CURRENT STATUS and VALIDATION before the owner freezes
  the candidate. After freeze, edit no files, including docs: attach owner logs/report outside the checkout;
  the owner records the final verification/review decision afterward. If logs are missing, report VERIFICATION
  PENDING and end BLOCKED; do not claim the owner ran them. No commit/push or automatic Sol launch.
- Handoff must list exact schema/maximum/sampling rule, field/storage/report copies, legacy behavior,
  eligibility derivation, changed paths, tests, owner-log provenance and D25b deletion-test obligations.
- Final line: "D25a-prep READY FOR REVIEW" or "D25a-prep BLOCKED".
```

#### D25a-prep — Owner-run regression protocol

Owner alone executes these commands, sequentially, on the frozen `d25a-prep-pre-review` revision; implementer/reviewer do not launch regression. Do not edit code/tests while any invocation is running. Record command/revision/date, raw output, counts/skips, duration and sampled minimum available RAM. Isolate every test application home under temporary directories; compare production-home paths/count/sizes/LastWriteTimeUtc/SHA-256 before/after and report new owned processes and ports 5173/8765. Preserve the 4 GiB reserve. Invalid low-memory/concurrent runs are reported as invalid, never repaired by lowering limits; owner controls any rerun.

Owning suites, one invocation at a time:

```powershell
uv run --locked --no-sync pytest tests/integration/test_leaderboard.py -q -p no:cacheprovider
uv run --locked --no-sync pytest tests/integration/test_api.py -q -p no:cacheprovider
uv run --locked --no-sync pytest tests/integration/test_finalization.py -q -p no:cacheprovider
uv run --locked --no-sync pytest tests/integration/test_review_finalization_regressions.py -q -p no:cacheprovider
uv run --locked --no-sync pytest tests/unit/test_reports.py -q -p no:cacheprovider
uv run --locked --no-sync pytest tests/integration/test_retention.py -q -p no:cacheprovider
```

Four isolated P2 invocations, followed by Path 2 once:

```powershell
uv run --locked --no-sync pytest tests/unit/test_admission_context.py tests/integration/test_admission_local_fencing.py tests/unit/test_process_job.py -q -p no:cacheprovider
uv run --locked --no-sync pytest tests/integration/test_admission_launchers.py tests/integration/test_admission_crash_ordering.py -q -p no:cacheprovider
uv run --locked --no-sync pytest tests/unit/test_admission.py -q -p no:cacheprovider
uv run --locked --no-sync pytest tests/integration/test_host_admission.py -q -p no:cacheprovider
uv run --locked --no-sync pytest tests/unit tests/integration -q -p no:cacheprovider --ignore=tests/unit/test_admission.py --ignore=tests/unit/test_admission_context.py --ignore=tests/unit/test_process_job.py --ignore=tests/integration/test_admission_launchers.py --ignore=tests/integration/test_admission_crash_ordering.py --ignore=tests/integration/test_admission_local_fencing.py
```

Owning and isolated P2 checks must pass. Historical P2 counts 118/138/56/102 and the 33 registered Path 2 failures are baseline references only. Match each current Path 2 failure's exact node ID/cause to [the owner-approved known-failures register](VALIDATION.md#daftar-kegagalan-yang-diketahui--2026-11-08), distinguishing an actual frozen run, source identity and inference. New/unclassified failures block prep; do not change the register, admission, skips or ignores to pass. No independent/background reruns; if evidence is missing, mark verification pending rather than invent a result. Path 2 is not called fully green when registered failures remain.

#### D25a-prep — Sol XHigh independent review (fresh session)

```text
ROLE: Independent reviewer Sol XHigh, FRESH SESSION, READ-ONLY. Follow AGENTS.md.
You did not implement this change. No inherited Terra session, manual file edits (including docs),
destructive git commands, deletions, commits, pushes or tag changes. Do not launch regression yourself:
all owning/P2/Path 2 runs are owner-run, sequential. Findings CLOSED to criteria 1-8.
Anything else: one OUT-OF-SCOPE line, not a blocker. No D25a UI or D25b implementation.

CONTEXT
- Owner decision 2026-11-10: D25a-prep has only GET-candidate digest and a bounded REGRESSION final residual sample.
- Candidate digest is null for candidates ineligible under reservation's candidate-eligibility rule.
- Fixed sample maximum 2,000 pairs [prediction, residual], deterministic selection, no IDs/features.
- Classification remains unchanged. Legacy results remain readable and display "not recorded".
- Existing single authorized evaluation, atomic publication and post-start locks remain authoritative.
- Day 21/G3 frozen; production PRODUCTION_UNQUALIFIED; no admission/resource/dependency/retention-production changes.
- Range d25a-prep-base..d25a-prep-pre-review. Owner supplies logs from the frozen candidate revision.
  Read the D25a-prep Decision Log/task, implementation prompt and owner-run regression protocol yourself.
  Implementation/VALIDATION claims alone are not proof.

PHASE 0 — raw output before substantive review
git branch --show-current
git status --short
git log --oneline -6
git tag --list "d25a*"
git rev-parse HEAD d25a-prep-base d25a-prep-pre-review
git diff --stat d25a-prep-base d25a-prep-pre-review
git diff --name-status d25a-prep-base d25a-prep-pre-review
git diff --check d25a-prep-base d25a-prep-pre-review
Stop if dirty, tags absent, HEAD is not pre-review, or base is not its ancestor.
Match the owner-run revision and ensure code was frozen during regression; do not repair anything.

CRITERIA
1. Exactly the approved scope and paths. Digest added only to GET candidate and its types, not leaderboard;
   residual sample only for regression final evaluation; no UI, extra endpoint/store, admission, ResourceLimits,
   dependency, classification or D25b production changes. Test/docs coverage for D25b storage is allowed.
2. Digest uses existing backend compute_candidate_digest and reservation's persisted inputs/eligibility rule.
   Failed/ineligible/undefined-primary candidates return null; existing missing/corrupt-data errors preserved.
   It is not a substitute for reservation locks/acknowledgement. Prove GET has no reservation/holdout effects
   and an eligible digest can be submitted unchanged. Do not require baseline superiority.
3. Sample is at most 2,000 finite numeric [prediction, truth - prediction] pairs, deterministic in existing
   prediction order, no identifiers/features. Full metrics still use the entire population. Prove no extra
   prediction/forward/holdout read/capability; classification payload/confusion matrix is unchanged.
4. Sample is in the existing atomic checksummed results.json, available only from verified evaluated output.
   Staged/pre-completion/locked-failed evidence is not disclosed. Verify relevant publication/read/recovery
   validation and tests preserve identity, checksum, fencing and one-shot boundaries; no bypass/new retry.
5. Actual publication and retrieval accept legacy and extended regression shapes. Legacy remains unmodified,
   reports say "not recorded", no backfill/migration/reevaluation. Malformed/over-cap new shapes are rejected.
   Do not demand validation unrelated to the approved sample boundary.
6. Offline report includes the same persisted pairs and sampling disclosure, with no scoring/holdout read.
   List every JSON/HTML/application-controlled copy and the actual default ZIP path. No hidden sidecars/log copies.
7. D25b task text AND tests/integration/test_retention.py coverage carry the new sample/storage obligation.
   Check final and staging results.json plus reports/modelarena-report-<experiment_id>.zip and its controlled
   copies/members. Prep tests may prove existing final-bundle cleanup while deletion remains pending;
   full cross-store deletion and default-report cleanup remain D25b acceptance. Do not require/implement D25b now
   or equate pending cleanup with completed deletion. Flag missing sample-specific coverage or missing D25b
   acceptance wording; unrelated pre-existing deletion defects are OUT-OF-SCOPE.
8. Owner-run regression evidence is complete, sequential and tied to the exact reviewed revision:
   six owning suites + four isolated P2 invocations + Path 2 ONCE as listed in the playbook.
   Owning/P2: no failures or critical skips. Path 2: inspect each failure node ID/cause against the approved
   known-failures register; no new/unclassified failure, weakened tests, expanded ignores or hidden skips.
   Historical 118/138/56/102 and 33 known Path 2 failures are reference observations, not fabricated current counts.
   Verify raw logs, minimum RAM, temporary homes, unchanged production-home hashes/mtimes/sizes and cleanup.
   Missing owner logs or invalid memory/concurrency/revision evidence prevents acceptance; do not start a
   competing suite or infer passing results from code. No changes to the 4 GiB reserve.

OUTPUT
- Raw Phase 0 and criterion | MET/PARTIAL/NOT MET | file:line or owner-run log evidence.
- PROVEN and SUSPECTED findings with scenario, impact and minimal fix; missing evidence/environment blockers separate.
- Test outcomes explicitly attributed to owner-run logs (revision/date), never claimed as reviewer-executed.
- OUT-OF-SCOPE one-liners. No documentation edits or automatic follow-on work.
- Last line exactly "D25a-prep ACCEPT" or "D25a-prep CHANGES REQUIRED".
  Acceptance closes only prep; it does not accept UI/D25b, G3 or production qualification.
```

#### 13. Flash — Day 25a finalization/report UI

```text
Implement D25a only, not D25b retention. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28" and verify backend/report prerequisites.

Implement explicit selection acknowledgement, frozen candidate summary, supported same-selection pre-start retry, post-start locked states, final diagnostics and actual offline ZIP download. Treat backend state as authoritative. Repeated clicks must not reevaluate; no selection switch after reservation, no retry after durable start, and no final-result replacement of CV ordering. Test real state transitions and downloaded ZIP behavior with the Day 25a browser suite and build. Leave acceptance review-pending for Terra and stop.
```

#### 14. Terra — Day 25a review and Day 25b primary owner

```text
First independently review/fix D25a, then act as primary implementation owner for D25b only. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". This request authorizes those review fixes and Day 25b retention implementation/tests, not later days.

Verify UI/backend alignment for immutable selection, repeated requests, pre-start retry and post-start locks. Then complete confirmed cross-store deletion: raw/derived data, predictions, internal models, reports, MLflow artifacts/run metadata and identifying controlled application records/logs. Retain only the explained minimal keyed/versioned scope-lock tombstone where required; unreserved scopes leave none. Test active-reference rejection, Windows locked files, deletion_pending on partial failure, repeat-safe cleanup and matching reupload lock enforcement. Inspect every controlled store before claiming deletion. Run the owning retention/browser tests and relevant holdout-gate regressions. Record accepted or blocked; do not reduce tombstone protection or equate MLflow soft deletion with complete purge.
```

#### 15. Flash — Day 26 demos and documentation

```text
Implement and execute D26a/D26b only. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". This request authorizes the specified real demos, including their one-time finalizations, and fixture E2E tests only after verifying G3, Day 25 review/retention completion and the authorized offline Housing cache.

Use frozen configs and the measured resource settings for both named default full-suite demos. Record actual five-fold CV scores and baseline comparison, MLP curves, MLflow/manifests/checksums, full-train refit, one-time final evaluation and offline report. Inspect existing demo/finalization records first: never reevaluate a consumed scope or create a new scope just to bypass its lock. No implicit downloads, synthetic substitutions, holdout-driven tuning or invented baseline wins. Run the specified local-flow E2E tests and document only verified Windows setup/demo commands, runtime, limitations and blockers. Stop before Day 27.
```

#### 16. Flash — Day 27 regression preparation

```text
Execute D27a/D27b only, following the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". Verify prerequisites and use contingency only for P0 recovery/verification, not stretch work or redesign.

Run the planned full regression/backend E2E/frontend build/browser checks and retain actual results. Fix routine in-scope P0 defects with regression tests. For leakage, refit, holdout, ownership races, publication integrity or deletion defects, capture a safe reproduction/regression and hand off to Terra rather than redesigning those boundaries. If no defects appear, perform the specified manifest/audit inspection and adversarial Windows cancellation/restart checks. Do not weaken tests or mark G4 passed. Provide exact blockers and a Terra handoff; stop before Day 28.
```

#### 17. Terra — Day 27 critical remediation

```text
Review the Day 27 handoff and own any demonstrated safety-critical P0 remediation only. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". This request authorizes in-scope fixes and regression verification, not new features or real holdout reevaluation.

Independently reproduce reported issues safely, inspect implementation and test quality, fix the underlying defect with adversarial regression coverage, and rerun owning and affected full regression checks. Preserve fold isolation, finalization crash boundaries, stale-owner fencing, atomic publication and complete deletion semantics. If repair requires protocol/limit changes or more than the approved contingency, report the proposed decision and schedule extension for approval. Record unresolved issues honestly. Do not declare G4 passed; stop before the final release audit.
```

#### 18. Flash — Day 28 evidence preparation

```text
Prepare D28a/D28b verification evidence and draft documentation only. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". Verify Day 27 completion first. This request authorizes the planned locked setup, Windows start/stop, offline/report and training-only dashboard usability checks, not release publication or consumed-holdout reevaluation.

Use an isolated clean environment without discarding current user work. Verify the documented Windows commands, offline cache, artifact/secret hygiene, local-only operation and actual-dashboard latency/headroom/five-minute usability at the measured settings. Draft a traceability summary for every P0 requirement with evidence locations, actual tolerances/performance and remaining blockers. Mark G4 as pending Terra review, not passed. Do not fabricate a result when environment/cache/runtime prevents verification.
```

#### 19. Terra — Day 28 final release audit

```text
Own the final D28/G4 audit and decision only. Follow the shared execution contract in docs/IMPLEMENTATION_PLAN.md under "Model ownership and ready-to-use prompts — Days 17–28". Independently inspect current code, test quality, validation records, demo/benchmark evidence and the P0 traceability table; do not rely solely on previous agent summaries.

Verify all thirteen P0 requirements and the complete Definition of Done, including both named real baseline wins, leakage-safe MLP/refit, durable one-time holdout/crash behavior, Windows worker lifecycle, tracking integrity, complete retention, deterministic reruns, required dashboard/report behavior and measured resource/usability evidence. Rerun critical checks as needed without repeating consumed holdout evaluations. Correct documentation overclaims; fix only bounded in-scope P0 defects with regression verification. If any required evidence or safety criterion is missing, record G4 blocked with concrete remaining tasks and an approval request for extra work. Otherwise record G4 passed locally. No commit, push or release publication is authorized by this prompt.
```

## Mandatory P0 traceability and measurable acceptance

| Specification feature | Owner days | Required evidence |
|---|---|---|
| P0.1 Upload/validation/hash/selection | 2–4,13,22 | parser boundary/invalid dataset tests; stable raw/canonical hash; valid UI target selection and explicit label mapping. |
| P0.2 Profiling | 3,13,22 | training-only stats, dtype/missingness/imbalance/basic summaries, sentinel holdout cannot affect profile; acknowledged duplicates not rejected. |
| P0.3 Holdout split/isolation | 4,14,19 | frozen disjoint 80/20 IDs/hashes; feasibility/adaptation; poison reader never called by CV/profile/leaderboard/report. |
| P0.4 Fold preprocessing | 5–6,16 | spy fit IDs/statistics/vocab, unknown-category and empty-column handling, no fold/holdout leakage. |
| P0.5 Classical families | 10–12,26 | four task-specific families complete frozen CV for both fixtures and named demos; baseline comparison recorded. |
| P0.6 CPU MLP | 15–18,24,26 | exact default layers/loss/optimizer/batch/epoch/patience, inner split spy, both tasks, best restored weights, loss artifacts and charts. |
| P0.7 Evaluation/metrics/time | 6,11,17,24 | reference metrics, explicit null reasons, 5 folds or documented adaptation, OOF diagnostic lineage, timing and direction labels. |
| P0.8 MLflow/manifest | 12,17–20,26 | actual local run/artifact inspection includes configs/versions/seeds/fingerprint/fold IDs/checksums; honest code revision. |
| P0.9 CV leaderboard | 11,13,24 | mean/std, primary direction, baseline delta, incompatible/failed candidates excluded, no holdout sort/query input. |
| P0.10 Separate durable worker | 7–9,23,27 | real spawn PIDs, queue/cancel/restart/duplicate races, interruption, singleton slot and durable progress across UI/API restarts. |
| P0.11 Final refit/holdout audit | 14,18–19,25–26 | full-train fit; frozen median epochs; one scope reservation; safe pre-start retry; post-start lock/read-count=1; persistent audit. |
| P0.12 Full dashboard/report | 22–26 | browser flow and real offline ZIP download; final diagrams/metrics visible only after gate; no mock metrics. |
| P0.13 Critical tests/E2E | 2–28 | all leakage/splitting/metrics/invalid-data/lifecycle/API/browser tests run with actual outputs; no required test skipped. |

Additional Definition of Done: both named demonstration datasets beat Dummy on their frozen primary CV metric (day 26); deterministic rerun within documented tolerance (day 20); Windows CPU performance measured (days 2/21); trusted internal model provenance (day 18); README/setup/report/limitations (days 26/28); retention/security required by specification (days 13/25/27). These are release requirements, not stretch work.

## P1/P2 backlog — no allocation inside mandatory 75 hours

| Priority | Optional task / dependencies | Acceptance and incremental estimate |
|---|---|---|
| P1 | Nested randomized tuning after G4, `ml/training/search.py` and `tests/integration/test_nested_search.py` | <=12 configurations/model; inner tuning entirely within outer-training rows; every trial's preprocessing/MLP stopping further local; outer folds remain untouched until evaluation. Do not simply rank inner best scores alongside untuned outer CV. Resource multiplier estimated/tested before enabling. 6–10 h plus runtime. |
| P1 | Permutation importance after validated selected candidate, `ml/evaluation/importance.py` | Outer validation or separate training-only validation, never selection-time holdout; clearly label partition, score and uncertainty, cap repeats/features; no causal claims. 3–5 h. |
| P1 | Versioned downloadable trusted model bundle and restricted import/standalone inference, `services/model_export.py`, `ml/models/trusted_io.py` | Verify manifest/version/checksum/provenance, accept only explicit trusted local-origin workflows, no generic unsafe pickle endpoint; predicted input schema validated. Offline round-trip on trusted fixture. 5–8 h; separately approve import threat model before accepting any external files. |
| P1 | Bank Marketing integration after G4 | Dataset-specific source/license/download documented, `duration` excluded for pre-call use, mixed-type/imbalance/resource tests. 2–4 h plus runtime. Synthetic mixed-type fixtures already mandatory in P0. |
| P2 | Observed-metric explanation after G4 and explicit scope selection | Start with deterministic templates describing only observed metrics; optional installed local model is independent and disabled by default. No paid provider SDK or invented causes. Tests on missing/contradictory metrics and offline behavior. 3–6 h for rules; local LLM separately estimated. |

## Risks, mitigations and stop conditions

| Risk / likelihood | Owner and mitigation | Trigger to replan |
|---|---|---|
| Scope versus 75 h / high | Daily owner checks dependencies; ML correctness > UI polish; no P1/P2 scheduled; five-hour reserve | Milestone exceeds allocation and cannot recover without reducing required tests/features -> extend calendar explicitly. |
| Leakage / high impact | Days 3–6/16/19 row spies, persisted indices, poison holdout; finalization/read-count assertions | Any held-out row influences fitting/stopping/selection -> invalidate affected results and fix protocol before more experiments. |
| Unmeasured throughput/headroom/wheels / medium-high | Hardware confirmed; days 1–2 runtime inventory/CPU-wheel check/instrumentation, day 21 2/4/6 comparison and usability | Cannot run locked stack/default workloads safely or comparison unavailable/noisy -> keep settings provisional, extend estimate; no unapproved stack/P0 removal. |
| Windows child/SQLite races / medium-high | Days 7–9 real spawn/kill tests, short transactions/owned child identity; no service framework | Uncertain active owner -> block new work instead of overlapping fits; investigate. |
| Finalization recovery ambiguity / high impact | Days 14/19 frozen reservation, durable start, explicit retry and fail-closed split | Ambiguous/no proof of pre-access failure -> locked_failed; no automatic reevaluation. |
| Tracking/deletion partial failure / medium | Days 12/13/25 checksummed publication, inspect all stores, pending cleanup states | Missing required artifacts means no eligible success; missing purge evidence means no confirmed deletion. |
| Dense categorical/NaN loss / medium | Days 5/15/21 guards, monitored RSS/time, nonfinite rejection | Report safe failure, never rank partial candidate; revise constraints before larger inputs. |
| California access/license / medium | Explicit authorized one-time fetch, local cache and provenance; no training download | Named demo cannot run -> release criterion stays blocked; no undisclosed replacement. |
| Human leakage from repeats/grouping / medium | Acknowledged duplicate warnings, independence education, no unsupported group/time guarantees | Known dependent rows require scientifically valid splitting outside current P0; ask for scope decision rather than label random CV reliable. |

## Commit plan and professional progress reporting — 2026-10-23

This section organizes delivery history; it does not authorize Day 2 onward, execute commits, or change P0 scope. Preserve the three existing commits; do not rewrite history, backdate commits, or create empty commits to imply progress. Commit messages describe delivered behavior, not effort or an artificial daily streak.

### Baseline as of 2026-10-23 (historical)

> Stale: Days 2–21 have since been executed; see the CURRENT STATUS block at the top of this file and VALIDATION.md.

| Dimension | Observed status on 2026-10-23 |
|---|---|
| Existing history | `28039d1` initialization; `ae42614` public repository/ignore policy; `308868f` README refinement. All are preparation/documentation. |
| Local implementation | D1a and D1b checked complete; source, tests and locks remain untracked, with README/.gitignore modifications. |
| Recorded verification | `docs/VALIDATION.md` records 59 passed, zero skips, lock check and diff check. This commit-planning review did not rerun those checks. |
| Committed Day 1 delivery | Pending; no implementation commit exists yet. |
| Milestones | G1, G2, G3 and G4 have not passed. Day 1 setup alone does not complete any milestone or P0 feature. |
| Later scope | Days 2–28 remain unexecuted and require implementation authorization. |

### Commit conventions and acceptance

- Use `type(scope): concrete outcome`, with `chore`, `feat`, `fix`, `test` or `docs`. Examples below are proposed subjects, not existing commits.
- Commit one reviewable behavior with its tests. Do not split an implementation and its required tests into separate commits merely to increase count. Include regression tests in a bug-fix commit.
- Each commit must work with its predecessors. Verify the proposed intermediate tree in a temporary index/export or isolated checkout when the current working tree also contains later changes; testing the full working tree alone does not prove a smaller staged commit works. Do not stash/delete user changes to perform this check.
- Stage explicit paths; inspect `git diff --cached --name-status`, `git diff --cached` and `git diff --cached --check` before committing. Do not use `git add .` or force-add ignored planning/runtime files.
- Record actual verification command, outcome, date, environment, skips and limitations. A previous 59-test result is historical evidence until rerun; do not copy it forward as a new result.
- After each commit, record its real short hash and run `git status --short`. Keep remaining planned changes identifiable. Never use placeholder hashes in published progress.
- Existing planning files stay local/ignored. Publish concise delivered status in README and verification evidence in `docs/VALIDATION.md`; public documentation must not depend on ignored plan files.

### Day 1 delivery — four ordered commits

These package existing local work. All four commits are pending. No code changes, installs or tests were executed to prepare this section.

| Order / proposed subject | Exact files to stage | Required verification before commit |
|---|---|---|
| C1 — `chore(toolchain): lock Windows CPU development environment` | `.python-version`, `.node-version`, `.npmrc`, `pyproject.toml`, `uv.lock`, `package.json`, `package-lock.json`, `.gitignore` | `uv lock --check`; `uv sync --locked`; CPU import smoke check below; `npm.cmd ci --ignore-scripts`; verify secrets/runtime paths remain ignored. This tree has no tests yet, so pytest is not its acceptance gate. |
| C2 — `feat(config): validate immutable local resource settings` | `ml/__init__.py`, `ml/contracts.py`, `apps/__init__.py`, `apps/api/__init__.py`, `apps/api/settings.py`, `tests/unit/test_settings.py` | `uv run --locked pytest tests/unit/test_settings.py -q`; all pass with zero skips. Cover frozen policy, seeds, environment inputs, local app-home restrictions and no import-time directory creation. Depends on C1. |
| C3 — `feat(inventory): report hardware capacity and dependency lock identity` | `scripts/__init__.py`, `scripts/profile_hardware.py`, `tests/unit/test_profile_hardware.py` | `uv run --locked pytest tests/unit/test_profile_hardware.py -q`; `uv run --locked python -m scripts.profile_hardware`; complete suite `uv run --locked pytest -q`. Report observed available memory and provisional limits honestly; generated inventory remains outside Git. Depends on C2. |
| C4 — `docs(setup): document verified setup and Day 1 delivery status` | `README.md`, `docs/VALIDATION.md` | Review README commands against actual results; include full-suite and lock-check evidence and actual C1–C3 hashes; `git diff --cached --check`; confirm linked public files are tracked. Depends on C3. |

CPU smoke check for C1:

```powershell
uv run --locked python -c "import fastapi, sklearn, torch, mlflow; print(torch.__version__); assert torch.version.cuda is None; assert not torch.cuda.is_available()"
```

When preparing C4, keep the earlier validation narrative as historical evidence and add a dated commit-verification entry. Explain that the original Day 1 delivery was left uncommitted for review and the new commit series packages it. Do not erase the history or leave an unqualified claim that delivery is still uncommitted after C1–C3 exist. C4 cannot include its own hash in its content; use `git log` to identify that commit after creation.

### Subsequent delivery sequence — after scope approval

Follow the existing daily task dependencies and acceptance commands. Normally Dna and Dnb each yield one commit with their owning tests; combine them only when an intermediate state would be unusable. Split further only for independently verifiable behavior. Day numbers belong in planning/evidence, while commit subjects describe the result.

| Days / gate | Ordered commit outcomes | Subject examples / evidence |
|---|---|---|
| 2 | Bounded CSV parsing and canonical hashes; then initial resource sampler/probe | `feat(data): validate bounded CSV input and stable fingerprints`; `feat(benchmark): record initial CPU resource observations`. Use D2a/D2b acceptance, not a claimed final performance decision. |
| 3–4 | Task/label and duplicate validation; training-only profiling; immutable holdout split; persisted feasible outer/inner folds | `feat(data): persist leakage-safe split and fold identities`. Each outcome carries its named unit tests; preserve split/holdout boundaries. |
| 5–7 / G1 | Fold-local preprocessing; allocation guards; metrics; Dummy CV; durable queue; integrated data-to-baseline verification | `feat(training): evaluate Dummy baselines on frozen folds`; `feat(jobs): persist idempotent single-worker queue`. G1 evidence follows its complete acceptance suite, not just the last code commit. |
| 8–9 | Real Windows-spawn worker; monitoring; cancellation and restart recovery | `feat(worker): reconcile interrupted execution after restart`. Native-fit cancellation/spawn integration tests are required. |
| 10–14 / G2 | Classical candidates; evaluation/ranking; MLflow publication; API/retention boundaries; durable finalization reservation | `feat(evaluation): rank complete candidates by primary CV metric`; `feat(finalization): reserve immutable holdout evaluation scope`. Gate requires worker, tracking and finalization tests, not API scaffolding alone. |
| 15–19 | CPU MLP for both tasks; fold-local stopping; curves; trusted internal artifacts; full-training refit; one-time evaluation/report | `feat(mlp): isolate early stopping inside each training fold`. Model implementation and leakage tests belong together; charts and full dashboard remain later work. |
| 20–21 / G3 | Deterministic reruns and seed study; measured 2/4/6-thread comparison; selected resource policy and validation | `docs(validation): record measured CPU resource policy`. Benchmark code/tests precede evidence; record actual 27-trial outcome and blockers, never fabricate a winner. |
| 22–25 | Frontend upload/profile; configuration/monitoring; comparison/inspection; finalization/report; complete deletion | `feat(web): monitor persisted experiment progress`; `feat(retention): purge dataset artifacts with retained evaluation lock`. Include owning browser/integration checks per outcome. |
| 26 | Both named local demos and verified setup documentation | `docs(demo): record verified classification and regression workflows`. Record actual scores, baseline comparison and offline-cache prerequisites. |
| 27–28 / G4 | Necessary P0 fixes with regression tests; final verification and release evidence | `fix(worker): ...` only for a real discovered defect; `docs(release): record P0 acceptance evidence and limitations` only after checks run. No empty contingency commits. |

Use existing detailed task file paths and commands as the authority; the examples above do not merge tasks, bypass dependencies or replace any acceptance criteria. A milestone summary may accompany the final owning commit or be a separate documentation commit if substantial evidence needs review. No fixed commit count is a completion target.

### Progress format and definition of complete

Maintain a short public table in README when C4 is prepared:

| Work package | Delivery state | Verification | Commit evidence |
|---|---|---|---|
| Day 1 environment/configuration/inventory | Currently implemented locally; change to committed only after C1–C3 | Historical result: 59 passed, zero skips; replace/add dated rerun evidence when executed | Pending; populate real C1–C3 hashes after commit creation |
| G1 — data correctness | In progress after Day 1 delivery; not passed | Days 2–7 acceptance pending | No gate completion commit |
| G2 — classical experiments | Gate passed | 446 unit & integration tests passing (zero skips), Windows supervisor recovery/cancel, classical MLflow candidate tracking, holdout reservation locks & tombstone gate | Current commit |
| G3 — MLP and resource evidence | Not started | Pending | None |
| G4 — usable local release | Not started | Pending | None |

Use these delivery states consistently: **planned**, **implemented locally**, **verified locally**, **committed**, **gate passed** or **blocked**. Verification is a separate field: a commit does not itself prove passing tests. Record a blocker with its concrete dependency and next action.

Report sessions/tasks completed separately from product acceptance. At this baseline, 1/28 sessions and 2/56 daily deliverables are checked, but 0/4 gates have passed and no P0 feature has complete acceptance evidence. Do not present 3.6% as product readiness; tasks have unequal effort. Do not report implementation progress from commit count or equate a push with a release. Remote push and release status require separate actual evidence.

Execution update — 2026-10-23: the user requested Day 1 commit execution. C1 is `2dc1dc7`, C2 is `f989c16`, and C3 is `de54447`; staged-tree acceptance passed in order. The full suite passed 59 tests with zero skips both in the exported C3 tree and the actual checkout. C4 is `f311976`, publishing README status and dated validation evidence. The tables above preserve the pre-execution baseline and proposed reporting format. All four commits are complete and the tracked working tree is clean. Day 1 delivery is now committed; G1–G4 remain unpassed. Day 2 implementation remains a separate scope decision; no push or release is part of this request.

## Decision log and remaining inputs

| Decision | State / effect |
|---|---|
| Q1 training-only profiles, feasible 5..2 folds, strict MLP inner split | Approved; days 3–5/16 implement/tests. |
| Q1 duplicates | Revised as requested: distinguish complete/feature-only repeats and differing labels; acknowledgement rather than blanket rejection. Integrity failures explicitly enumerated. |
| Q2 final MLP budget/full-training refit | Approved; ceil median best epoch across complete successful CV folds; no test data used. |
| Q2 failure boundary | Revised: explicit same-selection retry before durable evaluation-start, verified old child dead; after start no automatic reevaluation. |
| Q3 artifacts | Approved: internal trusted artifacts/metadata/hash and downloadable report P0; model packaging/import/standalone inference P1. |
| Q4 hardware/schedule | Hardware confirmed: Ryzen 5 5500U, 6 physical/12 logical, 15.33 GiB, Windows 11 Home Single Language build 22621; CPU-only. Start T=4 and RSS=4 GiB, compare 2/4/6 before final limits; one job/serial CV/num_workers=0. ~75 h/28 days remains conditional and may extend; no P0 removal without approval. |
| Q5 fetching/deletion | Approved policy: separately authorized one-time Housing fetch/cache, no training fetch; completed records retained until deletion; confirmed deletion removes raw/derived rows and detailed metadata/artifacts, retaining only explained keyed scope-lock tombstone. |
| Educational scope | Plain modules/functions and minimal local infrastructure; prioritize ML understanding, reproducible comparisons and Windows reliability over polish. |
| D25a-prep (owner-approved, 2026-11-10) | Closed exception before D25a UI: Terra XHigh implements, Sol XHigh independently reviews in a fresh session. Only GET candidate receives a selection digest (null under the same candidate-ineligibility rule reservation uses); only REGRESSION final evaluation receives a bounded deterministic numeric-pair residual sample, no IDs/features, no additional prediction/read, no pre-completion disclosure, atomic existing-bundle persistence and report inclusion. Classification unchanged. Legacy shapes remain accepted by publication/read validation and display "not recorded". Implementation choices: fixed maximum 2,000 `[prediction, residual]` pairs, existing prediction order/even spacing, `regression_residuals` field; no new store. D25b task/test must cover final/staging results.json and every controlled report copy, including the actual default ZIP name; no D25b production implementation now. No admission/resource/dependency changes. Estimate 4 focused h including review plus measured owner regression wall time. Owner runs owning suites, four isolated P2 invocations and Path 2 once sequentially on frozen code; known failures retain existing classifications. No implementation or regression performed by this documentation change; UI remains gated pending prep acceptance. |
| D21-W application-worker decoupling (owner-approved, 2026-11-08) | Accepted by independent W3 review (`D21-W ACCEPT`, `059f18d`; tags `w2-base` / `w2-pre-review` / `w2-accepted`). Application worker is decoupled from host admission; collector/benchmark stay fail-closed, G3 stays frozen, and production stays `PRODUCTION_UNQUALIFIED`. Re-coupling debt: before any G3 collector batch while application jobs exist, those jobs must be re-coupled to admission or proven idle by a written procedure. |
| Two-path regression protocol (owner-approved, 2026-11-08) | Run regression as four isolated admission invocations plus one unit/integration invocation that ignores the six no_ml files. Record every failure name, baseline evidence and the minimum available memory; results count as ready for review only against the owner-approved known-failures register. See [VALIDATION.md](VALIDATION.md#daftar-kegagalan-yang-diketahui--2026-11-08). |
| KEPUTUSAN OWNER (2026-11-06) | Day 21 / G3 DIBEKUKAN pada HEAD 4b30eb5 (tag day21-frozen). P1-P2 diterima, R1-R5 closed. G3 tetap BLOCKED, produksi tetap PRODUCTION_UNQUALIFIED, guard collector tetap aktif.<br>Sisa pekerjaan sebelum batch G3 (estimasi GPT 35-71 jam fokus, belum diukur) DITUNDA. P3 (recovery/migrasi) tetap tidak diimplementasikan; state lama yang tertahan tetap blocked.<br>Day 22-28 berjalan dengan T=4 dan RSS 4 GiB provisional, tertulis sebagai default yang belum terukur; tidak ada klaim performa yang bergantung padanya.<br>Ketergantungan Day 22 pada D21 diganti menjadi D13 saja.<br>Tinjau ulang G3 saat UI dasar (Day 22-24: upload, konfigurasi eksperimen, monitoring job) berjalan end-to-end. Saat itu owner memilih jalur penuh atau jalur bukti yang lebih ringan; jalur ringan melonggarkan gate 1 dan harus disetujui owner secara eksplisit. |

Current scope: **Day 1 approved and implemented; later days remain unexecuted**. Hardware specifications are now confirmed; available development hours are confirmed at 2–3 hours/day and a free-memory inventory was recorded; throughput/responsiveness and final thread/RSS settings remain unconfirmed. Before day 21, Housing needs explicit one-time download authorization/connectivity or an existing cache. These do not prevent completing/reviewing this plan. Dependency compatibility, purge support, actual Windows spawn behavior and benchmarks remain future validation tasks, not verified capabilities. Four threads/4 GiB are initial candidates, not performance commitments.

Approval request: review this plan, the revised architecture and README. Explicitly approve implementation (or specify requested revisions) before any dependency installation, scaffolding, application code, benchmark or training begins.


## Day 2 execution update — 2026-10-23

The user explicitly requested Day 2 implementation. D2a and D2b are complete and verified locally; Day 3 onward remains unexecuted. Added `ml/data/{__init__,csv_io,validation}.py`, `scripts/benchmark.py`, and the two owning unit suites. Tiny synthetic fixtures are generated with pytest `tmp_path` instead of storing extra CSV files. No dependencies changed. The full suite passed 103 tests with zero skips, and the actual four-thread parser/Dummy probe completed. See `docs/VALIDATION.md` for measured results, RED?GREEN fixes, review decisions, and the deferred minor isolation-test improvement. Resource policy remains provisional and G1?G4 remain unpassed. Changes are left uncommitted for review; no push or release occurred.

D2 interface: `validate_csv(path: Path, limits: ResourceLimits, *, expected_root: Path | None = None) -> ValidatedDataset` returns immutable structural string records and policy-v1 raw/canonical identity, without analytical profiling. The optional root is for trusted service integration; HTTP callers will supply opaque IDs rather than arbitrary paths. `ResourceRecorder` provides high-resolution monotonic wall time and 0.5-second observations; `TrialConfig` preserves policy-v1 limits and 2/4/6-thread compatibility. The initial CLI deliberately accepts only `--stage initial`. Full Day 21 policy comparison, failure-trial aggregation, warm-up, subprocess monitoring and worker termination remain assigned to their original later tasks.


Day 2 commit update (2026-10-23): the user requested commit execution. CSV delivery is 6270779 and benchmark delivery is 44be1cb. Independent staged exports passed 90 and 103 tests, respectively, with zero skips. A documentation commit publishes actual hashes and fresh evidence in README.md and docs/VALIDATION.md. Earlier uncommitted-status notes describe the initial handover. No push or release is included.
