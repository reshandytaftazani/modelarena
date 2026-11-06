# Independent admission P2.0–P2.4 review — 2026-11-05

**Verdict: P2 changes required.** Four implementation findings and a required-coverage finding remain open. The four requested suites passed independently, but the counterexamples below prevent bounded P2 acceptance. Production remains **PRODUCTION_UNQUALIFIED**, the public full collector guard remains active, T=4/4 GiB remain provisional, and **Stage 1/G3 remain BLOCKED**.

The user assigned GPT-6.1 Sol for this review, superseding the earlier Terra assignment for reviewer selection only. Requirements and downstream gates were preserved. No application implementation or existing test file was modified. Proposed fixes below are not implemented or authorized by this report.

## Revision, authority and method

Read AGENTS.md and PROJECT_SPEC.md completely before testing, followed by the admission protocol, P2 plan/freeze, implementation plan and shared execution contract, current handoff, latest validation records, and the complete P1 review including its accepted remediation re-review. The current dated approval governs historical planning-only text. Admission P2 is distinct from the specification's optional product P2 features.

Reviewed dirty working tree at HEAD `7e4531713539bfc6cab4893472cd27dce755374c`; HEAD alone does not identify this implementation. All 14 files in the implementer's final fingerprint matched. Both P1 test hashes also matched the accepted remediation revision. The table below identifies the actual reviewed bytes.

Used the installed graphify skill for navigation, without rebuilding the graph. `graphify query 'ExecutionContext collector_trial child_permit quiesce release admission_jobs' --budget 900` found 844 nodes and displayed 31. Its truncation and stale documentation semantics limit navigation; code and executed observations supply the review evidence.

Inspected actual CLI, callable, repository and child paths and their tests/diffs. Each required command ran sequentially. During those runs, Windows FileStreams held all 102 Python source/test files plus pyproject.toml and uv.lock with FileShare.Read, preventing writes/deletion while allowing spawned readers. An identical freeze covered the additional harness. Before/after comparison reported **zero differences across all 104 files** in both runs. Existing unrelated changes were preserved.

Only fresh temporary authorities, metadata, locks/checkpoints and bounded non-training workloads were used. The descendant reproduction had one execution child and one 20-second waiting descendant at its peak; the descendant's native handle was explicitly duplicated into the reviewer process, its exact identity verified, and its exit verified through that owned handle during cleanup. No process-wide inventory or arbitrary-PID termination was used. No numpy, sklearn, torch or MLflow module was imported by the review harness; the owning suites also retain their no-ML assertions.

## Findings by severity

### R1 — High: direct-child exit is treated as descendant quiescence

**Locations:** `apps/api/workers/admission_context.py:405`, `:424`, `:433`, `:441`; application cleanup at `apps/api/workers/supervisor.py:477`.

**Trigger:** an admitted application child starts a bounded waiting subprocess and then returns. The descendant outlives its parent. Neither application shutdown nor ExecutionContext establishes an exhaustive descendant disposition; quiesce checks only `self.children` and the explicitly populated helper list. It then marks the registered child exited and releases the reservation.

**Executed evidence:** the harness's `surviving_descendant` case used the actual WorkerSupervisor claim/spawn/private-permit/monitor/publication/release path with a non-training body. It observed `descendant_alive=true`, job `interrupted`, host `IDLE`, and `later_marker=true` from an initial-role reservation in the other registered temporary home. The descendant was still within its bounded wait when independently checked through its held handle. Cleanup subsequently verified its exit.

**Consequence:** a later participant can begin while a process from the prior execution tree remains alive. This is not a claim about malicious independent Python or a production deployment: the unexpected descendant originated inside the admitted execution child. The approved P2 plan section 4 and protocol RUNNING→QUIESCENT expressly require unsupported/live/unknown descendants to retain the blocker. A documented no-nested-process policy alone does not establish that this failure is detected.

**Required remediation:** make descendant disposition an explicit, enforceable part of supported child lifecycle proof. Refuse QUIESCENT, next trial and release if coverage or any owned descendant's exit is unknown. Do not substitute a missing PID, one snapshot or a caller assertion for proof. Add actual application and collector-driver non-training regressions with surviving/unknown descendants and identity-aware cleanup. If the proposed solution changes the approved enforcement boundary, present that decision separately; do not silently narrow this requirement.

### R2 — High: finalization publication skips the coordinated job fence

**Locations:** `apps/api/database/repository.py:1167`, `:1187`, `:1193`, `:1204`; compare `_owned_running_row` at `:728` and `ExecutionContext.check_job` at `apps/api/workers/admission_context.py:227`.

**Trigger:** a current host owner and matching legacy worker lease call publish_finalization with a stale `admission_jobs` binding. That method duplicates legacy lease/attempt checks instead of using the helper that verifies the independent reservation/host-generation/local-attempt binding.

**Executed evidence:** seeded only a fresh synthetic post-start finalization ledger, claimed its job, set the matching finalization attempt and cancellation flag, then incremented `admission_jobs.generation`. Calling the real `publish_finalization` with unused result-path/checksum placeholders took the cancellation branch before bundle imports. It returned job `cancelled`, changed the finalization to `locked_failed`, and cleared the worker lease to `[null,null]`, despite the stale binding. Host phase remained LOCAL_READY. No capability was issued and no holdout or result bundle was read.

**Consequence:** a stale coordinated job binding can still mutate terminal state and clean up a lease. The host owner check in external_call does not replace this independent local fence. This reproduction establishes the cancellation/publication entry's missing precondition, not a successful forged model publication or holdout read.

**Required remediation:** validate the coordinated job binding, legacy owner/generation, job owner and attempt in the same local transaction before every publication/cancellation mutation or lease release. Reuse the common owner validation where appropriate. Add admission-aware synthetic finalization cases for stale reservation, generation, owner and attempt, asserting byte/state preservation on refusal, including the cancellation branch.

### R3 — Medium: terminal checkpoint loss does not prevent collector release

**Locations:** `apps/api/workers/admission_context.py:405`, `:433`, `:441`; pre-GO checkpoint verification at `apps/api/workers/admission.py:902`; terminal checkpoint write at `scripts/benchmark.py:1729`.

**Trigger:** terminal checkpoint evidence disappears after a marker collector trial returns but before normal release. The local child row retains a pre-GO checkpoint digest, but quiescence/release never validates a terminal checkpoint or its reservation/ordinal/attempt identity.

**Executed evidence:** ran the actual serial_collector_driver successfully with a marker and a fresh checkpoint, removed only that test's checkpoint, and called context.release. The host reached IDLE, the current collector lock was removed, and a later reservation in home-1 reached RESERVED with `checkpoint_exists=false`.

**Consequence:** normal release discards the collector blocker despite known loss of required final trial evidence. Pre-GO durability and generic terminal-child receipts do not prove preserved terminal checkpoint contents. This violates the P2 normal-completion/evidence-loss conditions; it is not deferred stale-lock recovery.

**Required remediation:** persist and verify a terminal trial/checkpoint receipt bound to the current reservation, ordinal and attempt before quiescence/serial advance/release. Account for legitimate checkpoint updates rather than comparing against the earlier awaiting-permit digest. Missing, incomplete, inconsistent or unreadable terminal evidence must preserve ownership and the lock. Add fault cases after exit/final publication and before cleanup, including the later-reservation rejection.

### R4 — Medium: routine heartbeat/progress writes consume host journal history

**Locations:** `apps/api/database/repository.py:36`, `:610`, `:624`, `:650`; `apps/api/workers/admission_context.py:235`. Requirement: `docs/DAY21_ADMISSION_PROTOCOL.md:47` says normal heartbeat/progress stays in the local store outside the authority journal.

**Trigger/evidence:** one ordinary repository.heartbeat after a fresh admitted claim advanced host sequence **3→5**, adding LOCAL_INTENT and LOCAL_CONFIRMED transitions. The same decorator wraps routine progress methods.

**Consequence:** workload cadence consumes the bounded append-only host witness and operation history, contrary to protocol v1's explicit capacity rule. No exhaustion was attempted; this is demonstrated unwanted journal growth, not a measured maximum safe job duration. The P2 freeze's mutation-binding language does not authorize silently discarding the protocol's heartbeat exception.

**Required remediation:** preserve host ownership and local job fencing while binding routine updates to the existing execution operation without appending a new host operation/witness pair for each heartbeat/progress update. Add a bounded repeated-update regression asserting no host-history growth and continued stale-owner refusal. If a different policy is intended, resolve the contract conflict explicitly before acceptance.

### R5 — Medium: required P2 driver-level evidence is incomplete

**Locations:** `tests/integration/test_admission_crash_ordering.py:27`, `:52`, `:61`, `:144`; `tests/integration/test_admission_local_fencing.py:143`, `:147`; `tests/admission_support.py:43`; `tests/integration/test_admission_launchers.py:157`.

The executed suites cover real drivers, but the following required obligations are not established by their passing cases:

- Generic `local_intent`/`local_commit` crash hooks stop at the first reconciliation operation in the application driver, not the later claim. CUTS lacks operation-specific claim_next/finish_job/finalization-terminal cuts. Terminal-children confirmation is not job publication. Add independently observed before/after claim and terminal-publication cuts, plus collector cleanup/unlink commit cuts where applicable.
- Wrapper rejection cases cover missing/used/EOF and selected malformed OFFER/GO. The benchmark `wrong_attempt` case sets `used=True`, so it proves used-channel refusal instead of wrong-attempt binding. P1 primitive corruption tests do not establish every required integrated nonce/identity/stale-generation/replay route. Add distinct, genuinely mismatched wrapper/channel cases with no marker or numerical import.
- Marker reads use Admission.inspect_authority, the implementation's own validator. They are useful work-time checks, but not an independent observer/parser of durable host/local/witness records at marker time. Add the promised independent temporal evidence, including local registration/checkpoint agreement.
- Synthetic finalization ledgers cover pre-recorded start states, but not admission-aware stale publish_finalization cancellation (R2) or preserved tombstone refusal. These are required non-training P2 coverage, distinct from deferred real ML/capability/holdout/MLflow tests.
- InputSentinel proves after-GO decoding; it does not assert thread environment before decoding. Marker work bodies return before normal thread-configuration paths when no prepared payload exists. Add non-numerical sentinels for configuration ordering and integrated import refusal.

**Consequence/remediation:** completion claims exceed direct executed evidence. Add narrowly scoped behavioral cases at the actual shared drivers, without replacing admission/claim/permit/checkpoint code or weakening assertions. These cases need no production authority, real stores, training or OS-security changes. Do not relabel them as later production/ML qualification.

## Acceptance matrix

“Verified” below means only the stated isolated property. “Partial/open” blocks acceptance where the row contains a required P2 obligation. Test names refer to the executed suites listed in the command table.

| P2 obligation | Direct code | Executed evidence and disposition |
|---|---|---|
| P2.0 frozen fresh host v2/local v8 layout; no existing-store upgrade | admission._validate_v2/TestAuthority.create; context fresh_metadata/_open_metadata; schema.COORDINATED_SQL | context v1/fresh/layout/version/install tests; independent genuine-v7-layout refusal was byte-preserving. Verified bounded fixture construction/refusal. |
| Registered filesystem identities; unregistered/mismatched/aliased store refusal | context._paths/_open_metadata; admission.reserve; admission_windows.pinned_paths | context path and missing-other-home cases; P1 replacement/hardlink cases. Verified exercised identities; comprehensive injected alias/denied/unsupported/TOCTOU cases remain incomplete coverage, not production qualification. |
| Admission before settings-driven I/O, reconciliation, claim, numerical imports | runner.main:20; benchmark.main:2289; supervisor.run_once:142; repository.execution_mutation | Six CLI refusal cases, naked callable cases, actual supervisor/collector drivers and no_ml checks. Verified exercised Windows refusal/order; positive production CLI intentionally unavailable. |
| No fixture flag/environment bypass or Windows legacy fallback | production_preflight; Admission.for_production; ChildChannel | CLI old flag/stdin/environment-home refusal and P1 production factory test. Verified inspected supported routes; no selectable qualified production backend. |
| Host intent → local commit/receipt → host confirmation; no host SQL transaction across local commit | context.local_call:235/stamp_transaction:215; admission._commit | local busy case and generic crash hooks; real claims run in positive cases. Partial: operation-specific claim/publication cuts missing (R5). |
| Short local waits and lock order; external work outside transition locks | context local_call/external_call; repository._begin; supervisor spawn/monitor | real BEGIN IMMEDIATE contention refused under two seconds; driver races/handshakes pass. 500 ms busy timeout/zero retries inspected. No observed inversion in supported paths; no complete inversion regression or hard stalled-I/O proof. |
| Independent host generation, local generation, owner and attempt fences | admission._owned; context.check_job; repository._owned_running_row | stale finish_job and P1 owner tests pass; stale finalization binding still mutates (R2). Open. |
| Private typed permit; held process identity; nonce/ordinal/attempt; consume before GO; replay refusal; endpoint closure | context.ChildChannel/authorize; admission register/arm/consume/authorize_child/wait_for_permit; supervisor._spawn_and_wait | real marker launches, wrapper failures, P1 malformed wire/direct-consume regressions and crash-before-GO cases pass. Partial integrated binding/replay matrix (R5); explicit multiprocessing transfers/closure inspected. |
| Prepared inputs decode after GO and thread setup precedes numerical import | execute.child_main:153; supervisor._spawn_and_wait prepared_payload | InputSentinel passes after-GO assertion; code sets thread environment before input.recv. Missing independent environment/import-order sentinel (R5). Real plan transport/ML runtime deferred. |
| Self execution without fabricated child permits | context.run_self:333; initial/seeds wrappers | self driver/history and failed-body/live-helper tests pass; self records have null permit sequences. Verified exercised behavior. |
| Retain parent/child history across serial trials and later reservations | admission._validate_v2/_save; context.next_trial | two-trial collector and later-home self-history tests pass. Verified exercised history; maximum-history capacity/performance unqualified. |
| All reserving roles, both orders and synchronized races across one/two homes | context.acquire; supervisor.run_once; collector/self drivers | all ordered different-role pairs and synchronized different-role pairs passed; observable single-owner markers. Synthetic occupied authority blocks. No actual recovery command claimed (P3). |
| Verified child exit and known helper shutdown before quiescence | supervisor._shutdown; context.quiesce; monitor_trial_with_threads | held-handle crashes and live helper/probe timeout tests pass. Descendant counterexample invalidates complete quiescence claim (R1). |
| Terminal local publication, exact cleanup, witnessed QUIESCENT/RELEASING/IDLE | context.quiesce/release; repository.finish_job/release_collector | positive application/collector cleanup, conflicting lock and release-witness/disk cuts pass. Terminal checkpoint loss still admits (R3); finalization fence open (R2). |
| Unknown descendants, incomplete checkpoints, cleanup failure and partial witnessed transitions fail closed | same lifecycle paths; admission._locked | partial witness, checkpoint-write failure and probe timeout cases retain blockers. Surviving descendant and missing terminal checkpoint do not (R1/R3). Open, required P2. |
| Routine heartbeat/progress outside host journal | repository execution_mutation/heartbeat/progress | independent heartbeat adds two witnessed transitions. Open (R4). |
| Preserve durable-start, cancellation, stale-publication and tombstone semantics | repository.start_evaluation/_consume_evaluation_authorization/publish_finalization/reserve_finalization; supervisor._finalization_terminal | synthetic pre/post-start ledgers retain reserved/consumed markers and issue zero authorizations. Stale coordinated finalization branch fails R2; admission-aware tombstone case missing R5. Actual holdout/ML/tracking execution remains genuinely deferred. |
| Marker tests use actual shared drivers | tests.admission_support.drive; collector_trial/serial_collector_driver; supervisor child path | actual claims, spawned wrappers, checkpoints, monitors and terminal writes execute. Full public callable refuses; marker and dormant full loops share collector_trial and launch/monitor helpers. This does not execute the guarded full orchestrator/API-server lifetime or qualify real workloads. R5 records required missing observations. |
| P1 R1/R2 regressions preserved | admission typed parser/disk projection and unchanged P1 tests | 56 unit + 102 integration cases independently pass. Verified this P2 revision's exercised primitive regressions, not blanket P2 acceptance. |
| Isolation, production closure and downstream gates | explicit fresh fixtures; unconditional full guard; no production context composition | four suites and review harness used fresh state and owned bounded handles; all 104 frozen files unchanged. Verified scope restrictions. Stage 1/G3 remain blocked. |

## Actual execution

Existing locked Windows Python 3.12.15; no dependency install/sync. Commands ran in the requested order, with no overlap:

| Command | Actual result |
|---|---|
| `uv run --locked --no-sync pytest tests/unit/test_admission_context.py tests/integration/test_admission_local_fencing.py -q` | 81 passed, zero skips, 275.84 s, exit 0 |
| `uv run --locked --no-sync pytest tests/integration/test_admission_launchers.py tests/integration/test_admission_crash_ordering.py -q` | 70 passed, zero skips, 162.86 s, exit 0 |
| `uv run --locked --no-sync pytest tests/unit/test_admission.py -q` | 56 passed, zero skips, 14.07 s, exit 0 |
| `uv run --locked --no-sync pytest tests/integration/test_host_admission.py -q` | 102 passed, zero skips, 131.45 s, exit 0 |

These are 309 independently passing existing cases, not an acceptance target. No test was skipped to achieve this result.

Additional command, after all four groups:

```powershell
uv run --locked --no-sync python "$env:TEMP/modelarena-p2-review-448869a8a93d4c52bbc6f10db84c628c/counterexamples.py"
```

Harness exit 0 reports observations, not passing acceptance. Its six cases reported:

```text
stale_finalization_binding: job=cancelled, finalization=locked_failed, lease=[null,null], phase=LOCAL_READY
actual_v7_readonly_refusal: LOCAL_SCHEMA_REQUIRED, byte_preserved=true
heartbeat_host_journal: before=3, after=5, added_transitions=2
pre_spawn_failure: CONTEXT_PHASE, job=running, phase=LOCAL_READY, children=0
missing_terminal_checkpoint: host reached IDLE; checkpoint_exists=false; later owner reached RESERVED
surviving_descendant: descendant_alive=true, job=interrupted, phase=IDLE, later_marker=true
```

The pre-spawn preparation failure is a conservative availability observation: the failed external intent remains unresolved and subsequent publication rejects LOCAL_READY. It does not establish unsafe release, and this review does not require automatic recovery from that uncertain intent. Preserve the blocker; avoid masking the original diagnostic if this path is later improved.

Evidence is retained under `%TEMP%/modelarena-p2-review-448869a8a93d4c52bbc6f10db84c628c/`: source-before/after.json, group-1 through group-4.txt, counterexamples.py/output and fresh per-case fixture folders. Harness SHA-256: `BA2814611EB7DE8E2C1F1631FDA94B7AFD07F906F260114C54187CB1633B032A`. Source-before.json SHA-256: `9984DD3A6945493479B722A7873243A3A143472CF5CBAA3148EE6E611E7E620E`. No retained earlier probe store was opened. The expected preparation-failure warning appeared on stderr; PowerShell rendered it as NativeCommandError while the Python and wrapper exit codes remained 0. Initial read-only discovery included a corrected PowerShell empty-pipeline syntax error and unsupported rg shell-glob attempts; neither executed a test or changed files.

## Reviewed SHA-256 fingerprint

| File | SHA-256 |
|---|---|
| apps/api/workers/admission.py | C886A66AA2C94761043C00940C96F5301E3AFF887E743EC4E11653CB5827EF06 |
| apps/api/workers/admission_windows.py | 3BEADB6BEE0D13DBA168D1718FE00B100B8A2D4A21ECF0F0213F04EEC88C7C5D |
| apps/api/workers/admission_context.py | B89D8597C8D9111485F6C53D47FF9A31A43797A9A1F2BFCD78CC89C3326E608D |
| apps/api/workers/runner.py | 49F7B5790C27B08C942AE8AFAE68248A94EDFD20B293CE977F7A472474589DE0 |
| apps/api/workers/supervisor.py | DDF7FEFBB8A157895F6204E5C585C7CA89CE10D34CAD345519E2A99DB163F9D6 |
| apps/api/workers/execute.py | E1E75784D23E3B2264007EEABC923F82DD47EA3DB1621ED154311EC1EFC8E47C |
| apps/api/database/schema.py | 0B3EFC93A20D6348DEAF699BF77814DE10EEEE1684D2B470B67FF5FDC0F457E5 |
| apps/api/database/repository.py | E565491DC8331583F338B416015A41E3F74DE622ECD61A7780CC24546257B80E |
| scripts/benchmark.py | 877C4B532458EE5B0D372FAA3D62F5B18A4C83462E254741CFF6A2D2C4408ED7 |
| tests/unit/test_admission_context.py | C17BA3F261EE9689EB84548C9FF81BF6785430783E637278E5FF9F4D8BE260F8 |
| tests/integration/test_admission_local_fencing.py | 81920B19FD628C87101AAA8955708D2AE09B909BD4532A8E0561AA421B34E636 |
| tests/integration/test_admission_launchers.py | 58CE6F567F096178A39F6439AD303DE979641AB5807B35544BDF7EAF8A7E8941 |
| tests/integration/test_admission_crash_ordering.py | D98AC411DCA92C2EFD2A864C4FECEC6942A189671D99FE566A9FC9D706284D9E |
| tests/admission_support.py | B28C60E8263460B6CF5BFC242AFEFCF491BAF20261B4FA7258990BE7182312C2 |
| tests/unit/test_admission.py | ABFC540D62A3EDD2AC7ECA2A1C75EE04CE7C7159A15A5965E563D5702FBA099F |
| tests/integration/test_host_admission.py | 68DFA5C115A85E158EE40D573C216E02849E9158971356D5F55A1193F8927023 |

## Disposition and next actions

Resolve R1–R4 and supply the missing required P2 evidence in R5, then obtain independent re-review against a new frozen fingerprint. No dependency or missing runtime blocked the requested suites; the blockers are the observed behavior and identified acceptance evidence. Comprehensive filesystem metadata/inversion evidence also remains explicitly partial in the matrix and must be accounted for before asserting those broader P2 obligations complete.

Genuinely deferred and unaccepted work remains production bootstrap/enrollment/file ACL and Global/cross-session/principal qualification, actual boot/Restart/legacy lineage, real migration/recovery, power-loss and stalled-I/O qualification, maximum-history performance, real ML/tracking/finalization/holdout transport and POSIX runtime regression, native-fit cancellation, Stage 2 and resource/usability/batch evidence. Coherent DB+witness rollback remains the approved no-restore/requalification limitation. These boundaries do not excuse R1–R5.

Only this review report, appended VALIDATION evidence and the current handoff are repository deliverables. No implementation repair, production provisioning, security change, legacy migration, recovery, real-state lock/checkpoint action, Windows Restart, ML execution/training/benchmark, dataset download, holdout evaluation, settings adoption, Day 22, commit or push occurred. No new authorization follows from this review.

Final preservation checks confirmed the original VALIDATION bytes remain an exact prefix and the original handoff bytes remain an exact suffix. Final source/config comparison still reported zero differences; git diff --check passed with the existing line-ending warnings.
