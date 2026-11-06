# Day 21 independent P1 review — 2026-11-02

**Latest verdict after independent re-review: P1 ACCEPTED for the bounded primitives/test-authority scope — 2026-11-02. Stage 1 and G3 remain BLOCKED.** R1 and R2 are closed against the reviewed remediation hashes and fresh sequential owning-suite results: 56 unit and 102 integration tests passed, zero skips. See the re-review record below for evidence and limits. No P2 or real runtime-state action is authorized.

**Historical first-review verdict: changes required.** Two medium-severity P1 defects were reproduced despite both original owning suites passing. The original findings and reproduction evidence below are preserved. Neither review changed application or test code.

Historical implementer response: the user subsequently authorized bounded P1 R1/R2 remediation. See the remediation entry in [VALIDATION.md](VALIDATION.md) and protocol implementation clarifications. That response itself did not accept P1; the separate independent disposition below now governs the reviewed revision.

## Authority and method

Read the complete `PROJECT_SPEC.md`, repository `AGENTS.md`, complete `DAY21_ADMISSION_PROTOCOL.md`, shared execution contract in `IMPLEMENTATION_PLAN.md`, relevant worker/resource and section 9.1 architecture text, current handoff, and P1 implementation evidence beginning at `VALIDATION.md:2698`. The dated P1 authorization governs historical proposal-only wording. Admission P1 is distinct from optional product P1 features.

Used the installed graphify skill and existing graph, without rebuilding. Vocabulary expansion: `admission reservation identity permit mutex witness rollback filesystem`. Actual commands:

```powershell
graphify query "admission reservation identity permit mutex witness rollback filesystem" --budget 2200
graphify reflect --if-stale
```

The query traversed 254 nodes and printed 61 within budget. It located `Admission` (`admission.py:L450`), `Permit` (`L125`), adapter and owning test nodes. Reflections contained zero memories. Graph documentation semantics may be stale; all conclusions below come from direct inspection of the complete four code/test files and isolated execution. A navigation/result note was saved with `graphify save-result ... --type query --nodes Admission Permit --outcome useful`; this is documentation feedback, not a graph/code rebuild.

Existing dirty tracked/untracked files were preserved. No real authority, application store, lock or checkpoint was opened as a test input. Tests used the existing locked environment, Python **3.12.15**, `os.name=nt`; no installation/synchronization, host/session/account inventory or security-policy change occurred.

## Findings, ordered by severity

### R1 — Medium / P1: malformed typed READY and GO pass binding equality

Locations: `apps/api/workers/admission.py:768`, `:802`; related HELLO comparison at `:761` and OFFER/dataclass identity comparison at `:790`. Owning coverage: `tests/integration/test_host_admission.py:214` and `:358`.

READY and GO compare decoded dictionaries using Python equality. It equates `True` with `1`, and equal-valued integers/floats. Canonical JSON round-tripping in `_receive` does not enforce a field schema: canonical `true` and `6.0` are valid JSON. OFFER has explicit integer checks for some fields; READY/GO do not repeat them or use a type-preserving binding comparison.

**Actual failure:** with a real temporary authority/reservation, waiting child and durable arm/consume transitions, GO was changed to `generation=true`, `ordinal=true`, and floating `consumed_seq` with the expected numeric value. `wait_for_permit` accepted it and the child wrote its work marker, exit code 0. Separately, a test-owned child returned READY with `generation=true` in place of integer 1; `authorize_child` consumed the permit and sent GO, leaving RUNNING and a marker. Both messages should be malformed under protocol section 4's fail-closed child rule.

This demonstrates incomplete typed binding, not overlapping reservations, a successful stale-generation attack or authentication against malicious same-SID code. The test channel remained private and the reservation remained occupied. Even within that trust boundary, malformed participating messages must not authorize work.

**Required acceptance:** real waiting/marker children plus table-driven type substitutions for HELLO/OFFER/READY/GO and direct permit inputs: booleans/floats in integer generation, ordinal, issued/consumed sequence and PID/session/creation fields, wrong/missing/extra fields, and invalid attempt/token shapes. Malformed READY must not consume the permit or emit GO; malformed GO must produce no marker while retaining the consumed reservation. Preserve successful integer-only handshake, duplicate-consumption rejection and stale-owner tests. Check exact field types before equality; an expected dictionary alone is insufficient.

### R2 — Medium / P1: disk headroom omits SQLite transition writes

Locations: `apps/api/workers/admission.py:557`–`:558`, `:574`–`:578`, and `_save` at `:236`. Owning coverage: `tests/unit/test_admission.py:219`.

The preflight allows a transition when free disk is at least 16 MiB + 4096 bytes. That budgets the bounded witness pair but not the SQLite DELETE rollback journal, database growth or rewritten semantic rows. `_save` deletes/reinserts homes/children/operations and appends events; their footprint is not bounded by the 4 KiB check. Protocol section 2 requires projected bounded transition writes **plus** a 16 MiB margin.

**Actual failure:** injected only the free-space observation as **16,781,312 bytes** (16 MiB + 4096), on a normal temporary disk. During the first reservation, the existing `before_db_commit` hook measured a temporary SQLite rollback journal of **33,344 bytes**. The transition was still admitted and finished RESERVED. The rollback journal alone exceeds the advertised write allowance; witness writes and possible database growth are additional. No real disk exhaustion was attempted. This proves under-accounting, not an observed ENOSPC failure or loss of exclusion.

**Failure scenario:** under real low space this consumes the intended margin or encounters ENOSPC after PREPARE, stranding the authority uncertain instead of refusing before mutation. Existing fail-closed crash handling limits overlap risk but does not satisfy the approved resource precondition.

**Required acceptance:** inject free-space observations around a conservative bound including rollback journal, SQLite growth/rewrite, sidecars and both witness frames. Cover initial reservation and representative bounded accumulated state; verify insufficient projected headroom refuses before PREPARE with byte-identical store/witness. Verify cleanup reserve and journal threshold separately, including boundary values and cleanup exhaustion retaining ownership. No real low-disk experiment or changed host configuration is needed. Current `free=1` and witness-limit-minus-one tests prove only gross refusal, not sufficiency of the projection.

## Invariant and evidence assessment

| Area | Direct finding and evidence boundary |
|---|---|
| Single reservation | Mutex serializes validated state reads/writes; reserve requires IDLE and increments generation. Real same-authority two-process race records one WIN, one BLOCKED and one ENTER/EXIT pair. This establishes the fixture primitive, not all launchers/homes/sessions. |
| Owner fencing | `_owned` checks reservation, generation, constant-time token hash, persisted parent identity and current process identity. Stale capability/sequence tests and no-work release tests pass. Python numeric type equality remains relevant to strict input validation (R1); no second slot was observed. |
| Identity and permits | Native identity retains FILETIME integer ticks, SID/session; registration and consumption reread identity. Nonce hashes, ordinal/attempt/reservation binding, durable consume before GO and occupied RUNNING are present. Production held-process-handle/channel inheritance plumbing remains P2. R1 prevents accepting the claimed general malformed-message guarantee. |
| Lock order | Process-local guard precedes native wait; host connection/transaction follows native acquisition. Spawn, channel waits and join occur outside gate contexts. There is no local application transaction in these modules, so local-DB inversion prevention is not demonstrated by P1. |
| Contention and deadlines | Native contention, local reentrancy, wrong-thread release and handle noninheritance pass. Gate checks elapsed time before/after its body; blocking OS/SQLite/flush calls are not a hard preemptive five-second deadline proof. No current test establishes a bound for stalled I/O. |
| Abandonment | Actual process-death abandonment refuses the operation; a later inspection validates unchanged fixture state. Last native handle disappearance does not erase RESERVED. A separate thread-death probe found the process-local guard still held, so another wrapper reports MUTEX_BUSY before observing native abandonment. This remains fail-closed; it is an availability/diagnostic limitation, not evidence of takeover or permission to release a lock. Add a documented thread-death regression; current suite proves process death only. |
| Crash transitions | PREPARE → SQL commit → COMMIT ordering and head rereads are present. Unit injected cut points and four actual subprocess exit points refuse fresh admission or retain RESERVED. Real death cases exercise reserve, not every arm/consume/final-release cut point. No power-loss/storage-flush durability qualification follows. |
| Release | Local claim or any spawn/child history prevents no-work release. Two witnessed release steps preserve a blocker on uncertainty. Full quiescence/post-work release is deliberately absent. Release fault tests stop in the first release transition; they do not enumerate both transitions' cut points. |
| Store loss/rollback | Existing-only open and pinned IDs reject missing components, whole fixture loss, partial DB/witness rollback and same-content replacement. Complete coherent rollback is explicitly accepted by the test as indistinguishable IDLE; it is the approved operator no-restore/requalification limitation, not a detector or newly found defect. |
| Evidence inspection | Read-only inspection is byte-preserving in normal and crash-left hot-journal tests. This evidence applies to inspect methods; ordinary mutation opens SQLite read/write. No general claim that every rejected mutating call preserves crash-recovery sidecars is established. |
| Filesystem | Adapter pins ancestors against ordinary deletion, rejects reparse/name-sync/UNC/device/ADS and non-fixed/non-NTFS paths, checks final path, volume/file IDs and file link counts. Real temporary hardlink and replacement tests pass. Short-name/junction/symlink, denied/unsupported metadata, wrong-volume and between-check/open cases are not comprehensively exercised by these suites. Injected metadata cases remain an evidence gap; real privileged/environment cases remain later gates. Same-user malicious replacement remains outside the approved boundary. |
| Permissions | Temporary mutex tests reject excessive and insufficient SID rights and wrong-type collision. Owner/DACL validation uses an explicit allowlist, protected DACL and non-inheritable handle. These are not registry/root/leaf effective-rights or SQLite-sidecar deployment permission tests. Production file/bootstrap permission verification is deferred. |
| Test strength | Independent witness parser recomputes hashes and SQL head; real marker tests are stronger than return-value assertions. The success test at `test_host_admission.py:191` checks final RUNNING/marker sequence; code inspection supplies commit-before-GO ordering, but the test does not independently inspect the witness at the instant of marker creation. Do not advertise complete temporal/crash/forgery coverage from these checks. |

## Actual commands and results

Executed sequentially using existing dependencies:

```powershell
uv run --locked --no-sync pytest tests/unit/test_admission.py -q
# 43 passed in 3.39s; exit 0; zero skips
uv run --locked --no-sync pytest tests/integration/test_host_admission.py -q
# 22 passed in 19.06s; exit 0; zero skips
```

Additional review harness was written outside the repository. Only one waiting/marker child ran at a time. Every child was joined; identity-aware termination was available only for owned test handles. No arbitrary PID or real lock was touched. Fixture evidence is retained, not deleted.

```powershell
uv run --locked --no-sync python "$env:TEMP/modelarena-p1-review-xdk4hbx6/review.py"
# MALFORMED_GO {"exitcode": 0, "marker": true, "phase": "RUNNING"}
# MALFORMED_READY {"exitcode": 0, "marker": true, "phase": "RUNNING"}
# THREAD_DEATH MUTEX_BUSY
# exit 0 (harness reports observed behavior, not passing acceptance)
```

First harness invocation exited 1 with `TEST_ROOT_NOT_ISOLATED` because `__file__` used the Windows short-name spelling. Resolving **only the harness's own temporary path** before constructing fixtures corrected it; the rerun above produced the observations. No authority existed at the first failure, and application code was not changed.

R2 was run as a PowerShell here-string piped to `uv run --locked --no-sync python -` (exit 0). Reproduction core, with imports of `Path`, `tempfile`, `SimpleNamespace` and admission as `a`:

```python
root = Path(tempfile.mkdtemp(prefix="modelarena-p1-budget-")).resolve()
authority = a.TestAuthority.create(root / "authority")
gate = a.Admission.for_test(authority)
original = a.shutil.disk_usage
a.shutil.disk_usage = lambda _: SimpleNamespace(free=16 * 1024 * 1024 + 4096)
def fault(label):
    if label == "before_db_commit":
        print(Path(str(authority.database) + "-journal").stat().st_size)
gate._fault = fault
try:
    gate.reserve("full", authority.parent, authority.boot, authority.interval)
    print(gate.inspect_authority().phase)
finally:
    a.shutil.disk_usage = original
```

Actual observation: `rollback_journal_bytes=33344`, `advertised_write_budget=4096`, `precheck_free=16781312`, `phase=RESERVED`. Evidence retained at `%TEMP%/modelarena-p1-budget-gjlbi0eq`. This overrides an observation in the test process only; it does not consume or alter actual host free space beyond small ordinary fixture files. The permit/thread harness asserted no numpy/sklearn/torch/mlflow imports.

SHA-256 of all four reviewed files matched before and after the additional probes:

| File | SHA-256 |
|---|---|
| `apps/api/workers/admission.py` | `24a5ecacba3103a2631fdb44a751464c699bb1d6b1450a9d6f59cb6ef07de9da` |
| `apps/api/workers/admission_windows.py` | `2cc2a110581d915471d0c75b0be033e2f918793a87f1421300a49f9a6504b4f3` |
| `tests/unit/test_admission.py` | `dbb9d4bca827d8431d40853f7b98d0215f540fb771027dfa2d00b833c09d3d12` |
| `tests/integration/test_host_admission.py` | `343530a8a91a9d2f11325bc5e358aec342269b224ef58d78bcc3abde801b4c7a` |

## Deferred work and disposition

The following are approved later-phase boundaries, **not additional P1 defects merely because absent**: real ProgramData/HKLM provisioning and marker/manifest/ACL verification; production enrollment and Global same-SID cross-session/unenrolled-principal qualification; boot/CIM/event and actual Restart evidence; all-launcher/alternate-home admission; application local claim/checkpoint/registry and finalization integration; owned process-handle launch plumbing; normal work cleanup and serial next-trial release; migration with live legacy connections; manual recovery and descendant/legacy evidence; POSIX product regression; power-loss assurance. Production `for_production()` has no fixture parameter and its operations raise `PRODUCTION_UNQUALIFIED` before real-store access. That is the correct P1 boundary, not production readiness.

Native-fit cancellation/headroom, Stage 2 provenance/optimizer evidence, separately authorized benchmark/desktop/API/stress collection, and adoption of resource settings remain outstanding. T=4 and 4 GiB stay provisional; full collector guard stays in place.

R1/R2 require remediation and owning behavioral acceptance before **P1 can be accepted**. Coverage observations above must be addressed or explicitly bounded in subsequent evidence; no missing real-OS result is promoted to a pass. This review performed no application integration, real provisioning, migration, recovery, host security change, real lock/checkpoint mutation, Windows Restart, ML execution, benchmark, commit or push. **Stage 1 and G3 remain blocked regardless of the 65 passing P1 tests.**


## Independent remediation re-review ? 2026-11-02

**Verdict: P1 accepted within its approved admission-primitives/test-authority scope. No remaining blocking finding was identified in this revision. Stage 1 and G3 remain BLOCKED.** This supersedes the first review's changes-required disposition only for the remediation revision identified below; historical findings remain valid for the original code.

Re-read the complete project specification and applicable repository instructions, current protocol (including R1/R2 clarifications), shared execution contract, architecture/handoff and implementation/remediation validation records. Inspected both admission modules and their owning suites directly. Graphify vocabulary expansion was `admission permit identity disk budget allocation cleanup witness`; `graphify reflect --if-stale` reported one useful memory, whose lessons were read. `graphify query "admission permit identity disk budget allocation cleanup witness" --budget 1800` traversed 293 nodes, displayed 51, and located `_parse_permit`, `DiskBudget`, `_disk_budget`, allocation and regression-test nodes. Graph output was used for navigation, not proof of the fixes.

### Finding disposition

| Finding | Severity / status | Direct verification and acceptance evidence |
|---|---|---|
| R1: numeric type coercion in READY/GO | Medium / **closed** | `admission.py:138` validates exact permit and nested identity schemas, excludes bool/float integer substitutions, and checks consumed-sequence semantics. HELLO is validated before binding; OFFER/READY/GO and direct consume all use the validator (`:794`, `:847`, `:881`). Equality follows validation. Real regression cases at `test_host_admission.py:423` and `:444` now reject the previously accepted messages; `:522` covers 77 wire permutations and `:561` covers direct substitutions. Rejected READY retains PERMIT_ARMED without GO; rejected GO produces no marker while RUNNING remains occupied. Successful handshake and duplicate/stale rejection still pass. |
| R2: witness-only disk allowance | Medium / **closed within documented SQLite/NTFS assumptions** | `admission.py:293` projects the exact SQL in a memory clone, observes peak pages, and funds a larger page ceiling, conservative original-page journal, allocation-rounded DB/witness/sidecar bytes and the unchanged 16 MiB margin. `:633` checks witness capacity separately, configures/verifies the real connection's page cap and memory temp storage before PREPARE, and requires free space strictly above the complete budget. `admission_windows.py:309` queries allocation granularity. The old 16 MiB + 4096 observation now refuses without DB/witness mutation (`test_admission.py:322`). Initial and 12-cycle histories cover below/equal/above projected thresholds and compare actual fixture journal/DB sizes to the allowance (`:333`). Cleanup/exhaustion and late SQLITE_FULL/partial-PREPARE/failed-COMMIT cases retain blockers (`:369`, `:381`, `:397`). |

The R2 review checked the formula and enforced writer cap, rather than treating a measured 33,344-byte journal as a universal bound. The 16 spare pages and funded full capped image are conservative availability allowances; they do not prove a particular transaction always completes. Late failure remains uncertain and cannot authorize GO/new work. Boundary tests partly use the implementation's budget to locate thresholds; the original independently motivated low-budget regression, actual size observations and controlled real SQLITE_FULL provide additional behavioral evidence. Coverage is finite, not a proof for arbitrary VFS/filesystem behavior or maximum accumulated-state performance.

Owner/reservation/generation fencing, one-slot exclusion, mutex ordering, short transition contexts, witnessed crash refusal, no-work release restrictions, missing/replaced-store refusal and read-only inspection remain intact in direct inspection and rerun suites. No recovery, provisioning, force-release or fallback production backend was introduced. Production operations remain `PRODUCTION_UNQUALIFIED`.

### Actual verification and preservation

Existing Windows Python **3.12.15**, locked dependencies; commands executed sequentially:

```powershell
uv run --locked --no-sync pytest tests/unit/test_admission.py -q
# 56 passed in 13.51s; exit 0; zero skipped
uv run --locked --no-sync pytest tests/integration/test_host_admission.py -q
# 102 passed in 128.71s (0:02:08); exit 0; zero skipped
```

These were independent full owning-suite reruns, not copied implementer results. Tests used fresh temporary stores, random Local Windows test objects and bounded non-training children only. No earlier retained probe authority or real runtime store was reused. No extra training/application/full regression suite was run. `git diff --check` passed with existing LF/CRLF warnings; the final documentation check is also recorded in VALIDATION.

All four source/test SHA-256 values matched the remediation handoff and remained unchanged during review:

| File | SHA-256 |
|---|---|
| `apps/api/workers/admission.py` | `401ff8544a4ea2b1e4da8f012012c56264478310e35bc16584d8e1607dbd58e9` |
| `apps/api/workers/admission_windows.py` | `7f34c2e4f15ec37c16c4ac01431edc36f4cc28f946e1266645fc4dabf52a1937` |
| `tests/unit/test_admission.py` | `abfc540d62a3edd2ac7eca2a1c75ee04ce7c7159a15a5965e563d5702fba099f` |
| `tests/integration/test_host_admission.py` | `68dfa5c115a85e158ee40d573c216e02849e9158971356d5f55a1193f8927023` |

### Acceptance boundary and outstanding evidence

P1 acceptance establishes the reviewed primitives and the exercised isolated failure behavior. Free space is observed, not reserved; subsequent space loss and unsupported storage behavior remain outside a successful-preflight guarantee. Coordinated DB+witness rollback remains undetectable under the approved operator no-restore/requalification rule. Process-local guard behavior after thread death, exhaustive filesystem metadata and permit/release crash permutations, independently sampled marker-time durability, hard stalled-I/O deadlines, power-loss durability and maximum-state overhead are still unqualified observations/gaps, not newly passed criteria. The current tests and code do not establish an unsafe takeover in these cases; their documented bounds remain explicit and must be carried into later qualification.

Real provisioning/registry/manifest/file permissions and enrollment, production Global/cross-session/unenrolled-SID qualification, boot/Restart/legacy proof, all-launcher and local claim/checkpoint/finalization integration, owned-handle launch plumbing, normal post-work release, migration and recovery remain **deferred and unaccepted**. Acceptance does not turn fixture identities/local evidence into production proof. Native-fit cancellation/headroom, Stage 2 evidence and separately authorized benchmark/desktop/API/stress/settings work remain outstanding. Keep the full collector guard and provisional T=4/4 GiB.

Only review/status documentation and graphify documentation feedback were changed. Existing source changes, authorities, locks, checkpoints and retained probe evidence were preserved. No application integration, real provisioning, migration, recovery, host security changes, real lock release, Windows Restart, ML execution, benchmark, commit or push occurred. A P2 plan and any later execution still need separate authorization; **P1 accepted does not pass Stage 1 or G3**.
