# Day 21 P2 remediation — continuation

Resumed on 2026-11-06 after the owner's 2026-11-05 pause. Bounded R1–R5 remediation is
**ready for independent re-review; P2 is not self-accepted**. Preserve every existing tracked and
untracked change, including the historical independent review. Work and reports
for this task use English.

## Current state

- **R1 CLOSED under the 2026-11-06 bounded owner decision:** two real-driver
  bootstrap-descendant cases first went RED. The owner authorized enumeration,
  exact identity and job membership verification/assignment of existing child
  branches before GO, fail-closed refusal, and one owned-interpreter test; no
  launch-mechanics changes, within two focused hours. The addition is implemented
  in the existing R1 files. Those two cases and the other selected R1 cases pass
  (11 total), including native image/identity and exact job membership before GO
  through the actual supervisor. Service-mediated creation remains excluded;
  this is bounded cooperative evidence, not production or arbitrary-lineage
  qualification. See latest VALIDATION for final suites, diagnostic failures,
  limitations and hashes; the old table below is historical.
- **R2 rechecked:** 16 stale-fence cases cover both cancellation and publication
  entry, preserving local terminal/lease/audit rows on refusal. Historical five
  RED/GREEN cases remain carried evidence, not a new acceptance claim.
- **R3 repaired further:** typed terminal identity comparison and a post-binding
  recheck prevent false QUIESCENT. Fifteen fault cases cover terminal publication,
  binding and serial advance; two terminal write-failure cases retain evidence,
  lock and ownership. The approved controlled interval excludes concurrent
  external writers; this does not enforce against arbitrary same-user mutation.
- **R4 rechecked:** 15 byte-preserving stale host/owner/generation/attempt/operation
  cases cover all routine methods, alongside the repeated-update no-growth test.
  Protocol v1's explicit heartbeat exception qualifies the freeze's general
  operation-binding language; routine updates reuse the existing finished claim.
- **R5 added evidence:** seven claim/finish/collector cleanup cuts (including
  unlink before commit), six pre/post-start finalization terminal cuts, 12 actual
  driver binding/prior OFFER/GO replay cases, direct pre-GO and work-time durable
  observations, admitted driver tombstone preservation, prepared-input ordering
  and first-numerical-import cutoffs. The observer uses the OS mutex adapter for
  synchronization, but parses SQLite/witness/checkpoint bytes independently and
  allows legitimate running checkpoint updates. See latest VALIDATION for exact
  results. Final sequential results are 115 / 137 / 56 / 102 passed, no skips,
  plus the owned-interpreter proof on the same frozen fingerprint. Independent
  re-review is next; production qualification and Stage 1/G3 remain blocked.

Historical evidence before this resume: an earlier frozen sequential suite run
reported 87 passed; then 73 passed and 2 failed (R1); then 56 passed; then 102
passed, with no reported skips. A later sequential run was interrupted at the
user's request during its first suite; it has no final suite result. The parent
command session ended after Ctrl+C, but independent verification of cleanup of
any in-flight test-owned child from that interrupted run is not established.
Do not reuse its temporary authorities or infer successful cleanup from missing
PIDs. The latest VALIDATION entry records prior commands and observations; the
current fingerprint is in the latest VALIDATION entry. The table below is historical.

Historical graph update: `graphify update .` completed with 2,311
nodes and 8,026 edges. Community labels and document semantics remain stale.
`git diff --check` passed with existing LF/CRLF warnings.

Historical pre-resume SHA-256 (not an acceptance fingerprint):

| Path | SHA-256 |
|---|---|
| apps/api/database/repository.py | 181436F01119E3E786632A1478EC7A03492B0FF949B71C7F30D2AB6FD33C3AE7 |
| apps/api/workers/admission_context.py | 778705946C12D5DF620186F8E575307647B3490ACF6D92CC76A58FAB5E718E9A |
| tests/integration/test_admission_local_fencing.py | 9B25F660EC9EDC60CB4543997D46355B7305E8D0DC8BBB79A39900399629C95C |
| tests/integration/test_admission_launchers.py | 3AB8B5A777920AEDB250172F26F32147B801F6D325612BCC783DB9B5D10C7E71 |
| tests/integration/test_admission_crash_ordering.py | 6FD2B961EDFAD2CC4B14D74E0A14AFA6CFE943E7215F48902672A78195C15FD2 |
| tests/admission_support.py | EDAB1AAA3E58AC8EB0C195CC4353EDCB625FF96532928B4D6DA7FB724B5F5231 |

## Historical continuation prompt (consumed on 2026-11-06; not current permission)

```text
Continue as implementation owner for ModelArena admission P2 remediation R1–R5.
Use English. Read AGENTS.md and the complete docs/PROJECT_SPEC.md, then the
protocol, P2 plan/contract/review, implementation plan and shared execution
contract, latest VALIDATION and handoff, and
docs/DAY21_P2_REMEDIATION_CONTINUATION.md. Inspect the actual working tree,
diff and hashes; preserve all existing tracked and untracked changes. Carry
forward the recorded evidence; do not restart or present historical passes as
acceptance.

Complete the outstanding R1–R5 implementation and specific evidence in
DAY21_P2_REVIEW.md using independently authored RED/GREEN behavioral tests
through the real shared drivers. R1 must fail closed for live or unknown owned
descendants, for application and collector, without treating a direct-child exit,
missing PID, snapshot, caller assertion, or incomplete Windows job membership as
proof. Resolve the documented enforcement-boundary conflict before implementing
any protocol, enforcement boundary, dependency or scope change; continue all
independent authorized work. Recheck the partial R2–R4 fixes and complete all
remaining R5 crash cuts, replay/binding, independent durable-record observation,
tombstone and thread-order tests. Never weaken protocol semantics or tests.

Use only fresh temporary authorities, metadata, locks and checkpoints; bounded
non-training workloads; at most two active test-owned subprocesses per case;
and verified owned-handle cleanup. Do not open retained probe stores or actual
runtime state. Missing dependencies block installation. Freeze source and tests
during subprocess runs. After implementation run these suites sequentially:

uv run --locked --no-sync pytest tests/unit/test_admission_context.py tests/integration/test_admission_local_fencing.py -q
uv run --locked --no-sync pytest tests/integration/test_admission_launchers.py tests/integration/test_admission_crash_ordering.py -q
uv run --locked --no-sync pytest tests/unit/test_admission.py -q
uv run --locked --no-sync pytest tests/integration/test_host_admission.py -q

Append exact RED/GREEN and final results, failures, skips, limitations and final
hashes to docs/VALIDATION.md; update DAY21_SESSION_HANDOFF.md and the code graph.
Preserve DAY21_P2_REVIEW.md. Do not self-accept P2; report ready for independent
re-review only when all required fixes and evidence are complete. Keep production
PRODUCTION_UNQUALIFIED, the public full collector guard active, T=4/4 GiB
provisional, and Stage 1/G3 BLOCKED. No real provisioning, host security change,
legacy migration, recovery, real-state lock/checkpoint change, Windows Restart,
numerical-stack import or ML execution in tests, training, benchmark, download,
holdout evaluation, settings adoption, Day 22, commit or push is authorized.
```
