# Day 21 P2 remediation — paused continuation

Paused at the user's request on 2026-11-05. Implementation is incomplete and
**not ready for independent re-review**. Preserve every existing tracked and
untracked change, including the historical independent review. Work and reports
for this task use English.

## Current state

- **R1 is open and unsafe:** application and collector driver regressions both
  fail because a live descendant does not prevent release. The new tests retain
  and clean up an independently duplicated descendant handle. A Windows job
  assigned after process start leaves an uncovered startup window; even a job
  assigned before resume does not automatically include `Win32_Process.Create`
  processes. The protocol requires unknown descendant disposition to block.
  See the concrete conflict and proposed decision in the latest VALIDATION entry.
  No protocol or enforcement-boundary change has been approved.
- **R2 partial fix:** finalization publication now uses the shared job/lease and
  coordinated-binding fence inside the same transaction. Five stale reservation,
  generation, owner and attempt cancellation cases went RED then GREEN. Broader
  publication and finalization-terminal crash evidence is still required.
- **R3 partial fix:** terminal checkpoint identity/digest are bound at quiescence
  and checked before serial advancement and release. Three post-quiescence loss,
  alteration and invalid-data cases went RED then GREEN. Pre-quiescence loss,
  missing/incomplete evidence, serial advancement, terminal publication cuts,
  and preservation across all fault cases need further verification. Review the
  current implementation and its file-update race assumptions before claiming it
  satisfies the complete requirement.
- **R4 partial fix:** routine updates use the existing claim while holding the
  host gate and retaining local fencing, without creating witness transitions.
  The repeated-update regression was RED then GREEN. Further host/local stale
  fencing and binding coverage and the general-contract/heartbeat-exception
  interpretation need independent review.
- **R5 partial evidence:** six operation-specific crash cuts pass for claim,
  finish_job and collector cleanup. Eight wrapper cases pass for changed OFFER
  attempt, nonce, generation and identity. Two admitted tombstone refusal cases
  pass. The prepared-input sentinel checks thread environment before decoding
  without numerical imports. Marker work now performs direct host/local SQLite
  and witness reads; a focused run reported 6 passed, 1 failed (the known R1
  supervisor case), 12 deselected. Review this observer for concurrent legitimate
  checkpoint writes and add robust independent temporal evidence. True integrated
  replay and finalization-terminal crash cuts remain open. See DAY21_P2_REVIEW.md
  for the complete required matrix.

An earlier frozen sequential suite run, before the most recent test changes,
reported 87 passed; then 73 passed and 2 failed (R1); then 56 passed; then 102
passed, with no reported skips. A later sequential run was interrupted at the
user's request during its first suite; it has no final suite result. The parent
command session ended after Ctrl+C, but independent verification of cleanup of
any in-flight test-owned child from that interrupted run is not established.
Do not reuse its temporary authorities or infer successful cleanup from missing
PIDs. The latest VALIDATION entry records prior commands and observations; the
hashes below supersede its earlier partial fingerprint.

`graphify update .` completed after the most recent code/test changes: 2,311
nodes and 8,026 edges. Community labels and document semantics remain stale.
`git diff --check` passed with existing LF/CRLF warnings.

Current SHA-256 (not an acceptance fingerprint):

| Path | SHA-256 |
|---|---|
| apps/api/database/repository.py | 181436F01119E3E786632A1478EC7A03492B0FF949B71C7F30D2AB6FD33C3AE7 |
| apps/api/workers/admission_context.py | 778705946C12D5DF620186F8E575307647B3490ACF6D92CC76A58FAB5E718E9A |
| tests/integration/test_admission_local_fencing.py | 9B25F660EC9EDC60CB4543997D46355B7305E8D0DC8BBB79A39900399629C95C |
| tests/integration/test_admission_launchers.py | 3AB8B5A777920AEDB250172F26F32147B801F6D325612BCC783DB9B5D10C7E71 |
| tests/integration/test_admission_crash_ordering.py | 6FD2B961EDFAD2CC4B14D74E0A14AFA6CFE943E7215F48902672A78195C15FD2 |
| tests/admission_support.py | EDAB1AAA3E58AC8EB0C195CC4353EDCB625FF96532928B4D6DA7FB724B5F5231 |

## Copy-ready continuation prompt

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
