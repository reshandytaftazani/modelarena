# P2.0 implementation freeze — 2026-11-02

The user's current approval authorizes P2.0–P2.4 and isolated non-training tests,
superseding proposal-era permission statements. Protocol v1 semantics are unchanged.
Production qualification, migration and recovery remain excluded.

Host fixture layout v2 retains the v1 canonical JSON tables, witness algorithm,
disk projection and typed permit. `children` uses `(reservation TEXT, ordinal
INTEGER)` as its primary key, with canonical `data TEXT NOT NULL`, all STRICT.
Historical terminal children survive IDLE and subsequent reservations. Manifest
`format=2` pins this layout; v1 remains supported only by the P1 primitives.
Canonical child records add `mode=self|process` and the exact parent identity.
Self records have no issued/consumed permit sequence; no child permit is fabricated.
Homes add `database` and `directory_identity` to the v1 record. Fixture creation
pins fresh v8 metadata and its directory; ordinary reservation cannot enroll.

Fresh local v8 retains the v7 tables and adds STRICT tables:
`admission_installation(singleton INTEGER PRIMARY KEY CHECK(singleton=1),
installation TEXT NOT NULL, home TEXT NOT NULL)`,
`admission_operations(id TEXT PRIMARY KEY, reservation TEXT NOT NULL,
generation INTEGER NOT NULL, kind TEXT NOT NULL, receipt TEXT NOT NULL)`,
`admission_jobs(job TEXT PRIMARY KEY REFERENCES jobs(job_id), reservation TEXT
NOT NULL, generation INTEGER NOT NULL, attempt TEXT NOT NULL, operation TEXT
NOT NULL REFERENCES admission_operations(id))`, and
`admission_children(reservation TEXT NOT NULL, ordinal INTEGER NOT NULL,
identity TEXT NOT NULL, attempt TEXT NOT NULL, terminal INTEGER NOT NULL
CHECK(terminal IN (0,1)), checkpoint TEXT, checkpoint_sha256 TEXT,
PRIMARY KEY(reservation,ordinal))`. Collector child rows bind the flushed
checkpoint path and SHA-256; application rows retain NULL checkpoint fields.
No global schema-version bump or existing-store upgrade is permitted. Explicit
fixture construction creates a new database with exclusive creation; coordinated
open is existing-only and rejects v7, unknown layout and replaced identities.

`ExecutionContext` owns one reservation and the host/local bridge. It validates
the registered home and binds every coordinated execution mutation to a host
operation. The host mutex encloses host intent commit, short local transaction
and host confirmation; no host SQL transaction spans a local commit. Tracking,
spawn, handshake waits, joins and numerical bodies run outside the mutex.
Local transactions use at most 500 ms busy timeout and zero retries.

Self execution and serial children retain the same reservation. Exact process
identities, local receipts and durable checkpoint contents precede GO. Child
entrypoints require a private typed channel; an Event or stdin phrase cannot
authorize Windows execution. Normal release requires verified owned-handle exit,
joined known helpers, terminal local publication, witnessed QUIESCENT, witnessed
RELEASING, matching local cleanup receipt, then witnessed IDLE. Unknown descendants
or cleanup retain ownership. No recovery/force path is added.

The four P2 suites exercise bounded marker delegates at numerical/transport seams;
P1 suites remain regressions. Real ML/tracking, Global/cross-session, boot,
filesystem deployment and power-loss qualification remain separate evidence.
