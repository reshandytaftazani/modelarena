"""P2 host/local composition. No production enrollment, recovery or ML imports.

Only explicit fresh fixture composition currently supplies a qualified context.
Crashes leave witnessed intents; this module has no takeover or repair operation.
"""
from __future__ import annotations

from contextlib import contextmanager, closing
from dataclasses import asdict, dataclass
import json
import hashlib
from multiprocessing.connection import Connection
import os
from pathlib import Path
import secrets
import sqlite3
import threading
from typing import Callable

from .admission import (Admission, Blocked, Phase, TestAuthority, _idle,
                        _load, canonical, digest, authorize_child, wait_for_permit)
from .admission_windows import ProcessJob, WindowsAdmissionError, pinned_paths, process_identity


def metadata_receipt(db):
    """Canonical evidence from durable local rows; shared with the permit verifier."""
    return digest({table: [tuple(row) for row in db.execute(sql)] for table, sql in (
        ("lease", "SELECT * FROM worker_lease"),
        ("jobs", "SELECT job_id,state,owner_token,owner_generation,attempt_id FROM jobs ORDER BY job_id"),
        ("processes", "SELECT * FROM worker_processes ORDER BY attempt_id"),
        ("collector", "SELECT * FROM collector_admission"),
        ("children", "SELECT * FROM admission_children ORDER BY reservation,ordinal"))})


@dataclass
class ChildChannel:
    """Private multiprocessing handle transfer, never constructed from argv/env."""
    connection: Connection
    attempt: str
    used: bool = False
    purpose: str = "application"


def child_permit(channel: ChildChannel | None, attempt: str, *, purpose: str = "application"):
    if (type(channel) is not ChildChannel or channel.used or channel.attempt != attempt
            or channel.purpose != purpose):
        raise Blocked("PRIVATE_CHANNEL_REQUIRED")
    channel.used = True
    permit = wait_for_permit(channel.connection)
    if permit.attempt != attempt:
        raise Blocked("PERMIT_BINDING")
    return permit


def production_preflight() -> None:
    """Refuse before settings, directories, repository initialization or ML."""
    Admission.for_production().inspect_authority()


class ChildMetadata:
    """Existing-only read view; the parent services the one holdout-consume mutation.

    This preserves the parent's host/local fencing without giving its owner
    token to a child or allowing the child to acquire another execution slot.
    """
    def __init__(self, path: Path, permit, channel, expected_identity=None):
        self.path, self.permit, self.channel = Path(path), permit, channel
        self.expected_identity = expected_identity

    @contextmanager
    def _connection(self):
        with pinned_paths((self.path,)) as ids, closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=0.5)) as db:
            if asdict(ids[str(self.path)]) != self.expected_identity:
                raise Blocked("LOCAL_FILE_ID_UNKNOWN")
            db.row_factory = sqlite3.Row
            if db.execute("PRAGMA user_version").fetchone()[0] != 8:
                raise Blocked("LOCAL_SCHEMA_REQUIRED")
            binding = db.execute("SELECT reservation,generation,attempt FROM admission_jobs WHERE attempt=?",
                                 (self.permit.attempt,)).fetchone()
            if binding is None or tuple(binding) != (self.permit.reservation, self.permit.generation, self.permit.attempt):
                raise Blocked("LOCAL_BINDING_STALE")
            yield db

    def consume_holdout_authorization(self, capability):
        if capability.attempt_id != self.permit.attempt:
            raise Blocked("LOCAL_BINDING_STALE")
        self.channel.send(("consume_holdout", capability))
        if not self.channel.poll(10):
            raise Blocked("PARENT_UNAVAILABLE")
        reply = self.channel.recv()
        if not isinstance(reply, tuple) or len(reply) != 2 or reply[0] != "holdout_authorized" or type(reply[1]) is not dict:
            raise Blocked("LOCAL_BINDING_STALE")
        return reply[1]


def fresh_metadata(path: Path):
    """Explicit exclusive fresh fixture creation, never an existing-store upgrade."""
    from apps.api.database.repository import JobRepository
    from apps.api.database.schema import COORDINATED_SQL
    from .admission import _test_root
    path = _test_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    repository = JobRepository(path, busy_timeout_ms=500, begin_retries=0)
    with repository._connection() as db:
        db.executescript(COORDINATED_SQL)
        db.execute("PRAGMA user_version=8")
    return path


def fresh_fixture(root: Path, homes: int = 2) -> TestAuthority:
    """Create only new temporary homes; no real/default settings are consulted."""
    from .admission import _test_root
    root = _test_root(root)
    root.mkdir()
    records = []
    for ordinal in range(homes):
        home = root / f"home-{ordinal}"
        path = fresh_metadata(home / "metadata.sqlite3")
        with pinned_paths((home, path)) as ids:
            records.append(dict(id=f"home-{ordinal}", path=str(home), database=str(path),
                directory_identity=asdict(ids[str(home)]), identity=asdict(ids[str(path)]),
                schema=8, protocol=1, status="ready", generation=0, evidence=digest("FRESH_FIXTURE")))
    authority = TestAuthority.create(root / "authority", schema_version=2, homes=records)
    manifest = json.loads((authority.root / "authority.json").read_bytes())
    for record in records:
        with closing(sqlite3.connect(record["database"])) as db:
            db.execute("INSERT INTO admission_installation VALUES(1,?,?)", (manifest["installation"], record["id"]))
            db.commit()
    return authority


class ExecutionContext:
    """One owner with short witnessed local operations and retained child handles."""
    def __init__(self, gate: Admission, home: str):
        self.gate, self.home = gate, home
        self.owner = None
        self._op = None
        self._thread = threading.get_ident()
        self.helpers = []
        self.children = []
        self.jobs = {}  # ordinal -> accounting job and held existing descendants
        self._self_active = False
        self._fault: Callable[[str], None] = lambda _: None
        with gate._locked(readonly=True) as (_, state, _, _):
            if state["authority"]["schema"] != 2:
                raise Blocked("CONTEXT_SCHEMA_REQUIRED")
            records = [h for h in state["homes"] if h["id"] == home]
            if len(records) != 1:
                raise Blocked("HOME_UNKNOWN")
            self.record = records[0]
            self.installation = state["authority"]["installation"]
        self.repository = self._open_metadata()

    @contextmanager
    def _paths(self):
        home, database = Path(self.record["path"]), Path(self.record["database"])
        if hasattr(self, "repository") and self.repository.path != database:
            raise Blocked("LOCAL_REPOSITORY_MISMATCH")
        with pinned_paths((home, database)) as ids:
            if (asdict(ids[str(home)]) != self.record["directory_identity"]
                    or asdict(ids[str(database)]) != self.record["identity"]):
                raise Blocked("HOME_ID_CHANGED")
            yield database

    def _open_metadata(self):
        from apps.api.database.repository import JobRepository
        from apps.api.database.schema import (COORDINATED_SQL, SCHEMA_SQL, COLLECTOR_ADMISSION_SQL,
                                              REPORT_REFERENCES_SQL)
        with self._paths() as path:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                if db.execute("PRAGMA user_version").fetchone()[0] != 8:
                    raise Blocked("LOCAL_SCHEMA_REQUIRED")
                # Compare the exact additional DDL with an independent in-memory layout.
                with closing(sqlite3.connect(":memory:")) as expected:
                    expected.executescript(SCHEMA_SQL + COLLECTOR_ADMISSION_SQL + COORDINATED_SQL)
                    for name, kind in (("inventory_json", "TEXT"), ("cleanup_owner", "TEXT"),
                                       ("cleanup_pid", "INTEGER"), ("cleanup_created", "REAL")):
                        expected.execute(f"ALTER TABLE deletion_intents ADD COLUMN {name} {kind}")
                    expected.execute(REPORT_REFERENCES_SQL)
                    expected.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_cleanup_owner ON deletion_intents((1)) WHERE cleanup_owner IS NOT NULL")
                    query = "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name"
                    if db.execute(query).fetchall() != expected.execute(query).fetchall():
                        raise Blocked("LOCAL_SCHEMA_REQUIRED")
                if db.execute("SELECT * FROM admission_installation").fetchall() != [(1, self.installation, self.home)]:
                    raise Blocked("LOCAL_INSTALLATION_UNKNOWN")
                if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise Blocked("LOCAL_CONSTRAINTS")
            repository = JobRepository.__new__(JobRepository)
            repository.path, repository.coordinated = path, True
            repository.busy_timeout_ms, repository.begin_retries = 500, 0
            repository.execution_context = self
            return repository

    def acquire(self, role: str):
        if self.owner is not None or threading.get_ident() != self._thread:
            raise Blocked("CONTEXT_ALREADY_USED")
        authority = self.gate.authority
        if authority is None:
            raise Blocked("PRODUCTION_UNQUALIFIED")
        with self._paths():
            self.owner = self.gate.reserve(role, process_identity(), authority.boot, authority.interval, self.home)
        self.role = role
        self._fault("reserved")
        return self

    def require(self, *phases: Phase):
        if self.owner is None or threading.get_ident() != self._thread:
            raise Blocked("ADMISSION_REQUIRED")
        with self.gate._locked(readonly=True) as (_, state, _, _):
            slot = self.gate._owned(state, self.owner)
            if phases and Phase(slot["phase"]) not in phases:
                raise Blocked("CONTEXT_PHASE")
        return self

    def _pending(self, state):
        return any(o["target"] == self.owner.reservation and o["status"] == "intent" for o in state["operations"])

    def _receipt(self, db):
        # Metadata only; no data rows, holdout capability or numerical dependencies.
        return metadata_receipt(db)

    def stamp_transaction(self, db):
        if self._op is None:
            return  # Passive enqueue/configuration remains independent of execution.
        operation, kind = self._op
        if kind == "routine":
            return  # Routine updates reuse the claim; they do not create a host receipt.
        receipt = self._receipt(db)
        db.execute("INSERT INTO admission_operations VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET receipt=excluded.receipt",
                   (operation, self.owner.reservation, self.owner.generation, kind, receipt))
        if kind == "claim_next":
            for row in db.execute("SELECT job_id,attempt_id FROM jobs WHERE state='running' AND owner_token IS NOT NULL"):
                db.execute("INSERT INTO admission_jobs VALUES(?,?,?,?,?)", (row[0], self.owner.reservation,
                           self.owner.generation, row[1], operation))

    def check_job(self, db, job):
        if self._op is None:
            raise Blocked("LOCAL_OPERATION_REQUIRED")
        row = db.execute("SELECT reservation,generation,attempt,operation FROM admission_jobs WHERE job=?", (job,)).fetchone()
        current = db.execute("SELECT attempt_id FROM jobs WHERE job_id=?", (job,)).fetchone()
        if (row is None or current is None or tuple(row)[:3] != (self.owner.reservation, self.owner.generation, current[0])
                or (self._op[1] == "routine" and row[3] != self._op[0])):
            raise Blocked("LOCAL_BINDING_STALE")

    def routine_call(self, kind: str, callback: Callable):
        """Fence local progress under the existing claim without witness growth."""
        if self._op is not None or self.owner is None or threading.get_ident() != self._thread:
            raise Blocked("LOCAL_OPERATION_REQUIRED")
        with self.gate._locked(readonly=True) as (_, state, _, _), self._paths():
            slot = self.gate._owned(state, self.owner)
            if slot["phase"] not in ("LOCAL_READY", "SPAWN_INTENT", "CHILD_WAIT", "PERMIT_ARMED", "RUNNING") or self._pending(state):
                raise Blocked("LOCAL_OPERATION_UNCERTAIN")
            with self.repository._connection() as db:
                row = db.execute("SELECT operation FROM admission_jobs WHERE job=? AND reservation=? AND generation=?",
                                 (slot["local"]["job"], self.owner.reservation, self.owner.generation)).fetchone()
            if row is None or not any(op["id"] == row[0] and op["kind"] == "claim_next" and
                                      op["status"] == "finished" and op["target"] == self.owner.reservation and
                                      op["generation"] == self.owner.generation for op in state["operations"]):
                raise Blocked("LOCAL_BINDING_STALE")
            self._op = row[0], "routine"
            try:
                return callback()
            finally:
                self._op = None

    def local_call(self, kind: str, callback: Callable):
        if self._op is not None:
            raise Blocked("LOCAL_REENTRANCY")
        if self.owner is None or threading.get_ident() != self._thread:
            raise Blocked("ADMISSION_REQUIRED")
        with self.gate._locked() as (host, state, head, manifest), self._paths():
            slot = self.gate._owned(state, self.owner)
            if slot["phase"] in ("IDLE", "BLOCKED") or self._pending(state):
                raise Blocked("LOCAL_OPERATION_UNCERTAIN")
            operation = secrets.token_hex(32)
            record = dict(id=operation, kind=kind, owner_hash=slot["owner_hash"], target=self.owner.reservation,
                generation=self.owner.generation, intent_seq=state["authority"]["seq"] + 1,
                before=slot["phase"], after=slot["phase"], local_before=None, local_after=None,
                status="intent", evidence=digest(kind))
            state["operations"].append(record)
            self.gate._commit(host, state, head, manifest, "LOCAL_INTENT", cleanup=slot["phase"] == "RELEASING")
            self._fault("local_intent")
            self._fault("local_intent_" + kind)
            self._op = operation, kind
            try:
                result = callback()
                self._fault("local_commit")
                self._fault("local_commit_" + kind)
                with self.repository._connection() as local:
                    receipt = local.execute("SELECT * FROM admission_operations WHERE id=?", (operation,)).fetchone()
                    if receipt is None or tuple(receipt)[1:4] != (self.owner.reservation, self.owner.generation, kind):
                        raise Blocked("LOCAL_RECEIPT_MISSING")
                    if receipt[4] != self._receipt(local):
                        raise Blocked("LOCAL_RECEIPT_CHANGED")
                record.update(status="finished", local_after=receipt[4], evidence=receipt[4])
                if kind == "claim_next" and result is not None:
                    slot.update(phase="LOCAL_READY", local=dict(job=result.job_id, attempt=result.attempt_id,
                        generation=result.owner_generation, evidence=receipt[4]))
                if kind == "self_claim":
                    slot.update(phase="LOCAL_READY", local=dict(job="collector", attempt=self.owner.reservation,
                        generation=self.repository.lease_generation(), evidence=receipt[4]))
                self.gate._commit(host, state, _load(host)[2], manifest, "LOCAL_CONFIRMED", cleanup=slot["phase"] == "RELEASING")
                self._fault("local_confirmed")
                self._fault("local_confirmed_" + kind)
                return result
            finally:
                self._op = None

    def _local_transaction(self, callback):
        with self.repository._transaction() as db:
            return callback(db)

    def external_call(self, kind, callback):
        """Retain a durable intent across tracking I/O with transition locks dropped."""
        self.require()
        with self.gate._locked() as (db, state, head, manifest), self._paths():
            slot = self.gate._owned(state, self.owner)
            if self._pending(state) or slot["phase"] in ("IDLE", "BLOCKED", "RELEASING"):
                raise Blocked("LOCAL_OPERATION_UNCERTAIN")
            operation = secrets.token_hex(32)
            record = dict(id=operation, kind=kind, owner_hash=slot["owner_hash"], target=self.owner.reservation,
                generation=self.owner.generation, intent_seq=state["authority"]["seq"] + 1,
                before=slot["phase"], after=slot["phase"], local_before=None, local_after=None,
                status="intent", evidence=digest(kind))
            state["operations"].append(record)
            self.gate._commit(db, state, head, manifest, "EXTERNAL_INTENT")
        self._fault("external_intent_" + kind)
        self._op = operation, kind
        try:
            with self._paths():
                result = callback()
                self._local_transaction(lambda db: None)
            self._fault("external_local_commit")
            self._fault("external_local_commit_" + kind)
            with self.gate._locked() as (db, state, head, manifest), self._paths():
                self.gate._owned(state, self.owner)
                with self.repository._connection() as local:
                    receipt = local.execute("SELECT receipt FROM admission_operations WHERE id=? AND reservation=? AND generation=?",
                        (operation, self.owner.reservation, self.owner.generation)).fetchone()
                    if receipt is None or receipt[0] != self._receipt(local):
                        raise Blocked("LOCAL_RECEIPT_CHANGED")
                record = next(o for o in state["operations"] if o["id"] == operation)
                record.update(status="finished", local_after=receipt[0], evidence=receipt[0])
                self.gate._commit(db, state, head, manifest, "EXTERNAL_CONFIRMED")
            self._fault("external_confirmed_" + kind)
            return result
        finally:
            self._op = None

    def prepare_self(self):
        self.require(Phase.RESERVED)
        import psutil
        self.lock = self.repository.path.parent / "benchmarks" / f"{self.role}.lock"
        self.lock.parent.mkdir(exist_ok=True)
        self.collector_created = psutil.Process().create_time()
        self.repository.reserve_collector(self.lock, self.owner.reservation, os.getpid(), self.collector_created)
        self.local_call("self_claim", lambda: self._local_transaction(lambda db: None))

    def _change(self, kind, mutate, *, cleanup=False):
        with self.gate._locked() as (db, state, head, manifest), self._paths():
            slot = self.gate._owned(state, self.owner)
            if self._pending(state):
                raise Blocked("LOCAL_OPERATION_UNCERTAIN")
            mutate(state, slot)
            result = self.gate._commit(db, state, head, manifest, kind, cleanup=cleanup)
        self._fault(kind.lower())
        return result

    def run_self(self, body: Callable):
        self.require(Phase.LOCAL_READY)
        def begin(state, slot):
            if slot["phase"] != "LOCAL_READY":
                raise Blocked("CONTEXT_PHASE")
            slot["ordinal"] += 1
            state["children"].append(dict(reservation=self.owner.reservation, ordinal=slot["ordinal"],
                identity=asdict(self.owner.identity), boot=slot["boot"], attempt=slot["local"]["attempt"],
                nonce_hash=digest("SELF_EXECUTION"), phase="consumed", issued_seq=None,
                consumed_seq=None, exit_evidence=None, mode="self", parent=asdict(self.owner.identity)))
            slot["phase"] = "RUNNING"
        self._change("SELF_RUNNING", begin)
        self._self_active = True
        try:
            result = body()
        except BaseException:
            # The body must explicitly establish helper shutdown before failed release.
            raise
        finally:
            self._self_active = False
        self.quiesce()
        return result

    def spawn_intent(self):
        self.require(Phase.LOCAL_READY)
        def mutate(state, slot):
            if slot["phase"] != "LOCAL_READY" or any(c["phase"] != "exited" for c in state["children"]):
                raise Blocked("WORK_MAY_EXIST")
            slot.update(phase="SPAWN_INTENT", ordinal=slot["ordinal"] + 1)
        return self._change("SPAWN_INTENT", mutate)

    def register_local_child(self, process, attempt, checkpoint: Callable | None = None):
        identity = process_identity(process.pid, held_handle=process.sentinel)
        snapshot = self.gate.inspect_authority()
        with self.gate._locked(readonly=True) as (_, state, _, _):
            slot = self.gate._owned(state, self.owner)
            ordinal = slot["ordinal"]
            if slot["phase"] != "SPAWN_INTENT" or slot["local"]["attempt"] != attempt:
                raise Blocked("CHILD_BINDING")
        # The accounting adapter also verifies/assigns existing child branches
        # before GO; assigning the launched root alone is insufficient.
        if ordinal not in self.jobs:
            try:
                job = ProcessJob()
                try:
                    job.assign(process.sentinel)
                    if not job.contains(process.sentinel):
                        raise WindowsAdmissionError("JOB_MEMBERSHIP")
                except BaseException:
                    job.close()
                    raise
            except WindowsAdmissionError:
                raise Blocked("DESCENDANT_CONTAINMENT_UNVERIFIED") from None
            self.jobs[ordinal] = job
        def write(db):
            proof = None
            if checkpoint is not None:
                proof = checkpoint(identity, ordinal)
                if type(proof) is not tuple or len(proof) != 2:
                    raise Blocked("CHECKPOINT_PROOF_REQUIRED")
            db.execute("INSERT INTO admission_children VALUES(?,?,?,?,0,?,?)", (self.owner.reservation, ordinal,
                       canonical(asdict(identity)).decode(), attempt, *(proof or (None, None))))
        self.local_call("child_identity", lambda: self._local_transaction(write))
        if not any(p is process for p, _, _ in self.children):
            self.children.append((process, identity, ordinal))
        self._fault("registered")
        return identity

    def observe_spawn(self, process):
        """Retain the native handle even if local registration subsequently fails."""
        identity = process_identity(process.pid, held_handle=process.sentinel)
        with self.gate._locked(readonly=True) as (_, state, _, _):
            slot = self.gate._owned(state, self.owner)
            if slot["phase"] != "SPAWN_INTENT":
                raise Blocked("CHILD_BINDING")
            self.children.append((process, identity, slot["ordinal"]))
        self._fault("spawned")

    def authorize(self, process, channel, attempt, checkpoint=None):
        identity = self.register_local_child(process, attempt, checkpoint)
        with self.repository._connection() as db:
            evidence = self._receipt(db)
        permit = authorize_child(self.gate, self.owner, channel, identity,
                                 self.gate.inspect_authority().seq, evidence)
        self._fault("go")
        return permit

    def _terminal_checkpoint(self, *, bind=False):
        if getattr(self, "role", None) != "full" or not self.children:
            return
        process, identity, ordinal = self.children[-1]
        with self.repository._connection() as db:
            row = db.execute("SELECT attempt,checkpoint,checkpoint_sha256 FROM admission_children WHERE reservation=? AND ordinal=?",
                             (self.owner.reservation, ordinal)).fetchone()
        if row is None or row[0] != self.owner.reservation or not row[1]:
            raise Blocked("TERMINAL_CHECKPOINT_UNVERIFIED")
        try:
            path = Path(row[1])
            if path.parent != self.lock.parent:
                raise Blocked("TERMINAL_CHECKPOINT_UNVERIFIED")
            with pinned_paths((path,)):
                raw = path.read_bytes()
                active = json.loads(raw)["active_trial"]
            expected = dict(host_reservation=self.owner.reservation, host_generation=self.owner.generation,
                            child_ordinal=ordinal, child_exact_identity=asdict(identity))
            if (canonical({key: active[key] for key in expected}) != canonical(expected) or
                    active["status"] not in ("completed", "failed", "cancelled", "crashed") or
                    type(active["complete"]) is not bool or
                    active["complete"] != (active["status"] == "completed")):
                raise Blocked("TERMINAL_CHECKPOINT_UNVERIFIED")
            checksum = hashlib.sha256(raw).hexdigest()
            if bind:
                self.local_call("terminal_checkpoint", lambda: self._local_transaction(lambda db: db.execute(
                    "UPDATE admission_children SET checkpoint_sha256=? WHERE reservation=? AND ordinal=? AND attempt=?",
                    (checksum, self.owner.reservation, ordinal, row[0]))))
            elif row[2] != checksum:
                raise Blocked("TERMINAL_CHECKPOINT_UNVERIFIED")
        except (OSError, ValueError, TypeError, KeyError, WindowsAdmissionError):
            raise Blocked("TERMINAL_CHECKPOINT_UNVERIFIED") from None

    def quiesce(self):
        self.require(Phase.RUNNING)
        if self._self_active or any(helper.is_alive() for helper in self.helpers):
            raise Blocked("HELPERS_UNVERIFIED")
        for process, identity, _ in self.children:
            process.join(2)
            if process.is_alive() or process.exitcode is None:
                raise Blocked("CHILD_EXIT_UNVERIFIED")
            if process_identity(process.pid, held_handle=process.sentinel) != identity:
                raise Blocked("CHILD_ID_CHANGED")
        # R1: a direct-child exit does not prove its descendants exited. Missing or
        # unreadable job accounting is never treated as zero.
        for process, _, ordinal in self.children:
            job = self.jobs.get(ordinal)
            if job is None:
                raise Blocked("DESCENDANTS_UNVERIFIED")
            try:
                if not job.contains(process.sentinel):
                    raise Blocked("DESCENDANTS_UNVERIFIED")
                if not job.existing_children_exited():
                    raise Blocked("DESCENDANTS_ALIVE")
                alive = job.active_processes()
            except WindowsAdmissionError:
                raise Blocked("DESCENDANTS_UNVERIFIED") from None
            if alive != 0:
                raise Blocked("DESCENDANTS_ALIVE")
        self._terminal_checkpoint(bind=True)
        # Binding is a local durable operation. Loss/alteration after its commit
        # must still refuse quiescence, rather than merely stop the next trial.
        self._terminal_checkpoint()
        with self.repository._connection() as db:
            if db.execute("SELECT 1 FROM jobs WHERE state='running'").fetchone():
                raise Blocked("LOCAL_TERMINAL_REQUIRED")
            terminal_receipt = self._receipt(db)
        self.local_call("terminal_children", lambda: self._local_transaction(lambda db: db.execute(
            "UPDATE admission_children SET terminal=1 WHERE reservation=?", (self.owner.reservation,))))
        def terminal(state, slot):
            if slot["phase"] != "RUNNING":
                raise Blocked("CONTEXT_PHASE")
            for child in state["children"]:
                if child["reservation"] == self.owner.reservation:
                    held = next((p for p, _, ordinal in self.children if ordinal == child["ordinal"]), None)
                    child.update(phase="exited", exit_evidence=digest(dict(identity=child["identity"],
                        ordinal=child["ordinal"], exit_code=None if held is None else held.exitcode,
                        returned=True, helpers_joined=len(self.helpers), local_terminal=terminal_receipt)))
            slot["phase"] = "QUIESCENT"
        self._change("QUIESCENT", terminal, cleanup=True)

    def next_trial(self):
        self.require(Phase.QUIESCENT)
        self._terminal_checkpoint()
        def advance(state, slot):
            if slot["phase"] != "QUIESCENT" or any(c["phase"] != "exited" for c in state["children"]):
                raise Blocked("WORK_MAY_EXIST")
            slot["phase"] = "LOCAL_READY"
        self._change("NEXT_TRIAL", advance)

    def release(self):
        self.require(Phase.RESERVED, Phase.LOCAL_READY, Phase.QUIESCENT)
        self._terminal_checkpoint()
        if self.gate.inspect_authority().phase is Phase.RESERVED:
            with self.gate._locked(readonly=True) as (_, state, _, _):
                if self._pending(state):
                    raise Blocked("LOCAL_OPERATION_UNCERTAIN")
            return self.gate.release_no_work(self.owner)
        def releasing(state, slot):
            if (slot["phase"] not in ("QUIESCENT", "LOCAL_READY")
                    or (slot["phase"] == "LOCAL_READY" and slot["ordinal"] != 0)
                    or any(c["phase"] != "exited" for c in state["children"])):
                raise Blocked("WORK_MAY_EXIST")
            slot["phase"] = "RELEASING"
        self._change("RELEASE_INTENT", releasing, cleanup=True)
        if hasattr(self, "lock"):
            self.repository.release_collector(self.lock, self.owner.reservation, os.getpid(), self.collector_created)
        def cleanup(db):
            if db.execute("SELECT 1 FROM worker_lease WHERE owner_token IS NOT NULL OR active_job_id IS NOT NULL").fetchone():
                raise Blocked("LOCAL_CLEANUP_UNVERIFIED")
            if db.execute("SELECT 1 FROM collector_admission").fetchone():
                raise Blocked("LOCAL_CLEANUP_UNVERIFIED")
        self.local_call("release_cleanup", lambda: self._local_transaction(cleanup))
        def idle(state, slot):
            if slot["phase"] != "RELEASING":
                raise Blocked("CONTEXT_PHASE")
            state["authority"]["generation"] += 1
            state["slot"] = _idle(state["authority"]["generation"])
        result = self._change("RELEASED", idle, cleanup=True)
        for job in self.jobs.values():
            job.close()
        return result


def require_context(context: ExecutionContext | None, *phases, role: str | None = None):
    if type(context) is not ExecutionContext:
        raise Blocked("ADMISSION_REQUIRED")
    if role is not None and getattr(context, "role", None) != role:
        raise Blocked("CONTEXT_ROLE")
    return context.require(*phases)
