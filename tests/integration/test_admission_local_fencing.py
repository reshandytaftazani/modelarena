"""Real SQLite fencing/contention, with no holdout or ML execution."""
from dataclasses import replace
import itertools
import json
import multiprocessing as mp
from pathlib import Path
import sqlite3
import time

import pytest

from apps.api.database.repository import WorkerIdentity, ConflictError, StorageBusyError
from apps.api.workers.admission import Admission, Blocked, Phase, TestAuthority
from apps.api.workers.admission_context import ExecutionContext, fresh_fixture
from tests.admission_support import (Marker, context, drive, finish, no_ml, seed_job,
    seed_finalization, setup_role, state, tracking_noop, input_noop, cancel_after_start)

ROLES = ("cv", "finalization", "full", "initial", "seeds")


def contender(root, home, role, marker, channel):
    authority = TestAuthority.open(Path(root))
    ctx = setup_role(authority, home, role)
    channel.send("READY")
    assert channel.poll(10) and channel.recv() == "START"
    try:
        ctx.acquire("supervisor" if role in ("cv", "finalization") else role)
    except Blocked:
        channel.send("BLOCKED")
        return
    channel.send("OWNER")
    assert channel.poll(10) and channel.recv() == "RUN"
    drive(ctx, role, Marker(marker, root))
    no_ml()
    channel.send("DONE")


@pytest.mark.parametrize("first,second", list(itertools.permutations(ROLES, 2)))
@pytest.mark.parametrize("second_home", ["home-0", "home-1"])
def test_ordered_all_roles_and_homes(tmp_path, first, second, second_home):
    authority = fresh_fixture(tmp_path / "fixture")
    # Each role needs its own queued fixture when a home is reused serially.
    owner = setup_role(authority, "home-0", first)
    # The challenger only reserves; seed conflicts are avoided for shared homes.
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    process = spawn.Process(target=contender, args=(str(authority.root), second_home, second,
                                                   str(tmp_path / "challenger"), child))
    process.start()
    child.close()
    try:
        assert parent.poll(5) and parent.recv() == "READY"
        owner.acquire("supervisor" if first in ("cv", "finalization") else first)
        parent.send("START")
        assert parent.poll(6) and parent.recv() == "BLOCKED"
        drive(owner, first, Marker(str(tmp_path / "owner"), str(authority.root)))
        assert owner.gate.inspect_authority().phase is Phase.IDLE
        assert not (tmp_path / "challenger").exists()
        assert len((tmp_path / "owner").read_text().splitlines()) == 2
    finally:
        parent.close()
        finish(process)
    assert process.exitcode == 0
    later = ExecutionContext(Admission.for_test(authority), second_home).acquire("initial")
    drive(later, "initial", Marker(str(tmp_path / "later"), str(authority.root)))
    assert len((tmp_path / "later").read_text().splitlines()) == 2
    no_ml()


@pytest.mark.parametrize("first,second", list(itertools.combinations(ROLES, 2)))
@pytest.mark.parametrize("second_home", ["home-0", "home-1"])
def test_synchronized_race_one_observable_owner(tmp_path, first, second, second_home):
    authority = fresh_fixture(tmp_path / "fixture")
    owner = setup_role(authority, "home-0", first)
    # Shared-home same metadata cannot hold two different fixture finalization
    # jobs at once; admission is still contested before any local claim.
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    marker = tmp_path / "events"
    process = spawn.Process(target=contender, args=(str(authority.root), second_home, second, str(marker), child))
    process.start()
    child.close()
    won = False
    try:
        assert parent.poll(5) and parent.recv() == "READY"
        parent.send("START")
        try:
            owner.acquire("supervisor" if first in ("cv", "finalization") else first)
            won = True
        except Blocked:
            pass
        assert parent.poll(6)
        other = parent.recv()
        assert other == ("BLOCKED" if won else "OWNER")
        if won:
            drive(owner, first, Marker(str(marker), str(authority.root)))
        else:
            parent.send("RUN")
            assert parent.poll(10) and parent.recv() == "DONE"
        assert Admission.for_test(authority).inspect_authority().phase is Phase.IDLE
        events = [json.loads(line) for line in marker.read_text().splitlines()]
        assert [e[0] for e in events] == ["ENTER", "EXIT"]
        assert events[0][1] == events[1][1] and events[0][2] < events[1][2]
    finally:
        parent.close()
        finish(process)
    assert process.exitcode == 0


def test_local_lock_after_host_intent_retains_blocker(tmp_path):
    ctx = context(tmp_path, "supervisor")
    seed_job(ctx.repository)
    with sqlite3.connect(ctx.repository.path, timeout=0.1) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        with pytest.raises(StorageBusyError):
            ctx.repository.claim_next(WorkerIdentity("worker", 1))
        assert time.monotonic() - started < 2
    assert any(o["status"] == "intent" for o in state(ctx.gate)["operations"])
    with pytest.raises(Blocked):
        ctx.release()
    with pytest.raises(Blocked):
        ExecutionContext(ctx.gate, "home-1").acquire("seeds")


@pytest.mark.parametrize("field", ["attempt", "local_generation", "host_generation"])
def test_stale_claim_cannot_publish_or_release(tmp_path, field):
    ctx = context(tmp_path, "supervisor")
    seed_job(ctx.repository)
    worker = WorkerIdentity("worker", 1)
    job = ctx.repository.claim_next(worker)
    if field == "host_generation":
        ctx.owner = replace(ctx.owner, generation=ctx.owner.generation + 1)
    elif field == "attempt":
        with ctx.repository._transaction() as db:
            db.execute("UPDATE jobs SET attempt_id='changed' WHERE job_id=?", (job.job_id,))
    else:
        worker = WorkerIdentity("worker", 2)
    with pytest.raises((Blocked, ConflictError)):
        ctx.repository.finish_job(worker, job.job_id, job.attempt_id, state="failed", stage="failed")
    assert ctx.repository.get_job(job.job_id).state == "running"
    with pytest.raises(Blocked):
        ctx.release()


@pytest.mark.parametrize("post_start", [False, True])
def test_finalization_ledger_preserves_start_boundary(tmp_path, post_start):
    from apps.api.workers.supervisor import WorkerSupervisor
    ctx = context(tmp_path, "supervisor")
    seed_finalization(ctx.repository, post_start=post_start)
    worker = WorkerSupervisor(ctx.repository, workload="finalization", admission_context=ctx,
        reconcile_tracking=tracking_noop, prepare_input=cancel_after_start if post_start else input_noop,
        execution_body=Marker(str(tmp_path / "marker"), str(ctx.gate.authority.root)))
    worker.run_once()
    with ctx.repository._connection() as db:
        assert db.execute("SELECT state FROM finalizations").fetchone()[0] == (
            "locked_failed" if post_start else "retryable_pre_evaluation")
        assert db.execute("SELECT state FROM scope_lock_markers").fetchone()[0] == ("consumed" if post_start else "reserved")
        assert db.execute("SELECT count(*) FROM evaluation_authorizations").fetchone()[0] == 0
    assert ctx.gate.inspect_authority().phase is Phase.IDLE
    no_ml()


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("stale", ["reservation", "generation", "job_owner", "job_generation", "attempt", "lease_owner", "lease_generation", "job_attempt"])
def test_finalization_cancel_requires_all_current_fences(tmp_path, stale, cancel):
    ctx = context(tmp_path, "supervisor")
    seed_finalization(ctx.repository, post_start=True)
    owner = WorkerIdentity("worker", ctx.repository.lease_generation())
    job = ctx.repository.claim_next(owner)
    with ctx.repository._transaction() as db:
        db.execute("UPDATE finalizations SET attempt_id=?", (job.attempt_id,))
        db.execute("UPDATE jobs SET cancel_requested=? WHERE job_id=?", (int(cancel), job.job_id))
        if stale == "reservation":
            db.execute("UPDATE admission_jobs SET reservation='stale' WHERE job=?", (job.job_id,))
        elif stale == "generation":
            db.execute("UPDATE admission_jobs SET generation=generation+1 WHERE job=?", (job.job_id,))
        elif stale == "job_owner":
            db.execute("UPDATE jobs SET owner_token='stale' WHERE job_id=?", (job.job_id,))
        elif stale == "job_generation":
            db.execute("UPDATE jobs SET owner_generation=owner_generation+1 WHERE job_id=?", (job.job_id,))
        elif stale == "attempt":
            db.execute("UPDATE admission_jobs SET attempt='stale' WHERE job=?", (job.job_id,))
        elif stale == "lease_owner":
            db.execute("UPDATE worker_lease SET owner_token='stale'")
        elif stale == "lease_generation":
            db.execute("UPDATE worker_lease SET generation=generation+1")
        else:
            db.execute("UPDATE jobs SET attempt_id='stale' WHERE job_id=?", (job.job_id,))
    def snapshot():
        with ctx.repository._connection() as db:
            return [tuple(row) for table in ("jobs", "finalizations", "worker_lease", "scope_lock_markers", "admission_jobs", "evaluation_authorizations", "audit_events")
                    for row in db.execute(f"SELECT * FROM {table}")]
    before = snapshot()
    with pytest.raises((Blocked, ConflictError)):
        ctx.repository.publish_finalization(owner, job.job_id, job.attempt_id, "fin", "unused", "unused")
    assert snapshot() == before
    no_ml()


@pytest.mark.parametrize("method", ["heartbeat", "record_progress", "record_work_progress"])
@pytest.mark.parametrize("stale", ["host", "owner", "generation", "attempt", "operation"])
def test_routine_updates_preserve_bytes_on_stale_fence(tmp_path, method, stale):
    ctx = context(tmp_path, "supervisor")
    seed_job(ctx.repository)
    owner = WorkerIdentity("worker", ctx.repository.lease_generation())
    job = ctx.repository.claim_next(owner)
    if stale == "host":
        ctx.owner = replace(ctx.owner, generation=ctx.owner.generation + 1)
    else:
        with ctx.repository._transaction() as db:
            if stale == "owner":
                db.execute("UPDATE worker_lease SET owner_token='stale'")
            elif stale == "generation":
                db.execute("UPDATE worker_lease SET generation=generation+1")
            elif stale == "attempt":
                db.execute("UPDATE admission_jobs SET attempt='stale'")
            else:
                db.execute("INSERT INTO admission_operations VALUES('unrelated',?,?,?,?)",
                    (ctx.owner.reservation, ctx.owner.generation, "unrelated", "receipt"))
                db.execute("UPDATE admission_jobs SET operation='unrelated'")
    paths = (ctx.repository.path, ctx.gate.authority.database, ctx.gate.authority.witness)
    before = [p.read_bytes() for p in paths]
    arguments = {"heartbeat": (), "record_progress": ("fitting",),
                 "record_work_progress": ("ridge", 0, 1, 8)}[method]
    with pytest.raises((Blocked, ConflictError)):
        getattr(ctx.repository, method)(owner, job.job_id, *arguments)
    assert before == [p.read_bytes() for p in paths]
    no_ml()


def test_routine_progress_keeps_host_history_fixed_and_refuses_stale_owner(tmp_path):
    ctx = context(tmp_path, "supervisor")
    seed_job(ctx.repository)
    owner = WorkerIdentity("worker", ctx.repository.lease_generation())
    job = ctx.repository.claim_next(owner)
    before = state(ctx.gate)
    for i in range(3):
        ctx.repository.heartbeat(owner, job.job_id)
        ctx.repository.record_progress(owner, job.job_id, "fitting")
        ctx.repository.record_work_progress(owner, job.job_id, "ridge", 0, i, 8)
    after = state(ctx.gate)
    assert after["authority"]["seq"] == before["authority"]["seq"]
    assert after["operations"] == before["operations"]
    with pytest.raises((Blocked, ConflictError)):
        ctx.repository.heartbeat(WorkerIdentity("stale", owner.generation), job.job_id)
    with ctx.repository._transaction() as db:
        db.execute("UPDATE admission_jobs SET generation=generation+1 WHERE job=?", (job.job_id,))
    with pytest.raises((Blocked, ConflictError)):
        ctx.repository.heartbeat(owner, job.job_id)
    ctx.owner = replace(ctx.owner, generation=ctx.owner.generation + 1)
    with pytest.raises(Blocked):
        ctx.repository.record_progress(owner, job.job_id, "fitting")
    no_ml()


@pytest.mark.parametrize("tombstone", ["reserved", "consumed"])
def test_admitted_finalization_cannot_bypass_tombstone(tmp_path, tombstone):
    from apps.api.workers.supervisor import WorkerSupervisor
    from apps.api.services.retention import _scope_hmac
    from apps.api.workers.admission import digest
    ctx = context(tmp_path, "supervisor")
    seed_finalization(ctx.repository)
    key = b"K" * 32
    (ctx.repository.path.parent / "scope-tombstone.key").write_bytes(key)
    with ctx.repository._transaction() as db:
        db.execute("INSERT INTO scope_tombstones VALUES(?,1,?)",
                   (_scope_hmac(key, digest("canonical"), "target", "regression"), tombstone))
    observed = []
    def prepare(repository, job):
        def rows():
            with repository._connection() as db:
                return {table: [tuple(row) for row in db.execute(f"SELECT * FROM {table}")]
                        for table in ("scope_tombstones", "finalizations", "scope_lock_markers", "jobs", "worker_lease", "evaluation_authorizations")}
        before = rows()
        with pytest.raises(ConflictError, match="Deleted holdout scope is locked"):
            repository.reserve_finalization("scope", "candidate", digest("candidate"), experiment_id="exp")
        assert rows() == before
        observed.append(True)
    WorkerSupervisor(ctx.repository, workload="finalization", admission_context=ctx,
        reconcile_tracking=tracking_noop, prepare_input=prepare,
        execution_body=Marker(str(tmp_path / "marker"), str(ctx.gate.authority.root))).run_once()
    assert observed == [True]
    assert ctx.gate.inspect_authority().phase is Phase.IDLE
    assert (ctx.repository.path.parent / "scope-tombstone.key").read_bytes() == key
    with ctx.repository._connection() as db:
        assert db.execute("SELECT state FROM scope_tombstones").fetchone()[0] == tombstone
        assert db.execute("SELECT count(*) FROM evaluation_authorizations").fetchone()[0] == 0
    no_ml()
