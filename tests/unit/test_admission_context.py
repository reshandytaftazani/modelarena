"""P2 context tests: fresh temporary state and no numerical imports."""
import pytest
from tests.admission_support import context, state, no_ml
from apps.api.workers.admission import Blocked, Phase


def test_context_refuses_v1(tmp_path):
    from apps.api.workers.admission import Admission, Blocked, TestAuthority
    from apps.api.workers.admission_context import ExecutionContext
    authority = TestAuthority.create(tmp_path / "authority")
    with pytest.raises(Blocked, match="SCHEMA"):
        ExecutionContext(Admission.for_test(authority), "fixture-home")


def test_self_release_retains_history_and_fences_old_owner(tmp_path):
    from apps.api.workers.admission_context import ExecutionContext
    ctx = context(tmp_path)
    ctx.prepare_self()
    ctx.run_self(no_ml)
    ctx.release()
    snapshot = ctx.gate.inspect_authority()
    assert snapshot.phase is Phase.IDLE
    assert len(state(ctx.gate)["children"]) == 1
    with pytest.raises(Blocked, match="STALE_OWNER"):
        ctx.require()
    later = ExecutionContext(ctx.gate, "home-1").acquire("seeds")
    later.prepare_self()
    later.run_self(no_ml)
    later.release()
    assert len(state(ctx.gate)["children"]) == 2
    no_ml()


def test_failed_body_and_live_helper_retain_owner(tmp_path):
    import threading
    ctx = context(tmp_path)
    ctx.prepare_self()
    def failure():
        raise RuntimeError("fixture failure")
    with pytest.raises(RuntimeError):
        ctx.run_self(failure)
    stop = threading.Event()
    helper = threading.Thread(target=stop.wait, args=(3,))
    helper.start()
    ctx.helpers.append(helper)
    try:
        with pytest.raises(Blocked, match="HELPERS"):
            ctx.quiesce()
        with pytest.raises(Blocked):
            ctx.release()
        assert ctx.gate.inspect_authority().phase is Phase.RUNNING
    finally:
        stop.set()
        helper.join(2)
    ctx.quiesce()
    ctx.release()


def test_fresh_creation_never_overwrites_or_migrates(tmp_path):
    from apps.api.workers.admission_context import fresh_metadata
    path = tmp_path / "old.sqlite3"
    path.write_bytes(b"retained fixture evidence")
    with pytest.raises(FileExistsError):
        fresh_metadata(path)
    assert path.read_bytes() == b"retained fixture evidence"


@pytest.mark.parametrize("change", ["version", "layout", "installation", "path"])
def test_local_evidence_loss_or_alias_refuses(tmp_path, change):
    from apps.api.workers.admission_context import ExecutionContext
    ctx = context(tmp_path)
    if change == "path":
        ctx.repository.path = tmp_path / "wrong.sqlite3"
        with pytest.raises(Blocked, match="MISMATCH"):
            ctx.prepare_self()
        assert not ctx.repository.path.exists()
        return
    with ctx.repository._connection() as db:
        if change == "version":
            db.execute("PRAGMA user_version=7")
        elif change == "layout":
            db.execute("CREATE TABLE unexpected(value TEXT)")
        else:
            db.execute("UPDATE admission_installation SET installation='wrong'")
    with pytest.raises(Blocked, match="SCHEMA|INSTALLATION"):
        ExecutionContext(ctx.gate, "home-0")


def test_v2_cannot_use_caller_digest_as_local_claim(tmp_path):
    from apps.api.workers.admission import digest
    ctx = context(tmp_path)
    with pytest.raises(Blocked, match="BRIDGE"):
        ctx.gate.transition(ctx.owner, ctx.gate.inspect_authority().seq, Phase.LOCAL_READY,
            local=dict(job="fake", attempt="fake", generation=1, evidence=digest("fake")), evidence=digest("fake"))
    assert ctx.gate.inspect_authority().phase is Phase.RESERVED


@pytest.mark.parametrize("boundary", ["release_intent", "release_cleanup"])
def test_release_disk_shortage_retains_blocker(tmp_path, monkeypatch, boundary):
    from types import SimpleNamespace
    from apps.api.workers import admission
    ctx = context(tmp_path)
    ctx.prepare_self()
    ctx.run_self(no_ml)
    if boundary == "release_intent":
        monkeypatch.setattr(admission.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    else:
        def cut(label):
            if label == "release_intent":
                monkeypatch.setattr(admission.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
        ctx._fault = cut
    with pytest.raises(Blocked, match="CAPACITY"):
        ctx.release()
    assert ctx.gate.inspect_authority().phase is (Phase.QUIESCENT if boundary == "release_intent" else Phase.RELEASING)
    assert ctx.lock.exists()


def test_conflicting_lock_is_never_unlinked(tmp_path):
    ctx = context(tmp_path)
    ctx.prepare_self()
    ctx.run_self(no_ml)
    ctx.lock.write_text('{"pid":1,"admission_token":"unrelated"}')
    before = ctx.lock.read_bytes()
    with pytest.raises(Blocked):
        ctx.release()
    assert ctx.lock.read_bytes() == before
    assert ctx.gate.inspect_authority().phase is Phase.RELEASING


def test_claim_without_spawn_cannot_use_no_work_release(tmp_path):
    from tests.admission_support import seed_job
    from apps.api.database.repository import WorkerIdentity
    ctx = context(tmp_path, "supervisor")
    seed_job(ctx.repository)
    job = ctx.repository.claim_next(WorkerIdentity("worker", 1))
    with pytest.raises(Blocked):
        ctx.gate.release_no_work(ctx.owner)
    assert ctx.repository.get_job(job.job_id).state == "running"
    assert ctx.gate.inspect_authority().phase is Phase.LOCAL_READY


def test_missing_other_registered_home_blocks_before_claim(tmp_path):
    from pathlib import Path
    from apps.api.workers.admission import Admission
    from apps.api.workers.admission_context import ExecutionContext, fresh_fixture
    authority = fresh_fixture(tmp_path / "fixture")
    gate = Admission.for_test(authority)
    ctx = ExecutionContext(gate, "home-0")
    other = next(h for h in state(gate)["homes"] if h["id"] == "home-1")
    Path(other["database"]).unlink()
    before = authority.database.read_bytes(), authority.witness.read_bytes()
    with pytest.raises(Blocked):
        ctx.acquire("supervisor")
    assert before == (authority.database.read_bytes(), authority.witness.read_bytes())


def test_child_read_view_refuses_unbound_attempt_without_migration(tmp_path):
    from types import SimpleNamespace
    from apps.api.workers.admission_context import ChildMetadata
    ctx = context(tmp_path)
    child = ChildMetadata(ctx.repository.path, SimpleNamespace(attempt="absent", reservation="absent", generation=1), None, ctx.record["identity"])
    before = ctx.repository.path.read_bytes()
    with pytest.raises(Blocked, match="BINDING"):
        with child._connection():
            pytest.fail("unbound child read admitted")
    assert ctx.repository.path.read_bytes() == before
