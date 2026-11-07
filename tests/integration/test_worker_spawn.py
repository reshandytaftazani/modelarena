"""Real spawned execution: one owned child, durable progress and singleton slot.

The child runs the internal ``probe`` workload because staged-dataset CV
execution arrives with the classical registry (Days 10-12). These tests still
spawn a genuine Windows child process, so process identity, heartbeat, progress
persistence and the single-slot claim are exercised for real. No holdout data,
trained model or generated artifact is involved.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import sqlite3
import subprocess
import sys
from time import perf_counter, sleep

import pytest

from apps.api.database.repository import ConflictError, JobRepository, WorkerIdentity
from apps.api.services.jobs import prepare_experiment
from apps.api.workers.supervisor import WorkerSupervisor
from ml.contracts import (
    DatasetConfig, FeatureColumn, FeatureSchema, FeatureType, ResourceLimits, RunConfig,
    TaskType,
)
from ml.data.csv_io import validate_csv


def _queued_job(repo: JobRepository, tmp_path, key: str = "job"):
    path = tmp_path / f"{key}.csv"
    path.write_text("x,target\n" + "\n".join(f"{i},{i % 2}" for i in range(100)), encoding="utf-8")
    data = validate_csv(path, ResourceLimits())
    config = DatasetConfig(
        TaskType.BINARY_CLASSIFICATION, "target",
        FeatureSchema((FeatureColumn("x", FeatureType.NUMERIC),)), positive_label="1",
    )
    prepared = prepare_experiment(repo, data, config, RunConfig())
    return repo.enqueue_cv(prepared.experiment_id, key)


def _supervisor(repo: JobRepository, *, options=None, **kwargs) -> WorkerSupervisor:
    kwargs.setdefault("limits", ResourceLimits())
    kwargs.setdefault("workload", "probe")
    kwargs.setdefault("workload_options", options if options is not None else {"work_seconds": 0.2})
    kwargs.setdefault("heartbeat_seconds", 0.2)
    kwargs.setdefault("sample_seconds", 0.1)
    kwargs.setdefault("poll_seconds", 0.05)
    kwargs.setdefault("owner_token", "supervisor-a")
    return WorkerSupervisor(repo, **kwargs)


def test_spawned_child_completes_job_and_releases_the_slot(tmp_path):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    supervisor = _supervisor(repo, options={"work_seconds": 0.1, "steps": 3})

    final = supervisor.run_once()

    assert final is not None and final.job_id == job.job_id
    assert final.state == "completed" and final.stage == "completed"
    assert final.owner_token == "supervisor-a" and final.owner_generation == 1
    assert final.safe_error is None
    # The work really happened in another process, not in this one.
    assert supervisor.last_child_pid is not None
    assert supervisor.last_child_pid != os.getpid()
    assert supervisor.last_result["pid"] == supervisor.last_child_pid
    assert supervisor.last_result["parent_pid"] == os.getpid()
    assert supervisor.last_result["steps"] == 3
    with sqlite3.connect(repo.path) as db:
        assert db.execute("SELECT active_job_id FROM worker_lease").fetchone()[0] is None
        assert db.execute("SELECT count(*) FROM jobs WHERE state='running'").fetchone()[0] == 0
        events = [row[0] for row in db.execute("SELECT event FROM audit_events ORDER BY sequence")]
    assert "job_claimed" in events and "job_completed" in events
    assert any(event.startswith("job_telemetry:") for event in events)


def test_empty_queue_does_not_spawn_a_child(tmp_path):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    supervisor = _supervisor(repo)
    assert supervisor.run_once() is None
    assert supervisor.last_child_pid is None


def test_collector_lock_blocks_supervisor_claim(tmp_path):
    """A retained collector lock must prevent a real supervisor from claiming."""
    benchmark_dir = tmp_path / "benchmarks"
    benchmark_dir.mkdir()
    (benchmark_dir / "full.lock").write_text('{"pid": 1}', encoding="utf-8")
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    supervisor = _supervisor(repo)
    assert supervisor.run_once() is None
    assert supervisor.last_child_pid is None
    assert repo.get_job(job.job_id).state == "queued"


def test_running_supervisor_blocks_full_collector(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import benchmark
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    worker = _supervisor(repo, options={"silent_seconds": 2})
    monkeypatch.setattr(benchmark, "load_settings", lambda: SimpleNamespace(app_home=tmp_path))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--stage", "full"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker.run_once)
        deadline = perf_counter() + 15
        while repo.get_job(job.job_id).state != "running" and perf_counter() < deadline:
            sleep(0.02)
        assert repo.get_job(job.job_id).state == "running"
        with pytest.raises(SystemExit):
            benchmark.main()
        assert future.result(timeout=15).state == "completed"
    assert not (tmp_path / "benchmarks" / "full.lock").exists()


def test_collector_admission_blocks_supervisor_through_real_cli(tmp_path, monkeypatch):
    from threading import Event
    from types import SimpleNamespace
    from scripts import benchmark, profile_hardware
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    entered, release = Event(), Event()
    monkeypatch.setattr(benchmark, "load_settings", lambda: SimpleNamespace(app_home=tmp_path))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--stage", "full"])
    monkeypatch.setattr(profile_hardware, "build_inventory", lambda *_: {})
    monkeypatch.setattr(profile_hardware, "_probe", lambda *_: {"status": "observed", "value": ""})
    def synthetic(*args, **kwargs):
        entered.set()
        assert release.wait(15)
        raise RuntimeError("synthetic collector stopped")
    monkeypatch.setattr(benchmark, "run_full_benchmark", synthetic)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(benchmark.main)
        try:
            assert entered.wait(15)
            worker = _supervisor(repo)
            assert worker.run_once() is None
            assert worker.last_child_pid is None
            assert repo.get_job(job.job_id).state == "queued"
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="synthetic collector stopped"):
            future.result(timeout=15)
    assert (tmp_path / "benchmarks" / "full.lock").exists()


def test_concurrent_collector_and_supervisor_start_have_one_winner(tmp_path, monkeypatch):
    from threading import Barrier, Event
    from types import SimpleNamespace
    from scripts import benchmark, profile_hardware
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    barrier, collector_entered = Barrier(2), Event()
    monkeypatch.setattr(benchmark, "load_settings", lambda: SimpleNamespace(app_home=tmp_path))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--stage", "full"])
    monkeypatch.setattr(profile_hardware, "build_inventory", lambda *_: {})
    monkeypatch.setattr(profile_hardware, "_probe", lambda *_: {"status": "observed", "value": ""})
    def synthetic(*args, **kwargs):
        collector_entered.set()
        sleep(2)
        raise RuntimeError("synthetic collector stopped")
    monkeypatch.setattr(benchmark, "run_full_benchmark", synthetic)
    worker = _supervisor(repo, options={"silent_seconds": 2})
    def run_collector():
        barrier.wait()
        try:
            benchmark.main()
        except (SystemExit, RuntimeError):
            return
        pytest.fail("Synthetic collector unexpectedly completed")
    def run_worker():
        barrier.wait()
        return worker.run_once()
    with ThreadPoolExecutor(max_workers=2) as pool:
        collector = pool.submit(run_collector)
        supervisor = pool.submit(run_worker)
        result = supervisor.result(timeout=30)
        collector.result(timeout=30)
    if collector_entered.is_set():
        assert result is None and worker.last_child_pid is None
        assert repo.get_job(job.job_id).state == "queued"
    else:
        assert result is not None and result.state == "completed"


def test_crashed_collector_reservation_blocks_supervisor_even_if_lock_missing(tmp_path):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    code = ("import json,os,sqlite3,sys,psutil; from pathlib import Path; "
            "root=Path(sys.argv[1]); pid=os.getpid(); created=psutil.Process().create_time(); "
            "db=sqlite3.connect(root/'metadata.sqlite3'); "
            "db.execute('INSERT INTO collector_admission VALUES(1,?,?,?)',('crash',pid,created)); "
            "db.commit(); db.close(); "
            "(root/'benchmarks'/'full.lock').write_text(json.dumps(dict(admission_token='crash',pid=pid,process_created=created))); "
            "os._exit(0)")
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, timeout=20)
    lock = folder / "full.lock"
    assert lock.is_file()
    identity = json.loads(lock.read_text())
    with sqlite3.connect(repo.path) as db:
        assert db.execute("SELECT token,pid,process_created FROM collector_admission").fetchone() == (
            "crash", identity["pid"], identity["process_created"])
    # Simulate external loss of this synthetic lock: the durable row must still block.
    lock.unlink()
    worker = _supervisor(repo)
    assert worker.run_once() is None
    assert worker.last_child_pid is None
    assert repo.get_job(job.job_id).state == "queued"
    with sqlite3.connect(repo.path) as db:
        assert db.execute("SELECT token,pid,process_created FROM collector_admission").fetchone() == (
            "crash", identity["pid"], identity["process_created"])


def test_collector_release_rejects_changed_identity_and_retains_evidence(tmp_path):
    from apps.api.workers.admission import Blocked
    from tests.admission_support import context, state
    ctx = context(tmp_path, "full")
    ctx.prepare_self()
    repo, lock = ctx.repository, ctx.lock
    token, pid, created = ctx.owner.reservation, os.getpid(), ctx.collector_created
    identity = json.loads(lock.read_text())
    assert (identity["admission_token"], identity["pid"], identity["process_created"]) == (token, pid, created)
    with sqlite3.connect(repo.path) as db:
        assert db.execute("SELECT token,pid,process_created FROM collector_admission").fetchone() == (token, pid, created)
    observed = []
    original_trace = sys.gettrace()
    def trace(frame, event, arg):
        if frame.f_code is type(repo).release_collector.__wrapped__.__code__ and event == "exception":
            observed.append(arg[1])
        return trace
    try:
        sys.settrace(trace)
        with pytest.raises(Blocked, match="^AUTHORITY_UNAVAILABLE$"):
            repo.release_collector(lock, token, pid, created + 1)
    finally:
        sys.settrace(original_trace)
    assert any(type(exc) is ConflictError and str(exc) == "Collector admission ownership is unknown" for exc in observed)
    assert lock.exists()
    assert json.loads(lock.read_text()) == identity
    with sqlite3.connect(repo.path) as db:
        assert db.execute("SELECT token,pid,process_created FROM collector_admission").fetchone() == (token, pid, created)
    assert any(op["kind"] == "release_collector" and op["target"] == token and op["status"] == "intent"
               for op in state(ctx.gate)["operations"])


def test_inaccessible_collector_lock_blocks_supervisor(tmp_path, monkeypatch):
    from pathlib import Path
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    original_stat = Path.stat
    def denied(path, *args, **kwargs):
        if path == tmp_path / "benchmarks" / "full.lock":
            raise PermissionError("synthetic access denial")
        return original_stat(path, *args, **kwargs)
    monkeypatch.setattr(Path, "stat", denied)
    worker = _supervisor(repo)
    assert worker.run_once() is None
    assert worker.last_child_pid is None
    assert repo.get_job(job.job_id).state == "queued"


def test_v6_upgrade_preserves_jobs_and_adds_collector_reservation(tmp_path):
    path = tmp_path / "metadata.sqlite3"
    repo = JobRepository(path)
    job = _queued_job(repo, tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE collector_admission")
        db.execute("PRAGMA user_version=6")
    upgraded = JobRepository(path)
    assert upgraded.get_job(job.job_id).state == "queued"
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 7
        assert db.execute("SELECT count(*) FROM collector_admission").fetchone()[0] == 0


def test_progress_is_persisted_while_the_child_is_still_running(tmp_path):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    supervisor = _supervisor(repo, options={"work_seconds": 0.6, "steps": 6})

    running_stages = set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(supervisor.run_once)
        while not future.done():
            record = repo.get_job(job.job_id)
            if record.state == "running":
                running_stages.add(record.stage)
            sleep(0.02)
        final = future.result()

    assert final.state == "completed"
    # Progress must be durable *during* execution, not only at the end.
    assert {"starting", "preparing", "fitting"} & running_stages
    assert final.stage == "completed"


def test_heartbeat_continues_while_the_child_is_silent(tmp_path):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    supervisor = _supervisor(
        repo, options={"work_seconds": 0.0, "silent_seconds": 1.5}, heartbeat_seconds=0.2,
    )

    beats = set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(supervisor.run_once)
        while not future.done():
            beats.add(repo.get_job(job.job_id).heartbeat_at)
            sleep(0.05)
        final = future.result()

    beats.discard(None)
    assert len(beats) >= 3, "heartbeat must not depend on child progress messages"
    assert final.state == "completed"


def test_second_supervisor_cannot_start_a_concurrent_fit(tmp_path):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    _queued_job(repo, tmp_path, "one")
    _queued_job(repo, tmp_path, "two")
    first = _supervisor(repo, owner_token="supervisor-a", options={"work_seconds": 0.8})
    second = _supervisor(repo, owner_token="supervisor-b", options={"work_seconds": 0.8})

    max_running = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(first.run_once), pool.submit(second.run_once)]
        while any(not future.done() for future in futures):
            with sqlite3.connect(repo.path) as db:
                running = db.execute("SELECT count(*) FROM jobs WHERE state='running'").fetchone()[0]
            max_running = max(max_running, running)
            sleep(0.02)
        results = [future.result() for future in futures]

    assert max_running == 1
    claimed = [result for result in results if result is not None]
    assert len(claimed) == 1, "the second supervisor must observe the held slot, not claim it"
    assert claimed[0].state == "completed"
    # The queued job is still available to whichever supervisor runs next.
    assert repo.get_job(_queued_job(repo, tmp_path, "three").job_id).state == "queued"
    assert first.run_once().state == "completed"


def test_host_process_stays_responsive_and_never_fits(tmp_path):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    supervisor = _supervisor(repo, options={"work_seconds": 1.2})

    latencies = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(supervisor.run_once)
        while not future.done():
            started = perf_counter()
            repo.get_job(job.job_id)
            latencies.append(perf_counter() - started)
            sleep(0.02)
        final = future.result()

    assert final.state == "completed"
    assert len(latencies) >= 5
    assert sum(latencies) / len(latencies) < 0.1
    assert max(latencies) < 0.5
    assert supervisor.last_child_pid != os.getpid()


def test_stale_worker_identity_cannot_write_worker_state(tmp_path):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    claimed = repo.claim_next(WorkerIdentity("owner", 1))
    assert claimed is not None and claimed.job_id == job.job_id
    intruder = WorkerIdentity("intruder", 1)

    with pytest.raises(ConflictError):
        repo.heartbeat(intruder, claimed.job_id)
    with pytest.raises(ConflictError):
        repo.record_progress(intruder, claimed.job_id, "fitting")
    with pytest.raises(ConflictError):
        repo.finish_job(intruder, claimed.job_id, claimed.attempt_id,
                        state="completed", stage="completed")
    with pytest.raises(ConflictError):
        repo.finish_job(WorkerIdentity("owner", 1), claimed.job_id, "other-attempt",
                        state="completed", stage="completed")
    assert repo.get_job(job.job_id).state == "running"


def test_worker_state_rejects_unsafe_stage_and_state_values(tmp_path):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    claimed = repo.claim_next(WorkerIdentity("owner", 1))
    assert claimed is not None and claimed.job_id == job.job_id
    owner = WorkerIdentity("owner", 1)
    for stage in ("", "Fitting", "row 1 is 3.5", "x" * 65, "a b"):
        with pytest.raises(ValueError):
            repo.record_progress(owner, job.job_id, stage)
    for state in ("running", "queued", "done", ""):
        with pytest.raises(ValueError):
            repo.finish_job(owner, job.job_id, claimed.attempt_id, state=state, stage="completed")


def test_running_cancel_is_honoured_instead_of_publishing_completed(tmp_path):
    """A persisted cancel request must not end as a silent 'completed' result.

    Day 9 owns cooperative cancellation, grace periods and the cancel/result
    race in full. Day 8 must still never publish success for work the user has
    already asked to abandon.
    """
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    supervisor = _supervisor(repo, options={"work_seconds": 20.0, "steps": 2})

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(supervisor.run_once)
        while repo.get_job(job.job_id).state != "running":
            sleep(0.02)
        repo.request_cancel(job.job_id)
        final = future.result()
    elapsed = perf_counter() - started

    assert final.state == "cancelled"
    assert final.stage == "cancelled"
    assert final.safe_error == "cancelled"
    assert final.cancel_requested
    assert elapsed < 15, "a cancelled child must not run to completion"
    assert supervisor.last_result is None
    with sqlite3.connect(repo.path) as db:
        assert db.execute("SELECT active_job_id FROM worker_lease").fetchone()[0] is None
        events = [row[0] for row in db.execute("SELECT event FROM audit_events ORDER BY sequence")]
    assert "job_cancelled" in events
    assert "job_completed" not in events


def test_unrenderable_telemetry_does_not_strand_a_running_job(tmp_path, monkeypatch):
    """Telemetry is diagnostics; a bad sample must not block the queue forever.

    If rendering raised out of publication, the job would stay ``running`` and
    hold the singleton slot, so every later claim would fail.
    """
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    job = _queued_job(repo, tmp_path)
    supervisor = _supervisor(repo, options={"work_seconds": 0.0, "report_pools": False})
    monkeypatch.setattr(
        supervisor, "_telemetry", lambda: {"peak_rss_bytes": "not-a-number"},
    )

    final = supervisor.run_once()

    assert final.state == "completed"
    assert final.stage == "completed"
    assert repo.get_job(job.job_id).state == "completed"
    with sqlite3.connect(repo.path) as db:
        assert db.execute("SELECT active_job_id FROM worker_lease").fetchone()[0] is None
        events = [row[0] for row in db.execute("SELECT event FROM audit_events ORDER BY sequence")]
    assert "job_completed" in events
    assert not any(event.startswith("job_telemetry:") for event in events)


def test_execution_module_is_import_safe_for_spawn(tmp_path):
    """The child entrypoint must not import numeric libraries at module scope."""
    code = (
        "import sys\n"
        "import psutil\n"
        "import apps.api.workers.execute as execute\n"
        "assert callable(execute.child_main)\n"
        "for banned in ('numpy', 'torch', 'sklearn', 'pandas'):\n"
        "    assert banned not in sys.modules, f'{banned} imported at module scope'\n"
        "assert psutil.Process().children() == [], 'importing spawned a child'\n"
        "print('import-safe')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=os.getcwd(), timeout=120)
    assert result.returncode == 0, result.stderr
    assert "import-safe" in result.stdout
