"""Actual launcher paths with temporary stores and bounded marker bodies only."""
import argparse
from dataclasses import dataclass, asdict
import multiprocessing as mp
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from apps.api.workers.admission import Blocked, Phase
from apps.api.workers.admission_context import ExecutionContext
from tests.admission_support import Marker, context, no_ml, seed_job, state, tracking_noop


@dataclass
class DescendantBody:
    channel: object
    parent_pid: int

    def __call__(self):
        import ctypes as c
        from ctypes import wintypes as w
        from apps.api.workers import admission_windows as win
        # Use the actual interpreter: a venv launcher would add another live
        # process and exceed this case's two-subprocess bound.
        child = subprocess.Popen([sys._base_executable, "-c", "import time; time.sleep(15)"], creationflags=0x08000000)
        kernel = win._dll("kernel32")
        parent = win._fn(kernel, "OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)(0x40, False, self.parent_pid)
        duplicated = w.HANDLE()
        try:
            current = win._fn(kernel, "GetCurrentProcess", w.HANDLE)()
            win._check(win._fn(kernel, "DuplicateHandle", w.BOOL, w.HANDLE, w.HANDLE, w.HANDLE, c.POINTER(w.HANDLE), w.DWORD, w.BOOL, w.DWORD)(current, int(child._handle), parent, c.byref(duplicated), 0, False, 2))
            identity = win.process_identity(child.pid, held_handle=int(child._handle))
            self.channel.send((duplicated.value, asdict(identity)))
        finally:
            win._fn(kernel, "CloseHandle", w.BOOL, w.HANDLE)(parent)


def descendant_during_bootstrap(channel, parent_pid, marker, authority):
    # Trusted parent-memory transfer, as with the prepared-input sentinel. The
    # actual wrapper has not entered child_permit yet when this is decoded.
    DescendantBody(channel, parent_pid)()
    no_ml()
    return Marker(marker, authority)


@dataclass
class BootstrapDescendant:
    channel: object
    parent_pid: int
    marker: str
    authority: str
    def __reduce__(self):
        return descendant_during_bootstrap, (self.channel, self.parent_pid, self.marker, self.authority)


@pytest.mark.parametrize("role", ["supervisor", "full"])
def test_driver_cannot_use_partial_job_membership_after_bootstrap_descendant(tmp_path, role):
    from tests.integration.test_admission_crash_ordering import close_owned_handle
    from apps.api.workers.supervisor import WorkerSupervisor
    from scripts.benchmark import serial_collector_driver
    ctx = context(tmp_path, role)
    receive, send = mp.get_context("spawn").Pipe()
    owned = []
    def fault(label):
        if label == "spawned":
            assert receive.poll(5)
            owned.append(receive.recv())
    ctx._fault = fault
    try:
        body = BootstrapDescendant(send, os.getpid(), str(tmp_path / "marker"), str(ctx.gate.authority.root))
        refused = False
        try:
            if role == "supervisor":
                seed_job(ctx.repository)
                WorkerSupervisor(ctx.repository, admission_context=ctx, reconcile_tracking=tracking_noop,
                    execution_body=body, options={"report_pools": False}).run_once()
            else:
                ctx.prepare_self()
                serial_collector_driver(ctx, [body])
                ctx.release()
        except Blocked as exc:
            assert "DESCENDANT" in str(exc)
            refused = True
        assert owned
        from ctypes import wintypes as w
        from apps.api.workers import admission_windows as win
        alive = win._fn(win._dll("kernel32"), "WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)(owned[0][0], 0) == 258
        assert alive, "bounded descendant must still be alive for this counterexample"
        assert refused, f"descendant_alive={alive}; host={ctx.gate.inspect_authority().phase.value}; incomplete membership allowed release"
        with pytest.raises(Blocked):
            ctx.release()
        with pytest.raises(Blocked):
            ExecutionContext(ctx.gate, "home-1").acquire("initial")
    finally:
        if not owned and receive.poll(2):
            owned.append(receive.recv())
        receive.close()
        send.close()
        for handle, identity in owned:
            close_owned_handle(handle, identity)
        for process, _, _ in ctx.children:
            process.join(2)
            assert not process.is_alive() and process.exitcode is not None
        for job in ctx.jobs.values():
            job.close()
    no_ml()


@pytest.mark.parametrize("role", ["supervisor", "full"])
def test_driver_retains_owner_for_living_descendant(tmp_path, role):
    from tests.integration.test_admission_crash_ordering import close_owned_handle
    from apps.api.workers.supervisor import WorkerSupervisor
    from scripts.benchmark import serial_collector_driver
    ctx = context(tmp_path, role)
    receive, send = mp.get_context("spawn").Pipe()
    owned = None
    try:
        body = DescendantBody(send, os.getpid())
        with pytest.raises(Blocked):
            if role == "supervisor":
                seed_job(ctx.repository)
                WorkerSupervisor(ctx.repository, admission_context=ctx, reconcile_tracking=tracking_noop,
                    execution_body=body, options={"report_pools": False}).run_once()
            else:
                ctx.prepare_self()
                serial_collector_driver(ctx, [body])
        assert receive.poll(2)
        owned = receive.recv()
        with pytest.raises(Blocked):
            ExecutionContext(ctx.gate, "home-1").acquire("initial")
    finally:
        if owned is None and receive.poll(2):
            owned = receive.recv()
        receive.close()
        send.close()
        if owned is not None:
            close_owned_handle(*owned)
        for process, _, _ in ctx.children:
            process.join(2)
            assert not process.is_alive()
        for job in ctx.jobs.values():
            deadline = time.monotonic() + 2
            while job.active_processes() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert job.active_processes() == 0
            job.close()
    no_ml()


@pytest.mark.parametrize("role", ["supervisor", "full"])
@pytest.mark.parametrize("coverage", ["missing", "closed", "unrelated_empty_job"])
def test_driver_unknown_descendant_coverage_cannot_release(tmp_path, role, coverage):
    from apps.api.workers.admission_windows import ProcessJob
    from apps.api.workers.supervisor import WorkerSupervisor
    from scripts.benchmark import serial_collector_driver
    ctx = context(tmp_path, role)
    retained = []
    def fault(label):
        if label == "child_exit":
            ordinal = ctx.children[-1][2]
            job = ctx.jobs[ordinal]
            retained.append(job)
            if coverage == "missing":
                del ctx.jobs[ordinal]
            elif coverage == "closed":
                job.close()
            else:
                ctx.jobs[ordinal] = ProcessJob()
    ctx._fault = fault
    try:
        body = Marker(str(tmp_path / "marker"), str(ctx.gate.authority.root))
        with pytest.raises(Blocked, match="DESCENDANT"):
            if role == "supervisor":
                seed_job(ctx.repository)
                WorkerSupervisor(ctx.repository, admission_context=ctx, reconcile_tracking=tracking_noop,
                    execution_body=body, options={"report_pools": False}).run_once()
            else:
                ctx.prepare_self()
                serial_collector_driver(ctx, [body, body])
        assert ctx.gate.inspect_authority().phase is Phase.RUNNING
        with pytest.raises(Blocked):
            ctx.release()
        with pytest.raises(Blocked):
            ExecutionContext(ctx.gate, "home-1").acquire("initial")
    finally:
        for child, _, _ in ctx.children:
            child.join(2)
            assert not child.is_alive() and child.exitcode is not None
        for job in [*retained, *ctx.jobs.values()]:
            job.close()
    no_ml()


@pytest.mark.parametrize("module,arguments", [
    ("scripts.benchmark", ["--stage", "initial"]),
    ("scripts.benchmark", ["--stage", "seeds"]),
    ("scripts.benchmark", ["--stage", "full", "--authorized-full-batch"]),
    ("scripts.benchmark", ["--stage", "worker"]),
    ("scripts.benchmark", ["--stage", "worker", "--require-start-permit"]),
])
def test_production_cli_refuses_before_store_or_numerical_imports(tmp_path, module, arguments):
    script = """
import importlib, sys
from apps.api.workers.admission import Blocked
from apps.api.workers import admission_windows as win
def unavailable(*args, **kwargs):
    raise win.WindowsAdmissionError('MARKER_UNAVAILABLE')
def unexpected(*args, **kwargs):
    raise AssertionError('unexpected native authority observation')
win._observe_registry_marker = unavailable
win.production_location = unexpected
win._dll = unexpected
module = importlib.import_module(sys.argv[1])
module.load_settings = lambda: (_ for _ in ()).throw(AssertionError('settings accessed'))
try:
    module.main(sys.argv[2:])
except Blocked as exc:
    assert str(exc) in ('PRODUCTION_UNQUALIFIED', 'PRIVATE_CHANNEL_REQUIRED', 'MARKER_UNAVAILABLE')
else:
    raise AssertionError('launcher admitted')
assert not {'numpy','sklearn','torch','mlflow'}.intersection(sys.modules)
"""
    home = tmp_path / "must-not-exist"
    result = subprocess.run([sys.executable, "-c", script, module, *arguments],
        input="MODELARENA_START_V1\n", text=True, capture_output=True, timeout=15,
        env={**os.environ, "MODELARENA_HOME": str(home)})
    assert result.returncode == 0, result.stderr
    assert not home.exists()


def test_naked_programmatic_boundaries_refuse(tmp_path):
    from scripts import benchmark as b
    from apps.api.workers.execute import child_main
    from apps.api.workers.supervisor import WorkerSupervisor
    ctx = context(tmp_path)
    with pytest.raises(Blocked, match="ADMISSION_REQUIRED"):
        WorkerSupervisor(ctx.repository).run_once()
    for call in (lambda: b.run_initial_probe(None, tmp_path), lambda: b.run_seed_study(None, tmp_path),
                 lambda: b.run_full_benchmark([4], 1, tmp_path), lambda: b.run_worker(argparse.Namespace()),
                 lambda: child_main("job", "attempt", {}, "probe", {}, None, admission_channel=object())):
        with pytest.raises(Blocked):
            call()
    assert ctx.gate.inspect_authority().phase is Phase.RESERVED
    ctx.release()
    no_ml()


@pytest.mark.parametrize("method", ["reserve_collector", "release_collector"])
def test_collector_mutations_require_context(tmp_path, method):
    from apps.api.database.repository import JobRepository
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    with pytest.raises(Blocked, match="^ADMISSION_REQUIRED$"):
        getattr(repo, method)(tmp_path / "benchmarks" / "full.lock", "owner", os.getpid(), 1.0)


@pytest.mark.parametrize("role", ["initial", "seeds"])
def test_self_callable_driver(tmp_path, role):
    from scripts import benchmark as b
    ctx = context(tmp_path, role)
    ctx.prepare_self()
    marker = Marker(str(tmp_path / "marker"), str(ctx.gate.authority.root))
    call = b.run_initial_probe if role == "initial" else b.run_seed_study
    call(None, tmp_path, admission_context=ctx, work_body=marker)
    assert ctx.gate.inspect_authority().phase is Phase.QUIESCENT
    ctx.release()
    assert not ctx.lock.exists()
    assert len((tmp_path / "marker").read_text().splitlines()) == 2
    no_ml()


def test_full_guard_and_serial_collector_share_guarded_launch_monitor(tmp_path):
    from scripts.benchmark import FullCollectorGuardError, run_full_benchmark, serial_collector_driver
    ctx = context(tmp_path, "full")
    ctx.prepare_self()
    with pytest.raises(FullCollectorGuardError):
        run_full_benchmark([2, 4, 6], 3, ctx.lock.parent, authorized=True, admission_context=ctx)
    checkpoint = ctx.lock.parent / "checkpoint.json"
    marker = Marker(str(tmp_path / "marker"), str(ctx.gate.authority.root), str(checkpoint))
    result = serial_collector_driver(ctx, [marker, marker])
    assert [r["complete"] for r in result] == [True, True]
    assert [c["ordinal"] for c in state(ctx.gate)["children"]] == [1, 2]
    assert all(c["phase"] == "exited" for c in state(ctx.gate)["children"])
    ctx.release()
    assert ctx.gate.inspect_authority().phase is Phase.IDLE
    assert json.loads(checkpoint.read_bytes())["active_trial"]["complete"]
    assert not ctx.lock.exists()
    no_ml()


def test_application_supervisor_actual_claim_child_monitor_publication(tmp_path):
    from apps.api.workers.supervisor import WorkerSupervisor
    ctx = context(tmp_path, "supervisor")
    job = seed_job(ctx.repository)
    marker = Marker(str(tmp_path / "marker"), str(ctx.gate.authority.root))
    supervisor = WorkerSupervisor(ctx.repository, admission_context=ctx, reconcile_tracking=tracking_noop,
                                  execution_body=marker, options={"report_pools": False})
    result = supervisor.run_once()
    assert result.job_id == job.job_id
    # Marker delegates deliberately return no ML result. Preserve the real
    # supervisor's interrupted-child publication, never fabricate ML success.
    assert result.state == "interrupted"
    assert supervisor.child_exit_code == 0
    assert ctx.gate.inspect_authority().phase is Phase.IDLE
    history = state(ctx.gate)
    assert history["children"][0]["phase"] == "exited"
    assert len((tmp_path / "marker").read_text().splitlines()) == 2
    no_ml()


def test_checkpoint_failure_prevents_first_and_next_work(tmp_path, monkeypatch):
    from scripts import benchmark as b
    ctx = context(tmp_path, "full")
    ctx.prepare_self()
    marker = Marker(str(tmp_path / "forbidden"), str(ctx.gate.authority.root))
    def fail(*args, **kwargs):
        raise OSError("fixture write failure")
    monkeypatch.setattr(b, "save_benchmark_checkpoint", fail)
    with pytest.raises((OSError, Blocked)):
        b.serial_collector_driver(ctx, [marker, marker])
    assert not (tmp_path / "forbidden").exists()
    assert ctx.gate.inspect_authority().phase is Phase.SPAWN_INTENT
    assert len(ctx.children) == 1
    assert not ctx.children[0][0].is_alive()
    with pytest.raises(Blocked):
        ctx.release()


def test_probe_join_timeout_prevents_next_trial(tmp_path):
    import threading
    from scripts import benchmark as b
    ctx = context(tmp_path, "full")
    ctx.prepare_self()
    marker = Marker(str(tmp_path / "marker"), str(ctx.gate.authority.root))
    release = threading.Event()
    def helpers(stop):
        return (threading.Thread(target=lambda: stop.wait(5)),
                threading.Thread(target=lambda: release.wait(6)))
    try:
        with pytest.raises(RuntimeError, match="probe failed to stop"):
            b.serial_collector_driver(ctx, [marker, marker], helpers=helpers)
        assert ctx.gate.inspect_authority().phase is Phase.RUNNING
        assert len((tmp_path / "marker").read_text().splitlines()) == 2
        with pytest.raises(Blocked):
            ctx.release()
    finally:
        release.set()
        for helper in ctx.helpers:
            helper.join(2)


def test_finalization_prepared_input_unpickles_only_after_go(tmp_path):
    from apps.api.workers.supervisor import WorkerSupervisor
    from tests.admission_support import InputSentinel, seed_finalization
    ctx = context(tmp_path, "supervisor")
    seed_finalization(ctx.repository)
    decoded = tmp_path / "decoded"
    worker = WorkerSupervisor(ctx.repository, workload="finalization", admission_context=ctx,
        reconcile_tracking=tracking_noop,
        execution_body=Marker(str(tmp_path / "marker"), str(ctx.gate.authority.root)))
    def prepare(repository, job):
        worker.finalization_input = InputSentinel(str(ctx.gate.authority.root), str(decoded))
    worker._prepare_input = prepare
    worker.run_once()
    assert decoded.read_text() == "input decoded after GO"
    assert ctx.gate.inspect_authority().phase is Phase.IDLE
    no_ml()


@pytest.mark.parametrize("role", ["cv", "full"])
def test_independent_records_precede_and_cover_actual_marker_work(tmp_path, role):
    from tests.admission_support import TemporalMarker, drive, independent_durable_observation
    ctx = context(tmp_path, "supervisor" if role == "cv" else role)
    if role == "cv":
        seed_job(ctx.repository)
    parent, child = mp.get_context("spawn").Pipe()
    observations = []
    def fault(label):
        if label == "registered":
            observations.append(independent_durable_observation(ctx.gate.authority.root, phase="SPAWN_INTENT",
                                worker_pid=ctx.children[-1][0].pid))
        if label == "go":
            assert parent.poll(5)
            entered = parent.recv()
            current = independent_durable_observation(ctx.gate.authority.root, worker_pid=ctx.children[-1][0].pid)
            assert entered["seq"] == current["seq"] and entered["witness_head"] == current["witness_head"]
            assert entered["identity"] == observations[0]["identity"]
            assert entered["attempt"] == observations[0]["attempt"]
            assert entered["checkpoint_sha256"] == observations[0]["checkpoint_sha256"]
            assert observations[0]["seq"] < entered["child"]["issued_seq"] < entered["child"]["consumed_seq"] <= entered["seq"]
            assert observations[0]["observed_ns"] <= entered["observed_ns"] <= current["observed_ns"]
            observations.append(current)
            parent.send("OBSERVED")
    ctx._fault = fault
    path = tmp_path / "temporal.json"
    try:
        drive(ctx, role, TemporalMarker(str(path), str(ctx.gate.authority.root), child))
        entered, exited = json.loads(path.read_bytes())
        assert entered["observed_ns"] <= exited["observed_ns"]
        assert entered["child"] == exited["child"]
        assert len(observations) == 2
        with ctx.repository._connection() as db:
            assert db.execute("SELECT terminal FROM admission_children").fetchone()[0] == 1
        assert ctx.gate.inspect_authority().phase is Phase.IDLE
    finally:
        parent.close()
        child.close()
        for process, _, _ in ctx.children:
            process.join(2)
            if process.is_alive():
                from tests.admission_support import finish
                finish(process)
            assert process.exitcode is not None
    no_ml()


@pytest.mark.parametrize("kind", ["application", "benchmark"])
def test_real_numerical_import_boundary_has_go_and_thread_environment(tmp_path, kind):
    from tests.admission_support import NumericalImportSentinel, seed_finalization
    from apps.api.workers.supervisor import WorkerSupervisor
    from scripts import benchmark as b
    ctx = context(tmp_path, "supervisor" if kind == "application" else "full")
    boundary = tmp_path / "import-boundary.json"
    sentinel = NumericalImportSentinel(str(ctx.gate.authority.root), str(boundary), kind == "application")
    if kind == "application":
        seed_finalization(ctx.repository)
        worker = WorkerSupervisor(ctx.repository, workload="finalization", admission_context=ctx,
                                  reconcile_tracking=tracking_noop)
        worker._prepare_input = lambda repository, job: setattr(worker, "finalization_input", sentinel)
        result = worker.run_once()
        assert result.state == "failed"
        assert Path(str(boundary) + ".decoded").exists()
    else:
        ctx.prepare_self()
        checkpoint, active = ctx.lock.parent / "checkpoint.json", {}
        with b.collector_trial(ctx):
            proc = b.launch_guarded_child([], ctx.lock, checkpoint, active, {},
                                         admission_context=ctx, worker_args=sentinel)
            code, timed_out = b.monitor_trial_process(proc, checkpoint, active, [], timeout_seconds=5,
                                                       interval_seconds=0.02, admission_context=ctx)
            assert code != 0 and not timed_out
            active.update(status="failed", complete=False)
            b.save_benchmark_checkpoint(checkpoint, dict(active_trial=active), admission_context=ctx)
        ctx.release()
    observation = json.loads(boundary.read_bytes())
    assert observation["module"] == ("threadpoolctl" if kind == "application" else "numpy")
    assert observation["observed"]["phase"] == "RUNNING"
    assert ctx.gate.inspect_authority().phase is Phase.IDLE
    no_ml()


@pytest.mark.parametrize("damage", ["missing", "changed", "unreadable"])
def test_collector_terminal_checkpoint_loss_blocks_release(tmp_path, damage):
    from scripts.benchmark import serial_collector_driver
    ctx = context(tmp_path, "full")
    ctx.prepare_self()
    checkpoint = ctx.lock.parent / "checkpoint.json"
    serial_collector_driver(ctx, [Marker(str(tmp_path / "marker"), str(ctx.gate.authority.root))])
    if damage == "missing":
        checkpoint.unlink()
    elif damage == "changed":
        content = json.loads(checkpoint.read_text())
        content["active_trial"]["child_ordinal"] += 1
        checkpoint.write_text(json.dumps(content))
    else:
        checkpoint.write_bytes(b"not-json")
    with pytest.raises(Blocked):
        ctx.release()
    assert ctx.lock.exists()
    with pytest.raises(Blocked):
        ExecutionContext(ctx.gate, "home-1").acquire("initial")
    no_ml()


@pytest.mark.parametrize("boundary", ["child_exit", "local_confirmed_terminal_checkpoint", "quiescent"])
@pytest.mark.parametrize("damage", ["missing", "incomplete", "wrong_identity", "unreadable", "typed_ordinal"])
def test_terminal_checkpoint_fault_stops_seriality_and_cleanup(tmp_path, boundary, damage):
    from scripts.benchmark import serial_collector_driver
    ctx = context(tmp_path, "full")
    ctx.prepare_self()
    checkpoint = ctx.lock.parent / "checkpoint.json"
    damaged = []
    def fault(label):
        if label != boundary or damaged:
            return
        if damage == "missing":
            checkpoint.unlink()
        elif damage == "unreadable":
            checkpoint.write_bytes(b"{")
        else:
            value = json.loads(checkpoint.read_bytes())
            if damage == "incomplete":
                value["active_trial"]["complete"] = False
            elif damage == "wrong_identity":
                value["active_trial"]["child_exact_identity"]["created"] += 1
            else:
                value["active_trial"]["child_ordinal"] = True
            checkpoint.write_text(json.dumps(value))
        damaged.append(checkpoint.read_bytes() if checkpoint.exists() else None)
    # At the child_exit hook the driver has not published terminal evidence yet.
    # Damage immediately after the real terminal write so quiescence sees it.
    if boundary == "child_exit":
        from scripts import benchmark as b
        original = b.save_benchmark_checkpoint
        def write(path, value, **kwargs):
            original(path, value, **kwargs)
            if value.get("active_trial", {}).get("status") == "completed":
                fault("child_exit")
        from unittest.mock import patch
        guard = patch.object(b, "save_benchmark_checkpoint", write)
    else:
        from contextlib import nullcontext
        guard = nullcontext()
        ctx._fault = fault
    marker = tmp_path / "marker"
    with guard, pytest.raises(Blocked):
        serial_collector_driver(ctx, [Marker(str(marker), str(ctx.gate.authority.root)),
                                      Marker(str(tmp_path / "forbidden"), str(ctx.gate.authority.root))])
    assert damaged
    assert ctx.gate.inspect_authority().phase is (Phase.QUIESCENT if boundary == "quiescent" else Phase.RUNNING)
    assert not (tmp_path / "forbidden").exists()
    assert ctx.lock.exists()
    with pytest.raises(Blocked):
        ctx.release()
    with pytest.raises(Blocked):
        ExecutionContext(ctx.gate, "home-1").acquire("initial")
    assert damaged[0] == (checkpoint.read_bytes() if checkpoint.exists() else None)
    for child, _, _ in ctx.children:
        child.join(2)
        assert not child.is_alive() and child.exitcode is not None
    no_ml()


@pytest.mark.parametrize("failure", ["write_error", "partial_write"])
def test_terminal_checkpoint_write_failure_retains_owner_after_child_exit(tmp_path, monkeypatch, failure):
    from scripts import benchmark as b
    ctx = context(tmp_path, "full")
    ctx.prepare_self()
    original = b.save_benchmark_checkpoint
    def write(path, value, **kwargs):
        if value.get("active_trial", {}).get("status") == "completed":
            if failure == "partial_write":
                path.write_bytes(b"{")
            raise OSError("fixture terminal publication failure")
        original(path, value, **kwargs)
    monkeypatch.setattr(b, "save_benchmark_checkpoint", write)
    with pytest.raises(OSError, match="terminal publication failure"):
        b.serial_collector_driver(ctx, [Marker(str(tmp_path / "first"), str(ctx.gate.authority.root)),
                                       Marker(str(tmp_path / "forbidden"), str(ctx.gate.authority.root))])
    checkpoint = ctx.lock.parent / "checkpoint.json"
    preserved = checkpoint.read_bytes()
    assert ctx.gate.inspect_authority().phase is Phase.RUNNING
    assert ctx.lock.exists() and not (tmp_path / "forbidden").exists()
    with pytest.raises(Blocked):
        ctx.release()
    with pytest.raises(Blocked):
        ctx.next_trial()
    with pytest.raises(Blocked):
        ExecutionContext(ctx.gate, "home-1").acquire("initial")
    assert checkpoint.read_bytes() == preserved
    for process, _, _ in ctx.children:
        process.join(2)
        assert not process.is_alive() and process.exitcode == 0
    no_ml()
