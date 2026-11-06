"""Actual launcher paths with temporary stores and bounded marker bodies only."""
import argparse
from dataclasses import dataclass, asdict
import multiprocessing as mp
import json
import os
from pathlib import Path
import subprocess
import sys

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
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"], creationflags=0x08000000)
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
    no_ml()


@pytest.mark.parametrize("module,arguments", [
    ("apps.api.workers.runner", ["--once"]),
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
module = importlib.import_module(sys.argv[1])
module.load_settings = lambda: (_ for _ in ()).throw(AssertionError('settings accessed'))
try:
    module.main(sys.argv[2:])
except Blocked as exc:
    assert str(exc) in ('PRODUCTION_UNQUALIFIED', 'PRIVATE_CHANNEL_REQUIRED')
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
                 lambda: child_main("job", "attempt", {}, "probe", {}, None)):
        with pytest.raises(Blocked):
            call()
    assert ctx.gate.inspect_authority().phase is Phase.RESERVED
    ctx.release()
    no_ml()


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
