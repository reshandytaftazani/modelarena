"""R1: Job accounting must see descendants that outlive a direct child (Windows only)."""
from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")

CHILD = (
    "import subprocess, sys\n"
    "sys.stdin.readline()\n"
    "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], creationflags=0x08000000)\n"
    "print(g.pid, flush=True)\n"
)


def _terminate_job(job):
    """Kill every process in the job regardless of parent links (orphans included)."""
    from ctypes import wintypes as w
    from apps.api.workers import admission_windows as win
    if job.handle:
        win._fn(win._dll("kernel32"), "TerminateJobObject", w.BOOL, w.HANDLE, w.UINT)(job.handle, 1)


def _poll_zero(job, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if job.active_processes() == 0:
            return True
        time.sleep(0.1)
    return False


def test_job_counts_descendant_after_direct_child_exit_and_reaches_zero_after_it_stops():
    from apps.api.workers.admission_windows import ProcessJob

    job = ProcessJob()
    child = subprocess.Popen([sys.executable, "-c", CHILD], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, creationflags=0x08000000)
    try:
        # The child blocks on stdin, so assignment precedes any descendant creation.
        job.assign(int(child._handle))
        child.stdin.write("go\n")
        child.stdin.flush()
        child.stdout.readline()  # grandchild pid; its existence is all we need
        child.wait(timeout=10)
        assert child.returncode == 0
        # A venv python is a launcher plus an interpreter, so the exact count is not 1.
        # The invariant: a live descendant keeps the job non-zero after the child exits.
        alive = job.active_processes()
        assert alive >= 1, "descendant outliving the direct child was not counted"
        print(f"\njob active after direct child exit: {alive}")
        _terminate_job(job)
        assert _poll_zero(job), f"job did not reach zero after TerminateJobObject ({job.active_processes()})"
    finally:
        _terminate_job(job)
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)
        child.stdin.close()
        child.stdout.close()
        job.close()


def test_closed_job_never_reads_as_zero():
    from apps.api.workers.admission_windows import ProcessJob, WindowsAdmissionError

    job = ProcessJob()
    job.close()
    with pytest.raises(WindowsAdmissionError):
        job.active_processes()


def test_worker_interpreter_is_in_exact_job_before_go(tmp_path):
    """Observe the real multiprocessing interpreter through its owned handle."""
    import ctypes as c
    from ctypes import wintypes as w
    from apps.api.workers import admission_windows as win
    from apps.api.workers.admission import Phase
    from apps.api.workers.supervisor import WorkerSupervisor
    from tests.admission_support import Marker, context, finish, no_ml, seed_job, tracking_noop
    ctx = context(tmp_path, "supervisor")
    seed_job(ctx.repository)
    observed = []
    def fault(label):
        if label != "registered":
            return
        process, identity, ordinal = ctx.children[-1]
        handle, job = process.sentinel, ctx.jobs[ordinal]
        image = c.create_unicode_buffer(32768)
        size = w.DWORD(len(image))
        win._check(win._fn(win._dll("kernel32"), "QueryFullProcessImageNameW", w.BOOL,
                          w.HANDLE, w.DWORD, w.LPWSTR, c.POINTER(w.DWORD))(handle, 0, image, c.byref(size)))
        # CPython's Windows multiprocessing source explicitly bypasses the venv
        # redirect executable; this must be the actual base interpreter.
        assert os.path.samefile(image.value, sys._base_executable)
        assert win.process_identity(process.pid, held_handle=handle) == identity
        member = w.BOOL()
        win._check(win._fn(win._dll("kernel32"), "IsProcessInJob", w.BOOL, w.HANDLE,
                          w.HANDLE, c.POINTER(w.BOOL))(handle, job.handle, c.byref(member)))
        assert member.value, "held actual interpreter is outside the exact accounting job"
        assert ctx.gate.inspect_authority().phase is Phase.SPAWN_INTENT
        observed.append(identity)
        print(f"held interpreter membership verified before GO: pid={identity.pid}, member={bool(member.value)}")
    ctx._fault = fault
    worker = WorkerSupervisor(ctx.repository, admission_context=ctx, reconcile_tracking=tracking_noop,
        execution_body=Marker(str(tmp_path / "marker"), str(ctx.gate.authority.root)), options={"report_pools": False})
    try:
        worker.run_once()
        assert len(observed) == 1 and worker.child_exit_code == 0
        assert ctx.gate.inspect_authority().phase is Phase.IDLE
    finally:
        for process, _, _ in ctx.children:
            finish(process)
        for job in ctx.jobs.values():
            job.close()
    no_ml()
