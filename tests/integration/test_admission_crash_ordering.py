"""Owned-process crashes and private-channel rejection through both drivers."""
from dataclasses import asdict
import ctypes as c
from ctypes import wintypes as w
import json
import hashlib
import multiprocessing as mp
from multiprocessing.reduction import DupHandle
import os
from pathlib import Path
import sqlite3
import time

import pytest

from apps.api.workers.admission import Admission, Blocked, Phase, TestAuthority, canonical
from apps.api.workers.admission_context import ChildChannel, ExecutionContext, fresh_fixture
from apps.api.workers import admission_windows as win
from tests.admission_support import Marker, context, drive, finish, no_ml, setup_role, state


def crash_driver(root, role, point, marker, channel):
    authority = TestAuthority.open(Path(root))
    ctx = setup_role(authority, "home-0", role)
    def fault(label):
        if role == "finalization" and label == "child_exit":
            with ctx.repository._transaction() as db:
                db.execute("UPDATE jobs SET cancel_requested=1 WHERE kind='finalization' AND job_id IN (SELECT refit_job_id FROM finalizations WHERE evaluation_started_at IS NOT NULL)")
        if label == "spawned":
            process, identity, _ = ctx.children[-1]
            channel.send(("HANDLE", DupHandle(process.sentinel, 0x1000 | 0x100000 | 1), asdict(identity)))
            assert channel.poll(5) and channel.recv() == "HELD"
        if label == point or point == getattr(ctx.gate, "_transition_kind", "").lower() + ":" + label:
            os._exit(73)
    ctx._fault = ctx.gate._fault = fault
    channel.send("READY")
    assert channel.poll(5) and channel.recv() == "START"
    if point == "before_reserve":
        os._exit(73)
    ctx.acquire("supervisor" if role in ("cv", "finalization") else role)
    drive(ctx, role, Marker(marker, root))
    raise AssertionError("crash cut was not reached")


def close_owned_handle(handle, identity):
    kernel = win._dll("kernel32")
    wait = win._fn(kernel, "WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)
    try:
        if wait(handle, 3000) == 258:
            assert win.process_identity(identity["pid"], held_handle=handle) == win.ProcessIdentity(**identity)
            win._check(win._fn(kernel, "TerminateProcess", w.BOOL, w.HANDLE, w.UINT)(handle, 74))
            assert wait(handle, 3000) == 0
    finally:
        win._fn(kernel, "CloseHandle", w.BOOL, w.HANDLE)(handle)


CUTS = ["before_reserve", "reserved", "local_intent", "local_commit", "spawn_intent", "spawned",
        "registered", "committed_child_registered", "committed_permit_armed", "committed_permit_consumed",
        "go", "quiescent", "release_intent", "local_confirmed_release_cleanup", "committed_released", "released"]
CUTS += ["child_exit", "local_confirmed_terminal_children", "release_intent:after_prepare",
         "release_intent:after_db_commit", "released:after_prepare", "released:after_db_commit"]


@pytest.mark.parametrize("role", ["cv", "full"])
@pytest.mark.parametrize("point", CUTS)
def test_real_driver_process_death_retains_uncertainty(tmp_path, role, point):
    authority = fresh_fixture(tmp_path / "fixture")
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    marker = tmp_path / "work"
    process = spawn.Process(target=crash_driver, args=(str(authority.root), role, point, str(marker), child))
    process.start()
    child.close()
    handles = []
    try:
        assert parent.poll(5) and parent.recv() == "READY"
        parent.send("START")
        deadline = time.monotonic() + 20
        while process.is_alive() and time.monotonic() < deadline:
            try:
                if parent.poll(0.05):
                    message = parent.recv()
                    assert message[0] == "HANDLE"
                    handles.append((message[1].detach(), message[2]))
                    parent.send("HELD")
            except (EOFError, BrokenPipeError):
                break
        finish(process)
        assert process.exitcode == 73
        for handle, identity in handles:
            close_owned_handle(handle, identity)
        handles.clear()
        gate = Admission.for_test(authority)
        if point in ("before_reserve", "committed_released", "released"):
            assert gate.inspect_authority().phase is Phase.IDLE
            later = ExecutionContext(gate, "home-1").acquire("initial")
            later.release()
        else:
            with pytest.raises(Blocked):
                ExecutionContext(gate, "home-1").acquire("initial")
        if point in CUTS[:10]:
            assert not marker.exists(), "marker before durable consume and GO"
        no_ml()
    finally:
        parent.close()
        finish(process)
        for handle, identity in handles:
            close_owned_handle(handle, identity)


@pytest.mark.parametrize("role,point", [
    ("cv", "local_intent_claim_next"),
    ("cv", "local_commit_claim_next"),
    ("cv", "local_intent_finish_job"),
    ("cv", "local_commit_finish_job"),
    ("full", "local_intent_release_collector"),
    ("full", "collector_lock_unlinked"),
    ("full", "local_commit_release_collector"),
])
def test_operation_specific_crash_cuts(tmp_path, role, point):
    test_real_driver_process_death_retains_uncertainty(tmp_path, role, point)
    home = tmp_path / "fixture" / "home-0"
    with sqlite3.connect(home / "metadata.sqlite3") as db:
        if "claim_next" in point:
            committed = point == "local_commit_claim_next"
            assert db.execute("SELECT state FROM jobs").fetchone()[0] == ("running" if committed else "queued")
            assert db.execute("SELECT count(*) FROM admission_jobs").fetchone()[0] == int(committed)
        elif "finish_job" in point:
            committed = point == "local_commit_finish_job"
            assert db.execute("SELECT state FROM jobs").fetchone()[0] == ("interrupted" if committed else "running")
            assert (db.execute("SELECT owner_token FROM worker_lease").fetchone()[0] is None) == committed
        else:
            committed = point == "local_commit_release_collector"
            assert db.execute("SELECT count(*) FROM collector_admission").fetchone()[0] == int(not committed)
            assert (home / "benchmarks" / "full.lock").exists() == (point == "local_intent_release_collector")


@pytest.mark.parametrize("point", ["external_intent_finalization_terminal",
    "external_local_commit_finalization_terminal", "external_confirmed_finalization_terminal"])
@pytest.mark.parametrize("post_start", [False, True])
def test_finalization_terminal_crash_preserves_durable_boundary(tmp_path, point, post_start):
    from tests.admission_support import seed_finalization
    authority = fresh_fixture(tmp_path / "fixture")
    seed = ExecutionContext(Admission.for_test(authority), "home-0")
    seed_finalization(seed.repository, post_start=post_start)
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    marker = tmp_path / "work"
    process = spawn.Process(target=crash_driver, args=(str(authority.root), "finalization", point, str(marker), child))
    process.start()
    child.close()
    handles = []
    try:
        assert parent.poll(5) and parent.recv() == "READY"
        parent.send("START")
        deadline = time.monotonic() + 20
        while process.is_alive() and time.monotonic() < deadline:
            try:
                if parent.poll(0.05):
                    message = parent.recv()
                    assert message[0] == "HANDLE"
                    handles.append((message[1].detach(), message[2]))
                    parent.send("HELD")
            except (EOFError, BrokenPipeError):
                break
        finish(process)
        assert process.exitcode == 73
        with seed.repository._connection() as db:
            assert db.execute("SELECT state FROM scope_lock_markers").fetchone()[0] == ("consumed" if post_start else "reserved")
            assert db.execute("SELECT count(*) FROM evaluation_authorizations").fetchone()[0] == 0
            job_state = db.execute("SELECT state FROM jobs").fetchone()[0]
            fin_state = db.execute("SELECT state FROM finalizations").fetchone()[0]
            assert job_state == ("running" if "external_intent_" in point else "interrupted")
            assert fin_state == (("evaluating" if post_start else "refitting") if "external_intent_" in point else
                                 ("locked_failed" if post_start else "retryable_pre_evaluation"))
            assert (db.execute("SELECT owner_token FROM worker_lease").fetchone()[0] is not None) == (job_state == "running")
        with pytest.raises(Blocked):
            ExecutionContext(Admission.for_test(authority), "home-1").acquire("initial")
        no_ml()
    finally:
        parent.close()
        finish(process)
        for handle, identity in handles:
            close_owned_handle(handle, identity)


def guarded_child(kind, channel, marker, attempt, mode):
    from apps.api.workers.execute import child_main
    from scripts.benchmark import run_worker
    if mode == "missing":
        channel = None
    elif mode == "wrong_attempt":
        channel.attempt = "wrong-attempt"
    elif mode == "used":
        channel.used = True
    try:
        if kind == "application":
            child_main("job", attempt, {}, "probe", {}, None, admission_channel=channel, work_body=marker)
        else:
            # Benchmark receives its attempt through the private transfer object.
            run_worker(None, admission_channel=channel, work_body=marker)
    except Blocked:
        pass
    no_ml()


class MutatingChannel:
    def __init__(self, channel, mode):
        self.channel, self.mode = channel, mode
    def __getattr__(self, name):
        return getattr(self.channel, name)
    def send_bytes(self, raw):
        value = json.loads(raw)
        if self.mode == "bad_offer" and value["kind"] == "OFFER":
            value["permit"]["ordinal"] = float(value["permit"]["ordinal"])
        if self.mode == "wrong_offer_attempt" and value["kind"] == "OFFER":
            value["permit"]["attempt"] = "wrong-attempt"
        if self.mode == "wrong_offer_nonce" and value["kind"] == "OFFER":
            value["permit"]["nonce"] = "0" * 64
        if self.mode == "stale_offer_generation" and value["kind"] == "OFFER":
            value["permit"]["generation"] += 1
        if self.mode == "wrong_offer_identity" and value["kind"] == "OFFER":
            value["permit"]["child"]["pid"] += 1
        if self.mode == "bad_go" and value["kind"] == "GO":
            value["permit"]["generation"] = True
        self.channel.send_bytes(canonical(value))


@pytest.mark.parametrize("kind", ["application", "benchmark"])
@pytest.mark.parametrize("mode", ["missing", "wrong_attempt", "used", "eof", "bad_offer", "bad_go",
                                  "wrong_offer_attempt", "wrong_offer_nonce", "stale_offer_generation", "wrong_offer_identity"])
def test_actual_child_wrappers_refuse_invalid_authority(tmp_path, kind, mode):
    ctx = context(tmp_path, "full")
    ctx.prepare_self()
    ctx.spawn_intent()
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    marker_path = tmp_path / "forbidden"
    marker = Marker(str(marker_path), str(ctx.gate.authority.root))
    attempt = ctx.owner.reservation
    channel = ChildChannel(child, attempt, purpose="application" if kind == "application" else "benchmark")
    process = spawn.Process(target=guarded_child, args=(kind, channel, marker, attempt, mode))
    process.start()
    child.close()
    ctx.observe_spawn(process)
    try:
        if mode in ("bad_offer", "bad_go", "wrong_offer_attempt", "wrong_offer_nonce", "stale_offer_generation", "wrong_offer_identity") or (kind == "benchmark" and mode == "wrong_attempt"):
            def checkpoint(identity, ordinal):
                from scripts.benchmark import save_benchmark_checkpoint
                path = ctx.lock.parent / "checkpoint.json"
                save_benchmark_checkpoint(path, dict(child=asdict(identity), ordinal=ordinal), admission_context=ctx)
                return str(path), hashlib.sha256(path.read_bytes()).hexdigest()
            try:
                ctx.authorize(process, MutatingChannel(parent, mode), attempt, checkpoint)
            except Blocked:
                pass
        else:
            parent.close()
        finish(process)
        assert process.exitcode == 0
        assert not marker_path.exists()
        assert ctx.gate.inspect_authority().phase is (Phase.RUNNING if mode == "bad_go" or (kind == "benchmark" and mode == "wrong_attempt") else
                                                     Phase.PERMIT_ARMED if mode in ("bad_offer", "wrong_offer_attempt", "wrong_offer_nonce", "stale_offer_generation", "wrong_offer_identity") else Phase.SPAWN_INTENT)
        with pytest.raises(Blocked):
            ctx.release()
    finally:
        parent.close()
        finish(process)


class RecordedChannel(MutatingChannel):
    def __init__(self, channel, mode, frames, replay=None):
        super().__init__(channel, mode)
        self.frames, self.replay = frames, replay

    def send_bytes(self, raw):
        kind = json.loads(raw)["kind"]
        self.frames[kind] = raw
        if self.mode == "replay_" + kind.lower():
            self.channel.send_bytes(self.replay[kind])
        else:
            super().send_bytes(raw)


@pytest.mark.parametrize("role", ["cv", "full"])
@pytest.mark.parametrize("mode", ["wrong_offer_attempt", "wrong_offer_nonce", "stale_offer_generation",
                                   "wrong_offer_identity", "replay_offer", "replay_go"])
def test_shared_drivers_refuse_distinct_binding_and_prior_permit_replay(tmp_path, role, mode):
    authority = fresh_fixture(tmp_path / "fixture")
    previous = setup_role(authority, "home-0", role).acquire("supervisor" if role == "cv" else role)
    captured = {}
    original = previous.authorize
    def capture(process, channel, attempt, checkpoint=None):
        return original(process, RecordedChannel(channel, "record", captured), attempt, checkpoint)
    previous.authorize = capture
    drive(previous, role, Marker(str(tmp_path / "prior-marker"), str(authority.root)))
    assert set(captured) == {"OFFER", "GO"}
    assert previous.gate.inspect_authority().phase is Phase.IDLE
    current = setup_role(authority, "home-0", role).acquire("supervisor" if role == "cv" else role)
    real_authorize = current.authorize
    def altered(process, channel, attempt, checkpoint=None):
        return real_authorize(process, RecordedChannel(channel, mode, {}, captured), attempt, checkpoint)
    current.authorize = altered
    forbidden = tmp_path / "forbidden"
    try:
        try:
            drive(current, role, Marker(str(forbidden), str(authority.root)))
        except Blocked:
            pass
        assert not forbidden.exists()
        prior_permit = json.loads(captured["OFFER"])["permit"]
        assert current.owner.reservation != prior_permit["reservation"]
        assert current.owner.generation > prior_permit["generation"]
        if mode != "replay_go":
            with pytest.raises(Blocked):
                ExecutionContext(current.gate, "home-1").acquire("initial")
    finally:
        for ctx in (previous, current):
            for process, _, _ in ctx.children:
                finish(process)
                assert process.exitcode is not None
    no_ml()
