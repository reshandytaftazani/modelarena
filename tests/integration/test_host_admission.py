"""Real temporary Win32 objects and <=2 non-training children per test.

No real authority, registry writes, account/session setup or ML imports.
"""
from dataclasses import asdict, replace
import ctypes as c
from ctypes import wintypes as w
import json
import multiprocessing as mp
from pathlib import Path
import secrets
import sys
import threading

import pytest

from apps.api.workers.admission import (Admission, Blocked, Phase, TestAuthority,
    Permit, authorize_child, canonical, digest, wait_for_permit)
from apps.api.workers import admission_windows as win


def receive(channel, seconds=5):
    assert channel.poll(seconds), "test-owned channel deadline"
    return json.loads(channel.recv_bytes(65536))


def send(channel, value):
    channel.send_bytes(canonical(value))


def finish(process, identity):
    process.join(3)
    if process.is_alive():
        assert win.process_identity(process.pid) == identity
        process.terminate()  # multiprocessing holds the owned native process handle.
        process.join(2)
    assert not process.is_alive(), "test-owned child cleanup failed"


def start(target, *args):
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=target, args=(*args, child))
    process.start()
    child.close()
    return process, parent, win.process_identity(process.pid)


def contender(root, marker, channel):
    authority = TestAuthority.open(Path(root))
    gate = Admission.for_test(authority)
    send(channel, "READY")
    assert receive(channel) == "START"
    try:
        owner = gate.reserve("full", authority.parent, authority.boot, authority.interval)
    except Blocked:
        send(channel, "BLOCKED")
    else:
        with Path(marker).open("a") as handle:
            handle.write("ENTER\n")
        send(channel, "WIN")
        assert receive(channel) == "RELEASE"
        gate.release_no_work(owner)
        with Path(marker).open("a") as handle:
            handle.write("EXIT\n")
    assert not {"numpy", "sklearn", "torch", "mlflow"}.intersection(sys.modules)
    channel.close()


def crash_transition(root, point, channel):
    import os
    authority = TestAuthority.open(Path(root))
    gate = Admission.for_test(authority)
    def fault(label):
        if label == point:
            os._exit(71)
    gate._fault = fault
    send(channel, "READY")
    assert receive(channel) == "START"
    gate.reserve("supervisor", authority.parent, authority.boot, authority.interval)


def mutex_holder(name, sid, channel):
    import os
    mutex = win.WindowsMutex(name, sid)
    with mutex:
        send(channel, "HELD")
        assert receive(channel) == "CRASH"
        os._exit(72)


def permit_child(marker, channel):
    try:
        permit = wait_for_permit(channel)
    except Blocked:
        return
    Path(marker).write_text(str(permit.consumed_seq), encoding="utf-8")
    assert not {"numpy", "sklearn", "torch", "mlflow"}.intersection(sys.modules)


def bad_ready_child(channel):
    send(channel, {"kind": "HELLO", "child": asdict(win.process_identity()), "nonce": secrets.token_hex(32)})
    offer = receive(channel)
    offer["permit"]["nonce"] = secrets.token_hex(32)
    send(channel, {"kind": "READY", "permit": offer["permit"]})
    channel.close()


def test_real_process_race_has_one_work_marker_and_one_owner(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    marker = tmp_path / "markers"
    children = [start(contender, str(authority.root), str(marker)) for _ in range(2)]
    try:
        for _, channel, _ in children:
            assert receive(channel) == "READY"
        for _, channel, _ in children:
            send(channel, "START")
        outcomes = [receive(channel) for _, channel, _ in children]
        assert sorted(outcomes) == ["BLOCKED", "WIN"]
        assert marker.read_text().splitlines() == ["ENTER"]
        send(children[outcomes.index("WIN")][1], "RELEASE")
    finally:
        for process, channel, identity in children:
            finish(process, identity)
            channel.close()
    assert marker.read_text().splitlines() == ["ENTER", "EXIT"]
    assert all(process.exitcode == 0 for process, _, _ in children)
    assert Admission.for_test(authority).inspect_authority().phase is Phase.IDLE


@pytest.mark.parametrize("point", ["after_prepare", "before_db_commit", "after_db_commit", "after_witness_commit"])
def test_real_process_death_at_witness_boundaries_retains_blocker(tmp_path, point):
    authority = TestAuthority.create(tmp_path / "authority")
    process, channel, identity = start(crash_transition, str(authority.root), point)
    try:
        assert receive(channel) == "READY"
        send(channel, "START")
        process.join(5)
        assert process.exitcode == 71
    finally:
        finish(process, identity)
        channel.close()
    gate = Admission.for_test(authority)
    with pytest.raises(Blocked):
        gate.reserve("full", authority.parent, authority.boot, authority.interval)


def test_real_abandoned_mutex_never_authorizes_transition(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    # Keep another handle alive so Windows can report abandonment.
    observer = win.WindowsMutex(authority.name, authority.sid)
    process, channel, identity = start(mutex_holder, authority.name, authority.sid)
    try:
        assert receive(channel) == "HELD"
        send(channel, "CRASH")
        process.join(5)
        assert process.exitcode == 72
        with pytest.raises(Blocked, match="MUTEX_ABANDONED"):
            Admission.for_test(authority).inspect_authority()
        # Refusal itself does not modify the clean fixture state.
        assert Admission.for_test(authority).inspect_authority().phase is Phase.IDLE
    finally:
        finish(process, identity)
        channel.close()
        observer.close()


def test_last_mutex_handle_loss_does_not_erase_reservation(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    process, channel, identity = start(crash_transition, str(authority.root), "after_witness_commit")
    try:
        assert receive(channel) == "READY"
        send(channel, "START")
        process.join(5)
        assert process.exitcode == 71
    finally:
        finish(process, identity)
        channel.close()
    assert Admission.for_test(authority).inspect_authority().phase is Phase.RESERVED


def local_spawn(gate, authority):
    owner = gate.reserve("full", authority.parent, authority.boot, authority.interval)
    ready = gate.transition(owner, gate.inspect_authority().seq, Phase.LOCAL_READY,
        local={"job": "fixture", "attempt": "fixture-attempt", "generation": 1, "evidence": digest("local")},
        evidence=digest("local"))
    spawn = gate.transition(owner, ready.seq, Phase.SPAWN_INTENT, evidence=digest("spawn"))
    return owner, spawn


def test_private_permit_starts_marker_only_after_durable_consumption(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    gate = Admission.for_test(authority)
    owner, spawn = local_spawn(gate, authority)
    marker = tmp_path / "work-marker"
    process, channel, identity = start(permit_child, str(marker))
    try:
        assert not marker.exists()
        consumed = authorize_child(gate, owner, channel, identity, spawn.seq, digest("registered"))
        process.join(5)
        assert process.exitcode == 0
        assert int(marker.read_text()) == consumed.consumed_seq
        assert gate.inspect_authority().phase is Phase.RUNNING
        with pytest.raises(Blocked):
            gate.consume(owner, replace(consumed, consumed_seq=None))
        with pytest.raises(Blocked, match="WORK_MAY_EXIST"):
            gate.release_no_work(owner)
    finally:
        finish(process, identity)
        channel.close()


@pytest.mark.parametrize("failure", ["eof", "forged-offer", "wrong-child", "go-before-offer"])
def test_waiting_child_never_marks_work_for_invalid_or_absent_permit(tmp_path, failure):
    marker = tmp_path / "forbidden-work"
    process, channel, identity = start(permit_child, str(marker))
    try:
        hello = receive(channel)
        assert hello["child"] == asdict(identity)
        if failure == "eof":
            channel.close()
        elif failure == "forged-offer":
            send(channel, {"kind": "OFFER", "permit": {"nonce": "invalid"}})
        elif failure == "go-before-offer":
            send(channel, {"kind": "GO", "permit": {}})
        else:
            send(channel, {"kind": "OFFER", "permit": {
                "reservation": secrets.token_hex(32), "generation": 1, "ordinal": 1,
                "attempt": "fixture", "parent": asdict(win.process_identity()),
                "child": asdict(replace(identity, created=identity.created + 1)),
                "nonce": hello["nonce"], "issued_seq": 5, "consumed_seq": None}})
        process.join(5)
        assert process.exitcode == 0
        assert not marker.exists()
    finally:
        finish(process, identity)
        channel.close()


def test_parent_death_after_arm_before_go_leaves_waiting_child_unstarted(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    gate = Admission.for_test(authority)
    owner, spawn = local_spawn(gate, authority)
    marker = tmp_path / "forbidden-work"
    process, channel, identity = start(permit_child, str(marker))
    try:
        hello = receive(channel)
        registered = gate.register_waiting_child(owner, spawn.seq, identity, hello["nonce"], digest("registered"))
        armed = gate.arm(owner, registered.seq, hello["nonce"])
        send(channel, {"kind": "OFFER", "permit": asdict(armed)})
        assert receive(channel)["kind"] == "READY"
        # Simulate loss of the parent's private channel, not a real parent crash.
        channel.close()
        process.join(5)
        assert process.exitcode == 0 and not marker.exists()
        assert gate.inspect_authority().phase is Phase.PERMIT_ARMED
        with pytest.raises(Blocked):
            gate.release_no_work(owner)
    finally:
        finish(process, identity)
        channel.close()


def test_real_mutex_timeout_reentrancy_wrong_thread_and_handle_noninheritance(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    mutex = win.WindowsMutex(authority.name, authority.sid, timeout=0.05)
    other = win.WindowsMutex(authority.name, authority.sid, timeout=0.05)
    errors = []
    try:
        flags = w.DWORD()
        assert win._fn(win._dll("kernel32"), "GetHandleInformation", w.BOOL,
                       w.HANDLE, c.POINTER(w.DWORD))(mutex.handle, c.byref(flags))
        assert not flags.value & 1
        with mutex:
            with pytest.raises(win.WindowsAdmissionError, match="REENTRANT"):
                other.__enter__()
            def wrong_thread():
                for action in (lambda: mutex.__exit__(), lambda: other.__enter__()):
                    try:
                        action()
                    except win.WindowsAdmissionError as error:
                        errors.append(str(error))
            thread = threading.Thread(target=wrong_thread)
            thread.start()
            thread.join(1)
            assert not thread.is_alive()
        assert errors == ["MUTEX_WRONG_THREAD", "MUTEX_BUSY"]
    finally:
        mutex.close()
        other.close()


def test_wrong_type_name_collision_is_not_replaced(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    kernel = win._dll("kernel32")
    event = win._fn(kernel, "CreateEventW", w.HANDLE, c.c_void_p, w.BOOL, w.BOOL, w.LPCWSTR)(
        None, False, False, authority.name)
    assert event
    try:
        with pytest.raises(win.WindowsAdmissionError, match="MUTEX_OPEN"):
            win.WindowsMutex(authority.name, authority.sid)
    finally:
        win._fn(kernel, "CloseHandle", w.BOOL, w.HANDLE)(event)


def test_real_temporary_hardlink_is_rejected(tmp_path):
    source, alias = tmp_path / "source", tmp_path / "alias"
    source.write_bytes(b"fixture")
    alias.hardlink_to(source)
    with pytest.raises(win.WindowsAdmissionError, match="PATH_HARDLINK"):
        with win.pinned_paths((source,)):
            pytest.fail("hardlink accepted")


@pytest.mark.parametrize("access", ["GA", "0x00100000"])
def test_preexisting_mutex_with_wrong_permissions_is_rejected(tmp_path, access):
    authority = TestAuthority.create(tmp_path / "authority")
    descriptor = c.c_void_p()
    adv, kernel = win._dll("advapi32"), win._dll("kernel32")
    sddl = f"D:P(A;;{access};;;{authority.sid})(A;;GA;;;SY)(A;;GA;;;BA)"
    assert win._fn(adv, "ConvertStringSecurityDescriptorToSecurityDescriptorW", w.BOOL,
        w.LPCWSTR, w.DWORD, c.POINTER(c.c_void_p), c.c_void_p)(sddl, 1, c.byref(descriptor), None)
    class Attributes(c.Structure):
        _fields_ = [("length", w.DWORD), ("descriptor", c.c_void_p), ("inherit", w.BOOL)]
    attributes = Attributes(c.sizeof(Attributes), descriptor, False)
    handle = win._fn(kernel, "CreateMutexExW", w.HANDLE, c.POINTER(Attributes),
                     w.LPCWSTR, w.DWORD, w.DWORD)(c.byref(attributes), authority.name, 0, 0x120001)
    win._fn(kernel, "LocalFree", c.c_void_p, c.c_void_p)(descriptor)
    # Creator may fail to request rights denied by the deliberately restrictive ACL.
    if not handle:
        handle = win._fn(kernel, "CreateMutexExW", w.HANDLE, c.c_void_p,
                         w.LPCWSTR, w.DWORD, w.DWORD)(None, authority.name, 0, 0x100000)
    assert handle
    try:
        with pytest.raises(win.WindowsAdmissionError, match="MUTEX_(OPEN|SECURITY)"):
            win.WindowsMutex(authority.name, authority.sid)
    finally:
        win._fn(kernel, "CloseHandle", w.BOOL, w.HANDLE)(handle)


def test_real_crash_hot_journal_is_not_repaired_by_inspection(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    process, channel, identity = start(crash_transition, str(authority.root), "before_db_commit")
    try:
        assert receive(channel) == "READY"
        send(channel, "START")
        process.join(5)
        assert process.exitcode == 71
    finally:
        finish(process, identity)
        channel.close()
    before = {p.name: p.read_bytes() for p in authority.database.parent.iterdir()}
    with pytest.raises(Blocked):
        Admission.for_test(authority).inspect_authority()
    assert before == {p.name: p.read_bytes() for p in authority.database.parent.iterdir()}


def test_forged_ready_does_not_consume_permit_or_free_slot(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    gate = Admission.for_test(authority)
    owner, spawn = local_spawn(gate, authority)
    process, channel, identity = start(bad_ready_child)
    try:
        with pytest.raises(Blocked, match="PERMIT_BINDING"):
            authorize_child(gate, owner, channel, identity, spawn.seq, digest("registered"))
        process.join(5)
        assert process.exitcode == 0
        assert gate.inspect_authority().phase is Phase.PERMIT_ARMED
        with pytest.raises(Blocked):
            gate.release_no_work(owner)
    finally:
        finish(process, identity)
        channel.close()


def test_missing_permit_times_out_without_marker(tmp_path):
    marker = tmp_path / "forbidden-work"
    process, channel, identity = start(permit_child, str(marker))
    try:
        assert receive(channel)["kind"] == "HELLO"
        # Keep the pipe open: this exercises the actual 10-second wait bound.
        process.join(12)
        assert process.exitcode == 0 and not marker.exists()
    finally:
        finish(process, identity)
        channel.close()


def test_native_mutex_wait_times_out_while_other_process_owns_it(tmp_path):
    import time
    authority = TestAuthority.create(tmp_path / "authority")
    observer = win.WindowsMutex(authority.name, authority.sid, timeout=0.05)
    process, channel, identity = start(mutex_holder, authority.name, authority.sid)
    try:
        assert receive(channel) == "HELD"
        started = time.monotonic()
        with pytest.raises(win.WindowsAdmissionError, match="MUTEX_BUSY"):
            observer.__enter__()
        assert time.monotonic() - started < 1
        send(channel, "CRASH")
        process.join(5)
        assert process.exitcode == 72
    finally:
        finish(process, identity)
        channel.close()
        observer.close()


def numeric_ready_child(marker, channel):
    send(channel, {"kind": "HELLO", "child": asdict(win.process_identity()), "nonce": secrets.token_hex(32)})
    offer = receive(channel)
    offer["permit"]["generation"] = True
    send(channel, {"kind": "READY", "permit": offer["permit"]})
    try:
        if receive(channel)["kind"] == "GO":
            Path(marker).write_text("invalid READY authorized work")
    except (EOFError, OSError):
        pass
    finally:
        channel.close()


def test_review_ready_bool_never_consumes_or_marks_work(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    gate = Admission.for_test(authority)
    owner, spawn = local_spawn(gate, authority)
    marker = tmp_path / "invalid-ready-work"
    process, channel, identity = start(numeric_ready_child, str(marker))
    rejected = False
    try:
        try:
            authorize_child(gate, owner, channel, identity, spawn.seq, digest("registered"))
        except Blocked:
            rejected = True
        process.join(5)
        assert process.exitcode == 0
        assert not marker.exists(), "malformed READY caused a work marker"
        assert rejected and gate.inspect_authority().phase is Phase.PERMIT_ARMED
    finally:
        finish(process, identity)
        channel.close()


def test_review_go_numeric_substitution_never_marks_work(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    gate = Admission.for_test(authority)
    owner, spawn = local_spawn(gate, authority)
    marker = tmp_path / "invalid-go-work"
    process, channel, identity = start(permit_child, str(marker))
    try:
        hello = receive(channel)
        registered = gate.register_waiting_child(owner, spawn.seq, identity, hello["nonce"], digest("registered"))
        armed = gate.arm(owner, registered.seq, hello["nonce"])
        send(channel, {"kind": "OFFER", "permit": asdict(armed)})
        assert receive(channel)["kind"] == "READY"
        consumed = gate.consume(owner, armed)
        payload = asdict(consumed)
        payload.update(generation=True, ordinal=True, consumed_seq=float(consumed.consumed_seq))
        send(channel, {"kind": "GO", "permit": payload})
        channel.close()
        process.join(5)
        assert process.exitcode == 0
        assert not marker.exists(), "malformed GO caused a work marker"
        assert gate.inspect_authority().phase is Phase.RUNNING
    finally:
        finish(process, identity)
        channel.close()


def mutate_message(message, path, kind):
    target = message
    for key in path[:-1]:
        target = target[key]
    key = path[-1]
    if kind == "bool":
        target[key] = bool(target[key])
    elif kind == "float":
        target[key] = float(target[key])
    elif kind == "missing":
        del target[key]
    elif kind == "extra":
        target["unexpected"] = 1
    else:
        target[key] = "invalid value"


def malformed_sender(marker, stage, path, kind, channel):
    hello = {"kind": "HELLO", "child": asdict(win.process_identity()), "nonce": secrets.token_hex(32)}
    if stage == "HELLO":
        mutate_message(hello, path, kind)
    send(channel, hello)
    try:
        offer = receive(channel)
        ready = {"kind": "READY", "permit": offer["permit"]}
        if stage == "READY":
            mutate_message(ready, path, kind)
        send(channel, ready)
        if receive(channel)["kind"] == "GO":
            Path(marker).write_text("malformed message caused work")
    except (EOFError, OSError):
        pass
    finally:
        channel.close()


INTEGER_PATHS = [(key,) for key in ("generation", "ordinal", "issued_seq")]
INTEGER_PATHS += [(who, key) for who in ("parent", "child") for key in ("pid", "created", "session")]
MALFORMED_CASES = []
for _stage in ("HELLO", "OFFER", "READY", "GO"):
    _paths = [("child", k) for k in ("pid", "created", "session")] if _stage == "HELLO" else [
        ("permit", *p) for p in INTEGER_PATHS + ([("consumed_seq",)] if _stage == "GO" else [])]
    MALFORMED_CASES.extend((_stage, p, k) for p in _paths for k in ("bool", "float"))
    _root = () if _stage == "HELLO" else ("permit",)
    MALFORMED_CASES.extend([(_stage, (*_root, "nonce"), "missing"),
                           (_stage, (*_root, "nonce"), "extra"),
                           (_stage, (*_root, "nonce"), "invalid")])
    if _stage != "HELLO":
        MALFORMED_CASES.append((_stage, ("permit", "attempt"), "invalid"))


@pytest.mark.parametrize("stage,path,kind", MALFORMED_CASES)
def test_strict_wire_types_never_mark_work(tmp_path, stage, path, kind):
    authority = TestAuthority.create(tmp_path / "authority")
    gate = Admission.for_test(authority)
    owner, spawn = local_spawn(gate, authority)
    marker = tmp_path / "forbidden-marker"
    if stage in {"HELLO", "READY"}:
        process, channel, identity = start(malformed_sender, str(marker), stage, path, kind)
    else:
        process, channel, identity = start(permit_child, str(marker))
    try:
        if stage in {"HELLO", "READY"}:
            with pytest.raises(Blocked):
                authorize_child(gate, owner, channel, identity, spawn.seq, digest("registered"))
            expected = Phase.SPAWN_INTENT if stage == "HELLO" else Phase.PERMIT_ARMED
        else:
            hello = receive(channel)
            registered = gate.register_waiting_child(owner, spawn.seq, identity, hello["nonce"], digest("registered"))
            armed = gate.arm(owner, registered.seq, hello["nonce"])
            offer = {"kind": "OFFER", "permit": asdict(armed)}
            if stage == "OFFER":
                mutate_message(offer, path, kind)
                send(channel, offer)
                expected = Phase.PERMIT_ARMED
            else:
                send(channel, offer)
                assert receive(channel)["kind"] == "READY"
                consumed = gate.consume(owner, armed)
                go = {"kind": "GO", "permit": asdict(consumed)}
                mutate_message(go, path, kind)
                send(channel, go)
                expected = Phase.RUNNING
        process.join(5)
        assert process.exitcode == 0 and not marker.exists()
        assert gate.inspect_authority().phase is expected
    finally:
        channel.close()
        finish(process, identity)


def test_direct_permit_type_substitutions_do_not_consume_or_mark(tmp_path):
    authority = TestAuthority.create(tmp_path / "authority")
    gate = Admission.for_test(authority)
    owner, spawn = local_spawn(gate, authority)
    marker = tmp_path / "forbidden-marker"
    process, channel, identity = start(permit_child, str(marker))
    try:
        hello = receive(channel)
        registered = gate.register_waiting_child(owner, spawn.seq, identity, hello["nonce"], digest("registered"))
        armed = gate.arm(owner, registered.seq, hello["nonce"])
        send(channel, {"kind": "OFFER", "permit": asdict(armed)})
        assert receive(channel)["kind"] == "READY"
        baseline = gate.inspect_authority()
        for path in INTEGER_PATHS:
            for kind in ("bool", "float"):
                payload = {"permit": asdict(armed)}
                mutate_message(payload, ("permit", *path), kind)
                fields = payload["permit"]
                fields["parent"] = win.ProcessIdentity(**fields["parent"])
                fields["child"] = win.ProcessIdentity(**fields["child"])
                with pytest.raises(Blocked, match="PERMIT_BINDING|IDENTITY_UNKNOWN"):
                    gate.consume(owner, Permit(**fields))
                assert gate.inspect_authority() == baseline and not marker.exists()
        channel.close()
        process.join(5)
        assert process.exitcode == 0 and not marker.exists()
    finally:
        channel.close()
        finish(process, identity)
