"""Admission primitives: temporary authority only; no numerical libraries."""
from pathlib import Path
from dataclasses import replace
import json
import hashlib
import os
import shutil
import sqlite3
import sys
import struct

import pytest

from apps.api.workers.admission import (Admission, Blocked, Phase, TestAuthority,
                                       canonical, digest)
from apps.api.workers import admission
from apps.api.workers import admission_windows as windows


def test_one_owner_and_stale_capability_cannot_release(tmp_path: Path):
    authority = TestAuthority.create(tmp_path / "isolated")
    gate = Admission.for_test(authority)
    owner = gate.reserve("supervisor", authority.parent, authority.boot, authority.interval)
    assert gate.inspect_authority().phase is Phase.RESERVED
    with pytest.raises(Blocked, match="OCCUPIED"):
        gate.reserve("full", authority.parent, authority.boot, authority.interval)
    gate.release_no_work(owner)
    other = gate.reserve("initial", authority.parent, authority.boot, authority.interval)
    with pytest.raises(Blocked, match="STALE_OWNER"):
        gate.release_no_work(owner)
    gate.release_no_work(other)


def test_missing_store_never_recreates(tmp_path: Path):
    authority = TestAuthority.create(tmp_path / "isolated")
    authority.database.unlink()
    with pytest.raises(Blocked):
        Admission.for_test(authority).inspect_authority()
    assert not authority.database.exists()


@pytest.fixture
def setup(tmp_path):
    authority = TestAuthority.create(tmp_path / "isolated")
    return authority, Admission.for_test(authority)


def reserve(authority, gate):
    return gate.reserve("full", authority.parent, authority.boot, authority.interval)


def test_canonical_bytes_are_frozen():
    assert canonical({"z": 1, "a": "test"}) == b'{"a":"test","z":1}'
    with pytest.raises(ValueError):
        canonical({"bad": float("nan")})


@pytest.mark.parametrize("point,expected", [
    ("before_prepare", Phase.IDLE),
    ("after_prepare", None),
    ("before_db_commit", None),
    ("after_db_commit", None),
    ("after_witness_commit", Phase.RESERVED),
])
def test_every_witness_cut_point_is_not_assumed_free(setup, point, expected):
    authority, gate = setup
    def fault(label):
        if label == point:
            raise OSError("injected storage interruption")
    gate._fault = fault
    with pytest.raises(Blocked):
        reserve(authority, gate)
    fresh = Admission.for_test(authority)
    if expected is None:
        with pytest.raises(Blocked):
            fresh.inspect_authority()
        with pytest.raises(Blocked):
            reserve(authority, fresh)
    else:
        assert fresh.inspect_authority().phase is expected
        if expected is Phase.RESERVED:
            with pytest.raises(Blocked, match="OCCUPIED"):
                reserve(authority, fresh)


@pytest.mark.parametrize("name", ["authority.json", "test-marker.json", "witness/transitions.log"])
def test_missing_authority_component_blocks_without_recreation(setup, name):
    authority, gate = setup
    path = authority.root / name
    path.unlink()
    with pytest.raises(Blocked):
        gate.inspect_authority()
    assert not path.exists()


def test_whole_fixture_loss_is_not_first_install(setup):
    authority, gate = setup
    # Delete only files from this test-owned temporary authority.
    shutil.rmtree(authority.root)
    with pytest.raises(Blocked):
        gate.inspect_authority()
    assert not authority.root.exists()


@pytest.mark.parametrize("component", ["database", "witness"])
def test_partial_rollback_retains_a_blocker(setup, component):
    authority, gate = setup
    before_db, before_log = authority.database.read_bytes(), authority.witness.read_bytes()
    reserve(authority, gate)
    (authority.database if component == "database" else authority.witness).write_bytes(
        before_db if component == "database" else before_log)
    with pytest.raises(Blocked):
        gate.inspect_authority()


def test_coherent_rollback_is_explicitly_outside_detection(setup):
    authority, gate = setup
    before_db, before_log = authority.database.read_bytes(), authority.witness.read_bytes()
    reserve(authority, gate)
    authority.database.write_bytes(before_db)
    authority.witness.write_bytes(before_log)
    # Same bytes and same file identities: not a detector. Operator must requalify.
    assert gate.inspect_authority().phase is Phase.IDLE


@pytest.mark.parametrize("corruption", [b"\x00", b"\x00\x01\x00\x01", b"not a journal"])
def test_torn_or_oversize_witness_is_never_truncated(setup, corruption):
    authority, gate = setup
    with authority.witness.open("ab") as handle:
        handle.write(corruption)
    before = authority.witness.read_bytes()
    with pytest.raises(Blocked):
        gate.inspect_authority()
    assert authority.witness.read_bytes() == before


def test_database_replacement_even_with_same_bytes_blocks(setup):
    authority, gate = setup
    copy = authority.database.with_suffix(".copy")
    copy.write_bytes(authority.database.read_bytes())
    authority.database.unlink()
    copy.rename(authority.database)
    with pytest.raises(Blocked, match="FILE_ID_CHANGED"):
        gate.inspect_authority()


@pytest.mark.parametrize("sql", ["PRAGMA user_version=99", "ALTER TABLE slot ADD COLUMN hidden TEXT",
                                "CREATE TABLE unexpected(x TEXT)",
                                "UPDATE slot SET data='{}'", "UPDATE authority SET state_hash='bad'"])
def test_schema_or_state_corruption_fails_closed(setup, sql):
    authority, gate = setup
    with sqlite3.connect(authority.database) as db:
        db.execute(sql)
    before = authority.database.read_bytes()
    with pytest.raises(Blocked):
        gate.inspect_authority()
    assert authority.database.read_bytes() == before


def test_unknown_home_and_unknown_identity_are_refused(setup):
    authority, gate = setup
    with pytest.raises(Blocked, match="HOME_UNKNOWN"):
        gate.reserve("full", authority.parent, authority.boot, authority.interval, home="other")
    with pytest.raises(Blocked, match="IDENTITY_UNKNOWN"):
        gate.reserve("full", replace(authority.parent, created=authority.parent.created + 1),
                     authority.boot, authority.interval)
    assert gate.inspect_authority().phase is Phase.IDLE


def test_no_secret_tokens_are_persisted_or_in_reprs(setup):
    authority, gate = setup
    owner = reserve(authority, gate)
    assert owner.token not in repr(owner)
    assert owner.token.encode() not in authority.database.read_bytes()
    assert owner.token.encode() not in authority.witness.read_bytes()


def test_compare_and_swap_and_illegal_transition(setup):
    authority, gate = setup
    owner = reserve(authority, gate)
    snap = gate.inspect_authority()
    with pytest.raises(Blocked, match="STALE_SEQUENCE"):
        gate.transition(owner, snap.seq - 1, Phase.BLOCKED, evidence=digest("reason"))
    with pytest.raises(Blocked, match="TRANSITION_REFUSED"):
        gate.transition(owner, snap.seq, Phase.RUNNING, evidence=digest("reason"))
    assert gate.inspect_authority() == snap
    gate.transition(owner, snap.seq, Phase.BLOCKED, evidence=digest("unknown"))
    with pytest.raises(Blocked, match="WORK_MAY_EXIST"):
        gate.release_no_work(owner)


def test_local_claim_and_spawn_intent_cannot_be_released_as_no_work(setup):
    authority, gate = setup
    owner = reserve(authority, gate)
    local = {"job": "fixture-job", "attempt": "fixture-attempt", "generation": 1, "evidence": digest("local")}
    ready = gate.transition(owner, gate.inspect_authority().seq, Phase.LOCAL_READY,
                            local=local, evidence=digest("local"))
    with pytest.raises(Blocked, match="LOCAL_CLEANUP_UNVERIFIED"):
        gate.release_no_work(owner)
    gate.transition(owner, ready.seq, Phase.SPAWN_INTENT, evidence=digest("spawn"))
    with pytest.raises(Blocked, match="WORK_MAY_EXIST"):
        gate.release_no_work(owner)


@pytest.mark.parametrize("point", ["after_prepare", "after_db_commit", "after_witness_commit"])
def test_release_crashes_do_not_admit_another_owner(setup, point):
    authority, gate = setup
    owner = reserve(authority, gate)
    def fault(label):
        if label == point:
            raise OSError("release interrupted")
    gate._fault = fault
    with pytest.raises(Blocked):
        gate.release_no_work(owner)
    with pytest.raises(Blocked):
        reserve(authority, Admission.for_test(authority))


def test_capacity_and_disk_headroom_refuse_before_prepare(setup, monkeypatch):
    authority, gate = setup
    before = authority.witness.read_bytes()
    monkeypatch.setattr(admission, "ADMISSION_LIMIT", len(before) + 4095)
    with pytest.raises(Blocked, match="JOURNAL_CAPACITY"):
        reserve(authority, gate)
    assert authority.witness.read_bytes() == before
    monkeypatch.setattr(admission, "ADMISSION_LIMIT", 31 * 1024 * 1024)
    monkeypatch.setattr(admission.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 1})())
    with pytest.raises(Blocked, match="JOURNAL_CAPACITY"):
        reserve(authority, gate)
    assert authority.witness.read_bytes() == before


def test_read_only_inspection_does_not_mutate_fixture(setup):
    authority, gate = setup
    before = (authority.database.read_bytes(), authority.witness.read_bytes())
    assert gate.inspect_recovery().phase is Phase.IDLE
    assert before == (authority.database.read_bytes(), authority.witness.read_bytes())


def test_production_has_no_test_parameter_or_runtime_store_access(monkeypatch):
    # P1 cannot become a production launcher even with valid test fixtures.
    with pytest.raises(TypeError):
        Admission.for_production(authority="not accepted")
    gate = Admission.for_production()
    with pytest.raises(Blocked, match="PRODUCTION_UNQUALIFIED"):
        gate.inspect_authority()
    monkeypatch.setattr(windows.os, "name", "posix")
    with pytest.raises(windows.WindowsAdmissionError, match="UNSUPPORTED_PLATFORM"):
        Admission.for_production()


def test_test_factory_refuses_existing_or_non_temporary_authority(setup):
    authority, _ = setup
    with pytest.raises(FileExistsError):
        TestAuthority.create(authority.root)
    with pytest.raises(Blocked, match="TEST_ROOT_NOT_ISOLATED"):
        TestAuthority.create(Path.cwd() / "must-not-create")


def test_fsync_failure_leaves_uncertainty(setup, monkeypatch):
    authority, gate = setup
    def fail(_):
        raise OSError("injected fsync failure")
    monkeypatch.setattr(admission.os, "fsync", fail)
    with pytest.raises(Blocked):
        reserve(authority, gate)
    with pytest.raises(Blocked):
        gate.inspect_authority()


def test_no_ml_dependencies_imported():
    assert not {"numpy", "sklearn", "torch", "mlflow"}.intersection(sys.modules)


def test_operation_insertion_order_cannot_change_state_hash(setup, monkeypatch):
    authority, gate = setup
    owner = reserve(authority, gate)
    values = iter(["f" * 64, "e" * 64, "1" * 64, "2" * 64])
    monkeypatch.setattr(admission.secrets, "token_hex", lambda _: next(values))
    ready = gate.transition(owner, gate.inspect_authority().seq, Phase.LOCAL_READY,
        local={"job": "fixture", "attempt": "attempt", "generation": 1, "evidence": digest("local")},
        evidence=digest("local"))
    gate.transition(owner, ready.seq, Phase.SPAWN_INTENT, evidence=digest("spawn"))
    assert gate.inspect_authority().phase is Phase.SPAWN_INTENT


@pytest.mark.parametrize("field,value", [("generation", -1), ("generation", True),
                                        ("attempt", ""), ("job", "x" * 129)])
def test_local_binding_is_bounded_and_typed_before_any_write(setup, field, value):
    authority, gate = setup
    owner = reserve(authority, gate)
    snapshot = gate.inspect_authority()
    local = {"job": "fixture", "attempt": "attempt", "generation": 1, "evidence": digest("local")}
    local[field] = value
    with pytest.raises(Blocked, match="LOCAL_UNKNOWN"):
        gate.transition(owner, snapshot.seq, Phase.LOCAL_READY, local=local, evidence=digest("local"))
    assert gate.inspect_authority() == snapshot


def test_witness_hashes_and_sql_head_are_independently_recomputed(setup):
    authority, gate = setup
    reserve(authority, gate)
    manifest = json.loads((authority.root / "authority.json").read_bytes())
    previous = hashlib.sha256(bytes.fromhex(manifest["seed"])).hexdigest()
    blob, offset, records = authority.witness.read_bytes(), 0, []
    while offset < len(blob):
        length = struct.unpack(">I", blob[offset:offset + 4])[0]
        item = json.loads(blob[offset + 4:offset + 4 + length])
        assert item["body"]["previous"] == previous
        body = json.dumps(item["body"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        assert hashlib.sha256(body).hexdigest() == item["hash"]
        previous = item["hash"]
        records.append(item["body"]["record"])
        offset += 4 + length
    with sqlite3.connect(authority.database) as db:
        assert db.execute("SELECT witness_head FROM authority").fetchone()[0] == previous
        for index, (data, event_hash) in enumerate(db.execute("SELECT data,hash FROM events ORDER BY seq")):
            assert hashlib.sha256(data.encode()).hexdigest() == event_hash
            assert records[2 * index]["event_hash"] == event_hash


def test_review_sqlite_write_budget_refuses_before_prepare(setup, monkeypatch):
    authority, gate = setup
    before = (authority.database.read_bytes(), authority.witness.read_bytes())
    monkeypatch.setattr(admission.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 16 * 1024 * 1024 + 4096})())
    with pytest.raises(Blocked):
        reserve(authority, gate)
    assert before == (authority.database.read_bytes(), authority.witness.read_bytes())


@pytest.mark.parametrize("history", [0, 12])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_projected_disk_boundary_initial_and_accumulated(setup, monkeypatch, history, delta):
    authority, gate = setup
    for _ in range(history):
        gate.release_no_work(reserve(authority, gate))
    before = (authority.database.read_bytes(), authority.witness.read_bytes())
    captured = []
    original = admission._disk_budget
    def project(*args):
        budget = original(*args)
        captured.append(budget)
        return budget
    monkeypatch.setattr(admission, "_disk_budget", project)
    monkeypatch.setattr(admission.shutil, "disk_usage", lambda _: type("Usage", (), {
        "free": captured[-1].required_free + delta})())
    if delta <= 0:
        with pytest.raises(Blocked, match="JOURNAL_CAPACITY"):
            reserve(authority, gate)
        assert before == (authority.database.read_bytes(), authority.witness.read_bytes())
    else:
        observed = []
        def measure(label):
            if label == "before_db_commit":
                budget = captured[-1]
                journal = Path(str(authority.database) + "-journal")
                assert journal.stat().st_size <= budget.journal_bytes
                assert authority.database.stat().st_size <= budget.database_bytes
                observed.append(True)
        gate._fault = measure
        owner = reserve(authority, gate)
        assert observed and gate.inspect_authority().phase is Phase.RESERVED
        assert owner.generation > 0
    assert captured[-1].journal_bytes > 4096
    assert captured[-1].required_free > admission.DISK_MARGIN + 4096


@pytest.mark.parametrize("extra,expected", [(4095, Phase.RESERVED), (4096, Phase.RELEASING)])
def test_cleanup_journal_exhaustion_never_releases_ownership(setup, monkeypatch, extra, expected):
    authority, gate = setup
    owner = reserve(authority, gate)
    monkeypatch.setattr(admission, "ADMISSION_LIMIT", authority.witness.stat().st_size)
    monkeypatch.setattr(admission, "JOURNAL_LIMIT", authority.witness.stat().st_size + extra)
    with pytest.raises(Blocked, match="JOURNAL_CAPACITY"):
        gate.release_no_work(owner)
    assert gate.inspect_authority().phase is expected
    with pytest.raises(Blocked):
        reserve(authority, gate)


def test_cleanup_uses_reserved_witness_space_but_still_checks_disk(setup, monkeypatch):
    authority, gate = setup
    owner = reserve(authority, gate)
    monkeypatch.setattr(admission, "ADMISSION_LIMIT", authority.witness.stat().st_size)
    before = (authority.database.read_bytes(), authority.witness.read_bytes())
    monkeypatch.setattr(admission.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 1})())
    with pytest.raises(Blocked):
        gate.release_no_work(owner)
    assert before == (authority.database.read_bytes(), authority.witness.read_bytes())
    monkeypatch.undo()
    # Cleanup is permitted by the real remaining witness reserve, not a forced reset.
    monkeypatch.setattr(admission, "ADMISSION_LIMIT", authority.witness.stat().st_size)
    assert gate.release_no_work(owner).phase is Phase.IDLE


@pytest.mark.parametrize("point", ["sqlite_full", "prepare_partial", "commit_write"])
def test_space_loss_after_preflight_retains_blocker(setup, monkeypatch, point):
    authority, gate = setup
    if point == "sqlite_full":
        original = admission._save
        def full(db, state, head, event, observe=None):
            original(db, state, head, event, observe)
            # The projection is in memory. Only the real fixture writer gets a
            # lowered cap to force actual SQLITE_FULL without filling the disk.
            if db.execute("PRAGMA database_list").fetchone()[2]:
                pages = db.execute("PRAGMA page_count").fetchone()[0]
                size = db.execute("PRAGMA page_size").fetchone()[0]
                db.execute(f"PRAGMA max_page_count={pages}")
                try:
                    db.execute("INSERT INTO operations VALUES (?,?)", ("f" * 64, "x" * ((pages + 1) * size)))
                except sqlite3.OperationalError as error:
                    assert error.sqlite_errorcode == sqlite3.SQLITE_FULL
                    raise
                pytest.fail("expected actual SQLITE_FULL")
        monkeypatch.setattr(admission, "_save", full)
    else:
        original = admission._append
        calls = []
        def full(path, data):
            calls.append(True)
            if point == "prepare_partial":
                original(path, data[:8])
                raise OSError("injected ENOSPC after partial append")
            if len(calls) == 2:
                raise OSError("injected ENOSPC on COMMIT append")
            original(path, data)
        monkeypatch.setattr(admission, "_append", full)
    with pytest.raises(Blocked):
        reserve(authority, gate)
    with pytest.raises(Blocked):
        Admission.for_test(authority).inspect_authority()
    with pytest.raises(Blocked):
        reserve(authority, Admission.for_test(authority))
