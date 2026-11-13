"""Witnessed P1 primitives and fresh-only P2 host history.

Only an explicit temporary TestAuthority can run this engine in P1. Production
admission remains closed until boot/bootstrap qualification in later phases.
"""
from __future__ import annotations

from contextlib import contextmanager, closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
import hmac
import json
import logging
import os
import re
from pathlib import Path
import secrets
import shutil
import sqlite3
import struct
import tempfile
import time
from typing import Callable, Iterator, TypedDict
import uuid

from . import admission_windows as windows
from .admission_windows import (FileIdentity, ProcessIdentity, WindowsAdmissionError,
                                WindowsMutex, allocation_unit, pinned_paths, process_identity, require_windows)

logger = logging.getLogger(__name__)
GLOBAL_MUTEX = "Global\\ModelArena.Admission.Transition.v1"
MAX_FRAME = 65536
JOURNAL_LIMIT = 32 * 1024 * 1024
ADMISSION_LIMIT = 31 * 1024 * 1024
DISK_MARGIN = 16 * 1024 * 1024


class Blocked(RuntimeError):
    """Allowlisted reason only: never includes capabilities or private data."""


class LocalBinding(TypedDict):
    job: str
    attempt: str
    generation: int
    evidence: str


class Phase(StrEnum):
    IDLE = "IDLE"
    RESERVED = "RESERVED"
    LOCAL_READY = "LOCAL_READY"
    SPAWN_INTENT = "SPAWN_INTENT"
    CHILD_WAIT = "CHILD_WAIT"
    PERMIT_ARMED = "PERMIT_ARMED"
    RUNNING = "RUNNING"
    QUIESCENT = "QUIESCENT"
    RELEASING = "RELEASING"
    BLOCKED = "BLOCKED"
    RECOVERY_HELD = "RECOVERY_HELD"


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def _secret_hash(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise Blocked("INVALID_CAPABILITY")
    try:
        bytes.fromhex(value)
    except ValueError:
        raise Blocked("INVALID_CAPABILITY") from None
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def _hex(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _label(value: object) -> bool:
    return (isinstance(value, str) and 1 <= len(value) <= 128
            and all(c.isascii() and (c.isalnum() or c in "_-.") for c in value))


def _file_id(value: dict) -> bool:
    return (isinstance(value, dict) and set(value) == {"volume", "file_id"}
            and type(value["volume"]) is int and 0 <= value["volume"] < 2**64
            and isinstance(value["file_id"], str) and len(value["file_id"]) == 32
            and all(c in "0123456789abcdef" for c in value["file_id"]))


def _identity(value: dict) -> None:
    if (set(value) != {"pid", "created", "sid", "session"}
            or type(value["pid"]) is not int or value["pid"] <= 0
            or type(value["created"]) is not int or value["created"] <= 0
            or type(value["session"]) is not int or value["session"] < 0
            or not isinstance(value["sid"], str) or not value["sid"].startswith("S-1-")
            or len(value["sid"]) > 184):
        raise Blocked("IDENTITY_UNKNOWN")


@dataclass(frozen=True)
class Owner:
    reservation: str
    generation: int
    token: str = field(repr=False)
    identity: ProcessIdentity


@dataclass(frozen=True)
class Snapshot:
    phase: Phase
    generation: int
    seq: int
    state_hash: str
    reservation: str | None


@dataclass(frozen=True)
class Permit:
    reservation: str
    generation: int
    ordinal: int
    attempt: str
    parent: ProcessIdentity
    child: ProcessIdentity
    nonce: str = field(repr=False)
    issued_seq: int
    consumed_seq: int | None = None


def _parse_permit(payload: object, *, consumed: bool) -> Permit:
    """Validate the wire schema before Python's numeric-coercing equality."""
    expected = {"reservation", "generation", "ordinal", "attempt", "parent", "child",
                "nonce", "issued_seq", "consumed_seq"}
    if type(payload) is not dict or set(payload) != expected:
        raise Blocked("PERMIT_BINDING")
    for key in ("generation", "ordinal", "issued_seq"):
        if type(payload[key]) is not int or payload[key] < 1:
            raise Blocked("PERMIT_BINDING")
    if consumed:
        if (type(payload["consumed_seq"]) is not int
                or payload["consumed_seq"] != payload["issued_seq"] + 1):
            raise Blocked("PERMIT_BINDING")
    elif payload["consumed_seq"] is not None:
        raise Blocked("PERMIT_BINDING")
    if not _hex(payload["reservation"]) or not _hex(payload["nonce"]) or not _label(payload["attempt"]):
        raise Blocked("PERMIT_BINDING")
    for key in ("parent", "child"):
        if type(payload[key]) is not dict:
            raise Blocked("PERMIT_BINDING")
        _identity(payload[key])
    return Permit(**{**payload, "parent": ProcessIdentity(**payload["parent"]),
                     "child": ProcessIdentity(**payload["child"])})


def _frame(record: dict, previous: str) -> tuple[bytes, str]:
    body = canonical({"previous": previous, "record": record})
    head = hashlib.sha256(body).hexdigest()
    payload = canonical({"body": json.loads(body), "hash": head})
    if len(payload) > MAX_FRAME:
        raise Blocked("JOURNAL_FRAME_LIMIT")
    return struct.pack(">I", len(payload)) + payload, head


def _scan(path: Path, seed: str) -> tuple[list[dict], str]:
    if path.stat().st_size > JOURNAL_LIMIT:
        raise Blocked("JOURNAL_CAPACITY")
    previous = hashlib.sha256(bytes.fromhex(seed)).hexdigest()
    records = []
    with path.open("rb") as handle:
        while prefix := handle.read(4):
            if len(prefix) != 4:
                raise Blocked("TRANSITION_UNCERTAIN")
            length = struct.unpack(">I", prefix)[0]
            if not 0 < length <= MAX_FRAME:
                raise Blocked("TRANSITION_UNCERTAIN")
            raw = handle.read(length)
            if len(raw) != length:
                raise Blocked("TRANSITION_UNCERTAIN")
            item = json.loads(raw)
            if (set(item) != {"body", "hash"} or set(item["body"]) != {"previous", "record"}
                    or item["body"]["previous"] != previous
                    or digest(item["body"]) != item["hash"] or canonical(item) != raw):
                raise Blocked("TRANSITION_UNCERTAIN")
            record = item["body"]["record"]
            if record.get("kind") == "COMMIT" and record.get("prepare") != previous:
                raise Blocked("TRANSITION_UNCERTAIN")
            previous = item["hash"]
            records.append(record)
    return records, previous


def _append(path: Path, data: bytes) -> None:
    with path.open("ab", buffering=0) as handle:
        if handle.write(data) != len(data):
            raise Blocked("WITNESS_WRITE")
        os.fsync(handle.fileno())


_SCHEMA = {
    "authority": ("singleton", "data", "state_hash", "witness_head"),
    "slot": ("singleton", "data"),
    "homes": ("id", "data"),
    "children": ("ordinal", "data"),
    "operations": ("id", "data"),
    "events": ("seq", "data", "hash"),
}


def _schema(db: sqlite3.Connection) -> None:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version not in (1, 2):
        raise Blocked("SCHEMA_UNKNOWN")
    actual = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if actual != set(_SCHEMA) or db.execute("SELECT 1 FROM sqlite_master WHERE type IN ('trigger','view')").fetchone():
        raise Blocked("SCHEMA_UNKNOWN")
    for table, columns in _SCHEMA.items():
        if table == "children" and version == 2:
            columns = ("reservation", "ordinal", "data")
        if tuple(r[1] for r in db.execute(f"PRAGMA table_info({table})")) != columns:
            raise Blocked("SCHEMA_UNKNOWN")
    if version == 2:
        keys = [(r[1], r[2], r[3], r[5]) for r in db.execute("PRAGMA table_info(children)")]
        if keys != [("reservation", "TEXT", 1, 1), ("ordinal", "INTEGER", 1, 2), ("data", "TEXT", 1, 0)]:
            raise Blocked("SCHEMA_UNKNOWN")
        if any(not r[5] for r in db.execute("PRAGMA table_list") if r[1] in _SCHEMA):
            raise Blocked("SCHEMA_UNKNOWN")


def _connect(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    # Existing-only; even a missing fixture must never be initialized here.
    db = sqlite3.connect(path.as_uri() + ("?mode=ro" if readonly else "?mode=rw"), uri=True, timeout=0.5)
    try:
        _schema(db)
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise Blocked("STORE_CORRUPT")
        if db.execute("PRAGMA journal_mode").fetchone()[0].lower() != "delete":
            raise Blocked("STORE_PRAGMA")
        db.execute("PRAGMA synchronous=EXTRA")
        db.execute("PRAGMA foreign_keys=ON")
        if (db.execute("PRAGMA synchronous").fetchone()[0] != 3
                or db.execute("PRAGMA foreign_keys").fetchone()[0] != 1):
            raise Blocked("STORE_PRAGMA")
        return db
    except BaseException:
        db.close()
        raise


def _load(db: sqlite3.Connection) -> tuple[dict, str, str]:
    rows = db.execute("SELECT data,state_hash,witness_head FROM authority WHERE singleton=1").fetchall()
    slots = db.execute("SELECT data FROM slot WHERE singleton=1").fetchall()
    if (len(rows) != 1 or len(slots) != 1
            or db.execute("SELECT count(*) FROM authority").fetchone()[0] != 1
            or db.execute("SELECT count(*) FROM slot").fetchone()[0] != 1):
        raise Blocked("STATE_INVALID")
    return {
        "authority": json.loads(rows[0][0]), "slot": json.loads(slots[0][0]),
        **{table: [json.loads(r[0]) for r in db.execute(f"SELECT data FROM {table} ORDER BY {key}")]
           for table, key in (("homes", "id"), ("children", "reservation,ordinal" if db.execute("PRAGMA user_version").fetchone()[0] == 2 else "ordinal"), ("operations", "id"))},
    }, rows[0][1], rows[0][2]


def _save(db: sqlite3.Connection, state: dict, head: str, event: dict,
          observe: Callable[[], None] | None = None) -> None:
    def write(sql, values=()):
        db.execute(sql, values)
        if observe is not None:
            observe()
    write("UPDATE authority SET data=?,state_hash=?,witness_head=? WHERE singleton=1",
               (canonical(state["authority"]).decode(), digest(state), head))
    write("UPDATE slot SET data=? WHERE singleton=1", (canonical(state["slot"]).decode(),))
    for table, key in (("homes", "id"), ("children", "ordinal"), ("operations", "id")):
        write(f"DELETE FROM {table}")
        for row in state[table]:
            if table == "children" and state["authority"]["schema"] == 2:
                write("INSERT INTO children VALUES (?,?,?)", (row["reservation"], row["ordinal"], canonical(row).decode()))
            else:
                write(f"INSERT INTO {table} VALUES (?,?)", (row[key], canonical(row).decode()))
    write("INSERT INTO events VALUES (?,?,?)", (event["seq"], canonical(event).decode(), digest(event)))


@dataclass(frozen=True)
class DiskBudget:
    page_cap: int
    page_size: int
    journal_bytes: int
    database_bytes: int
    witness_bytes: int
    sidecar_bytes: int

    @property
    def required_free(self) -> int:
        return (self.journal_bytes + self.database_bytes + self.witness_bytes
                + self.sidecar_bytes + DISK_MARGIN)


def _disk_budget(db: sqlite3.Connection, state: dict, head: str, event: dict,
                 witness_bytes: int, unit: int) -> DiskBudget:
    """Project exact SQL in memory, then fund a deliberately larger page ceiling.

    DELETE journal: each original page may need its image, 8-byte record and
    a sector-padded header. Budget one header per original page plus a final
    header (far more than normal). No attached DB, savepoint, WAL or disk temp.
    Full capped DB image is funded, not just predicted growth; max_page_count
    constrains the real writer. Allocation padding and 16 MiB remain extra.
    """
    pages = db.execute("PRAGMA page_count").fetchone()[0]
    size = db.execute("PRAGMA page_size").fetchone()[0]
    if size < 512 or size > 65536 or size & (size - 1):
        raise Blocked("STORE_PRAGMA")
    peak = pages
    memory = sqlite3.connect(":memory:")
    try:
        db.backup(memory)
        memory.execute("PRAGMA temp_store=MEMORY")
        def observe():
            nonlocal peak
            peak = max(peak, memory.execute("PRAGMA page_count").fetchone()[0])
        _save(memory, state, head, event, observe)
    finally:
        memory.close()
    # Covers simultaneous old/new layouts and 16 spare b-tree pages. Real SQL
    # cannot exceed this cap; hitting it is a failed transition, never admission.
    cap = pages + peak + 16
    sector = max(65536, unit)
    rounded = lambda n: ((n + unit - 1) // unit) * unit
    return DiskBudget(cap, size, rounded(pages * (size + 8 + sector) + sector),
                      rounded(cap * size), rounded(witness_bytes) + unit, 2 * unit)


def _validate(state: dict, manifest: dict) -> None:
    if manifest["format"] == 2:
        _validate_v2(state, manifest)
        return
    _validate_state_v1(state, manifest["installation"], manifest["sid"], digest(manifest))


def _validate_state_v1(state: dict, installation: str, sid: str, manifest_hash: str) -> None:
    a, s = state["authority"], state["slot"]
    if (set(a) != {"schema", "protocol", "installation", "manifest_hash", "sid", "seq", "txid", "generation"}
            or type(a["schema"]) is not int or a["schema"] != 1
            or type(a["protocol"]) is not int or a["protocol"] != 1
            or a["installation"] != installation
            or a["manifest_hash"] != manifest_hash or a["sid"] != sid
            or type(a["seq"]) is not int or a["seq"] < 0
            or type(a["generation"]) is not int or a["generation"] < 0 or not _hex(a["txid"])):
        raise Blocked("STATE_INVALID")
    expected = {"phase", "owner_hash", "reservation", "generation", "role", "parent", "boot", "interval",
                "home", "local", "ordinal", "reason"}
    if set(s) != expected or s["generation"] != a["generation"]:
        raise Blocked("STATE_INVALID")
    phase = Phase(s["phase"])
    if type(s["ordinal"]) is not int or s["ordinal"] < 0:
        raise Blocked("STATE_INVALID")
    if phase is Phase.IDLE:
        if any(s[k] is not None for k in ("owner_hash", "reservation", "role", "parent", "boot", "interval", "home", "local")):
            raise Blocked("STATE_INVALID")
    else:
        if (not _hex(s["owner_hash"]) or not _hex(s["reservation"])
                or s["role"] not in {"supervisor", "full", "initial", "seeds"}
                or not _hex(s["boot"]) or not _hex(s["interval"])):
            raise Blocked("STATE_INVALID")
        _identity(s["parent"])
        if s["parent"]["sid"] != a["sid"]:
            raise Blocked("STATE_INVALID")
    homes = set()
    if len(state["homes"]) > 256 or len(state["children"]) > 1 or len(state["operations"]) > 10000:
        raise Blocked("STATE_INVALID")
    for home in state["homes"]:
        if (set(home) != {"id", "path", "identity", "schema", "protocol", "status", "generation", "evidence"}
                or home["status"] not in {"ready", "pending", "blocked"}
                or home["protocol"] != 1 or not _hex(home["evidence"])
                or not _label(home["id"]) or not _file_id(home["identity"])
                or not isinstance(home["path"], str) or not 1 <= len(home["path"]) <= 32768
                or type(home["schema"]) is not int or home["schema"] < 1
                or type(home["generation"]) is not int or home["generation"] < 0):
            raise Blocked("HOME_UNKNOWN")
        if home["id"] in homes:
            raise Blocked("HOME_UNKNOWN")
        homes.add(home["id"])
    if phase is not Phase.IDLE and s["home"] not in homes:
        raise Blocked("HOME_UNKNOWN")
    if s["local"] is not None and (set(s["local"]) != {"attempt", "job", "generation", "evidence"}
                                   or not _hex(s["local"]["evidence"])
                                   or type(s["local"]["generation"]) is not int
                                   or s["local"]["generation"] < 0
                                   or not _label(s["local"]["attempt"]) or not _label(s["local"]["job"])):
        raise Blocked("LOCAL_UNKNOWN")
    if phase in {Phase.LOCAL_READY, Phase.SPAWN_INTENT, Phase.CHILD_WAIT, Phase.PERMIT_ARMED,
                  Phase.RUNNING, Phase.QUIESCENT} and s["local"] is None:
        raise Blocked("LOCAL_UNKNOWN")
    active = 0
    for child in state["children"]:
        if (set(child) != {"ordinal", "reservation", "identity", "boot", "attempt", "nonce_hash", "phase",
                          "issued_seq", "consumed_seq", "exit_evidence"}
                or child["phase"] not in {"waiting", "armed", "consumed", "exited", "uncertain"}
                or not _hex(child["nonce_hash"]) or not _hex(child["boot"])):
            raise Blocked("CHILD_UNKNOWN")
        _identity(child["identity"])
        if (child["reservation"] != s["reservation"] or child["ordinal"] != s["ordinal"]
                or child["boot"] != s["boot"] or s["local"] is None
                or child["attempt"] != s["local"]["attempt"]
                or child["identity"]["sid"] != a["sid"]):
            raise Blocked("CHILD_UNKNOWN")
        active += child["phase"] != "exited"
    if active > 1 or (phase is Phase.IDLE and active):
        raise Blocked("CHILD_UNKNOWN")
    phases = {Phase.CHILD_WAIT: "waiting", Phase.PERMIT_ARMED: "armed", Phase.RUNNING: "consumed"}
    if phase in phases and (len(state["children"]) != 1 or state["children"][0]["phase"] != phases[phase]):
        raise Blocked("CHILD_UNKNOWN")
    for operation in state["operations"]:
        if (set(operation) != {"id", "kind", "owner_hash", "target", "generation", "intent_seq",
                              "before", "after", "local_before", "local_after", "status", "evidence"}
                or operation["status"] not in {"intent", "applied", "finished", "blocked"}
                or not _hex(operation["evidence"])):
            raise Blocked("OPERATION_UNKNOWN")


def _validate_v2(state: dict, manifest: dict) -> None:
    """Validate retained history, then apply the unchanged v1 active-slot rules."""
    _validate_state_v2(state, manifest["installation"], manifest["sid"], digest(manifest),
                       lambda path: _test_root(path) == path)


def _validate_state_v2(state: dict, installation: str, sid: str, manifest_hash: str,
                       valid_home_path: Callable[[Path], bool]) -> None:
    if type(state["authority"]["schema"]) is not int or state["authority"]["schema"] != 2:
        raise Blocked("SCHEMA_UNKNOWN")
    slot = state["slot"]
    seen = set()
    active = []
    for child in state["children"]:
        key = (child.get("reservation"), child.get("ordinal"))
        if (not _hex(key[0]) or type(key[1]) is not int or key[1] < 1 or key in seen
                or set(child) != {"ordinal", "reservation", "identity", "boot", "attempt", "nonce_hash", "phase",
                                  "issued_seq", "consumed_seq", "exit_evidence", "mode", "parent"}
                or not _hex(child["boot"]) or not _hex(child["nonce_hash"])
                or not _label(child["attempt"])):
            raise Blocked("CHILD_UNKNOWN")
        seen.add(key)
        _identity(child["identity"])
        _identity(child["parent"])
        if (child["identity"]["sid"] != sid or child["parent"]["sid"] != sid
                or child["mode"] not in ("self", "process")
                or (child["mode"] == "self") != (child["identity"] == child["parent"])):
            raise Blocked("CHILD_UNKNOWN")
        if child["phase"] == "exited":
            if not _hex(child["exit_evidence"]):
                raise Blocked("CHILD_UNKNOWN")
        else:
            active.append(child)
            if key != (slot["reservation"], slot["ordinal"]):
                raise Blocked("CHILD_UNKNOWN")
        issued, consumed = child["issued_seq"], child["consumed_seq"]
        if child["mode"] == "self" and (issued is not None or consumed is not None):
            raise Blocked("CHILD_UNKNOWN")
        if child["mode"] == "process" and child["phase"] in ("consumed", "exited") and (issued is None or consumed is None):
            raise Blocked("CHILD_UNKNOWN")
        if issued is not None and (type(issued) is not int or issued < 1):
            raise Blocked("CHILD_UNKNOWN")
        if consumed is not None and (type(consumed) is not int or consumed != issued + 1):
            raise Blocked("CHILD_UNKNOWN")
    if len(active) > 1 or len(state["children"]) > 10000:
        raise Blocked("CHILD_UNKNOWN")
    # This is a validation-only projection; persisted hashes cover ALL history.
    view = json.loads(canonical(state))
    view["authority"].update(schema=1)
    view["children"] = [c for c in view["children"] if
                        (c["reservation"], c["ordinal"]) == (slot["reservation"], slot["ordinal"])]
    for child in view["children"]:
        if child["parent"] != slot["parent"]:
            raise Blocked("CHILD_UNKNOWN")
        del child["mode"], child["parent"]
    home_files = set()
    for home in view["homes"]:
        if (set(home) != {"id", "path", "identity", "schema", "protocol", "status", "generation", "evidence",
                          "database", "directory_identity"}
                or home["schema"] != 8 or not _file_id(home["directory_identity"])
                or not isinstance(home["database"], str)):
            raise Blocked("HOME_UNKNOWN")
        file_key = canonical(home["identity"])
        if (file_key in home_files or Path(home["database"]).parent != Path(home["path"])
                or not valid_home_path(Path(home["path"]))
                or not valid_home_path(Path(home["database"]))):
            raise Blocked("HOME_UNKNOWN")
        home_files.add(file_key)
        del home["database"], home["directory_identity"]
    if state["authority"]["manifest_hash"] != manifest_hash:
        raise Blocked("STATE_INVALID")
    _validate_state_v1(view, installation, sid, manifest_hash)


@dataclass(frozen=True)
class TestAuthority:
    """Explicit fixture capability, never accepted by the production factory."""
    __test__ = False
    root: Path
    name: str
    sid: str
    parent: ProcessIdentity
    boot: str
    interval: str

    @property
    def database(self) -> Path:
        return self.root / "state" / "host.sqlite3"

    @property
    def witness(self) -> Path:
        return self.root / "witness" / "transitions.log"

    @classmethod
    def open(cls, root: Path) -> TestAuthority:
        require_windows()
        root = _test_root(root)
        marker = json.loads((root / "test-marker.json").read_bytes())
        if (set(marker) != {"test", "name", "sid", "manifest_hash"} or marker["test"] is not True
                or not marker["name"].startswith("Local\\ModelArena.Admission.Test.")
                or len(marker["name"]) != len("Local\\ModelArena.Admission.Test.") + 32):
            raise Blocked("TEST_AUTHORITY_INVALID")
        parent = process_identity()
        if parent.sid != marker["sid"]:
            raise Blocked("PRINCIPAL_UNKNOWN")
        return cls(root, marker["name"], marker["sid"], parent,
                   digest("SIMULATED_BOOT"), digest("SIMULATED_CONTROLLED_INTERVAL"))

    @classmethod
    def create(cls, root: Path, *, schema_version: int = 1, homes: list[dict] | None = None) -> TestAuthority:
        """Only test fixture initialization; cannot enroll or migrate real homes."""
        require_windows()
        if type(schema_version) is not int or schema_version not in (1, 2) or (schema_version == 2 and not homes):
            raise Blocked("SCHEMA_UNKNOWN")
        root = _test_root(root)
        root.mkdir()  # Existing root is rejected, never overwritten or reset.
        (root / "state").mkdir()
        (root / "witness").mkdir()
        name = "Local\\ModelArena.Admission.Test." + uuid.uuid4().hex
        parent = process_identity()
        database = root / "state" / "host.sqlite3"
        database.touch(exist_ok=False)
        witness = root / "witness" / "transitions.log"
        witness.touch(exist_ok=False)
        with pinned_paths((root, root / "state", root / "witness", database, witness)) as ids:
            manifest = {"format": schema_version, "test": True, "installation": secrets.token_hex(32),
                        "sid": parent.sid, "mutex": name, "seed": secrets.token_hex(32),
                        "identities": {key: asdict(value) for key, value in ids.items()}}
        (root / "authority.json").write_bytes(canonical(manifest))
        (root / "test-marker.json").write_bytes(canonical({
            "test": True, "name": name, "sid": parent.sid, "manifest_hash": digest(manifest)}))
        db = sqlite3.connect(database)
        try:
            for table, columns in _SCHEMA.items():
                if table in {"authority", "slot"}:
                    definition = "singleton INTEGER PRIMARY KEY CHECK(singleton=1),data TEXT NOT NULL"
                    if table == "authority":
                        definition += ",state_hash TEXT NOT NULL,witness_head TEXT NOT NULL"
                else:
                    definition = f"{columns[0]} {'INTEGER' if table in {'events', 'children'} else 'TEXT'} PRIMARY KEY,data TEXT NOT NULL"
                    if table == "events":
                        definition += ",hash TEXT NOT NULL"
                if table == "children" and schema_version == 2:
                    definition = "reservation TEXT NOT NULL,ordinal INTEGER NOT NULL,data TEXT NOT NULL,PRIMARY KEY(reservation,ordinal)"
                db.execute(f"CREATE TABLE {table} ({definition}) STRICT")
            db.execute(f"PRAGMA user_version={schema_version}")
            db.execute("PRAGMA synchronous=EXTRA")
            state = {"authority": {"schema": schema_version, "protocol": 1, "installation": manifest["installation"],
                       "manifest_hash": digest(manifest), "sid": parent.sid, "seq": 0,
                       "txid": secrets.token_hex(32), "generation": 0},
                     "slot": _idle(0), "homes": [{"id": "fixture-home", "path": str(root),
                        "identity": asdict(ids[str(database)]), "schema": 7, "protocol": 1,
                        "status": "ready", "generation": 0, "evidence": digest("FIXTURE_ONLY")}],
                     "children": [], "operations": []}
            if schema_version == 2:
                state["homes"] = homes
                _validate(state, manifest)
            # Genesis is a complete witnessed transition too.
            event = _event(state, None, "GENESIS")
            previous = hashlib.sha256(bytes.fromhex(manifest["seed"])).hexdigest()
            prepare, phead, commit, head = _records(state, previous, event)
            _append(witness, prepare)
            db.execute("INSERT INTO authority VALUES (1,?,?,?)", (canonical(state["authority"]).decode(), digest(state), head))
            db.execute("INSERT INTO slot VALUES (1,?)", (canonical(state["slot"]).decode(),))
            _save(db, state, head, event)
            db.commit()
            _append(witness, commit)
        finally:
            db.close()
        return cls.open(root)


def _test_root(root: Path) -> Path:
    root = root.absolute()
    temp = Path(tempfile.gettempdir()).resolve()
    if (not root.is_relative_to(temp) or root == temp or root.resolve() != root
            or root.name in {"ModelArena", "Admission", "v1"}):
        raise Blocked("TEST_ROOT_NOT_ISOLATED")
    return root


def _idle(generation: int) -> dict:
    return {"phase": Phase.IDLE.value, "owner_hash": None, "reservation": None,
            "generation": generation, "role": None, "parent": None, "boot": None,
            "interval": None, "home": None, "local": None, "ordinal": 0, "reason": None}


def _records(state: dict, previous: str, event: dict) -> tuple[bytes, str, bytes, str]:
    prepare, phead = _frame({"kind": "PREPARE", "seq": state["authority"]["seq"],
                            "txid": state["authority"]["txid"], "state_hash": digest(state),
                            "event_hash": digest(event)}, previous)
    commit, head = _frame({"kind": "COMMIT", "seq": state["authority"]["seq"],
                          "txid": state["authority"]["txid"], "prepare": phead}, phead)
    return prepare, phead, commit, head


def _event(state: dict, previous: str | None, kind: str) -> dict:
    return {"seq": state["authority"]["seq"], "txid": state["authority"]["txid"],
            "previous": previous, "payload": digest(state), "kind": kind,
            "utc": datetime.now(timezone.utc).isoformat(),
            "reservation": state["slot"]["reservation"], "reason": state["slot"]["reason"]}


def _validate_simulated_initial_genesis(
    manifest_bytes: bytes, marker: dict, identities: dict, user_version: int,
    state: dict, event: dict, state_hash: str, witness: bytes, witness_head: str,
) -> None:
    """Validate supplied initial observations only; never open or create authority state."""
    def reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    try:
        if type(manifest_bytes) is not bytes:
            raise ValueError("manifest bytes")
        manifest = json.loads(manifest_bytes, object_pairs_hook=reject_duplicates)
        fields = {"format", "installation_uuid", "enrolled_sid", "protocol_min", "protocol_max",
                  "host_layout", "mutex_name", "root_identity", "state_identity", "witness_identity",
                  "database_identity", "provisioned_utc", "manifest_digest_algorithm", "genesis_seed",
                  "genesis_txid", "genesis_utc"}
        if type(manifest) is not dict or set(manifest) != fields or canonical(manifest) != manifest_bytes:
            raise ValueError("manifest")
        if any(type(manifest[k]) is not int or manifest[k] != v for k, v in
               (("format", 1), ("protocol_min", 1), ("protocol_max", 1), ("host_layout", 2))):
            raise ValueError("version")
        installation = manifest["installation_uuid"]
        if type(installation) is not str or str(uuid.UUID(installation)) != installation:
            raise ValueError("installation")
        sid = manifest["enrolled_sid"]
        if (type(sid) is not str or len(sid) > 184
                or re.fullmatch(r"S-1-(?:0|[1-9][0-9]*)(?:-(?:0|[1-9][0-9]*))*", sid) is None):
            raise ValueError("sid")
        sid_parts = sid.split("-")
        if (int(sid_parts[2]) >= 2**48 or len(sid_parts[3:]) > 15
                or any(int(part) >= 2**32 for part in sid_parts[3:])):
            raise ValueError("sid bounds")
        for key in ("provisioned_utc", "genesis_utc"):
            value = manifest[key]
            if type(value) is not str or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z", value) is None:
                raise ValueError("timestamp")
            datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
        if (manifest["mutex_name"] != GLOBAL_MUTEX or manifest["manifest_digest_algorithm"] != "sha256"
                or not _hex(manifest["genesis_seed"]) or not _hex(manifest["genesis_txid"])):
            raise ValueError("authority")
        keys = ("root_identity", "state_identity", "witness_identity", "database_identity")
        if type(identities) is not dict or set(identities) != set(keys):
            raise ValueError("identities")
        if any(not _file_id(manifest[k]) or not _file_id(identities[k])
               or canonical(manifest[k]) != canonical(identities[k]) for k in keys):
            raise ValueError("identity mismatch")
        manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
        expected_marker = {
            "InstallationUuid": ("REG_SZ", installation), "ManifestSha256": ("REG_SZ", manifest_hash),
            "EnrolledSid": ("REG_SZ", sid), "ProtocolVersion": ("REG_DWORD", 1),
            "RootVolume": ("REG_QWORD", manifest["root_identity"]["volume"]),
            "RootFileId": ("REG_SZ", manifest["root_identity"]["file_id"]),
            "ProvisioningStatus": ("REG_SZ", "READY"),
        }
        if type(marker) is not dict or set(marker) != set(expected_marker):
            raise ValueError("marker")
        for key, (kind, value) in expected_marker.items():
            item = marker[key]
            if (type(item) is not tuple or len(item) != 2 or item[0] != kind
                    or type(item[1]) is not type(value) or item[1] != value):
                raise ValueError("marker value")
        if type(user_version) is not int or user_version != 2:
            raise ValueError("database version")
        expected_state = {
            "authority": {"schema": 2, "protocol": 1, "installation": installation,
                          "manifest_hash": manifest_hash, "sid": sid, "seq": 0,
                          "txid": manifest["genesis_txid"], "generation": 0},
            "slot": _idle(0), "homes": [], "children": [], "operations": [],
        }
        expected_hash = digest(expected_state)
        expected_event = {"seq": 0, "txid": manifest["genesis_txid"], "previous": None,
                          "payload": expected_hash, "kind": "GENESIS", "utc": manifest["genesis_utc"],
                          "reservation": None, "reason": None}
        predecessor = hashlib.sha256(bytes.fromhex(manifest["genesis_seed"])).hexdigest()
        prepare, _, commit, head = _records(expected_state, predecessor, expected_event)
        if (type(state) is not dict or canonical(state) != canonical(expected_state)
                or type(event) is not dict or canonical(event) != canonical(expected_event)
                or type(state_hash) is not str or state_hash != expected_hash
                or type(witness) is not bytes or witness != prepare + commit
                or type(witness_head) is not str or witness_head != head):
            raise ValueError("genesis")
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise Blocked("SIMULATED_INITIAL_GENESIS_INVALID") from None


def _validate_production_genesis_anchor(
    manifest_bytes: bytes, marker: dict, identities: dict, user_version: int,
    genesis_event: dict, genesis_witness: bytes, genesis_head: str,
) -> None:
    """Validate a supplied genesis prefix, independently of the current state.

    This performs no authority access and does not validate later history or
    authorize work. The complete initial state is fixed by the manifest.
    """
    try:
        manifest = json.loads(manifest_bytes)
        state = {
            "authority": {"schema": 2, "protocol": 1,
                          "installation": manifest["installation_uuid"],
                          "manifest_hash": hashlib.sha256(manifest_bytes).hexdigest(),
                          "sid": manifest["enrolled_sid"], "seq": 0,
                          "txid": manifest["genesis_txid"], "generation": 0},
            "slot": _idle(0), "homes": [], "children": [], "operations": [],
        }
        _validate_simulated_initial_genesis(
            manifest_bytes, marker, identities, user_version, state, genesis_event,
            digest(state), genesis_witness, genesis_head,
        )
    except Blocked:
        raise
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise Blocked("SIMULATED_INITIAL_GENESIS_INVALID") from None


def _validate_production_history(
    manifest_bytes: bytes, marker: dict, identities: dict, user_version: int,
    state: dict, state_hash: str, witness: bytes, witness_head: str,
    events: list[tuple[int, str, str]],
) -> None:
    """Validate supplied witnessed history; the caller must validate current state semantics."""
    try:
        if (type(witness) is not bytes or len(witness) > JOURNAL_LIMIT
                or type(events) is not list or not events or type(state) is not dict
                or type(state_hash) is not str or digest(state) != state_hash
                or type(witness_head) is not str or not _hex(witness_head)):
            raise ValueError("history")
        manifest = json.loads(manifest_bytes)
        previous = hashlib.sha256(bytes.fromhex(manifest["genesis_seed"])).hexdigest()
        offset = 0
        records = []
        frames = []
        heads = []
        while offset < len(witness):
            start = offset
            if offset + 4 > len(witness):
                raise ValueError("frame prefix")
            size = struct.unpack_from(">I", witness, offset)[0]
            offset += 4
            if not 0 < size <= MAX_FRAME or offset + size > len(witness):
                raise ValueError("frame length")
            raw = witness[offset:offset + size]
            offset += size
            item = json.loads(raw)
            if (type(item) is not dict or set(item) != {"body", "hash"}
                    or type(item["body"]) is not dict
                    or set(item["body"]) != {"previous", "record"}
                    or item["body"]["previous"] != previous
                    or digest(item["body"]) != item["hash"] or canonical(item) != raw
                    or type(item["body"]["record"]) is not dict):
                raise ValueError("frame")
            previous = item["hash"]
            records.append(item["body"]["record"])
            heads.append(previous)
            frames.append(witness[start:offset])
        if len(records) != 2 * len(events) or not records:
            raise ValueError("history length")
        prior_event = None
        txids = set()
        for index, row in enumerate(events):
            if type(row) is not tuple or len(row) != 3:
                raise ValueError("event row")
            seq, data, event_hash = row
            if type(seq) is not int or seq != index or type(data) is not str:
                raise ValueError("event sequence")
            event = json.loads(data)
            prepare, commit = records[2 * index:2 * index + 2]
            if (type(event) is not dict
                    or set(event) != {"seq", "txid", "previous", "payload", "kind", "utc", "reservation", "reason"}
                    or canonical(event).decode("utf-8") != data or digest(event) != event_hash
                    or type(event["seq"]) is not int or event["seq"] != seq
                    or event["previous"] != prior_event or not _hex(event["txid"]) or event["txid"] in txids
                    or set(prepare) != {"kind", "seq", "txid", "state_hash", "event_hash"}
                    or set(commit) != {"kind", "seq", "txid", "prepare"}
                    or prepare["kind"] != "PREPARE" or commit["kind"] != "COMMIT"
                    or type(prepare["seq"]) is not int or prepare["seq"] != seq
                    or type(commit["seq"]) is not int or commit["seq"] != seq
                    or prepare["txid"] != event["txid"] or commit["txid"] != event["txid"]
                    or prepare["event_hash"] != event_hash or prepare["state_hash"] != event["payload"]
                    or commit["prepare"] != heads[2 * index]):
                raise ValueError("history mismatch")
            if index == 0:
                _validate_production_genesis_anchor(manifest_bytes, marker, identities, user_version,
                                                    event, frames[0] + frames[1], heads[1])
            prior_event = event_hash
            txids.add(event["txid"])
        if (previous != witness_head or records[-2]["state_hash"] != state_hash
                or type(state["authority"]["seq"]) is not int
                or state["authority"]["seq"] != len(events) - 1
                or records[-1]["txid"] != state["authority"]["txid"]):
            raise ValueError("head")
    except (Blocked, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
        raise Blocked("TRANSITION_UNCERTAIN") from None


def _validate_production_observations(
    manifest_bytes: bytes, marker: dict, identities: dict, user_version: int,
    state: dict, state_hash: str, witness: bytes, witness_head: str,
    events: list[tuple[int, str, str]],
) -> None:
    """Validate supplied bytes and layout; no OS observation or work authorization."""
    _validate_production_history(manifest_bytes, marker, identities, user_version,
                                 state, state_hash, witness, witness_head, events)
    try:
        manifest = json.loads(manifest_bytes)

        def valid_home_path(path: Path) -> bool:
            text = str(path)
            return (path.is_absolute() and not text.startswith(("\\\\", "//"))
                    and ":" not in text[2:] and ".." not in path.parts)

        _validate_state_v2(state, manifest["installation_uuid"], manifest["enrolled_sid"],
                           hashlib.sha256(manifest_bytes).hexdigest(), valid_home_path)
    except Blocked:
        raise
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, RecursionError):
        raise Blocked("STATE_INVALID") from None


@dataclass(frozen=True)
class ProductionAuthority:
    """Fixed production authority capability; carries no caller-provided path."""


class Admission:
    def __init__(self, authority: TestAuthority | ProductionAuthority | None):
        self.authority = authority
        self._fault: Callable[[str], None] = lambda _: None

    @classmethod
    def for_production(cls) -> Admission:
        require_windows()
        return cls(ProductionAuthority())

    @classmethod
    def for_test(cls, authority: TestAuthority) -> Admission:
        if type(authority) is not TestAuthority:
            raise Blocked("TEST_AUTHORITY_INVALID")
        _test_root(authority.root)
        return cls(authority)

    @contextmanager
    def _locked(self, *, readonly: bool = False) -> Iterator[tuple[sqlite3.Connection, dict, str, dict]]:
        authority = self.authority
        if type(authority) is not TestAuthority:
            raise Blocked("PRODUCTION_UNQUALIFIED")
        started = time.monotonic()
        mutex = None
        try:
            _test_root(authority.root)
            mutex = WindowsMutex(authority.name, authority.sid)
            with mutex:
                if mutex.abandoned:
                    raise Blocked("MUTEX_ABANDONED")
                paths = (authority.root, authority.database, authority.witness,
                         authority.root / "authority.json", authority.root / "test-marker.json")
                with pinned_paths(paths) as ids:
                    manifest = json.loads((authority.root / "authority.json").read_bytes())
                    marker = json.loads((authority.root / "test-marker.json").read_bytes())
                    if (set(manifest) != {"format", "test", "installation", "sid", "mutex", "seed", "identities"}
                            or type(manifest["format"]) is not int or manifest["format"] not in (1, 2) or manifest["test"] is not True
                            or marker != {"test": True, "name": authority.name, "sid": authority.sid,
                                          "manifest_hash": digest(manifest)}
                            or manifest["sid"] != authority.sid or manifest["mutex"] != authority.name):
                        raise Blocked("AUTHORITY_LOST")
                    if any(asdict(ids[key]) != value for key, value in manifest["identities"].items()):
                        raise Blocked("FILE_ID_CHANGED")
                    with _connection(authority.database, readonly=readonly) as db:
                        state, state_hash, head = _load(db)
                        if state["authority"]["schema"] != db.execute("PRAGMA user_version").fetchone()[0]:
                            raise Blocked("SCHEMA_UNKNOWN")
                        _validate(state, manifest)
                        if digest(state) != state_hash:
                            raise Blocked("STATE_HASH")
                        records, actual_head = _scan(authority.witness, manifest["seed"])
                        events = db.execute("SELECT seq,data,hash FROM events ORDER BY seq").fetchall()
                        if len(records) != len(events) * 2 or len(events) != state["authority"]["seq"] + 1:
                            raise Blocked("TRANSITION_UNCERTAIN")
                        prior_event = None
                        txids = set()
                        for index, (seq, data, ehash) in enumerate(events):
                            event = json.loads(data)
                            prepare, commit = records[index * 2:index * 2 + 2]
                            if (seq != index or set(event) != {"seq", "txid", "previous", "payload", "kind",
                                                               "utc", "reservation", "reason"}
                                    or digest(event) != ehash or event["previous"] != prior_event
                                    or event["seq"] != seq or event["txid"] in txids or not _hex(event["txid"])
                                    or set(prepare) != {"kind", "seq", "txid", "state_hash", "event_hash"}
                                    or set(commit) != {"kind", "seq", "txid", "prepare"}
                                    or prepare["kind"] != "PREPARE" or commit["kind"] != "COMMIT"
                                    or prepare["seq"] != seq or commit["seq"] != seq
                                    or prepare["txid"] != event["txid"] or commit["txid"] != event["txid"]
                                    or prepare["event_hash"] != ehash or prepare["state_hash"] != event["payload"]):
                                raise Blocked("TRANSITION_UNCERTAIN")
                            prior_event = ehash
                            txids.add(event["txid"])
                        if (actual_head != head or records[-2]["state_hash"] != state_hash
                                or records[-1]["txid"] != state["authority"]["txid"]):
                            raise Blocked("TRANSITION_UNCERTAIN")
                        if time.monotonic() - started >= 5:
                            raise Blocked("TRANSITION_TIMEOUT")
                        yield db, state, head, manifest
                        if time.monotonic() - started >= 5:
                            raise Blocked("TRANSITION_TIMEOUT")
        except Blocked:
            raise
        except WindowsAdmissionError as exc:
            raise Blocked(str(exc)) from None
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError, AttributeError):
            raise Blocked("AUTHORITY_UNAVAILABLE") from None
        finally:
            if mutex:
                mutex.close()

    @staticmethod
    def _snapshot(state: dict) -> Snapshot:
        return Snapshot(Phase(state["slot"]["phase"]), state["authority"]["generation"],
                        state["authority"]["seq"], digest(state), state["slot"]["reservation"])

    def inspect_authority(self) -> Snapshot:
        if type(self.authority) is ProductionAuthority:
            self._inspect_production()
            # A valid store is not boot, interval, enrollment or launcher qualification.
            raise Blocked("PRODUCTION_UNQUALIFIED")
        with self._locked(readonly=True) as (_, state, _, _):
            return self._snapshot(state)

    def _inspect_production(self) -> Snapshot:
        """Read and validate existing production observations; never authorize work."""
        mutex = None
        try:
            marker = windows._observe_registry_marker()
            sid = marker["EnrolledSid"][1]
            if type(sid) is not str or process_identity().sid != sid:
                raise Blocked("PRINCIPAL_UNKNOWN")
            windows._observe_registry_security(sid)
            root = windows.production_location()
            database, witness = root / "state" / "host.sqlite3", root / "witness" / "transitions.log"
            manifest_path = root / "authority.json"
            paths = (root, root / "state", root / "witness", database, witness, manifest_path,
                     root.parent, root.parents[1])
            mutex = WindowsMutex(GLOBAL_MUTEX, sid)
            with mutex:
                if mutex.abandoned:
                    raise Blocked("MUTEX_ABANDONED")
                with pinned_paths(paths) as ids:
                    windows._validate_production_security(paths, sid)
                    for suffix in ("-journal", "-wal", "-shm"):
                        try:
                            Path(str(database) + suffix).lstat()
                        except FileNotFoundError:
                            continue
                        raise Blocked("TRANSITION_UNCERTAIN")
                    with manifest_path.open("rb") as source:
                        raw = source.read(MAX_FRAME + 1)
                    with witness.open("rb") as source:
                        witness_bytes = source.read(JOURNAL_LIMIT + 1)
                    if len(raw) > MAX_FRAME or len(witness_bytes) > JOURNAL_LIMIT:
                        raise Blocked("AUTHORITY_UNAVAILABLE")
                    identities = {key: asdict(ids[str(path)]) for key, path in (
                        ("root_identity", root), ("state_identity", root / "state"),
                        ("witness_identity", root / "witness"), ("database_identity", database))}
                    with _connection(database, readonly=True) as db:
                        state, state_hash, head = _load(db)
                        version = db.execute("PRAGMA user_version").fetchone()[0]
                        events = db.execute("SELECT seq,data,hash FROM events ORDER BY seq").fetchall()
                        _validate_production_observations(raw, marker, identities, version, state,
                                                          state_hash, witness_bytes, head, events)
                    if windows._observe_registry_marker() != marker:
                        raise Blocked("AUTHORITY_LOST")
                    return self._snapshot(state)
        except Blocked:
            raise
        except WindowsAdmissionError as exc:
            raise Blocked(str(exc)) from None
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError, AttributeError):
            raise Blocked("AUTHORITY_UNAVAILABLE") from None
        finally:
            if mutex:
                mutex.close()

    def inspect_recovery(self) -> Snapshot:
        """Evidence-only snapshot; never takes over, repairs or releases."""
        return self.inspect_authority()

    def _commit(self, db, state, head, manifest, kind: str, *, cleanup=False) -> Snapshot:
        self._transition_kind = kind
        authority = self.authority
        assert authority is not None
        limit = JOURNAL_LIMIT if cleanup else ADMISSION_LIMIT
        previous = db.execute("SELECT hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()[0]
        state["authority"]["seq"] += 1
        state["authority"]["txid"] = secrets.token_hex(32)
        # SQL row order must not affect the canonical semantic state.
        for table, key in (("homes", "id"), ("children", "ordinal"), ("operations", "id")):
            state[table].sort(key=lambda row: (row["reservation"], row["ordinal"]) if table == "children" and state["authority"]["schema"] == 2 else row[key])
        _validate(state, manifest)
        event = _event(state, previous, kind)
        prepare, _, commit, new_head = _records(state, head, event)
        if cleanup and len(prepare) + len(commit) > 4096:
            raise Blocked("JOURNAL_FRAME_LIMIT")
        witness_bytes = len(prepare) + len(commit)
        if authority.witness.stat().st_size + max(4096, witness_bytes) > limit:
            raise Blocked("JOURNAL_CAPACITY")
        budget = _disk_budget(db, state, new_head, event, witness_bytes, allocation_unit(authority.root))
        # Configure connection-local limits before observation/PREPARE. Temporary
        # SQL is memory-only; no change to any application database configuration.
        db.execute("PRAGMA temp_store=MEMORY")
        if db.execute(f"PRAGMA max_page_count={budget.page_cap}").fetchone()[0] != budget.page_cap:
            raise Blocked("STORE_PRAGMA")
        if shutil.disk_usage(authority.root).free <= budget.required_free:
            raise Blocked("JOURNAL_CAPACITY")
        self._fault("before_prepare")
        _append(authority.witness, prepare)
        self._fault("after_prepare")
        db.execute("BEGIN IMMEDIATE")
        try:
            _save(db, state, new_head, event)
            self._fault("before_db_commit")
            db.commit()
        except BaseException:
            db.rollback()
            raise
        self._fault("after_db_commit")
        _append(authority.witness, commit)
        self._fault("after_witness_commit")
        check, checked_hash, checked_head = _load(db)
        _, witness_head = _scan(authority.witness, manifest["seed"])
        if checked_hash != digest(check) or checked_hash != digest(state) or checked_head != witness_head:
            raise Blocked("TRANSITION_UNCERTAIN")
        logger.info("Admission transition %s seq=%d", kind, state["authority"]["seq"])
        self._fault("committed_" + kind.lower())
        return self._snapshot(state)

    def reserve(self, role: str, parent: ProcessIdentity, boot: str, interval: str,
                home: str = "fixture-home") -> Owner:
        with self._locked() as (db, state, head, manifest):
            if Phase(state["slot"]["phase"]) is not Phase.IDLE:
                raise Blocked("OCCUPIED")
            if role not in {"supervisor", "full", "initial", "seeds"} or not _hex(boot) or not _hex(interval):
                raise Blocked("EVIDENCE_UNKNOWN")
            _identity(asdict(parent))
            if parent != process_identity() or parent.sid != manifest["sid"]:
                raise Blocked("IDENTITY_UNKNOWN")
            if any(h["status"] != "ready" for h in state["homes"]) or home not in {h["id"] for h in state["homes"]}:
                raise Blocked("HOME_UNKNOWN")
            if state["authority"]["schema"] == 2:
                for record in state["homes"]:
                    with pinned_paths((Path(record["path"]), Path(record["database"]))) as ids:
                        if (asdict(ids[record["path"]]) != record["directory_identity"]
                                or asdict(ids[record["database"]]) != record["identity"]):
                            raise Blocked("HOME_ID_CHANGED")
                        with closing(sqlite3.connect(Path(record["database"]).as_uri() + "?mode=ro", uri=True, timeout=0.5)) as local:
                            if (local.execute("PRAGMA user_version").fetchone()[0] != 8
                                    or local.execute("SELECT * FROM admission_installation").fetchall() != [(1, manifest["installation"], record["id"])]
                                    or local.execute("SELECT 1 FROM jobs WHERE state='running'").fetchone()
                                    or local.execute("SELECT 1 FROM collector_admission").fetchone()
                                    or local.execute("SELECT 1 FROM worker_lease WHERE owner_token IS NOT NULL OR active_job_id IS NOT NULL").fetchone()):
                                raise Blocked("HOME_NOT_QUIESCENT")
            token, reservation = secrets.token_hex(32), secrets.token_hex(32)
            generation = state["authority"]["generation"] + 1
            state["authority"]["generation"] = generation
            state["slot"].update(phase=Phase.RESERVED.value, generation=generation,
                owner_hash=_secret_hash(token), reservation=reservation, role=role,
                parent=asdict(parent), boot=boot, interval=interval, home=home)
            self._commit(db, state, head, manifest, "RESERVE")
            return Owner(reservation, generation, token, parent)

    @staticmethod
    def _owned(state: dict, owner: Owner, expected_seq: int | None = None) -> dict:
        if type(owner.generation) is not int or owner.generation < 1:
            raise Blocked("STALE_OWNER")
        _identity(asdict(owner.identity))
        if expected_seq is not None and (type(expected_seq) is not int or expected_seq < 0):
            raise Blocked("STALE_SEQUENCE")
        slot = state["slot"]
        if (slot["reservation"] != owner.reservation or slot["generation"] != owner.generation
                or not hmac.compare_digest(slot["owner_hash"] or "", _secret_hash(owner.token))
                or slot["parent"] != asdict(owner.identity) or owner.identity != process_identity()):
            raise Blocked("STALE_OWNER")
        if expected_seq is not None and state["authority"]["seq"] != expected_seq:
            raise Blocked("STALE_SEQUENCE")
        return slot

    def transition(self, owner: Owner, expected_seq: int, target: Phase, *,
                   local: LocalBinding | None = None, evidence: str | None = None) -> Snapshot:
        """P1 CAS intents only. Caller-supplied local evidence is not verified app integration."""
        if type(expected_seq) is not int or not isinstance(target, Phase):
            raise Blocked("TRANSITION_REFUSED")
        with self._locked() as (db, state, head, manifest):
            slot = self._owned(state, owner, expected_seq)
            if state["authority"]["schema"] == 2 and target is not Phase.BLOCKED:
                raise Blocked("LOCAL_BRIDGE_REQUIRED")
            source = Phase(slot["phase"])
            allowed = ((source is Phase.RESERVED and target is Phase.LOCAL_READY)
                       or (source is Phase.LOCAL_READY and target is Phase.SPAWN_INTENT)
                       or (source not in {Phase.IDLE, Phase.BLOCKED} and target is Phase.BLOCKED))
            if not allowed or not _hex(evidence):
                raise Blocked("TRANSITION_REFUSED")
            if target is Phase.LOCAL_READY:
                if local is None:
                    raise Blocked("LOCAL_UNKNOWN")
                slot["local"] = dict(local)
            if target is Phase.SPAWN_INTENT:
                slot["ordinal"] += 1
            slot["phase"] = target.value
            slot["reason"] = "UNCERTAIN" if target is Phase.BLOCKED else None
            state["operations"].append({"id": secrets.token_hex(32), "kind": "LOCAL_INTENT",
                "owner_hash": slot["owner_hash"], "target": slot["reservation"], "generation": owner.generation,
                "intent_seq": expected_seq + 1, "before": source.value, "after": target.value,
                "local_before": None, "local_after": digest(local), "status": "applied", "evidence": evidence})
            return self._commit(db, state, head, manifest, "TRANSITION")

    def release_no_work(self, owner: Owner) -> Snapshot:
        with self._locked() as (db, state, head, manifest):
            slot = self._owned(state, owner)
            if state["authority"]["schema"] == 2 and any(o["target"] == owner.reservation and o["status"] == "intent" for o in state["operations"]):
                raise Blocked("LOCAL_OPERATION_UNCERTAIN")
            history = [c for c in state["children"] if c["reservation"] == owner.reservation]
            if slot["phase"] not in {Phase.RESERVED.value, Phase.LOCAL_READY.value} or slot["ordinal"] or history:
                raise Blocked("WORK_MAY_EXIST")
            # P1 owns no real local claim. Later integration must supply exact local cleanup.
            if slot["local"] is not None:
                raise Blocked("LOCAL_CLEANUP_UNVERIFIED")
            slot["phase"] = Phase.RELEASING.value
            self._commit(db, state, head, manifest, "RELEASE_INTENT", cleanup=True)
        with self._locked() as (db, state, head, manifest):
            self._owned(state, owner)
            if state["slot"]["phase"] != Phase.RELEASING.value:
                raise Blocked("WORK_MAY_EXIST")
            state["authority"]["generation"] += 1
            state["slot"] = _idle(state["authority"]["generation"])
            return self._commit(db, state, head, manifest, "RELEASED", cleanup=True)

    def register_waiting_child(self, owner: Owner, expected_seq: int, child: ProcessIdentity,
                               nonce: str, evidence: str) -> Snapshot:
        _identity(asdict(child))
        if not _hex(nonce):
            raise Blocked("PERMIT_BINDING")
        with self._locked() as (db, state, head, manifest):
            slot = self._owned(state, owner, expected_seq)
            if (slot["phase"] != Phase.SPAWN_INTENT.value or any(c["phase"] != "exited" for c in state["children"])
                    or child == owner.identity or not _hex(evidence)
                    or child.sid != owner.identity.sid or child != process_identity(child.pid)):
                raise Blocked("CHILD_UNKNOWN")
            if state["authority"]["schema"] == 2:
                home = next(h for h in state["homes"] if h["id"] == slot["home"])
                with pinned_paths((Path(home["database"]),)) as ids:
                    if asdict(ids[home["database"]]) != home["identity"]:
                        raise Blocked("HOME_ID_CHANGED")
                    with closing(sqlite3.connect(Path(home["database"]).as_uri() + "?mode=ro", uri=True, timeout=0.5)) as local:
                        row = local.execute("SELECT identity,attempt,terminal,checkpoint,checkpoint_sha256 FROM admission_children WHERE reservation=? AND ordinal=?",
                                            (owner.reservation, slot["ordinal"])).fetchone()
                        from .admission_context import metadata_receipt
                        if (row is None or row[:3] != (canonical(asdict(child)).decode(), slot["local"]["attempt"], 0)
                                or evidence != metadata_receipt(local)
                                or not any(o["kind"] == "child_identity" and o["status"] == "finished"
                                    and o["target"] == owner.reservation and o["local_after"] == evidence for o in state["operations"])):
                            raise Blocked("LOCAL_CHILD_UNVERIFIED")
                        if slot["local"]["job"] == "collector":
                            if row[3] is None or Path(row[3]).parent != Path(home["path"]) / "benchmarks":
                                raise Blocked("CHECKPOINT_PROOF_REQUIRED")
                            with pinned_paths((Path(row[3]),)):
                                if hashlib.sha256(Path(row[3]).read_bytes()).hexdigest() != row[4]:
                                    raise Blocked("CHECKPOINT_PROOF_REQUIRED")
                        elif local.execute("SELECT child_pid FROM worker_processes WHERE attempt_id=?", (slot["local"]["attempt"],)).fetchone() != (child.pid,):
                            raise Blocked("LOCAL_CHILD_UNVERIFIED")
            state["children"].append({"ordinal": slot["ordinal"], "reservation": owner.reservation,
                "identity": asdict(child), "boot": slot["boot"], "attempt": slot["local"]["attempt"],
                "nonce_hash": _secret_hash(nonce), "phase": "waiting", "issued_seq": None,
                "consumed_seq": None, "exit_evidence": None})
            if state["authority"]["schema"] == 2:
                state["children"][-1].update(mode="process", parent=asdict(owner.identity))
            slot["phase"] = Phase.CHILD_WAIT.value
            return self._commit(db, state, head, manifest, "CHILD_REGISTERED")

    def arm(self, owner: Owner, expected_seq: int, nonce: str) -> Permit:
        with self._locked() as (db, state, head, manifest):
            slot = self._owned(state, owner, expected_seq)
            if slot["phase"] != Phase.CHILD_WAIT.value:
                raise Blocked("PERMIT_REFUSED")
            child = next(c for c in state["children"] if c["reservation"] == owner.reservation and c["ordinal"] == slot["ordinal"])
            if not hmac.compare_digest(child["nonce_hash"], _secret_hash(nonce)):
                raise Blocked("PERMIT_REFUSED")
            child.update(phase="armed", issued_seq=expected_seq + 1)
            slot["phase"] = Phase.PERMIT_ARMED.value
            self._commit(db, state, head, manifest, "PERMIT_ARMED")
            return Permit(owner.reservation, owner.generation, child["ordinal"], child["attempt"],
                          owner.identity, ProcessIdentity(**child["identity"]), nonce, expected_seq + 1)

    def consume(self, owner: Owner, permit: Permit) -> Permit:
        _parse_permit(asdict(permit), consumed=False)
        with self._locked() as (db, state, head, manifest):
            slot = self._owned(state, owner, permit.issued_seq)
            if slot["phase"] != Phase.PERMIT_ARMED.value:
                raise Blocked("PERMIT_REFUSED")
            child = next(c for c in state["children"] if c["reservation"] == owner.reservation and c["ordinal"] == slot["ordinal"])
            if (permit.reservation != owner.reservation or permit.generation != owner.generation
                    or permit.parent != owner.identity or asdict(permit.child) != child["identity"]
                    or permit.ordinal != child["ordinal"] or permit.attempt != child["attempt"]
                    or not hmac.compare_digest(child["nonce_hash"], _secret_hash(permit.nonce))
                    or permit.child != process_identity(permit.child.pid) or permit.consumed_seq is not None):
                raise Blocked("PERMIT_REFUSED")
            child.update(phase="consumed", consumed_seq=state["authority"]["seq"] + 1)
            slot["phase"] = Phase.RUNNING.value
            self._commit(db, state, head, manifest, "PERMIT_CONSUMED")
            return Permit(permit.reservation, permit.generation, permit.ordinal, permit.attempt,
                          permit.parent, permit.child, permit.nonce, permit.issued_seq, child["consumed_seq"])


@contextmanager
def _connection(path: Path, *, readonly: bool = False):
    db = _connect(path, readonly=readonly)
    try:
        yield db
    finally:
        db.close()


def _receive(channel, deadline: float) -> dict:
    remaining = deadline - time.monotonic()
    try:
        if remaining <= 0 or not channel.poll(remaining):
            raise Blocked("PERMIT_TIMEOUT")
        raw = channel.recv_bytes(MAX_FRAME)
        message = json.loads(raw)
        if not isinstance(message, dict) or canonical(message) != raw:
            raise Blocked("PERMIT_MESSAGE")
        return message
    except (OSError, EOFError, ValueError, TypeError):
        raise Blocked("PERMIT_CHANNEL") from None


def _send(channel, message: dict) -> None:
    raw = canonical(message)
    if len(raw) > MAX_FRAME:
        raise Blocked("PERMIT_MESSAGE")
    try:
        channel.send_bytes(raw)
    except (OSError, EOFError):
        raise Blocked("PERMIT_CHANNEL") from None


def authorize_child(gate: Admission, owner: Owner, channel, child: ProcessIdentity,
                    expected_seq: int, local_evidence: str) -> Permit:
    """Parent-side private-channel protocol; no lock is held while waiting.

    The caller must own the spawned process handle and supply its exact identity.
    This primitive is not a public worker launcher or a local-record verifier.
    """
    deadline = time.monotonic() + 10
    try:
        hello = _receive(channel, deadline)
        if (set(hello) != {"kind", "child", "nonce"} or hello["kind"] != "HELLO"
                or type(hello["child"]) is not dict or not _hex(hello["nonce"])):
            raise Blocked("PERMIT_BINDING")
        _identity(hello["child"])
        _identity(asdict(child))
        if hello["child"] != asdict(child):
            raise Blocked("PERMIT_BINDING")
        registered = gate.register_waiting_child(owner, expected_seq, child, hello["nonce"], local_evidence)
        permit = gate.arm(owner, registered.seq, hello["nonce"])
        offer = {"kind": "OFFER", "permit": asdict(permit)}
        _send(channel, offer)
        ready = _receive(channel, deadline)
        if set(ready) != {"kind", "permit"} or ready["kind"] != "READY":
            raise Blocked("PERMIT_BINDING")
        typed_ready = _parse_permit(ready["permit"], consumed=False)
        if typed_ready != permit:
            raise Blocked("PERMIT_BINDING")
        consumed = gate.consume(owner, permit)
        _send(channel, {"kind": "GO", "permit": asdict(consumed)})
        return consumed
    finally:
        channel.close()


def wait_for_permit(channel) -> Permit:
    """Waiting child-side primitive; returns once after durable parent GO."""
    deadline = time.monotonic() + 10
    identity, nonce = process_identity(), secrets.token_hex(32)
    try:
        _send(channel, {"kind": "HELLO", "child": asdict(identity), "nonce": nonce})
        offer = _receive(channel, deadline)
        if set(offer) != {"kind", "permit"} or offer["kind"] != "OFFER":
            raise Blocked("PERMIT_BINDING")
        permit = _parse_permit(offer["permit"], consumed=False)
        parent, child = permit.parent, permit.child
        if (child != identity or permit.nonce != nonce or permit.consumed_seq is not None
                or parent != process_identity(parent.pid) or parent.sid != identity.sid
                or type(permit.issued_seq) is not int or permit.issued_seq < 1
                or not _hex(permit.reservation) or type(permit.generation) is not int
                or permit.generation < 1 or type(permit.ordinal) is not int or permit.ordinal < 1):
            raise Blocked("PERMIT_BINDING")
        _send(channel, {"kind": "READY", "permit": asdict(permit)})
        go = _receive(channel, deadline)
        if set(go) != {"kind", "permit"} or go["kind"] != "GO":
            raise Blocked("PERMIT_BINDING")
        _parse_permit(go["permit"], consumed=True)
        expected = asdict(permit)
        expected["consumed_seq"] = permit.issued_seq + 1
        if go["permit"] != expected:
            raise Blocked("PERMIT_BINDING")
        return Permit(**{**permit.__dict__, "consumed_seq": expected["consumed_seq"]})
    except (KeyError, TypeError, ValueError, WindowsAdmissionError):
        raise Blocked("PERMIT_BINDING") from None
    finally:
        channel.close()
