r"""Owner-operated G3 authority bootstrap and qualification preparation.

Do not run these commands until A/B has passed independent review and the owner
has approved the exact target and command. Package C has not been authorized.

1. In a 64-bit, unelevated PowerShell for the selected account, record
   ``whoami /user`` and ``whoami /groups``. Record the selected SID separately.
   Run ``uv run --locked --no-sync python -m scripts.provision_admission preflight --sid <selected-SID>``.
   Inspect the 64-bit HKLM marker, ProgramData ancestors and their ACLs using
   ``Get-Acl 'Registry::HKEY_LOCAL_MACHINE\SOFTWARE\ModelArena' | Format-List *``
   and ``Get-Acl ([Environment]::GetFolderPath('CommonApplicationData')) | Format-List *``.
   Missing expected ancestors may be reported as absent; inaccessible, unexpected
   or ambiguous objects block. Never reset or delete an existing target.
2. After separate approval, an elevated 64-bit PowerShell runs exactly
   ``uv run --locked --no-sync python -m scripts.provision_admission provision --sid <selected-SID>``.
   Record actor, selected SID, exact target, command and complete output. A failure
   leaves partial evidence; do not rerun, overwrite or repair it.
3. Under the selected unelevated principal, run
   ``uv run --locked --no-sync python -m scripts.provision_admission qualify``.
   Save marker, identity and security observations. The command checks effective
   rights using the current token, including enabled groups; any extra or unknown
   protected-object rights block.
4. Only after the preceding checks, run
   ``uv run --locked --no-sync python -m scripts.provision_admission probe``.
   It creates a uniquely named SQLite file in the writable leaf, requires an
   observed rollback journal, and removes only its own probe and sidecars.
5. Retain bounded output and command/actor/target records outside Git and TEMP.
   Ordinary launch must not create or repair authority. This does not establish
   boot/interval qualification, recovery, power-loss durability or admission.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import uuid

from apps.api.workers import admission as a
from apps.api.workers import admission_windows as win


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _bootstrap(root: Path, sid: str) -> None:
    win._provision_sid(sid)
    win._provision_check_fresh(root)
    win._provision_marker_start(sid)
    for directory in (root.parents[1], root.parent, root):
        win._provision_directory(directory, sid)
    for directory in (root / "state", root / "witness"):
        win._provision_directory(directory, sid, leaf=True)
    database, witness, manifest_path = root / "state" / "host.sqlite3", root / "witness" / "transitions.log", root / "authority.json"
    for path, writable in ((database, True), (witness, True), (manifest_path, False)):
        win._provision_file(path, sid, writable=writable)
    paths = (root, root / "state", root / "witness", database, witness, manifest_path,
             root.parent, root.parents[1])
    with win.pinned_paths(paths) as ids:
        win._validate_production_security(paths, sid)
        identities = {key: asdict(ids[str(path)]) for key, path in (
            ("root_identity", root), ("state_identity", root / "state"),
            ("witness_identity", root / "witness"), ("database_identity", database))}
        now = _utc()
        manifest = {"format": 1, "installation_uuid": str(uuid.uuid4()), "enrolled_sid": sid,
                    "protocol_min": 1, "protocol_max": 1, "host_layout": 2,
                    "mutex_name": a.GLOBAL_MUTEX, **identities, "provisioned_utc": now,
                    "manifest_digest_algorithm": "sha256", "genesis_seed": secrets.token_hex(32),
                    "genesis_txid": secrets.token_hex(32), "genesis_utc": now}
        raw = a.canonical(manifest)
        with manifest_path.open("wb") as output:
            output.write(raw)
            output.flush()
            os.fsync(output.fileno())
        marker = {"InstallationUuid": ("REG_SZ", manifest["installation_uuid"]),
                  "ManifestSha256": ("REG_SZ", hashlib.sha256(raw).hexdigest()),
                  "EnrolledSid": ("REG_SZ", sid), "ProtocolVersion": ("REG_DWORD", 1),
                  "RootVolume": ("REG_QWORD", identities["root_identity"]["volume"]),
                  "RootFileId": ("REG_SZ", identities["root_identity"]["file_id"]),
                  "ProvisioningStatus": ("REG_SZ", "PROVISIONING")}
        win._provision_marker_finish(marker)
        state = {"authority": {"schema": 2, "protocol": 1, "installation": manifest["installation_uuid"],
                 "manifest_hash": marker["ManifestSha256"][1], "sid": sid, "seq": 0,
                 "txid": manifest["genesis_txid"], "generation": 0},
                 "slot": a._idle(0), "homes": [], "children": [], "operations": []}
        event = {"seq": 0, "txid": manifest["genesis_txid"], "previous": None,
                 "payload": a.digest(state), "kind": "GENESIS", "utc": now,
                 "reservation": None, "reason": None}
        predecessor = hashlib.sha256(bytes.fromhex(manifest["genesis_seed"])).hexdigest()
        prepare, _, commit, head = a._records(state, predecessor, event)
        db = sqlite3.connect(database.as_uri() + "?mode=rw", uri=True)
        try:
            for table, columns in a._SCHEMA.items():
                if table in {"authority", "slot"}:
                    definition = "singleton INTEGER PRIMARY KEY CHECK(singleton=1),data TEXT NOT NULL"
                    if table == "authority":
                        definition += ",state_hash TEXT NOT NULL,witness_head TEXT NOT NULL"
                elif table == "children":
                    definition = "reservation TEXT NOT NULL,ordinal INTEGER NOT NULL,data TEXT NOT NULL,PRIMARY KEY(reservation,ordinal)"
                else:
                    definition = f"{columns[0]} {'INTEGER' if table == 'events' else 'TEXT'} PRIMARY KEY,data TEXT NOT NULL"
                    if table == "events":
                        definition += ",hash TEXT NOT NULL"
                db.execute(f"CREATE TABLE {table} ({definition}) STRICT")
            db.execute("PRAGMA user_version=2")
            db.execute("PRAGMA synchronous=EXTRA")
            a._append(witness, prepare)
            db.execute("INSERT INTO authority VALUES (1,?,?,?)", (a.canonical(state["authority"]).decode(), a.digest(state), head))
            db.execute("INSERT INTO slot VALUES (1,?)", (a.canonical(state["slot"]).decode(),))
            a._save(db, state, head, event)
            db.commit()
            a._append(witness, commit)
        finally:
            db.close()
        if win._observe_registry_marker() != marker:
            raise win.WindowsAdmissionError("PROVISION_MARKER")
        win._observe_registry_security(sid)
        with a._connection(database, readonly=True) as db:
            observed_state, state_hash, observed_head = a._load(db)
            rows = db.execute("SELECT seq,data,hash FROM events ORDER BY seq").fetchall()
            ready_marker = dict(marker, ProvisioningStatus=("REG_SZ", "READY"))
            a._validate_production_observations(manifest_path.read_bytes(), ready_marker, identities,
                db.execute("PRAGMA user_version").fetchone()[0], observed_state, state_hash,
                witness.read_bytes(), observed_head, rows)
        win._validate_production_security(paths, sid)
        win._provision_marker_finish(marker, ready=True)


def _probe(root: Path) -> None:
    leaf = root / "state"
    name = "qualification-" + secrets.token_hex(16) + ".sqlite3"
    path = leaf / name
    journal = Path(str(path) + "-journal")
    if journal.exists() or Path(str(path) + "-wal").exists() or Path(str(path) + "-shm").exists():
        raise RuntimeError("PROBE_COLLISION")
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.close(descriptor)
    complete = False
    try:
        db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)
        try:
            if db.execute("PRAGMA journal_mode=DELETE").fetchone()[0].lower() != "delete":
                raise RuntimeError("PROBE_JOURNAL_MODE")
            db.execute("CREATE TABLE probe (value INTEGER)")
            db.commit()
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO probe VALUES (1)")
            if not journal.is_file():
                raise RuntimeError("PROBE_NO_JOURNAL")
            print("PROBE_JOURNAL_OBSERVED", journal.name)
            db.commit()
            if journal.exists():
                raise RuntimeError("PROBE_JOURNAL_REMAINS")
            print("PROBE_JOURNAL_REMOVED", journal.name)
            complete = True
        finally:
            db.close()
    finally:
        if complete:
            for candidate in (journal, path):
                if candidate.exists():
                    candidate.unlink()


def _check_effective_rights(paths: tuple[Path, ...], rights: dict[str, int]) -> None:
    expected = (0x1200A9, 0x1201BF, 0x1201BF, 0x13019F, 0x13019F, 0x120089, 0x1200A9, 0x1200A9)
    labels = ("registry_parent", "registry_admission", "marker")
    if len(paths) != 8 or set(rights) != set(labels) | {str(path) for path in paths}:
        raise win.WindowsAdmissionError("EFFECTIVE_RIGHTS_UNKNOWN")
    for label in labels:
        if type(rights[label]) is not int or rights[label] != 0x20019:
            raise win.WindowsAdmissionError("EFFECTIVE_RIGHTS_UNEXPECTED")
    for path, allowed in zip(paths, expected):
        if type(rights[str(path)]) is not int or rights[str(path)] != allowed:
            raise win.WindowsAdmissionError("EFFECTIVE_RIGHTS_UNEXPECTED")


def _qualify(root: Path) -> None:
    snapshot = a.Admission.for_production()._inspect_production()
    marker = win._observe_registry_marker()
    paths = (root, root / "state", root / "witness", root / "state" / "host.sqlite3",
             root / "witness" / "transitions.log", root / "authority.json", root.parent, root.parents[1])
    rights = win._qualification_effective_rights(paths)
    _check_effective_rights(paths, rights)
    with win.pinned_paths(paths) as ids:
        print("ACTOR", win.process_identity().sid, "TARGET", root)
        print("MARKER", marker)
        print("IDENTITIES", {str(path): asdict(ids[str(path)]) for path in paths})
        print("EFFECTIVE_RIGHTS", {key: hex(value) for key, value in rights.items()})
        print("SECURITY_PROFILES_VALIDATED; SNAPSHOT", snapshot)
    print("SIDECAR AND LATER OPERATIONAL QUALIFICATION PENDING")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    preflight = sub.add_parser("preflight")
    preflight.add_argument("--sid", required=True)
    provision = sub.add_parser("provision")
    provision.add_argument("--sid", required=True)
    sub.add_parser("qualify")
    sub.add_parser("probe")
    args = parser.parse_args()
    win.require_windows()
    root = win.production_location()
    if args.command == "preflight":
        win._provision_sid(args.sid)
        actor = win.process_identity().sid
        print("ACTOR", actor, "SELECTED_SID", args.sid, "TARGET", root,
              "MARKER", r"HKLM\SOFTWARE\ModelArena\Admission\v1 (64-bit view)")
        if actor != args.sid:
            raise win.WindowsAdmissionError("PRINCIPAL_UNKNOWN")
        win._provision_check_fresh(root)
        with win.pinned_paths((root.parents[2],)) as ids:
            print("PROGRAMDATA_IDENTITY", asdict(ids[str(root.parents[2])]))
        print("64_BIT_MARKER_ABSENT; AUTHORITY_ANCESTOR_ABSENT")
        print("FRESH_TARGET_OBSERVED; REVIEW ACLS AND AUTHORIZE BEFORE PROVISIONING")
    elif args.command == "provision":
        with win.pinned_paths((root.parents[2],)):
            _bootstrap(root, args.sid)
        print("BOOTSTRAP_READY; QUALIFICATION PENDING")
    elif args.command == "qualify":
        _qualify(root)
    else:
        _qualify(root)
        _probe(root)


if __name__ == "__main__":
    main()
