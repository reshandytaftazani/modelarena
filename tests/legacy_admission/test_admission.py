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
from copy import deepcopy
from contextlib import contextmanager
from types import SimpleNamespace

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


def _simulated_registry_dacl():
    return {"owner": "S-1-5-32-544", "dacl_present": True, "dacl_protected": True,
            "aces": [
                {"type": "allow", "flags": 0, "sid": "S-1-5-18", "mask": 0xF003F},
                {"type": "allow", "flags": 0, "sid": "S-1-5-32-544", "mask": 0xF003F},
                {"type": "allow", "flags": 0, "sid": "S-1-5-21-42", "mask": 0x20019},
            ]}


def test_simulated_registry_dacl_accepts_profile_without_os_access(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("simulated DACL validation accessed OS authority")
    monkeypatch.setattr(windows, "_dll", forbidden)
    monkeypatch.setattr(windows, "require_windows", forbidden)
    monkeypatch.setattr(windows, "_observe_registry_marker", forbidden)
    observation = _simulated_registry_dacl()
    original = deepcopy(observation)
    assert windows._validate_simulated_registry_dacl(observation, "S-1-5-21-42") is None
    assert observation == original
    observation["aces"].reverse()
    reversed_observation = deepcopy(observation)
    assert windows._validate_simulated_registry_dacl(observation, "S-1-5-21-42") is None
    assert observation == reversed_observation


@pytest.mark.parametrize("change", [
    "missing_dacl", "null_dacl", "unprotected", "wrong_owner", "missing_ace", "duplicate_ace",
    "everyone", "users", "inherited", "deny", "unsupported_type", "extra_write", "system_mask",
    "admin_mask", "extra_field", "ace_extra_field", "missing_ace_field", "bad_flags_type", "bad_mask_type",
    "missing_observation", "wrong_aces_type", "bad_sid", "system_alias", "admin_alias", "everyone_alias",
    "users_alias", "authenticated_alias",
])
def test_simulated_registry_dacl_rejects_invalid_profile(change):
    observation = _simulated_registry_dacl()
    sid = "S-1-5-21-42"
    if change == "missing_dacl": del observation["dacl_present"]
    elif change == "null_dacl": observation["dacl_present"] = False
    elif change == "unprotected": observation["dacl_protected"] = False
    elif change == "wrong_owner": observation["owner"] = sid
    elif change == "missing_ace": observation["aces"].pop()
    elif change == "duplicate_ace": observation["aces"][2] = deepcopy(observation["aces"][0])
    elif change == "everyone": observation["aces"][2]["sid"] = "S-1-1-0"
    elif change == "users": observation["aces"][2]["sid"] = "S-1-5-32-545"
    elif change == "inherited": observation["aces"][2]["flags"] = 0x10
    elif change == "deny": observation["aces"][2]["type"] = "deny"
    elif change == "unsupported_type": observation["aces"][2]["type"] = "object_allow"
    elif change == "extra_write": observation["aces"][2]["mask"] = 0x2001F
    elif change == "system_mask": observation["aces"][0]["mask"] = 0x20019
    elif change == "admin_mask": observation["aces"][1]["mask"] = 0x20019
    elif change == "extra_field": observation["unknown"] = 1
    elif change == "ace_extra_field": observation["aces"][2]["unknown"] = 1
    elif change == "missing_ace_field": del observation["aces"][2]["mask"]
    elif change == "bad_flags_type": observation["aces"][2]["flags"] = False
    elif change == "bad_mask_type": observation["aces"][2]["mask"] = True
    elif change == "missing_observation": observation = None
    elif change == "wrong_aces_type": observation["aces"] = tuple(observation["aces"])
    elif change == "bad_sid": sid = "S-1-5-4294967296"
    elif change == "system_alias": sid = "S-1-5-18"
    elif change == "admin_alias": sid = "S-1-5-32-544"
    elif change == "everyone_alias": sid = "S-1-1-0"
    elif change == "users_alias": sid = "S-1-5-32-545"
    elif change == "authenticated_alias": sid = "S-1-5-11"
    if change in {"system_alias", "admin_alias", "everyone_alias", "users_alias", "authenticated_alias"}:
        observation["aces"][2]["sid"] = sid
    with pytest.raises(windows.WindowsAdmissionError, match="SIMULATED_REGISTRY_DACL_INVALID"):
        windows._validate_simulated_registry_dacl(observation, sid)


def _synthetic_descriptor(*, dacl_first=False, reverse_aces=False):
    """Independent literal SID/ACE vectors, not generated by the parser."""
    owner = bytes.fromhex("01020000000000052000000020020000")
    system_ace = bytes.fromhex("000014003f000f00010100000000000512000000")
    admin_ace = bytes.fromhex("000018003f000f0001020000000000052000000020020000")
    user_ace = bytes.fromhex("000018001900020001020000000000051500000004030201")
    entries = [system_ace, admin_ace, user_ace]
    if reverse_aces:
        entries.reverse()
    acl = bytes.fromhex("02004c0003000000") + b"".join(entries)
    owner_offset, dacl_offset = (20 + len(acl), 20) if dacl_first else (20, 20 + len(owner))
    header = struct.pack("<BBHIIII", 1, 0, 0x9004, owner_offset, 0, 0, dacl_offset)
    return header + (acl + owner if dacl_first else owner + acl)


def test_windows_generated_synthetic_descriptor_matches_accepted_profile():
    """Convert a fixed in-memory SDDL fixture; never inspect or alter an object."""
    import ctypes
    from ctypes import wintypes

    assert os.name == "nt", "native synthetic descriptor compatibility requires Windows"
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    convert = advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(wintypes.ULONG))
    convert.restype = wintypes.BOOL
    free = kernel.LocalFree
    free.argtypes = (ctypes.c_void_p,)
    free.restype = ctypes.c_void_p

    descriptor = ctypes.c_void_p()
    size = wintypes.ULONG()
    sddl = "O:BAD:P(A;;KA;;;SY)(A;;KA;;;BA)(A;;KR;;;S-1-5-21-16909060)"
    try:
        success = convert(sddl, 1, ctypes.byref(descriptor), ctypes.byref(size))
        error = ctypes.get_last_error() if not success else 0
        print(f"Synthetic SDDL conversion: success={bool(success)} size={size.value} error={error}", flush=True)
        assert success, f"synthetic SDDL conversion failed with Windows error {error}"
        assert descriptor.value, "synthetic SDDL conversion returned a null descriptor"
        assert 20 <= size.value <= 1024, f"synthetic descriptor size outside approved bound: {size.value}"
        raw = ctypes.string_at(descriptor, size.value)
        print(f"Synthetic descriptor bytes ({size.value}): {raw.hex()}", flush=True)
    finally:
        if descriptor.value:
            remaining = free(descriptor)
            assert not remaining, "LocalFree failed for synthetic descriptor"

    expected = {
        "owner": "S-1-5-32-544", "dacl_present": True, "dacl_protected": True,
        "aces": [
            {"type": "allow", "flags": 0, "sid": "S-1-5-18", "mask": 0xF003F},
            {"type": "allow", "flags": 0, "sid": "S-1-5-32-544", "mask": 0xF003F},
            {"type": "allow", "flags": 0, "sid": "S-1-5-21-16909060", "mask": 0x20019},
        ],
    }
    assert windows._parse_simulated_registry_descriptor(raw, "S-1-5-21-16909060") == expected


@pytest.mark.parametrize("dacl_first", [False, True])
@pytest.mark.parametrize("reverse_aces", [False, True])
def test_simulated_descriptor_valid_bytes_and_policy(monkeypatch, dacl_first, reverse_aces):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("synthetic parser accessed OS authority")
    monkeypatch.setattr(windows, "_dll", forbidden)
    monkeypatch.setattr(windows, "require_windows", forbidden)
    monkeypatch.setattr(windows, "_observe_registry_marker", forbidden)
    policy = windows._validate_simulated_registry_dacl
    calls = []
    def checked(observation, sid):
        calls.append((deepcopy(observation), sid))
        return policy(observation, sid)
    monkeypatch.setattr(windows, "_validate_simulated_registry_dacl", checked)
    data = _synthetic_descriptor(dacl_first=dacl_first, reverse_aces=reverse_aces)
    original = bytes(data)
    expected = _simulated_registry_dacl()
    expected["aces"][2]["sid"] = "S-1-5-21-16909060"
    if reverse_aces:
        expected["aces"].reverse()
    assert windows._parse_simulated_registry_descriptor(data, "S-1-5-21-16909060") == expected
    assert calls == [(expected, "S-1-5-21-16909060")]
    assert data == original


@pytest.mark.parametrize("change", [
    "not_bytes", "short", "oversized", "revision", "reserved", "control", "unprotected", "dacl_absent", "group", "sacl",
    "owner_null", "dacl_null", "owner_unaligned", "dacl_unaligned", "owner_before_header",
    "owner_outside", "dacl_outside", "overlap", "gap", "padding", "trailing", "nonzero_trailing", "owner_sid_revision",
    "owner_sid_count", "owner_authority_high", "acl_revision", "acl_reserved1", "acl_reserved2",
    "acl_count", "acl_small", "acl_large", "ace_type", "ace_flags", "ace_short", "ace_unaligned",
    "ace_too_large", "ace_sid_revision", "ace_sid_count", "ace_sid_overflow", "ace_authority_high",
    "ace_extra_data", "acl_unused", "truncated",
])
def test_simulated_descriptor_rejects_malformed_bytes_before_policy(monkeypatch, change):
    calls = []
    monkeypatch.setattr(windows, "_validate_simulated_registry_dacl", lambda *_: calls.append(True))
    data = bytearray(_synthetic_descriptor())
    if change == "not_bytes": pass
    elif change == "short": data = data[:19]
    elif change == "oversized": data.extend(b"\x00" * 1024)
    elif change == "revision": data[0] = 2
    elif change == "reserved": data[1] = 1
    elif change == "control": struct.pack_into("<H", data, 2, 0x9005)
    elif change == "unprotected": struct.pack_into("<H", data, 2, 0x8004)
    elif change == "dacl_absent": struct.pack_into("<H", data, 2, 0x9000)
    elif change == "group": struct.pack_into("<I", data, 8, 20)
    elif change == "sacl": struct.pack_into("<I", data, 12, 20)
    elif change == "owner_null": struct.pack_into("<I", data, 4, 0)
    elif change == "dacl_null": struct.pack_into("<I", data, 16, 0)
    elif change == "owner_unaligned": struct.pack_into("<I", data, 4, 21)
    elif change == "dacl_unaligned": struct.pack_into("<I", data, 16, 37)
    elif change == "owner_before_header": struct.pack_into("<I", data, 4, 16)
    elif change == "owner_outside": struct.pack_into("<I", data, 4, 1020)
    elif change == "dacl_outside": struct.pack_into("<I", data, 16, 1020)
    elif change == "overlap": struct.pack_into("<I", data, 4, 36)
    elif change == "gap": data[36:36] = b"\x00" * 4; struct.pack_into("<I", data, 16, 40)
    elif change == "padding": data[36:36] = b"\x01" * 4; struct.pack_into("<I", data, 16, 40)
    elif change == "trailing": data.extend(b"\x00" * 4)
    elif change == "nonzero_trailing": data.extend(b"\x01" * 4)
    elif change == "owner_sid_revision": data[20] = 2
    elif change == "owner_sid_count": data[21] = 16
    elif change == "owner_authority_high": data[22] = 1
    elif change == "acl_revision": data[36] = 4
    elif change == "acl_reserved1": data[37] = 1
    elif change == "acl_reserved2": data[42] = 1
    elif change == "acl_count": struct.pack_into("<H", data, 40, 2)
    elif change == "acl_small": struct.pack_into("<H", data, 38, 7)
    elif change == "acl_large": struct.pack_into("<H", data, 38, 1024)
    elif change == "ace_type": data[44] = 1
    elif change == "ace_flags": data[45] = 0x10
    elif change == "ace_short": struct.pack_into("<H", data, 46, 12)
    elif change == "ace_unaligned": struct.pack_into("<H", data, 46, 21)
    elif change == "ace_too_large": struct.pack_into("<H", data, 46, 1024)
    elif change == "ace_sid_revision": data[52] = 2
    elif change == "ace_sid_count": data[53] = 16
    elif change == "ace_sid_overflow": data[53] = 2
    elif change == "ace_authority_high": data[54] = 1
    elif change == "ace_extra_data":
        data[64:64] = b"\x00" * 4
        struct.pack_into("<H", data, 46, 24)
        struct.pack_into("<H", data, 38, 80)
    elif change == "acl_unused":
        data.extend(b"\x00" * 4)
        struct.pack_into("<H", data, 38, 80)
    elif change == "truncated": data = data[:-1]
    supplied = data if change == "not_bytes" else bytes(data)
    if change == "not_bytes": supplied = bytearray(data)
    with pytest.raises(windows.WindowsAdmissionError, match="SIMULATED_DESCRIPTOR_INVALID"):
        windows._parse_simulated_registry_descriptor(supplied, "S-1-5-21-16909060")
    assert calls == []


@pytest.mark.parametrize("change", ["owner", "duplicate", "unexpected", "mask", "sid_argument"])
def test_simulated_descriptor_policy_rejection_is_not_bypassed(monkeypatch, change):
    data = bytearray(_synthetic_descriptor())
    sid = "S-1-5-21-16909060"
    if change == "owner": data[32:36] = bytes.fromhex("21020000")
    elif change == "duplicate":
        data[68:72] = bytes.fromhex("19000200")
        data[72:88] = data[96:112]
    elif change == "unexpected": data[104:108] = bytes.fromhex("16000000")
    elif change == "mask": data[48:52] = bytes.fromhex("19000200")
    elif change == "sid_argument": sid = "S-1-5-21-42"
    policy = windows._validate_simulated_registry_dacl
    calls = []
    def checked(observation, enrolled_sid):
        calls.append(True)
        return policy(observation, enrolled_sid)
    monkeypatch.setattr(windows, "_validate_simulated_registry_dacl", checked)
    with pytest.raises(windows.WindowsAdmissionError, match="SIMULATED_REGISTRY_DACL_INVALID"):
        windows._parse_simulated_registry_descriptor(bytes(data), sid)
    assert calls == [True]


class _MockRegistry:
    """Registry test double: never delegates to Windows or opens real keys."""
    HKEY_LOCAL_MACHINE = object()
    KEY_READ = 0x20019
    KEY_WOW64_64KEY = 0x100
    REG_SZ = 1
    REG_DWORD = 4
    REG_QWORD = 11

    def __init__(self):
        self.calls = []
        self.failure = None
        self.values = [
            ("InstallationUuid", "id", self.REG_SZ),
            ("ManifestSha256", "hash", self.REG_SZ),
            ("EnrolledSid", "sid", self.REG_SZ),
            ("ProtocolVersion", 1, self.REG_DWORD),
            ("RootVolume", 7, self.REG_QWORD),
            ("RootFileId", "file", self.REG_SZ),
            ("ProvisioningStatus", "READY", self.REG_SZ),
        ]

    def OpenKey(self, hive, path, reserved, access):
        self.calls.append(("open", hive, path, reserved, access))
        if self.failure == "missing_key":
            raise FileNotFoundError()
        if self.failure == "access":
            raise PermissionError()
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.calls.append(("close",))

    def QueryInfoKey(self, key):
        self.calls.append(("info", key))
        if self.failure == "info":
            raise OSError("simulated registry error")
        return (0, len(self.values), 0)

    def EnumValue(self, key, index):
        self.calls.append(("enum", key, index))
        if self.failure == "enum" and index == 2:
            raise OSError("simulated registry error")
        return self.values[index]


@pytest.fixture
def mocked_registry(monkeypatch):
    registry = _MockRegistry()
    monkeypatch.setitem(sys.modules, "winreg", registry)
    monkeypatch.setattr(windows, "require_windows", lambda: None)
    return registry


def test_registry_marker_observation_is_fixed_read_only_and_closes(mocked_registry):
    mocked_registry.values.append(("", b"ignored", 3))
    result = windows._observe_registry_marker()
    assert result == {
        "InstallationUuid": ("REG_SZ", "id"), "ManifestSha256": ("REG_SZ", "hash"),
        "EnrolledSid": ("REG_SZ", "sid"), "ProtocolVersion": ("REG_DWORD", 1),
        "RootVolume": ("REG_QWORD", 7), "RootFileId": ("REG_SZ", "file"),
        "ProvisioningStatus": ("REG_SZ", "READY"),
    }
    assert mocked_registry.calls[0] == ("open", mocked_registry.HKEY_LOCAL_MACHINE,
        r"SOFTWARE\ModelArena\Admission\v1", 0, mocked_registry.KEY_READ | mocked_registry.KEY_WOW64_64KEY)
    assert mocked_registry.calls[-1] == ("close",)
    assert [call[0] for call in mocked_registry.calls] == ["open", "info"] + ["enum"] * 8 + ["close"]
    with pytest.raises(TypeError):
        windows._observe_registry_marker("alternate")


@pytest.mark.parametrize("failure", ["missing_key", "access", "info", "enum", "missing_value", "extra",
                                      "wrong_type", "wrong_value_type", "duplicate"])
def test_registry_marker_fails_closed_on_mocked_errors(mocked_registry, failure):
    if failure in {"missing_key", "access", "info", "enum"}:
        mocked_registry.failure = failure
    elif failure == "missing_value":
        mocked_registry.values.pop()
    elif failure == "extra":
        mocked_registry.values.append(("Unexpected", "x", mocked_registry.REG_SZ))
    elif failure == "wrong_type":
        mocked_registry.values[0] = ("InstallationUuid", "id", mocked_registry.REG_DWORD)
    elif failure == "wrong_value_type":
        mocked_registry.values[3] = ("ProtocolVersion", True, mocked_registry.REG_DWORD)
    else:
        mocked_registry.values[-1] = mocked_registry.values[0]
    with pytest.raises(windows.WindowsAdmissionError, match="MARKER_"):
        windows._observe_registry_marker()
    assert all(call[0] in {"open", "info", "enum", "close"} for call in mocked_registry.calls)
    assert (mocked_registry.calls[-1] == ("close",)) == (failure not in {"missing_key", "access"})


def test_registry_marker_unsupported_platform_does_not_open(monkeypatch):
    registry = _MockRegistry()
    monkeypatch.setitem(sys.modules, "winreg", registry)
    monkeypatch.setattr(windows, "os", SimpleNamespace(name="posix"))
    with pytest.raises(windows.WindowsAdmissionError, match="UNSUPPORTED_PLATFORM"):
        windows._observe_registry_marker()
    assert registry.calls == []


def test_windows_adapter_module_does_not_import_registry_on_load(monkeypatch):
    import builtins
    import runpy
    original_import = builtins.__import__
    registry_imports = []

    def track_import(name, *args, **kwargs):
        if name == "winreg":
            registry_imports.append(name)
            raise AssertionError("registry imported while loading adapter module")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", track_import)
    runpy.run_path(str(Path(windows.__file__)))
    assert registry_imports == []


def _simulated_initial_observations():
    """Build independent expected bytes; no registry, filesystem or production state."""
    encode = lambda obj: json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode("utf-8")
    sha = lambda data: hashlib.sha256(data).hexdigest()
    identity = {"volume": 7, "file_id": "ab" * 16}
    manifest = {
        "format": 1, "installation_uuid": "12345678-1234-1234-1234-123456789abc",
        "enrolled_sid": "S-1-5-21-42", "protocol_min": 1, "protocol_max": 1, "host_layout": 2,
        "mutex_name": "Global\\ModelArena.Admission.Transition.v1", "root_identity": identity,
        "state_identity": identity, "witness_identity": identity, "database_identity": identity,
        "provisioned_utc": "2026-11-11T10:00:00.000000Z", "manifest_digest_algorithm": "sha256",
        "genesis_seed": "12" * 32, "genesis_txid": "34" * 32,
        "genesis_utc": "2026-11-11T10:00:01.000000Z",
    }
    raw = encode(manifest)
    marker = {"InstallationUuid": ("REG_SZ", manifest["installation_uuid"]),
              "ManifestSha256": ("REG_SZ", sha(raw)), "EnrolledSid": ("REG_SZ", manifest["enrolled_sid"]),
              "ProtocolVersion": ("REG_DWORD", 1), "RootVolume": ("REG_QWORD", 7),
              "RootFileId": ("REG_SZ", "ab" * 16), "ProvisioningStatus": ("REG_SZ", "READY")}
    state = {"authority": {"schema": 2, "protocol": 1, "installation": manifest["installation_uuid"],
                           "manifest_hash": sha(raw), "sid": manifest["enrolled_sid"], "seq": 0,
                           "txid": manifest["genesis_txid"], "generation": 0},
             "slot": {"phase": "IDLE", "owner_hash": None, "reservation": None, "generation": 0,
                      "role": None, "parent": None, "boot": None, "interval": None, "home": None,
                      "local": None, "ordinal": 0, "reason": None},
             "homes": [], "children": [], "operations": []}
    state_hash = sha(encode(state))
    event = {"seq": 0, "txid": manifest["genesis_txid"], "previous": None, "payload": state_hash,
             "kind": "GENESIS", "utc": manifest["genesis_utc"], "reservation": None, "reason": None}
    predecessor = sha(bytes.fromhex(manifest["genesis_seed"]))
    def frame(record, previous):
        body = {"previous": previous, "record": record}
        head = sha(encode(body))
        payload = encode({"body": body, "hash": head})
        return struct.pack(">I", len(payload)) + payload, head
    prepare, prepare_head = frame({"kind": "PREPARE", "seq": 0, "txid": manifest["genesis_txid"],
                                   "state_hash": state_hash, "event_hash": sha(encode(event))}, predecessor)
    commit, commit_head = frame({"kind": "COMMIT", "seq": 0, "txid": manifest["genesis_txid"],
                                 "prepare": prepare_head}, prepare_head)
    identities = {k: dict(identity) for k in ("root_identity", "state_identity", "witness_identity", "database_identity")}
    return [raw, marker, identities, 2, state, event, state_hash, prepare + commit, commit_head]


def test_simulated_initial_genesis_independent_bytes_and_hashes():
    observations = _simulated_initial_observations()
    raw, _, _, _, state, event, state_hash, witness, head = observations
    assert raw.startswith(b'{"database_identity":{"file_id":"abab')
    assert raw.endswith(b'"volume":7}}')
    assert canonical(json.loads(raw)) == raw
    assert digest(state) == state_hash
    assert event["payload"] == state_hash
    predecessor = hashlib.sha256(bytes.fromhex("12" * 32)).hexdigest()
    prepare, _, commit, computed_head = admission._records(state, predecessor, event)
    assert prepare + commit == witness
    assert computed_head == head
    assert head == hashlib.sha256(canonical(json.loads(commit[4:])["body"])).hexdigest()
    admission._validate_simulated_initial_genesis(*observations)


def test_production_genesis_anchor_uses_supplied_prefix_only():
    raw, marker, identities, version, _, event, _, witness, head = _simulated_initial_observations()
    assert admission._validate_production_genesis_anchor(
        raw, marker, identities, version, event, witness, head) is None


@pytest.mark.parametrize("change", ["event", "witness", "head", "marker", "identity", "version", "manifest"])
def test_production_genesis_anchor_rejects_changed_observations(change):
    raw, marker, identities, version, _, event, _, witness, head = deepcopy(_simulated_initial_observations())
    if change == "event": event["kind"] = "OTHER"
    elif change == "witness": witness = witness[:-1]
    elif change == "head": head = "0" * 64
    elif change == "marker": marker["ProvisioningStatus"] = ("REG_SZ", "PROVISIONING")
    elif change == "identity": identities["database_identity"]["volume"] += 1
    elif change == "version": version = 1
    elif change == "manifest": raw += b" "
    with pytest.raises(Blocked, match="SIMULATED_INITIAL_GENESIS_INVALID"):
        admission._validate_production_genesis_anchor(raw, marker, identities, version, event, witness, head)


def _simulated_later_history(state_change=None):
    raw, marker, identities, version, state, genesis, _, witness, genesis_head = _simulated_initial_observations()
    encode = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False, allow_nan=False).encode("utf-8")
    sha = lambda value: hashlib.sha256(value).hexdigest()
    state = deepcopy(state)
    state["authority"]["seq"] = 1
    state["authority"]["txid"] = "56" * 32
    if state_change is not None:
        state_change(state)
    state_hash = sha(encode(state))
    event = {"seq": 1, "txid": "56" * 32, "previous": sha(encode(genesis)),
             "payload": state_hash, "kind": "SYNTHETIC", "utc": "2026-11-11T10:00:02.000000Z",
             "reservation": None, "reason": None}

    def frame(record, previous):
        body = {"previous": previous, "record": record}
        head = sha(encode(body))
        payload = encode({"body": body, "hash": head})
        return struct.pack(">I", len(payload)) + payload, head

    prepare, prepare_head = frame({"kind": "PREPARE", "seq": 1, "txid": event["txid"],
                                   "state_hash": state_hash, "event_hash": sha(encode(event))}, genesis_head)
    commit, head = frame({"kind": "COMMIT", "seq": 1, "txid": event["txid"],
                           "prepare": prepare_head}, prepare_head)
    rows = [(0, encode(genesis).decode(), sha(encode(genesis))),
            (1, encode(event).decode(), sha(encode(event)))]
    return [raw, marker, identities, version, state, state_hash, witness + prepare + commit, head, rows]


def test_production_history_accepts_linked_supplied_later_records():
    assert admission._validate_production_history(*_simulated_later_history()) is None


def test_production_observations_validate_layout_with_actual_manifest_hash():
    observations = _simulated_later_history()
    assert admission._validate_production_observations(*observations) is None
    assert observations[4]["authority"]["manifest_hash"] == hashlib.sha256(observations[0]).hexdigest()


@pytest.mark.parametrize("key,value", [("sid", "S-1-5-21-43"), ("schema", 1),
                                        ("manifest_hash", "0" * 64), ("installation", "other")])
def test_production_observations_reject_rehashed_invalid_state(key, value):
    observations = _simulated_later_history(lambda state: state["authority"].__setitem__(key, value))
    with pytest.raises(Blocked):
        admission._validate_production_observations(*observations)


@pytest.mark.parametrize("change", ["torn", "head", "state", "event", "sequence", "missing_commit", "genesis"])
def test_production_history_rejects_uncertain_supplied_records(change):
    observations = deepcopy(_simulated_later_history())
    if change == "torn": observations[6] = observations[6][:-1]
    elif change == "head": observations[7] = "0" * 64
    elif change == "state": observations[4]["authority"]["seq"] = 2
    elif change == "event": observations[8][1] = (1, observations[8][1][1] + " ", observations[8][1][2])
    elif change == "sequence": observations[8][1] = (2, *observations[8][1][1:])
    elif change == "missing_commit": observations[6] = observations[6][:len(_simulated_initial_observations()[7])]
    elif change == "genesis": observations[1]["ProvisioningStatus"] = ("REG_SZ", "PROVISIONING")
    with pytest.raises(Blocked, match="TRANSITION_UNCERTAIN"):
        admission._validate_production_history(*observations)


@pytest.mark.parametrize("change", [
    "missing_marker", "marker_extra", "marker_type", "marker_bool", "provisioning", "digest", "sid",
    "identity", "db_version", "state_schema", "state_protocol", "state_hash", "event", "torn",
    "reordered", "head", "missing_state", "missing_event", "duplicate", "noncanonical",
    "format", "protocol", "layout", "extra", "missing_field", "bad_sid", "seed", "txid", "timestamp", "installation", "fixture",
])
def test_simulated_initial_genesis_rejects_bad_observations(change):
    observations = deepcopy(_simulated_initial_observations())
    raw, marker, identities, _, state, event, _, witness, _ = observations
    if change == "missing_marker": observations[1] = None
    elif change == "marker_extra": marker["Unexpected"] = ("REG_SZ", "x")
    elif change == "marker_type": marker["ProtocolVersion"] = ("REG_SZ", 1)
    elif change == "marker_bool": marker["ProtocolVersion"] = ("REG_DWORD", True)
    elif change == "provisioning": marker["ProvisioningStatus"] = ("REG_SZ", "PROVISIONING")
    elif change == "digest": marker["ManifestSha256"] = ("REG_SZ", "0" * 64)
    elif change == "sid": marker["EnrolledSid"] = ("REG_SZ", "S-1-5-21-43")
    elif change == "identity": identities["database_identity"]["volume"] = 8
    elif change == "db_version": observations[3] = 1
    elif change == "state_schema": state["authority"]["schema"] = 1
    elif change == "state_protocol": state["authority"]["protocol"] = 2
    elif change == "state_hash": observations[6] = "0" * 64
    elif change == "event": event["utc"] = "2026-11-11T10:00:02.000000Z"
    elif change == "torn": observations[7] = witness[:-1]
    elif change == "reordered": observations[7] = witness[4:] + witness[:4]
    elif change == "head": observations[8] = "0" * 64
    elif change == "missing_state": observations[4] = None
    elif change == "missing_event": observations[5] = None
    elif change == "duplicate": observations[0] = b'{"format":1,' + raw[1:]
    elif change == "noncanonical": observations[0] = raw + b" "
    else:
        manifest = json.loads(raw)
        if change == "format": manifest["format"] = 2
        elif change == "protocol": manifest["protocol_min"] = 2
        elif change == "layout": manifest["host_layout"] = 1
        elif change == "extra": manifest["unexpected"] = 1
        elif change == "missing_field": del manifest["genesis_seed"]
        elif change == "bad_sid": manifest["enrolled_sid"] = "S-1-5-4294967296"
        elif change == "seed": manifest["genesis_seed"] = "56" * 32
        elif change == "txid": manifest["genesis_txid"] = "78" * 32
        elif change == "timestamp": manifest["genesis_utc"] = "2026-11-11T10:00:03.000000Z"
        elif change == "installation": manifest["installation_uuid"] = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        elif change == "fixture": manifest = {"format": 2, "test": True, "seed": "12" * 32}
        observations[0] = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        marker["ManifestSha256"] = ("REG_SZ", hashlib.sha256(observations[0]).hexdigest())
        if change == "installation": marker["InstallationUuid"] = ("REG_SZ", manifest["installation_uuid"])
    with pytest.raises(Blocked, match="SIMULATED_INITIAL_GENESIS_INVALID"):
        admission._validate_simulated_initial_genesis(*observations)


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
    def unavailable():
        raise windows.WindowsAdmissionError("MARKER_UNAVAILABLE")
    monkeypatch.setattr(windows, "_observe_registry_marker", unavailable)
    gate = Admission.for_production()
    with pytest.raises(Blocked, match="MARKER_UNAVAILABLE"):
        gate.inspect_authority()
    monkeypatch.setattr(windows.os, "name", "posix")
    with pytest.raises(windows.WindowsAdmissionError, match="UNSUPPORTED_PLATFORM"):
        Admission.for_production()


@pytest.fixture
def simulated_production_bootstrap(tmp_path, monkeypatch):
    """Fresh files only; all registry, identity and security boundaries are mocked."""
    from scripts import provision_admission as provision
    sid = "S-1-5-21-16909060"
    root = tmp_path / "ModelArena" / "Admission" / "v1"
    registry = {}

    def fresh(path):
        if registry or path.parents[1].exists():
            raise windows.WindowsAdmissionError("PROVISION_EXISTING_OR_UNAVAILABLE")
    def marker_start(_sid):
        registry["ProvisioningStatus"] = ("REG_SZ", "PROVISIONING")
    def marker_finish(values, *, ready=False):
        assert registry["ProvisioningStatus"] == ("REG_SZ", "PROVISIONING")
        if ready:
            assert registry == values
            registry["ProvisioningStatus"] = ("REG_SZ", "READY")
        else:
            registry.update(values)
    def directory(path, _sid, *, leaf=False):
        path.mkdir()
    def file(path, _sid, *, writable):
        path.touch(exist_ok=False)
    @contextmanager
    def pins(paths):
        yield {str(path): windows.FileIdentity(path.stat().st_dev, f"{path.stat().st_ino:032x}")
               for path in paths}
    class Mutex:
        abandoned = False
        def __init__(self, *_): pass
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def close(self): pass
    for name, fn in (("_provision_check_fresh", fresh), ("_provision_marker_start", marker_start),
                     ("_provision_marker_finish", marker_finish), ("_provision_directory", directory),
                     ("_provision_file", file), ("pinned_paths", pins),
                     ("_observe_registry_marker", lambda: dict(registry)),
                     ("_observe_registry_security", lambda _sid: None),
                     ("_validate_production_security", lambda _paths, _sid: None),
                     ("production_location", lambda: root)):
        monkeypatch.setattr(windows, name, fn)
    monkeypatch.setattr(admission, "pinned_paths", pins)
    monkeypatch.setattr(admission, "WindowsMutex", Mutex)
    monkeypatch.setattr(admission, "process_identity", lambda: SimpleNamespace(sid=sid))
    monkeypatch.setattr(admission, "require_windows", lambda: None)
    return SimpleNamespace(root=root, sid=sid, registry=registry, provision=provision)


def test_simulated_production_bootstrap_genesis_and_later_witness(simulated_production_bootstrap):
    fixture = simulated_production_bootstrap
    fixture.provision._bootstrap(fixture.root, fixture.sid)
    manifest = json.loads((fixture.root / "authority.json").read_bytes())
    assert (manifest["format"], manifest["protocol_min"], manifest["host_layout"]) == (1, 1, 2)
    gate = Admission.for_production()
    assert gate._inspect_production().seq == 0
    with pytest.raises(Blocked, match="PRODUCTION_UNQUALIFIED"):
        gate.inspect_authority()
    database, witness = fixture.root / "state" / "host.sqlite3", fixture.root / "witness" / "transitions.log"
    with admission._connection(database) as db:
        state, _, head = admission._load(db)
        previous = db.execute("SELECT hash FROM events WHERE seq=0").fetchone()[0]
        state["authority"].update(seq=1, txid="56" * 32)
        event = admission._event(state, previous, "SYNTHETIC")
        prepare, _, commit, next_head = admission._records(state, head, event)
        admission._append(witness, prepare)
        admission._save(db, state, next_head, event)
        db.commit()
        admission._append(witness, commit)
    assert gate._inspect_production().seq == 1
    with pytest.raises(Blocked, match="PRODUCTION_UNQUALIFIED"):
        gate.reserve("initial", None, "", "")


def test_simulated_sqlite_probe_removes_only_its_own_files(simulated_production_bootstrap):
    fixture = simulated_production_bootstrap
    fixture.provision._bootstrap(fixture.root, fixture.sid)
    state_dir = fixture.root / "state"
    before = {path.name: path.read_bytes() for path in state_dir.iterdir() if path.is_file()}
    fixture.provision._probe(fixture.root)
    assert before == {path.name: path.read_bytes() for path in state_dir.iterdir() if path.is_file()}


def test_simulated_effective_rights_reject_extra_and_unknown(simulated_production_bootstrap):
    fixture = simulated_production_bootstrap
    root = fixture.root
    paths = (root, root / "state", root / "witness", root / "state" / "host.sqlite3",
             root / "witness" / "transitions.log", root / "authority.json", root.parent, root.parents[1])
    masks = (0x1200A9, 0x1201BF, 0x1201BF, 0x13019F, 0x13019F, 0x120089, 0x1200A9, 0x1200A9)
    rights = {"registry_parent": 0x20019, "registry_admission": 0x20019, "marker": 0x20019}
    rights.update({str(path): mask for path, mask in zip(paths, masks)})
    fixture.provision._check_effective_rights(paths, rights)
    rights["marker"] |= 0x2
    with pytest.raises(windows.WindowsAdmissionError, match="EFFECTIVE_RIGHTS_UNEXPECTED"):
        fixture.provision._check_effective_rights(paths, rights)
    del rights["marker"]
    with pytest.raises(windows.WindowsAdmissionError, match="EFFECTIVE_RIGHTS_UNKNOWN"):
        fixture.provision._check_effective_rights(paths, rights)


@pytest.mark.parametrize("failure", ["missing_marker", "wrong_sid", "missing_store", "missing_manifest",
                                      "missing_witness", "wrong_identity", "replaced_store", "security", "version", "sidecar",
                                      "torn_witness", "db_only", "witness_only"])
def test_simulated_production_reader_refuses_loss_without_repair(simulated_production_bootstrap, monkeypatch, failure):
    fixture = simulated_production_bootstrap
    fixture.provision._bootstrap(fixture.root, fixture.sid)
    database, witness = fixture.root / "state" / "host.sqlite3", fixture.root / "witness" / "transitions.log"
    if failure == "missing_marker":
        fixture.registry.clear()
    elif failure == "wrong_sid":
        fixture.registry["EnrolledSid"] = ("REG_SZ", "S-1-5-21-43")
    elif failure == "missing_store":
        database.unlink()
    elif failure == "missing_manifest":
        (fixture.root / "authority.json").unlink()
    elif failure == "missing_witness":
        witness.unlink()
    elif failure == "wrong_identity":
        fixture.registry["RootFileId"] = ("REG_SZ", "0" * 32)
    elif failure == "replaced_store":
        original_pins = admission.pinned_paths
        @contextmanager
        def replaced(paths):
            with original_pins(paths) as ids:
                identity = ids[str(database)]
                ids[str(database)] = windows.FileIdentity(identity.volume, "f" * 32)
                yield ids
        monkeypatch.setattr(admission, "pinned_paths", replaced)
    elif failure == "security":
        def denied(_sid):
            raise windows.WindowsAdmissionError("MARKER_SECURITY")
        monkeypatch.setattr(windows, "_observe_registry_security", denied)
    elif failure == "version":
        with sqlite3.connect(database) as db:
            db.execute("PRAGMA user_version=1")
    elif failure == "sidecar":
        Path(str(database) + "-journal").write_bytes(b"simulated unfinished transaction")
    elif failure == "torn_witness":
        witness.write_bytes(witness.read_bytes()[:-1])
    elif failure == "db_only":
        with sqlite3.connect(database) as db:
            db.execute("DELETE FROM events")
    else:
        witness.write_bytes(b"")
    before = {str(path): path.read_bytes() for path in fixture.root.rglob("*") if path.is_file()}
    marker_before = dict(fixture.registry)
    with pytest.raises(Blocked):
        Admission.for_production()._inspect_production()
    assert before == {str(path): path.read_bytes() for path in fixture.root.rglob("*") if path.is_file()}
    assert fixture.registry == marker_before


def test_simulated_bootstrap_interruption_and_rerun_preserve_evidence(simulated_production_bootstrap, monkeypatch):
    fixture = simulated_production_bootstrap
    def interrupted(*_args, **_kwargs):
        raise OSError("simulated interruption")
    monkeypatch.setattr(windows, "_provision_file", interrupted)
    with pytest.raises(OSError, match="simulated interruption"):
        fixture.provision._bootstrap(fixture.root, fixture.sid)
    assert fixture.registry == {"ProvisioningStatus": ("REG_SZ", "PROVISIONING")}
    before = sorted(str(path.relative_to(fixture.root)) for path in fixture.root.rglob("*"))
    with pytest.raises(windows.WindowsAdmissionError, match="PROVISION_EXISTING_OR_UNAVAILABLE"):
        fixture.provision._bootstrap(fixture.root, fixture.sid)
    assert before == sorted(str(path.relative_to(fixture.root)) for path in fixture.root.rglob("*"))


def test_simulated_bootstrap_validation_failure_never_publishes_ready(simulated_production_bootstrap, monkeypatch):
    fixture = simulated_production_bootstrap
    calls = []
    def security(_paths, _sid):
        calls.append(1)
        if len(calls) == 2:
            raise windows.WindowsAdmissionError("PATH_SECURITY")
    monkeypatch.setattr(windows, "_validate_production_security", security)
    with pytest.raises(windows.WindowsAdmissionError, match="PATH_SECURITY"):
        fixture.provision._bootstrap(fixture.root, fixture.sid)
    assert fixture.registry["ProvisioningStatus"] == ("REG_SZ", "PROVISIONING")
    before = {str(path): path.read_bytes() for path in fixture.root.rglob("*") if path.is_file()}
    with pytest.raises(windows.WindowsAdmissionError, match="PROVISION_EXISTING_OR_UNAVAILABLE"):
        fixture.provision._bootstrap(fixture.root, fixture.sid)
    assert before == {str(path): path.read_bytes() for path in fixture.root.rglob("*") if path.is_file()}


def test_simulated_completed_bootstrap_rejects_rerun(simulated_production_bootstrap):
    fixture = simulated_production_bootstrap
    fixture.provision._bootstrap(fixture.root, fixture.sid)
    before = {str(path): path.read_bytes() for path in fixture.root.rglob("*") if path.is_file()}
    marker = dict(fixture.registry)
    with pytest.raises(windows.WindowsAdmissionError, match="PROVISION_EXISTING_OR_UNAVAILABLE"):
        fixture.provision._bootstrap(fixture.root, fixture.sid)
    assert fixture.registry == marker
    assert before == {str(path): path.read_bytes() for path in fixture.root.rglob("*") if path.is_file()}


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
