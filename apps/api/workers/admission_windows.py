"""Lazy, dependency-free Win32 admission adapters. No import-time OS access."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import ctypes as c
from ctypes import wintypes as w
from dataclasses import dataclass
import os
from pathlib import Path
import re
import struct
import threading
from typing import Iterator


class WindowsAdmissionError(RuntimeError):
    """Bounded diagnostic, never an invitation to use an alternate authority."""


def require_windows() -> None:
    if os.name != "nt":
        raise WindowsAdmissionError("UNSUPPORTED_PLATFORM")


def _validate_simulated_registry_dacl(observation: dict, enrolled_sid: str) -> None:
    """Check an in-memory canonical profile, not actual or effective Windows rights."""
    system_sid = "S-1-5-18"
    administrators_sid = "S-1-5-32-544"
    if (type(enrolled_sid) is not str or len(enrolled_sid) > 184
            or re.fullmatch(r"S-1-(?:0|[1-9][0-9]*)(?:-(?:0|[1-9][0-9]*))*", enrolled_sid) is None):
        raise WindowsAdmissionError("SIMULATED_REGISTRY_DACL_INVALID")
    parts = enrolled_sid.split("-")
    if (int(parts[2]) >= 2**48 or len(parts[3:]) > 15
            or any(int(part) >= 2**32 for part in parts[3:])
            or enrolled_sid in {system_sid, administrators_sid, "S-1-1-0", "S-1-5-32-545", "S-1-5-11"}):
        raise WindowsAdmissionError("SIMULATED_REGISTRY_DACL_INVALID")
    if (type(observation) is not dict or set(observation) != {"owner", "dacl_present", "dacl_protected", "aces"}
            or observation["owner"] != administrators_sid or observation["dacl_present"] is not True
            or observation["dacl_protected"] is not True or type(observation["aces"]) is not list
            or len(observation["aces"]) != 3):
        raise WindowsAdmissionError("SIMULATED_REGISTRY_DACL_INVALID")
    expected = {system_sid: 0xF003F, administrators_sid: 0xF003F, enrolled_sid: 0x20019}
    seen: set[str] = set()
    for ace in observation["aces"]:
        if (type(ace) is not dict or set(ace) != {"type", "flags", "sid", "mask"}
                or ace["type"] != "allow" or type(ace["flags"]) is not int or ace["flags"] != 0
                or type(ace["sid"]) is not str or ace["sid"] not in expected or ace["sid"] in seen
                or type(ace["mask"]) is not int or ace["mask"] != expected[ace["sid"]]):
            raise WindowsAdmissionError("SIMULATED_REGISTRY_DACL_INVALID")
        seen.add(ace["sid"])
    if seen != set(expected):
        raise WindowsAdmissionError("SIMULATED_REGISTRY_DACL_INVALID")


def _parse_simulated_registry_descriptor(data: bytes, enrolled_sid: str) -> dict:
    """Parse only the approved synthetic subset; never inspect a Windows object."""
    def invalid() -> None:
        raise WindowsAdmissionError("SIMULATED_DESCRIPTOR_INVALID")

    if type(data) is not bytes or not 20 <= len(data) <= 1024:
        invalid()
    revision, reserved, control, owner_offset, group_offset, sacl_offset, dacl_offset = struct.unpack_from(
        "<BBHIIII", data)
    if (revision != 1 or reserved != 0 or control != 0x9004 or group_offset != 0 or sacl_offset != 0
            or owner_offset < 20 or dacl_offset < 20 or owner_offset % 4 or dacl_offset % 4):
        invalid()

    def sid_at(offset: int, limit: int) -> tuple[str, int]:
        if offset < 20 or offset + 8 > limit:
            invalid()
        revision, count = data[offset], data[offset + 1]
        end = offset + 8 + 4 * count
        if revision != 1 or count > 15 or end > limit:
            invalid()
        authority = int.from_bytes(data[offset + 2:offset + 8], "big")
        if authority >= 2**32:
            invalid()
        values = [int.from_bytes(data[pos:pos + 4], "little") for pos in range(offset + 8, end, 4)]
        return "S-1-" + str(authority) + "".join("-" + str(value) for value in values), end

    owner, owner_end = sid_at(owner_offset, len(data))
    if dacl_offset + 8 > len(data):
        invalid()
    acl_revision, sbz1, acl_size, ace_count, sbz2 = struct.unpack_from("<BBHHH", data, dacl_offset)
    acl_end = dacl_offset + acl_size
    if (acl_revision != 2 or sbz1 != 0 or sbz2 != 0 or ace_count != 3
            or acl_size < 8 or acl_end > len(data)):
        invalid()
    aces = []
    position = dacl_offset + 8
    for _ in range(ace_count):
        if position % 4 or position + 8 > acl_end:
            invalid()
        ace_type, flags, ace_size, mask = struct.unpack_from("<BBHI", data, position)
        ace_end = position + ace_size
        if ace_type != 0 or flags != 0 or ace_size < 16 or ace_size % 4 or ace_end > acl_end:
            invalid()
        sid, sid_end = sid_at(position + 8, ace_end)
        if sid_end != ace_end:
            invalid()
        aces.append({"type": "allow", "flags": flags, "sid": sid, "mask": mask})
        position = ace_end
    if position != acl_end or not ((owner_offset == 20 and owner_end == dacl_offset and acl_end == len(data))
                                   or (dacl_offset == 20 and acl_end == owner_offset and owner_end == len(data))):
        invalid()
    observation = {"owner": owner, "dacl_present": True, "dacl_protected": True, "aces": aces}
    _validate_simulated_registry_dacl(observation, enrolled_sid)
    return observation


def _observe_registry_marker() -> dict[str, tuple[str, str | int]]:
    """Read marker observations only; this does not qualify an authority."""
    require_windows()
    import winreg

    expected = {
        "InstallationUuid": (winreg.REG_SZ, "REG_SZ", str),
        "ManifestSha256": (winreg.REG_SZ, "REG_SZ", str),
        "EnrolledSid": (winreg.REG_SZ, "REG_SZ", str),
        "ProtocolVersion": (winreg.REG_DWORD, "REG_DWORD", int),
        "RootVolume": (winreg.REG_QWORD, "REG_QWORD", int),
        "RootFileId": (winreg.REG_SZ, "REG_SZ", str),
        "ProvisioningStatus": (winreg.REG_SZ, "REG_SZ", str),
    }
    observations: dict[str, tuple[str, str | int]] = {}
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\ModelArena\Admission\v1",
                            0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            _, count, _ = winreg.QueryInfoKey(key)
            if type(count) is not int or not 0 <= count <= len(expected) + 1:
                raise WindowsAdmissionError("MARKER_INVALID")
            for index in range(count):
                name, value, kind = winreg.EnumValue(key, index)
                if name == "":
                    continue
                if name not in expected or name in observations:
                    raise WindowsAdmissionError("MARKER_INVALID")
                expected_type, label, value_type = expected[name]
                if type(kind) is not int or kind != expected_type or type(value) is not value_type:
                    raise WindowsAdmissionError("MARKER_INVALID")
                observations[name] = (label, value)
            if set(observations) != set(expected):
                raise WindowsAdmissionError("MARKER_INVALID")
    except FileNotFoundError:
        raise WindowsAdmissionError("MARKER_UNAVAILABLE") from None
    except OSError:
        raise WindowsAdmissionError("MARKER_READ") from None
    return observations


def _observe_registry_security(enrolled_sid: str) -> None:
    """Acquire the fixed key's descriptor and enforce the accepted strict subset.

    Native output outside that subset is unavailable, not a reason to reinterpret
    or relax the accepted descriptor parser.
    """
    require_windows()
    import winreg

    try:
        for name in (r"SOFTWARE\ModelArena", r"SOFTWARE\ModelArena\Admission",
                     r"SOFTWARE\ModelArena\Admission\v1"):
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, name,
                                0, 0x00020000 | winreg.KEY_WOW64_64KEY) as key:
                size = w.DWORD()
                get = _fn(_dll("advapi32"), "RegGetKeySecurity", w.LONG, w.HANDLE,
                          w.DWORD, c.c_void_p, c.POINTER(w.DWORD))
                result = get(int(key), 1 | 4, None, c.byref(size))
                if result != 122 or not 20 <= size.value <= 1024:
                    raise WindowsAdmissionError("MARKER_SECURITY")
                descriptor = c.create_string_buffer(size.value)
                if get(int(key), 1 | 4, descriptor, c.byref(size)) != 0 or not 20 <= size.value <= 1024:
                    raise WindowsAdmissionError("MARKER_SECURITY")
                _parse_simulated_registry_descriptor(descriptor.raw[:size.value], enrolled_sid)
    except WindowsAdmissionError:
        raise
    except OSError:
        raise WindowsAdmissionError("MARKER_SECURITY") from None


def _validate_production_security(paths: tuple[Path, ...], enrolled_sid: str) -> None:
    """Validate the fixed protected object ACL profiles while paths are pinned."""
    if len(paths) != 8:
        raise WindowsAdmissionError("PATH_SECURITY")
    system, administrators = "S-1-5-18", "S-1-5-32-544"
    profiles = (
        {(system, 0, 0x1F01FF), (administrators, 0, 0x1F01FF), (enrolled_sid, 0, 0x1200A9)},
        {(system, 3, 0x1F01FF), (administrators, 3, 0x1F01FF),
         (enrolled_sid, 0, 0x1201BF), (enrolled_sid, 9, 0x13019F)},
        {(system, 3, 0x1F01FF), (administrators, 3, 0x1F01FF),
         (enrolled_sid, 0, 0x1201BF), (enrolled_sid, 9, 0x13019F)},
        {(system, 0, 0x1F01FF), (administrators, 0, 0x1F01FF), (enrolled_sid, 0, 0x13019F)},
        {(system, 0, 0x1F01FF), (administrators, 0, 0x1F01FF), (enrolled_sid, 0, 0x13019F)},
        {(system, 0, 0x1F01FF), (administrators, 0, 0x1F01FF), (enrolled_sid, 0, 0x120089)},
        {(system, 0, 0x1F01FF), (administrators, 0, 0x1F01FF), (enrolled_sid, 0, 0x1200A9)},
        {(system, 0, 0x1F01FF), (administrators, 0, 0x1F01FF), (enrolled_sid, 0, 0x1200A9)},
    )
    adv, kernel = _dll("advapi32"), _dll("kernel32")
    get = _fn(adv, "GetNamedSecurityInfoW", w.DWORD, w.LPCWSTR, c.c_int, w.DWORD,
              c.POINTER(c.c_void_p), c.c_void_p, c.POINTER(c.c_void_p), c.c_void_p,
              c.POINTER(c.c_void_p))
    for path, expected in zip(paths, profiles):
        owner, dacl, descriptor = c.c_void_p(), c.c_void_p(), c.c_void_p()
        if get(str(path), 1, 1 | 4, c.byref(owner), None, c.byref(dacl), None, c.byref(descriptor)):
            raise WindowsAdmissionError("PATH_SECURITY")
        try:
            control, revision = w.WORD(), w.DWORD()
            _check(_fn(adv, "GetSecurityDescriptorControl", w.BOOL, c.c_void_p,
                       c.POINTER(w.WORD), c.POINTER(w.DWORD))(
                           descriptor, c.byref(control), c.byref(revision)), "PATH_SECURITY")
            if not owner or not dacl or _sid_text(owner) != administrators or not control.value & 0x1000:
                raise WindowsAdmissionError("PATH_SECURITY")
            count = c.cast(dacl, c.POINTER(w.WORD))[2]
            if count != len(expected):
                raise WindowsAdmissionError("PATH_SECURITY")
            observed = set()
            for index in range(count):
                ace = c.c_void_p()
                _check(_fn(adv, "GetAce", w.BOOL, c.c_void_p, w.DWORD,
                           c.POINTER(c.c_void_p))(dacl, index, c.byref(ace)), "PATH_SECURITY")
                header = c.cast(ace, c.POINTER(c.c_ubyte))
                if header[0] != 0:
                    raise WindowsAdmissionError("PATH_SECURITY")
                mask = c.cast(ace.value + 4, c.POINTER(w.DWORD))[0]
                entry = (_sid_text(ace.value + 8), header[1], mask)
                if entry in observed:
                    raise WindowsAdmissionError("PATH_SECURITY")
                observed.add(entry)
            if observed != expected:
                raise WindowsAdmissionError("PATH_SECURITY")
        finally:
            _fn(kernel, "LocalFree", c.c_void_p, c.c_void_p)(descriptor)


@contextmanager
def _security_attributes(sddl: str):
    class Attributes(c.Structure):
        _fields_ = [("length", w.DWORD), ("descriptor", c.c_void_p), ("inherit", w.BOOL)]

    descriptor = c.c_void_p()
    _check(_fn(_dll("advapi32"), "ConvertStringSecurityDescriptorToSecurityDescriptorW",
               w.BOOL, w.LPCWSTR, w.DWORD, c.POINTER(c.c_void_p), c.c_void_p)(
                   sddl, 1, c.byref(descriptor), None), "PROVISION_SECURITY")
    try:
        yield Attributes(c.sizeof(Attributes), descriptor, False)
    finally:
        _fn(_dll("kernel32"), "LocalFree", c.c_void_p, c.c_void_p)(descriptor)


def _provision_sid(sid: str) -> None:
    _validate_simulated_registry_dacl({
        "owner": "S-1-5-32-544", "dacl_present": True, "dacl_protected": True,
        "aces": [{"type": "allow", "flags": 0, "sid": principal, "mask": mask}
                 for principal, mask in (("S-1-5-18", 0xF003F),
                                          ("S-1-5-32-544", 0xF003F), (sid, 0x20019))],
    }, sid)


def _provision_check_fresh(root: Path) -> None:
    """Refuse any existing or inaccessible fixed bootstrap target."""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\ModelArena",
                            0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY):
            raise WindowsAdmissionError("PROVISION_EXISTING_OR_UNAVAILABLE")
    except FileNotFoundError:
        pass
    except OSError:
        raise WindowsAdmissionError("PROVISION_EXISTING_OR_UNAVAILABLE") from None
    try:
        root.parents[1].lstat()
    except FileNotFoundError:
        return
    except OSError:
        raise WindowsAdmissionError("PROVISION_EXISTING_OR_UNAVAILABLE") from None
    raise WindowsAdmissionError("PROVISION_EXISTING_OR_UNAVAILABLE")


def _provision_marker_start(sid: str) -> None:
    """Create the fixed marker exclusively, leaving PROVISIONING on interruption."""
    _provision_sid(sid)
    import winreg
    adv = _dll("advapi32")
    created = []
    sddl = f"O:BAD:P(A;;KA;;;SY)(A;;KA;;;BA)(A;;KR;;;{sid})"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, "SOFTWARE", 0,
                            winreg.KEY_CREATE_SUB_KEY | winreg.KEY_WOW64_64KEY) as software, \
                _security_attributes(sddl) as attributes:
            parent = int(software)
            create = _fn(adv, "RegCreateKeyExW", w.LONG, w.HANDLE, w.LPCWSTR, w.DWORD,
                         w.LPWSTR, w.DWORD, w.DWORD, c.c_void_p, c.POINTER(w.HANDLE), c.POINTER(w.DWORD))
            for name in ("ModelArena", "Admission", "v1"):
                handle, disposition = w.HANDLE(), w.DWORD()
                result = create(parent, name, 0, None, 0, 0xF003F | 0x100,
                                c.byref(attributes), c.byref(handle), c.byref(disposition))
                if result or disposition.value != 1:
                    if handle:
                        _fn(adv, "RegCloseKey", w.LONG, w.HANDLE)(handle)
                    raise WindowsAdmissionError("PROVISION_EXISTING_OR_UNAVAILABLE")
                created.append(handle)
                parent = handle.value
        _provision_marker_value(created[-1], "ProvisioningStatus", "REG_SZ", "PROVISIONING")
    finally:
        for handle in reversed(created):
            _fn(adv, "RegCloseKey", w.LONG, w.HANDLE)(handle)


def _provision_marker_value(handle, name: str, kind: str, value: str | int) -> None:
    if kind == "REG_SZ":
        buffer = c.create_unicode_buffer(value)
        code, length = 1, c.sizeof(buffer)
    elif kind == "REG_DWORD":
        buffer = w.DWORD(value)
        code, length = 4, c.sizeof(buffer)
    elif kind == "REG_QWORD":
        buffer = c.c_ulonglong(value)
        code, length = 11, c.sizeof(buffer)
    else:
        raise WindowsAdmissionError("PROVISION_MARKER")
    result = _fn(_dll("advapi32"), "RegSetValueExW", w.LONG, w.HANDLE, w.LPCWSTR,
                 w.DWORD, w.DWORD, c.c_void_p, w.DWORD)(handle, name, 0, code,
                                                         c.byref(buffer), length)
    if result:
        raise WindowsAdmissionError("PROVISION_MARKER")


def _provision_marker_finish(values: dict[str, tuple[str, str | int]], *, ready: bool = False) -> None:
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\ModelArena\Admission\v1",
                            0, winreg.KEY_SET_VALUE | winreg.KEY_QUERY_VALUE | winreg.KEY_WOW64_64KEY) as key:
            if winreg.QueryValueEx(key, "ProvisioningStatus") != ("PROVISIONING", winreg.REG_SZ):
                raise WindowsAdmissionError("PROVISION_MARKER")
            if ready:
                if _observe_registry_marker() != values:
                    raise WindowsAdmissionError("PROVISION_MARKER")
                _provision_marker_value(int(key), "ProvisioningStatus", "REG_SZ", "READY")
            else:
                for name, (kind, value) in values.items():
                    if name != "ProvisioningStatus":
                        _provision_marker_value(int(key), name, kind, value)
    except OSError:
        raise WindowsAdmissionError("PROVISION_MARKER") from None


def _provision_directory(path: Path, sid: str, *, leaf: bool = False) -> None:
    _provision_sid(sid)
    if leaf:
        sddl = (f"O:BAD:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
                f"(A;;0x001201bf;;;{sid})(A;OIIO;0x0013019f;;;{sid})")
    else:
        sddl = f"O:BAD:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;0x001200a9;;;{sid})"
    with _security_attributes(sddl) as attributes:
        _check(_fn(_dll("kernel32"), "CreateDirectoryW", w.BOOL, w.LPCWSTR, c.c_void_p)(
            str(path), c.byref(attributes)), "PROVISION_EXISTING_OR_UNAVAILABLE")


def _provision_file(path: Path, sid: str, *, writable: bool) -> None:
    _provision_sid(sid)
    mask = "0x0013019f" if writable else "0x00120089"
    sddl = f"O:BAD:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;{mask};;;{sid})"
    with _security_attributes(sddl) as attributes:
        handle = _fn(_dll("kernel32"), "CreateFileW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD,
                     c.c_void_p, w.DWORD, w.DWORD, w.HANDLE)(
                         str(path), 0xC0000000, 0, c.byref(attributes), 1, 0x80, None)
        if handle == c.c_void_p(-1).value:
            raise WindowsAdmissionError("PROVISION_EXISTING_OR_UNAVAILABLE")
        _fn(_dll("kernel32"), "CloseHandle", w.BOOL, w.HANDLE)(handle)


def _qualification_effective_rights(paths: tuple[Path, ...]) -> dict[str, int]:
    """Use the current token, including enabled groups, for fixed object rights."""
    import winreg

    class GenericMapping(c.Structure):
        _fields_ = [("read", w.DWORD), ("write", w.DWORD), ("execute", w.DWORD), ("all", w.DWORD)]

    adv, kernel = _dll("advapi32"), _dll("kernel32")
    token, impersonation = w.HANDLE(), w.HANDLE()
    close = _fn(kernel, "CloseHandle", w.BOOL, w.HANDLE)
    _check(_fn(adv, "OpenProcessToken", w.BOOL, w.HANDLE, w.DWORD, c.POINTER(w.HANDLE))(
        _fn(kernel, "GetCurrentProcess", w.HANDLE)(), 0xA, c.byref(token)), "TOKEN_UNKNOWN")
    try:
        _check(_fn(adv, "DuplicateToken", w.BOOL, w.HANDLE, c.c_int, c.POINTER(w.HANDLE))(
            token, 2, c.byref(impersonation)), "TOKEN_UNKNOWN")
        result = {}
        with ExitStack() as stack:
            keys = [(label, stack.enter_context(winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, name, 0, 0x20000 | winreg.KEY_WOW64_64KEY)))
                for label, name in (("registry_parent", r"SOFTWARE\ModelArena"),
                                    ("registry_admission", r"SOFTWARE\ModelArena\Admission"),
                                    ("marker", r"SOFTWARE\ModelArena\Admission\v1"))]
            for label, target in [*[(label, int(key)) for label, key in keys], *[(str(p), p) for p in paths]]:
                descriptor = c.c_void_p()
                if label in {"registry_parent", "registry_admission", "marker"}:
                    error = _fn(adv, "GetSecurityInfo", w.DWORD, w.HANDLE, c.c_int, w.DWORD,
                                c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
                                c.POINTER(c.c_void_p))(target, 4, 1 | 2 | 4, None, None, None, None,
                                                       c.byref(descriptor))
                    mapping = GenericMapping(0x20019, 0x20006, 0x20019, 0xF003F)
                else:
                    error = _fn(adv, "GetNamedSecurityInfoW", w.DWORD, w.LPCWSTR, c.c_int, w.DWORD,
                                c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
                                c.POINTER(c.c_void_p))(str(target), 1, 1 | 2 | 4, None, None, None, None,
                                                       c.byref(descriptor))
                    mapping = GenericMapping(0x120089, 0x120116, 0x1200A0, 0x1F01FF)
                if error or not descriptor:
                    raise WindowsAdmissionError("EFFECTIVE_RIGHTS_UNKNOWN")
                try:
                    privileges = c.create_string_buffer(4096)
                    size, granted, status = w.DWORD(len(privileges)), w.DWORD(), w.BOOL()
                    _check(_fn(adv, "AccessCheck", w.BOOL, c.c_void_p, w.HANDLE, w.DWORD,
                               c.POINTER(GenericMapping), c.c_void_p, c.POINTER(w.DWORD),
                               c.POINTER(w.DWORD), c.POINTER(w.BOOL))(
                                   descriptor, impersonation, 0x02000000, c.byref(mapping),
                                   privileges, c.byref(size), c.byref(granted), c.byref(status)),
                           "EFFECTIVE_RIGHTS_UNKNOWN")
                    if not status.value:
                        raise WindowsAdmissionError("EFFECTIVE_RIGHTS_UNKNOWN")
                    result[label] = granted.value
                finally:
                    _fn(kernel, "LocalFree", c.c_void_p, c.c_void_p)(descriptor)
        return result
    except OSError:
        raise WindowsAdmissionError("EFFECTIVE_RIGHTS_UNKNOWN") from None
    finally:
        if impersonation:
            close(impersonation)
        close(token)


def _dll(name: str):
    require_windows()
    return c.WinDLL(name, use_last_error=True)


def _fn(dll, name, restype, *args):
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = restype, list(args)
    return fn


def _check(ok, reason="WIN32_ACCESS"):
    if not ok:
        raise WindowsAdmissionError(reason)
    return ok


def _sid_text(sid) -> str:
    out = w.LPWSTR()
    adv = _dll("advapi32")
    _check(_fn(adv, "ConvertSidToStringSidW", w.BOOL, c.c_void_p,
               c.POINTER(w.LPWSTR))(sid, c.byref(out)))
    try:
        return out.value
    finally:
        _fn(_dll("kernel32"), "LocalFree", c.c_void_p, c.c_void_p)(out)


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    created: int
    sid: str
    session: int


def process_identity(pid: int | None = None, *, held_handle: int | None = None) -> ProcessIdentity:
    """Read one explicitly identified process, never enumerate the machine."""
    kernel, adv = _dll("kernel32"), _dll("advapi32")
    target = os.getpid() if pid is None else pid
    handle = held_handle if held_handle is not None else _fn(kernel, "OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)(
        0x1000 | 0x100000, False, target)
    _check(handle, "PROCESS_UNKNOWN")
    if held_handle is not None:
        _check(_fn(kernel, "GetProcessId", w.DWORD, w.HANDLE)(handle) == target, "PROCESS_UNKNOWN")
    token = w.HANDLE()
    close = _fn(kernel, "CloseHandle", w.BOOL, w.HANDLE)
    try:
        times = [w.FILETIME() for _ in range(4)]
        _check(_fn(kernel, "GetProcessTimes", w.BOOL, w.HANDLE,
                   *([c.POINTER(w.FILETIME)] * 4))(handle, *[c.byref(t) for t in times]))
        session = w.DWORD()
        _check(_fn(kernel, "ProcessIdToSessionId", w.BOOL, w.DWORD,
                   c.POINTER(w.DWORD))(target, c.byref(session)))
        _check(_fn(adv, "OpenProcessToken", w.BOOL, w.HANDLE, w.DWORD,
                   c.POINTER(w.HANDLE))(handle, 8, c.byref(token)))
        size = w.DWORD()
        get = _fn(adv, "GetTokenInformation", w.BOOL, w.HANDLE, c.c_int,
                  c.c_void_p, w.DWORD, c.POINTER(w.DWORD))
        get(token, 1, None, 0, c.byref(size))
        _check(0 < size.value <= 65536)
        buf = c.create_string_buffer(size.value)
        _check(get(token, 1, buf, size, c.byref(size)))
        sid = _sid_text(c.cast(buf, c.POINTER(c.c_void_p))[0])
        created = times[0].dwHighDateTime << 32 | times[0].dwLowDateTime
        return ProcessIdentity(target, created, sid, session.value)
    finally:
        if token:
            close(token)
        if held_handle is None:
            close(handle)


def _validate_mutex_acl(handle, sid: str) -> None:
    adv, kernel = _dll("advapi32"), _dll("kernel32")
    owner, dacl, sd = c.c_void_p(), c.c_void_p(), c.c_void_p()
    get = _fn(adv, "GetSecurityInfo", w.DWORD, w.HANDLE, c.c_int, w.DWORD,
              c.POINTER(c.c_void_p), c.c_void_p, c.POINTER(c.c_void_p),
              c.c_void_p, c.POINTER(c.c_void_p))
    if get(handle, 6, 1 | 4, c.byref(owner), None, c.byref(dacl), None, c.byref(sd)):
        raise WindowsAdmissionError("MUTEX_SECURITY")
    try:
        control, revision = w.WORD(), w.DWORD()
        _check(_fn(adv, "GetSecurityDescriptorControl", w.BOOL, c.c_void_p,
                   c.POINTER(w.WORD), c.POINTER(w.DWORD))(
                       sd, c.byref(control), c.byref(revision)))
        if not dacl or not control.value & 0x1000:
            raise WindowsAdmissionError("MUTEX_SECURITY")
        if _sid_text(owner) not in {sid, "S-1-5-18", "S-1-5-32-544"}:
            raise WindowsAdmissionError("MUTEX_SECURITY")
        # ACL header: revision, reserved, size, ACE count, reserved.
        count = c.cast(dacl, c.POINTER(w.WORD))[2]
        grants: dict[str, int] = {}
        for index in range(count):
            ace = c.c_void_p()
            _check(_fn(adv, "GetAce", w.BOOL, c.c_void_p, w.DWORD,
                       c.POINTER(c.c_void_p))(dacl, index, c.byref(ace)))
            header = c.cast(ace, c.POINTER(c.c_ubyte))
            if header[0] != 0 or header[1] != 0:
                raise WindowsAdmissionError("MUTEX_SECURITY")
            mask = c.cast(ace.value + 4, c.POINTER(w.DWORD))[0]
            key = _sid_text(ace.value + 8)
            if key in grants:
                raise WindowsAdmissionError("MUTEX_SECURITY")
            grants[key] = mask
        if set(grants) != {sid, "S-1-5-18", "S-1-5-32-544"}:
            raise WindowsAdmissionError("MUTEX_SECURITY")
        if grants[sid] != 0x120001 or any(
            grants[key] not in {0x10000000, 0x1F0001}
            for key in ("S-1-5-18", "S-1-5-32-544")
        ):
            raise WindowsAdmissionError("MUTEX_SECURITY")
    finally:
        _fn(kernel, "LocalFree", c.c_void_p, c.c_void_p)(sd)


_guards_lock = threading.Lock()
_guards: dict[str, threading.Lock] = {}
_owners: dict[str, int] = {}


class WindowsMutex:
    """Explicit ACL, bounded nonrecursive acquisition; abandonment is read-only."""

    def __init__(self, name: str, sid: str, timeout: float = 5.0):
        require_windows()
        test_prefix = "Local\\ModelArena.Admission.Test."
        test_name = (name.startswith(test_prefix) and len(name) == len(test_prefix) + 32
                     and all(ch in "0123456789abcdef" for ch in name[len(test_prefix):]))
        if (name != "Global\\ModelArena.Admission.Transition.v1" and not test_name
                or len(name) > 240 or not 0 < timeout <= 5):
            raise WindowsAdmissionError("MUTEX_ARGUMENT")
        kernel, adv = _dll("kernel32"), _dll("advapi32")
        descriptor = c.c_void_p()
        sddl = f"D:P(A;;0x00120001;;;{sid})(A;;GA;;;SY)(A;;GA;;;BA)"
        _check(_fn(adv, "ConvertStringSecurityDescriptorToSecurityDescriptorW",
                   w.BOOL, w.LPCWSTR, w.DWORD, c.POINTER(c.c_void_p), c.c_void_p)(
                       sddl, 1, c.byref(descriptor), None))

        class SecurityAttributes(c.Structure):
            _fields_ = [("length", w.DWORD), ("descriptor", c.c_void_p), ("inherit", w.BOOL)]

        attributes = SecurityAttributes(c.sizeof(SecurityAttributes), descriptor, False)
        try:
            self.handle = _fn(kernel, "CreateMutexExW", w.HANDLE,
                              c.POINTER(SecurityAttributes), w.LPCWSTR, w.DWORD, w.DWORD)(
                                  c.byref(attributes), name, 0, 0x120001)
            _check(self.handle, "MUTEX_OPEN")
        finally:
            _fn(kernel, "LocalFree", c.c_void_p, c.c_void_p)(descriptor)
        self.name, self.timeout = name, timeout
        self.acquired_thread: int | None = None
        self.abandoned = False
        with _guards_lock:
            self.guard = _guards.setdefault(name, threading.Lock())
        try:
            _validate_mutex_acl(self.handle, sid)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        import time
        started = time.monotonic()
        thread = threading.get_ident()
        with _guards_lock:
            if _owners.get(self.name) == thread:
                raise WindowsAdmissionError("MUTEX_REENTRANT")
        if not self.guard.acquire(timeout=self.timeout):
            raise WindowsAdmissionError("MUTEX_BUSY")
        try:
            remaining = max(0, self.timeout - (time.monotonic() - started))
            result = _fn(_dll("kernel32"), "WaitForSingleObject", w.DWORD,
                         w.HANDLE, w.DWORD)(self.handle, int(remaining * 1000))
            if result not in (0, 0x80):
                raise WindowsAdmissionError("MUTEX_BUSY" if result == 0x102 else "MUTEX_WAIT")
            self.abandoned = result == 0x80
            self.acquired_thread = thread
            with _guards_lock:
                _owners[self.name] = thread
            return self
        except BaseException:
            self.guard.release()
            raise

    def __exit__(self, *_):
        if self.acquired_thread != threading.get_ident():
            raise WindowsAdmissionError("MUTEX_WRONG_THREAD")
        _check(_fn(_dll("kernel32"), "ReleaseMutex", w.BOOL, w.HANDLE)(self.handle))
        with _guards_lock:
            _owners.pop(self.name, None)
        self.acquired_thread = None
        self.guard.release()

    def close(self):
        if self.acquired_thread is not None:
            raise WindowsAdmissionError("MUTEX_OWNED")
        if self.handle:
            _fn(_dll("kernel32"), "CloseHandle", w.BOOL, w.HANDLE)(self.handle)
            self.handle = None


class _BasicAccounting(c.Structure):
    """JOBOBJECT_BASIC_ACCOUNTING_INFORMATION."""
    _fields_ = [("TotalUserTime", c.c_longlong), ("TotalKernelTime", c.c_longlong),
                ("ThisPeriodTotalUserTime", c.c_longlong), ("ThisPeriodTotalKernelTime", c.c_longlong),
                ("TotalPageFaultCount", w.DWORD), ("TotalProcesses", w.DWORD),
                ("ActiveProcesses", w.DWORD), ("TotalTerminatedProcesses", w.DWORD)]


class ProcessJob:
    """Accounting-only Job Object for processes known to belong to this job.

    Boundary (approved R1 decision): processes created by the assigned child through
    normal process creation inherit membership and are counted. Processes created by a
    service on the child's behalf (for example ``Win32_Process.Create``) are outside the
    cooperative boundary and are NOT covered. No kill-on-close limit is set, so existing
    parent-death semantics are unchanged. Existing children are verified/assigned
    before GO and retained by native handle; a snapshot is never exit evidence.
    """
    _BASIC_ACCOUNTING = 1  # JobObjectBasicAccountingInformation

    def __init__(self):
        kernel = _dll("kernel32")
        handle = _fn(kernel, "CreateJobObjectW", w.HANDLE, c.c_void_p, w.LPCWSTR)(None, None)
        _check(handle, "JOB_CREATE")
        self.handle = handle
        self._descendants: list[tuple[int, ProcessIdentity]] = []

    def assign(self, process_handle: int) -> None:
        kernel = _dll("kernel32")
        assign = _fn(kernel, "AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)
        _check(assign(
            self.handle, process_handle), "JOB_ASSIGN")
        # Assignment is not retroactive. In particular a venv redirect launcher
        # can already have created its interpreter. Open only descendants of the
        # held root, verify exact identities/parentage, and cover each live branch
        # before it can receive GO. Future ordinary children inherit membership.
        import psutil
        pid = _fn(kernel, "GetProcessId", w.DWORD, w.HANDLE)(process_handle)
        root = process_identity(pid, held_handle=process_handle)
        pending = [(process_handle, root)]
        wait = _fn(kernel, "WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)
        try:
            for parent_handle, parent in pending:
                _check(wait(parent_handle, 0) == 258, "JOB_CHILDREN_UNVERIFIED")
                for child in psutil.Process(parent.pid).children():
                    if len(self._descendants) >= 64:
                        raise WindowsAdmissionError("JOB_CHILDREN_UNVERIFIED")
                    handle = _fn(kernel, "OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)(
                        0x1000 | 0x100000 | 0x100 | 1, False, child.pid)
                    _check(handle, "JOB_CHILDREN_UNVERIFIED")
                    try:
                        identity = process_identity(child.pid, held_handle=handle)
                    except BaseException:
                        _fn(kernel, "CloseHandle", w.BOOL, w.HANDLE)(handle)
                        raise
                    self._descendants.append((handle, identity))
                    if (child.ppid() != parent.pid or identity.created < parent.created
                            or (identity.sid, identity.session) != (root.sid, root.session)
                            or wait(parent_handle, 0) != 258 or wait(handle, 0) != 258):
                        raise WindowsAdmissionError("JOB_CHILDREN_UNVERIFIED")
                    if not self.contains(handle):
                        _check(assign(self.handle, handle), "JOB_CHILDREN_UNVERIFIED")
                    _check(self.contains(handle), "JOB_CHILDREN_UNVERIFIED")
                    pending.append((handle, identity))
        except (psutil.Error, OSError):
            raise WindowsAdmissionError("JOB_CHILDREN_UNVERIFIED") from None

    def existing_children_exited(self) -> bool:
        """Only held identities and signaled handles prove known children exited."""
        wait = _fn(_dll("kernel32"), "WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)
        for handle, identity in self._descendants:
            if process_identity(identity.pid, held_handle=handle) != identity or not self.contains(handle):
                raise WindowsAdmissionError("JOB_CHILDREN_UNVERIFIED")
            status = wait(handle, 0)
            if status == 258:
                return False
            _check(status == 0, "JOB_CHILDREN_UNVERIFIED")
        return True

    def active_processes(self) -> int:
        """Live processes in the job; any failure raises, never reads as zero."""
        if not self.handle:
            raise WindowsAdmissionError("JOB_CLOSED")
        info = _BasicAccounting()
        _check(_fn(_dll("kernel32"), "QueryInformationJobObject", w.BOOL, w.HANDLE, c.c_int,
                   c.c_void_p, w.DWORD, c.c_void_p)(
            self.handle, self._BASIC_ACCOUNTING, c.byref(info), c.sizeof(info), None), "JOB_QUERY")
        return int(info.ActiveProcesses)

    def contains(self, process_handle: int) -> bool:
        """Check the held process against this exact job, including after exit."""
        if not self.handle:
            raise WindowsAdmissionError("JOB_CLOSED")
        member = w.BOOL()
        _check(_fn(_dll("kernel32"), "IsProcessInJob", w.BOOL, w.HANDLE, w.HANDLE,
                   c.POINTER(w.BOOL))(process_handle, self.handle, c.byref(member)), "JOB_MEMBERSHIP")
        return bool(member.value)

    def close(self) -> None:
        for handle, _ in self._descendants:
            _fn(_dll("kernel32"), "CloseHandle", w.BOOL, w.HANDLE)(handle)
        self._descendants.clear()
        if self.handle:
            _fn(_dll("kernel32"), "CloseHandle", w.BOOL, w.HANDLE)(self.handle)
            self.handle = None


@dataclass(frozen=True)
class FileIdentity:
    volume: int
    file_id: str


@contextmanager
def pinned_paths(paths: tuple[Path, ...]) -> Iterator[dict[str, FileIdentity]]:
    """Pin existing NTFS objects and ancestors against ordinary rename/delete."""
    kernel = _dll("kernel32")
    handles = []
    identities = {}
    create = _fn(kernel, "CreateFileW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD,
                 c.c_void_p, w.DWORD, w.DWORD, w.HANDLE)
    try:
        candidates: set[Path] = set()
        for path in paths:
            text = str(path)
            if (not path.is_absolute() or text.startswith(("\\\\", "//"))
                    or ":" in text[2:] or ".." in path.parts):
                raise WindowsAdmissionError("PATH_UNSUPPORTED")
            candidates.update((path, *path.parents))
        for path in sorted(candidates, key=lambda p: (len(p.parts), str(p).lower())):
            attrs = _fn(kernel, "GetFileAttributesW", w.DWORD, w.LPCWSTR)(str(path))
            if attrs == 0xFFFFFFFF or attrs & 0x400:
                raise WindowsAdmissionError("PATH_UNKNOWN_OR_REPARSE")
            if any(part.casefold() in {"onedrive", "dropbox", "google drive", "icloud drive"}
                   or part.casefold().startswith("onedrive") for part in path.parts):
                raise WindowsAdmissionError("PATH_SYNC")
            handle = create(str(path), 0x80, 3, None, 3, 0x02000000 | 0x00200000, None)
            if handle == c.c_void_p(-1).value:
                raise WindowsAdmissionError("PATH_OPEN")
            handles.append(handle)

            class FileIdInfo(c.Structure):
                _fields_ = [("volume", c.c_ulonglong), ("file_id", c.c_ubyte * 16)]

            info = FileIdInfo()
            _check(_fn(kernel, "GetFileInformationByHandleEx", w.BOOL, w.HANDLE,
                       c.c_int, c.c_void_p, w.DWORD)(handle, 18, c.byref(info), c.sizeof(info)),
                   "FILE_ID_UNSUPPORTED")
            final = c.create_unicode_buffer(32768)
            length = _fn(kernel, "GetFinalPathNameByHandleW", w.DWORD, w.HANDLE,
                         w.LPWSTR, w.DWORD, w.DWORD)(handle, final, len(final), 0)
            if not 0 < length < len(final):
                raise WindowsAdmissionError("PATH_FINAL")
            # A final local DOS path must refer to the requested ordinary path.
            if not final.value.startswith("\\\\?\\") or final.value[4:].casefold() != str(path).casefold():
                raise WindowsAdmissionError("PATH_ALIAS")
            fs = c.create_unicode_buffer(32)
            _check(_fn(kernel, "GetVolumeInformationW", w.BOOL, w.LPCWSTR, w.LPWSTR,
                       w.DWORD, c.c_void_p, c.c_void_p, c.c_void_p, w.LPWSTR, w.DWORD)(
                           path.anchor, None, 0, None, None, None, fs, len(fs)))
            if fs.value != "NTFS" or _fn(kernel, "GetDriveTypeW", w.UINT, w.LPCWSTR)(path.anchor) != 3:
                raise WindowsAdmissionError("FILESYSTEM_UNSUPPORTED")
            # BY_HANDLE_FILE_INFORMATION: link count is DWORD at offset 40.
            legacy = c.create_string_buffer(52)
            _check(_fn(kernel, "GetFileInformationByHandle", w.BOOL,
                       w.HANDLE, c.c_void_p)(handle, legacy))
            links = int.from_bytes(legacy.raw[40:44], "little")
            if not attrs & 0x10 and links != 1:
                raise WindowsAdmissionError("PATH_HARDLINK")
            identities[str(path)] = FileIdentity(info.volume, bytes(info.file_id).hex())
        yield identities
    finally:
        close = _fn(kernel, "CloseHandle", w.BOOL, w.HANDLE)
        for handle in reversed(handles):
            close(handle)


def production_location() -> Path:
    """Read the Known Folder, never an environment override; no provisioning."""
    import uuid
    raw = uuid.UUID("62AB5D82-FDC1-4DC3-A9DD-070D1D495D97").bytes_le
    guid = (c.c_ubyte * 16).from_buffer_copy(raw)
    result = w.LPWSTR()
    rc = _fn(_dll("shell32"), "SHGetKnownFolderPath", c.c_long,
             c.c_void_p, w.DWORD, w.HANDLE, c.POINTER(w.LPWSTR))(
                 guid, 0, None, c.byref(result))
    if rc:
        raise WindowsAdmissionError("AUTHORITY_LOCATION")
    try:
        return Path(result.value) / "ModelArena" / "Admission" / "v1"
    finally:
        _fn(_dll("ole32"), "CoTaskMemFree", None, c.c_void_p)(result)


def allocation_unit(path: Path) -> int:
    """Allocation granularity of the already validated local test volume."""
    sectors, size, free, total = (w.DWORD() for _ in range(4))
    _check(_fn(_dll("kernel32"), "GetDiskFreeSpaceW", w.BOOL, w.LPCWSTR,
               *([c.POINTER(w.DWORD)] * 4))(
                   path.anchor, c.byref(sectors), c.byref(size), c.byref(free), c.byref(total)))
    unit = sectors.value * size.value
    if unit <= 0 or unit & (unit - 1):
        raise WindowsAdmissionError("FILESYSTEM_UNSUPPORTED")
    return unit
