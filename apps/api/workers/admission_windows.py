"""Lazy, dependency-free Win32 admission adapters. No import-time OS access."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
from dataclasses import dataclass
import os
from pathlib import Path
import threading
from typing import Iterator


class WindowsAdmissionError(RuntimeError):
    """Bounded diagnostic, never an invitation to use an alternate authority."""


def require_windows() -> None:
    if os.name != "nt":
        raise WindowsAdmissionError("UNSUPPORTED_PLATFORM")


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
