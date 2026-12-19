"""Optional 1-command launcher for the 3-process local ModelArena stack.

Starts the loopback API server, separate local training worker, and Vite web UI
as independent child processes — identical to the manual 3-terminal workflow —
prints the per-session API token, and tears down the entire owned process tree
cleanly on Ctrl+C or child crash with zero orphan processes.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
from time import monotonic, sleep
from typing import IO
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

import psutil

from apps.api.console import enable_console_interrupt
from apps.api.workers.monitor import CREATION_TIME_TOLERANCE_SECONDS, process_creation_time

DEFAULT_API_PORT = 8765
DEFAULT_UI_PORT = 5173
DEFAULT_STARTUP_TIMEOUT = 45.0
DEFAULT_POLL_INTERVAL = 0.2
#: Covers WorkerSupervisor cooperative cancel (5s) + kill (2s) + DB release.
DEFAULT_GRACEFUL_WAIT = 8.0
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOKEN_PREFIX = "Session token: "


@dataclass(frozen=True, slots=True)
class ServiceSpec:
    name: str
    args: list[str]
    cwd: Path | None = None


@dataclass(slots=True)
class ManagedService:
    name: str
    process: subprocess.Popen[str] | subprocess.Popen[bytes]
    creation_time: float


def _check_port(value: int, label: str) -> int:
    if type(value) is not int or not 1 <= value <= 65535:
        raise ValueError(f"{label} must be between 1 and 65535")
    return value


def resolve_npm_executable() -> str | None:
    """Resolve npm cleanly across Windows (npm.cmd) and POSIX without shell=True."""
    if sys.platform == "win32":
        return shutil.which("npm.cmd") or shutil.which("npm")
    return shutil.which("npm")


def build_service_commands(
    *,
    api_port: int = DEFAULT_API_PORT,
    ui_port: int = DEFAULT_UI_PORT,
    repo_root: Path = DEFAULT_REPO_ROOT,
    python_executable: str = sys.executable,
    npm_executable: str | None = None,
) -> tuple[ServiceSpec, ServiceSpec, ServiceSpec]:
    """Construct the three loopback-only child commands matching README quickstart."""
    _check_port(api_port, "API port")
    _check_port(ui_port, "UI port")
    if api_port == ui_port:
        raise ValueError("API port and UI port must differ")
    root = Path(repo_root).resolve()
    web_dir = root / "apps" / "web"
    if not web_dir.is_dir():
        raise ValueError(f"Frontend directory not found: {web_dir}")
    npm_bin = npm_executable or resolve_npm_executable()
    if not npm_bin:
        raise ValueError("npm executable was not found on PATH; install Node.js 22/24 first")

    api_cmd = [
        python_executable,
        "-m",
        "apps.api.server",
        "--port",
        str(api_port),
        "--ui-origin",
        f"http://127.0.0.1:{ui_port}",
        "--ui-origin",
        f"http://localhost:{ui_port}",
    ]
    worker_cmd = [python_executable, "-m", "apps.api.workers.runner"]
    web_cmd = [
        npm_bin,
        "--prefix",
        str(web_dir),
        "run",
        "dev",
        "--",
        "--host",
        "127.0.0.1",
        "--port",
        str(ui_port),
        "--strictPort",
    ]
    return (
        ServiceSpec("api", api_cmd, cwd=root),
        ServiceSpec("worker", worker_cmd, cwd=root),
        ServiceSpec("web", web_cmd, cwd=root),
    )


def format_startup_banner(api_port: int, ui_port: int, token: str) -> str:
    """Format the local startup summary banner with loopback URLs and session token."""
    ui_url = f"http://127.0.0.1:{ui_port}"
    if api_port != DEFAULT_API_PORT:
        ui_url = f"{ui_url}/?api=http://127.0.0.1:{api_port}"
    return (
        "\nModelArena is running locally:\n"
        f"  Web UI:        {ui_url}\n"
        f"  API:           http://127.0.0.1:{api_port}\n"
        f"  Session token: {token}\n"
        "Keep this token private. It changes on restart.\n"
        "Press Ctrl+C to stop all services.\n"
    )


def _verified_process(pid: int, creation_time: float) -> psutil.Process | None:
    try:
        proc = psutil.Process(pid)
        if abs(proc.create_time() - float(creation_time)) > CREATION_TIME_TOLERANCE_SECONDS:
            return None
        return proc
    except psutil.Error:
        return None


def _snapshot_tree(pid: int, creation_time: float) -> list[tuple[int, float]]:
    """Return verified (pid, create_time) entries for descendants followed by root."""
    root = _verified_process(pid, creation_time)
    if root is None:
        return []
    entries: list[tuple[int, float]] = []
    try:
        children = root.children(recursive=True)
    except psutil.Error:
        children = []
    for child in reversed(children):
        try:
            entries.append((child.pid, child.create_time()))
        except psutil.Error:
            continue
    entries.append((pid, creation_time))
    return entries


def _terminate_entries(
    entries: Sequence[tuple[int, float]],
    *,
    grace_seconds: float = 3.0,
    kill_timeout: float = 2.0,
) -> bool:
    """Terminate and reap a deduplicated sequence of verified (pid, create_time) pairs."""
    seen: set[tuple[int, float]] = set()
    targets: list[psutil.Process] = []
    for pid, created in entries:
        key = (pid, created)
        if key in seen:
            continue
        seen.add(key)
        proc = _verified_process(pid, created)
        if proc is not None:
            targets.append(proc)

    for proc in targets:
        try:
            proc.terminate()
        except psutil.Error:
            pass

    _, alive = psutil.wait_procs(targets, timeout=grace_seconds)
    for proc in alive:
        try:
            proc.kill()
        except psutil.Error:
            pass
    _, still_alive = psutil.wait_procs(alive, timeout=kill_timeout)
    return not still_alive


def terminate_process_tree(
    pid: int,
    creation_time: float,
    *,
    grace_seconds: float = 3.0,
    kill_timeout: float = 2.0,
) -> bool:
    """Terminate a verified owned process and all of its descendants safely."""
    if type(pid) is not int or pid <= 0:
        raise ValueError("A positive process id is required")
    root = _verified_process(pid, creation_time)
    if root is None:
        try:
            psutil.Process(pid)
            return False  # PID exists with a different creation time; never touch it.
        except psutil.NoSuchProcess:
            return True
        except psutil.Error:
            return False

    entries = _snapshot_tree(pid, creation_time)
    return _terminate_entries(entries, grace_seconds=grace_seconds, kill_timeout=kill_timeout)


def _api_health_ready(api_port: int, token: str) -> bool:
    opener = build_opener(ProxyHandler({}))
    request = Request(
        f"http://127.0.0.1:{api_port}/health",
        headers={"X-ModelArena-Token": token},
        method="GET",
    )
    try:
        with opener.open(request, timeout=0.5) as response:
            return int(response.status) == 200
    except (URLError, OSError, TimeoutError, ValueError):
        return False


def _tcp_ready(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
            return False
        except OSError:
            return True


def _stop_services(
    services: Sequence[ManagedService],
    *,
    initial_snapshot: Sequence[tuple[int, float]] = (),
    graceful_wait: float = 0.0,
    grace_seconds: float = 3.0,
    kill_timeout: float = 2.0,
) -> None:
    """Tear down all managed services and their entire descendant trees cleanly."""
    # Capture all descendants before waiting or terminating so detached children
    # (e.g., node.exe spawned via npm.cmd on Windows) are never orphaned.
    entries: list[tuple[int, float]] = list(initial_snapshot)
    remaining_graceful = graceful_wait
    current_grace = grace_seconds

    def _collect_all() -> None:
        for svc in services:
            while True:
                try:
                    entries.extend(_snapshot_tree(svc.process.pid, svc.creation_time))
                    break
                except KeyboardInterrupt:
                    nonlocal remaining_graceful, current_grace
                    remaining_graceful = 0.0
                    current_grace = 0.2

    _collect_all()

    if remaining_graceful > 0:
        deadline = monotonic() + remaining_graceful
        while monotonic() < deadline:
            if all(svc.process.poll() is not None for svc in services):
                break
            try:
                sleep(0.05)
            except KeyboardInterrupt:
                current_grace = 0.2
                break

    _collect_all()

    # Shield teardown against repeated Ctrl+C so child cleanup always completes.
    while True:
        try:
            _terminate_entries(entries, grace_seconds=current_grace, kill_timeout=kill_timeout)
            break
        except KeyboardInterrupt:
            current_grace = 0.2

    for svc in services:
        while True:
            try:
                svc.process.wait(timeout=kill_timeout)
                break
            except KeyboardInterrupt:
                continue
            except (subprocess.TimeoutExpired, OSError):
                break
        if svc.process.stdout is not None:
            try:
                svc.process.stdout.close()
            except OSError:
                pass


def run_local_stack(
    *,
    api_port: int = DEFAULT_API_PORT,
    ui_port: int = DEFAULT_UI_PORT,
    repo_root: Path = DEFAULT_REPO_ROOT,
    service_specs: Sequence[ServiceSpec] | None = None,
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    graceful_wait: float = DEFAULT_GRACEFUL_WAIT,
    on_ready: Callable[[list[ManagedService]], None] | None = None,
) -> int:
    """Launch API, worker, and web UI; print session token; supervise until exit."""
    specs = (
        tuple(service_specs)
        if service_specs is not None
        else build_service_commands(api_port=api_port, ui_port=ui_port, repo_root=repo_root)
    )
    if startup_timeout <= 0 or poll_interval <= 0:
        raise ValueError("startup_timeout and poll_interval must be positive")
    for label, port in (("API", api_port), ("UI", ui_port)):
        if _port_in_use(port):
            print(
                f"Error: {label} port {port} on 127.0.0.1 is already in use.",
                file=sys.stderr,
                flush=True,
            )
            return 2

    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")

    services: list[ManagedService] = []
    token_holder: list[str] = []
    token_event = threading.Event()
    ready_event = threading.Event()
    recent_api_lines: deque[str] = deque(maxlen=20)
    forwarded_api_lines = False
    reader_thread: threading.Thread | None = None
    interrupted = False

    def _drain_api_stdout(stream: IO[str]) -> None:
        nonlocal forwarded_api_lines
        try:
            for raw_line in stream:
                line = raw_line.rstrip("\r\n")
                if line.startswith(_TOKEN_PREFIX):
                    if not token_holder:
                        token_holder.append(line.removeprefix(_TOKEN_PREFIX).strip())
                        token_event.set()
                    continue
                if not line or line.startswith("Keep this token private."):
                    continue
                if token_holder and token_holder[0] in line:
                    continue
                recent_api_lines.append(line)
                if ready_event.is_set():
                    forwarded_api_lines = True
                    print(f"[api] {line}", file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass

    def _report_api_exit_lines() -> None:
        if reader_thread is not None:
            reader_thread.join(timeout=0.5)
        if recent_api_lines and not forwarded_api_lines:
            print("\n".join(recent_api_lines), file=sys.stderr, flush=True)

    try:
        for spec in specs:
            is_api = spec.name == "api"
            proc = subprocess.Popen(
                spec.args,
                cwd=str(spec.cwd) if spec.cwd is not None else None,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE if is_api else None,
                stderr=subprocess.STDOUT if is_api else None,
                text=is_api,
                encoding="utf-8" if is_api else None,
                errors="replace" if is_api else None,
                bufsize=1 if is_api else -1,
            )
            try:
                created = process_creation_time(proc.pid)
            except RuntimeError:
                created = 0.0
            services.append(ManagedService(spec.name, proc, created))
            if is_api and proc.stdout is not None:
                reader_thread = threading.Thread(
                    target=_drain_api_stdout,
                    args=(proc.stdout,),
                    name="modelarena-api-stdout",
                    daemon=True,
                )
                reader_thread.start()

        deadline = monotonic() + startup_timeout
        api_ok = False
        ui_ok = False
        while True:
            for svc in services:
                code = svc.process.poll()
                if code is not None:
                    print(
                        f"Service '{svc.name}' exited during startup with code {code}.",
                        file=sys.stderr,
                        flush=True,
                    )
                    if svc.name == "api":
                        _report_api_exit_lines()
                    return code if code != 0 else 1

            if token_event.is_set():
                if not api_ok:
                    api_ok = _api_health_ready(api_port, token_holder[0])
                if not ui_ok:
                    ui_ok = _tcp_ready(ui_port)
                if api_ok and ui_ok:
                    break

            if monotonic() >= deadline:
                missing = []
                if not token_event.is_set():
                    missing.append("API session token")
                elif not api_ok:
                    missing.append(f"API http://127.0.0.1:{api_port}/health")
                if not ui_ok:
                    missing.append(f"Web UI http://127.0.0.1:{ui_port}")
                print(
                    f"Timed out after {startup_timeout:.1f}s waiting for: {', '.join(missing)}.",
                    file=sys.stderr,
                    flush=True,
                )
                return 1

            sleep(min(poll_interval, 0.1))

        print(format_startup_banner(api_port, ui_port, token_holder[0]), flush=True)
        ready_event.set()
        if on_ready is not None:
            on_ready(services)

        while True:
            for svc in services:
                code = svc.process.poll()
                if code is not None:
                    print(
                        f"Service '{svc.name}' exited unexpectedly with code {code}; "
                        "stopping remaining services.",
                        file=sys.stderr,
                        flush=True,
                    )
                    if svc.name == "api":
                        _report_api_exit_lines()
                    return code if code != 0 else 1
            sleep(poll_interval)

    except KeyboardInterrupt:
        interrupted = True
        print("\nStopping ModelArena local services...", flush=True)
        return 0
    finally:
        _stop_services(
            services,
            graceful_wait=graceful_wait if interrupted else 0.0,
        )
        if reader_thread is not None:
            reader_thread.join(timeout=1.0)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start the local ModelArena API, worker, and Vite web UI together."
    )
    parser.add_argument("--api-port", type=int, default=DEFAULT_API_PORT,
                        help=f"Loopback port for FastAPI server (default: {DEFAULT_API_PORT})")
    parser.add_argument("--ui-port", type=int, default=DEFAULT_UI_PORT,
                        help=f"Loopback port for Vite web dashboard (default: {DEFAULT_UI_PORT})")
    parser.add_argument("--startup-timeout", type=float, default=DEFAULT_STARTUP_TIMEOUT,
                        help=f"Seconds to wait for services to become ready (default: {DEFAULT_STARTUP_TIMEOUT:g})")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT,
                        help="Path to the ModelArena repository root")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    try:
        specs = build_service_commands(
            api_port=args.api_port,
            ui_port=args.ui_port,
            repo_root=args.repo_root,
        )
        if args.startup_timeout <= 0:
            raise ValueError("startup-timeout must be positive")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 2

    def _handle_sigterm(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    if hasattr(signal, "SIGTERM"):
        try:
            signal.signal(signal.SIGTERM, _handle_sigterm)
        except (OSError, ValueError):
            pass

    return run_local_stack(
        api_port=args.api_port,
        ui_port=args.ui_port,
        repo_root=args.repo_root,
        service_specs=specs,
        startup_timeout=args.startup_timeout,
    )


if __name__ == "__main__":
    enable_console_interrupt()
    raise SystemExit(main())
