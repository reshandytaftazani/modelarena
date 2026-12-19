"""Behavioral tests for the optional 1-command local launcher (scripts/run_local.py)."""

from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep

import pytest

from apps.api.workers.monitor import process_creation_time, process_liveness
from scripts import run_local


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_for_pid_file(path: Path, timeout: float = 10.0) -> tuple[int, float]:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if "," in text:
                pid_s, created_s = text.split(",", 1)
                return int(pid_s), float(created_s)
        sleep(0.05)
    raise AssertionError(f"Timed out waiting for grandchild PID file {path}")


def test_build_service_commands_enforces_loopback_and_strict_port(tmp_path: Path) -> None:
    web_dir = tmp_path / "apps" / "web"
    web_dir.mkdir(parents=True)

    commands = run_local.build_service_commands(
        api_port=8765,
        ui_port=5173,
        repo_root=tmp_path,
        python_executable=sys.executable,
        npm_executable="npm.cmd",
    )

    assert [spec.name for spec in commands] == ["api", "worker", "web"]
    api_cmd = commands[0].args
    assert api_cmd[:4] == [sys.executable, "-m", "apps.api.server", "--port"]
    assert "8765" in api_cmd
    assert "http://127.0.0.1:5173" in api_cmd
    assert "http://localhost:5173" in api_cmd
    assert "0.0.0.0" not in " ".join(api_cmd)

    worker_cmd = commands[1].args
    assert worker_cmd == [sys.executable, "-m", "apps.api.workers.runner"]

    web_cmd = commands[2].args
    assert web_cmd[0] == "npm.cmd"
    assert "--prefix" in web_cmd
    assert str(web_dir) in web_cmd
    assert "--host" in web_cmd and "127.0.0.1" in web_cmd
    assert "--port" in web_cmd and "5173" in web_cmd
    assert "--strictPort" in web_cmd


def test_cli_validation_rejects_bad_or_colliding_ports_and_missing_npm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_local.main(["--api-port", "8765", "--ui-port", "8765"]) == 2
    assert "differ" in capsys.readouterr().err.lower()

    assert run_local.main(["--api-port", "0"]) == 2
    assert capsys.readouterr().err

    assert run_local.main(["--ui-port", "70000"]) == 2
    assert capsys.readouterr().err

    web_dir = tmp_path / "apps" / "web"
    web_dir.mkdir(parents=True)
    monkeypatch.setattr(run_local.shutil, "which", lambda _name: None)
    assert run_local.main(["--repo-root", str(tmp_path)]) == 2
    assert "npm" in capsys.readouterr().err.lower()


def test_terminate_process_tree_kills_parent_and_grandchild_and_guards_identity(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    grandchild_code = "import time; time.sleep(60)"
    parent_code = (
        "import pathlib, psutil, subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', {grandchild_code!r}])\n"
        "created = psutil.Process(child.pid).create_time()\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(f'{{child.pid}},{{created}}', encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    grandchild_pid: int | None = None
    grandchild_created: float | None = None
    try:
        parent_created = process_creation_time(parent.pid)
        grandchild_pid, grandchild_created = _wait_for_pid_file(pid_file)
        assert process_liveness(grandchild_pid, grandchild_created) == "alive"

        # Mismatched creation time must never terminate an unrelated process.
        assert run_local.terminate_process_tree(parent.pid, parent_created - 10.0) is False
        assert process_liveness(parent.pid, parent_created) == "alive"
        assert process_liveness(grandchild_pid, grandchild_created) == "alive"

        assert run_local.terminate_process_tree(parent.pid, parent_created) is True
        parent.wait(timeout=5)
        assert process_liveness(parent.pid, parent_created) == "dead"
        assert process_liveness(grandchild_pid, grandchild_created) == "dead"
    finally:
        if grandchild_pid is not None and grandchild_created is not None:
            run_local.terminate_process_tree(grandchild_pid, grandchild_created)
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)


def test_run_local_stack_prints_token_and_tears_down_entire_tree_on_ctrl_c(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    api_port = _free_port()
    ui_port = _free_port()
    token = "t" * 43
    grandchild_pid_file = tmp_path / "web_grandchild.pid"

    fake_api = (
        "import http.server, sys\n"
        f"TOKEN = {token!r}\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        ok = self.path == '/health' and self.headers.get('X-ModelArena-Token') == TOKEN\n"
        "        self.send_response(200 if ok else 403)\n"
        "        self.end_headers()\n"
        "        self.wfile.write(b'{\"worker\":\"available\"}')\n"
        "    def log_message(self, *args): pass\n"
        f"srv = http.server.HTTPServer(('127.0.0.1', {api_port}), H)\n"
        "print('Session token: ' + TOKEN, flush=True)\n"
        "srv.serve_forever()\n"
    )
    fake_worker = "import time; time.sleep(60)"
    fake_web = (
        "import http.server, pathlib, psutil, subprocess, sys, time\n"
        "grandchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "created = psutil.Process(grandchild.pid).create_time()\n"
        f"pathlib.Path({str(grandchild_pid_file)!r}).write_text(f'{{grandchild.pid}},{{created}}', encoding='utf-8')\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.end_headers()\n"
        "        self.wfile.write(b'ok')\n"
        "    def log_message(self, *args): pass\n"
        f"http.server.HTTPServer(('127.0.0.1', {ui_port}), H).serve_forever()\n"
    )

    specs = (
        run_local.ServiceSpec("api", [sys.executable, "-c", fake_api]),
        run_local.ServiceSpec("worker", [sys.executable, "-c", fake_worker]),
        run_local.ServiceSpec("web", [sys.executable, "-c", fake_web]),
    )

    observed_tree: list[tuple[int, float]] = []

    def stop_after_ready(services: list[run_local.ManagedService]) -> None:
        gc_pid, gc_created = _wait_for_pid_file(grandchild_pid_file)
        observed_tree.append((gc_pid, gc_created))
        for svc in services:
            observed_tree.append((svc.process.pid, svc.creation_time))
        raise KeyboardInterrupt

    exit_code = run_local.run_local_stack(
        api_port=api_port,
        ui_port=ui_port,
        service_specs=specs,
        startup_timeout=15.0,
        poll_interval=0.05,
        graceful_wait=0.2,
        on_ready=stop_after_ready,
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert token in stdout
    assert f"http://127.0.0.1:{ui_port}" in stdout
    assert f"http://127.0.0.1:{api_port}" in stdout
    assert len(observed_tree) == 4
    for pid, created in observed_tree:
        assert process_liveness(pid, created) == "dead"


def test_run_local_stack_tears_down_peers_and_grandchildren_on_child_crash(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    api_port = _free_port()
    ui_port = _free_port()
    token = "c" * 43
    grandchild_pid_file = tmp_path / "api_peer_grandchild.pid"
    crash_trigger = tmp_path / "trigger_worker_crash"

    fake_api = (
        "import http.server, sys\n"
        f"TOKEN = {token!r}\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.end_headers()\n"
        "        self.wfile.write(b'{}')\n"
        "    def log_message(self, *args): pass\n"
        f"srv = http.server.HTTPServer(('127.0.0.1', {api_port}), H)\n"
        "print('Session token: ' + TOKEN, flush=True)\n"
        "srv.serve_forever()\n"
    )
    crashing_worker = (
        "import pathlib, sys, time\n"
        f"trigger = pathlib.Path({str(crash_trigger)!r})\n"
        "deadline = time.monotonic() + 30\n"
        "while not trigger.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
        "sys.exit(7)\n"
    )
    fake_web = (
        "import http.server, pathlib, psutil, subprocess, sys\n"
        "grandchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "created = psutil.Process(grandchild.pid).create_time()\n"
        f"pathlib.Path({str(grandchild_pid_file)!r}).write_text(f'{{grandchild.pid}},{{created}}', encoding='utf-8')\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.end_headers()\n"
        "        self.wfile.write(b'ok')\n"
        "    def log_message(self, *args): pass\n"
        f"http.server.HTTPServer(('127.0.0.1', {ui_port}), H).serve_forever()\n"
    )

    specs = (
        run_local.ServiceSpec("api", [sys.executable, "-c", fake_api]),
        run_local.ServiceSpec("worker", [sys.executable, "-c", crashing_worker]),
        run_local.ServiceSpec("web", [sys.executable, "-c", fake_web]),
    )
    observed_tree: list[tuple[int, float]] = []

    def capture_pids(services: list[run_local.ManagedService]) -> None:
        gc_pid, gc_created = _wait_for_pid_file(grandchild_pid_file)
        observed_tree.append((gc_pid, gc_created))
        for svc in services:
            observed_tree.append((svc.process.pid, svc.creation_time))
        crash_trigger.write_text("go", encoding="utf-8")

    exit_code = run_local.run_local_stack(
        api_port=api_port,
        ui_port=ui_port,
        service_specs=specs,
        startup_timeout=15.0,
        poll_interval=0.05,
        on_ready=capture_pids,
    )

    assert exit_code == 7
    stderr = capsys.readouterr().err
    assert "worker" in stderr.lower()
    assert len(observed_tree) == 4
    for pid, created in observed_tree:
        assert process_liveness(pid, created) == "dead"


def test_run_local_stack_fails_fast_when_api_exits_before_token(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    api_port = _free_port()
    ui_port = _free_port()
    worker_pid_file = tmp_path / "worker.pid"

    failing_api = "import sys; print('startup boom', flush=True); sys.exit(3)"
    sleeper = (
        "import os, pathlib, psutil, time\n"
        "created = psutil.Process(os.getpid()).create_time()\n"
        f"pathlib.Path({str(worker_pid_file)!r}).write_text(f'{{os.getpid()}},{{created}}', encoding='utf-8')\n"
        "time.sleep(60)\n"
    )

    specs = (
        run_local.ServiceSpec("api", [sys.executable, "-c", failing_api]),
        run_local.ServiceSpec("worker", [sys.executable, "-c", sleeper]),
        run_local.ServiceSpec("web", [sys.executable, "-c", "import time; time.sleep(60)"]),
    )

    exit_code = run_local.run_local_stack(
        api_port=api_port,
        ui_port=ui_port,
        service_specs=specs,
        startup_timeout=10.0,
        poll_interval=0.05,
    )

    assert exit_code != 0
    assert "api" in capsys.readouterr().err.lower()
    if worker_pid_file.is_file():
        pid, created = _wait_for_pid_file(worker_pid_file, timeout=1.0)
        assert process_liveness(pid, created) == "dead"


def test_banner_includes_custom_api_query_param_when_api_port_non_default() -> None:
    default_banner = run_local.format_startup_banner(8765, 5173, "tok123")
    assert "http://127.0.0.1:5173\n" in default_banner
    assert "?api=" not in default_banner
    assert "Session token: tok123" in default_banner

    custom_banner = run_local.format_startup_banner(8766, 5174, "tok123")
    assert "http://127.0.0.1:5174/?api=http://127.0.0.1:8766" in custom_banner
    assert "http://127.0.0.1:8766" in custom_banner
    assert "Session token: tok123" in custom_banner


def test_repo_root_defaults_to_project_root() -> None:
    assert (run_local.DEFAULT_REPO_ROOT / "pyproject.toml").is_file()
    assert (run_local.DEFAULT_REPO_ROOT / "apps" / "web" / "package.json").is_file()
    assert os.path.isabs(str(run_local.DEFAULT_REPO_ROOT))


def test_default_graceful_wait_covers_worker_supervisor_shutdown_contract() -> None:
    # WorkerSupervisor allows 5.0s cooperative cancel + 2.0s kill + DB cleanup.
    assert run_local.DEFAULT_GRACEFUL_WAIT >= 8.0


def test_run_local_stack_surfaces_post_startup_api_error_without_leaking_token(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    api_port = _free_port()
    ui_port = _free_port()
    token = "s" * 43
    crash_trigger = tmp_path / "trigger_api_crash"

    fake_api = (
        "import http.server, pathlib, sys, threading, time\n"
        f"TOKEN = {token!r}\n"
        f"trigger = pathlib.Path({str(crash_trigger)!r})\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.end_headers()\n"
        "        self.wfile.write(b'{}')\n"
        "    def log_message(self, *args): pass\n"
        f"srv = http.server.HTTPServer(('127.0.0.1', {api_port}), H)\n"
        "threading.Thread(target=srv.serve_forever, daemon=True).start()\n"
        "print('Session token: ' + TOKEN, flush=True)\n"
        "deadline = time.monotonic() + 30\n"
        "while not trigger.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
        "print('post-startup api fatal error', flush=True)\n"
        "sys.exit(9)\n"
    )
    fake_web = (
        "import http.server\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.end_headers()\n"
        "        self.wfile.write(b'ok')\n"
        "    def log_message(self, *args): pass\n"
        f"http.server.HTTPServer(('127.0.0.1', {ui_port}), H).serve_forever()\n"
    )
    specs = (
        run_local.ServiceSpec("api", [sys.executable, "-c", fake_api]),
        run_local.ServiceSpec("worker", [sys.executable, "-c", "import time; time.sleep(60)"]),
        run_local.ServiceSpec("web", [sys.executable, "-c", fake_web]),
    )

    exit_code = run_local.run_local_stack(
        api_port=api_port,
        ui_port=ui_port,
        service_specs=specs,
        startup_timeout=15.0,
        poll_interval=0.05,
        on_ready=lambda _services: crash_trigger.write_text("boom", encoding="utf-8"),
    )

    assert exit_code == 9
    captured = capsys.readouterr()
    assert "post-startup api fatal error" in captured.err
    assert token not in captured.err


def test_run_local_stack_rejects_occupied_port_before_spawning_or_printing_banner(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    api_port = _free_port()
    marker = tmp_path / "should_not_spawn"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        ui_port = int(occupied.getsockname()[1])

        specs = (
            run_local.ServiceSpec(
                "api",
                [sys.executable, "-c", f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')"],
            ),
            run_local.ServiceSpec("worker", [sys.executable, "-c", "import time; time.sleep(60)"]),
            run_local.ServiceSpec("web", [sys.executable, "-c", "import time; time.sleep(60)"]),
        )
        exit_code = run_local.run_local_stack(
            api_port=api_port,
            ui_port=ui_port,
            service_specs=specs,
            startup_timeout=5.0,
            poll_interval=0.05,
        )

    assert exit_code == 2
    assert not marker.exists()
    captured = capsys.readouterr()
    assert "ModelArena is running locally" not in captured.out
    assert str(ui_port) in captured.err


def test_stop_services_finishes_cleanup_despite_repeated_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    created = process_creation_time(proc.pid)
    svc = run_local.ManagedService("worker", proc, created)
    original_snapshot = run_local._snapshot_tree
    calls = 0

    def interrupt_once(pid: int, creation_time: float) -> list[tuple[int, float]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise KeyboardInterrupt
        return original_snapshot(pid, creation_time)

    monkeypatch.setattr(run_local, "_snapshot_tree", interrupt_once)
    try:
        run_local._stop_services([svc], graceful_wait=0.5, grace_seconds=1.0, kill_timeout=1.0)
        assert process_liveness(proc.pid, created) == "dead"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
