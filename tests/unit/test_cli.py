"""Behavioral tests for the ModelArena CLI entrypoint and package metadata."""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

from apps import cli

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_cli_help_and_version_do_not_require_heavy_runtime_imports(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["--help"]) == 0
    help_out = capsys.readouterr().out
    for command in ("run", "server", "worker", "demo", "fetch-examples"):
        assert command in help_out

    assert cli.main(["--version"]) == 0
    version_out = capsys.readouterr().out.strip()
    assert version_out == f"modelarena {cli.get_version()}"


def test_cli_missing_and_unknown_command_return_exit_code_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main([]) == 2
    assert "usage: modelarena" in capsys.readouterr().err

    assert cli.main(["not-a-command"]) == 2
    err = capsys.readouterr().err
    assert "unknown command 'not-a-command'" in err
    assert "run" in err


@pytest.mark.parametrize(
    ("command", "expected_module", "forwarded", "return_value", "expected_code"),
    [
        ("run", "scripts.run_local", ["--api-port", "8766"], 0, 0),
        ("server", "apps.api.server", ["--port", "8766"], None, 0),
        ("worker", "apps.api.workers.runner", ["--once"], 130, 130),
        ("demo", "scripts.demo", ["--dataset", "breast-cancer"], 0, 0),
        ("fetch-examples", "scripts.fetch_examples", ["--dataset", "breast-cancer"], 2, 2),
    ],
)
def test_cli_dispatches_each_subcommand_with_verbatim_args(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    expected_module: str,
    forwarded: list[str],
    return_value: int | None,
    expected_code: int,
) -> None:
    calls: list[tuple[str, list[str] | None]] = []

    def fake_loader(module_name: str):
        def fake_main(argv: list[str] | None = None):
            calls.append((module_name, argv))
            return return_value

        return fake_main

    monkeypatch.setattr(cli, "_load_target", fake_loader)

    code = cli.main([command, *forwarded])

    assert code == expected_code
    assert calls == [(expected_module, forwarded)]


def test_cli_forwards_subcommand_help_and_normalizes_system_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[list[str] | None] = []

    def fake_loader(_module_name: str):
        def fake_main(argv: list[str] | None = None):
            captured.append(argv)
            raise SystemExit(0)

        return fake_main

    monkeypatch.setattr(cli, "_load_target", fake_loader)

    assert cli.main(["server", "--help"]) == 0
    assert captured == [["--help"]]


def test_pyproject_registers_modelarena_console_script_and_clean_packaging() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["name"] == "modelarena"
    assert project["version"] == "1.0.0"
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert project["scripts"]["modelarena"] == "apps.cli:main"

    build_system = pyproject["build-system"]
    assert build_system["build-backend"] == "setuptools.build_meta"

    pkg_find = pyproject["tool"]["setuptools"]["packages"]["find"]
    assert "ml" in pkg_find["include"]
    assert "apps" in pkg_find["include"]
    assert "scripts" in pkg_find["include"]
    assert "tests" in pkg_find["exclude"]
    assert "apps.web" in pkg_find["exclude"]

    manifest_lines = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    assert "include LICENSE" in manifest_lines
    assert "include README.md" in manifest_lines
    assert "include CHANGELOG.md" in manifest_lines
    assert "recursive-include experiments/configs *.json" in manifest_lines
    assert not any(
        line.strip().startswith(("include data", "recursive-include data", "recursive-include artifacts"))
        for line in manifest_lines
    )


def test_installed_console_script_entrypoint_and_fast_lazy_startup() -> None:
    entry_points = metadata.entry_points(group="console_scripts", name="modelarena")
    assert any(ep.value == "apps.cli:main" for ep in entry_points)

    proc = subprocess.run(
        [sys.executable, "-m", "apps.cli", "--version"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "modelarena 1.0.0"
    assert proc.stderr == ""


def test_cli_module_import_stays_lightweight() -> None:
    code = (
        "import sys; import apps.cli; "
        "heavy = [m for m in ('torch', 'pandas', 'sklearn', 'fastapi', 'mlflow') if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
