"""Behavioral verification of the fast, locked GitHub Actions CI workflow."""

from __future__ import annotations

from pathlib import Path
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _load_workflow() -> dict:
    assert CI_WORKFLOW_PATH.is_file(), "Expected .github/workflows/ci.yml to exist"
    data = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _all_run_commands(workflow: dict) -> list[str]:
    commands: list[str] = []
    for job in workflow.get("jobs", {}).values():
        for step in job.get("steps", []):
            run = step.get("run")
            if isinstance(run, str):
                commands.append(run)
    return commands


def test_ci_triggers_on_main_push_and_pull_request_with_read_permissions() -> None:
    workflow = _load_workflow()
    triggers = workflow.get("on") if "on" in workflow else workflow.get(True)
    assert isinstance(triggers, dict)
    assert "main" in triggers["push"]["branches"]
    assert "main" in triggers["pull_request"]["branches"]
    assert workflow.get("permissions") == {"contents": "read"}


def test_ci_runs_locked_fast_cpu_commands_and_whitespace_gate() -> None:
    workflow = _load_workflow()
    jobs = workflow.get("jobs", {})
    assert jobs, "CI workflow must define jobs"
    for job_name, job in jobs.items():
        assert isinstance(job.get("timeout-minutes"), int), f"{job_name} needs timeout-minutes"
        assert 1 <= job["timeout-minutes"] <= 20

    joined = "\n".join(_all_run_commands(workflow))
    assert "uv lock --check" in joined
    assert "uv sync --locked" in joined
    assert "uv run --locked --no-sync pytest tests/unit -q" in joined
    assert "npm --prefix apps/web ci" in joined
    assert "npm --prefix apps/web run build" in joined
    assert "git diff --check" in joined
    assert "uv run --locked --no-sync ruff check ." in joined
    assert "uv run --locked --no-sync mypy" in joined


def test_pyproject_configures_scoped_ruff_and_mypy_gates() -> None:
    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ruff_cfg = pyproject["tool"]["ruff"]
    assert "exclude" not in ruff_cfg
    assert "tests/legacy_admission" in ruff_cfg["extend-exclude"]
    assert ruff_cfg["lint"]["select"] == ["E9", "F"]

    mypy_cfg = pyproject["tool"]["mypy"]
    assert "ml/contracts.py" in mypy_cfg["files"]
    assert "apps/api/settings.py" in mypy_cfg["files"]
    assert "scripts/run_local.py" in mypy_cfg["files"]


def test_ci_excludes_heavy_e2e_demos_and_benchmarks() -> None:
    workflow = _load_workflow()
    joined = "\n".join(_all_run_commands(workflow))
    for forbidden in ("test:e2e", "playwright", "scripts.demo", "scripts.benchmark"):
        assert forbidden not in joined
