"""Stdlib-only console script entrypoint for ModelArena."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from importlib import import_module, metadata
import sys

_FALLBACK_VERSION = "1.0.0"

_COMMAND_SPECS: dict[str, tuple[str, str, bool]] = {
    "run": (
        "scripts.run_local",
        "Start the local API server, worker, and Vite web UI together.",
        True,
    ),
    "server": (
        "apps.api.server",
        "Start the loopback-only FastAPI server.",
        True,
    ),
    "worker": (
        "apps.api.workers.runner",
        "Start the local training worker process.",
        True,
    ),
    "demo": (
        "scripts.demo",
        "Run an offline end-to-end named dataset demo.",
        False,
    ),
    "fetch-examples": (
        "scripts.fetch_examples",
        "Prepare offline example datasets and SHA-256 manifests.",
        False,
    ),
}

COMMANDS: tuple[str, ...] = tuple(_COMMAND_SPECS.keys())


def get_version() -> str:
    """Return the installed ModelArena distribution version."""
    try:
        return metadata.version("modelarena")
    except metadata.PackageNotFoundError:
        return _FALLBACK_VERSION


def _build_parser() -> argparse.ArgumentParser:
    lines = ["Commands:"]
    for name, (_module_name, description, _interrupt) in _COMMAND_SPECS.items():
        lines.append(f"  {name:<16}{description}")
    lines.extend(
        [
            "",
            "Examples:",
            "  modelarena run",
            "  modelarena server --port 8765 --ui-origin http://127.0.0.1:5173",
            "  modelarena worker --once",
            "  modelarena fetch-examples --dataset breast-cancer",
            "  modelarena demo --dataset breast-cancer",
            "",
            "Run 'modelarena <command> --help' for command-specific options.",
        ]
    )
    parser = argparse.ArgumentParser(
        prog="modelarena",
        description="Local CPU-only, leakage-safe tabular ML experimentation CLI.",
        epilog="\n".join(lines),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {get_version()}",
    )
    parser.add_argument(
        "command",
        choices=COMMANDS,
        help="Subcommand to execute.",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded verbatim to the selected subcommand.",
    )
    return parser


def _normalize_exit_code(code: object) -> int:
    if code is None:
        return 0
    if isinstance(code, bool):
        return int(code)
    if isinstance(code, int):
        return code
    return 1


def _load_target(module_name: str) -> Callable[[list[str] | None], object]:
    module = import_module(module_name)
    target = getattr(module, "main", None)
    if not callable(target):
        raise RuntimeError(f"CLI target module '{module_name}' does not expose callable main()")
    return target


def dispatch(command: str, forward_args: Sequence[str]) -> int:
    """Import and execute a single subcommand lazily."""
    if command not in _COMMAND_SPECS:
        raise ValueError(f"Unknown command: {command}")
    module_name, _description, needs_interrupt = _COMMAND_SPECS[command]
    if needs_interrupt:
        from apps.api.console import enable_console_interrupt

        enable_console_interrupt()
    target = _load_target(module_name)
    try:
        result = target(list(forward_args))
    except SystemExit as exc:
        return _normalize_exit_code(exc.code)
    return _normalize_exit_code(result)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the ``modelarena`` console script."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()

    if not raw_args:
        parser.print_help(sys.stderr)
        return 2

    first = raw_args[0]
    if first in ("-h", "--help"):
        parser.print_help(sys.stdout)
        return 0
    if first in ("-V", "--version"):
        print(f"modelarena {get_version()}")
        return 0
    if first not in _COMMAND_SPECS:
        print(
            f"modelarena: unknown command '{first}'. "
            f"Available commands: {', '.join(COMMANDS)}.",
            file=sys.stderr,
        )
        print("Run 'modelarena --help' for usage.", file=sys.stderr)
        return 2

    return dispatch(first, raw_args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
