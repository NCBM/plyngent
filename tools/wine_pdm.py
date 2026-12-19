#!/usr/bin/env python3
"""CLI for an isolated Wine, Windows uv, Python and PDM environment.

The host project virtualenv and the locked dependency files stay untouched.

Usage:
  python tools/wine_pdm.py setup
  python tools/wine_pdm.py pdm <args...>
  python tools/wine_pdm.py run <args...>
  python tools/wine_pdm.py check [paths...]       # ruff, format check, basedpyright
  python tools/wine_pdm.py test [pytest-args...]  # full suite
  python tools/wine_pdm.py ci                     # check plus test
  python tools/wine_pdm.py pytest [args...]       # alias of test
  python tools/wine_pdm.py ruff [args...]
  python tools/wine_pdm.py format [args...]
  python tools/wine_pdm.py basedpyright [paths...]
  python tools/wine_pdm.py uvx <args...>
  python tools/wine_pdm.py python <args...>
  python tools/wine_pdm.py shell

Environment:
  PLYNGENT_SRC, PLYNGENT_WINE_BASE, PLYNGENT_WINEPREFIX, PLYNGENT_WINEDEBUG
  WIN_PYTHON (short uv request, default 3.14), WIN_UV_VERSION, WIN_GIT_VERSION
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.wine_env import (  # noqa: E402  # the script works both from its directory and from the repository root
    PROJECT_PATHS,
    WineLayout,
    ensure_pdm_bootstrap,
    ensure_prefix,
    ensure_windows_git,
    ensure_windows_python,
    ensure_windows_uv,
    find_project_venv_scripts,
    refresh_project_view,
    require_cmds,
    run,
    wine_basedpyright,
    wine_pdm,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def _out(text: str) -> None:
    _ = sys.stdout.write(f"{text}\n")


def _err(text: str) -> None:
    _ = sys.stderr.write(f"{text}\n")


def cmd_setup(layout: WineLayout, env: dict[str, str], _args: list[str]) -> int:
    require_cmds("wine", "wineboot")
    ensure_prefix(layout, env)
    ensure_windows_uv(layout)
    ensure_windows_git(layout)
    ensure_windows_python(layout, env)
    ensure_pdm_bootstrap(layout, env)
    refresh_project_view(layout)
    _err("Selecting Windows interpreter for PDM project-view ...")
    _ = wine_pdm(layout, env, ["use", "-f", layout.pdm_python_z])
    _err("pdm install --check -G :all (installs Windows dependencies) ...")
    code = wine_pdm(layout, env, ["install", "--check", "-G", ":all"])
    if code != 0:
        return code
    _out("")
    _out("Ready (host project virtualenv and lock files untouched).")
    _out(f"  PLYNGENT_SRC={layout.src}")
    _out(f"  PLYNGENT_WINE_BASE={layout.base}")
    _out(f"  WINEPREFIX={layout.prefix}")
    _out("")
    _out("Examples:")
    _out("  python tools/wine_pdm.py ci")
    _out("  python tools/wine_pdm.py check")
    _out("  python tools/wine_pdm.py test")
    _out('  python tools/wine_pdm.py run python -c "import sys, winpty; print(sys.platform, winpty)"')
    return 0


def cmd_pdm(layout: WineLayout, env: dict[str, str], args: list[str]) -> int:
    return wine_pdm(layout, env, args)


def cmd_run(layout: WineLayout, env: dict[str, str], args: list[str]) -> int:
    return wine_pdm(layout, env, ["run", *args])


def _project_paths(args: list[str]) -> list[str]:
    return args or list(PROJECT_PATHS)


def cmd_ruff(layout: WineLayout, env: dict[str, str], args: list[str]) -> int:
    paths = _project_paths(args)
    return wine_pdm(layout, env, ["run", "ruff", "check", *paths])


def cmd_format(layout: WineLayout, env: dict[str, str], args: list[str]) -> int:
    paths = _project_paths(args)
    return wine_pdm(layout, env, ["run", "ruff", "format", "--check", *paths])


def cmd_basedpyright(layout: WineLayout, env: dict[str, str], args: list[str]) -> int:
    paths = _project_paths(args)
    return wine_basedpyright(layout, env, paths)


def cmd_check(layout: WineLayout, env: dict[str, str], args: list[str]) -> int:
    """Ruff check, format check and basedpyright over the whole project view."""
    paths = _project_paths(args)
    code = cmd_ruff(layout, env, paths)
    if code != 0:
        return code
    code = cmd_format(layout, env, paths)
    if code != 0:
        return code
    return cmd_basedpyright(layout, env, paths)


def cmd_pytest(layout: WineLayout, env: dict[str, str], args: list[str]) -> int:
    # Keep the active test visible beside a thread dump when a Wine run stalls.
    return wine_pdm(layout, env, ["run", "pytest", "-v", "-o", "faulthandler_timeout=90", *args])


def cmd_ci(layout: WineLayout, env: dict[str, str], _args: list[str]) -> int:
    """Full Windows check: static checks and the complete test suite."""
    code = cmd_check(layout, env, [])
    if code != 0:
        return code
    return cmd_pytest(layout, env, [])


def cmd_uvx(layout: WineLayout, env: dict[str, str], args: list[str]) -> int:
    if not layout.uvx_exe.is_file():
        _err("error: Windows uvx missing; run setup first")
        return 1
    return run(["wine", str(layout.uvx_exe), *args], env=env, cwd=layout.view)


def cmd_python(layout: WineLayout, env: dict[str, str], args: list[str]) -> int:
    if find_project_venv_scripts(layout) is None:
        _err("error: project venv missing; run setup first")
        return 1
    return wine_pdm(layout, env, ["run", "python", *args])


def cmd_shell(layout: WineLayout, _env: dict[str, str], _args: list[str]) -> int:
    _out(f"PLYNGENT_SRC={layout.src}")
    _out(f"PLYNGENT_WINE_BASE={layout.base}")
    _out(f"WINEPREFIX={layout.prefix}")
    _out(f"WINE_VIEW={layout.view}")
    _out(f"WIN_PYTHON={layout.win_python_host}")
    _out(f"WIN_UV={layout.uv_exe}")
    _out(f"WIN_PDM={layout.pdm_exe}")
    _out(f"WIN_GIT={layout.git_exe}")
    _out("")
    _out("# Typical flow:")
    _out("#   python tools/wine_pdm.py setup")
    _out("#   python tools/wine_pdm.py ci")
    _out('#   python tools/wine_pdm.py run python -c "import winpty; print(winpty)"')
    return 0


_COMMANDS: dict[str, Callable[[WineLayout, dict[str, str], list[str]], int]] = {
    "setup": cmd_setup,
    "pdm": cmd_pdm,
    "run": cmd_run,
    "check": cmd_check,
    "ruff": cmd_ruff,
    "format": cmd_format,
    "test": cmd_pytest,
    "pytest": cmd_pytest,
    "ci": cmd_ci,
    "basedpyright": cmd_basedpyright,
    "pyright": cmd_basedpyright,
    "uvx": cmd_uvx,
    "python": cmd_python,
    "shell": cmd_shell,
    "env": cmd_shell,
}


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in {"-h", "--help"}:
        _out(__doc__ or "")
        return 0
    cmd = raw[0]
    rest = raw[1:]
    handler = _COMMANDS.get(cmd)
    if handler is None:
        _err(f"error: unknown command {cmd!r}")
        return 2
    layout = WineLayout.from_env()
    env = layout.export_env()
    try:
        return handler(layout, env, rest)
    except (RuntimeError, FileNotFoundError) as exc:
        _err(f"error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
