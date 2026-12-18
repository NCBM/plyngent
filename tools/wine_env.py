"""Isolated Wine, Windows uv, Python, PDM and Git paths for this project.

Every location derives from this file's path or an environment override. The host project virtualenv and
the locked dependency files stay untouched.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

DEFAULT_WIN_PYTHON = "3.14"
DEFAULT_WIN_UV_VERSION = "0.11.28"
DEFAULT_WIN_GIT_VERSION = "2.56.1.windows.2"
VIEW_LINKS = (
    "src",
    "tests",
    "tools",
    "extras",
    "typings",
    "README.md",
    "LICENSE",
    "AGENTS.md",
)
VIEW_COPIES = ("pyproject.toml", "pdm.lock")
PROJECT_PATHS = ("src", "tests", "tools", "extras", "typings")
"""The linked tree directories Ruff and Basedpyright walk by name, because a traversal of the view skips symlinks."""


def repo_root() -> Path:
    """The repository root, taken from this file unless an override names it."""
    env = os.environ.get("PLYNGENT_SRC")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def wine_base() -> Path:
    """The isolated work directory, never the project tree itself."""
    env = os.environ.get("PLYNGENT_WINE_BASE")
    if env:
        return Path(env).expanduser().resolve()
    return Path(tempfile.gettempdir()).resolve() / "plyngent-wine"


def to_wine_z(path: Path) -> str:
    """Map an absolute host path to Wine's ``Z:`` mapping of the host root."""
    resolved = path.expanduser().resolve()
    if not resolved.is_absolute():
        msg = f"path must be absolute for Wine Z: mapping: {path}"
        raise ValueError(msg)
    return "Z:" + str(resolved).replace("/", "\\")


def to_wine_c(prefix: Path, host_path: Path) -> str:
    """Map a path under the Wine prefix drive_c to ``C:`` spelling."""
    resolved = host_path.expanduser().resolve()
    drive_c = (prefix / "drive_c").resolve()
    try:
        rel = resolved.relative_to(drive_c)
    except ValueError as exc:
        msg = f"{resolved} is not under {drive_c}"
        raise ValueError(msg) from exc
    return "C:\\" + str(rel).replace("/", "\\")


@dataclass(frozen=True, slots=True)
class WineLayout:
    """All host and Wine paths for one isolated environment."""

    src: Path
    base: Path
    prefix: Path
    view: Path
    bin_dir: Path
    uv_python: Path
    uv_cache: Path
    uv_tools: Path
    pdm_bootstrap: Path
    git_dir: Path
    win_python: str
    win_uv_version: str
    win_git_version: str

    @classmethod
    def from_env(cls) -> WineLayout:
        src = repo_root()
        base = wine_base()
        prefix_env = os.environ.get("PLYNGENT_WINEPREFIX")
        prefix = Path(prefix_env).expanduser().resolve() if prefix_env else base / "wineprefix"
        return cls(
            src=src,
            base=base,
            prefix=prefix,
            view=base / "project-view",
            bin_dir=base / "bin",
            uv_python=base / "uv-python",
            uv_cache=base / "uv-cache",
            uv_tools=base / "uv-tools",
            pdm_bootstrap=base / "venv-pdm",
            git_dir=base / "git",
            win_python=os.environ.get("WIN_PYTHON", DEFAULT_WIN_PYTHON),
            win_uv_version=os.environ.get("WIN_UV_VERSION", DEFAULT_WIN_UV_VERSION),
            win_git_version=os.environ.get("WIN_GIT_VERSION", DEFAULT_WIN_GIT_VERSION),
        )

    def find_win_python_host(self) -> Path | None:
        """Locate a Windows ``python.exe`` under the uv Python install directory."""
        if not self.uv_python.is_dir():
            return None
        candidates = sorted(
            self.uv_python.glob("cpython-*-windows-*/python.exe"),
            key=lambda path: path.stat().st_mtime,
        )
        if candidates:
            return candidates[-1]
        for path in sorted(self.uv_python.glob("*/python.exe")):
            return path
        return None

    @property
    def win_python_host(self) -> Path:
        found = self.find_win_python_host()
        if found is not None:
            return found
        return self.uv_python / f"cpython-{self.win_python}-windows-x86_64-none" / "python.exe"

    @property
    def win_python_z(self) -> str:
        return to_wine_z(self.win_python_host)

    @property
    def uv_exe(self) -> Path:
        return self.bin_dir / "uv.exe"

    @property
    def uvx_exe(self) -> Path:
        return self.bin_dir / "uvx.exe"

    @property
    def git_exe(self) -> Path:
        return self.git_dir / "cmd" / "git.exe"

    @property
    def pdm_exe(self) -> Path:
        return self.pdm_bootstrap / "Scripts" / "pdm.exe"

    @property
    def pdm_python_z(self) -> str:
        return to_wine_z(self.pdm_bootstrap / "Scripts" / "python.exe")

    def export_env(self) -> dict[str, str]:
        """Environment for Wine subprocesses, without the host project virtualenv."""
        env = os.environ.copy()
        _ = env.pop("VIRTUAL_ENV", None)
        env["WINEPREFIX"] = str(self.prefix)
        env["WINEDEBUG"] = os.environ.get("PLYNGENT_WINEDEBUG", "-all")
        env["UV_CACHE_DIR"] = to_wine_z(self.uv_cache)
        env["UV_PYTHON_INSTALL_DIR"] = to_wine_z(self.uv_python)
        env["UV_TOOL_DIR"] = to_wine_z(self.uv_tools)
        env["PDM_IGNORE_SAVED_PYTHON"] = "1"
        git_paths = [to_wine_z(self.git_dir / part) for part in ("cmd", "mingw64/bin", "usr/bin")]
        if existing := env.get("WINEPATH", ""):
            git_paths.insert(0, existing)
        env["WINEPATH"] = ";".join(git_paths)
        env["PLYNGENT_SRC"] = str(self.src)
        env["PLYNGENT_WINE_BASE"] = str(self.base)
        return env


def _say_err(text: str) -> None:
    _ = sys.stderr.write(f"{text}\n")


def require_cmds(*names: str) -> None:
    missing = [name for name in names if shutil.which(name) is None]
    if missing:
        msg = f"missing command(s): {', '.join(missing)}"
        raise RuntimeError(msg)


def run(cmd: list[str], *, env: dict[str, str], cwd: Path | None = None) -> int:
    _say_err("+ " + " ".join(cmd))
    return subprocess.call(cmd, env=env, cwd=cwd)


def ensure_prefix(layout: WineLayout, env: dict[str, str]) -> None:
    for path in (layout.uv_cache, layout.uv_python, layout.uv_tools, layout.bin_dir):
        path.mkdir(parents=True, exist_ok=True)
    if not (layout.prefix / "drive_c").is_dir():
        layout.prefix.mkdir(parents=True, exist_ok=True)
        _ = run(["wineboot", "-i"], env=env)


def ensure_windows_uv(layout: WineLayout) -> None:
    if layout.uv_exe.is_file() and layout.uvx_exe.is_file():
        return
    _say_err(f"Fetching Windows uv {layout.win_uv_version} ...")
    layout.bin_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/astral-sh/uv/releases/download/{layout.win_uv_version}/uv-x86_64-pc-windows-msvc.zip"
    zip_path = layout.bin_dir / "uv.zip"
    _ = urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(layout.bin_dir)
    if not layout.uv_exe.is_file():
        msg = f"uv.exe missing after extract: {layout.uv_exe}"
        raise RuntimeError(msg)


def ensure_windows_git(layout: WineLayout) -> None:
    """Fetch the 64-bit MinGit archive and unpack it beside the Windows tooling."""
    if layout.git_exe.is_file():
        return
    _say_err(f"Fetching MinGit {layout.win_git_version} ...")
    layout.git_dir.mkdir(parents=True, exist_ok=True)
    tag = layout.win_git_version.removeprefix("v")
    asset = tag.replace(".windows.", ".")
    url = f"https://github.com/git-for-windows/git/releases/download/v{tag}/MinGit-{asset}-64-bit.zip"
    zip_path = layout.base / "mingit.zip"
    _ = urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(layout.git_dir)
    if not layout.git_exe.is_file():
        msg = f"git.exe missing after extract: {layout.git_exe}"
        raise RuntimeError(msg)


def ensure_windows_python(layout: WineLayout, env: dict[str, str]) -> None:
    """Install Windows CPython through Wine's uv using a short version request."""
    if layout.find_win_python_host() is not None:
        return
    if not layout.uv_exe.is_file():
        msg = "Windows uv.exe missing; call ensure_windows_uv first"
        raise RuntimeError(msg)
    _say_err(f"Installing Windows CPython via Wine uv ({layout.win_python}) ...")
    code = run(["wine", str(layout.uv_exe), "python", "install", layout.win_python], env=env)
    if code != 0:
        msg = f"wine uv python install failed with exit {code}"
        raise RuntimeError(msg)
    found = layout.find_win_python_host()
    if found is None or not found.is_file():
        msg = f"Windows python.exe missing after install under {layout.uv_python}"
        raise RuntimeError(msg)


def ensure_pdm_bootstrap(layout: WineLayout, env: dict[str, str]) -> None:
    if layout.pdm_exe.is_file():
        return
    _say_err(f"Creating Windows bootstrap venv and pdm at {layout.pdm_bootstrap} ...")
    venv_z = to_wine_z(layout.pdm_bootstrap)
    code = run(["wine", str(layout.uv_exe), "venv", "--python", layout.win_python_z, venv_z], env=env)
    if code != 0:
        msg = f"uv venv failed with exit {code}"
        raise RuntimeError(msg)
    code = run(
        ["wine", str(layout.uv_exe), "pip", "install", "--python", layout.pdm_python_z, "pdm"],
        env=env,
    )
    if code != 0:
        msg = f"uv pip install pdm failed with exit {code}"
        raise RuntimeError(msg)


def refresh_project_view(layout: WineLayout) -> None:
    """Link sources and copy packaging files into an isolated project view."""
    if layout.view.exists():
        shutil.rmtree(layout.view)
    layout.view.mkdir(parents=True)
    for name in VIEW_LINKS:
        src = layout.src / name
        if src.exists():
            (layout.view / name).symlink_to(src)
    for name in VIEW_COPIES:
        src = layout.src / name
        if not src.is_file():
            msg = f"required file missing: {src}"
            raise FileNotFoundError(msg)
        _ = shutil.copy2(src, layout.view / name)


def find_project_venv_scripts(layout: WineLayout) -> Path | None:
    """Locate the PDM-created Windows project virtualenv Scripts directory."""
    in_project = layout.view / ".venv" / "Scripts"
    if in_project.is_dir() and (in_project / "python.exe").is_file():
        return in_project

    users = layout.prefix / "drive_c" / "users"
    if not users.is_dir():
        return None
    matches = sorted(path for path in users.glob("**/pdm/pdm/venvs/project-view-*/Scripts") if path.is_dir())
    return matches[-1] if matches else None


def wine_pdm(layout: WineLayout, env: dict[str, str], args: list[str]) -> int:
    if not layout.pdm_exe.is_file():
        msg = "bootstrap pdm missing; run setup first"
        raise RuntimeError(msg)
    if not layout.view.is_dir():
        refresh_project_view(layout)
    return run(["wine", str(layout.pdm_exe), *args], env=env, cwd=layout.view)


def wine_basedpyright(layout: WineLayout, env: dict[str, str], paths: list[str]) -> int:
    scripts = find_project_venv_scripts(layout)
    if scripts is None:
        msg = "project venv Scripts not found; run setup first"
        raise RuntimeError(msg)
    try:
        scripts_win = to_wine_c(layout.prefix, scripts)
    except ValueError:
        scripts_win = to_wine_z(scripts)
    out = layout.base / "basedpyright-out.txt"
    out_z = to_wine_z(out)
    args = " ".join(paths) if paths else "."
    cmdline = f"{scripts_win}\\basedpyright.exe {args} > {out_z} 2>&1"
    code = run(["wine", "cmd", "/c", cmdline], env=env, cwd=layout.view)
    if out.is_file():
        _ = sys.stdout.write(out.read_text(encoding="utf-8", errors="replace"))
    return code
