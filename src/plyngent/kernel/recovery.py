"""Compare the saved bytes behind three references. HEAD and index may share one object."""

import os
import subprocess
from hashlib import sha256
from typing import TYPE_CHECKING

from plyngent.kernel.history import Unreadable, project_environment

if TYPE_CHECKING:
    from pathlib import Path

    from plyngent.kernel.history import History
    from plyngent.kernel.reads import Reads


def _git(root: Path, *args: str) -> bytes:
    env = project_environment()
    return subprocess.run(
        [
            "git",
            "--no-optional-locks",
            "--no-replace-objects",
            "--literal-pathspecs",
            "-c",
            "core.fsmonitor=false",
            *args,
        ],
        cwd=root,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
        timeout=5,
    ).stdout


def _project(target: Path, raw: bytes, *, staged: bool) -> str:
    root, name = target.parent, target.name
    try:
        args = ("ls-files", "--stage", "-z") if staged else ("ls-tree", "-z", "HEAD")
        rows = _git(root, *args, "--", name).split(b"\0")
        for row in rows:
            fields, _, path = row.partition(b"\t")
            if path != os.fsencode(name):
                continue
            mode, second, third = fields.split()
            if staged and third != b"0":
                return "unmerged"
            if mode not in {b"100644", b"100755"}:
                return "other file type"
            oid = (second if staged else third).decode("ascii")
            if int(_git(root, "cat-file", "-s", oid)) != len(raw):
                return "different"
            return "exact" if _git(root, "cat-file", "blob", oid) == raw else "different"
    except OSError, ValueError, subprocess.SubprocessError:
        return "unavailable"
    return "absent"


def _saved(store: History | None, name: str, raw: bytes) -> str:
    if store is None:
        return "unavailable"
    try:
        return store.compare(name, raw)
    except OSError, Unreadable:
        return "unavailable"


def status(root: Path, name: str, store: History | None, reads: Reads | None) -> str:
    target = root / name
    if target.is_symlink() or not target.is_file():
        return "Status requires a regular workspace file"
    raw = target.read_bytes()
    saved = _saved(store, name, raw)
    head = _project(target, raw, staged=False)
    index = _project(target, raw, staged=True)
    count = (saved, head, index).count("exact")
    lines = [
        f"{name}: {len(raw):,} bytes",
        f"Workspace history: {saved}",
        f"Git HEAD: {head}",
        f"Git index: {index}",
        f"Matching references: {count}",
    ]
    if reads is not None:
        seen = reads.seen(target)
        numbered = len(reads.lines(target)) if seen and seen[1] == sha256(raw).digest() else 0
        lines.append(f"Numbered lines this turn: {numbered} / {len(raw.decode('utf-8', 'replace').splitlines())}")
    return "\n".join(lines)
