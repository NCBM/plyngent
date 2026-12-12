"""The code a repository runs on its own: its hooks.

``git commit`` runs ``.git/hooks/pre-commit`` when there is one, and no word on the command line says so.
That file is in the workspace, so it can be read and shown — and its fingerprint is what a yes is kept by,
because a hook whose text changed is a different program and the yes to the old one is worth nothing.

A subcommand this table does not name runs none of them. That is the right answer for ``git status`` and the
deliberate one for the long tail: an entry guessed wrong would be a hook nobody read running unasked, which
is the whole reason the table exists.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from plyngent.kernel.access import AccessMode
from plyngent.kernel.command_scan import unwrap_command
from plyngent.kernel.workspace import PathRefused

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from plyngent.kernel.env import Env

_HOOKS: dict[str, frozenset[str]] = {
    "am": frozenset({"applypatch-msg", "pre-applypatch", "post-applypatch"}),
    "checkout": frozenset({"post-checkout"}),
    "cherry-pick": frozenset({"prepare-commit-msg", "commit-msg", "post-commit"}),
    "clone": frozenset({"post-checkout"}),
    "commit": frozenset({"pre-commit", "prepare-commit-msg", "commit-msg", "post-commit"}),
    "fetch": frozenset({"post-fetch"}),
    "gc": frozenset({"pre-gc", "post-gc"}),
    "merge": frozenset({"pre-merge-commit", "prepare-commit-msg", "commit-msg", "post-merge"}),
    "pull": frozenset({"post-merge", "pre-push"}),
    "push": frozenset({"pre-push"}),
    "rebase": frozenset({"pre-rebase", "post-rewrite"}),
    "receive-pack": frozenset({"pre-receive", "update", "post-receive", "post-update"}),
    "revert": frozenset({"prepare-commit-msg", "commit-msg", "post-commit"}),
    "switch": frozenset({"post-checkout"}),
}
"""Which hooks each subcommand runs, by the names git looks for under ``.git/hooks``."""

_HOOK_DIR = ".git/hooks"
_TAKES_A_VALUE: frozenset[str] = frozenset(
    {"-C", "-c", "--config-env", "--exec-path", "--git-dir", "--namespace", "--work-tree"}
)
"""``git``'s own options that eat the next word, so the word after one is not the subcommand."""


@dataclass(frozen=True, slots=True)
class Hooks:
    """What a command will run from the repository's hooks, and the fingerprint that names it."""

    names: tuple[str, ...]
    text: str
    fingerprint: str

    @property
    def key(self) -> str:
        """What a yes to this exact text is kept by; a hook that changes is asked about again."""
        return f"hooks:{self.fingerprint}"


def names_for(command: Sequence[str]) -> frozenset[str]:
    """The hooks *command* runs, read off the subcommand table; empty when it runs none.

    The first word that is not an option is the subcommand, and the options that eat a value are stepped
    over — ``git -c user.name=x commit`` is a commit. An option this build does not know is skipped as the
    flag it looks like, so a *newer* git flag cannot make a hook invisible.
    """
    scan = unwrap_command(command)
    if scan.base != "git":
        return frozenset()
    index = 1
    while index < len(scan.command):
        token = scan.command[index]
        if token in _TAKES_A_VALUE:
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        return _HOOKS.get(token, frozenset())
    return frozenset()


def hooks_of(command: Sequence[str], env: Env, *, cwd: Path) -> Hooks | None:
    """The hook files *command* will run, as the text they hold and the fingerprint over that text.

    Read through the workspace, which is the only thing that may refuse a path: a hook this build will not
    open is left out, and one left out is a hook the question does not claim to have read. A hook that is
    absent, empty or compiled is not run — git skips what it cannot execute — so none of the three is here.
    """
    names = names_for(command)
    if not names:
        return None
    found: list[tuple[str, str]] = []
    for name in sorted(names):
        spelled = str(cwd / _HOOK_DIR / name)
        try:
            where = env.resolve(spelled, AccessMode.READ)
            raw = where.read_bytes()
        except PathRefused, OSError:
            continue
        if not raw or b"\0" in raw[:8192]:
            continue
        found.append((name, raw.decode("utf-8", "replace")))
    if not found:
        return None
    digest = hashlib.sha256("\0".join(f"{name}\0{body}" for name, body in found).encode())
    text = "\n\n".join(f"# {_HOOK_DIR}/{name}\n{body.rstrip()}" for name, body in found)
    return Hooks(names=tuple(name for name, _ in found), text=text, fingerprint=digest.hexdigest()[:16])
