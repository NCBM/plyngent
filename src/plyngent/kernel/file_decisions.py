"""Explicit decisions about resolved workspace paths. Each caller supplies its active scopes."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from plyngent.kernel.approvals import Approved
from plyngent.kernel.paths import key
from plyngent.wire.ask import Severity

_PERSISTENT = "file-decision-v2"
_SUBJECT_FIELDS = 7
CAPABILITIES = ("overwrite", "delete", "move", "copy")


class Lifetime(StrEnum):
    ONCE = "once"
    SCRIPT = "script"
    RUN = "run"
    SESSION = "session"
    WORKSPACE = "workspace"


@dataclass(frozen=True)
class Scope:
    lifetime: Lifetime
    identity: str


@dataclass(frozen=True)
class FileRule:
    scope: Scope
    capability: str
    target: Path
    subtree: bool
    allow: bool

    def covers(self, path: Path) -> bool:
        return path == self.target or (self.subtree and path.is_relative_to(self.target))


def shared_scopes(session: str) -> dict[str, Scope]:
    return {
        "this workspace": Scope(Lifetime.WORKSPACE, "current"),
        "this session": Scope(Lifetime.SESSION, session),
        "this run": Scope(Lifetime.RUN, "current"),
    }


class FileDecisions:
    """One table per workspace. Access checks and mandatory questions stay with the executor."""

    def __init__(self, root: Path) -> None:
        self._root: Path = Path(key(root))
        self._rules: dict[FileRule, str] = {}

    def record(self, rule: FileRule) -> None:
        target = Path(key(rule.target))
        if not rule.scope.identity or not target.is_relative_to(self._root) or ".." in target.parts:
            msg = "A decision needs a scope and a resolved workspace target"
            raise ValueError(msg)
        normalized = FileRule(rule.scope, rule.capability, target, rule.subtree, rule.allow)
        _ = self._rules.setdefault(normalized, secrets.token_hex(6))

    def visible(self, session: str) -> dict[str, FileRule]:
        return {token: rule for rule, token in self._rules.items() if rule.scope in shared_scopes(session).values()}

    def row(self, rule: FileRule) -> Approved:
        if rule.scope.lifetime not in (Lifetime.SESSION, Lifetime.WORKSPACE) or rule.capability not in CAPABILITIES:
            msg = "Only session and workspace file decisions belong in the journal"
            raise ValueError(msg)
        subject = (
            key(self._root),
            rule.scope.lifetime.value,
            rule.scope.identity,
            rule.capability,
            key(rule.target),
            "directory" if rule.subtree else "file",
            "allow" if rule.allow else "deny",
        )
        # The journal separates subject parts with a control character legal in POSIX filenames.
        if any("\x1f" in part for part in subject):
            msg = "A journal subject cannot contain the field separator"
            raise ValueError(msg)
        return Approved(scope=_PERSISTENT, subject=subject, severity=Severity.CONFIRM)

    def load(self, rows: tuple[Approved, ...]) -> None:
        for row in rows:
            if row.scope != _PERSISTENT or row.severity is not Severity.CONFIRM or len(row.subject) != _SUBJECT_FIELDS:
                continue
            root, lifetime, identity, capability, target, kind, decision = row.subject
            if capability not in CAPABILITIES or root != key(self._root):
                continue
            if lifetime not in (Lifetime.SESSION.value, Lifetime.WORKSPACE.value):
                continue
            if kind not in ("directory", "file") or decision not in ("allow", "deny"):
                continue
            scope = Scope(Lifetime(lifetime), identity)
            self.record(FileRule(scope, capability, Path(target), kind == "directory", decision == "allow"))

    def remove(self, rule: FileRule) -> None:
        _ = self._rules.pop(rule, None)

    def expire(self, scope: Scope) -> None:
        self._rules = {rule: token for rule, token in self._rules.items() if rule.scope != scope}

    def decide(self, active: frozenset[Scope], capability: str, path: Path) -> bool | None:
        target = Path(key(path))
        if not target.is_relative_to(self._root) or ".." in target.parts:
            return None
        answer = None
        for rule in self._rules:
            if rule.scope in active and rule.capability == capability and rule.covers(target):
                if not rule.allow:
                    return False
                answer = True
        return answer
