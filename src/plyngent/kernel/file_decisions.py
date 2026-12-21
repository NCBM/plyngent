"""Explicit decisions about resolved workspace paths. Each caller supplies its active scopes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from plyngent.kernel.paths import key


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


class FileDecisions:
    """One table per workspace. Access checks and mandatory questions stay with the executor."""

    def __init__(self, root: Path) -> None:
        self._root: Path = Path(key(root))
        self._rules: set[FileRule] = set()

    def record(self, rule: FileRule) -> None:
        target = Path(key(rule.target))
        if not rule.scope.identity or not target.is_relative_to(self._root) or ".." in target.parts:
            msg = "A decision needs a scope and a resolved workspace target"
            raise ValueError(msg)
        self._rules.add(FileRule(rule.scope, rule.capability, target, rule.subtree, rule.allow))

    def expire(self, scope: Scope) -> None:
        self._rules = {rule for rule in self._rules if rule.scope != scope}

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
