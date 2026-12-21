"""Explicit decisions about one denylisted program, held against the scope the person chose.

The table answers one question about one key: whether a person has already said yes or no to running a
program that the denylist names. A key is what a yes is kept by — the program, and the word that made it
dangerous — so a decision about ``systemctl reboot`` says nothing about ``systemctl status``.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from pathlib import Path

from plyngent.kernel.approvals import Approved
from plyngent.kernel.file_decisions import Lifetime, Scope, shared_scopes
from plyngent.kernel.paths import key
from plyngent.wire.ask import Severity

_JOURNAL_SCOPE = "command-run-v1"
_SUBJECT_FIELDS = 5


@dataclass(frozen=True)
class CommandRule:
    scope: Scope
    key: str
    allow: bool


class CommandDecisions:
    """One table per workspace, matched by key. The question itself stays with the gate."""

    def __init__(self, root: Path) -> None:
        self._root: Path = Path(key(root))
        self._rules: dict[CommandRule, str] = {}

    def record(self, rule: CommandRule) -> None:
        if not rule.scope.identity or not rule.key:
            msg = "A decision needs a scope and a key"
            raise ValueError(msg)
        _ = self._rules.setdefault(rule, secrets.token_hex(6))

    def remove(self, rule: CommandRule) -> None:
        _ = self._rules.pop(rule, None)

    def expire(self, scope: Scope) -> None:
        self._rules = {rule: token for rule, token in self._rules.items() if rule.scope != scope}

    def visible(self, session: str) -> dict[str, CommandRule]:
        return {token: rule for rule, token in self._rules.items() if rule.scope in shared_scopes(session).values()}

    def decide(self, session: str, name: str) -> bool | None:
        answer = None
        for rule in self._rules:
            if rule.scope in shared_scopes(session).values() and rule.key == name:
                if not rule.allow:
                    return False
                answer = True
        return answer

    def row(self, rule: CommandRule) -> Approved:
        if rule.scope.lifetime not in (Lifetime.SESSION, Lifetime.WORKSPACE):
            msg = "Only session and workspace decisions belong in the journal"
            raise ValueError(msg)
        subject = (
            key(self._root),
            rule.scope.lifetime.value,
            rule.scope.identity,
            rule.key,
            "allow" if rule.allow else "deny",
        )
        if any("\x1f" in part for part in subject):
            msg = "A journal subject cannot contain the field separator"
            raise ValueError(msg)
        return Approved(scope=_JOURNAL_SCOPE, subject=subject, severity=Severity.DANGER)

    def load(self, rows: tuple[Approved, ...]) -> None:
        for row in rows:
            if row.scope != _JOURNAL_SCOPE or row.severity is not Severity.DANGER:
                continue
            if len(row.subject) != _SUBJECT_FIELDS:
                continue
            root, lifetime, identity, name, decision = row.subject
            if root != key(self._root) or not identity or not name:
                continue
            if lifetime not in (Lifetime.SESSION.value, Lifetime.WORKSPACE.value):
                continue
            if decision not in ("allow", "deny"):
                continue
            self.record(CommandRule(Scope(Lifetime(lifetime), identity), name, decision == "allow"))
