"""Toolscript budgets and per-program state."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import asyncio


WALL_SECONDS = 120.0
"""Active RPC time excludes overlapping presence leases once."""

MAX_CALLS = 200
MAX_CHARS = 1 << 20
"""Source and printed output each have this character limit."""


@dataclass
class Script:
    clock: asyncio.Timeout
    commands: dict[str, bool] = field(default_factory=dict)
    leases: dict[int, float] = field(default_factory=dict)
    active: bool = True

    def hold(self, question: int, *, now: float, until: float | None) -> None:
        """Reserve the union of live leases. Returning early gives unused time back."""
        deadline = self.clock.when()
        if not self.active or self.clock.expired() or deadline is None or deadline <= now:
            return
        before = max(now, max(self.leases.values(), default=now))
        if until is None:
            _ = self.leases.pop(question, None)
        else:
            self.leases[question] = until
        after = max(now, max(self.leases.values(), default=now))
        self.clock.reschedule(deadline + (after - before))


current: ContextVar[Script | None] = ContextVar("script", default=None)
