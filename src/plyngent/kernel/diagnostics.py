"""Per-attempt diagnostics. A shared model serves several trees and concurrent turns, so the
caller supplies the destination through the task context. Only metadata crosses the storage boundary.
"""

from __future__ import annotations

import time
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING
from uuid import uuid4

import aiosqlite

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class Location:
    path: Path
    session: str
    turn: int
    cursor: str | None


location: ContextVar[Location | None] = ContextVar("location", default=None)


async def _write(path: Path, sql: str, values: tuple[object, ...]) -> None:
    """Keep the write lock local to one observation. A locked or damaged sidecar can lose events."""
    with suppress(aiosqlite.Error, OSError, OverflowError):
        async with aiosqlite.connect(path, timeout=0.05) as db:
            _ = await db.execute("""CREATE TABLE IF NOT EXISTS request (
                id TEXT PRIMARY KEY, session TEXT, turn INTEGER, cursor TEXT, started_ns INTEGER,
                route TEXT, model TEXT, dialect TEXT, streaming INTEGER, bytes INTEGER, sha256 TEXT,
                status TEXT DEFAULT 'pending', http_status INTEGER, elapsed_ns INTEGER)""")
            _ = await db.execute(sql, values)
            await db.commit()


@dataclass(slots=True)
class Attempt:
    key: str = ""
    started: int = 0
    status: int | None = None

    async def begin(self, body: bytes, *, route: str, model: str, dialect: str, streaming: bool) -> None:
        """Commit before the network wait so an interrupted send leaves an unsettled row."""
        where = location.get()
        if where is None:
            return
        self.key = uuid4().hex
        await _write(
            where.path,
            """INSERT INTO request
            (id,session,turn,cursor,started_ns,route,model,dialect,streaming,bytes,sha256)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                self.key,
                where.session,
                where.turn,
                where.cursor,
                time.time_ns(),
                route,
                model,
                dialect,
                streaming,
                len(body),
                sha256(body).hexdigest(),
            ),
        )
        self.started = time.monotonic_ns()

    async def finish(self, outcome: str) -> None:
        where = location.get()
        if where is not None and self.key:
            await _write(
                where.path,
                "UPDATE request SET status=?, http_status=?, elapsed_ns=? WHERE id=?",
                (outcome, self.status, time.monotonic_ns() - self.started, self.key),
            )
