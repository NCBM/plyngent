"""Per-attempt diagnostics. A shared model serves several trees and concurrent turns, so the
caller supplies the destination through the task context. Only metadata crosses the storage boundary.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING
from uuid import uuid4
from weakref import WeakValueDictionary

import aiosqlite
import msgspec

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class Location:
    path: Path
    session: str
    turn: int
    cursor: str | None
    sources: tuple[tuple[str, bool], ...] = ()


location: ContextVar[Location | None] = ContextVar("location", default=None)


# Concurrent turns share one SQLite writer. Only external contention should spend the busy timeout.
_writers: WeakValueDictionary[tuple[asyncio.AbstractEventLoop, Path], asyncio.Lock] = WeakValueDictionary()


async def _write(
    path: Path,
    sql: str,
    values: tuple[object, ...],
    *,
    tools: tuple[str, bytes] | None = None,
    table: str = "",
) -> None:
    """Keep the write lock local to one observation. A locked or damaged sidecar can lose events."""
    with suppress(aiosqlite.Error, OSError, OverflowError):
        key = (asyncio.get_running_loop(), path)
        async with _writers.setdefault(key, asyncio.Lock()), aiosqlite.connect(path, timeout=0.05) as db:
            _ = await db.execute("BEGIN IMMEDIATE")
            _ = await db.execute("""CREATE TABLE IF NOT EXISTS request (
                id TEXT PRIMARY KEY, session TEXT, turn INTEGER, cursor TEXT, started_ns INTEGER,
                route TEXT, model TEXT, dialect TEXT, streaming INTEGER, bytes INTEGER, sha256 TEXT,
                status TEXT DEFAULT 'pending', http_status INTEGER, elapsed_ns INTEGER)""")
            async with db.execute("PRAGMA table_info(request)") as columns:
                names = {row[1] for row in await columns.fetchall()}
            if "response" not in names:
                _ = await db.execute("ALTER TABLE request ADD COLUMN response TEXT")
            if "shape" not in names:
                _ = await db.execute("ALTER TABLE request ADD COLUMN shape TEXT")
            if tools is not None:
                _ = await db.execute("CREATE TABLE IF NOT EXISTS toolset (digest TEXT PRIMARY KEY, body BLOB NOT NULL)")
                _ = await db.execute("INSERT OR IGNORE INTO toolset VALUES (?, ?)", tools)
            if table:
                _ = await db.execute(table)
            _ = await db.execute(sql, values)
            await db.commit()


class _Shape(msgspec.Struct, omit_defaults=True):
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool | None = None
    parallel_tool_calls: bool | None = None


def _shape(body: bytes, system: str, where: Location) -> tuple[str | None, tuple[str, bytes] | None]:
    """Keep the encoded declarations in wire order so a replay can verify the exact JSON."""
    with suppress(msgspec.DecodeError, RecursionError):
        tools = None
        fields = msgspec.json.decode(body, type=dict[str, msgspec.Raw])
        parameters = msgspec.json.decode(body, type=_Shape)
        shape: dict[str, object] = {"parameters": parameters}
        if where.sources:
            shape["entries"] = [entry for entry, _ in where.sources]
            shape["trimmed"] = [entry for entry, cut in where.sources if cut]
        if system:
            prompt = system.encode()
            shape["system_bytes"] = len(prompt)
            shape["system_sha256"] = sha256(prompt).hexdigest()
        for name in ("messages", "input", "tools"):
            if name in fields:
                raw = fields[name]
                shape[name] = len(msgspec.json.decode(raw, type=list[msgspec.Raw]))
                if name == "tools":
                    declarations = bytes(raw)
                    digest = sha256(declarations).hexdigest()
                    shape["tools_sha256"] = digest
                    tools = digest, declarations
        return msgspec.json.encode(shape).decode(), tools
    return None, None


class _Error(msgspec.Struct):
    type: object = None
    code: object = None
    param: object = None


class _Envelope(msgspec.Struct):
    error: _Error


@dataclass(frozen=True, slots=True)
class TransportEvent:
    key: str
    session: str
    turn: int
    outcome: str
    status: int | None
    elapsed_ns: int


type Debug = Callable[[TransportEvent], None]


@dataclass(frozen=True, slots=True)
class ToolTrace:
    """What one tool call cost, by the phases a stall is told apart in.

    Only timings, addresses and outcome cross the storage boundary: no arguments, no output, no program
    text. The call's place is the same address an event and an effect row name it by, so a step of a
    program hangs below the program's own call.
    """

    path: Path
    session: str
    turn: int
    call: str
    parent: str
    tool: str
    started_ns: int
    elapsed_ns: int
    approval_ns: int
    lock_ns: int
    run_ns: int
    history_ns: int
    outcome: str
    revision: str = ""
    history_limit: str = ""
    unswept: int = 0


_TOOL_TABLE = """CREATE TABLE IF NOT EXISTS tool_call (
    id TEXT PRIMARY KEY, session TEXT, turn INTEGER, call TEXT, parent TEXT, tool TEXT,
    started_ns INTEGER, elapsed_ns INTEGER, approval_ns INTEGER, lock_ns INTEGER,
    run_ns INTEGER, history_ns INTEGER, outcome TEXT, revision TEXT,
    history_limit TEXT, unswept INTEGER)"""


async def record_tool(trace: ToolTrace) -> None:
    """Keep one call's timings beside the model attempts of the same workspace, losing nothing it must not."""
    await _write(
        trace.path,
        """INSERT INTO tool_call
        (id,session,turn,call,parent,tool,started_ns,elapsed_ns,approval_ns,lock_ns,run_ns,history_ns,
         outcome,revision,history_limit,unswept) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            uuid4().hex,
            trace.session,
            trace.turn,
            trace.call,
            trace.parent,
            trace.tool,
            trace.started_ns,
            trace.elapsed_ns,
            trace.approval_ns,
            trace.lock_ns,
            trace.run_ns,
            trace.history_ns,
            trace.outcome,
            trace.revision,
            trace.history_limit,
            trace.unswept,
        ),
        table=_TOOL_TABLE,
    )


async def record_edit(
    path: Path,
    *,
    session: str,
    turn: int,
    call: str,
    started: int,
    size: int,
    numbered: int,
    parent: str,
    matched: bool | None,
    linked: int,
    origin: str,
) -> None:
    """NULL means there was no comparable blob. A match covers file bytes alone."""
    await _write(
        path,
        "INSERT INTO edit_evidence VALUES (?,?,?,?,?,?,?,?)",
        (session, turn, call, started, size, numbered, parent, matched),
        table="""CREATE TABLE IF NOT EXISTS edit_evidence (
            session TEXT, turn INTEGER, call TEXT, started_ns INTEGER, before_bytes INTEGER,
            numbered_lines INTEGER, parent_revision TEXT, parent_matches INTEGER)""",
    )

    await _write(
        path,
        "INSERT INTO edit_review VALUES (?,?,?,?,?,?,?)",
        (session, turn, call, started, linked, origin, origin == "created" and matched is True),
        table="""CREATE TABLE IF NOT EXISTS edit_review (
            session TEXT, turn INTEGER, call TEXT, started_ns INTEGER, linked INTEGER,
            origin TEXT, candidate INTEGER)""",
    )


_FAULT_TABLE = """CREATE TABLE IF NOT EXISTS fault (
    id TEXT PRIMARY KEY, session TEXT, turn INTEGER, at_ns INTEGER, kind TEXT,
    message TEXT, traceback TEXT)"""


async def record_fault(path: Path, *, session: str, turn: int, kind: str, message: str, traceback: str) -> None:
    """Keep one turn's uncaught exception, traceback and all.

    This is the record that outlives the terminal: a turn that raised ends with the word "the turn failed",
    and the reason used to exist only in a stack this build was not allowed to print. It is written while
    that turn is on its way out, and it never raises — a diagnostic that could replace the fault it
    describes would be worse than none.
    """
    await _write(
        path,
        "INSERT INTO fault (id,session,turn,at_ns,kind,message,traceback) VALUES (?,?,?,?,?,?,?)",
        (uuid4().hex, session, turn, time.monotonic_ns(), kind, message, traceback),
        table=_FAULT_TABLE,
    )


@dataclass(slots=True)
class Attempt:
    debug: Debug | None = None
    key: str = ""
    started: int = 0
    status: int | None = None
    response: dict[str, str | int] | None = None

    def received(self, status: int, headers: Mapping[str, str], *, secret: str) -> None:
        if not self.key:
            return
        self.status = status
        self.response = {"headers_ns": time.monotonic_ns() - self.started}
        request_id = headers.get("x-request-id") or headers.get("request-id")
        self._keep("request_id", request_id, secret)

    received_bytes: int = 0
    deltas: int = 0

    def chunk(self, size: int) -> None:
        if self.response is None or not size:
            return
        if not self.received_bytes:
            self.response["first_chunk_ns"] = time.monotonic_ns() - self.started
        self.received_bytes += size
        self.response["stream_bytes"] = self.received_bytes

    def delta(self) -> None:
        if self.response is None:
            return
        if not self.deltas:
            self.response["first_delta_ns"] = time.monotonic_ns() - self.started
        self.deltas += 1
        self.response["deltas"] = self.deltas

    def rejected(self, body: bytes, *, secret: str) -> None:
        """Providers can quote a whole prompt in the message. Keep only short identifiers."""
        if self.response is None:
            return
        with suppress(msgspec.DecodeError, RecursionError):
            error = msgspec.json.decode(body, type=_Envelope).error
            self._keep("type", error.type, secret)
            self._keep("code", error.code, secret)
            self._keep("param", error.param, secret)

    def _keep(self, name: str, value: object, secret: str) -> None:
        if self.response is None or not isinstance(value, str) or (secret and secret in value):
            return
        if re.fullmatch(r"[a-zA-Z0-9_.:\[\]-]{1,128}", value):
            self.response[name] = value

    def _emit(self, outcome: str, elapsed: int) -> None:
        if self.debug is None:
            return
        where = location.get()
        event = TransportEvent(
            self.key, where.session if where else "", where.turn if where else 0, outcome, self.status, elapsed
        )
        # An observer losing a notification must leave the provider's answer intact.
        with suppress(Exception):
            self.debug(event)

    async def begin(self, body: bytes, *, route: str, model: str, dialect: str, streaming: bool, system: str) -> None:
        """Commit before the network wait so an interrupted send leaves an unsettled row."""
        where = location.get()
        if where is None and self.debug is None:
            return
        self.key = uuid4().hex
        self._emit("pending", 0)
        if where is None:
            self.started = time.monotonic_ns()
            return
        shape, tools = _shape(body, system, where)
        await _write(
            where.path,
            """INSERT INTO request
            (id,session,turn,cursor,started_ns,route,model,dialect,streaming,bytes,sha256,shape)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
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
                shape,
            ),
            tools=tools,
        )
        self.started = time.monotonic_ns()

    async def finish(self, outcome: str) -> None:
        where = location.get()
        if not self.key:
            return
        elapsed = time.monotonic_ns() - self.started
        self._emit(outcome, elapsed)
        if where is not None:
            await _write(
                where.path,
                "UPDATE request SET status=?, http_status=?, elapsed_ns=?, response=? WHERE id=?",
                (outcome, self.status, elapsed, json.dumps(self.response), self.key),
            )
