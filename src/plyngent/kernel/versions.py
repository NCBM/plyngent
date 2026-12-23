"""Workspace versions through the current workspace's read policy."""

import asyncio
from typing import TYPE_CHECKING

from plyngent.kernel.access import AccessMode
from plyngent.kernel.history import Unreadable, Unwilling
from plyngent.kernel.recovery import lineage, status
from plyngent.kernel.workspace import PathRefused

if TYPE_CHECKING:
    from plyngent.kernel.host import Host
    from plyngent.kernel.reads import Reads
    from plyngent.wire.query import Versions

PAGE = 64000


def _check(host: Host, name: str) -> None:
    root = host.workspace.root
    path = host.workspace.resolve(name, AccessMode.READ)
    if path.relative_to(root).as_posix() != name or name == ".":
        msg = "Use a literal workspace-relative file name"
        raise ValueError(msg)


async def browse(host: Host, query: Versions, *, reads: Reads | None = None) -> str:
    try:
        if query.action == "status" and query.path:
            _check(host, query.path)
            trail = await lineage(host.trail, query.session, query.cursor, host.workspace.root / query.path)
            text = await asyncio.to_thread(status, host.workspace.root, query.path, host.history, reads, trail)
        else:
            text = await _browse(host, query)
    except Unwilling as exc:
        return f"Rollback refused: {exc.reason.value} {exc.path}"
    except Unreadable as exc:
        return f"Workspace history: {exc.reason.value}"
    except OSError, PathRefused, ValueError:
        return "Workspace history unavailable for this path"
    return text if len(text) <= PAGE else text[:PAGE] + "\n[truncated]"


async def _browse(host: Host, query: Versions) -> str:
    store = host.history
    if store is None:
        return "Workspace history unavailable"
    path = query.path
    if path:
        _check(host, path)
    if query.action == "log":
        return await asyncio.to_thread(store.recent, min(100, max(1, query.limit)), path) or "No versions"
    revision = await asyncio.to_thread(store.resolve_version, query.version)
    if query.action == "read" and path:
        data = await store.blob(revision, path)
        return "File unavailable" if data is None else data.decode("utf-8", errors="replace")
    parent = await store.parent(revision)
    if query.action == "diff" and path:
        older = await asyncio.to_thread(store.resolve_version, query.older) if query.older else parent
        return await store.diff(older, revision, paths=(f":(literal){path}",)) or "No changes"
    if query.action in {"show", "preview"}:
        paths = (path,) if path and query.action == "preview" else await store.changed(revision)
        for name in paths:
            _check(host, name)
        if query.action == "preview":
            _ = await asyncio.to_thread(store.preview, revision, paths)
        return f"{query.action}: {revision} (parent {parent or 'empty tree'})\n" + "\n".join(paths)
    return "Use log, show, preview, or supply a path for status, read or diff"
