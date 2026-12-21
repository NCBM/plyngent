"""The servers one configuration file names, started once so that a conversation need not be.

A server comes up when a conversation asks for its group, which is the worst moment to learn that the
program is not installed: the model has already spent a call on it. This program does that work on its own
and says what each server answered, so a file can be checked before anybody talks to it.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import TYPE_CHECKING

import click

from plyngent import config
from plyngent.kernel.mcp.server import McpServer

if TYPE_CHECKING:
    from plyngent.config import Settings


def check(path: Path | None) -> None:
    try:
        settings = config.load(path)
    except config.ConfigError as exc:
        raise click.ClickException(str(exc)) from exc
    if asyncio.run(_checked(settings)):
        raise SystemExit(1)


async def _checked(settings: Settings) -> int:
    """Check servers sequentially so startup contention cannot distort their timings."""
    if not settings.mcp.servers:
        click.echo("no server is configured")
        return 0
    failures = 0
    for one in settings.mcp.servers:
        server = McpServer(
            name=one.name,
            argv=one.argv,
            cwd=Path.cwd() if one.cwd is None else one.cwd,
            env=one.env,
            severity=one.severity,
        )
        began = time.monotonic()
        try:
            async with asyncio.timeout(server.timeout):
                specs = await server.materialise()
        except Exception as exc:  # noqa: BLE001 — a server that did not come up is the answer here
            failures += 1
            click.echo(f"{one.name}: did not come up — {exc}")
            continue
        finally:
            await server.close()
        counted = f"{len(specs)} tool" if len(specs) == 1 else f"{len(specs)} tools"
        took = (time.monotonic() - began) * 1000
        given = ", ".join(sorted(one.env)) or "nothing"
        click.echo(f"{one.name}: up, {counted} ({took:.0f} ms) — given {given}")
    return failures
