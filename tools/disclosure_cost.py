"""What a tool block costs a conversation, read off a journal rather than guessed at.

    tools/disclosure_cost.py [--workspace DIR | --journal FILE] [--session ID]

The question this answers is E196 ②'s, and it is asked before anything is built for it: a disclosure moves
the tool block, a moved block is a prompt prefix a provider has to charge again, and *how much* that costs
is a number in the log — ``prompt`` and ``cached`` on every usage row, and the block the row was charged
for beside them. What the numbers say decides which wire family a deferred block is worth writing first,
and a family that turns out to cost nothing worth the code is one not to write.

Three things are printed, and each is a different reading of the same rows:

* **one line per request**, so a conversation can be followed by eye — what it spent, how much of that the
  provider recognised, and what the tool block was;
* **by tool block**, so the same block charged twice is one row and the blocks can be compared;
* **moved against steady**, which is the answer: requests whose ``tools_epoch`` differs from the one before
  them in that session were asked with a tool block that had just changed, so whatever the provider failed
  to reuse is what this build's own disclosure cost.

Steady is the other side of it, and the pair is only meaningful together: a prefix is also broken by a
compaction, by thinking being trimmed, and by anything else that moves
:attr:`~plyngent.kernel.session.Session.prompt_plan_epoch` — which is why a row whose *plan* moved is
counted apart from both rather than folded into either.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from plyngent.kernel.journal import SqliteTrail, journal_path
from plyngent.kernel.trail import Usage

if TYPE_CHECKING:
    from collections.abc import Sequence

NO_JOURNAL = 2
"""What this exits with when there is no journal to read: an answer about a file, not about a block."""


@dataclass(frozen=True, slots=True)
class Charged:
    """One usage row, and where it stands among the rows before it in its own conversation."""

    session: str
    turn: int
    route: str
    prompt: int
    completion: int
    cached: int | None
    tools: int
    tools_epoch: int
    plan_epoch: int
    moved: bool
    """The tool block changed since the request before this one in this session: a disclosure landed."""
    planned: bool
    """Something else moved the prefix since then — a compaction, a trim, a plan change. Counted apart,
    because a miss that is not this build's tool block is not evidence about one.
    """
    cold: bool
    """The first request this journal holds for the conversation. There is no prefix in front of it to reuse,
    so its share says what a cold start costs and nothing about a block.
    """

    @property
    def share(self) -> float | None:
        """The fraction of the prompt the provider did not charge again, or ``None`` where it said nothing."""
        if self.cached is None or not self.prompt:
            return None
        return self.cached / self.prompt


def _rows(session: str, rows: Sequence[Usage]) -> list[Charged]:
    """One session's usage rows, each told whether the tool block and the rest of the prefix had moved."""
    out: list[Charged] = []
    tools_epoch, plan_epoch = 0, 0
    for row in rows:
        # The pair is written on the row as one number and the plan's other; a row that predates both is
        # zero, and there is nothing to compare it with, so it starts the comparison rather than breaking it.
        moved = bool(out) and row.tools_epoch != tools_epoch
        planned = bool(out) and row.plan_epoch != plan_epoch
        out.append(
            Charged(
                session=session,
                turn=row.turn,
                route=row.route,
                prompt=row.prompt,
                completion=row.completion,
                cached=row.cached,
                tools=row.tools,
                tools_epoch=row.tools_epoch,
                plan_epoch=row.plan_epoch,
                moved=moved and not planned,
                planned=planned,
                cold=not out,
            )
        )
        tools_epoch, plan_epoch = row.tools_epoch, row.plan_epoch
    return out


def _mean(values: Sequence[float]) -> str:
    return "—" if not values else f"{sum(values) / len(values):.0%}"


def _shares(rows: Sequence[Charged]) -> list[float]:
    return [one.share for one in rows if one.share is not None]


def _line(one: Charged) -> str:
    share = "—" if one.share is None else f"{one.share:.0%}"
    where = "cold" if one.cold else ("moved" if one.moved else ("plan" if one.planned else "steady"))
    return (
        f"  {one.turn:>3} {one.route[:20]:<20} {one.prompt:>7} {one.completion:>6} "
        f"{'—' if one.cached is None else one.cached:>7} {share:>5} "
        f"{one.tools:>3} {one.tools_epoch:>3} {where:>6}"
    )


def _by_session(rows: Sequence[Charged]) -> str:
    """One line per conversation: what it spent, how much was reused, and how often its block moved."""
    groups: dict[str, list[Charged]] = {}
    for one in rows:
        groups.setdefault(one.session, []).append(one)
    lines = ["  conversation         asks  mean prompt  cached share  blocks  moved"]
    for session, group in sorted(groups.items()):
        blocks = {(one.tools, one.tools_epoch) for one in group}
        moved = sum(1 for one in group if one.moved)
        prompt = sum(one.prompt for one in group) / len(group)
        lines.append(
            f"  {session[:18]:<18} {len(group):>5} {prompt:>12.0f}  {_mean(_shares(group)):>12} "
            f"{len(blocks):>7} {moved:>6}"
        )
    return "\n".join(lines)


def _by_block(rows: Sequence[Charged]) -> str:
    """The same block charged more than once, so the cost of a block can be read without following turns."""
    groups: dict[tuple[int, int], list[Charged]] = {}
    for one in rows:
        groups.setdefault((one.tools, one.tools_epoch), []).append(one)
    lines = ["", "by tool block:", "  tools  epoch  asks  mean prompt  cached share"]
    for (tools, epoch), group in sorted(groups.items()):
        prompt = sum(one.prompt for one in group) / len(group)
        lines.append(f"  {tools:>5}  {epoch:>5} {len(group):>5} {prompt:>12.0f}  {_mean(_shares(group)):>12}")
    return "\n".join(lines)


def _verdict(rows: Sequence[Charged]) -> str:
    """The one comparison the decision rests on: what a moved tool block cost against a steady one.

    The first request of a conversation is on neither side: nothing is cached in front of it, so its share
    is the price of starting at all. A compaction or a trim is likewise counted apart — a prefix that moved
    for another reason is not evidence about the tool block.
    """
    moved_rows = [one for one in rows if one.moved]
    steady_rows = [one for one in rows if not one.moved and not one.planned and not one.cold]
    moved, steady = _shares(moved_rows), _shares(steady_rows)
    lines = ["", "moved against steady:"]
    lines.append(f"  a disclosure had just landed: {len(moved):>5} asks, cached {_mean(moved)}")
    lines.append(f"  the block was unchanged:        {len(steady):>5} asks, cached {_mean(steady)}")
    if not moved or not steady:
        lines.append("  one side is empty, so this journal says nothing yet about what a disclosure costs")
        return "\n".join(lines)
    steady_mean, moved_mean = sum(steady) / len(steady), sum(moved) / len(moved)
    drop = steady_mean - moved_mean
    if drop >= 0:
        lines.append(f"  a moved block reuses {drop:.0%} less of its prompt than a steady one")
    else:
        lines.append(f"  a moved block reuses {-drop:.0%} more of its prompt than a steady one")
        lines.append("  so the block is not what the miss is")
    fresh = f"  one moved block charged again:  {_charged(moved_rows):>5} prompt tokens"
    lines.append(fresh + f", the steady one {_charged(steady_rows):>5}")
    return "\n".join(lines)


def _charged(rows: Sequence[Charged]) -> str:
    """How many prompt tokens one of these requests was charged for in full, on average."""
    if not rows:
        return "—"
    return f"{sum(one.prompt - (one.cached or 0) for one in rows) / len(rows):.0f}"


async def _read(journal: Path, session: str | None) -> list[Charged]:
    """Every usage row in the journal, or one conversation's, with the comparison already worked out."""
    trail = SqliteTrail(journal)
    await trail.open()
    try:
        sessions = (session,) if session is not None else await trail.sessions()
        charged: list[Charged] = []
        for name in sessions:
            rows = [entry.payload for entry in await trail.entries(name) if isinstance(entry.payload, Usage)]
            charged.extend(_rows(name, rows))
        return charged
    finally:
        await trail.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="What this build's tool disclosure cost, per request.")
    where = parser.add_mutually_exclusive_group()
    _ = where.add_argument("--workspace", type=Path, default=None, help="the tree whose journal to read")
    _ = where.add_argument("--journal", type=Path, default=None, help="the journal file itself")
    _ = parser.add_argument("--session", default=None, help="one conversation, by id")
    _ = parser.add_argument("--rows", action="store_true", help="one line per request, not just the summary")
    options = parser.parse_args(argv)

    journal = (
        options.journal
        if options.journal is not None
        else journal_path(options.workspace if options.workspace is not None else Path.cwd())
    )
    if not journal.is_file():
        print(f"no journal at {journal}", file=sys.stderr)  # noqa: T201 — this is a program
        return NO_JOURNAL

    rows = asyncio.run(_read(journal, options.session))
    if not rows:
        print(f"{journal} holds no usage row: no conversation here has asked a model")  # noqa: T201
        return 0

    print(f"{journal}: {len(rows)} requests")  # noqa: T201
    print(_by_session(rows))  # noqa: T201
    print(_by_block(rows))  # noqa: T201
    print(_verdict(rows))  # noqa: T201
    if options.rows:
        print("\n  turn route                 prompt compl  cached share too epo  where")  # noqa: T201
        for one in rows:
            print(_line(one))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
