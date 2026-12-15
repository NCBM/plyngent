"""The children one conversation has made, and the calls that speak to them.

A subagent is a conversation of this kernel's own: its own turns, its own context, and its own place in
the log. What a parent gets from it is a number, a state, and — when it asks for one — a snapshot of what
the child has been told and done. The parent stays the only one that coordinates: a child is not given the
tool that opens children, and the list is all one sibling may know about another.

This module holds the read half first, because a listing is what every later call is decided from. A
conversation that has opened nothing answers so, and that answer is the same shape as one holding three:
what a model reads here never depends on whether anybody is running.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent.kernel.failure import Failure
from plyngent.kernel.subagents import Escalation, NoRoom, OpenRequest
from plyngent.kernel.toolresult import ToolResult
from plyngent.kernel.toolspec import Group, Intention, Mutation, Res, ToolArgs, ToolSpec

if TYPE_CHECKING:
    from plyngent.kernel.env import Env


class OpenArgs(ToolArgs, kw_only=True):
    """Start a child on a task of its own: the words it is given, and where its work goes.

    ``prompt`` is the whole of what the child is told, because it is started with one turn and has no
    history of this conversation to read. ``branch`` is where a child that writes would put its work; a
    child is given tools that only read today, so it is recorded and nothing commits to it yet.
    """

    prompt: str
    """The first thing the child is asked, in full: it does not see the conversation that opened it."""
    branch: str = ""
    """Where the child's work would go, when it is given tools that write. Empty is a child that writes nowhere."""


class CloseArgs(ToolArgs, kw_only=True):
    """Stop one child: the number it is called by, and nothing else.

    Closing is how a place comes back, so a parent that has finished with a child says so instead of waiting
    for it to end on its own. What the child did up to that moment stays in its own conversation.
    """

    number: int
    """The number :func:`tool_list` gave it, which is how every call about a child names one."""


class ListArgs(ToolArgs, kw_only=True):
    """Ask what children this conversation has, and where each one stands.

    It takes nothing: the answer belongs to the conversation that asked, and a number in the listing is
    what every other call about a child is made with.
    """


async def tool_open(env: Env, args: OpenArgs) -> ToolResult:
    """Start one child and answer with its number, which is how the parent speaks to it from then on.

    Two refusals are the conversation's rather than the call's: it may already hold as many children as it
    may, and the next one may cost a question heavier than this build can put. Both are answered with the
    count, because a model told only "no" cannot tell a full conversation from a broken one. Nothing is
    waited for here — the child's rounds run beside this one — so the answer is the state it started in.
    """
    try:
        child = await env.subagents.spawn(OpenRequest(intention=args.intention, prompt=args.prompt, branch=args.branch))
    except NoRoom as exc:
        return ToolResult.of(Failure.LIMIT, str(exc))
    except Escalation as exc:
        return ToolResult.of(Failure.DENIED, str(exc))
    where = f" on branch {args.branch}" if args.branch else ""
    return ToolResult.ok(f"subagent {child.number} is {child.state}{where}: {child.intention}")


async def tool_close(env: Env, args: CloseArgs) -> ToolResult:
    """Stop one child and give its place back, and answer with where it ended.

    The number is the parent's, so a number this conversation never opened is refused by the kernel and not
    looked up in anything global: a call cannot reach another parent's child by guessing a small integer.
    """
    try:
        child = await env.subagents.dismiss(args.number)
    except LookupError as exc:
        return ToolResult.of(Failure.MISSING, str(exc))
    return ToolResult.ok(f"subagent {child.number} is {child.state}: {child.intention}")


async def tool_list(env: Env, _args: ListArgs) -> ToolResult:
    """Every child of this conversation that is still open, and the two counts they are held against."""
    nursery = env.nursery
    children = nursery.listing(env.session)
    tally = nursery.tally(env.session)
    held = f"{tally.open}/{tally.quota.quota} open, {tally.opened} opened"
    if not children:
        return ToolResult.ok(f"no subagents: this conversation has {held} and has made none")
    lines = [f"Subagents: {held}", ""]
    for one in children:
        branch = one.branch or "no branch"
        lines.append(f"{one.number}  {one.state:<9}  {branch:<24}  {one.intention}")
    return ToolResult.ok("\n".join(lines))


SUBAGENT_OPEN = ToolSpec(
    name="subagent_open",
    group=Group.SUBAGENT,
    args=OpenArgs,
    run=tool_open,
    uses=Res.SUBAGENT,
    mutates=Mutation.SESSION,
    intention=Intention.REQUIRED,
)


SUBAGENT_CLOSE = ToolSpec(
    name="subagent_close",
    group=Group.SUBAGENT,
    args=CloseArgs,
    run=tool_close,
    uses=Res.SUBAGENT,
    mutates=Mutation.SESSION,
)


SUBAGENT_LIST = ToolSpec(
    name="subagent_list",
    group=Group.SUBAGENT,
    args=ListArgs,
    run=tool_list,
    uses=Res.SUBAGENT,
    mutates=Mutation.NONE,
)

SPECS: tuple[ToolSpec, ...] = (SUBAGENT_OPEN, SUBAGENT_CLOSE, SUBAGENT_LIST)
