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

from plyngent.kernel.toolresult import ToolResult
from plyngent.kernel.toolspec import Group, Mutation, Res, ToolArgs, ToolSpec

if TYPE_CHECKING:
    from plyngent.kernel.env import Env


class ListArgs(ToolArgs, kw_only=True):
    """Ask what children this conversation has, and where each one stands.

    It takes nothing: the answer belongs to the conversation that asked, and a number in the listing is
    what every other call about a child is made with.
    """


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


SUBAGENT_LIST = ToolSpec(
    name="subagent_list",
    group=Group.SUBAGENT,
    args=ListArgs,
    run=tool_list,
    uses=Res.SUBAGENT,
    mutates=Mutation.NONE,
)

SPECS: tuple[ToolSpec, ...] = (SUBAGENT_LIST,)
