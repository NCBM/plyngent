"""Each toolscript step goes through the same approval policy as a direct call."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import msgspec

from plyngent.kernel.toolresult import ToolResult
from plyngent.kernel.tools.code.plan import planned, reviewed
from plyngent.kernel.tools.code.sandbox import played
from plyngent.kernel.toolspec import Group, Mutation, Posture, Res, ToolArgs, ToolSpec

if TYPE_CHECKING:
    from plyngent.kernel.env import Env


class CodeArgs(ToolArgs, kw_only=True):
    """Run one Python program in which the tools named in ``tools`` are functions.

    A program is a value: it is not a file, it changes nothing about this conversation except through
    the tools it calls, and it answers only what it prints. ``print`` is the one way back — a step whose
    result is never printed is a step the conversation never reads, which is what makes a program cheaper
    than the calls it replaces. A call answers a ``Result``, and its fields are what a program reads:
    ``r.ok`` says whether it worked, ``r.summary`` is the one line the call would leave in a conversation,
    ``r.parts`` is the body's own structure, ``r.documents`` holds the handles a later call can read, and
    ``r.hints`` is what a refusal suggests. ``str(r)`` renders the body as the text a person would read.

    A built-in call inherits the program's ``intention`` unless it supplies its own.
    A call that did not work raises ``ToolFailed``, and the program decides what to do about that; one
    nobody catches ends the program with that failure, while the steps that already ran still stand.
    ``help()`` prints every tool this program may call, and ``help("read")`` prints one: its signature,
    which is generated from the schema, and the fields it takes.

    ``tools`` is the whole of what the program may call, by the names a round calls them by. A name
    outside it is refused before the program starts, and the answer names what it could call instead.
    It is an array of names, and a list written as text is not read as one.
    Each step uses the approval policy of its tool.
    """

    code: Annotated[str, msgspec.Meta(min_length=1, description="the program, as Python source")]
    tools: Annotated[list[str], msgspec.Meta(description="the tools this program may call, by name")]


async def run_toolscript(env: Env, args: CodeArgs) -> ToolResult:
    plan = planned(env.tools, args.tools)
    if isinstance(plan, ToolResult):
        return plan
    refused = reviewed(args.code, plan)
    if refused is not None:
        return refused
    return await played(env, code=args.code, plan=plan, intention=args.intention)


TOOLSCRIPT = ToolSpec(
    name="run_toolscript",
    group=Group.CODE,
    args=CodeArgs,
    run=run_toolscript,
    uses=Res.EXEC | Res.PATHS | Res.DOCUMENT | Res.TOOLS,
    mutates=Mutation.OUTSIDE | Mutation.WORKSPACE,
    delegates=True,
    posture=Posture.AUTO,
)

SPECS: tuple[ToolSpec, ...] = (TOOLSCRIPT,)
