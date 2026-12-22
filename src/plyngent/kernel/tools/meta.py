"""The one tool about the tool set itself: asking to be shown a group.

A session starts with the residents and gains a group by asking, and this is the asking. It is the
only tool that talks about the tools themselves, which is why it is the only member of
``Group.META`` — and why it has to be resident: a hint that points at a group nobody has been shown
is rewritten to a call of this tool, and a fallback nobody can reach is not a fallback.

It is also the only place that may ask for a group that does not exist yet: a *provider*'s group has no
tools until somebody wants them, and "wanting" is this call. That is one door for both kinds of group
on purpose — a model asks for a name it was told about, and whether the program already had the tools
is not its business.

What it says is what became usable: the tools take effect from the next round, because the block a model is
given may not change inside a round, so this answer is the one place the names can be said before they are
in the request. Asking twice for one group costs one change of the tool set — the second call finds nothing
new and says so, which is what keeps two calls in one answer from rewriting the prompt prefix twice.

The sentence says *usable* because there are two ways a group arrives and only one of them puts anything
in front of the prompt. A round that defers has declared these tools from its first request; what this call
changes is whether the model may call them, and the reach in the body is what a wire writes that with
(:data:`plyngent.kernel.toolresult.Reach`). A round that does not defer is the older story: the block grows
by exactly these declarations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import msgspec

from plyngent.kernel.cancel import Cancelled
from plyngent.kernel.failure import Failure
from plyngent.kernel.toolresult import Part, Reach, Text, ToolResult
from plyngent.kernel.toolspec import Group, Mutation, Res, ToolArgs, ToolSpec
from plyngent.kernel.words import counted

if TYPE_CHECKING:
    from collections.abc import Collection

    from plyngent.kernel.catalog import ToolView
    from plyngent.kernel.env import Env


class RequireArgs(ToolArgs, kw_only=True):
    """Show this session the tools of one group, from the next round on.

    ``group`` is the name the index line lists — ``document``, ``fs``, ``process`` —
    name: a group is what arrives together, with the section of the playbook that says how to use it.
    The set of names is not in the schema because it is a fact about this build's registry: a schema
    that moved with the registry would rewrite the prompt prefix every time a tool was added.
    """

    group: Annotated[str, msgspec.Meta(min_length=1, max_length=64)]


async def tool_require(env: Env, args: RequireArgs) -> ToolResult:
    """Make one group usable, and answer with the tools that were not reachable before this call.

    Two kinds of group arrive through here, and they are the same request from a model's side. A group of
    the program's own already has tools and is only being shown. A provider's group has no tools at all
    until somebody asks, so the asking *is* the making — which is why this is the only place that may
    ask, and why the words the provider wants said arrive with the answer.
    """
    view = env.tools
    members = dict(view.groups).get(args.group)
    if members is None:
        return await _not_here(env, view, args.group)
    # Asked before the disclosure, so "not visible" means "arriving now": the view a call is handed was
    # built for the round it runs in, and the group it is about to add is exactly what it does not hold.
    arriving = [name for name in members if view.get(name) is None]
    if not await env.session_state.disclose([args.group]):
        return ToolResult.ok(f"{args.group} is already usable")
    if not arriving:
        return _nothing_added(view, args.group)
    said = (
        f"{counted(len(arriving), 'tool')} from {args.group} "
        f"{'is' if len(arriving) == 1 else 'are'} usable from the next round: {', '.join(arriving)}"
    )
    return ToolResult.ok(said, body=(Reach(group=args.group, tools=tuple(arriving)),))


async def _not_here(env: Env, view: ToolView, group: str) -> ToolResult:
    """What to answer for a name that is not a group of the program's own.

    Three answers, and the order is the point: a provider's group is worth asking for, a group this
    program gave up on is not offered again until it restarts, and anything else is a name nothing has.
    """
    if group in _brought(view):
        return await _arriving(env, group)
    can = ", ".join([*_waiting(view), *_brought(view)])
    if group in view.gone:
        return ToolResult.of(
            Failure.ARGS,
            f"{group} was asked for in this program and did not come up, so it is not offered again until "
            f"the program restarts. It can still give: {can}",
        )
    return ToolResult.of(Failure.ARGS, f"no group named {group!r}; there are: {can}")


def _waiting(view: ToolView) -> list[str]:
    """The groups asking would add something to: a tool this session cannot call.

    A round that sent the whole table has made every tool of the program's own callable and put the
    sections that say how to use them in the prompt, so nothing of the program's own is on this list —
    only what the call cannot make at all, and that is a provider's group.
    """
    return [group for group, names in view.groups if _adds(view, names)]


def _adds(view: ToolView, names: Collection[str]) -> bool:
    """Whether this group still has something to give this session.

    A round that sent the whole table has made every tool of the program's own callable and put the
    sections that say how to use them in the prompt, so no group of the program's own has anything left —
    what is left for this call to give there is a provider's group, and that is not a group of this table.
    """
    if view.whole:
        return False
    return any(view.get(name) is None for name in names)


def _brought(view: ToolView) -> list[str]:
    """The groups a provider could make, which is a different question from a group that exists."""
    return [group for group, _summary in view.available]


def _nothing_added(view: ToolView, group: str) -> ToolResult:
    """The answer to asking for a group whose tools this session can already call.

    Which of the two sentences is the difference between a group that is already reachable and one this
    round declared callable: a whole round has already put the section that says how to use the group in
    the prompt, so there is nothing left to buy; a growing block has the tools but not yet that section,
    and a model told "resident" would not know that asking again is how the prompt comes to say it.
    """
    if view.whole:
        return ToolResult.ok(
            f"{group} is callable already: this program declares every tool of its own from the first "
            f"request, and this prompt already says how to use it"
        )
    return ToolResult.ok(f"{group} has nothing left to give: its tools are resident already")


async def _arriving(env: Env, group: str) -> ToolResult:
    """Ask this process for a group nothing has made yet, then show it and say how to use it.

    A provider that could not come up is a result: somebody else's server may be down, and
    the sentence says so and says to ask again — the same call, because nothing about the arguments was
    wrong. Its deadline is the provider's own, spent in one place, so what arrives here is either the
    group or an answer about why not.
    """
    try:
        arrived = await env.materialise(group)
    except Cancelled:
        raise
    except TimeoutError:
        # The making is the process's and goes on without this round, so the group is one this
        # conversation is still waiting for: a later round says it arrived, and the model spends no call
        # finding out.
        env.session_state.arriving.add(group)
        return ToolResult.of(Failure.TIMEOUT, f"{group} did not come up in its time; ask again if you still need it")
    except Exception as exc:  # noqa: BLE001 — a provider that failed is a result
        return ToolResult.of(Failure.BUSY, f"{group} could not be brought up: {exc}. Ask again if you still need it")
    try:
        shown = await env.session_state.disclose([group])
        if not shown:
            # The group was disclosed in an earlier process or an earlier round, so the row that shows it is
            # already in the log — but the tool block moved just now, and the count is what says so.
            _ = await env.session_state.notice_tools()
        _ = await env.session_state.host.trail.snapshot(env.session)
    except Exception as exc:  # noqa: BLE001 — the group is up; what failed is the record of it
        # The provider is up, and the row that shows the group to this conversation is what failed. An
        # exception from here would abort the turn over bookkeeping, so it is answered as one more
        # reason the group is not usable yet, and asking again writes the row.
        return ToolResult.of(
            Failure.BUSY, f"{group} came up, and this conversation could not keep the record of it: {exc}"
        )
    names = ", ".join(spec.name for spec in arrived.specs)
    said = f"{group} is up: {counted(len(arrived.specs), 'tool')}"
    if names:
        said += f" ({names})"
    body: tuple[Part, ...] = (Reach(group=group, tools=tuple(spec.name for spec in arrived.specs)),)
    if arrived.guide:
        body = (*body, Text(value=arrived.guide))
        said = f"{said}\n\n{arrived.guide}"
    return ToolResult.ok(said, body=body)


TOOL_REQUIRE = ToolSpec(
    name="tool_require",
    group=Group.META,
    args=RequireArgs,
    run=tool_require,
    uses=Res.TOOLS | Res.HISTORY,
    mutates=Mutation.SESSION,
)

SPECS: tuple[ToolSpec, ...] = (TOOL_REQUIRE,)
