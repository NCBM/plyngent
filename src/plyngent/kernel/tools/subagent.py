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

from plyngent.kernel.documents import refuses
from plyngent.kernel.failure import Failure
from plyngent.kernel.model import Assistant
from plyngent.kernel.subagents import Escalation, NoRoom, OpenRequest
from plyngent.kernel.toolresult import Document, ToolResult
from plyngent.kernel.toolspec import Group, Intention, Mutation, Res, ToolArgs, ToolSpec
from plyngent.kernel.trail import transcript

if TYPE_CHECKING:
    from plyngent.kernel.env import Env, Mine
    from plyngent.kernel.subagents import Child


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


class StatusArgs(ToolArgs, kw_only=True):
    """Ask where some children stand, or where all of them do, and wait for one to move.

    An empty ``numbers`` is every child still open, which is what a parent asking "how is it going" means.
    ``wait`` is how long to wait for one of them to finish, fail, or stop on a question: the answer comes
    back the moment that happens, so a parent that opened two children waits once instead of asking twice.
    Naming the children still wanted is how a parent waits on what is left after it has read one of them.
    """

    numbers: tuple[int, ...] = ()
    """Children by the numbers the listing gave them, or empty for every child of this conversation."""
    wait: float = 0.0
    """Seconds to wait for one of them to move. Zero answers at once."""


class ReadArgs(ToolArgs, kw_only=True):
    """Read what one child has said, and take the whole of its conversation away as a document.

    The answer is the last thing the child said, which is how a child reports on the task it was given. The
    body carries the handle of a document holding every message it was handed and every one it sent, so a
    parent that needs the evidence rather than the conclusion reads on from there.

    A child that is closed reads the same way: closing gives the place back and keeps the work, so a parent
    that has finished with a child can hand its place back and still come back for what it said.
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


def _rows(mine: Mine, children: tuple[Child, ...]) -> list[str]:
    """One line per child, and the counts they are held against above them.

    The two calls that show children show them the same way on purpose: a number a model read in a listing
    is a number it will pass to another call, so the two answers have to agree about what a row looks like.
    """
    tally = mine.tally()
    held = f"{tally.open}/{tally.quota.quota} open, {tally.opened} opened"
    if not children:
        return [f"no subagents: this conversation has {held} and has made none"]
    lines = [f"Subagents: {held}", ""]
    for one in children:
        branch = one.branch or "no branch"
        why = f"  {one.why}" if one.why else ""
        you = "  (you)" if one.session == mine.session else ""
        lines.append(f"{one.number}  {one.state:<9}  {branch:<24}  {one.intention}{why}{you}")
    return lines


def _readout(child: Child, said: str) -> str:
    """One child's state, the task it was given, and what it last said: what a parent reads a child for."""
    lines = [f"Subagent {child.number} · {child.state}", f"Task: {child.intention}"]
    if child.why:
        lines.append(f"Why: {child.why}")
    lines.extend(("", said or "It has not said anything yet."))
    return "\n".join(lines)


async def tool_status(env: Env, args: StatusArgs) -> ToolResult:
    """Where one child stands, waiting up to ``wait`` for it to stop or to ask something.

    A parent that has just opened two children has one question — "is anything ready yet" — and this is the
    call that answers it without asking twice. What comes back is every child it named, whatever moved,
    because a parent coordinating two of them is reading the set and not the one that woke it.
    """
    nursery = env.nursery
    missing = [one for one in args.numbers if nursery.find(env.subagents.group, one) is None]
    if missing:
        named = ", ".join(str(one) for one in missing)
        return ToolResult.of(Failure.MISSING, f"no subagent {named} belongs to this conversation")
    mine = env.subagents
    wait = args.wait
    if mine.group != mine.session and wait:
        peers = tuple(c.number for c in mine.listing() if c.session != mine.session)
        selected = tuple(n for n in peers if not args.numbers or n in args.numbers)
        if selected:
            _ = await mine.watching(selected, wait=wait)
        wait = 0
    children = await mine.watching(args.numbers, wait=wait)
    return ToolResult.ok("\n".join(_rows(mine, children)))


async def tool_read(env: Env, args: ReadArgs) -> ToolResult:
    """What one child said last, and a document holding everything it was told and everything it said.

    Nothing is marked read and nothing is consumed: two calls about the same child answer the same thing
    until the child says something else, and the document of a conversation that has stopped growing is the
    same handle twice.
    """
    snapshot = await env.subagents.snapshot(args.number)
    if snapshot is None:
        return ToolResult.of(Failure.MISSING, f"no subagent {args.number} belongs to this conversation")
    child, messages = snapshot
    said = next((m.text for m in reversed(messages) if isinstance(m, Assistant) and m.text.strip()), "")
    report = _readout(child, said)
    if not messages:
        return ToolResult.ok(report)
    content = env.redaction.text(transcript(messages))
    if refusal := refuses(content):
        return ToolResult.of(Failure.LIMIT, refusal)
    kept = await env.documents.put(
        env.session, content, summary=f"subagent {args.number}'s conversation ({len(messages)} messages)"
    )
    body = Document(document_id=kept.id, summary=kept.summary, chars=kept.chars)
    return ToolResult.ok(report, body=body)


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
    mine = env.subagents
    return ToolResult.ok("\n".join(_rows(mine, mine.listing())))


class SendArgs(ToolArgs, kw_only=True):
    """Send a follow-up to an open child. Acceptance transfers delivery to the kernel.

    A busy child reads it at the next round boundary. A late message starts another turn.
    Failures arrive as notices in this conversation.
    """

    number: int
    prompt: str


async def tool_send(env: Env, args: SendArgs) -> ToolResult:
    if not args.prompt.strip():
        return ToolResult.of(Failure.ARGS, "a follow-up needs a prompt")
    try:
        env.subagents.send(args.number, args.prompt)
    except LookupError as error:
        return ToolResult.of(Failure.MISSING, str(error))
    except RuntimeError as error:
        return ToolResult.of(Failure.BUSY, str(error))
    return ToolResult.ok(f"message accepted for subagent {args.number}")


class NoticeArgs(ToolArgs, kw_only=True):
    """Say something to a member of the group without starting a turn of its own.

    The words arrive in that member's next request, so a chain of answers cannot wake itself:
    an answer is read when the one who asked is next asked, not before.
    """

    reply_to: str
    text: str


async def tool_notice(env: Env, args: NoticeArgs) -> ToolResult:
    if not args.text.strip():
        return ToolResult.of(Failure.ARGS, "a notice needs something to say")
    try:
        env.subagents.notice(args.reply_to, env.redaction.text(args.text))
    except LookupError as error:
        return ToolResult.of(Failure.MISSING, str(error))
    except RuntimeError as error:
        return ToolResult.of(Failure.BUSY, str(error))
    return ToolResult.ok(f"notice left for the sender of {args.reply_to}")


SUBAGENT_NOTICE = ToolSpec(
    name="subagent_notice",
    group=Group.SUBAGENT,
    args=NoticeArgs,
    run=tool_notice,
    uses=Res.SUBAGENT | Res.DOCUMENT,
    mutates=Mutation.SESSION,
)


SUBAGENT_SEND = ToolSpec(
    name="subagent_send",
    group=Group.SUBAGENT,
    args=SendArgs,
    run=tool_send,
    uses=Res.SUBAGENT,
    mutates=Mutation.SESSION,
    intention=Intention.REQUIRED,
)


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


SUBAGENT_STATUS = ToolSpec(
    name="subagent_status",
    group=Group.SUBAGENT,
    args=StatusArgs,
    run=tool_status,
    uses=Res.SUBAGENT,
    mutates=Mutation.NONE,
)


SUBAGENT_READ = ToolSpec(
    name="subagent_read",
    group=Group.SUBAGENT,
    args=ReadArgs,
    run=tool_read,
    uses=Res.SUBAGENT | Res.DOCUMENT,
    mutates=Mutation.NONE,
)


SUBAGENT_LIST = ToolSpec(
    name="subagent_list",
    group=Group.SUBAGENT,
    args=ListArgs,
    run=tool_list,
    uses=Res.SUBAGENT,
    mutates=Mutation.NONE,
)

SPECS: tuple[ToolSpec, ...] = (
    SUBAGENT_OPEN,
    SUBAGENT_SEND,
    SUBAGENT_NOTICE,
    SUBAGENT_READ,
    SUBAGENT_STATUS,
    SUBAGENT_CLOSE,
    SUBAGENT_LIST,
)
