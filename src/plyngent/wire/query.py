"""What a client asks the kernel to tell it, and what it is told back.

A command is an intent and a read is a question, and until now only the first could cross a connection:
every lane ran one way with nothing to correlate, because nothing ever expected an answer. A read needs
one, so it travels as a query with a number on it and comes back as a reply carrying the same number —
the shape :class:`~plyngent.wire.ask.AnyAsk` already has in the other direction, and for the same
reason: two parties, one connection, and no second way to say which answer belongs to which question.

**A reply is the same kind as the query.** A ``Grants`` is answered by a ``GrantTable`` and by nothing
else, because a table is what "which paths may this conversation reach" *is*. Nothing here is an
envelope with a status and a payload, for the reason the ask lane gives: a value that could be any of
four things makes every reader ask which one it has.

**A query is never a command.** Commands change the world and are answered by events on the event lane,
which is how a client learns what came of one. A query changes nothing and is answered on its own lane,
where the answer cannot be folded, dropped, or overtaken: a read whose answer went missing would be a
frontend waiting forever, and the event lane is allowed to do exactly that to what it carries.

``id`` is the connection's own number and is stamped by the link, never by a caller: a client that could
choose it could answer somebody else's question.

**One read asks a machine, and it says so.** Everything else here answers from what this process already
holds; :class:`Listed` asks the route's endpoint which ids it has, because that is the endpoint's own fact
and no file may claim it. It travels with its own deadline (``LISTED_TIMEOUT``), so a read that never
comes back is a read that ends, and the two ends of one connection stay in step about when that is.
"""

from __future__ import annotations

from enum import StrEnum

from msgspec import Struct

from plyngent.wire.event import Entry, PersistProblem  # noqa: TC001 — a `Struct` field's annotation is resolved here


class Unanswered(Exception):  # noqa: N818 — a read nobody answered is a state
    """A read whose connection ended before the kernel answered it.

    Raised where a client is waiting for a reply, and never carried across a lane: what travels is the
    question and its number, and this is what this end says when the reply lane ends first. There is one
    message because there is one meaning — no answer is coming — and a caller that needs to know why
    looks at whether its connection is still there.
    """

    def __init__(self) -> None:
        super().__init__("this connection ended before the kernel answered")


class Query(Struct, frozen=True, kw_only=True, tag_field="query"):
    """One question a client asks. The number it carries is the link's, and it comes back on the reply.

    ``workspace`` names the tree the question is about, the same word a command uses and with the same
    meaning: empty is the tree this connection declared. A read about a tree this kernel does not serve
    answers with the empty value of its own kind — a read has no lane to refuse on, and "there is nothing
    there" is the truth about a tree nobody opened.
    """

    id: int = 0
    workspace: str = ""


class Grants(Query, tag="grants", frozen=True, kw_only=True):
    """Which paths outside its workspace this conversation may reach, and how far on each.

    The read half of the one question a person answers about a path: what was allowed lives in the
    session's settings, and until this asked for it nothing showed it, so a "yes" was a fact a person
    had to remember.
    """

    session: str = ""


class Servers(Query, tag="servers", frozen=True, kw_only=True):
    """What each group this program can ask is doing, and what a server was handed.

    A read about the process rather than a tree, for the reason :class:`Plugins` is one: a group is brought
    up once and serves every conversation in it. The session travels because "is it up" is a question about
    this program, and a client with two conversations open should not be told two different things.
    """

    session: str = ""


class Models(Query, tag="models", frozen=True, kw_only=True):
    """Which models the route answering this conversation offers, and which of them it asks for.

    A read: the ids come from the route's table, which is the file's,
    so a client that printed what it remembered would be right about the choice and guessing about the
    table. The answer is the whole table; whether to draw a line or a list of it is the
    client's business, which is why nothing here says which.
    """

    session: str = ""
    context: bool = False


class Routes(Query, tag="routes", frozen=True, kw_only=True):
    """Which endpoints this program was started with, and which one this conversation asks.

    A read, because the names are the process's: they were settled when it started, and the one that
    answers a conversation is a setting the kernel folds. A client that printed the names it was greeted
    with would be reading a snapshot taken before it opened anything, and the greeting no longer carries
    them — the tree that answers is admitted after the greeting is sent.

    ``session`` empty is "no conversation in particular": the table still answers, with no ``current``.
    """

    session: str = ""


class Listed(Query, tag="listed", frozen=True, kw_only=True):
    """Which model ids this conversation's endpoint says it has, in the order it said them.

    **The one read that asks a machine.** Everything else here is answered from what this process holds,
    and a build that could answer this one would be keeping a list of every vendor's models — the thing
    that goes stale. So this one leaves the process, takes ``LISTED_TIMEOUT`` with it, and answers with
    the reason it could not when the endpoint did not.

    Nothing is written: a write-back is ``PersistModels``, because a read that changed a file would be a
    question with a side effect.
    """

    session: str = ""


class Versions(Query, tag="versions", frozen=True, kw_only=True):
    """Inspect workspace versions or preview a rollback."""

    session: str
    cursor: str | None = None
    action: str = "log"
    version: str = ""
    older: str = ""
    path: str = ""
    limit: int = 20


class Trajectory(Query, tag="trajectory", frozen=True, kw_only=True):
    """Every row of one conversation, in the order it was written.

    A projection answers what a model is given — one chain, and only the records a model reads. This
    answers the other question: what happened here, in what order, and what continues what. Each row
    carries its parent, so the branches are in the answer and a client does not have to ask for them
    one at a time, and the row nothing continues is where a turn may grow.

    It is about a conversation, which is why it is the first read with a
    list in it: nothing here is a running total the kernel could have said in a flag.
    """

    session: str = ""


class Turns(Query, tag="turns", frozen=True, kw_only=True):
    """Which turns of one conversation are still running, right now.

    A read: a turn is started by a command and ends
    by an event, so a client that wants to know whether the work it asked for is over has two facts to
    compare and no way to be sure it has seen both. The kernel has one answer to that — the turns it is
    running — and it is a snapshot: an empty answer means this conversation is idle,
    and a client that wants to be told when that changes asks again after the next event.

    Empty is an answer, the same way an empty forest is: a conversation nothing is
    running in is the ordinary case, and it is the answer the lane this serves is waiting for.
    """

    session: str = ""


class Skills(Query, tag="skills", frozen=True, kw_only=True):
    """Which skills this host can see, and what is wrong with the ones that are not clean.

    A read, because it is about the *program's* environment: the directories were chosen when this
    kernel started, and a person asking "what does
    this thing know how to do" is asking about the machine in front of them.

    Nothing is session-shaped here, which is why the query carries no name: skills are found once at
    install, and every conversation sees the same table (``skill_list`` says the same thing to a model).
    """


class Plugins(Query, tag="plugins", frozen=True, kw_only=True):
    """What this program was started with, as the plugins it was told about.

    The one read that is **not about a tree**: a plugin is a component of the process, so two
    connections to one kernel are told the same thing, and a frontend that has opened no tree at all can
    ask it. That is why it is answered by the connection— a tree nobody
    opened would otherwise answer "no plugins", which would be a lie about the program.
    """


class Reply(Struct, frozen=True, kw_only=True, tag_field="reply"):
    """What the kernel answers one query with: the same number, back on the lane a client is waiting on."""

    id: int = 0


class PluginState(StrEnum):
    """What became of one plugin's groups, in the three answers there are.

    ``ABSENT`` is a plugin this program was declared with and nothing of which has been asked for: its
    tools do not exist yet, because that is what a provider is. ``RECOVERING`` is one that is being
    brought up now — asked for. ``UP`` is one whose tools are in the table.
    """

    ABSENT = "absent"
    RECOVERING = "recovering"
    UP = "up"


class PluginRow(Struct, frozen=True, kw_only=True):
    """One plugin this program was given: what it is called, where it came from, and what it brought.

    ``brought`` is the key its tool set was declared under, in the assembly's own spelling — the one
    answer to "which component is this plugin", and the name a person would use to find it again.
    ``groups`` are the tool groups its providers give, de-duplicated, because two providers of one plugin
    may bring one group's worth of tools each (:meth:`plyngent.kernel.providing.Tools.available`).
    """

    name: str = ""
    origin: str = ""
    brought: str = ""
    state: PluginState = PluginState.ABSENT
    groups: tuple[str, ...] = ()


class PluginTable(Reply, tag="plugin-table", frozen=True, kw_only=True):
    """The answer to :class:`Plugins`: one row per plugin, in the order they were declared.

    Empty is an answer: a program started with no plugin is the ordinary program, and
    saying "none" is how a person learns that nothing was added to it.
    """

    plugins: tuple[PluginRow, ...] = ()


class Reached(Struct, frozen=True, kw_only=True):
    """One path a conversation may reach, as the two words a person needs: which, and how far."""

    path: str = ""
    """Written the way the path tools write a path: relative to the workspace where that is shorter."""
    mode: str = ""
    """The access mode's own word — the same one the grant was asked with."""


class GrantTable(Reply, tag="grant-table", frozen=True, kw_only=True):
    """The answer to :class:`Grants`: every path this conversation holds, in the order they are kept.

    Empty is an answer: a conversation that has been allowed nothing outside its
    workspace is the ordinary case, and saying "nothing" is how a person learns there is nothing to
    take back.
    """

    reached: tuple[Reached, ...] = ()
    decisions: tuple[tuple[str, str, str, str, str, str], ...] = ()
    """One row per decision: its token, whether it allows or denies, the scope, what the call does, the
    kind of thing it is about, and the thing itself — a path, or the program key a hit is kept by."""


class ServerRow(Struct, frozen=True, kw_only=True):
    """One group, as a person reads it: what it is, what it is doing, and what it was given.

    ``given`` is the *names* of the variables the program was handed and never their values: which
    variables a server can see is what a person can change, and what is in them is a secret.
    """

    name: str = ""
    state: str = ""
    tools: int = 0
    given: tuple[str, ...] = ()
    said: str = ""
    """What the program said for itself when it did not come up: its exit code and the end of its error text."""


class ServerTable(Reply, tag="server-table", frozen=True, kw_only=True):
    """The answer to :class:`Servers`: one row per provider, in the order the plugins declared them.

    Empty is an answer: a program started with no plugin has nothing to bring up, and saying "nothing" is
    how a person learns that the file installed no server.
    """

    servers: tuple[ServerRow, ...] = ()


class VersionPage(Reply, tag="version-page", frozen=True, kw_only=True):
    text: str = "Workspace history unavailable"


class Forest(Reply, tag="forest", frozen=True, kw_only=True):
    """The answer to :class:`Trajectory`: one conversation's rows, parents and all.

    Empty is an answer: a conversation nothing has been written in yet holds no rows,
    and so does one this kernel is not serving — which is how a person learns there is nothing to walk.

    ``unfinished`` names the turns that have rows here and no row saying they ended. It is a value and not
    a verdict: a turn that is still running has no end row either, and only the kernel's own answer at this
    moment (``LiveTurns``) tells the two apart — so the reading of it belongs to whoever can see both.
    """

    entries: tuple[Entry, ...] = ()
    unfinished: tuple[int, ...] = ()


class LiveTurn(Struct, frozen=True, kw_only=True):
    """One turn that is running: which one, what kind, and the entry it is writing after.

    ``kind`` is text, for the reason every closed set kept in a row is: an answer
    written by today's build stays readable when the set grows a member. ``begin_after`` is the entry
    the turn continues, so a client that asks while a turn is live can say where it will go next.
    ``elapsed_ms`` is how long the kernel has been running it, measured when the answer is made; a
    kernel that does not know says nothing instead of zero.
    """

    turn: int = 0
    kind: str = ""
    begin_after: str | None = None
    elapsed_ms: int | None = None


class LiveTurns(Reply, tag="live-turns", frozen=True, kw_only=True):
    """The answer to :class:`Turns`: the turns running in this conversation, oldest first.

    No count and no flag beside the list, because the list is the answer: "nothing is running" is the
    empty tuple, which a client reads the same way it reads a grant table with no rows.
    """

    turns: tuple[LiveTurn, ...] = ()


class SkillRow(Struct, frozen=True, kw_only=True):
    """One skill a person can see: its name, which root answered, where it lives, and what it says.

    ``root`` is the label the discovery uses (``plyngent-user``, ``claude-project``), because two copies
    of one name are two different directories and a listing that did not say which would be ambiguous.
    ``issues`` is what could not be read as it was written — a declared name that is not one, a missing
    description, a block that did not parse — carried as data, so the reader says it.
    """

    name: str = ""
    root: str = ""
    path: str = ""
    description: str = ""
    issues: tuple[str, ...] = ()


class ShadowedSkill(Struct, frozen=True, kw_only=True):
    """A name more than one root holds: the copy that wins, and the ones it wins over."""

    name: str = ""
    winner: str = ""
    copied: tuple[str, ...] = ()


class MissingRoot(Struct, frozen=True, kw_only=True):
    """A root with no directory: where it would have been, and which one it was."""

    path: str = ""
    label: str = ""


class SkillTable(Reply, tag="skill-table", frozen=True, kw_only=True):
    """The answer to :class:`Skills`: the rows, the shadows, and the roots nothing was found under.

    Empty is an answer— a host with no skills has none, and saying so is how a person
    learns there is nothing to read — and all three lists are in the one value because they are one
    question: what is here, what is here twice, and where there was nothing to look in.
    """

    skills: tuple[SkillRow, ...] = ()
    shadowed: tuple[ShadowedSkill, ...] = ()
    absent: tuple[MissingRoot, ...] = ()


class RouteRow(Struct, frozen=True, kw_only=True):
    """One endpoint this program may post to: the name a conversation asks by, and the two facts a client
    needs to tell two of them apart.

    ``dialect`` is the word the request is written in, and ``provider`` is who the endpoint says it is —
    empty for a compatible gateway that has no implementation of its own. Neither is a model id: which ids
    answer there is the endpoint's answer (:class:`Listed`).
    """

    name: str = ""
    dialect: str = ""
    provider: str = ""


class RouteTable(Reply, tag="route-table", frozen=True, kw_only=True):
    """The answer to :class:`Routes`: every endpoint there is, and the one this conversation asks.

    ``current`` empty is a conversation that has chosen none — the ordinary state of one just opened,
    since the kernel keeps no default of its own. The rows are in the order the file declared them, which
    is the order a person wrote down.
    """

    current: str = ""
    routes: tuple[RouteRow, ...] = ()


class Listing(Reply, tag="listing", frozen=True, kw_only=True):
    """The answer to :class:`Listed`: the route that was asked, its ids, and why there are none.

    ``ids`` are ids and nothing else: an endpoint states no room, no window and no picture, so a listing
    that carried caps would be this build making them up. ``problem`` is the reason the endpoint gave
    instead, from the same closed set a write-back uses — both are "the endpoint did not answer the
    question", and one table of reasons is enough.
    """

    route: str = ""
    ids: tuple[str, ...] = ()
    problem: PersistProblem | None = None


class ModelRow(Struct, frozen=True, kw_only=True):
    """One model a route offers: the id a conversation name it by, and the room an answer gets.

    ``max_output`` of zero is a route that asked for no limit, which is not an answer with no room: the
    request carries no room at all and the endpoint's own is what an answer gets.
    """

    name: str = ""
    max_output: int = 0
    context_window: int = 0


class ModelBudget(Struct, frozen=True, kw_only=True):
    dialect: str
    provider: str
    model: str
    status: str
    limits: tuple[tuple[str, int, str], ...]
    output: int
    conversation: int | None
    summary: int | None


class ModelTable(Reply, tag="model-table", frozen=True, kw_only=True):
    """The answer to :class:`Models`: the route, the id this conversation asks for, and every id it offers.

    ``route`` empty is "no route answers this conversation"; ``current`` empty is one that has not chosen,
    which the kernel never fills in on its own. ``current`` is the setting, so a
    conversation pointed at an id the file no longer lists still says which one it is asking for.
    """

    route: str = ""
    current: str = ""
    models: tuple[ModelRow, ...] = ()
    budget: ModelBudget | None = None


type TreeQuery = Versions | Grants | Models | Routes | Listed | Trajectory | Skills | Turns
"""The reads that are about one tree, and therefore answered by that tree's serving.
The alias exists so that "this read is not about a tree" is a fact the type checker holds: a match over
:data:`TreeQuery` is exhaustive over these five, and :class:`~plyngent.kernel.serving.Serving` takes
this and not :data:`AnyQuery`.
"""
type AnyQuery = TreeQuery | Plugins | Servers
type AnyReply = (
    VersionPage
    | GrantTable
    | ModelTable
    | RouteTable
    | Listing
    | Forest
    | SkillTable
    | LiveTurns
    | PluginTable
    | ServerTable
)
