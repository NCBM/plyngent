"""A named endpoint, the dialects it can speak, and the one model that posts to it.

This is the only file in the kernel that opens a socket to a model, and it is deliberately narrow: a
:class:`Route` says *where* and *as whom*, a :class:`~plyngent.kernel.lm.codec.Codec` says *in what
words*, and :class:`Posted` puts the two together — once per attempt, with the retry the failure's kind
implies and the timeout the route was given.

**A route is a name.** ``name`` is what a session's setting holds and what ``SetRoute``
takes; ``dialect`` is a word in the table of dialects; nothing here compares either to a company. That is
the whole reason the table is a value the composition root hands in, which this file could never have built
for itself: which endpoints exist is a fact about how the program was started.

**Retry belongs here.** ``main`` retried on the CLI's side, which meant a second
consumer would have had to write it again and a cancelled turn had to unwind a sleep somebody else owned.
Here the delays are a route's, one attempt is one request, and the decision "try again" is
:data:`plyngent.kernel.toolresult.OUTCOMES`'s answer for the kind of trouble — the same table a tool's
retry comes from. A sleep inside a turn is cancellable for free, because the whole call is what the turn's
scope races.

**A response that is not an answer is a failure.** A status at or above 400 is
:func:`plyngent.kernel.lm.codec.refused`; a body the dialect cannot read is the codec's ``PROTOCOL``. Both
arrive as :class:`~plyngent.kernel.model.ModelFailed`, which is what lets a turn say why it could not run,
with no exception raised into a task nobody awaits.
"""

from __future__ import annotations

import asyncio
from enum import StrEnum
from fnmatch import fnmatchcase
from time import monotonic
from typing import TYPE_CHECKING, cast, override
from urllib.parse import urlencode

import msgspec
import niquests
from msgspec import Struct
from msgspec.structs import replace

from plyngent.kernel.diagnostics import Attempt, Debug
from plyngent.kernel.failure import Failure, Retry
from plyngent.kernel.lm.caps import NO_LIMIT, Caps, PromptUpdate, ToolCalls, ToolUpdate
from plyngent.kernel.lm.codec import FAILURE_STATUS, as_dict, as_list, as_text, decoded, of_status, refused
from plyngent.kernel.lm.directory import Directory, Lookup
from plyngent.kernel.lm.thinking import said
from plyngent.kernel.model import Delta, Model, ModelFailed
from plyngent.kernel.toolresult import OUTCOMES

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable
    from typing import Any

    from plyngent.kernel.lm.codec import Codec
    from plyngent.kernel.lm.thinking import ThinkingSpec
    from plyngent.kernel.model import Reply, Request

DEFAULT_TIMEOUT = 600.0
"""How long one attempt may take when a route does not say. Long on purpose: a model answering a large
request legitimately takes minutes, and cutting it off at the length of a web page would break the
requests that matter most. What bounds a caller's patience is the turn's own cancellation.
"""

MODELS_PATH = "/models"
"""Where an endpoint says which ids it has, under a route's base. One path for every compatible gateway,
and the one thing about a listing that is not the dialect's: the dialects disagree about how a
conversation is written, and none of them disagrees about this.
"""

LISTED_TIMEOUT = 5.0
"""How long a *read* waits for an endpoint to say which ids it has. A listing is the one read that asks a
machine, so it needs a bound of its own: a client asked for the ids and is waiting on the answer, and
the route's own ``timeout`` (ten minutes, for a model thinking) is a turn's patience and not a read's.
"""

MAX_PAGES = 64
"""How many pages one listing may ask for before this build says it cannot finish reading it.

A catalogue is a few dozen ids and a page is twenty of them, so no endpoint has sixty-four pages: reaching
the ceiling means the endpoint kept saying there was more, which is a document this build will not present
as a whole catalogue.
"""


class PrefixCache(StrEnum):
    """How this endpoint is told to reuse the front of a prompt, in the three mechanisms there are.

    The distinction is not cosmetic: it decides *which field a request carries*, and an endpoint handed a
    mechanism it does not implement either ignores it (a miss nobody accounts for) or refuses the request.
    Each one fails for a reason of its own. It lives on the route, because the same model behind a second
    gateway caches differently, and what a request carries is a fact about the endpoint it is sent to.
    """

    NONE = "none"
    """Nothing is said: the gateway's own implicit behaviour, or none at all."""
    IMPLICIT = "implicit"
    """A short stable key names the prefix (``prompt_cache_key``); the provider hashes what follows."""
    BREAKPOINT = "breakpoint"
    """A marker inside the request says "everything before this never moves" (``cache_control``)."""


class RouteWeb(Struct, frozen=True, kw_only=True):
    """``[route.web]``: what this endpoint's web half may do, and the two numbers it speaks for.

    ``share`` is the one word a channel says about being spent by somebody else: a search answering for a
    conversation that is *not* this route's may charge a shared account, and never an unshared one. The
    conversation being answered on is not a matter of sharing — it pays for its own searches — which is
    why a route that shares nothing still works from a session that is speaking on it.

    ``count`` and ``timeout`` are this account's own numbers, overriding the program's: one key may have
    a smaller quota, and a slow endpoint may deserve longer than the default.
    """

    share: bool = False
    count: int | None = None
    timeout: float | None = None


class Listed(Struct, frozen=True, kw_only=True):
    """One model an endpoint's listing named, and what the same answer said about it.

    Two facts from one document, and only one of them is the endpoint's to state about a *model* rather
    than about its own behaviour: an id exists, and whether its tool block may change mid-conversation.
    Room, window and pictures are not here because a listing does not state them anywhere this build
    reads, and a row that carried them would be this build guessing with somebody else's authority.
    """

    name: str
    tool_update: ToolUpdate = ToolUpdate.UNKNOWN
    prompt_update: PromptUpdate = PromptUpdate.UNKNOWN


class CapsOverride(Struct, frozen=True, kw_only=True):
    """The cap fields a model rule or exact model row states, with unset fields left alone."""

    pictures: bool | None = None
    tools: ToolCalls | None = None
    thinking: ThinkingSpec | None = None
    max_output: int | None = None
    context_window: int | None = None
    max_input: int | None = None
    output_capacity: int | None = None
    context_limit: int | None = None
    stream: bool | None = None
    tool_update: ToolUpdate | None = None
    prompt_update: PromptUpdate | None = None

    def applied(self, caps: Caps) -> Caps:
        """*caps* with exactly the fields this override states replaced."""
        fields = {
            "pictures": self.pictures,
            "tools": self.tools,
            "thinking": self.thinking,
            "max_output": self.max_output,
            "context_window": self.context_window,
            "max_input": self.max_input,
            "output_capacity": self.output_capacity,
            "context_limit": self.context_limit,
            "stream": self.stream,
            "tool_update": self.tool_update,
            "prompt_update": self.prompt_update,
        }
        return replace(caps, **{name: value for name, value in fields.items() if value is not None})


class ModelRule(Struct, frozen=True, kw_only=True):
    """One ordered model rule: glob patterns, cap overrides, and optional protocol/cache overrides."""

    match: tuple[str, ...]
    """Model-id globs; any pattern matching applies this rule once."""
    lookup: Lookup = Lookup()
    caps: CapsOverride = CapsOverride()
    dialect: str = ""
    """The protocol override this rule applies, when it names one."""
    prefix_cache: PrefixCache | None = None
    """The cache override this rule applies; ``None`` leaves the current value alone."""

    def applies(self, model: str) -> bool:
        """Whether any pattern in :attr:`match` matches *model*, case-sensitively."""
        return any(fnmatchcase(model, pattern) for pattern in self.match)


class ModelEntry(Struct, frozen=True, kw_only=True):
    """One model an endpoint answers for: the id a conversation names it by, and what that model can do.

    A tuple on the route, because a file's order is something a person wrote down (the
    order the list should be read in) and a mapping keeps no order worth promising. Several models behind
    one gateway is the ordinary case, and what one of them can do is nobody else's fact.
    """

    name: str
    caps: Caps
    dialect: str = ""
    """The protocol this model speaks, when it differs from the route's default."""
    prefix_cache: PrefixCache | None = None
    """This model's cache policy, when it differs from the route's; ``None`` inherits."""
    lookup: Lookup = Lookup()
    overrides: CapsOverride | None = None
    """Cap fields this model states explicitly; ``None`` means :attr:`caps` is the whole row and rules
    leave it alone."""


class BudgetTrace(Struct):
    provider: str = ""
    model: str = ""
    status: str = "unavailable"
    requested: int = 0
    sources: dict[str, str] = msgspec.field(default_factory=dict)

    def record(self, source: str, fields: CapsOverride | None) -> None:
        for key in ("context_window", "context_limit", "max_input", "output_capacity", "max_output"):
            if fields is None or getattr(fields, key) is not None:
                self.sources[key] = source


class Route(Struct, frozen=True, kw_only=True):
    """One endpoint, the models it answers for, and what each of them can do.

    ``secret`` is the credential, and it is a value here; nothing is read from the environment:
    what a program is allowed to talk to is a fact about how it was started, and a route that went
    looking would be a second place that decides. The *name* of the variable it came from never reaches
    this field — configuration resolves it, and a route holds only what it will send.
    ``attempts`` is the delays between tries — empty is "one try", and the tuple is what a story sets to
    a hundredth of a second so a story about a retry costs no clock.

    There is no model of the route's own: a route is where a request goes, and *which* model it asks for
    there is the conversation's setting. What the route holds per model is the caps — the room an
    answer gets, what can be said to it, whether it reads pictures — because those are the model's facts
    and two models behind one gateway share none of them.
    """

    name: str = ""
    dialect: str = ""
    """Which row of :data:`plyngent.kernel.lm.DIALECTS` writes and reads this endpoint's JSON."""
    base: str = ""
    """Where the endpoint lives, without the path: ``https://host/v1`` and the dialect adds its own."""
    wires: tuple[tuple[str, str], ...] = ()
    """Addresses a provider gave particular protocols, where one of its wires sits apart from :attr:`base`.
    A protocol this table does not name answers at :attr:`base`."""
    secret: str = ""
    models: tuple[ModelEntry, ...] = ()
    """The models this endpoint offers, in the order the file listed them, each with what that one can do.
    A description and not an admission list: an id this tuple does not name is still asked, with
    :attr:`unlisted`. Empty is the ordinary new profile — an endpoint somebody is trying out — and it is
    what ``--persist`` turns into a table by asking the endpoint which ids it has.
    """
    model_rules: tuple[ModelRule, ...] = ()
    """Ordered model rules; every matching rule applies in declaration order, then the exact model row."""
    directory: Directory | None = None
    local_limits: CapsOverride = CapsOverride()
    lookup: Lookup = Lookup()
    unlisted: Caps = Caps()
    """What a model this route does not describe is asked with: the file's ``[[route]]`` row, and ``[agent]``
    behind it, which is also what every field a described model leaves out falls back to. One value for
    the whole class of undescribed ids, because they are one fact — nothing is known about this one —
    and a number invented here would be a claim about a model nobody described.
    """
    prefix_cache: PrefixCache = PrefixCache.NONE
    """How this endpoint is told to reuse the front of a prompt. The route's: what a
    request carries is a fact about the endpoint it is sent to.
    """
    auth: tuple[str, str] = ("Authorization", "Bearer {secret}")
    """The header the credential travels in, spelled per route because it is the one thing no compatible
    gateway agrees about: a bearer token, an ``x-api-key``, a vendor's own.
    """
    attempts: tuple[float, ...] = ()
    timeout: float = DEFAULT_TIMEOUT
    headers: tuple[tuple[str, str], ...] = ()
    session_headers: tuple[str, ...] = ()
    """Header names that carry this conversation's stable identity; omitted on route-level model listings."""
    provider: str = ""
    """Which web implementation this endpoint belongs to, by the name it calls itself — ``deepseek``, and
    nothing for a plain compatible endpoint. It is not a second dialect: it says *who* the endpoint is,
    and the implementation is what turns these routes into one web engine.
    """
    web: RouteWeb | None = None
    """This endpoint's half of the web tools, when it has one: whether other conversations may spend it,
    and the two numbers it overrides. Absent is "nothing is shared".
    """

    def codec(self) -> Codec | None:
        """The dialect this route says it speaks, or ``None`` when this build does not speak it.

        The table is read here, inside the call, because the table's module imports *this*
        one to file the route type: looked up per call, the two modules cannot get into an argument about
        which of them is imported first.
        """
        from plyngent.kernel.lm import codec_named

        return codec_named(self.dialect)

    def at(self, dialect: str) -> str:
        """Where this endpoint answers a request in *dialect*: that wire's address, or :attr:`base`."""
        for wire, address in self.wires:
            if wire == dialect:
                return address
        return self.base

    def _key(self, model: str) -> Lookup:
        key = Lookup(provider=self.provider, model=model).overlay(self.lookup)
        for rule in self.model_rules:
            if rule.applies(model):
                key = key.overlay(rule.lookup)
        for entry in self.models:
            if entry.name == model:
                key = key.overlay(entry.lookup)
                break
        return key

    def _defaults(self, model: str, trace: BudgetTrace | None) -> Caps:
        if not self.directory and trace is None:
            return self.unlisted
        key = self._key(model)
        source = self.directory.get(key.provider) if self.directory else None
        row = source.models.get(key.model) if source and key.enabled is not False else None
        if trace is not None:
            trace.provider, trace.model = key.provider, key.model
            trace.status = "disabled" if key.enabled is False else "unavailable" if not self.directory else "unmatched"
            if row:
                trace.status = "matched"
                for field, value in (
                    ("context_window", row.limit.context),
                    ("max_input", row.limit.input),
                    ("output_capacity", row.limit.output),
                ):
                    if value > 0:
                        trace.sources[field] = "models.dev"
            trace.record("agent", self.local_limits)
        if row is None:
            return self.unlisted
        supplied = replace(
            self.unlisted,
            context_window=max(0, row.limit.context),
            max_input=max(0, row.limit.input),
            output_capacity=max(0, row.limit.output),
        )
        return self.local_limits.applied(supplied)

    def _rules(self, model: str, trace: BudgetTrace | None) -> tuple[Caps, str, PrefixCache]:
        caps = self._defaults(model, trace)
        dialect = self.dialect
        cache = self.prefix_cache
        for number, rule in enumerate(self.model_rules, 1):
            if rule.applies(model):
                caps = rule.caps.applied(caps)
                if trace is not None:
                    trace.record(f"rule {number}", rule.caps)
                if rule.dialect:
                    dialect = rule.dialect
                if rule.prefix_cache is not None:
                    cache = rule.prefix_cache
        return caps, dialect, cache

    def asking(self, model: str, *, trace: BudgetTrace | None = None) -> Asking | None:
        """This endpoint asked for *model*, as the three values one request is built from.

        ``None`` only when the conversation never chose an id: choosing one is the client's business,
        and an empty name is a conversation nobody has pointed at anything yet.

        A model table is a *description*, not an admission list. An id it names is asked with that row's
        caps; an id it does not name — including every id of a route whose table is empty — is asked with
        :attr:`unlisted`, which is the route's own row with the file's ``[agent]`` table behind it. A file
        written to try an endpoint out is the ordinary new profile, and one that would have to list its
        models before it could ask anything is a file that cannot be typed from memory.
        """
        if not model:
            return None
        caps, dialect, cache = self._rules(model, trace)
        found = next((one for one in self.models if one.name == model), None)
        if found is not None:
            if trace is not None:
                trace.record("model", found.overrides)
            caps = found.caps if found.overrides is None else found.overrides.applied(caps)
            if found.dialect:
                dialect = found.dialect
            if found.prefix_cache is not None:
                cache = found.prefix_cache
        if trace is not None:
            trace.requested = caps.max_output
        if 0 < caps.output_capacity < caps.max_output:
            caps = replace(caps, max_output=caps.output_capacity)
        return Asking(route=self, model=model, caps=caps, dialect=dialect, prefix_cache=cache, base=self.at(dialect))

    def wired(self, *, session_key: str = "") -> dict[str, str]:
        """Every header one request carries: configured headers, the session identity, and credentials.

        A route-level listing carries no conversation identity, so an empty *session_key* omits the
        configured session headers.
        """
        sent = dict(self.headers)
        if session_key:
            for name in self.session_headers:
                sent[name] = session_key
        sent["Content-Type"] = "application/json"
        name, value = self.auth
        if self.secret:
            sent[name] = value.replace("{secret}", self.secret)
        return sent

    def described(self, offered: tuple[Listed, ...]) -> tuple[ModelEntry, ...]:
        """This route's table for a listing that named *offered*, in the order the endpoint gave them.

        Three facts, and each of them is somebody's: *which* ids exist is the endpoint's, the order is the
        order it listed them in, and what room an id gets is this file's — so an id that is already
        described keeps the caps somebody chose for it, and an id that is new is named with nothing stated,
        which is the row :attr:`unlisted` already describes.

        The one thing that is neither a choice nor an id is what the answer said about an id's tool block:
        **that is the endpoint's fact, so it is written down even for an id the file already describes**,
        and it is the only field a listing may move. Everything else the file chose stays.

        The file's own rows are **replaced**, not added to: a write-back is "the endpoint says these are
        the ones it has", and keeping an id the endpoint no longer lists would build a table that says a
        retired model is offered. A person who wants one kept writes it down again.
        """
        known = {one.name: one for one in self.models}
        described: list[ModelEntry] = []
        for one in offered:
            old = known.get(one.name)
            if old is None:
                # A fresh id states nothing of its own: the listing's facts are the only override there is,
                # and every field it left alone still comes from the route's rules.
                caps = _told(one, self.unlisted)
                overrides: CapsOverride | None = _told_override(one, CapsOverride())
            elif old.overrides is None:
                # A row that is its whole description stays one, with the listing's facts folded in.
                caps = _told(one, old.caps)
                overrides = None
            else:
                caps = _told(one, old.caps)
                overrides = _told_override(one, old.overrides)
            described.append(
                ModelEntry(
                    name=one.name,
                    lookup=Lookup() if old is None else old.lookup,
                    caps=caps,
                    dialect="" if old is None else old.dialect,
                    prefix_cache=None if old is None else old.prefix_cache,
                    overrides=overrides,
                )
            )
        return tuple(described)

    async def listed(self, *, timeout: float | None = None) -> tuple[Listed, ...]:  # noqa: ASYNC109 — a read's deadline
        """The models this endpoint says it has, in the order it said them, with what it said about each.

        It is the one question a route asks that is not a conversation: an id is the endpoint's own fact,
        and a file that had to name them before it could ask anything is a file nobody can type from
        memory. What comes back is ids and the one capability a listing states — a listing states no
        room, no window and no picture — which is why the table it becomes is one row per id with
        :attr:`unlisted` behind it.

        ``timeout`` is how long this asking gets, and the caller owns it: a write-back is a person waiting
        for a file and a read is a client waiting for an answer, and the route's own ``timeout`` is the
        patience of a model thinking — a different question with a much larger number. It bounds the whole
        read, so an endpoint that answers in pages gets one deadline between all of them.

        The shape is OpenAI's, and it is the one every compatible gateway answers: ``{"data": [{"id": …}]}``.
        A body that is not that is a ``PROTOCOL`` failure, because "this
        endpoint has no models" and "this endpoint did not answer the question I asked" are different
        facts, and only one of them means a person should type an id themselves.

        **One page is one answer to that question, and a catalogue may take several.** ``has_more`` and
        ``last_id`` are the endpoint saying "ask about the ids after this one", so the cursor is followed
        until the answer says there is no more. A gateway with one page says nothing about either and is
        read in one request, exactly as before. What this build will not do is hand back a part of a
        catalogue as if it were the whole one: an endpoint that asks to be followed past
        :data:`MAX_PAGES`, and one that answers the cursor with a page it has already given, are both
        ``PROTOCOL``.
        """
        seconds = self.timeout if timeout is None else timeout
        deadline = monotonic() + seconds
        url = self.at(self.dialect).rstrip("/") + MODELS_PATH
        found: list[Listed] = []
        seen: set[str] = set()
        after: str | None = None
        async with niquests.AsyncSession() as session:
            for _ in range(MAX_PAGES):
                left = deadline - monotonic()
                if left <= 0:
                    raise _too_slow(url=url, seconds=seconds)
                cursor = after
                page, after = await self._read_page(session, url=url, after=cursor, seconds=left)
                fresh = [one for one in page if one.name not in seen]
                if cursor is not None and not fresh:
                    msg = f"{self.name} answered the page after {cursor!r} with ids it had already given"
                    raise ModelFailed(Failure.PROTOCOL, msg)
                found.extend(fresh)
                seen.update(one.name for one in fresh)
                if after is None:
                    return tuple(found)
        msg = f"{self.name} was still saying it had more after {MAX_PAGES} pages"
        raise ModelFailed(Failure.PROTOCOL, msg)

    async def _read_page(
        self,
        session: niquests.AsyncSession,
        *,
        url: str,
        after: str | None,
        seconds: float,
    ) -> tuple[tuple[Listed, ...], str | None]:
        """One page of the listing: the models it carried, and where the next page starts.

        ``after`` is the cursor the previous page ended on, and it is a query parameter,
        so every compatible gateway still reads the same one path. The rest is the one request a listing
        has always been, with the time the caller has left.
        """
        asked = url if after is None else f"{url}?{urlencode({'after_id': after})}"
        try:
            response = await session.request(
                "GET",
                asked,
                headers=self.wired(),
                timeout=seconds,
                allow_redirects=False,
            )
        except niquests.RequestException as exc:
            raise _trouble(exc, url=asked, seconds=seconds) from exc
        status = int(getattr(response, "status_code", 0) or 0)
        payload = await _content(response)
        if status >= FAILURE_STATUS:
            said = payload.decode("utf-8", "replace").strip()
            msg = f"{self.name} answered {status}" + (f": {said}" if said else "")
            raise ModelFailed(of_status(status), msg)
        return _page(payload, where=self.name)


class Routes:
    """The endpoints this program was started with, as one table a conversation names one of.

    A plain value, with no component around it, for the same reason a skill store is one: there is nothing to
    open and nothing to close, so there is no lifecycle a component would have answered. What a route
    table is is a fact about how the program was started, and it is handed to the host by the composition
    root exactly like the model's channel and the skills directory.

    **There is no default route.** Which endpoint answers a conversation that never chose is the client's
    decision — it is the half that knows who is sitting in front of it, and what was chosen last time —
    so a table here resolves exactly the name it was given and nothing in its place. A conversation with
    no route is a conversation nothing has been asked of yet, which is the truth until somebody speaks.

    **A write-back moves the table.** ``PersistModels`` writes the ids an endpoint reported into the file,
    and :meth:`with_models` is the same fact as a value: a host takes the result as its own, so the next
    read and the next turn see what the file now says without waiting for a restart.
    """

    routes: tuple[Route, ...]

    def __init__(self, routes: Iterable[Route] = ()) -> None:
        self.routes = tuple(routes)

    def named(self, name: str) -> Route | None:
        """The route *name* files, or ``None``: strict, because a name somebody wrote down is a fact.

        ``SetRoute`` answers this one's ``None`` with a refusal, since a person asked for a route by name
        and the name has to mean something.
        """
        for route in self.routes:
            if route.name == name:
                return route
        return None

    def resolve(self, name: str) -> Route | None:
        """Which route answers a session whose setting is *name*: that one, and nothing else.

        An empty name is "this session never chose", and this is the one place that answer is honoured:
        nothing stands in for it, because the choice belongs to the client that spoke first. A name this
        build no longer has resolves to nothing for the same reason — a configuration file changed, and a
        turn is refused, and nothing is posted somewhere the person never named.
        """
        return self.named(name) if name else None

    def asking(self, name: str, model: str = "") -> Asking | None:
        """What a conversation pointed at *name* asks with *model*, or ``None`` when no route answers it.

        ``None``: refusing a turn is :meth:`resolve`'s caller's business,
        and it happens before a prompt is built, so a caller that has just resolved a route for a turn
        always has one of these to read.
        """
        found = self.resolve(name)
        return None if found is None else found.asking(model)

    def with_models(self, name: str, models: tuple[ModelEntry, ...]) -> Routes:
        """This table with one route's models replaced, as a new table a host may take as its own.

        What a write-back hands back: the file now says these ids, so the process's answer to "which ids
        does this route have" is the one it just wrote. Nothing is written twice — the table the write
        produced is the table the next read sees, and the endpoint is not asked again to find out what
        the file says. A name this table does not declare is answered with the table unchanged: the
        writer refuses that case before ever reaching here.
        """
        return Routes(replace(one, models=models) if one.name == name else one for one in self.routes)


class Asking(Struct, frozen=True, kw_only=True):
    """What one request is asked of: the endpoint, the model it names, and what that model can do.

    Three values that are always chosen together — the route and the model are two settings of one
    conversation, and the caps are one model's entry in that route's table. Reading them apart would let a
    request carry one route's numbers under another's id, which is the mistake this value makes
    impossible.
    """

    route: Route
    """The endpoint, as the route value a request is posted to."""
    model: str
    """The id the request asks for, which is what the file's model tables are keyed by."""
    caps: Caps
    """What that model can do, as the caps anything downstream obeys."""
    dialect: str
    """The protocol this model speaks, after the route's default and the model's override."""
    base: str
    """Where this model's request is posted: the route's address for that protocol after the overrides."""
    prefix_cache: PrefixCache
    """How requests for this model ask for prefix reuse, after the route's default and the model's override."""

    def codec(self) -> Codec | None:
        """The codec for this model's effective dialect, or ``None`` when this build does not speak it."""
        from plyngent.kernel.lm import codec_named

        return codec_named(self.dialect)


def trouble(codec: Codec, caps: Caps) -> str | None:
    """What *codec* cannot say about *caps*, as the words a person reads, or ``None`` when it can.

    A dialect and the caps come from different rows of a file — a rule may name the protocol and another the
    room — so what is checked is the pair after every matching row has had its say, never one row alone.
    That is why one function answers the question wherever it is asked: where a file is read, and where a
    request for an id no file describes is prepared.
    """
    if type(caps.thinking) not in codec.spells:
        return f"asks to think in a shape {codec.name!r} has no word for; it speaks {said(codec.spells)}"
    if not codec.optional_room and caps.max_output == NO_LIMIT:
        return (
            f"asks for no limit on an answer, and {codec.name!r} has no way to say one; "
            f"state how much room an answer gets"
        )
    return None


class Posted(Model):
    """One route, one request, and as many tries as the kind of trouble allows."""

    _routes: Routes

    _debug: Debug | None

    def __init__(self, routes: Routes, *, debug: Debug | None = None) -> None:
        self._routes = routes
        self._debug = debug

    @override
    async def respond(self, request: Request) -> Reply:
        """Ask the route this request names, once per attempt, and answer what it said.

        The route is resolved from the *request*: a session's route is a setting,
        and a setting that changed mid-turn takes effect at the next request — which is the boundary this
        method is called at.
        """
        route, codec, body, ask = self._prepared(request, streaming=False)
        return await self._tried(route, codec, body, request, ask.dialect, ask.base)

    @override
    def stream(self, request: Request) -> AsyncIterator[Delta | Reply]:
        """The same request, read as it arrives — and asked without a stream when the dialect cannot.

        Two gates, like a picture's: the *route's* ``stream`` says what the endpoint will do and the
        *dialect's* ``sse`` says whether this build can read it. A route that claims one over a dialect
        that cannot is answered as an ordinary request, and the body is not read as if it were frames —
        the caps handed to ``encode`` are what makes that one decision, so nothing downstream has to
        check twice.
        """
        return self._streamed(request)

    def _prepared(self, request: Request, *, streaming: bool = True) -> tuple[Route, Codec, bytes, Asking]:
        """The route that answers, the words it speaks, and the body to send — or why there is none.

        ``streaming`` is which of the two ways this request is being made. :meth:`stream` reads the answer
        as it arrives and asks the body for one; :meth:`respond` waits for the whole of it and must not
        ask, because an endpoint that is told to stream answers in frames and a reader expecting one
        document would be reading bytes that are not one. The two gates are the same either way: a stream
        is asked for only where the route claims one *and* the dialect here can read it.
        """
        route = self._routes.resolve(request.route)
        if route is None:
            msg = f"no route answers {request.route or 'this session'}, and this kernel has none by default"
            raise ModelFailed(Failure.MISSING, msg)
        ask = route.asking(request.model)
        if ask is None:
            msg = f"no model is chosen for route {route.name}, so there is no id to carry"
            raise ModelFailed(Failure.MISSING, msg)
        codec = ask.codec()
        if codec is None:
            msg = f"route {route.name} names the dialect {ask.dialect!r}, which this build does not speak"
            raise ModelFailed(Failure.ARGS, msg)
        complaint = trouble(codec, ask.caps)
        if complaint is not None:
            msg = f"model {ask.model!r} of route {route.name} {complaint}"
            raise ModelFailed(Failure.ARGS, msg)
        if not ask.base.strip():
            msg = f"route {route.name} has no address for the protocol {ask.dialect!r}"
            raise ModelFailed(Failure.ARGS, msg)
        caps = replace(ask.caps, stream=streaming and ask.caps.stream and codec.sse)
        return (
            route,
            codec,
            msgspec.json.encode(codec.encode(request, model=ask.model, caps=caps, cache=ask.prefix_cache)),
            ask,
        )

    async def _tried(self, route: Route, codec: Codec, body: bytes, request: Request, dialect: str, base: str) -> Reply:
        """One attempt, and another while the kind of trouble is one the world can fix.

        The delays are the route's and the *decision* is the outcome table's: a timeout and a busy server
        are tried again, a wrong key and a wrong request are not. A cancel arriving during the wait stops
        it, because that wait happens inside the turn's scope like everything else.
        """
        failure: ModelFailed | None = None
        for wait in (0.0, *route.attempts):
            if wait:
                await asyncio.sleep(wait)
            attempt = Attempt(debug=self._debug)
            try:
                await attempt.begin(
                    body,
                    route=route.name,
                    model=request.model,
                    dialect=dialect,
                    streaming=False,
                    system=request.system,
                )
                answer = await self._once(route, codec, body, attempt, base=base, session_key=request.session_key)
            except asyncio.CancelledError:
                await attempt.finish("cancelled")
                raise
            except ModelFailed as failed:
                await attempt.finish(str(failed.failure))
                failure = failed
                if OUTCOMES[failed.failure][1] is not Retry.SAME_CALL:
                    raise
            else:
                await attempt.finish("ok")
                return answer
        assert failure is not None, "a loop with at least one attempt either answered or failed"
        raise failure

    async def _streamed(self, request: Request) -> AsyncIterator[Delta | Reply]:
        """One attempt at a streamed answer, and another only while nothing has been said yet.

        A retry after the first fragment would say the beginning of the answer twice, so the answer is
        tried again only if it broke before it said anything — which is the same rule the non-streamed
        path follows, applied to the one thing that changes it: text that has already been shown cannot
        be unshown.
        """
        route, codec, body, ask = self._prepared(request)
        # The same value ``_prepared`` folded into the body: whether this request asked for a stream at
        # all. Read twice, because the body is bytes by then.
        if not ask.caps.stream or not codec.sse:
            yield await self._tried(route, codec, body, request, ask.dialect, ask.base)
            return
        failure: ModelFailed | None = None
        for wait in (0.0, *route.attempts):
            if wait:
                await asyncio.sleep(wait)
            shown = False
            attempt = Attempt(debug=self._debug)
            await attempt.begin(
                body,
                route=route.name,
                model=request.model,
                dialect=ask.dialect,
                streaming=True,
                system=request.system,
            )
            try:
                async for piece in self._once_streamed(
                    route, codec, body, attempt, base=ask.base, session_key=request.session_key
                ):
                    if isinstance(piece, Delta):
                        shown = True
                    else:
                        await attempt.finish("ok")
                    yield piece
            except asyncio.CancelledError:
                await attempt.finish("cancelled")
                raise
            except ModelFailed as failed:
                await attempt.finish(str(failed.failure))
                failure = failed
                if shown or OUTCOMES[failed.failure][1] is not Retry.SAME_CALL:
                    raise
            else:
                return
        assert failure is not None, "a loop with at least one attempt either answered or failed"
        raise failure

    async def _once(
        self, route: Route, codec: Codec, body: bytes, attempt: Attempt, *, base: str, session_key: str = ""
    ) -> Reply:
        """One request to one endpoint, as the answer or as the kind of trouble it met."""
        url = base.rstrip("/") + codec.endpoint
        async with niquests.AsyncSession() as session:
            try:
                response = await session.request(
                    "POST",
                    url,
                    headers=route.wired(session_key=session_key),
                    data=body,
                    timeout=route.timeout,
                    allow_redirects=False,
                )
            except niquests.RequestException as exc:
                raise _trouble(exc, url=url, seconds=route.timeout) from exc
            status = int(getattr(response, "status_code", 0) or 0)
            attempt.received(status, response.headers, secret=route.secret)
            if status >= FAILURE_STATUS:
                payload = await _content(response)
                attempt.rejected(payload, secret=route.secret)
                raise refused(codec, payload, status=status, where=route.name, headers=response.headers)
            return codec.decode(await _content(response))

    async def _once_streamed(
        self, route: Route, codec: Codec, body: bytes, attempt: Attempt, *, base: str, session_key: str = ""
    ) -> AsyncIterator[Delta | Reply]:
        """One request, read as it arrives — the fragments first, and then the reply they make.

        A streamed answer's *refusal* is still a whole body: an endpoint that would not answer says so in
        one piece, with a status, and it is read the way a plain request's refusal is. What arrives in
        frames is only what arrived because the request was accepted.
        """
        url = base.rstrip("/") + codec.endpoint
        async with niquests.AsyncSession() as session:
            try:
                response = await session.request(
                    "POST",
                    url,
                    headers=route.wired(session_key=session_key),
                    data=body,
                    timeout=route.timeout,
                    allow_redirects=False,
                    stream=True,
                )
            except niquests.RequestException as exc:
                raise _trouble(exc, url=url, seconds=route.timeout) from exc
            status = int(getattr(response, "status_code", 0) or 0)
            attempt.received(status, response.headers, secret=route.secret)
            if status >= FAILURE_STATUS:
                payload = await _content(response)
                attempt.rejected(payload, secret=route.secret)
                raise refused(codec, payload, status=status, where=route.name, headers=response.headers)
            try:
                async for piece in codec.stream(_chunks(response, attempt)):
                    if isinstance(piece, Delta):
                        attempt.delta()
                    yield piece
            except niquests.RequestException as exc:
                raise _trouble(exc, url=url, seconds=route.timeout) from exc


def _page(payload: bytes, *, where: str) -> tuple[tuple[Listed, ...], str | None]:
    """One page of a listing: the models it carried in order, and the id the next page starts after.

    ``None`` for the cursor is the answer saying this was the last page, which is also what a gateway with
    one page says by saying nothing: ``has_more`` is the only word about a next page, and a document
    without it is a whole catalogue.

    The shape is read — ``{"data": [{"id": …}]}`` — because it is somebody else's
    document: a gateway that answered ``{"models": …}`` or one that put the ids in a bare list is a
    listing this build cannot read, and saying so beats a table of nothing. A row with no id is left out
    at all: it names no model, so there is nothing a person could type.

    A row may say more about the model than its name, and two things there are read:
    ``api_capabilities.anthropic_messages.tool_update``, which is whether this model's tool block may
    change mid-conversation, and ``…system_prompt_update``, which is whether a ``system`` message after
    the front of the conversation is read as a prompt. Both are read leniently — a word this build does
    not know is "nobody said", because it is somebody else's vocabulary and a listing is not a thing to
    refuse over — and every other value in the row is left alone: what room a model gets is this file's,
    and a listing that started writing it would be answering a question nobody asked it.
    """
    listed = as_dict(decoded(payload, where=where))
    rows = as_list(listed.get("data"))
    if not rows:
        msg = f"{where} listed no models, and a listing without `data` is not one this build reads"
        raise ModelFailed(Failure.PROTOCOL, msg)
    stated = tuple(one for one in (_stated(as_dict(row)) for row in rows) if one is not None)
    if not listed.get("has_more"):
        return stated, None
    cursor = as_text(listed.get("last_id")) or (stated[-1].name if stated else None)
    return stated, cursor


def _stated(row: dict[str, Any]) -> Listed | None:
    """One row of a listing: the id it names, and what the same row said about its tool block and its
    prompt.

    The capabilities are nested three tables down and everything on the way is somebody else's document, so
    each step is read as "a table, or nothing" and a shape this build does not recognise becomes "nobody
    said" — a listing is not a thing to refuse over a word it spelled differently.
    """
    name = as_text(row.get("id"))
    if not name:
        return None
    said = as_dict(as_dict(row.get("api_capabilities")).get("anthropic_messages"))
    known = {one.value: one for one in ToolUpdate}
    prompts = {one.value: one for one in PromptUpdate}
    return Listed(
        name=name,
        tool_update=known.get(as_text(said.get("tool_update")), ToolUpdate.UNKNOWN),
        prompt_update=prompts.get(as_text(said.get("system_prompt_update")), PromptUpdate.UNKNOWN),
    )


def _told_override(one: Listed, overrides: CapsOverride) -> CapsOverride:
    """The explicit cap fields a listing moves, keeping every field the row already stated."""
    fixed = overrides
    if one.tool_update is not ToolUpdate.UNKNOWN:
        fixed = replace(fixed, tool_update=one.tool_update)
    if one.prompt_update is not PromptUpdate.UNKNOWN:
        fixed = replace(fixed, prompt_update=one.prompt_update)
    return fixed


def _told(one: Listed, caps: Caps) -> Caps:
    """One model's caps with what the answer said about its tool block and its prompt, and nothing else
    moved.

    ``UNKNOWN`` keeps what the row already said: a file may state this capability by hand for an endpoint
    whose listing says nothing, and a write-back that reset it to "nobody said" would erase the only place
    that fact ever lived.
    """
    if one.tool_update is not ToolUpdate.UNKNOWN:
        caps = replace(caps, tool_update=one.tool_update)
    if one.prompt_update is not PromptUpdate.UNKNOWN:
        caps = replace(caps, prompt_update=one.prompt_update)
    return caps


async def _chunks(response: Any, attempt: Attempt) -> AsyncIterator[bytes]:
    """The bytes of one answer as they arrive, whichever way this client hands them over.

    The same shape :func:`_content` has and for the same reason: a client that answers a streamed request
    with an awaitable iterator should not turn into a second code path here.

    Nothing is asked about *how much* to read at a time: a size is what this client reads *into*, and one
    it cannot fill is one it waits to fill, so ``None`` hands the whole answer over at the end. What a
    streamed answer needs is whatever has arrived, however much that is.
    """
    found = response.iter_content()
    if hasattr(found, "__await__"):
        found = await found
    if hasattr(found, "__aiter__"):
        async for chunk in found:
            attempt.chunk(len(chunk))
            yield chunk if isinstance(chunk, bytes) else bytes(chunk)
        return
    for chunk in found:
        attempt.chunk(len(chunk))
        yield chunk if isinstance(chunk, bytes) else bytes(chunk)


async def _content(response: Any) -> bytes:
    """The bytes a response carries, whichever way this client hands them over.

    One ``await`` at most: the response of a non-streaming request is already on this side, and a client
    that changes its mind about that should not turn into a second code path in here.
    """
    found = cast("Any", getattr(response, "content", b""))
    if hasattr(found, "__await__"):
        found = await found
    return found if isinstance(found, bytes) else b""


def _too_slow(*, url: str, seconds: float) -> ModelFailed:
    """A read that had no time left, worded the way a client's own timeout is: one sentence, two numbers."""
    return ModelFailed(Failure.TIMEOUT, f"{seconds} seconds passed and {url} had not answered")


def _trouble(exc: niquests.RequestException, *, url: str, seconds: float) -> ModelFailed:
    """One transport failure as the kind of trouble it is, worded the same way a web tool's is.

    A timeout is its own kind because the same request may work later, and a connection that never opened
    is ``NETWORK`` for the same reason: the request was the right one and the wire did not carry it. What
    is left is ``PROTOCOL``, reported as the client said it, which is wording nobody has to guess at.
    """
    if isinstance(exc, niquests.Timeout):
        return _too_slow(url=url, seconds=seconds)
    if isinstance(exc, niquests.ConnectionError):
        return ModelFailed(Failure.NETWORK, f"{url} could not be reached: {exc}")
    return ModelFailed(Failure.PROTOCOL, f"{url} could not be reached: {exc}")
