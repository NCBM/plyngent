"""A story: one run of the program, with a scripted human at the terminal.

The program under a story is the real one — a real kernel brought up by :func:`plyngent.boot.install`,
a real connection, and the CLI's own loop — with two substitutions, and neither of them is a patch:

* **the human** is a :class:`~plyngent.cli.line.LineEditor`, which is exactly the interface the loop
  is handed: replacing it is the same move as attaching a client;
* **the model** is a :class:`~plyngent_creative.model.ScriptedModel`, installed through ``boot.install`` the
  way a real one is: one step per request, and a request past the script fails the story, with no answer
  an invented answer.

A story observes four faces, all outside the boundary:

================  =========================================================================
``screen()``      the lines written to stdout — what the person read
``notices()``     the lines written to stderr — the listing, a complaint, a question
``questions()``   what the kernel asked, in the order it asked, as the wire values it sent
``stop()``        the exit code, which is the only thing a program owes its caller

There is no clock here either: every wait is a turn of the loop, so a story costs what its work costs
and never sleeps on a timeout.
"""

from __future__ import annotations

import asyncio
import io
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, override

from composat import Declaration, ServiceNotUpError

from plyngent import config as configured
from plyngent.boot import DEFAULT_HOST, KERNEL_TRANSPORTS, Configured, Daemon, Installed, install
from plyngent.cli.app import App
from plyngent.cli.grammar import Catalog, build
from plyngent.cli.line import Cancelled, EndOfInput, Line, Steered, Typed, answer_to
from plyngent.cli.offers import TERMINAL, ClientTools
from plyngent.cli.render import DEFAULT_THOUGHTS, Thoughts, workspace_label
from plyngent.cli.render import question as question_text
from plyngent.kernel.host import Host
from plyngent.kernel.lm.route import Routes
from plyngent.kernel.pty.registry import Limits
from plyngent.kernel.session import Session
from plyngent.kernel.turn import Turn
from plyngent.wire.ask import By, Picked
from plyngent.wire.command import Offer, SetModel
from plyngent.wire.query import Unanswered
from plyngent_creative.model import ScriptedModel
from tests.cli.screenbox import DEFAULT_COLUMNS, DEFAULT_ROWS, Grid

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable
    from typing import TextIO

    from plyngent.cli.announce import Announcements
    from plyngent.cli.known import Live
    from plyngent.cli.policy import Policy
    from plyngent.config import Settings
    from plyngent.kernel.connection import Connection
    from plyngent.kernel.events import Human
    from plyngent.kernel.lm.route import Route
    from plyngent.kernel.model import Model, Request
    from plyngent.kernel.net.web import Engines
    from plyngent.kernel.prompt import PromptPlan
    from plyngent.kernel.pty.registry import Limits
    from plyngent.kernel.skills import Skills
    from plyngent.wire.ask import AnyAnswer, AnyAsk, Grades
    from plyngent.wire.command import OfferedTool
    from plyngent.wire.link import KernelLink

WAIT_TRIES = 1000
"""How many short pauses a story may spend waiting for one thing, and how long each pause is.
A bounded count of pauses: what is waited for is a line arriving, a session
being admitted, a turn stopping. The journal writes on a thread, so a step hands the work over and
waits for it to report back, and a spin of ``sleep(0)`` never lets that thread run; the pause is what
lets the work happen at all. It is a count, which is why it can afford to be
generous: what is being waited for is a thread being scheduled, and that is a fact about the machine
this suite runs on.
"""
WAIT_PAUSE = 0.005
"""How long one of those pauses is, in seconds."""

WAIT_PATIENCE = WAIT_TRIES * WAIT_PAUSE
"""What those two come to, and the patience a story has for one wait unless it asks for more.

A retry waits five seconds before its first attempt, which is longer than this: the one story that
watches a retry through says so itself, so the bound every other wait is held to stays short enough
that a story which is going to fail fails quickly.
"""
SESSION = "main"
"""The session a story starts in unless it says otherwise."""

TRANSPORTS = KERNEL_TRANSPORTS
"""The transports every story is run over — the kernel's own list."""


class ScriptedHuman:
    """A person on the other end of the loop's two queues.

    Lines they type and answers they give are separate queues because they are separate things: a
    person typing while a question arrives is the case this whole design exists for, and one queue
    could not express it.

    The question is written to stderr here, exactly as :class:`~plyngent.cli.line.PromptEditor` draws
    it — this is the stand-in for the terminal, so the screen is its business.
    """

    lines: asyncio.Queue[Line]
    answers: asyncio.Queue[Line | Picked]
    drafts: asyncio.Queue[Line]
    asked: list[AnyAsk]
    waiting: int
    _focus: str
    _err: TextIO
    _stop_asked: bool
    known: Live

    def __init__(self, *, focus: str, err: TextIO) -> None:
        self.lines = asyncio.Queue()
        self.answers = asyncio.Queue()
        self.drafts = asyncio.Queue()
        self.asked = []
        self.waiting = 0
        self.known = {}
        self._focus = focus
        self._err = err
        self._stop_asked = False

    async def read_line(self) -> Line:
        """The next thing this person types, whenever they type it."""
        return await self.lines.get()

    async def ask(self, question: AnyAsk) -> AnyAnswer:
        """Take the cursor, put the question to them, and take their answer — asking again if the
        line did not answer it, exactly as a terminal would."""
        self.asked.append(question)
        self.waiting += 1
        try:
            while True:
                _ = self._err.write(f"{question_text(question, focus=self._focus)}\n")
                answer = answer_to(question, await self.answers.get())
                if answer is not None:
                    return answer
        finally:
            self.waiting -= 1

    async def compose(self) -> Line:
        """What they wrote in the editor `/submit` opened."""
        return await self.drafts.get()

    def let_go(self) -> None:
        """Take the question back, the way a terminal's prompt comes down when it is answered elsewhere.

        A real prompt leaves through prompt_toolkit's own exit, which lands here as the answer a question
        gets when nobody was there; this stand-in says the same thing by handing itself that line.
        """
        self.answers.put_nowait(EndOfInput())

    def stopped(self) -> bool:
        """Whether the stop key was pressed since this was last asked, and forget it."""
        asked, self._stop_asked = self._stop_asked, False
        return asked

    def retold(self, live: Live) -> None:
        """Keep the names the app last folded, so a story can assert what a cursor would have offered."""
        self.known = live

    def stopped_by_key(self) -> None:
        """Press the abort key: the stand-in for a terminal handing it over."""
        self._stop_asked = True


class Story:
    """One run of the program: the connection, the screen in front, and the human between.

    ``client`` is the connection this story's program talks on, and ``kernel`` is the host behind it
    when that host is this process's — which it is for every story but the ones a daemon serves at an
    address, where the host is one object and each frontend reaches it as a connection.
    """

    client: KernelLink
    kernel: Installed | Daemon | None
    app: App
    editor: ScriptedHuman
    session: str
    catalog: Catalog
    model: Model | None
    _out: io.StringIO
    _err: io.StringIO
    _running: asyncio.Task[int]
    _code: int | None
    _leaving: Callable[[], Awaitable[None]] | None
    _offered_at: int = -1
    """What the tool-set counter stood at when this story last sent an offer: the offer is answered
    when the counter moves past it, which is the one observable fact an offer produces.
    """
    _offers: bool
    """Whether this story's client offers any tool at all. A client that offers nothing moves no
    counter — there is no change for a kernel to count — so there is nothing for it to wait for.
    """

    def __init__(
        self,
        client: KernelLink,
        *,
        kernel: Installed | Daemon | None = None,
        session: str,
        model: Model | None = None,
        tools: ClientTools = TERMINAL,
        policy: Policy | None = None,
        announce: Announcements | None = None,
        markdown: bool = False,
        thoughts: Thoughts = DEFAULT_THOUGHTS,
        mark: Path | None = None,
        profile: Path | None = None,
        route: str = "",
        choosing: bool = False,
        interactive: bool = True,
        once: str | None = None,
        debug: bool = False,
        leaving: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self.client = client
        self.kernel = kernel
        self.session = session
        self.route = route
        self.catalog = build(client.manifest)
        self.model = model
        # A story about a terminal reads what a terminal reads: the stream says it is a cursor, so lines
        # are painted through it and the answer is laid out as markdown — and then grown in place, which
        # a test can see as the escape codes of the window.
        self._out = _Terminal() if markdown else io.StringIO()
        self._err = io.StringIO()
        self.editor = ScriptedHuman(focus=session, err=self._err)
        self._code = None
        self._leaving = leaving
        self._offers = bool(tools.offer)
        self.app = App(
            client,
            session=session,
            catalog=self.catalog,
            editor=self.editor,
            out=self._out,
            err=self._err,
            workspace=workspace_label(str(self.workspace)),
            tools=tools,
            policy=policy,
            announce=announce,
            markdown=markdown,
            thoughts=thoughts,
            mark=mark,
            profile=profile,
            route=route,
            choosing=choosing,
            interactive=interactive,
            once=once,
            debug=debug,
        )
        self._running = asyncio.create_task(self.app.run())

    @classmethod
    async def start(
        cls,
        root: Path,
        *,
        session: str = SESSION,
        transport: str = "inproc",
        model: Model | None = None,
        config: Settings | None = None,
        routes: Iterable[Route] | None = None,
        route: str = "",
        model_id: str = "",
        choosing: bool = False,
        profile: Path | None = None,
        interactive: bool = True,
        engines: Engines | None = None,
        skills: Skills | None = None,
        prompt: PromptPlan | None = None,
        journal: Path | str | None = None,
        tools: ClientTools = TERMINAL,
        pty: Limits | None = None,
        turn: Turn | None = None,
        deadline: float | None = None,
        call_deadline: float | None = None,
        grades: Grades | None = None,
        policy: Policy | None = None,
        announce: Announcements | None = None,
        markdown: bool = False,
        thoughts: Thoughts | None = None,
        mark: Path | None = None,
        once: str | None = None,
        debug: bool = False,
        typed: str | None = None,
        components: Iterable[Declaration] = (),
    ) -> Story:
        """Bring up a kernel in ``root`` and put a person in front of it.

        ``transport`` is passed through to :func:`plyngent.boot.install`: a story says nothing about
        how it reaches the kernel, so the suite can run the same stories over every transport there is.
        ``model`` is installed the same way — nothing installed is a kernel that refuses turns, which
        is its own story.

        ``engines`` is what a kernel was configured with for the web half of the net tools, and ``None``
        is the ordinary case: no engine, and the two tools that need one are not in the table at all.

        ``skills`` is where a kernel looks for skills, and ``None`` is the ordinary case here too: no
        directory, and none of the five skill tools exist. A story that is about skills passes a store
        built from its own ``tmp_path``, so the suite never reads the person's own skill directories.

        ``prompt`` is the sections every request begins with, handed through to ``boot.install``: ``None``
        is the plan this workspace and those skills make, and a story that installs its own says what a
        program saying who the model is looks like.

        ``journal`` is where the conversation is kept. A story names it, because the alternative is
        writing into the person's own data directory: ``tmp_path`` beside the workspace is where a
        story's history belongs, and a story about a restart names the same path twice.

        ``tools`` is what this client offers the kernel, and ``TERMINAL`` is the ordinary case: the two
        ways a person can be asked. A story about a client's *own* tool passes a bigger value, because
        implementing one is what makes it a tool somebody can call — a story cannot pretend that part.

        ``components`` is what a launcher brings: declarations handed to :func:`plyngent.boot.install` and
        declared beside this process's own. A story about a group of tools that does not exist until it is
        asked for passes a ``ToolSet`` here, because that is the same door a plugin uses.

        ``pty`` is how much of the host its terminals may take, handed through to ``boot.install``:
        ``None`` is the numbers this tree ships with, and a story about running out of room says the
        smaller one here, so no registry of its own is built.

        ``deadline`` is how long the connection waits for a client that has not taken a question up yet,
        and ``call_deadline`` is how long a call it was asked to run may take — a story about one lost
        call costs a hundredth of a second, where ten minutes is the default. ``grades`` is how long a
        question of each level gets: a story about a question timing out says the level's hundredth of a
        second here, and every level is ``None`` until a story says otherwise, which is a question waiting
        for a person.

        ``config`` is a settings value — the answer :func:`plyngent.config.load` gives a file — and it is
        the program's own door: a story that hands one is a story about a program started from a file, and
        the kernel is brought up by :func:`plyngent.config.install`, which is the same call ``__main__``
        makes. Everything the file decides is then the file's, so naming one of those here as well is
        refused, and it is not silently outvoted.

        ``markdown`` says the screen is a terminal: the answer is laid out as the markdown it is and grown
        in place while it arrives, which a story reads as the rows plus the cursor movements the screen
        sent. It is off by default because a story that is not about that reads bytes.

        ``thoughts`` is how much of what the model thought that screen draws, and it is a story's to say
        because it is a person's to choose in the file. Left out, it is the value the settings value says
        when this story was handed one, and this build's default otherwise — so a story about the file's
        answer passes the file and nothing else.

        ``mark`` is where this client remembers how far it had read, and ``None`` is a client that
        remembers nothing: a story about a reconnect names a file in its own directory, the way a program
        names the one in the person's.

        ``once`` is the one message a run sends in place of reading lines (``-p``), and ``None`` is the
        ordinary run: a story about a script's shape says what it would say here. ``debug`` is the flag of
        the same name: what a frontend says about a run.

        ``typed`` is a line already in the queue when the program starts, which is a pipe written in one
        go: a person's first line arrives after the screen has said where the conversation stands, and a
        pipe's is there before the program has read anything at all.

        ``model_id`` is the id this client asks its route for, and it is the client's choice — the kernel
        chooses nothing. Empty is "the first id that route offers", which is what a story not about
        choosing says; a story about choosing passes the id it means.
        """
        root.mkdir(parents=True, exist_ok=True)
        settled: dict[str, bool] = {
            "routes": routes is not None,
            "route": bool(route),
            "engines": engines is not None,
            "skills": skills is not None,
            "prompt": prompt is not None,
            "journal": journal is not None,
            "pty": pty is not None,
            "turn": turn is not None,
            "deadline": deadline is not None,
            "call_deadline": call_deadline is not None,
            "grades": grades is not None,
            "thoughts": thoughts is not None,
        }
        if config is not None and any(settled.values()):
            also = ", ".join(name for name, given in settled.items() if given)
            msg = f"a settings value decides {also} as well; say it in the file, or pass no settings"
            raise TypeError(msg)
        # How much of a thought the screen shows: this story's own answer, or this build's default. A
        # settings value has nothing to say about it — that table is the client's own file's.
        shown = thoughts if thoughts is not None else DEFAULT_THOUGHTS
        kernel = (
            await configured.install(root, config, model=model, transport=transport, components=components)
            if config is not None
            else await install(
                root,
                transport=transport,
                model=model,
                program=Configured(
                    routes=tuple(routes or ()),
                    engines=engines,
                    skills=skills,
                    prompt=prompt,
                    journal=journal,
                    pty=Limits() if pty is None else pty,
                    turn=Turn() if turn is None else turn,
                ),
                deadline=deadline,
                call_deadline=call_deadline,
                grades=grades,
                components=components,
            )
        )
        story = cls(
            kernel.client,
            kernel=kernel,
            session=session,
            model=model,
            tools=tools,
            policy=policy,
            announce=announce,
            markdown=markdown,
            thoughts=shown,
            mark=mark,
            profile=profile,
            route=route,
            choosing=choosing,
            interactive=interactive,
            once=once,
            debug=debug,
        )
        # A line a pipe brought is in the queue before the program's first step — the race a line typed
        # at the prompt cannot show, because that one arrives after the screen has said where the
        # conversation stands. Nothing has run yet: the task this makes is started at the first wait below.
        if typed is not None:
            story.editor.lines.put_nowait(Typed(text=typed))
        await story.opened()
        # A setting belongs to a conversation, so the model is chosen after the open: the client attaches,
        # then says which of the route's models it asks for. The *route* is not chosen here — this client
        # picked one as it started, because a conversation with no route is one nothing can be asked of.
        table = config.routes if config is not None else Routes(tuple(routes or ()))
        spoken = route or (table.routes[0].name if table.routes else "")
        chosen = model_id or ("" if choosing else _first_offered(table, spoken))
        if chosen:
            _ = story.client.submit(SetModel(session=session, model=chosen))
            await story.chose(chosen)
        return story

    @classmethod
    async def connected(
        cls,
        client: KernelLink,
        *,
        kernel: Daemon | None = None,
        session: str = SESSION,
        model: Model | None = None,
        model_id: str = "",
        tools: ClientTools = TERMINAL,
        policy: Policy | None = None,
        markdown: bool = False,
        thoughts: Thoughts = DEFAULT_THOUGHTS,
        mark: Path | None = None,
    ) -> Story:
        """Put a person in front of a kernel that is reached at an address.

        ``client`` is what :func:`plyngent.boot.connect` answered: the far end of a socket, whose manifest
        arrived before the value did. Everything else is the same program — the same ``App``, the same
        editor, the same scripted model — which is the point: a frontend cannot tell whether the kernel
        is in its process, and only a story that reads the kernel's own objects can.

        ``kernel`` is the daemon when it is this process's, and it is what lets such a story say what the
        host did; ``None`` is a frontend with nothing of the kernel in hand, which is the ordinary case
        for a program that was pointed at an address.

        ``mark`` is where this client remembers how far it had read, and ``None`` is a client that
        remembers nothing: a story about a reconnect names a file, the way a program names its own.

        ``model_id`` is the id this client asks for, sent the moment it attaches: a client that has not
        chosen one is a conversation the kernel refuses to ask anything for, and nothing here can
        read the kernel's table to guess — a client of a daemon does not have one.
        """
        story = cls(
            client,
            kernel=kernel,
            session=session,
            model=model,
            tools=tools,
            policy=policy,
            markdown=markdown,
            thoughts=thoughts,
            mark=mark,
            leaving=partial(_client_leaves, client),
        )
        await story.opened()
        if model_id:
            _ = client.submit(SetModel(session=session, model=model_id))
            await story.chose(model_id)
        return story

    # -- what the person does ------------------------------------------------------

    async def type(self, text: str) -> None:
        """Type a line and press Enter."""
        await self._say(Typed(text))

    async def steer(self, text: str) -> None:
        """Type a line and press the key that says it to the turn that is running."""
        await self._say(Steered(text))

    async def press(self, key: str) -> None:
        """Press one of the keys the loop tells apart: ``ctrl-c`` interrupts, ``ctrl-d`` is done.

        ``ctrl-g`` is the abort key a terminal's prompt or menu reads: it answers whatever is up the way
        an interruption would, and it tells the loop that the person meant the whole turn.
        """
        match key:
            case "ctrl-c":
                await self._say(Cancelled())
            case "ctrl-d":
                await self._say(EndOfInput())
            case "ctrl-g":
                self.editor.stopped_by_key()
                self.editor.answers.put_nowait(Cancelled())
            case _:
                msg = f"no story presses {key!r}; the loop tells ctrl-c, ctrl-d and ctrl-g apart"
                raise KeyError(msg)

    async def answer(self, text: str, *, patience: float = WAIT_PATIENCE) -> None:
        """Answer the question the kernel has asked.

        The wait is for the question to be pending; what the answer leads to is what the story says next,
        with :meth:`finished` or :meth:`until`.
        """
        await self._until_asked(patience=patience)
        self.editor.answers.put_nowait(Typed(text))
        await asyncio.sleep(0)

    async def pick(self, *, value: str | None = None, wrote: str = "") -> None:
        """Answer the menu with a row, and with what was written on it.

        A terminal's menu answers in the answer's own shape (:class:`~plyngent.wire.ask.Picked`) rather
        than in a line this stand-in would have to parse back, so a story that means "this row, and these
        words nobody offered" says both here.
        """
        await self._until_asked()
        self.editor.answers.put_nowait(Picked(value=value, wrote=wrote, by=By.HUMAN))
        await asyncio.sleep(0)

    async def decline(self) -> None:
        """End the question without answering it: the kernel is told nobody gave an answer.

        A terminal's Ctrl+C at a prompt is how a person backs out of a question,
        which some questions read as an answer.
        """
        await self._until_asked()
        self.editor.answers.put_nowait(Cancelled())
        await asyncio.sleep(0)

    async def write(self, text: str) -> None:
        """Write this in the editor that ``/submit`` opens."""
        self.editor.drafts.put_nowait(Typed(text))
        await asyncio.sleep(0)

    async def asked_a_question(self, count: int = 1) -> None:
        """Wait until the kernel has put ``count`` questions to this person — the call is mid-flight.

        A tool asks before it runs, so a pending question is the one outside fact that says the call was
        handed over and is waiting: a story about the ordering has nothing to read until it is there.
        """
        await self._wait_until(
            f"the kernel never asked {count} questions; it asked {len(self.questions())}",
            lambda: len(self.questions()) >= count,
        )

    # -- what the person sees ------------------------------------------------------

    def screen(self) -> tuple[str, ...]:
        """The lines a person read: the rows standing on the screen, for a story about a terminal.

        A stream with no cursor has no screen to stand on, so what it wrote is the lines it wrote, and a
        terminal's bytes are read back through the grid they were making. Either way this is one answer: the
        rows a person would have been looking at.
        """
        if isinstance(self._out, _Terminal):
            return self._out.rows()
        return _drawn(self._out.getvalue())

    def notices(self) -> tuple[str, ...]:
        """The lines written to stderr so far: the listing, a complaint, the question itself."""
        return _drawn(self._err.getvalue())

    def questions(self) -> tuple[AnyAsk, ...]:
        """What the kernel asked, in the order it asked."""
        return tuple(self.editor.asked)

    def requests(self) -> tuple[Request, ...]:
        """What the model was asked, in order — the one outside view of the history a turn assembled."""
        assert isinstance(self.model, ScriptedModel), "this story installed no scripted model to read back"
        return self.model.asked

    async def asked(self, count: int = 1) -> None:
        """Wait until the model has been asked ``count`` times — the turn is mid-flight.

        A turn's start row is written by the journal on a thread, so a screen that already says "Turn N
        started" does not say the model has been asked yet. What a story usually needs to know before it
        interrupts or answers is the second thing, and this is the wait for it: the request is the one
        fact a story can see that means the turn is where the story means it to be.
        """
        await self._wait_until(
            f"the model was never asked {count} times; it was asked {len(self.requests())}",
            lambda: len(self.requests()) >= count,
        )

    @property
    def host(self) -> Host:
        """The kernel's own host: the one object a story may reach into, and only as a stimulus."""
        assert self.kernel is not None, "this story reaches into a kernel that is not in this process"
        found = self.kernel.assembly.instance(Declaration(Host, instance=DEFAULT_HOST).key)
        assert isinstance(found, Host), "the story's kernel has no host"
        return found

    @property
    def workspace(self) -> Path:
        """The directory the kernel calls its workspace: what a tool changed is checked here.

        A connection's own manifest says it too, which is how a frontend that has no kernel in its
        process still knows which tree it is looking at — and how ``--workspace`` becomes a claim to
        check.
        """
        if self.kernel is None:
            return Path(self.client.manifest.workspaces[0].path)
        return self.host.workspace.root

    @property
    def connection(self) -> Connection:
        """The kernel's half of its one connection: what a story about the kernel's own words reaches.

        A story that says "The kernel is leaving" is staging something no command does, so it says it on
        the object that owns it — and only a kernel in this process has one.
        """
        assert isinstance(self.kernel, Installed), "only a kernel in this process has one connection to stop"
        return self.kernel.connection

    @property
    def human(self) -> Human:
        """The kernel's own asking hand, for a story about the question lane with no turn in the way.

        This is a *stimulus*: a question a tool asks arrives through a turn, and the
        stories about those drive the tool. What this is for is the lane itself — a deadline, a client
        that leaves mid-answer, nobody attached at all — which no tool can stage on its own.
        """
        return self.host.human

    # -- what the client offers --------------------------------------------------------

    async def offer(self, *tools: OfferedTool) -> None:
        """Say what this client can run, the way a frontend says it when it connects.

        A stimulus like :attr:`human`: a frontend's own offer travels on the client's face of the
        connection, so a story sends it the same way the loop does — and this is how a story about
        offered tools stages one without pretending the terminal offers more than it does.
        """
        if not self.client.submit(Offer(tools=tools)):
            msg = "the connection was already gone, so the offer went nowhere"
            raise AssertionError(msg)
        self._offered_at = self.toolset_epoch
        await self.offered()

    async def another_client(self, *, caps: tuple[str, ...] = ()) -> KernelLink:
        """A second connection to this kernel, served, as a client with the capabilities it was given.

        What it is for is the rule that a capability is a promise: a connection whose manifest does not
        carry one is refused the command that would need it. It answers nothing — this kernel already
        has one approval owner — so what it can be used for is what a client *without* those rights
        can still do, which is exactly the case.

        The connection is made the way any other is, over whatever transport this story runs on: a
        second connection that took a shortcut past it would be a story about a transport nobody uses.
        """
        assert isinstance(self.kernel, Installed), "only a kernel in this process opens a second connection"
        link = await self.kernel.attach(caps=caps)
        await asyncio.sleep(0)
        return link

    # -- what the session has been shown ---------------------------------------------
    async def require(self, *groups: str) -> None:
        """Show this session these groups, the way ``tool_require`` would — without a turn in the way.

        A stimulus like :attr:`human`, and for the same reason: most stories are about what a tool does
        once it can be reached, and making each of them spend two rounds asking would bury the tool
        behind its own preamble. The stories about the asking itself call ``tool_require`` for real, so
        this is what keeps them the only ones that have to.

        The disclosure is the session's own write and it is awaited, so there is nothing left to wait for
        afterwards: the next request is built from the state this call left.
        """
        for _ in range(WAIT_TRIES):
            try:
                found = self._session_component()
            except ServiceNotUpError:
                await asyncio.sleep(WAIT_PAUSE)
                continue
            _ = await found.disclose(groups)
            return
        msg = f"the session {self.session!r} was never admitted, so nothing could be shown to it"
        raise AssertionError(msg)

    @property
    def toolset_epoch(self) -> int:
        """How many times this session's tool set has changed — the number a provider cache keys on.

        It has no screen and it is the only thing a story reads *out* of the kernel,
        boundary: the acceptance for disclosure is that one ask costs one change, and no line a person
        sees can say that.
        """
        return self._session_component().toolset_epoch

    @property
    def plan_epoch(self) -> int:
        """How many times a compaction changed what the next prompt holds — the other half of the pair.

        Read for the same reason :attr:`toolset_epoch` is: a compaction is supposed to move this number
        and no line says so. The two counters are separate so that "the plan moved" and "the tools moved"
        can each be asserted on their own.
        """
        return self._session_component().prompt_plan_epoch

    async def chose(self, model: str) -> None:
        """Wait until this conversation asks for *model* — the setting another connection moved.

        ``SetModel`` is a setting, so what it produces is a fact about the session rather
        than a line in this story's screen: the sentence goes to the connection that asked. The session's
        own value is what the next request carries, which is why waiting on it is waiting on the choice.

        Nothing is waited for when the kernel is not in this process: a frontend at an address has no
        session object to read, and the command it sent is ordered ahead of the turns it sends next.
        """
        if self.kernel is None:
            return
        await self._wait_until(
            f"the conversation never came to ask {model!r}",
            lambda: self._session_component().model == model,
        )

    async def arrived(self, group: str) -> None:
        """Wait until a group a conversation asked for is in the table — the fact a late arrival produces.

        The round that asked stopped waiting, so nothing on this story's screen says the group came up:
        what moved is the session's tool set, and a group arriving is one change of it. Waiting on the
        counter is waiting on the arrival, and the next request is assembled from it.
        """
        at = self.toolset_epoch
        await self._wait_until(
            f"the group {group!r} never arrived; the tool set stands at {self.toolset_epoch} and stood at {at}",
            lambda: self.toolset_epoch > at,
        )

    async def offered(self) -> None:
        """Wait until the offer this story sent has been answered — the table moved, or it was refused.

        A refused offer is an answer too: the counter stays where it was, and the refusal is the row a
        person reads, so waiting for either the counter or that row is waiting for what the offer did.
        """
        at = self._offered_at

        def holds() -> bool:
            return self.toolset_epoch > at or any("Offer refused" in row for row in self.screen())

        await self._wait_until("the offer was neither attached nor refused", holds)

    @property
    def session_key(self) -> str:
        return self._session_component().session_key

    def _session_component(self) -> Session:
        """The kernel's session object for this story's session, which a stimulus may hold."""
        assert self.kernel is not None, "this story reaches into a kernel that is not in this process"
        key = Declaration(Session, instance=f"{DEFAULT_HOST}/{self.session}").key
        found = self.kernel.assembly.instance(key)
        assert isinstance(found, Session), "the story's session is not admitted"
        return found

    # -- how it ends ---------------------------------------------------------------

    async def stop(self) -> int:
        """Press Ctrl+D, wait for the program to end, and report what it returned."""
        if self._code is None:
            if not self._running.done():
                self.editor.lines.put_nowait(EndOfInput())
            self._code = await self._running
            if isinstance(self.kernel, Installed):
                await self.kernel.settle()
        return self._code

    async def close(self) -> None:
        """Take the connection down, whether or not the story got as far as stopping it."""
        if not self._running.done():
            _ = self._running.cancel()
            _ = await asyncio.gather(self._running, return_exceptions=True)
        if self._leaving is not None:
            await self._leaving()
        elif isinstance(self.kernel, Installed):
            await self.kernel.close()

    # -- waiting, without a clock --------------------------------------------------

    async def _wait_until(self, unmet: str, holds: Callable[[], bool], *, patience: float = WAIT_PATIENCE) -> None:
        """Pause until `holds` answers yes, and fail with `unmet` when the bounded count runs out.

        Every wait here is a predicate over something observable — a line on a screen, a session the
        kernel admits — because a command has no receipt and the whole of what a story may know
        is what it can see. The count is a generous bound, and ``patience`` is what a story that waits
        for something the kernel does on purpose — a retry's own wait — says when it is not enough.
        """
        for _ in range(max(1, int(patience / WAIT_PAUSE))):
            if holds():
                return
            await asyncio.sleep(WAIT_PAUSE)
        raise AssertionError(unmet)

    async def completions(self, *names: str) -> None:
        """The editor receives its completion lists after session admission."""
        await self._wait_until(
            f"the editor never received completions for {names}",
            lambda: all(self.editor.known.get(name) for name in names),
        )

    async def opened(self) -> None:
        """Wait until this kernel serves the session this story is in, and has answered what it offers.

        A kernel in this process answers from its own assembly: the session object is there or it is
        not, which is exactly what ``Open`` produces. The offer the program sends follows the open on
        the same lane, so a story that read the tool set before it landed would be one change short of
        where the program is.

        A client that offers no tool is the one case with nothing to wait for: an offer that attaches
        nothing moves no counter, because a kernel counts the changes it made and this is not one.

        A frontend that was pointed at an address has nothing of the kernel in hand, and it does not need
        to wait: the opening commands are sent by this client's own loop before it reads a line, so a
        story cannot get in front of them.
        """
        if self.kernel is None:
            return
        await self._wait_until(f"the kernel never admitted {self.session!r}", self._admitted)
        if self._offers:
            await self._wait_until("this client's own offer was never answered", lambda: self.toolset_epoch > 0)

    def _admitted(self) -> bool:
        """Whether the session object exists yet — which is what ``Open`` produces."""
        assert self.kernel is not None, "this story reaches into a kernel that is not in this process"
        found = self.kernel.assembly.instance(Declaration(Session, instance=f"{DEFAULT_HOST}/{self.session}").key)
        return isinstance(found, Session)

    async def closed(self) -> None:
        """Wait until this kernel stops serving this story's session — which is what ``Close`` produces.

        ``Close`` is one of the commands with no answer of its own, so the fact a story can see is the one
        the kernel's own assembly carries: the session is not there any more.
        """
        await self._wait_until(f"the kernel was still serving {self.session!r}", lambda: not self._admitted())

    async def idle(self) -> None:
        """Wait until the kernel reports nothing running in this conversation.

        ``Turns`` is the kernel's own answer to "is this conversation working", and it is the one fact a
        client cannot work out for itself: a turn ends by an event, and events go to the connection that
        attached last, which on a daemon is not always the one that typed. So a story that typed on one
        connection and reads on another waits here.
        """
        for _ in range(WAIT_TRIES):
            try:
                live = await self.client.turns(self.session)
            except Unanswered:
                msg = "the connection ended before this conversation was idle"
                raise AssertionError(msg) from None
            if not live:
                return
            await asyncio.sleep(WAIT_PAUSE)
        msg = f"the conversation {self.session!r} never stopped working"
        raise AssertionError(msg)

    async def until(self, *wanted: str) -> None:
        """Wait until every one of these lines is on the screen."""

        def holds() -> bool:
            shown = self.screen()
            return all(any(want in line for line in shown) for want in wanted)

        await self._wait_until(f"the screen never showed {wanted!r}; it showed {self.screen()!r}", holds)

    async def wrote(self, *wanted: str) -> None:
        """Wait until every one of these lines is among the notices, which is where a command answers.

        A listing is this client's own row and never a kernel event, so a command that answers says it on
        stderr and nowhere else. Waiting for it is the same bounded pause as :meth:`until`, and it is what
        a story that reads a listing after a command is actually waiting for.
        """

        def holds() -> bool:
            told = self.notices()
            return all(any(want in line for line in told) for want in wanted)

        await self._wait_until(f"the notices never showed {wanted!r}; they showed {self.notices()!r}", holds)

    async def drew(self, *wanted: str) -> None:
        """Wait until the screen holds every one of these lines *whole*.

        A listing is drawn one row per answer, and `sessions: main` is a prefix of `sessions: main, work`,
        so a story that waited on the shorter text would be answered by the longer row it is waiting to go
        away. Whole lines is the only reading that tells those two apart.
        """

        def holds() -> bool:
            shown = self.screen()
            return all(want in shown for want in wanted)

        await self._wait_until(f"the screen never held {wanted!r} as whole lines; it held {self.screen()!r}", holds)

    async def fresh(self, wanted: str) -> None:
        """Wait until the screen holds one more row matching ``wanted`` than it did when called.

        Some commands answer with a row that reads like the last one's, so waiting on the text again
        would be answered by the row that was already there; this counts the rows instead, and the one
        the story is waiting for is the one that arrives.
        """
        before = sum(1 for line in self.screen() if wanted in line)

        def holds() -> bool:
            return sum(1 for line in self.screen() if wanted in line) > before

        await self._wait_until(f"the screen never showed another {wanted!r}; it shows {self.screen()!r}", holds)

    async def finished(self, turn: int = 1, *, patience: float = WAIT_PATIENCE) -> None:
        """Wait for a turn to end, and fail on a turn that ended for a reason of its own.

        A turn that raised still says it finished — with the reason — so "that line is there" is not the
        same as "the turn ran to its own end". A story that means the second one says so here.

        The row is compared whole, with the name a session that is not the one in focus is given in front
        of it allowed: the same number names every conversation's turn, so ``turn 1 finished`` in `main`
        is another turn from ``[beside] turn 1 finished``.
        """
        line = f"Turn {turn} finished"

        def holds() -> bool:
            return any(row == line or row.endswith(f"] {line}") for row in self.screen())

        await self._wait_until(
            f"the turn {turn} never finished on its own: {self.screen()[-3:]!r}", holds, patience=patience
        )

    async def _say(self, line: Line) -> None:
        """Hand the loop one thing the person did, and give it the turn it needs to read the line.

        One turn of the loop: whether the line started something is what the story says
        next, with :meth:`finished` or :meth:`until`.
        """
        self.editor.lines.put_nowait(line)
        await asyncio.sleep(0)

    async def _until_asked(self, *, patience: float = WAIT_PATIENCE) -> None:
        """Wait until a question is pending."""
        await self._wait_until(
            "the kernel never asked the question this story answers",
            lambda: bool(self.editor.waiting),
            patience=patience,
        )


def _drawn(text: str) -> tuple[str, ...]:
    """Captured output as the lines a person read, with the trailing blank dropped."""
    return tuple(text.splitlines())


def _first_offered(table: Routes, route: str) -> str:
    """The id the route a story speaks on offers first, or nothing when no route answers it.

    Read off the table the kernel was brought up with, because it is what a client would have been
    shown: a story not about choosing a model asks for the first one that is there.
    """
    found = table.named(route)
    return found.models[0].name if found is not None and found.models else ""


async def _client_leaves(client: KernelLink) -> None:
    """Leave one connection the way a program does: say goodbye, then wait until it has gone out."""
    client.close()
    await client.finished()


class _Terminal(io.StringIO):
    """A screen a story can read: the buffer of one, the ``isatty`` of a terminal, and the grid behind it.

    prompt_toolkit makes its own output out of whatever stream it is handed, and what it makes of this one is
    the real vt100 writer — so the bytes a story reads here are the bytes a terminal would have received: the
    rows, the cursor movements, and the erasures.

    Those bytes are not a picture: ``\\x1b[A`` moves up and leaves nothing in the stream to say so. So the
    same bytes are also replayed into a :class:`~tests.cli.screenbox.Grid`, and *that* is what a story about a
    screen reads: the rows standing on it, which is what a person was looking at. A stream of text with a
    prompt in it reads the same either way.
    """

    terminal: Grid
    """The screen these bytes are making."""

    def __init__(self) -> None:
        super().__init__()
        self.terminal = Grid(DEFAULT_COLUMNS, DEFAULT_ROWS)

    @override
    def isatty(self) -> bool:
        return True

    @override
    def write(self, text: str) -> int:
        # A buffer is not a device: a real one has a line discipline that turns a line feed into a carriage
        # return and a line feed, which is why a program writes only ``\n``. There is no discipline here, so
        # the rule is spelled out — the same rule, in one place, for the one reader that has no terminal.
        self.terminal.feed(text.replace("\r\n", "\n").replace("\n", "\r\n"))
        return super().write(text)

    def rows(self) -> tuple[str, ...]:
        """The rows standing on this screen, which is what a person would have been reading."""
        return tuple(row for row in self.terminal.standing() if row)
