"""One call's gate: where a node runs, what it may touch, and whether it has to be agreed to.

Every tool that starts a program asks the same three questions of every argv it starts, and they are asked
in the same order: the workspace resolves where the command runs and what its redirects touch, the command
policy judges the argv, and a person is asked about whatever the policy could not settle. So the gate is
one piece, and no tool carries its own copy of that paragraph: ``execute`` walks a tree of them, a tool whose
whole job is one read-only program (the vcs group) hands the same engine one node, and a live terminal
asks through :func:`agreed` too — the same question, the same table of approvals, and therefore the same
yes remembered for the rest of the host.

Nothing here reads the arguments of a call to decide how dangerous it is. What a node may do is resolved
by the workspace, which is the only place that can refuse a path; what it costs to ask is the policy's
answer, and the two are joined here because this is the only place that sees both.

The one thing read *out of* the arguments is which of them are paths at all, because a program is handed
places the call never declared: ``cat /etc/shadow`` names nothing any tool's ``roles`` table saw. That is
:mod:`~plyngent.kernel.argpaths`'s question and it is answered by the filesystem, so what comes back is
"these words name things on this machine" and never "this command looks dangerous" — the workspace then
refuses a place, exactly as it refuses a path any other tool spelled.
"""

from __future__ import annotations

import json
import shlex
import shutil
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from plyngent.kernel import script
from plyngent.kernel.access import AccessMode
from plyngent.kernel.approvals import TEXT, Approved
from plyngent.kernel.argpaths import furniture, named_paths
from plyngent.kernel.command import Allowed, DenylistHit, NeedsHuman, NeedsReview, Nudge, Verdict
from plyngent.kernel.command_decisions import CommandRule
from plyngent.kernel.command_scan import REVIEW_SAYS, Code, Reason, Review, code_of, is_interpreter, unwrap_command
from plyngent.kernel.failure import Failure
from plyngent.kernel.file_decisions import Lifetime, Scope
from plyngent.kernel.hooks import Hooks, hooks_of
from plyngent.kernel.net.policy import NEVER_ALLOWED
from plyngent.kernel.nudge import hints as nudge_hints
from plyngent.kernel.paths import display
from plyngent.kernel.process import FromFile, FromText, Permit, Refused
from plyngent.kernel.toolresult import DenialKind, Hint, denial_says, kind_of, with_plan
from plyngent.kernel.tools import lifting_hints
from plyngent.kernel.workspace import Denied, PathRefused
from plyngent.kernel.writers import written
from plyngent.wire.ask import Agreed, Confirmation, Selection, Severity, as_agreed, as_picked

if TYPE_CHECKING:
    from collections.abc import Sequence

    from plyngent.kernel.env import Env
    from plyngent.kernel.process import Execution
    from plyngent.kernel.session import Plan
    from plyngent.kernel.workspace import Workspace

FORBIDDEN_ADDRESSES: tuple[str, ...] = tuple(str(network.network_address) for network in NEVER_ALLOWED)
"""The metadata endpoints as they are written on a command line, which is where this build can see them."""


class CommandGate:
    """One call's gate: where a node runs, what it may touch, and whether it has to be agreed to.

    The approvals are kept here, and are never read back out of the command policy: the policy remembers
    programs for the life of the host, and the effect record is about *this* call.

    ``nudge`` is the same kind of field and answers one more question: whether a command whose job a tool
    already does is worth a sentence in the result. It is off for a command this program itself wrote — a
    git tool running ``git status`` has nothing to be told about ``vcs_status``.
    """

    workspace: Workspace
    env: Env
    project_scripts: bool = False
    approvals: list[str]
    nudge: Nudge
    hints: list[Hint]

    def __init__(self, workspace: Workspace, env: Env, *, nudge: Nudge | None = None) -> None:
        self.workspace = workspace
        self.env = env
        self.approvals = []
        self.nudge = workspace.config.nudge if nudge is None else nudge
        self.hints = []

    async def __call__(self, node: Execution, inherited: Path) -> Permit | Refused:
        """Where this node runs and what it may touch, or why it does not run."""
        here = node.cwd if node.cwd is not None else str(inherited)
        try:
            cwd = self.env.resolve(here, AccessMode.EXEC)
        except PathRefused as exc:
            return _refused(exc)
        if not cwd.is_dir():
            return Refused(Failure.MISSING, f"not a directory: {here}")
        try:
            sink = self.env.resolve(node.pipe, AccessMode.WRITE) if isinstance(node.pipe, str) else None
            source = self.env.resolve(node.stdin.path, AccessMode.READ) if isinstance(node.stdin, FromFile) else None
        except PathRefused as exc:
            return _refused(exc)
        for refused in (self._spelled(node, cwd), _endpoint(node.argv)):
            if refused is not None:
                return refused
        code = _code(node, self.env, cwd)
        over = _overwritten(node.argv, cwd)
        hooks = hooks_of(node.argv, self.env, cwd=cwd) if self.workspace.config.hook_review else None
        extra = tuple(Reason(Review.OVERWRITE, display(one, root=cwd)) for one in over)
        shown = "\n\n".join(part for part in (code.text, _contents(over, self.env, cwd=cwd)) if part)
        if over:
            # What is shown is more than the code then — a file about to be replaced — so it is not one
            # language any more, and no position on the command line says where the whole of it came from.
            code = Code(text=shown, language="")
        self._suggest(node.argv)
        key = _project_key(self.env, node, cwd, code) if self.project_scripts and not extra and hooks is None else ""
        refused = await self._allowed(node.argv, code=code, hooks=hooks, extra=extra, key=key)
        if refused is None and key and _project_key(self.env, node, cwd, _code(node, self.env, cwd)) != key:
            return Refused(Failure.DENIED, "The project script changed during review", denial=DenialKind.RULE)
        return refused or Permit(cwd=cwd, sink=sink, source=source)

    def _spelled(self, node: Execution, cwd: Path) -> Refused | None:
        """The paths this node's own argv names, refused before anything is asked about the program.

        A command's arguments are the one place a path reaches the machine without a tool's ``roles``
        table having named it, so what a word names is settled here
        (:mod:`~plyngent.kernel.argpaths`) — and settled before the program question, because "this is
        not a path this workspace may touch" is not something a yes to the program could answer.

        The denylist is matched on the word as written, before the filesystem is asked anything: a
        pattern names a place, and a place is what somebody may be about to create.
        """
        for named in named_paths(node.argv, cwd=cwd, exempt=furniture()):
            matched = self.workspace.denied_by(Path(named.path))
            if matched is not None:
                return _refused(Denied(Path(named.path), matched))
            if named.need is None:
                continue
            try:
                _ = self.env.resolve(named.path, named.need)
            except PathRefused as exc:
                return _refused(exc)
        return None

    def _suggest(self, argv: list[str]) -> None:
        """Keep the sentence this command earns, once per tool, however many of them a tree runs.

        Per tool and not per node: a tree that runs ``cat`` twenty times is one thing to learn and not
        twenty, and the first of them is the one quoted. That is what makes the sentence a reminder rather
        than noise.

        Read off the command line and not off the code a question was shown: a suggestion about
        ``sh script.sh`` is about the file it names, and that file's text is the shell's business.
        """
        if self.nudge is Nudge.OFF:
            return
        named = {hint.tool for hint in self.hints}
        for hint in nudge_hints(argv):
            if hint.tool not in named:
                self.hints.append(hint)

    async def _allowed(
        self, argv: list[str], *, code: Code, key: str, hooks: Hooks | None = None, extra: tuple[Reason, ...] = ()
    ) -> Refused | None:
        """Whether this argv may run — from the policy, and from the human when the policy asks."""
        asked = await agreed(self.env, argv, script_key=key, code=code, hooks=hooks, extra=extra)
        if isinstance(asked, Refused):
            return asked
        self.approvals.extend(asked)
        return None


def _overwritten(argv: list[str], cwd: Path) -> tuple[Path, ...]:
    """The files this argv writes over, in the order it writes them.

    Read off the program's own grammar (:mod:`~plyngent.kernel.writers`), and not off the arguments'
    shape, because the one word this build has to notice is the one that already names something: a
    destination nobody has made is the lighter ``WRITE`` question, and a destination that is there is the
    file whose contents are about to be gone.
    """
    return written(unwrap_command(argv).command, cwd=cwd, exempt=furniture())


def _contents(paths: Sequence[Path], env: Env, *, cwd: Path) -> str:
    """What is in the files *paths* now, each under its own name, for a person to read before it is replaced."""
    blocks: list[str] = []
    for path in paths:
        absolute = path if path.is_absolute() else cwd / path
        try:
            raw = env.resolve(absolute, AccessMode.READ).read_bytes()
        except PathRefused, OSError:
            continue
        named = display(absolute, root=cwd)
        if b"\0" in raw[:8192]:
            blocks.append(f"# {named} (a compiled file, not shown)")
            continue
        blocks.append(f"# {named} (what is there now)\n{raw.decode('utf-8', 'replace').rstrip()}")
    return "\n\n".join(blocks)


def _endpoint(argv: Sequence[str]) -> Refused | None:
    """The addresses no person's yes reaches, refused before the command is ever put to one.

    The cloud metadata endpoints answer about the machine itself, so they are the
    one class of destination this build does not ask about at all — the same rule
    :mod:`~plyngent.kernel.net.policy` holds a tool to, applied to a word on a command line. It is matched
    as text, because the token is where the address is: nothing here resolves a name, and a name resolved
    later by the program is out of reach of both.
    """
    for token in argv:
        for address in FORBIDDEN_ADDRESSES:
            if address in token:
                return Refused(
                    Failure.DENIED,
                    f"{token} names {address}, which this build never contacts",
                    denial=DenialKind.NEVER_ALLOWED,
                )
    return None


def _code(node: Execution, env: Env, cwd: Path) -> Code:
    """The text this node is about to run, when its own command line says it runs text.

    One answer for every way a program is handed a program: the code on an interpreter's line, the file it
    names, the file its input comes from, the module it finds on its own path, and the script the command
    *is* when it is named by a path (``./build.sh``). A node whose command line this build cannot read
    answers with nothing — the question about that one says so itself
    (:func:`~plyngent.kernel.command_scan.code_of`).
    """
    scan = unwrap_command(node.argv)
    if not is_interpreter(scan.base):
        return _script(scan.command[0], env, cwd=cwd) if "/" in scan.command[0] else Code()
    code = code_of(scan.command)
    if code.text or code.says:
        return code
    if code.path:
        return _script(code.path, env, cwd=cwd, language=code.language)
    match node.stdin:
        case FromText(text=text):
            return Code(text=text, language=code.language)
        case FromFile(path=path):
            return _script(path, env, cwd=None, language=code.language)
        case _:
            return Code()


def _script(path: str, env: Env, *, cwd: Path | None, language: str = "") -> Code:
    """One script as the text it holds, or what the question says in its place.

    Read through the workspace, which is the only place that may refuse a path: a script outside the
    workspace is a file this build will not open, and a question that showed nothing would be asking
    somebody to allow a program nobody can read. A file with a null byte in it is a compiled program, and
    the question says that.
    """
    spelled = path if cwd is None else str(cwd / path)
    try:
        where = env.resolve(spelled, AccessMode.READ)
    except PathRefused:
        return Code(says=f"its script {path} is not one this workspace may read, so its code is not here")
    try:
        raw = where.read_bytes()
    except OSError:
        return Code(says=f"its script {path} could not be read")
    if b"\0" in raw[:8192]:
        return Code(says=f"{path} is a compiled program, so its code is not here")
    return Code(text=raw.decode("utf-8", "replace"), language=language)


def _project_key(env: Env, node: Execution, cwd: Path, code: Code) -> str:
    names = env.workspace.config.project_scripts
    if not names or env.plan.on or node.env or node.stdin or node.pipe or not code.text:
        return ""
    argv = node.argv[2:] if node.argv[:2] == ["pdm", "run"] else node.argv
    if not argv[1:] or code.language != "python" or code_of(argv).path != argv[1]:
        return ""
    path = cwd / argv[1]
    root = env.workspace.root
    if not path.is_relative_to(root) or path.relative_to(root).as_posix() not in names:
        return ""
    if path.resolve() != path or not path.is_file() or "\ufffd" in code.text:
        return ""
    identity = [str(cwd), node.argv, shutil.which(node.argv[0]), code.text]
    digest = sha256(json.dumps(identity).encode()).hexdigest()
    return f"script:{path.name}:{digest}"


async def agreed(
    env: Env,
    argv: list[str],
    *,
    where: str = "",
    script_key: str = "",
    code: Code | None = None,
    hooks: Hooks | None = None,
    extra: tuple[Reason, ...] = (),
) -> Refused | tuple[str, ...]:
    """Ask whatever this argv needs a person's yes for, and answer the programs a yes may be kept for.

    One question for a command the denylist names — asked entry by entry, because that is what a yes
    is remembered by — and one question for a command this build cannot answer for, which is asked every
    time because nothing about it is certain enough to keep. When both hold there is one question and no
    memory: a yes to a program whose name is a guess is not a yes to that program.

    ``where`` is what the call is doing it in — ``"on a terminal"`` — because the same argv is a different
    question when it is about to own a screen. ``code`` is the text that is about to run, when the caller
    could find it: a tree's node knows its own input and its own directory, and a caller that hands
    nothing here still gets the code an interpreter carries on its line.

    A child conversation is a conversation with nobody behind it: the answers a person gave this one are
    kept by the scope they were given for, so a decision about this session is not a decision about a
    child, and a decision about the workspace is.

    Plan mode changes two things and neither is which commands are asked about: a program the scanner
    proved is read-only still runs unasked, and what a yes answers is not kept — the mode says every
    write is put to a person, so a program agreed to once is asked about again for the next one.
    """
    plan = env.plan
    verdict = env.workspace.commands.verdict(argv)
    unread = hooks if hooks is not None and not env.workspace.commands.trusted(hooks.key) else None
    reasons = (*((Reason(Review.HOOK, _hook_detail(unread)),) if unread is not None else ()), *extra)
    if reasons:
        verdict = _with_reasons(verdict, reasons)
    if isinstance(verdict, Allowed):
        return ()
    if isinstance(verdict, NeedsReview) or verdict.reasons:
        about = Code(text=unread.text) if unread is not None else code or code_of(unwrap_command(argv).command)
        if not about.text and code is not None:
            about = code
        title, block, language = _review(argv, verdict, where=where, code=about)
        if (
            script_key
            and isinstance(verdict, NeedsReview)
            and [r.kind for r in verdict.reasons] == [Review.INTERPRETER]
        ):
            hit = DenylistHit(entry=script_key, program=script_key)
            return await _project_review(env, hit, title, block, language)
        answer = await _asked(
            env,
            title,
            text=block,
            language=language,
            plan=plan,
        )
        if not answer.accepted:
            return _refusal(answer, about=f"running {_spelled(argv, about)}", plan=plan.on)
        if unread is not None and not plan.on and not isinstance(verdict, NeedsHuman):
            env.workspace.commands.trust(unread.key)
            # Written down where the rest of what this tree agreed to lives: a hook read once is not read
            # again by the next process, and a hook edited since hashes differently and is read again here.
            await env.remember(Approved(scope=TEXT, subject=(unread.key,), severity=Severity.DANGER))
        return ()
    remembered: list[str] = []
    for hit in verdict.hits:
        got = await _denylisted_program(env, hit, where=where, plan=plan)
        if isinstance(got, Refused):
            return got
        remembered.append(got)
    return tuple(remembered)


async def _denylisted_program(env: Env, hit: DenylistHit, *, where: str, plan: Plan) -> str | Refused:
    """The key one denylisted program runs under, or why it does not run."""
    name = hit.key
    state = env.workspace.command_decisions.decide(env.session_key, name)
    scope = script.current.get()
    if state is None and scope is not None and hit.kept:
        state = scope.commands.get(name)
    if state is True:
        return name
    if state is False:
        return Refused(Failure.DENIED, f"a decision refuses {name!r} here", denial=DenialKind.HUMAN)
    answer = await _denylisted(env, hit, where=where, plan=plan)
    if answer.accepted:
        return name
    return _refusal(answer, about=f"running {name!r}", plan=plan.on)


def _hook_detail(hooks: Hooks) -> str:
    """What the hook question is about, named as the files a person can go and read."""
    return ", ".join(f".git/hooks/{name}" for name in hooks.names)


def _with_reasons(verdict: Verdict, reasons: tuple[Reason, ...]) -> NeedsHuman | NeedsReview:
    """*verdict* with *reasons* beside whatever it already said.

    A reason goes beside the others: a command can be denylisted, unreadable and
    about to write over a file, and one question is one question. None of them survives into the denylist
    branch's memory, which keeps none — the fingerprint of a hook is remembered only when the hook was the
    whole of what was asked.
    """
    if isinstance(verdict, NeedsHuman):
        return NeedsHuman(verdict.hits, (*verdict.reasons, *reasons))
    if isinstance(verdict, NeedsReview):
        return NeedsReview((*verdict.reasons, *reasons))
    return NeedsReview(reasons)


async def _asked(env: Env, prompt: str, *, plan: Plan, text: str = "", language: str = "") -> Agreed:
    """Put one question to a person, at the level a program is, and answer what they said.

    The level is the heaviest either way: a program is the thing this build is most careful about. Plan
    mode puts a deadline of its own on the question, because a run nobody is watching must not wait
    forever, and the question says here what that deadline means: nobody answering is not permission to
    run a program.

    ``language`` is what the text is written in, said because this is the side that knows: it came from the
    family of interpreter the command names, and a client that paints the text is not the side that does.
    """
    clock = plan.wait_edit_seconds if plan.on else None
    question = Confirmation(
        prompt=prompt,
        severity=Severity.DANGER,
        executable_code=text,
        language=language,
        timeout=clock,
        timeout_default=None if clock is None else False,
    )
    return as_agreed(await env.ask(question, at="gate"))


PROMPT_COMMAND_LIMIT = 160

PLACEHOLDER = "<script>"
"""What a question puts where a command line carries a program of its own.

A sentence on a screen names the command; a ``python -c`` line names a program of arbitrary length, and the
person reads it below the question as the block it is. The text is kept out of the sentence because a
sentence is a line, and because the block below is where it can be read whole.
"""


def _spelled(argv: Sequence[str], code: Code) -> str:
    """The command line as a question says it, with an interpreter's own program left to the block below.

    ``spelled_at`` counts into the command with its wrappers taken off (``sudo``, ``env`` and the like), so
    the same walk answers where the program sits on the line the question is about. It sits at the tail of
    that argument either way — alone after ``-c``, or written on after it — and what stays is the option.
    A code that came from a file, from a node's input or from somewhere else says nothing about this line
    and leaves it whole.
    """
    if not code.spelled_at:
        return shlex.join(argv)
    at = len(argv) - len(unwrap_command(argv).command) + code.spelled_at
    if at >= len(argv) or not argv[at].endswith(code.text):
        return shlex.join(argv)
    kept = argv[at][: len(argv[at]) - len(code.text)]
    return shlex.join([*argv[:at], f"{kept}{PLACEHOLDER}", *argv[at + 1 :]])


async def _project_review(
    env: Env, hit: DenylistHit, title: str, block: str, language: str
) -> Refused | tuple[str, ...]:
    state = env.workspace.command_decisions.decide(env.session_key, hit.key)
    scope = script.current.get()
    if state is None and scope is not None:
        state = scope.commands.get(hit.key)
    if state is None:
        answer = await _choose(env, hit, title, text=block, language=language)
        if not answer.accepted:
            return _refusal(answer, about=title)
    elif not state:
        return Refused(Failure.DENIED, "A decision refuses this script", denial=DenialKind.HUMAN)
    return (hit.key,)


async def _denylisted(env: Env, hit: DenylistHit, *, where: str, plan: Plan) -> Agreed:
    """Put one denylisted program to a person, and keep the answer where that answer says to keep it."""
    place = f" {where}" if where else ""
    shown = f"Run {hit.key!r}{place}? it is on the command denylist"
    if plan.on:
        return as_agreed(await _asked(env, shown, plan=plan))

    return await _choose(env, hit, shown)


async def _choose(env: Env, hit: DenylistHit, shown: str, *, text: str = "", language: str = "") -> Agreed:
    scopes = {"this session": Lifetime.SESSION, "this workspace": Lifetime.WORKSPACE}
    if hit.kept:
        scopes = {"this run": Lifetime.RUN, **scopes}
        if script.current.get() is not None:
            scopes = {"this script": Lifetime.SCRIPT, **scopes}
    choices: dict[str, tuple[Lifetime | None, bool]] = {"Deny once": (None, False), "Allow once": (None, True)}
    for label, lifetime in scopes.items():
        choices[f"Deny for {label}"] = (lifetime, False)
        if hit.kept:
            choices[f"Allow for {label}"] = (lifetime, True)
    question = Selection(
        prompt=shown, options=tuple(choices), severity=Severity.DANGER, executable_code=text, language=language
    )
    picked = as_picked(await env.ask(question, at="gate"))
    choice = picked.value
    lifetime, accepted = choices.get(choice or "", (None, False))
    program = script.current.get()
    if lifetime is Lifetime.SCRIPT and program is not None:
        program.commands[hit.key] = accepted
    elif lifetime is not None:
        scope = Scope(lifetime, env.session_key if lifetime is Lifetime.SESSION else "current")
        rule = CommandRule(scope, hit.key, accepted)
        if lifetime is not Lifetime.RUN:
            await env.remember(env.workspace.command_decisions.row(rule))
        env.workspace.command_decisions.record(rule)
    return Agreed(accepted=accepted, by=picked.by)


def _review(argv: list[str], verdict: NeedsHuman | NeedsReview, *, where: str, code: Code) -> tuple[str, str, str]:
    """The question about a whole command line, saying what could not be judged and what else is on it."""
    place = f" {where}" if where else ""
    says = "; ".join(_reason_says(reason, code) for reason in verdict.reasons)
    if not isinstance(verdict, NeedsReview):
        says = f"{says} — and {', '.join(map(repr, verdict.keys))} is on the command denylist"
    command = _spelled(argv, code)
    if len(command) <= PROMPT_COMMAND_LIMIT and "\n" not in command:
        return f"Run {command}{place}? {says}", code.text, code.language
    title = f"Run the command below{place}? {says}"
    if code.text and not code.spelled_at:
        return title, f"{command}\n\n{code.text}", ""
    return title, shlex.join(argv), "sh"


def _reason_says(reason: Reason, code: Code) -> str:
    """One reason, with what the question says about the code that will run or about not having it.

    An interpreter's sentence no longer says this build does not read the code. Either the code travels in
    the question, and the sentence points at it, or the reason's own quote of it is all there is; and when
    the code is a module or a file this build will not open, the question says that.
    """
    if reason.kind is Review.OVERWRITE:
        said = REVIEW_SAYS[reason.kind].format(about=reason.detail or "this call")
        return f"{said}, and what is there now is below" if code.text else reason.says()
    if reason.kind not in {Review.INTERPRETER, Review.SCRIPT, Review.HOOK}:
        return reason.says()
    said = REVIEW_SAYS[reason.kind].format(about=reason.detail or "this call")
    if code.text:
        return f"{said}, and its code is below"
    return f"{said}, and {code.says}" if code.says else reason.says()


def _refusal(answer: Agreed, *, about: str, plan: bool = False) -> Refused:
    """A no, as the engine's refusal: the answer's author is the kind of denial, and nothing ran."""
    kind = kind_of(answer)
    said = with_plan(denial_says(kind, about=about, policy=answer.policy), plan=plan)
    return Refused(Failure.DENIED, said, denial=kind)


def _refused(exc: PathRefused) -> Refused:
    """A path refusal as the engine's answer: the denylist is final, a missing grant is not."""
    final = isinstance(exc, Denied)
    return Refused(
        Failure.DENIED if final else Failure.BLOCKED,
        str(exc),
        lifting_hints(exc),
        denial=DenialKind.NEVER_ALLOWED if final else None,
    )
