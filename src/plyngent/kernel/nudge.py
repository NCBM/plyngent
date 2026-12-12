"""A command that has a tool of this program: which one, and what a model could do instead.

A model that runs ``cat`` is not doing anything wrong — it is doing something this program can do better,
in a shape the conversation can read, with the answer counted and the file recorded. So the sentence is a
suggestion about the next call and not a judgement about this one, which is why nothing here refuses
anything: what a command may do is still the policy's answer and a person's.

Four limits are deliberate.

* **Only what is known.** A row exists for a program whose replacement takes the same intent, and not for
  one that merely looks similar: ``grep -P`` reads a dialect ``search`` does not, ``find -newer`` has no
  equivalent at all, and ``git commit`` has nothing to point at. So a hint says *that there is a tool*, and
  promises nothing about the arguments carrying over — a claim that would be a sentence a model could
  follow and fail.
* **Only the outer program.** What a command runs from inside its own arguments is judged by the denylist
  and by the review reasons, which are their own answers; naming a reader in place of ``find … -exec``
  would be advice about the wrong half of the command.
* **Only a command line.** A loop, a branch or shell state has no argv form, and ``execute`` runs exactly
  one program, so a line the shell would have to read is never answered with ``execute``.
* **Only tools this session has.** A hint naming a tool nobody was shown cannot be taken, which is what
  the executor's reachability rewrite handles; that is why the ``why`` here has to read well when the tool
  named in it has been replaced by a group.
"""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING

from plyngent.kernel.command_scan import Code, code_of, git_subcommand, is_a_command_line, unwrap_command

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from plyngent.kernel.toolresult import Hint

EXECUTE = "execute"
"""What runs one program, named as a string: the tool that carries this module imports it, and a name
written in two modules that import each other is a cycle rather than a second copy of a fact.
"""

TOOLSCRIPT = "run_toolscript"
"""What runs a program of this program's own making: Python, where every tool is a function and
:meth:`~plyngent.kernel.env.Env.dispatch` lets that program call :data:`EXECUTE` as one of them.

That is what makes it the answer to a shell *program*: a loop in ``sh`` becomes a loop in Python whose body
is one call per turn, and every one of those calls is judged on its own — which a whole ``sh -c`` line was
not.
"""

_TOOLS: Mapping[str, str] = {
    "basename": "read",
    "cat": "read",
    "cp": "copy_path",
    "grep": "search",
    "head": "read",
    "ls": "listdir",
    "mkdir": "create_directory",
    "mv": "move_path",
    "rg": "search",
    "rm": "delete_path",
    "rmdir": "delete_path",
    "tail": "read",
}
"""Programs whose whole use is one tool's job, by basename.

Nothing here covers a program whose replacement reads a different language (``awk``, ``sed`` without
``-i``), the copiers that name two places at once, or a writer that says more than the command did:
``touch`` creates an empty file only if there is none, and ``write_file`` always writes, so it is left out
rather than offered as an equivalent. ``curl`` is the one program whose hint is a shape rather than a name
(:func:`_curl`): one URL and no option that changes what the request is, and it is the tool's one request.
"""

_CURL_QUIET: frozenset[str] = frozenset({"-s", "-S", "--compressed", "--show-error", "--silent"})
"""The only curl options a hint survives: they change how the answer is reported, and nothing else.

Anything else is a request this tool cannot make — a body, an upload, a range, a proxy, a cookie jar, a file
written beside it — and a hint that promised ``client_fetch`` would be advice that does not carry over.
"""

_GIT: Mapping[str, str] = {
    "branch": "vcs_branch",
    "diff": "vcs_diff",
    "log": "vcs_log",
    "status": "vcs_status",
}
"""The git questions this program answers for itself. A subcommand that is not here — ``commit``,
``push``, ``rebase`` — has no tool, so a hint about it would be advice nobody can take.
"""

_SED_IN_PLACE: frozenset[str] = frozenset({"-i", "--in-place"})
"""``sed`` rewrites a file only with one of these; without them it filters a stream, which is not a file
call at all.
"""

_SHELLS: frozenset[str] = frozenset({"ash", "bash", "csh", "dash", "fish", "ksh", "mksh", "sh", "tcsh", "zsh"})
"""The interpreters that read shell *scripts*.

They are the ones whose code may be a shell program rather than a command line, which is the only
distinction this module draws: a language with no shell syntax in it is not something this build answers
with a different tool.
"""


def better_tool(argv: Sequence[str]) -> tuple[str, ...]:
    """The tools that would do what this command line does, in the order worth naming.

    Empty is the ordinary answer: nothing is said about a command this program has no answer for.
    """
    scan = unwrap_command(argv)
    base = scan.base
    if base in _SHELLS:
        return _shell(code_of(scan.command))
    if base == "git":
        return _git(scan.command)
    if base == "find":
        return ("glob_paths",)
    if base == "curl":
        return _curl(scan.command)
    if base == "sed":
        return ("edit_replace",) if _SED_IN_PLACE & set(scan.command[1:]) else ()
    named = _TOOLS.get(base)
    return (named,) if named is not None else ()


def _curl(command: Sequence[str]) -> tuple[str, ...]:
    """The tool a curl command has, when the command is one request and nothing else.

    ``curl URL`` is a GET of one address, which is what ``client_fetch`` does and what its refusal or its
    grant is written for. Every other curl is a different program: a body, an upload, a range, a proxy, a
    cookie jar, a file written beside the answer. So the hint is offered for the shape, and this reads the
    shape off the argv — one word that is a URL, and options that only quiet the report.
    """
    urls = [token for token in command[1:] if not token.startswith("-")]
    if len(urls) != 1 or "://" not in urls[0] or _options(command) - _CURL_QUIET:
        return ()
    return ("client_fetch",)


def _options(command: Sequence[str]) -> set[str]:
    """The options on a command, with a bundle of short ones spelled out one letter at a time."""
    found: set[str] = set()
    for token in command[1:]:
        if not token.startswith("-"):
            continue
        name = token.split("=", 1)[0]
        letters = name[1:]
        if name.startswith("--") or not letters[1:]:
            found.add(name)
        else:
            found.update(f"-{char}" for char in letters)
    return found


def _shell(code: Code) -> tuple[str, ...]:
    """What a shell could have been instead, read off where it takes its program from.

    A script named as a file is a file this program can run, and its contents are not Python, so
    :data:`TOOLSCRIPT` is not an answer about it — that is the whole reason the two are told apart. A
    command line given as text is the other way round: ``execute`` takes it when its words are already
    words, and only a program takes a loop. Nothing is said about a shell whose program this build could
    not find — a module, an option it does not know, a program on its own input — because a suggestion made
    without reading the text would be a guess.
    """
    if code.says or code.stdin:
        return ()
    if code.path:
        return (EXECUTE,)
    if is_a_command_line(code.text):
        return (EXECUTE, TOOLSCRIPT)
    return (TOOLSCRIPT,)


def _git(command: Sequence[str]) -> tuple[str, ...]:
    """The tool a git subcommand has, read past git's own global options."""
    parsed = git_subcommand(command)
    if parsed is None:
        return ()
    named = _GIT.get(parsed[0])
    return (named,) if named is not None else ()


def hints(argv: Sequence[str]) -> tuple[Hint, ...]:
    """The suggestion for one command, as the parts a result carries: empty when there is nothing to say.

    Each hint quotes the command it is about, because a call runs a tree of them and a sentence that did
    not say which one would be advice about a command the model has already forgotten. Nothing is claimed
    about the arguments: what a tool takes is its own schema, which the model can read.
    """
    from plyngent.kernel.toolresult import Hint

    said = shlex.join(argv)
    return tuple(Hint(tool=tool, why=f"{said} is what {tool} does") for tool in better_tool(argv))
