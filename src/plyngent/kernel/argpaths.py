"""The paths a command line spells out, judged by what this machine actually has.

A program's own arguments are the one place a path reaches the filesystem without passing a tool's
``roles`` table: nothing in ``execute``'s declaration says that ``/etc/shadow`` is a path, because it
is not an argument of *this* tool — it is an argument of the program about to run. So a command could
name anything while every tool that declares its paths refused to. The program's own word is one of them
once it carries a separator, because ``./x`` and ``/tmp/x`` are handed to a loader as paths.

The question asked here is narrow and exact: **does this word name something this machine has?** Not
"does it look like a path". Shape rules have to be taught what a URL is, what a format string is, what
a ``sed`` script is, what a placeholder is, and each of those is a rule a program will eventually
disagree with. Existence is the same question the program asks when it opens the file, so a word that
resolves to a real file *is* that file, and a word that resolves to nothing is a pattern, a format, a
version, or a URL.

An output file is the one thing that is not there yet, so its directory is asked instead: a word whose
own path is absent and whose parent is a real directory is a destination. The mode a refusal carries is
read off that same answer (``READ`` for a thing that is there, ``WRITE`` for one that is not), so
nothing about this module is a guess about intent.

What is left is the machine's own furniture. ``/bin/sh``, ``/usr/lib/...`` and ``/dev/null`` are real
files outside every workspace, and asking a person about them would be asking about the operating
system: they are exempt by root, computed from ``PATH`` and a short list of prefixes, and that list is
about *this machine*, and about no program. ``/etc`` is deliberately not on it: ``/etc/hosts``
is one grant away, and ``/etc/shadow`` is the reason this file exists.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from plyngent.kernel.access import AccessMode

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SYSTEM_PREFIXES: tuple[str, ...] = (
    "/bin",
    "/dev",
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/nix",
    "/proc",
    "/sbin",
    "/snap",
    "/sys",
    "/usr",
)
"""Where an operating system keeps the things a program cannot run without.

A prefix and not a list of files: what is exempt is the part of the machine that is the same on every
invocation, and ``/etc`` is the line that is deliberately drawn outside it.
"""

FURNISHING_VARIABLES: tuple[str, ...] = ("PATH", "LD_LIBRARY_PATH")
"""The environment names whose entries are places programs live, so they are the machine's furniture."""

SEPARATORS: tuple[str, ...] = ("/", "\\") if os.name == "nt" else ("/",)
"""What glues a path to the rest of a word: a backslash only where Windows reads it as one."""


@dataclass(frozen=True, slots=True)
class Named:
    """One word of a command line, read as a path: what it spelled, and what the machine makes of it.

    ``path`` is the word with the node's directory applied, so resolving it is the same question the
    program will ask. ``need`` is :attr:`~plyngent.kernel.access.AccessMode.READ` for a thing that is
    there, ``WRITE`` for a destination that is not yet, and ``None`` for a word this machine has nothing
    to say about — a pattern, a format, a name that will be created later by something else.

    A word with no answer here is still worth carrying: the denylist names places, so a
    destination nobody has made yet is exactly the kind of place a policy is written about.
    """

    path: str
    need: AccessMode | None


def furniture(environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """The roots a path may be under without being anybody's business.

    The process's own ``PATH`` and loader paths are read because a program a person installed lives
    where this machine says programs live; the fixed prefixes cover what is under no such variable.
    ``environ`` is there for a caller that runs a node with an environment of its own.
    """
    around = os.environ if environ is None else environ
    roots = {Path(prefix) for prefix in SYSTEM_PREFIXES}
    for name in FURNISHING_VARIABLES:
        for entry in around.get(name, "").split(os.pathsep):
            if entry and Path(entry).is_absolute():
                roots.add(Path(entry))
    return tuple(sorted(roots))


def on_the_machine(path: Path, exempt: Sequence[Path]) -> bool:
    """Whether *path*, as this machine would reach it, is under one of *exempt*'s roots.

    The real path is what is judged, and not the spelling: ``/dev/stdout`` is the machine's furniture
    because of where it lands, and a link standing in a furniture directory and pointing out of it is
    not furniture at all.
    """
    real = Path(os.path.realpath(path))
    return any(real == root or real.is_relative_to(root) for root in exempt)


def spellings(word: str) -> tuple[str, ...]:
    """The path one word of a command line could name, or nothing when it cannot name one.

    Three shapes carry a path and each hides it differently: a bare word is the path, ``--option=path``
    keeps it after the ``=``, and ``-o/path`` glues it to the letter. A URL and ``-`` are not paths, and
    a word with no separator and no leading ``.`` or ``~`` is a name inside the directory it runs in.
    """
    if word == "-" or "://" in word:
        return ()
    if word.startswith("--"):
        _head, equals, value = word.partition("=")
        return (value,) if equals and value else ()
    if word.startswith("-"):
        cuts = [index for sep in SEPARATORS if (index := word.find(sep)) > 0]
        if not cuts:
            return ()
        cut = min(cuts)
        # A drive letter right before the separator belongs to the path, not to the switch.
        head = word[:cut]
        if os.name == "nt" and head[-2:-1].isalpha() and head.endswith(":"):
            cut -= 2
        return (word[cut:],)
    if word.startswith((".", "~")) or any(sep in word for sep in SEPARATORS):
        return (word,)
    return ()


def named_paths(
    argv: Sequence[str],
    *,
    cwd: Path,
    exempt: Sequence[Path] = (),
) -> tuple[Named, ...]:
    """The words of *argv* after the program that name, or could name, a path on this machine.

    ``cwd`` is where the node runs, so a relative word is answered as the program would answer it.

    A program is looked up on ``PATH`` and is the command policy's question — but only while its name has
    no separator in it. ``./x``, ``../elsewhere/x`` and ``/tmp/x`` are taken by the loader as paths, so
    those are read here with :attr:`~plyngent.kernel.access.AccessMode.EXEC`: what a program may be is
    still not this module's business, and *where it comes from* is.

    A word is carried whether or not something is there: what the machine has decides its ``need``, and
    what a policy says about a place decides whether it matters. Only a word that cannot be a path at all
    (:func:`spellings`) is dropped.
    """
    found: list[Named] = []
    seen: set[str] = set()
    for index, word in enumerate(argv):
        beginning = index == 0
        for spelling in spellings(word):
            target = Path(spelling).expanduser()
            absolute = target if target.is_absolute() else cwd / target
            spelled = str(absolute)
            if spelled in seen:
                continue
            seen.add(spelled)
            if on_the_machine(absolute, exempt):
                continue
            if os.path.lexists(absolute):
                found.append(Named(spelled, AccessMode.EXEC if beginning else AccessMode.READ))
            elif beginning:
                found.append(Named(spelled, None))
            elif absolute.parent.is_dir():
                found.append(Named(spelled, AccessMode.WRITE))
            else:
                found.append(Named(spelled, None))
    return tuple(found)
