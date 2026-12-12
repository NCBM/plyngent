"""Which words of a command a program writes to, when it writes at all.

:mod:`~plyngent.kernel.argpaths` answers what a word *names*; this answers what the call will *do* to it, and
the two questions have different witnesses. Existence decides what a word names, and it is exactly the wrong
witness for a destination: ``install build/tool /usr/local/bin/tool`` reads as "a file that is there" and
runs, while the run destroys the file that was there. So a destination is read off the program's own grammar
instead — the last positional, every positional, the value of ``of=`` — and the answer that matters is
whether something is already at that place.

A program not in this table writes nothing here, and that is the honest default: a program whose destination
is a directory, an archive entry or a database row (``unzip``, ``tar -x``, ``sqlite3``) has no word this
module could point at, and guessing one would ask a person about a file the command is not about.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from plyngent.kernel.argpaths import on_the_machine

if TYPE_CHECKING:
    from collections.abc import Sequence


class _Where(StrEnum):
    """Where a program's destination sits among its words."""

    LAST = "last"
    """The last positional: ``cp src dst``, ``install src dst``, ``ln target link``.

    When that word is a directory the program writes *into* it, so the destinations are the sources under
    its name — which is the case an existing directory would otherwise be answered as.
    """
    EACH = "each"
    """Every positional: ``tee notes.txt also.txt``, ``truncate -s 0 a b``."""
    AFTER_SCRIPT = "after_script"
    """Every positional after the first, and only with an option that says "in place": ``sed -i 's/x/y/' f``.
    """
    OF = "of"
    """Nowhere among the positional arguments: ``dd`` names its destination as ``of=FILE``."""


@dataclass(frozen=True, slots=True)
class _Writes:
    """How one program says where it writes, and what else decides whether it does."""

    where: _Where
    needs: frozenset[str] = frozenset()
    """Options without one of which the program writes nothing: ``sed`` filters a stream until ``-i``."""
    unless: frozenset[str] = frozenset()
    """Options that make it write nothing this table names: ``install -d`` makes directories and stops."""
    target: frozenset[str] = frozenset()
    """Options that name the destination themselves, so no positional is one: ``cp -t DIR``."""


_TARGET = frozenset({"-t", "--target-directory"})

WRITERS: dict[str, _Writes] = {
    "cp": _Writes(where=_Where.LAST, target=_TARGET),
    "install": _Writes(where=_Where.LAST, unless=frozenset({"-d", "--directory"}), target=_TARGET),
    "ln": _Writes(where=_Where.LAST, unless=frozenset({"-d", "--directory"}), target=_TARGET),
    "mv": _Writes(where=_Where.LAST, target=_TARGET),
    "rsync": _Writes(where=_Where.LAST),
    "tee": _Writes(where=_Where.EACH),
    "truncate": _Writes(where=_Where.EACH),
    "dd": _Writes(where=_Where.OF),
    "sed": _Writes(where=_Where.AFTER_SCRIPT, needs=frozenset({"-i", "--in-place"})),
}
"""Programs that write a file this build can point at, by basename."""


def written(
    command: Sequence[str],
    *,
    cwd: Path,
    exempt: Sequence[Path] = (),
) -> tuple[Path, ...]:
    """The paths *command* writes, as this machine spells them, and only where something already is.

    What is already there is the whole of what this answers, because a destination nobody has made yet is
    :mod:`~plyngent.kernel.argpaths`' ``WRITE`` question and a lighter one. Furniture is exempt on the rule
    that holds everywhere in this build: a command that writes ``/dev/null`` is writing nothing.
    """
    if not command:
        return ()
    shape = WRITERS.get(Path(command[0]).name)
    given = set(command[1:])
    if shape is None or (shape.needs and not shape.needs & given) or shape.unless & given:
        return ()
    found: list[Path] = []
    for word in _destinations(command, shape, cwd=cwd):
        spelled = Path(word).expanduser()
        absolute = spelled if spelled.is_absolute() else cwd / spelled
        if on_the_machine(absolute, exempt) or not os.path.lexists(absolute):
            continue
        found.append(absolute)
    return tuple(dict.fromkeys(found))


def _destinations(command: Sequence[str], shape: _Writes, *, cwd: Path) -> tuple[str, ...]:
    """The words of *command* that name what *shape* describes, one word per file written."""
    if shape.where is _Where.OF:
        return tuple(word.removeprefix("of=") for word in command[1:] if word.startswith("of="))
    words = [word for word in command[1:] if not word.startswith("-")]
    if shape.target & set(command[1:]):
        target = _target_of(command, shape.target)
        return tuple(str(Path(target) / Path(source).name) for source in words) if target else ()
    if shape.where is _Where.EACH:
        return tuple(words)
    if shape.where is _Where.AFTER_SCRIPT:
        return tuple(words[1:])
    if not words:
        return ()
    return _into(words[-1], words[:-1], cwd=cwd)


def _into(destination: str, sources: Sequence[str], *, cwd: Path) -> tuple[str, ...]:
    """The destination as the words the program writes: itself, or a name under it when it is a directory."""
    spelled = Path(destination).expanduser()
    if not (spelled if spelled.is_absolute() else cwd / spelled).is_dir():
        return (destination,)
    return tuple(str(spelled / Path(source).name) for source in sources)


def _target_of(command: Sequence[str], options: frozenset[str]) -> str:
    """The directory named by ``-t``/``--target-directory``, which is where every source is written."""
    for index, word in enumerate(command[1:], start=1):
        for option in options:
            if word == option and index + 1 < len(command):
                return command[index + 1]
            if word.startswith(option + "="):
                return word[len(option) + 1 :]
    return ""
