"""What this frontend keeps of its own: the pair a person chose last, and the two tables about its screen.

Both kinds of fact are the client's. A route is a name in the kernel's file, and a model is a
conversation's own choice; what is left for a *frontend* is which of a route's models the person picked
last time, so a run does not ask the same question every morning. The two tables are of that same kind —
how much of a thought a screen draws, and when a question nobody is sitting in front of is also said
somewhere else.

**The kernel's file is read whole by the kernel.** A table nothing in the kernel reads has no place in it,
because a file that states something the program ignores is a file whose typo nobody can see: the one place
a person writes down what this program is, and every line of it answered. ``[display]`` and ``[notify]``
answer what a client does with a screen, so they live here, and the kernel's file refuses them as the
unknown keys they would be there. Nothing here can describe a route or an endpoint: the pair is a choice
somebody made, and the two tables are words about a screen.

It sits beside the marks and the history, in this program's own data directory: it is the same kind of
fact as those two — this frontend's own.

Two readers, and they answer different questions. :func:`read` is what a client remembers, and it forgives
everything for the reason a convenience does. :func:`load` is what a run starts with: a table this build
does not understand is refused there, with the file's own path in the sentence, because a program that
will not start is a program that says why.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from importlib.util import find_spec
from typing import TYPE_CHECKING, cast, get_args

import tomlkit
from platformdirs import user_data_path
from tomlkit.exceptions import ParseError

from plyngent.cli.render import DEFAULT_THOUGHTS, Thoughts

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

NAME = "profile.toml"
"""The file's name, in the directory this program keeps its own things in."""

LAST = "last"
"""The table the pair is written under. One name: a person chooses in the
conversation in front of them, and the last choice is the one that is worth remembering.
"""

DISPLAY = "display"
"""How much of a model's thinking this client's screen draws — the one table about a screen."""

NOTIFY = "notify"
"""When a question nobody is sitting in front of is also said out loud elsewhere."""

THOUGHTS_WORDS: frozenset[str] = frozenset(get_args(getattr(Thoughts, "__value__", Thoughts)))
"""The three words a screen answers to, read from the type the renderer branches on so that a name in a
file and a branch on a screen cannot drift apart. ``__value__`` is what a ``type`` alias keeps its literal
in, and the alias itself is the fallback for a name that is one.
"""

NOTIFY_MODULE = "desktop_notifier"
"""The module the ``notify`` extra installs. Asking for notifications where it is absent is refused where
this file is read: a program that was told to announce and cannot would be lying about itself at the start.
"""

DEFAULT_NOTIFY_GRACE = 10.0
"""How long a question waits at the prompt before it is also said out loud, and how soon a second one may
follow. Both are seconds, and both are what a client nobody configured gets.
"""
DEFAULT_NOTIFY_INTERVAL = 30.0


class ProfileError(Exception):
    """A profile this program will not start with, worded as what is wrong with it.

    The sentence carries the file's own path, for the reason every refusal does: a person edits a file by
    looking at it, and "``[display].thoughts`` is ``'las5'``" is only a sentence about the file it names.
    """


@dataclass(frozen=True, slots=True)
class Notify:
    """``[notify]`` as the three answers a frontend needs, with the tri-state kept.

    ``enabled`` is not resolved where the file is read, because "whatever this build can do" is a fact
    about the surface a client puts a question on, and the client is the half that has one.
    """

    enabled: bool | None = None
    grace_seconds: float = DEFAULT_NOTIFY_GRACE
    min_interval_seconds: float = DEFAULT_NOTIFY_INTERVAL


@dataclass(frozen=True, slots=True)
class Profile:
    """Everything this client's own file says: the pair it remembers, and the two tables about its screen.

    Both strings empty is "nothing has been chosen yet", which is the state of a first run and of a file
    nobody could read — one state, because the client does the same thing either way.
    """

    route: str = ""
    model: str = ""
    thoughts: Thoughts = DEFAULT_THOUGHTS
    notify: Notify = field(default_factory=Notify)


def default_path() -> Path:
    """Where this program's own memory lives: the directory its marks and history are in."""
    return user_data_path("plyngent") / NAME


def read(path: Path) -> Profile:
    """The whole file this frontend keeps, or nothing — a file it cannot use is nothing remembered.

    Forgiving on purpose, and for the reason every setting in the kernel is: a profile is a convenience,
    and a run that refused to start because this little file was half-written would be a run held hostage
    by its own memory. :func:`load` is the half that says why instead.
    """
    try:
        return _parsed(tomllib.loads(path.read_text(encoding="utf-8")), path)
    except OSError, ValueError, ProfileError:
        return Profile()


def load(path: Path) -> Profile:
    """The whole file, with a table this build does not understand refused: what a run starts with.

    A missing file is nothing configured, which is a first run. A file that is there and wrong is a
    sentence, because the two tables decide how this client behaves for the whole session and a typo in
    one of them is invisible on a screen that goes on working.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Profile()
    except OSError as exc:
        msg = f"{path}: {exc}"
        raise ProfileError(msg) from exc
    try:
        document = tomllib.loads(text)
    except ValueError as exc:
        msg = f"{path}: {exc}"
        raise ProfileError(msg) from exc
    return _parsed(document, path)


def write(path: Path, *, route: str, model: str) -> None:
    """Remember one pair, leaving the person's own tables exactly as they wrote them.

    A profile nobody can write is not a failed run: the next one asks the same question again, which is
    what a client with no memory does. Nothing is atomic here, because a torn profile costs one question
    and never a fact — the two things the configuration's write-back protects are not in this file.
    """
    try:
        document = tomlkit.parse(path.read_text(encoding="utf-8"))
    except OSError, ParseError:
        document = tomlkit.document()
    document[LAST] = {"route": route, "model": model}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(tomlkit.dumps(document), encoding="utf-8")
    except OSError:
        return


def _parsed(document: Mapping[str, object], path: Path) -> Profile:
    """One decoded file as this client's own value, once what it got wrong has been said."""
    last = document.get(LAST)
    stored: Mapping[str, object] = cast("Mapping[str, object]", last) if isinstance(last, dict) else {}
    route, model = stored.get("route"), stored.get("model")
    return Profile(
        route=route if isinstance(route, str) else "",
        model=model if isinstance(model, str) else "",
        thoughts=_thoughts(document.get(DISPLAY), path),
        notify=_notify(document.get(NOTIFY), path),
    )


def _thoughts(said: object, path: Path) -> Thoughts:
    """``[display].thoughts`` as one of the three words a screen answers to."""
    table = _table(said, DISPLAY, path, frozenset({"thoughts"}))
    word = table.get("thoughts", DEFAULT_THOUGHTS)
    if not isinstance(word, str) or word not in THOUGHTS_WORDS:
        msg = f"{path}: [display].thoughts is {word!r}; a screen draws {', '.join(sorted(THOUGHTS_WORDS))}"
        raise ProfileError(msg)
    return cast("Thoughts", word)


def _notify(said: object, path: Path) -> Notify:
    """``[notify]`` as its three answers, with a request this install cannot meet refused."""
    table = _table(said, NOTIFY, path, frozenset({"enabled", "grace_seconds", "min_interval_seconds"}))
    enabled = table.get("enabled")
    if enabled is not None and not isinstance(enabled, bool):
        msg = f"{path}: [notify].enabled is a yes or a no, and it is {enabled!r}"
        raise ProfileError(msg)
    if enabled is True and find_spec(NOTIFY_MODULE) is None:
        msg = (
            f"{path}: [notify].enabled asks for desktop notifications, which this install does not have; "
            "install the notify extra: plyngent[notify]"
        )
        raise ProfileError(msg)
    grace = _seconds(table, "grace_seconds", DEFAULT_NOTIFY_GRACE, path)
    interval = _seconds(table, "min_interval_seconds", DEFAULT_NOTIFY_INTERVAL, path, zero_is_an_answer=True)
    return Notify(enabled=enabled, grace_seconds=grace, min_interval_seconds=interval)


def _seconds(
    said: Mapping[str, object], key: str, default: float, path: Path, *, zero_is_an_answer: bool = False
) -> float:
    """One number of seconds, with what zero means to this key: a spacing of none says every question at once,
    and a grace of none is no waiting and so no table at all."""
    value = said.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        msg = f"{path}: [notify].{key} is a number of seconds, and it is {value!r}"
        raise ProfileError(msg)
    if value == 0 and not zero_is_an_answer:
        msg = f"{path}: [notify].{key} is a number of seconds above zero, and it is zero"
        raise ProfileError(msg)
    return float(value)


def _table(said: object, name: str, path: Path, keys: frozenset[str]) -> Mapping[str, object]:
    """One table of the file, with every key this build does not read refused by name."""
    if said is None:
        return {}
    if not isinstance(said, dict):
        msg = f"{path}: [{name}] is a table, and it is {said!r}"
        raise ProfileError(msg)
    table = cast("Mapping[str, object]", said)
    unknown = sorted(set(table) - keys)
    if unknown:
        msg = f"{path}: [{name}] has {', '.join(unknown)}; this build reads {', '.join(sorted(keys))}"
        raise ProfileError(msg)
    return table
