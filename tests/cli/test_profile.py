"""The frontend's own file: the pair it remembers, and the two tables about its screen.

Nothing here can name an endpoint or a cap — a route is a name in the kernel's file — so these tests are
about what a small file can get wrong: a missing one, a torn one, a table this build does not read, and a
pair that says a route and a model nothing else agrees with. The pair forgives all of it, because a memory
nobody can read costs one question; the two tables refuse, because a screen that goes on working while
saying the wrong thing is the typo a person cannot see.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from plyngent.cli import profile
from plyngent.cli.profile import NAME, Notify, Profile, ProfileError, load, read, write

if TYPE_CHECKING:
    from pathlib import Path


def _written(tmp_path: Path, text: str, name: str = NAME) -> Path:
    path = tmp_path / name
    _ = path.write_text(text, encoding="utf-8")
    return path


def test_a_profile_nobody_wrote_is_nothing_remembered(tmp_path: Path) -> None:
    """A first run reads the same answer from both readers: nothing chosen, and this build's own screen."""
    assert read(tmp_path / NAME) == Profile(), "no file, no memory: the same answer as a torn one"
    assert load(tmp_path / NAME) == Profile(), "and a run that starts for the first time says nothing"


def test_a_profile_that_cannot_be_read_is_nothing_remembered(tmp_path: Path) -> None:
    path = _written(tmp_path, "this is not toml = = =")

    assert read(path) == Profile(), "a convenience file may not hold a run hostage"
    # A run that starts with it says which file it could not read.
    with pytest.raises(ProfileError, match=re.escape(str(path))):
        _ = load(path)


def test_a_pair_survives_a_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "deeper" / NAME

    write(path, route="local", model="big")

    assert read(path) == Profile(route="local", model="big")
    assert 'model = "big"' in path.read_text(encoding="utf-8"), "what it says is what a person can read"


def test_a_file_that_says_something_else_says_nothing(tmp_path: Path) -> None:
    """A pair this build does not know is not a guess: the two names are the whole of what it means."""
    path = _written(tmp_path, '[last]\nroute = 7\nmodel = "big"\n')

    assert read(path) == Profile(model="big"), "the word that is not a name is dropped, and the other kept"


def test_remembering_a_pair_leaves_the_persons_own_tables_as_they_wrote_them(tmp_path: Path) -> None:
    """A choice is written when a person picks a model, and what they wrote about their screen stays."""
    path = _written(tmp_path, '[display]\nthoughts = "hide"\n\n[notify]\nenabled = false\n')

    write(path, route="local", model="big")

    kept = read(path)
    assert (kept.route, kept.model) == ("local", "big")
    assert kept.thoughts == "hide"
    assert kept.notify.enabled is False


def test_the_display_table_is_a_closed_set_of_three_words(tmp_path: Path) -> None:
    """``[display]`` says how much of a thought a screen draws, and a word the renderer has no branch on is
    refused where the file is read."""
    plain = load(_written(tmp_path, "", "none.toml"))
    assert plain.thoughts == "last5", "a file that says nothing gets this build's own"
    assert load(_written(tmp_path, '[display]\nthoughts = "full"\n', "held.toml")).thoughts == "full"
    assert load(_written(tmp_path, '[display]\nthoughts = "hide"\n', "quiet.toml")).thoughts == "hide"
    with pytest.raises(ProfileError, match="las5"):
        _ = load(_written(tmp_path, '[display]\nthoughts = "las5"\n', "typo.toml"))


def test_a_table_this_build_does_not_read_is_refused_by_name(tmp_path: Path) -> None:
    """A key nothing reads is the typo a person cannot see the effect of, so it is a sentence instead."""
    with pytest.raises(ProfileError, match="thought"):
        _ = load(_written(tmp_path, '[display]\nthought = "hide"\n'))


def test_the_notify_table_is_three_answers_and_the_key_left_out_is_whatever_this_build_can_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``true`` is a person asking, ``false`` is a person refusing, and a key left out is a client doing what
    its own install can. A spacing of zero is a real answer: every question said as soon as its grace is over.
    """
    monkeypatch.setattr(profile, "find_spec", lambda name: object())
    plain = load(_written(tmp_path, "", "none.toml"))

    assert plain.notify.enabled is None, "a file that is silent leaves the answer to the client"
    assert (plain.notify.grace_seconds, plain.notify.min_interval_seconds) == (10.0, 30.0)

    chosen = load(
        _written(tmp_path, "[notify]\nenabled = true\ngrace_seconds = 2.5\nmin_interval_seconds = 0\n", "mine.toml")
    )

    assert chosen.notify.enabled is True
    assert (chosen.notify.grace_seconds, chosen.notify.min_interval_seconds) == (2.5, 0.0)
    assert load(_written(tmp_path, "[notify]\nenabled = false\n", "off.toml")).notify.enabled is False
    with pytest.raises(ProfileError, match="grace_seconds"):
        _ = load(_written(tmp_path, "[notify]\ngrace_seconds = 0\n", "no-grace.toml"))
    with pytest.raises(ProfileError, match="enabled"):
        _ = load(_written(tmp_path, '[notify]\nenabled = "yes"\n', "word.toml"))


def test_asking_for_notifications_an_install_cannot_give_is_refused_where_the_file_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that says ``enabled = true`` on an install without the extra is one this program will not start with.

    The person wrote what they want, the machine says what it has, and a program that started anyway would
    spend every question saying nothing and pretending it had. ``false`` and the key left out are both
    readable here, so nothing about an install without the extra is broken by it.
    """
    monkeypatch.setattr(profile, "find_spec", lambda name: None)

    with pytest.raises(ProfileError, match="plyngent\\[notify\\]"):
        _ = load(_written(tmp_path, "[notify]\nenabled = true\n", "on.toml"))

    assert load(_written(tmp_path, "[notify]\nenabled = false\n", "off.toml")).notify.enabled is False
    assert load(_written(tmp_path, "", "silent.toml")).notify.enabled is None
    assert Notify() == Profile().notify, "and a file that says nothing is this build's own table"
