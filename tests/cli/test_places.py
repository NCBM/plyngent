"""The two directories this program keeps its own files in, and the move between them.

One rule and two roots: what a person edits lives in the configuration directory, what the program made
lives in the data one, and a file this program wrote in the data directory before the two were told apart
is moved the first time a run finds it absent from the configuration directory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent import places

if TYPE_CHECKING:
    from pathlib import Path


def test_the_two_directories_are_filed_under_one_name_and_are_not_the_same_directory() -> None:
    assert places.config().name == places.APP, "the name the program is installed as"
    assert places.data().name == places.APP
    assert places.config() != places.data(), "a home that pointed both at one directory would be told apart by nothing"


def test_nothing_to_move_is_no_move_at_all(tmp_path: Path) -> None:
    """A file already where it belongs is left alone, and a file nobody wrote is nothing to do."""
    assert places.adopted("config.toml") is None, "the configuration directory is empty on a first run"

    then = places.data() / "config.toml"
    then.parent.mkdir(parents=True, exist_ok=True)
    _ = then.write_text("route = []\n", encoding="utf-8")
    now = places.config() / "config.toml"
    now.parent.mkdir(parents=True, exist_ok=True)
    _ = now.write_text("route = []\n", encoding="utf-8")

    assert places.adopted("config.toml") is None, "a file in both places is one somebody already moved"
    assert then.exists(), "and the one it found where it belongs is the one to keep, untouched"


def test_a_file_in_the_data_directory_is_moved_into_the_configuration_one() -> None:
    then = places.data() / "profile.toml"
    then.parent.mkdir(parents=True, exist_ok=True)
    _ = then.write_text('[last]\nroute = "local"\n', encoding="utf-8")

    assert places.adopted("profile.toml") == then, "the caller is told where the file came from"

    now = places.config() / "profile.toml"
    assert now.read_text(encoding="utf-8") == '[last]\nroute = "local"\n', "the text is the one that was there"
    assert not then.exists(), "a move, not a copy: two files of one name diverge"
    assert places.adopted("profile.toml") is None, "and the second run has nothing to do"
