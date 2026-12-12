from __future__ import annotations

from pathlib import Path

import pytest

from plyngent.kernel.writers import written


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A tree with one file that is there, one destination that is a directory, and one that is neither."""
    (tmp_path / "notes.txt").write_text("old\n", encoding="utf-8")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "tool").write_text("new\n", encoding="utf-8")
    return tmp_path


def names(argv: list[str], tree: Path) -> list[str]:
    return [one.name for one in written(argv, cwd=tree)]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["install", "-m", "755", "build/tool", "notes.txt"], ["notes.txt"]),
        (["install", "build/tool", "fresh.txt"], []),
        (["cp", "build/tool", "notes.txt"], ["notes.txt"]),
        (["cp", "-t", "build", "notes.txt"], []),
        (["mv", "--", "build/tool", "notes.txt"], ["notes.txt"]),
        (["tee", "notes.txt", "fresh.txt"], ["notes.txt"]),
        (["dd", "if=build/tool", "of=notes.txt"], ["notes.txt"]),
        (["sed", "-i", "s/old/new/", "notes.txt"], ["notes.txt"]),
        (["echo", "hi"], []),
    ],
)
def test_a_destination_that_is_there_is_what_a_writer_writes(argv: list[str], expected: list[str], tree: Path) -> None:
    """Nothing else is answered here: a destination nobody has made is the lighter write question."""
    assert names(argv, tree) == expected


@pytest.mark.parametrize(
    "argv",
    [
        ["install", "-d", "build"],
        ["sed", "s/old/new/", "notes.txt"],
        ["mv", "notes.txt", "build"],
        ["ln", "-s", "notes.txt", "link"],
        ["cat", "notes.txt"],
    ],
)
def test_a_program_that_writes_nothing_here_says_nothing(argv: list[str], tree: Path) -> None:
    """``install -d`` makes a directory, ``sed`` without ``-i`` filters, and a copier into a directory writes
    a name that is not there yet — none of them is a file whose contents are about to be gone.
    """
    assert written(argv, cwd=tree) == ()


def test_a_copier_into_a_directory_names_the_file_it_writes_there(tree: Path) -> None:
    """``cp notes.txt build`` writes ``build/notes.txt``, which is the word that has to be asked about."""
    (tree / "build" / "notes.txt").write_text("older\n", encoding="utf-8")

    assert written(["cp", "notes.txt", "build"], cwd=tree) == (tree / "build" / "notes.txt",)
