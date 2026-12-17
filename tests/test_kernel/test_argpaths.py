"""What a word of a command line is read as: a path this machine has, a place it does not, or neither.

The whole point of this module is that it asks the filesystem, so what is
asserted here is the answers that distinction gives: a real file, a destination whose directory is real,
a word with nothing behind it, and the machine's own furniture — which is about where a path lands rather
than about how it is spelled.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from plyngent.kernel.access import AccessMode
from plyngent.kernel.argpaths import Named, furniture, named_paths, on_the_machine, spellings


def test_a_plain_word_is_the_path_and_a_url_is_not_a_path_at_all() -> None:
    assert spellings("notes.txt") == ()
    assert spellings("./notes.txt") == ("./notes.txt",)
    assert spellings("/etc/hosts") == ("/etc/hosts",)
    assert spellings("../secret") == ("../secret",)
    assert spellings("https://example.com/a/b") == (), "a URL is not a path, however many slashes it has"
    assert spellings("-") == (), "stdin is not a path"


def test_a_path_hides_after_an_equals_and_after_a_glued_letter() -> None:
    assert spellings("--output=/tmp/x") == ("/tmp/x",), "the value is the path, not the option"
    assert spellings("--output") == ()
    assert spellings("-I/usr/include") == ("/usr/include",)
    assert spellings("-Wall") == (), "a flag with a slash-less tail is a flag"


@pytest.mark.skipif(sys.platform != "win32", reason="a backslash separates a path only on Windows")
def test_a_backslash_glues_a_path_where_windows_reads_it_as_a_separator() -> None:
    assert spellings("C:\\Users\\me\\notes.txt") == ("C:\\Users\\me\\notes.txt",)
    assert spellings("-IC:\\Users\\me") == ("C:\\Users\\me",)
    assert spellings("-Wall") == (), "a flag with neither separator is still a flag"


def test_the_word_that_is_there_is_read_and_the_place_that_is_not_is_written(tmp_path: Path) -> None:
    (tmp_path / "here.txt").write_text("x", encoding="utf-8")
    (tmp_path / "sub").mkdir()

    found = named_paths(["cp", "./here.txt", "sub/there.txt"], cwd=tmp_path)

    assert found == (
        Named(str(tmp_path / "here.txt"), AccessMode.READ),
        Named(str(tmp_path / "sub" / "there.txt"), AccessMode.WRITE),
    ), "a file that is there is read, and a destination whose directory is there is written"
    assert [named.path for named in named_paths(["cat", "here.txt"], cwd=tmp_path)] == [], (
        "a bare name is a name inside the directory the command runs in, which is nobody's question"
    )


def test_a_word_with_nothing_behind_it_is_carried_and_resolved_by_nobody(tmp_path: Path) -> None:
    found = named_paths(["grep", "-n", "a/b", "elsewhere/x"], cwd=tmp_path)

    assert [named.need for named in found] == [None, None], (
        "a pattern, and a path whose directory does not exist, are words no filesystem answers for"
    )
    assert [named.path for named in found] == [str(tmp_path / "a/b"), str(tmp_path / "elsewhere/x")], (
        "and they are still carried with the node's directory applied, because a policy names places"
    )


@pytest.mark.skipif(sys.platform == "win32", reason="the furniture is a POSIX path list")
def test_the_machine_s_furniture_is_not_anybody_s_question(tmp_path: Path) -> None:
    machine = (Path("/bin"), Path("/usr"))

    assert on_the_machine(Path("/bin/sh"), machine)
    assert on_the_machine(Path("/usr/lib/x.so"), machine)
    assert not on_the_machine(Path("/etc/shadow"), machine), "/etc is the line drawn outside the furniture"


def test_a_link_is_judged_by_where_it_lands(tmp_path: Path) -> None:
    furniture_dir = tmp_path / "furniture"
    furniture_dir.mkdir()
    secret = tmp_path / "secret"
    secret.write_text("x", encoding="utf-8")
    link = furniture_dir / "innocent"
    link.symlink_to(secret)

    assert on_the_machine(furniture_dir / "here", (furniture_dir,)), "a path in the furniture is furniture"
    assert not on_the_machine(link, (furniture_dir,)), (
        "a link standing in a furniture directory and pointing out of it is not furniture"
    )


@pytest.mark.skipif(sys.platform == "win32", reason="the furniture is a POSIX path list")
def test_the_furniture_is_read_off_the_environment_as_well_as_the_prefixes() -> None:
    roots = furniture({"PATH": "/opt/tools/bin:/usr/bin", "LD_LIBRARY_PATH": "/opt/lib"})

    assert Path("/opt/tools/bin") in roots and Path("/opt/lib") in roots, "where this machine keeps programs"
    assert Path("/usr") in roots, "and the prefixes nobody has to say"


def test_a_word_naming_a_directory_root_is_a_path(tmp_path: Path) -> None:
    root = Path(tmp_path.anchor)
    assert [named.path for named in named_paths(["ls", root.as_posix()], cwd=tmp_path, exempt=())] == [str(root)], (
        "the root is a path, and a check that skipped it would skip the widest one"
    )


def test_a_program_with_a_separator_in_it_is_the_loader_taking_a_path(tmp_path: Path) -> None:
    program = tmp_path / "prog"
    program.write_text("#!/bin/sh\n", encoding="utf-8")
    program.chmod(0o755)

    assert named_paths(["./prog"], cwd=tmp_path) == (Named(str(program), AccessMode.EXEC),), (
        "a path after the program's own word is not the loader's business, and this one is not after it"
    )
    assert named_paths(["prog"], cwd=tmp_path) == (), "a bare name is looked up on PATH, which is the policy's"
