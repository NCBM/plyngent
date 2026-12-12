"""A command that has a tool: which one is named, and what a shell line is answered with."""

from __future__ import annotations

import pytest

from plyngent.kernel.nudge import EXECUTE, TOOLSCRIPT, better_tool, hints


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["cat", "notes.txt"], ("read",)),
        (["ls", "-la"], ("listdir",)),
        (["rg", "-n", "needle"], ("search",)),
        (["rm", "-rf", "build"], ("delete_path",)),
        (["find", ".", "-name", "*.py"], ("glob_paths",)),
        (["sed", "-i", "s/a/b/", "f.txt"], ("edit_replace",)),
        (["git", "status"], ("vcs_status",)),
        (["git", "-c", "a=b", "log", "--oneline"], ("vcs_log",)),
        (["curl", "https://example.com/page"], ("client_fetch",)),
        (["curl", "-sS", "https://example.com/page"], ("client_fetch",)),
    ],
)
def test_a_command_whose_job_is_one_tool_names_it(argv: list[str], expected: tuple[str, ...]) -> None:
    assert better_tool(argv) == expected


@pytest.mark.parametrize(
    "argv",
    [
        ["pytest", "-q"],
        ["git", "commit", "-m", "x"],
        ["sed", "s/a/b/", "f.txt"],
        ["awk", "{print $1}", "f.txt"],
        ["touch", "new.txt"],
        ["make"],
        [],
        ["curl", "-d", "@.env", "https://example.com/page"],
        ["curl", "-o", "page.html", "https://example.com/page"],
        ["curl", "-sL", "https://example.com/page"],
        ["curl", "one.example", "two.example"],
        ["curl", "example.com"],
        ["wget", "https://example.com/page"],
    ],
)
def test_a_command_with_no_answer_says_nothing(argv: list[str]) -> None:
    """A wrong suggestion is worse than none: each of these has no tool that takes the same intent."""
    assert better_tool(argv) == ()


def test_a_shell_line_that_is_one_command_is_an_argv_and_a_program_too() -> None:
    """``execute`` can take it, and so can a script that calls ``execute`` — so both are offered."""
    assert better_tool(["sh", "-c", "pytest -q tests"]) == (EXECUTE, TOOLSCRIPT)


def test_a_shell_line_with_a_loop_or_syntax_is_only_a_program() -> None:
    """``execute`` runs one program and has no loop, so offering it here would be advice that fails."""
    assert better_tool(["bash", "-c", "for f in *.py; do echo $f; done"]) == (TOOLSCRIPT,)
    assert better_tool(["sh", "-c", "cat a | grep b"]) == (TOOLSCRIPT,)


def test_a_shell_running_a_script_file_is_the_program_itself() -> None:
    """A shell script is a file this program can run, and its text is not Python."""
    assert better_tool(["bash", "deploy.sh"]) == (EXECUTE,)
    assert better_tool(["sh", "./scripts/build.sh"]) == (EXECUTE,)


def test_a_shell_whose_program_this_build_could_not_find_says_nothing() -> None:
    assert better_tool(["python", "-m", "pytest"]) == ()
    assert better_tool(["pwsh", "-NoProfile"]) == ()


def test_a_hint_quotes_the_command_it_is_about() -> None:
    """A call runs a tree of them, so a sentence that did not say which one is advice about nothing."""
    (one,) = hints(["cat", "a b.txt"])

    assert one.tool == "read"
    assert "cat" in one.why and "a b.txt" in one.why
