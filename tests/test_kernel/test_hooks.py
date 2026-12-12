from __future__ import annotations

import pytest

from plyngent.kernel.hooks import names_for

COMMIT = frozenset({"pre-commit", "prepare-commit-msg", "commit-msg", "post-commit"})


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["git", "commit", "-m", "x"], COMMIT),
        (["git", "-c", "user.name=x", "commit"], COMMIT),
        (["git", "push", "origin", "main"], frozenset({"pre-push"})),
        (["git", "status"], frozenset()),
        (["pdm", "run", "git", "commit"], COMMIT),
        (["git", "--no-pager", "commit"], COMMIT),
        (["git", "-C", "elsewhere", "commit"], COMMIT),
        (["gitleaks", "protect"], frozenset()),
        ([], frozenset()),
    ],
)
def test_the_subcommand_table_says_which_hooks_run(argv: list[str], expected: frozenset[str]) -> None:
    """A subcommand the table does not name runs none of them, which is the answer that cannot be wrong."""
    assert names_for(argv) == expected
