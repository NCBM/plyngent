"""Crossing lifetimes and nested file decisions."""

from pathlib import Path

import pytest

from plyngent.kernel.file_decisions import FileDecisions, FileRule, Lifetime, Scope


def test_a_denial_survives_the_end_of_a_script(tmp_path: Path) -> None:
    table = FileDecisions(tmp_path)
    run = Scope(Lifetime.RUN, "1")
    session = Scope(Lifetime.SESSION, "1")
    script = Scope(Lifetime.SCRIPT, "1")
    active = frozenset((session, script, run))
    file = tmp_path / "src" / "one"
    table.record(FileRule(script, "overwrite", file.parent, True, True))
    assert table.decide(active, "overwrite", file) is True
    assert table.decide(active, "overwrite", tmp_path / "src2" / "one") is None
    assert table.decide(active, "delete", file) is None
    assert table.decide(active - {script}, "overwrite", file) is None
    table.record(FileRule(session, "overwrite", file, False, False))
    table.record(FileRule(run, "overwrite", tmp_path, True, True))
    assert table.decide(active, "overwrite", file) is False
    table.expire(script)
    assert table.decide(active - {run}, "overwrite", file) is False
    assert table.decide(active - {session}, "overwrite", file) is True
    assert table.decide(active - {run}, "overwrite", file.with_name("two")) is None


def test_a_session_rule_does_not_cover_another_conversation(tmp_path: Path) -> None:
    """A child conversation is another session, so what this one agreed to is not handed to it."""
    table = FileDecisions(tmp_path)
    parent = Scope(Lifetime.SESSION, "parent")
    child, workspace = Scope(Lifetime.SESSION, "child"), Scope(Lifetime.WORKSPACE, "current")
    file = tmp_path / "notes.txt"
    table.record(FileRule(parent, "overwrite", file, False, True))

    assert table.decide(frozenset({parent, workspace}), "overwrite", file) is True
    assert table.decide(frozenset({child, workspace}), "overwrite", file) is None, "the child asks its own question"

    table.record(FileRule(workspace, "overwrite", file, False, True))
    assert table.decide(frozenset({child, workspace}), "overwrite", file) is True, "the tree's own answer reaches it"


def test_a_workspace_rule_stops_at_its_root(tmp_path: Path) -> None:
    table = FileDecisions(tmp_path)
    scope = Scope(Lifetime.WORKSPACE, "one")
    table.record(FileRule(scope, "edit", tmp_path, True, True))
    for outside in (tmp_path.parent, tmp_path / ".." / "other"):
        assert table.decide(frozenset({scope}), "edit", outside) is None
        with pytest.raises(ValueError, match="target"):
            table.record(FileRule(scope, "edit", outside, True, True))
