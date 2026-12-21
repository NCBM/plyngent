"""One program's decision, held against a scope: what a refusal protects and how long it lasts."""

from __future__ import annotations

from pathlib import Path

from plyngent.kernel.command_decisions import CommandDecisions, CommandRule
from plyngent.kernel.file_decisions import Lifetime, Scope


def test_a_decision_matches_only_its_own_key(tmp_path: Path) -> None:
    table = CommandDecisions(tmp_path)
    table.record(CommandRule(Scope(Lifetime.RUN, "current"), "rm", False))

    assert table.decide("one", "rm") is False
    assert table.decide("one", "chmod") is None
    assert table.decide("one", "rm -rf") is None


def test_a_denial_wins_over_a_wider_grant(tmp_path: Path) -> None:
    table = CommandDecisions(tmp_path)
    table.record(CommandRule(Scope(Lifetime.WORKSPACE, "current"), "git push", True))
    table.record(CommandRule(Scope(Lifetime.SESSION, "one"), "git push", False))

    assert table.decide("one", "git push") is False
    assert table.decide("two", "git push") is True


def test_a_run_decision_ends_with_the_run(tmp_path: Path) -> None:
    table = CommandDecisions(tmp_path)
    table.record(CommandRule(Scope(Lifetime.RUN, "current"), "rm", False))

    table.expire(Scope(Lifetime.RUN, "current"))

    assert table.decide("one", "rm") is None


def test_a_journal_row_comes_back_only_in_the_workspace_it_was_given_in(tmp_path: Path) -> None:
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    there.mkdir()
    table = CommandDecisions(here)
    rule = CommandRule(Scope(Lifetime.WORKSPACE, "current"), "git push", False)
    table.record(rule)

    for other in (CommandDecisions(here), CommandDecisions(there)):
        other.load((table.row(rule),))

    assert CommandDecisions(here).decide("one", "git push") is None, "a row is read only where it was written"
    reloaded = CommandDecisions(here)
    reloaded.load((table.row(rule),))
    assert reloaded.decide("one", "git push") is False


def test_only_a_scope_that_outlives_the_process_is_written_down(tmp_path: Path) -> None:
    table = CommandDecisions(tmp_path)
    rule = CommandRule(Scope(Lifetime.RUN, "current"), "rm", False)

    try:
        _ = table.row(rule)
    except ValueError as exc:
        assert "journal" in str(exc)
    else:
        raise AssertionError("a run decision has nothing to write down")
