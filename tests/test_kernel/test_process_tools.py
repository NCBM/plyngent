"""What is left of the command tool's own tests: the claims no story can make.

Everything else is a story now (:mod:`tests.stories.test_programs`). Three things stayed:

* a ``cwd`` that leaves the workspace is refused with the tools that would lift it — a story cannot
  reach a granted directory, because granting one is the thing it would have to do;
* a denylisted program with *nobody* to ask is refused— the story's CLI always has a
  person on the other end;
* the schema shows a tree, and the two kinds of input are one
  tagged union: both are claims about the declaration, so they read the schema itself.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import pytest

from plyngent.kernel.cancel import CancelToken, Scope, Segments
from plyngent.kernel.catalog import ToolCatalog
from plyngent.kernel.env import Env
from plyngent.kernel.events import Human, NoSink
from plyngent.kernel.failure import Failure
from plyngent.kernel.hooks import hooks_of
from plyngent.kernel.process import Execution, FromFile, FromText
from plyngent.kernel.session import Plan
from plyngent.kernel.toolresult import DenialKind, Status
from plyngent.kernel.tools.process import execution
from plyngent.kernel.toolspec import Res
from plyngent.kernel.workspace import Workspace, WorkspaceConfig
from plyngent.wire.ask import AnyAnswer, AnyAsk, AskSite

if TYPE_CHECKING:
    from pathlib import Path

    from plyngent.kernel.access import AccessMode
    from plyngent.kernel.session import TurnCtx


@dataclass(frozen=True)
class _Host:
    """The two fields this tool reaches for, without standing up a whole assembly."""

    workspace: Workspace
    human: Human


@dataclass(frozen=True)
class _Session:
    """As much of a session as a path tool needs: no grants, since nothing here was allowed one.

    ``session_id`` is here because a temporary workspace is made for one conversation and reached only by
    it, even though none of these tests makes one.
    """

    grants: dict[Path, AccessMode] = field(default_factory=dict)
    session_id: str = "s1"
    session_key: str = "s1-key"
    plan: Plan = field(default_factory=Plan)


@dataclass(frozen=True)
class _Ctx:
    """The parts of a turn these tools reach for: its host, and an address to cancel under."""

    host: _Host
    cancel: CancelToken
    session: _Session = field(default_factory=_Session)

    def scope(self, *segments: str) -> Scope:
        return self.cancel.at("1", "r0", *segments)

    def site(self, *segments: str) -> AskSite:
        return AskSite(session="s1", turn=1, scope="/".join(("1", "r0", *segments)))

    async def ask(self, question: AnyAsk, *, tool: str, call: Segments = (), at: str = "") -> AnyAnswer:
        """Put the question to this host's channel: what a turn does, without a journal to write to."""
        return await self.host.human.put(question, site=self.site(*call, *((at,) if at else ())))


_EVERYTHING = Res.PATHS | Res.EXEC | Res.PTY | Res.NET | Res.HUMAN | Res.HISTORY | Res.DOCUMENT | Res.CLIENT | Res.TOOLS
"""Everything a call may reach: these tests are about what a tool does."""

_VIEW = ToolCatalog().view(())
"""The tool set a call may look at here: nothing, because none of these tests asks."""


def _env(root: Path, *, human: Human | None = None) -> Env:
    host = _Host(Workspace(root), human if human is not None else NoSink())
    return Env(
        cast("TurnCtx", cast("object", _Ctx(host, CancelToken()))), _EVERYTHING, ("tool-1",), tool="probe", tools=_VIEW
    )


async def test_a_directory_outside_the_workspace_is_refused_with_the_tool_that_lifts_it(tmp_path) -> None:
    result = await execution.execute(
        _env(tmp_path), execution.ExecuteArgs(steps=[Execution(argv=["true"])], cwd="../elsewhere")
    )

    assert result.status is Status.REFUSED
    assert result.failure is Failure.BLOCKED
    assert [hint.tool for hint in result.hints] == ["request_directory_access", "new_temporary_workspace"]


async def test_with_nobody_to_ask_a_denylisted_program_is_refused_rather_than_run(tmp_path) -> None:
    ctx = _env(tmp_path)
    ctx.workspace.configure(WorkspaceConfig(command_denylist=frozenset({"echo"})))

    result = await execution.execute(ctx, execution.ExecuteArgs(steps=[Execution(argv=["echo", "hi"])]))

    assert result.status is Status.REFUSED
    assert result.failure is Failure.DENIED


async def test_a_commit_asks_about_the_hooks_it_will_run(tmp_path) -> None:
    """The hook is code no word on the command line names, so it is a question like any other code."""
    ctx = _env(tmp_path)
    (tmp_path / ".git" / "hooks").mkdir(parents=True)
    _ = (tmp_path / ".git" / "hooks" / "pre-commit").write_text("echo hi\n", encoding="utf-8")

    result = await execution.execute(ctx, execution.ExecuteArgs(steps=[Execution(argv=["git", "commit", "-m", "x"])]))

    assert result.status is Status.REFUSED
    assert result.denial is DenialKind.NOBODY, "there is nobody here to show the hook to"


async def test_with_the_switch_off_a_commit_is_judged_without_its_hooks(tmp_path) -> None:
    """A tree whose hooks are this program's own business says so once, in the config."""
    ctx = _env(tmp_path)
    ctx.workspace.configure(WorkspaceConfig(hook_review=False))

    result = await execution.execute(ctx, execution.ExecuteArgs(steps=[Execution(argv=["git", "commit", "-m", "x"])]))

    assert result.status is not Status.REFUSED, "no question was asked about a hook nobody was told about"


def test_the_hooks_a_command_runs_are_read_as_the_text_they_hold(tmp_path) -> None:
    """A hook is a file in the tree, so what it will do is its text — and its fingerprint names that text."""
    ctx = _env(tmp_path)
    where = tmp_path / ".git" / "hooks"
    where.mkdir(parents=True)
    _ = (where / "pre-commit").write_text("pytest -q\n", encoding="utf-8")

    found = hooks_of(["git", "commit", "-m", "x"], ctx, cwd=tmp_path)

    assert found is not None
    assert found.names == ("pre-commit",)
    assert found.text == "# .git/hooks/pre-commit\npytest -q"
    changed = tmp_path / ".git" / "hooks" / "pre-commit"
    _ = changed.write_text("pytest -q\necho more\n", encoding="utf-8")
    later = hooks_of(["git", "commit", "-m", "x"], ctx, cwd=tmp_path)

    assert later is not None
    assert later.fingerprint != found.fingerprint, "a hook that changed is a different program"
    assert later.key != found.key


def test_a_command_with_no_hook_to_run_says_nothing(tmp_path) -> None:
    """A missing hook, an empty one and a compiled one are all the same answer: git runs none of them."""
    ctx = _env(tmp_path)
    (tmp_path / ".git" / "hooks").mkdir(parents=True)
    assert hooks_of(["git", "commit"], ctx, cwd=tmp_path) is None, "no file, no hook"
    _ = (tmp_path / ".git" / "hooks" / "pre-commit").write_text("", encoding="utf-8")
    assert hooks_of(["git", "commit"], ctx, cwd=tmp_path) is None, "an empty file is not a program"
    _ = (tmp_path / ".git" / "hooks" / "pre-commit").write_bytes(b"\x7fELF\x02\x01\x00" + b"\x00" * 32)
    assert hooks_of(["git", "commit"], ctx, cwd=tmp_path) is None, "bytes are not a hook to read"
    assert hooks_of(["git", "status"], ctx, cwd=tmp_path) is None, "a subcommand with no hooks"


async def test_install_over_a_file_that_is_there_is_a_question(tmp_path) -> None:
    """``install`` replaces what it is pointed at, and a destination that exists reads as a plain file."""
    ctx = _env(tmp_path)
    (tmp_path / "tool").write_text("new\n", encoding="utf-8")
    (tmp_path / "there").write_text("old\n", encoding="utf-8")

    result = await execution.execute(ctx, execution.ExecuteArgs(steps=[Execution(argv=["install", "tool", "there"])]))

    assert result.status is Status.REFUSED
    assert result.denial is DenialKind.NOBODY, "the file about to be replaced is shown to somebody"


async def test_a_destination_nobody_has_made_yet_is_not_an_overwrite(tmp_path) -> None:
    """The lighter question, and it is ``argpaths``': a word with nothing at it is a write, not a replace."""
    ctx = _env(tmp_path)
    (tmp_path / "tool").write_text("new\n", encoding="utf-8")
    (tmp_path / "there").write_text("old\n", encoding="utf-8")
    ctx.workspace.configure(WorkspaceConfig(path_denylist=("/nowhere/",)))

    result = await execution.execute(ctx, execution.ExecuteArgs(steps=[Execution(argv=["install", "tool", "fresh"])]))

    assert result.status is not Status.REFUSED, "nothing is destroyed by making a file that is not there"


async def test_the_metadata_endpoint_is_refused_before_anybody_is_asked(tmp_path) -> None:
    """A cloud metadata address answers about the machine, so there is no yes that could reach it."""
    result = await execution.execute(
        _env(tmp_path),
        execution.ExecuteArgs(steps=[Execution(argv=["curl", "http://169.254.169.254/latest/meta-data/"])]),
    )

    assert result.status is Status.REFUSED
    assert result.failure is Failure.DENIED
    assert result.denial is DenialKind.NEVER_ALLOWED
    assert "169.254.169.254" in result.summary


async def test_a_path_the_command_spells_is_refused_like_any_other_path(tmp_path, tmp_path_factory) -> None:
    """A word a program is handed is a path nobody's ``roles`` table named, so the gate reads it itself."""
    outside = tmp_path_factory.mktemp("outside")
    secret = outside / "secret.txt"
    secret.write_text("x", encoding="utf-8")

    result = await execution.execute(
        _env(tmp_path), execution.ExecuteArgs(steps=[Execution(argv=["cat", str(secret)])])
    )

    assert result.status is Status.REFUSED
    assert result.failure is Failure.BLOCKED
    assert [hint.tool for hint in result.hints] == ["request_directory_access", "new_temporary_workspace"], (
        "the same two ways out as any other refusal, because it is the same refusal"
    )


async def test_a_destination_nobody_has_made_yet_is_judged_by_its_directory(tmp_path, tmp_path_factory) -> None:
    outside = tmp_path_factory.mktemp("outside")

    result = await execution.execute(
        _env(tmp_path), execution.ExecuteArgs(steps=[Execution(argv=["touch", str(outside / "not-yet")])])
    )

    assert result.status is Status.REFUSED
    assert result.failure is Failure.BLOCKED, "a file that does not exist is still a place"


@pytest.mark.skipif(sys.platform == "win32", reason="the OS furniture and the true program are POSIX")
async def test_the_paths_this_machine_is_made_of_are_not_a_question(tmp_path) -> None:
    result = await execution.execute(
        _env(tmp_path), execution.ExecuteArgs(steps=[Execution(argv=["true", "/bin/sh", "/usr/lib"])])
    )

    assert result.status is Status.OK, "asking about the operating system every time is not a policy"


async def test_a_denied_place_is_refused_before_anything_is_there_to_be_found(tmp_path) -> None:
    ctx = _env(tmp_path)
    ctx.workspace.configure(WorkspaceConfig(path_denylist=("/secrets/",)))

    result = await execution.execute(
        ctx, execution.ExecuteArgs(steps=[Execution(argv=["cat", "/secrets/nothing-yet"])])
    )

    assert result.status is Status.REFUSED
    assert result.failure is Failure.DENIED, "a policy names places, and a place is what may be created next"


def test_the_schema_shows_the_tree_rather_than_a_hand_written_validator() -> None:
    schema = execution.EXECUTE.schema()

    steps = schema["properties"]["steps"]
    assert steps["type"] == "array"
    assert steps["items"] == {"$ref": "#/$defs/Execution"}
    node = schema["$defs"]["Execution"]["properties"]
    assert set(node) >= {"argv", "cwd", "env", "stdin", "timeout_secs", "failfast", "then", "else", "pipe"}
    assert node["failfast"]["anyOf"], "three readings of one switch, all visible"
    assert "else" in node, "a Python keyword is renamed on the wire"
    assert schema["required"] == ["steps"], "everything else has a default"


def test_an_input_is_one_of_the_two_kinds_it_can_be() -> None:
    parsed = execution.EXECUTE.decode(
        b'{"intention": "read two files", "steps": ['
        b'{"argv": ["cat"], "stdin": {"type": "text", "text": "x"}},'
        b'{"argv": ["cat"], "stdin": {"type": "file", "path": "x"}}'
        b"]}"
    )

    assert isinstance(parsed.steps[0].stdin, FromText)
    assert isinstance(parsed.steps[1].stdin, FromFile), "the tag is what says which one it is"
