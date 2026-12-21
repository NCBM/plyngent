"""``plyngent --check-mcp``: the servers a file names, started once before anybody talks to one.

The program is the one thing that can say "this file's server does not work" without a conversation and
without a model: what it starts is a real program, and what it reads back is that program's own answer.
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

from click.testing import CliRunner

from plyngent.__main__ import main

if TYPE_CHECKING:
    from pathlib import Path

GOOD = """\
import json, sys

for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    method, params = message.get("method"), message.get("params") or {}
    if method == "initialize":
        answer = {"protocolVersion": params.get("protocolVersion")}
    elif method == "tools/list":
        answer = {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]}
    else:
        answer = {"content": [{"type": "text", "text": "said"}]}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": answer}) + "\\n")
    sys.stdout.flush()
"""
"""A server that comes up and offers one tool, which is what a working file looks like."""

BROKEN = """\
import sys

sys.stderr.write("playwright-mcp: command not found\\n")
sys.exit(127)
"""
"""A server that dies before saying hello, which is what a missing program looks like from here."""


def _written(tmp_path: Path, *command: str) -> Path:
    """One file naming one server, whose ``command`` is written as TOML basic strings.

    ``json.dumps`` for each part, because a path on Windows is full of backslashes and a basic string in
    TOML reads one as the start of an escape: the two formats agree on this much, so the escape is written
    once and both of them read it.
    """
    path = tmp_path / "config.toml"
    listed = ", ".join(json.dumps(part) for part in command)
    _ = path.write_text(f'[[mcp.server]]\nname = "tested"\ncommand = [{listed}]\n', encoding="utf-8")
    return path


def test_a_working_server_is_said_to_be_up_with_what_it_offers(tmp_path: Path) -> None:
    """The line a person reads: the name, that it came up, and how much it gave."""
    script = tmp_path / "good.py"
    _ = script.write_text(GOOD, encoding="utf-8")

    result = CliRunner().invoke(main, ["--check-mcp", "--config", str(_written(tmp_path, sys.executable, str(script)))])

    assert result.exit_code == 0, result.output
    assert "tested: up, 1 tool" in result.output, result.output
    assert " — given " in result.output and "PATH" in result.output, "and the names it was handed"


def test_a_server_that_does_not_come_up_is_a_failed_exit_and_its_reason(tmp_path: Path) -> None:
    """A file whose server is missing is the one thing this program exists to find before a conversation."""
    script = tmp_path / "broken.py"
    _ = script.write_text(BROKEN, encoding="utf-8")

    result = CliRunner().invoke(main, ["--check-mcp", "--config", str(_written(tmp_path, sys.executable, str(script)))])

    assert result.exit_code == 1, result.output
    assert "tested: did not come up" in result.output
    assert "(exit 127)" in result.output and "command not found" in result.output, result.output


def test_check_rejects_a_conversation_prompt() -> None:
    result = CliRunner().invoke(main, ["--check-mcp", "-p", "hello"])
    assert result.exit_code == 2
    assert "Run --check-mcp separately" in result.output


def test_a_file_that_names_no_server_says_so_and_passes(tmp_path: Path) -> None:
    """Nothing to check is not a failure: a program with no server is the ordinary program."""
    path = tmp_path / "config.toml"
    _ = path.write_text("[mcp]\nwait_seconds = 0\n", encoding="utf-8")

    result = CliRunner().invoke(main, ["--check-mcp", "--config", str(path)])

    assert result.exit_code == 0, result.output
    assert "no server is configured" in result.output
