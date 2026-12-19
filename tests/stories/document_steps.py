"""Shared setup and replies for file and document stories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from plyngent.kernel.model import Result
from plyngent_creative.model import told
from tests.stories.driver import Story

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from plyngent.kernel.model import Request

    type Scripted = Callable[..., Awaitable[Story]]


async def last_result(story: Story) -> str:
    """Wait for the turn to end, then read what the model was given about the last call."""
    await story.until("Turn 1 finished")
    return told(story.requests()[-1])


def result_of(request: Request) -> str:
    """What the model was told at the end of one round: the result of the call that round answered."""
    said = request.messages[-1]
    assert isinstance(said, Result), "the answer after a call carries what came of it"
    return said.text


def make_file(story: Story, name: str = "notes.txt", content: str = "hi") -> Path:
    """A file in the story's workspace, put there before the story says anything."""
    path = story.workspace / name
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(content.encode("utf-8"))
    return path
