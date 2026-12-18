"""The child programs the terminal tests ask for, in the interpreter running the tests.

A terminal exists on both POSIX and Windows; ``/bin/sh`` and ``/bin/cat`` only exist on one.
These scripts hold the same behaviour — printing, sleeping, copying stdin — through the host
interpreter's ``-c`` switch, so the command list says what the child is for and not what shell
happens to be under it.
"""

from __future__ import annotations

import sys


def _program(script: str) -> list[str]:
    return [sys.executable, "-c", script]


def ready() -> list[str]:
    """Print one line, then stay alive until the terminal is closed."""
    return _program("import time\nprint('ready', flush=True)\ntime.sleep(300)")


def sleeping(seconds: float = 300) -> list[str]:
    """Wait without a shell builtin, for as long as the test needs the session open."""
    return _program(f"import time\ntime.sleep({seconds!r})")


def live() -> list[str]:
    """Stay alive without an interpreter, shell or a policy question."""
    if sys.platform == "win32":
        return ["ping", "-n", "300", "127.0.0.1"]
    return ["cat"]


def saying(text: str, *, delay: float = 0.0, end: str = "\n", then_sleep: float = 300) -> list[str]:
    """Print *text* after *delay*, then stay alive unless *then_sleep* is zero."""
    return _program(
        "import sys, time\n"
        f"time.sleep({delay!r})\n"
        f"sys.stdout.write({text!r} + {end!r})\n"
        "sys.stdout.flush()\n"
        f"time.sleep({then_sleep!r})\n"
    )


def copying_stdin() -> list[str]:
    """Repeat every line read from stdin until the input closes."""
    return _program(
        "import sys\nfor line in iter(sys.stdin.readline, ''):\n    sys.stdout.write(line)\n    sys.stdout.flush()\n"
    )


def flooding(text: str, *, repeat: int, mark: str, then_sleep: float = 0) -> list[str]:
    """Write *text* many times, then *mark*, and optionally stay alive."""
    return _program(
        "import sys, time\n"
        f"sys.stdout.write({text!r} * {repeat})\n"
        f"sys.stdout.write({mark!r})\n"
        "sys.stdout.flush()\n"
        f"time.sleep({then_sleep!r})\n"
    )


def reading_line_then_exiting(code: int) -> list[str]:
    """Wait for one line, then leave with *code*."""
    return _program(f"import sys\nsys.stdin.readline()\nraise SystemExit({code})")
