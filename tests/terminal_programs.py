"""The child programs the terminal tests ask for, in the interpreter running the tests.

A terminal exists on both POSIX and Windows. Children that print, read or sleep run through the
host interpreter's ``-c`` switch, so the command list says what the child is for and not what shell
happens to be under it; an idle long-lived process uses what the platform already provides.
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
    """Stay alive with a platform process that raises no policy question."""
    if sys.platform == "win32":
        return ["ping", "-n", "300", "127.0.0.1"]
    return ["cat"]


def saying(text: str, *, delay: float = 0.0, end: str = "\n", then_sleep: float = 300, marker: str = "") -> list[str]:
    """Print *text* after *delay*, touch *marker* after flushing, then stay alive."""
    touched = "" if not marker else f"open({marker!r}, 'w').close()\n"
    return _program(
        "import sys, time\n"
        f"time.sleep({delay!r})\n"
        f"sys.stdout.write({text!r} + {end!r})\n"
        "sys.stdout.flush()\n"
        f"{touched}"
        f"time.sleep({then_sleep!r})\n"
    )


def echoing_lines(count: int = 1) -> list[str]:
    """Read *count* lines, print each with a numbered marker, then stay alive."""
    return _program(
        "import sys, time\n"
        f"for index in range({count}):\n"
        "    line = sys.stdin.readline()\n"
        "    if not line:\n"
        "        break\n"
        "    sys.stdout.write(f'line{index + 1}:' + line.rstrip('\\r\\n') + '\\n')\n"
        "    sys.stdout.flush()\n"
        "time.sleep(300)\n"
    )


def echoing_stdin(prefix: str = "") -> list[str]:
    """Read one line, print *prefix* and it, then stay alive.

    The line is stripped of its line ending so the caller sees the same text POSIX and ConPTY
    hand back for a typed line.
    """
    return _program(
        "import sys, time\n"
        "line = sys.stdin.readline().rstrip('\\r\\n')\n"
        f"sys.stdout.write({prefix!r} + line + '\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(300)\n"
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
