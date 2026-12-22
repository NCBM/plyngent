"""Resolve the program a command really runs, past wrappers and launchers.

Judging a risky command must look at the program that will really run:
``env FOO=1 python -c …``, ``nohup pdm run python …`` and ``timeout 5 bash -c …`` all reach the
interpreter — or the denylisted program — further in.

The second thing here is the other half of that judgement: what this build **could not** answer for
(:func:`reasons_for`). A command line where the program is a guess, a shell that runs text, a hop to
another machine — each is a fact about one argv that no denylist can settle, and each is said as data,
so that a policy can turn it into a question and a client can show why.

Pure functions over one argv, so there is nothing to bind and nothing to ask.
"""

from __future__ import annotations

import base64
import getopt
import re
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "ESCALATION_PROGRAMS",
    "REVIEW_SAYS",
    "Code",
    "CommandString",
    "Reason",
    "RemoteTarget",
    "Review",
    "UnwrappedCommand",
    "basename",
    "code_of",
    "escalators_in_chain",
    "git_is_irreversible",
    "installer_reason",
    "is_a_command_line",
    "is_interpreter",
    "reasons_for",
    "subcommand_reason",
    "unwrap_command",
]

# Detached runners: they start something that outlives the call, and its output does not come back.
_SELF_REVIEW: frozenset[str] = frozenset({"nohup", "screen", "tmux"})

# ``<launcher> run <program> …``: task runners and package managers that launch
# a program in their environment. A package-manager script (``npm run build``)
# names a script.
_RUN_LAUNCHERS: frozenset[str] = frozenset(
    {"conda", "hatch", "mise", "npm", "pdm", "pipenv", "pnpm", "poetry", "uv", "yarn"}
)

# Programs that run code handed to them as text: for these, ``-c`` carries the
# code (``grep -c`` / ``od -c`` is a plain flag, never a block of code).
_INTERPRETERS: frozenset[str] = frozenset(
    {
        "ash",
        "awk",
        "bash",
        "bpftrace",
        "bun",
        "cmd",
        "csh",
        "dash",
        "dc",
        "deno",
        "elvish",
        "expect",
        "fish",
        "gawk",
        "ghci",
        "guile",
        "ipython",
        "ipython3",
        "irb",
        "jshell",
        "julia",
        "ksh",
        "lua",
        "mawk",
        "mksh",
        "mongo",
        "mysql",
        "nawk",
        "node",
        "nodejs",
        "octave",
        "oksh",
        "perl",
        "php",
        "posh",
        "powershell",
        "pry",
        "psql",
        "pwsh",
        "python",
        "python2",
        "python3",
        "r",
        "rc",
        "redis-cli",
        "rscript",
        "ruby",
        "sash",
        "scala",
        "sed",
        "sh",
        "sqlite3",
        "tclsh",
        "tcsh",
        "xonsh",
        "yash",
        "zsh",
    }
)

_VERSION_SUFFIX = re.compile(r"[0-9][0-9.]*$")
"""Trailing version of an interpreter: ``python3.12`` / ``node20`` / ``php8.2``."""


_SHELL_KEYWORDS: frozenset[str] = frozenset(
    {
        "case",
        "do",
        "done",
        "elif",
        "else",
        "esac",
        "fi",
        "for",
        "if",
        "select",
        "then",
        "until",
        "while",
    }
)
"""The reserved words that open a loop or a branch.

A line beginning with one of these is a shell *program*: ``execute`` runs one program and has no construct
for repeating anything, so the only honest answer about a ``for`` loop is that a program is what would
run it.
"""

_SHELL_BUILTINS: frozenset[str] = frozenset(
    {
        "alias",
        "bg",
        "builtin",
        "cd",
        "command",
        "declare",
        "dirs",
        "eval",
        "exec",
        "export",
        "fc",
        "fg",
        "hash",
        "jobs",
        "let",
        "local",
        "popd",
        "pushd",
        "read",
        "readonly",
        "set",
        "shift",
        "shopt",
        "source",
        "times",
        "trap",
        "type",
        "typeset",
        "ulimit",
        "umask",
        "unalias",
        "unset",
        "wait",
        ".",
    }
)
"""The builtins that are not programs on any ``PATH``.

Not a statement about shells in general: it is a statement about ``execute``, which resolves a name to a
file. ``execute(["cd", "sub"])`` is an ENOENT, because where a program runs is ``cwd`` and no argv says it.
"""

_SHELL_SYNTAX: str = "|&;<>()$`*?[]{}~!\\'\"\n"
"""What a shell reads as syntax where ``execute`` reads a character.

``execute`` splits nothing: an argv list already is the words. So a line holding any of these is a line
whose meaning ``execute`` cannot reproduce, whatever it looks like otherwise.
"""


def is_a_command_line(text: str) -> bool:
    """Whether *text* is one command, its words already told apart.

    The test is about what ``execute`` can express, not about what a shell can do. Two things stop it: any
    character the shell would have interpreted, so that no quoting or globbing is left to reproduce, and a
    first word that is a keyword or a builtin, so that no loop, branch or shell state is in it. A word that
    merely *contains* one of those is a word, which is why only the first is looked at.
    """
    if not text.strip() or any(char in text for char in _SHELL_SYNTAX):
        return False
    first = text.split(None, 1)[0]
    return first not in _SHELL_KEYWORDS and first not in _SHELL_BUILTINS


@dataclass(frozen=True)
class _Syntax:
    """How one family of interpreters is invoked, as far as where its code is goes.

    ``values`` are the options that eat the next argument and mean nothing else; ``code`` those whose
    value *is* the program; ``module`` those that name code the interpreter finds on its own path; and
    ``script`` those that name the file the interpreter would otherwise take as its first argument.
    """

    values: frozenset[str] = frozenset()
    code: frozenset[str] = frozenset()
    module: frozenset[str] = frozenset()
    script: frozenset[str] = frozenset()
    flags: frozenset[str] = frozenset()
    """Options this family has that take no value and carry nothing.

    They are in a table of their own because "the walk may step over this" is a third fact: an option
    such as ``sed -n`` is neither a value eater nor a place code can be, and a walk that does not know it
    has to stop and say where the code is, is a guess. An option with an attached suffix (``-i.bak``) is
    not one of these, because what follows the letters is that option's own value.
    """
    attached: frozenset[str] = frozenset()
    """Flags whose *optional* value may be written on after the letters, with no separator: ``sed -i.bak``.

    Only the optional ones: an option whose value is required and jammed on (``-e's/x/y/'``) is read by
    the code table already, and one that eats the next argument by :attr:`values`. This is the third
    spelling, and it is a flag of its own because nothing after the letters is a word of its own.
    """
    bare: bool = False
    """Its first bare argument is the program text (``awk 'BEGIN{…}'``), and not a file it reads."""
    language: str = ""
    """What this family's programs are written in, named the way a highlighter names it (``sh``, ``python``).

    A family that is not named here says nothing, and a client paints its text as plain: this table is where
    "which interpreter is this" is already decided, so a second table for "which lexer is that" would be two
    places to disagree. Empty for the families nobody wrote a name for yet.
    """


_SHELL = _Syntax(values=frozenset({"-o", "-O"}), code=frozenset({"-c"}), language="sh")
_NODE = _Syntax(values=frozenset({"-r", "-C"}), code=frozenset({"-e", "-p"}), language="javascript")
_RUBY = _Syntax(values=frozenset({"-I", "-C", "-r", "-E", "-0", "-W"}), code=frozenset({"-e"}), language="ruby")
_AWK = _Syntax(
    values=frozenset({"-F", "-i", "-v"}),
    code=frozenset({"-e"}),
    script=frozenset({"-f"}),
    bare=True,
    language="awk",
)
"""The awk family: ``-e`` carries the program, ``-f`` names a file that does, and a bare argument is the
program, which is what makes ``awk 'BEGIN{system("sh")}' /etc/passwd`` a command that runs code.
"""

_SYNTAX: dict[str, _Syntax] = {
    "ash": _SHELL,
    "awk": _AWK,
    "bash": _SHELL,
    "bpftrace": _Syntax(code=frozenset({"-c", "-e"})),
    "bun": _NODE,
    "csh": _SHELL,
    "dash": _SHELL,
    "dc": _Syntax(code=frozenset({"-e"})),
    "deno": _NODE,
    "elvish": _SHELL,
    "expect": _Syntax(values=frozenset({"-d"}), code=frozenset({"-c"}), script=frozenset({"-f"})),
    "fish": _SHELL,
    "gawk": _AWK,
    "guile": _Syntax(values=frozenset({"-L"}), code=frozenset({"-c"})),
    "irb": _RUBY,
    "ksh": _SHELL,
    "mawk": _AWK,
    "mksh": _SHELL,
    "nawk": _AWK,
    "node": _NODE,
    "nodejs": _NODE,
    "octave": _Syntax(code=frozenset({"--eval"})),
    "oksh": _SHELL,
    "perl": _Syntax(
        language="perl",
        values=frozenset({"-I", "-M", "-E", "-0", "-F", "-d"}),
        code=frozenset({"-e"}),
        module=frozenset({"-m"}),
    ),
    "php": _Syntax(
        language="php", values=frozenset({"-c", "-d", "-l"}), code=frozenset({"-r"}), script=frozenset({"-f"})
    ),
    "posh": _SHELL,
    "python": _Syntax(
        language="python", values=frozenset({"-X", "-W"}), code=frozenset({"-c"}), module=frozenset({"-m"})
    ),
    # Plan 9's shell takes its command line with ``-c`` and has none of the option values the Bourne
    # family has, so it is its own row, apart from ``_SHELL``: a table that ate the word after ``-o``
    # would hide the script behind it.
    "rc": _Syntax(code=frozenset({"-c"})),
    "rscript": _Syntax(code=frozenset({"-e"})),
    "ruby": _RUBY,
    "sash": _SHELL,
    "sed": _Syntax(
        language="sed",
        values=frozenset({"-l"}),
        code=frozenset({"-e"}),
        script=frozenset({"-f"}),
        flags=frozenset(
            {
                "-n",
                "-E",
                "-r",
                "-s",
                "-u",
                "-z",
                "-i",
                "--in-place",
                "--quiet",
                "--silent",
                "--posix",
                "--debug",
                "--sandbox",
            }
        ),
        bare=True,
        attached=frozenset({"-i"}),
    ),
    "sh": _SHELL,
    # ``tclsh ?file?``: the script is a bare argument and there is no option that carries code, so the row
    # is empty — which is what makes ``tclsh setup.tcl`` name a file and a bare ``tclsh`` say it reads stdin.
    "tclsh": _Syntax(),
    "tcsh": _SHELL,
    "xonsh": _SHELL,
    "yash": _SHELL,
    "zsh": _SHELL,
}
"""Where each family names the text it runs, by version-stripped basename. A family that is not here is
one this build does not read, and a question about it says nothing about code.
"""

CODE_OPTIONS: dict[str, frozenset[str]] = {
    "aria2c": frozenset({"--on-bt-download-complete", "--on-download-complete", "--on-download-error"}),
    "busctl": frozenset({"--address", "--machine"}),
    "emacs": frozenset({"--eval"}),
    "gdb": frozenset({"-ex", "-iex"}),
    "nvim": frozenset({"-c", "--cmd"}),
    "rpm": frozenset({"--eval"}),
    "tar": frozenset({"--checkpoint-action", "--to-command", "--use-compress-program", "-I"}),
    "vim": frozenset({"-c", "--cmd"}),
}
"""Programs whose *option* carries code, and which options those are.

None of these is an interpreter: the bare argument is a file to edit, a binary to debug, an archive to read.
What runs is the value of one option — ``vim -c ':!sh'``, ``gdb -ex 'shell sh'``, ``tar --to-command=…`` — and
that value is what a person is shown. A program whose whole argument is the program itself is in
:data:`_SYNTAX` with ``bare``, which is a different fact and a different sentence.
"""


def code_option_reasons(command: Sequence[str]) -> tuple[Reason, ...]:
    """The options on *command* whose value is code this build does not read through.

    Read by the option's name and not by a ``getopt`` spec of each program: an editor's flags are a table
    nobody keeps whole, and a flag this build has not heard of must not hide the option beside it. The three
    spellings are the ones ``getopt`` would accept — ``-c value``, ``-cvalue`` and ``--cmd=value``.
    """
    if not command:
        return ()
    base = basename(command[0])
    wanted = CODE_OPTIONS.get(_VERSION_SUFFIX.sub("", base))
    if wanted is None:
        return ()
    reasons: list[Reason] = []
    for at, token in enumerate(command[1:], start=1):
        for option in sorted(wanted):
            if token == option:
                value = command[at + 1] if at + 1 < len(command) else ""
            elif token.startswith(option + "="):
                value = token[len(option) + 1 :]
            elif token.startswith(option) and not option.startswith("--") and len(token) > len(option):
                value = token[len(option) :]
            else:
                continue
            reasons.append(Reason(Review.COMMAND_STRING, f"{base} {option}", value))
            break
    return tuple(reasons)


# Privilege escalation: these run with rights the session itself does not have,
# so a call that reaches one is refused outright.
ESCALATION_PROGRAMS: frozenset[str] = frozenset({"doas", "pkexec", "run0", "su", "sudo", "systemd-run"})

NET_CLIENTS: frozenset[str] = frozenset(
    {
        "aria2c",
        "curl",
        "dig",
        "ftp",
        "host",
        "http",
        "httpie",
        "nc",
        "ncat",
        "netcat",
        "nslookup",
        "openssl",
        "redis-cli",
        "rsync",
        "scp",
        "sftp",
        "socat",
        "telnet",
        "wget",
    }
)
"""Programs whose work is reaching another machine.

The list is by name and not by argv shape, because a client's destination is spelled a dozen ways — a URL, a
host and a port, a ``host:path`` for the copiers, a connection string for the database shells — and the one
thing they have in common is that this build cannot say what leaves. An interpreter that talks to a database
is already asked about as an interpreter, and ``ssh`` as a remote shell, so they are not here.
"""
# ``FOO=bar`` in front of a program (env/sudo style).
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")

# Every wrapper's own options, spelled the way ``getopt`` reads them: a short
# option with ``:`` (``u:``) takes a value, a bare one is a flag, and a long
# option ending in ``=`` takes one. The flags matter as much as the values — a
# value-only list let a flag eat the program behind it (``exec -c rm -rf /``
# resolved to the ``-c``, hiding ``rm``), and an unknown option is no longer
# guessed at (see `_parse_options`).


@dataclass(frozen=True)
class _Spec:
    """How one wrapper is invoked, so the program behind it can be found."""

    short: str = ""
    long: tuple[str, ...] = ()
    command_opts: frozenset[str] = frozenset()
    """Options whose value is a command line the wrapper runs (``env -S``)."""
    bare: int = 0
    """How many positional arguments of its own come before the command (``timeout 5 cmd``,
    ``chroot / /bin/sh``, ``chrt 1 /bin/sh``)."""
    launcher: bool = False
    """``<launcher> run <program>``: only the ``run`` form wraps a program."""
    remote: bool = False
    """Runs its command on another machine (``ssh`` / ``mosh``)."""
    applet: bool = False
    """A multiplexer: its first non-option argument *is* the program (``busybox rm``)."""
    shell: bool = False
    """Starts a shell of its own when no program was named for it (``chroot /``, ``script``).

    Not the same fact as an interpreter: nothing on the line carries the code, and the line is not
    missing an argument either — the program's ordinary use is a session, and the words that would name
    a program are the ones that are absent.
    """
    own: bool = False
    """Every positional argument is its own, and no program follows (``script -q /dev/null``).

    The opposite of :attr:`applet`: a multiplexer's positional *is* a program, and this one's never is.
    """


_WRAPPERS: dict[str, _Spec] = {
    # A multiplexer is the whole program until its first argument names another one: ``busybox rm`` runs
    # ``rm``, and ``busybox --list`` runs nothing at all.
    "busybox": _Spec(applet=True),
    "toybox": _Spec(applet=True),
    "command": _Spec(short="pvV"),
    "doas": _Spec(short="C:nsu:", long=("user=",)),
    # ``env -S`` / ``su -c`` carry a *command line*: the value is code the review
    # must surface (`_Spec.command_opts`).
    "env": _Spec(
        short="0iC:u:S:v",
        long=("chdir=", "debug", "ignore-environment", "null", "split-string=", "unset="),
        command_opts=frozenset({"--split-string", "-S"}),
    ),
    "exec": _Spec(short="cla:"),
    "ionice": _Spec(short="c:n:p:P:u:thV"),
    "nice": _Spec(short="n:", long=("adjustment=",)),
    "nohup": _Spec(),
    "pkexec": _Spec(long=("disable-internal-agent", "help", "user=", "version")),
    "setsid": _Spec(short="cfwV"),
    # ``script -q /dev/null`` records a session and ``minicom -D /dev/null`` opens a console: neither has a
    # program of its own to name, so with nothing to run they are a shell — and ``script -c`` carries a
    # command *line*, which is the option value a person has to be shown.
    "script": _Spec(
        short="aef:c:E:I:O:B:mqVt",
        long=("append", "command=", "timing="),
        command_opts=frozenset({"-c", "--command"}),
        shell=True,
        own=True,
    ),
    "minicom": _Spec(short="b:D:S:p:P:C:", long=("device=", "script="), shell=True, own=True),
    "stdbuf": _Spec(short="e:i:o:", long=("error=", "input=", "output=")),
    "su": _Spec(
        short="c:g:G:lmps:u:w:",
        long=(
            "command=",
            "group=",
            "login",
            "preserve-environment",
            "session-command=",
            "shell=",
            "whitelist-environment=",
        ),
        command_opts=frozenset({"--command", "--session-command", "-c"}),
        shell=True,
    ),
    "sudo": _Spec(
        short="AbEHiKknPSsVvLlC:D:g:h:p:r:R:t:T:u:U:",
        long=(
            "askpass",
            "background",
            "chdir=",
            "close-from=",
            "command-timeout=",
            "edit",
            "group=",
            "host=",
            "list",
            "login",
            "non-interactive",
            "other-user=",
            "preserve-env",
            "prompt=",
            "remove-timestamp",
            "reset-timestamp",
            "role=",
            "set-home",
            "shell",
            "stdin",
            "type=",
            "user=",
            "validate",
            "version",
        ),
    ),
    "time": _Spec(short="af:o:pq", long=("append", "format=", "output=", "portability", "quiet", "verbose")),
    "timeout": _Spec(
        short="k:s:v",
        long=("foreground", "kill-after=", "preserve-status", "signal="),
        bare=1,
    ),
    "watch": _Spec(
        short="bcdeghn:prtvx",
        long=(
            "beep",
            "chgexit",
            "color",
            "differences",
            "errexit",
            "exec",
            "interval=",
            "no-rerun",
            "no-title",
            "precise",
        ),
    ),
    "xargs": _Spec(
        short="0a:d:eE:iI:L:ln:P:prs:txo",
        long=(
            "arg-file=",
            "delimiter=",
            "eof=",
            "interactive",
            "max-args=",
            "max-chars=",
            "max-lines=",
            "max-procs=",
            "no-run-if-empty",
            "null",
            "open-tty",
            "replace=",
            "show-limits",
            "verbose",
        ),
    ),
    # Programs whose first non-option argument is itself a program they run, with a positional of their own
    # in front of it: the same judgement ``timeout`` gets, and the reason a bare ``/bin/sh`` here is not a
    # file this build reads. Only the options a mistake could not hide behind are declared, because an
    # option this table does not know is a reason to ask (``_parse_options``).
    "aa-exec": _Spec(short="ip:n", long=("immediate", "namespace=", "profile=")),
    "aoss": _Spec(),
    "chrt": _Spec(short="abdefimoprRvTP:D:", bare=1),
    "choom": _Spec(short="n:p:", long=("adjust=", "pid=")),
    "chroot": _Spec(long=("groups=", "skip-chdir", "userspec="), bare=1, shell=True),
    "cpulimit": _Spec(short="bel:m:p:z", long=("background", "exe=", "limit=", "path=", "pid=", "quiet")),
    "distcc": _Spec(short="j:o:", long=("compiler=", "hosts=", "jobs=", "output=")),
    "nsenter": _Spec(
        short="acC:FGnprSt:Uuw",
        long=(
            "all",
            "cgroup",
            "cgroup=",
            "ipc",
            "mount",
            "no-fork",
            "pid",
            "preserve-credentials",
            "root=",
            "setgid=",
            "setuid=",
            "target=",
            "time",
            "user",
            "uts",
            "wd=",
        ),
        shell=True,
    ),
    "setarch": _Spec(short="hvR", long=("help", "list", "version"), bare=1),
    "setpriv": _Spec(
        long=(
            "apparmor-profile=",
            "bounding-set=",
            "clear-groups",
            "groups=",
            "inh-caps=",
            "no-new-privs",
            "regid=",
            "reuid=",
            "reset-env",
            "selinux-label=",
        )
    ),
    "taskset": _Spec(short="apc", long=("all-tasks", "cpu-list", "pid"), bare=1),
    "unshare": _Spec(
        short="aC:FcfiKmnopPrRsSTuUvw",
        long=(
            "all",
            "boottime=",
            "cgroup",
            "cgroup=",
            "fork",
            "ipc",
            "kill-child",
            "keep-caps",
            "map-group=",
            "map-user=",
            "monotonic=",
            "mount",
            "mount-proc",
            "net",
            "pid",
            "propagation=",
            "root=",
            "setgroups=",
            "time",
            "user",
            "uts",
            "wd=",
        ),
        shell=True,
    ),
}

# ``<launcher> run <program> …``: the option sets of the launchers below differ,
# so one union stands in for all of them — a value option is the only kind that
# can swallow the program, and the common flags are listed to keep them quiet.
_LAUNCHER_SPEC = _Spec(
    short="C:e:F:G:m:n:p:s:w:",
    long=(
        "all-extras",
        "all-groups",
        "all-packages",
        "config=",
        "constraint=",
        "default-index=",
        "directory=",
        "env=",
        "env-file=",
        "extra=",
        "extras=",
        "file=",
        "frozen",
        "group=",
        "index=",
        "locked",
        "module=",
        "name=",
        "no-project",
        "no-sync",
        "offline",
        "overrides=",
        "package=",
        "prefix=",
        "project=",
        "python=",
        "python-version=",
        "quiet",
        "refresh",
        "script=",
        "verbose",
        "with=",
        "without=",
    ),
    launcher=True,
)

# ``ssh`` / ``mosh``: the program under review is the one after the destination,
# which is the first token that is not one of their options.
_REMOTE_WRAPPERS: dict[str, _Spec] = {
    "mosh": _Spec(
        short="46hP:p:v",
        long=("client-port=", "family=", "help", "no-ssh-pty", "port=", "predict=", "server=", "ssh="),
        remote=True,
    ),
    "ssh": _Spec(
        short="46AaCfgGKkMNnqSTtVvXxYysB:b:c:D:E:e:F:I:i:J:L:l:m:O:o:P:p:Q:R:S:W:w:",
        remote=True,
    ),
}

# A shell that runs a command line handed to it as an *option*, per shell: the switch, and whether its
# value is base64 or text (``pwsh -EncodedCommand``). These switches are read before ``getopt``,
# because ``cmd``'s are spelled with a slash and PowerShell's take the whole rest of the line.
_SHELL_SWITCHES: dict[str, dict[str, bool]] = {
    "cmd": {"/c": False, "/k": False},
    "powershell": {"-command": False, "-c": False, "-encodedcommand": True, "-ec": True},
    "pwsh": {"-command": False, "-c": False, "-encodedcommand": True, "-ec": True},
}

_GIT_GLOBAL_VALUES: frozenset[str] = frozenset(
    {"-c", "-C", "--git-dir", "--work-tree", "--namespace", "--config-env", "--exec-path", "--super-prefix"}
)
"""git's global options that take their value as the next token, so the subcommand is one further on."""

_GIT_IRREVERSIBLE: dict[str, frozenset[str]] = {
    "branch": frozenset({"-D", "--force"}),
    "checkout": frozenset({"--"}),
    "clean": frozenset({"-f", "-d", "-x", "-X", "--force"}),
    "filter-branch": frozenset(),
    "gc": frozenset({"--prune"}),
    "push": frozenset({"-f", "-d", "--force", "--force-with-lease", "--mirror", "--delete", "--prune"}),
    "reflog": frozenset({"expire", "delete"}),
    "reset": frozenset({"--hard", "--merge", "--keep"}),
    "restore": frozenset(),
    "stash": frozenset({"drop", "clear"}),
    "update-ref": frozenset({"-d"}),
}
"""The git subcommands this build will not answer for, and the arguments that make them so.
A subcommand listed with no arguments is irreversible whatever it is given (``filter-branch`` rewrites
history by existing); the others are the words that take something away — ``reset --hard`` throws away
uncommitted work, ``clean`` deletes files git never tracked, ``push --force`` rewrites what others have.
This is a policy: the program is known (``git``), and what is at stake is what
the subcommand does. None of these can be answered once for the rest of the session, which is why they
are a review reason: a yes to ``git`` cannot mean a yes to ``reset --hard``.
"""


_INSTALLERS: dict[str, frozenset[str]] = {
    "apk": frozenset({"add", "del"}),
    "apt": frozenset({"install", "reinstall", "upgrade", "dist-upgrade", "remove", "purge"}),
    "apt-get": frozenset({"install", "reinstall", "upgrade", "dist-upgrade", "remove", "purge"}),
    "dnf": frozenset({"install", "localinstall", "reinstall", "upgrade", "remove", "erase"}),
    "dpkg": frozenset({"-i", "--install", "--unpack"}),
    "opkg": frozenset({"install", "upgrade", "remove"}),
    "pacman": frozenset({"-S", "-U", "-R"}),
    "pkg": frozenset({"install", "upgrade", "remove"}),
    "rpm": frozenset({"-i", "-U", "--install", "--upgrade", "-e", "--erase"}),
    "snap": frozenset({"install", "refresh", "remove"}),
    "yum": frozenset({"install", "localinstall", "reinstall", "upgrade", "remove", "erase"}),
    "zypper": frozenset({"in", "install", "rm", "remove", "up"}),
}
"""The installers this build will not answer for, and the words that make them installers.

A package carries scripts of its own — ``preinst``, ``postinst``, a spec's ``%post`` — which run as
whoever asked for the install and which nothing on the command line describes. That is the fact, and it
is about *this* word: ``apt-get update``, ``rpm -q`` and ``snap list`` are
the same binary reading the same indexes, and a question about them would teach a person to approve
``apt`` without reading. So the words are the table, the way :data:`_GIT_IRREVERSIBLE` has them.

``pacman -S`` counts inside a cluster, which is what makes ``-Syu`` an upgrade and also what makes a bare
``-Ss`` search be asked about: a search being asked about is the cheap side of that trade.
"""


def installer_reason(command: Sequence[str]) -> Reason | None:
    """The reason an installer cannot be answered for, or ``None`` when it only reads.

    Read off the program's own argv the way git's is: the program is known, and what is at stake is the
    word that follows it. Nothing here resolves a package name — whether the archive is one this machine
    should trust is a question about a file, and this one is about the act of installing at all.
    """
    if not command:
        return None
    wanted = _INSTALLERS.get(_VERSION_SUFFIX.sub("", basename(command[0])))
    if wanted is None:
        return None
    said = next((token for token in command[1:] if any(_word_in(token, word) for word in wanted)), None)
    if said is None:
        return None
    return Reason(Review.PACKAGE, f"{basename(command[0])} {said}")


_TEXT_WORDS: dict[str, frozenset[str]] = {
    "csvtool": frozenset({"call"}),
}
"""Programs whose word takes a command line as its next argument (``csvtool call '/bin/sh;false'``).

The text is what a person is shown, the way ``env -S`` is: this build declines to read it through, and a
question that quoted the words would let them decide.
"""


def subcommand_reason(command: Sequence[str]) -> Reason | None:
    """The reason a program's own word carries, or ``None`` when this is not one of them.

    Two shapes, read off the argv behind the program: a word that *is* the act (``ansible-test shell``),
    and a word whose next argument is a command line this build declines to read (``csvtool call``).
    Matched as exact words, because a subcommand is a word and a cluster is a flags' business.
    """
    if not command:
        return None
    base = _VERSION_SUFFIX.sub("", basename(command[0]))
    for token in command[1:]:
        if (base, token) in _WORD_MEANS:
            return Reason(_WORD_MEANS[(base, token)], f"{base} {token}")
    words = _TEXT_WORDS.get(base)
    if words is None:
        return None
    for at, token in enumerate(command[1:], start=1):
        if token in words:
            return Reason(Review.COMMAND_STRING, f"{base} {token}", command[at + 1] if at + 1 < len(command) else "")
    return None


@dataclass(frozen=True)
class CommandString:
    """A command line a wrapper took as an option *value* (``env -S …``)."""

    wrapper: str
    option: str
    text: str

    @property
    def label(self) -> str:
        """``env -S`` — how the option is named in review output."""
        return f"{self.wrapper} {self.option}"


@dataclass(frozen=True)
class RemoteTarget:
    """The hop a remote wrapper (``ssh`` / ``mosh``) sends its command to."""

    wrapper: str
    host: str
    batch: bool = False
    """``-o BatchMode=yes``: the client never prompts, so the command runs."""
    shell: bool = False
    """No command followed: the client opens a shell whose input is not scanned."""


@dataclass(frozen=True)
class UnwrappedCommand:
    """A command plus the program it really runs, past wrappers and launchers."""

    argv: tuple[str, ...]
    offset: int
    wrappers: tuple[str, ...]
    base: str
    self_review: tuple[str, ...]
    command_strings: tuple[CommandString, ...] = ()
    remote: RemoteTarget | None = None
    """The remote hop, when the command runs on another machine."""
    unparsed: str = ""
    """An option the wrapper's spec does not know: the program behind it is a guess."""
    shell: str = ""
    """The wrapper that starts a shell of its own because no program was named for it.

    ``chroot /`` and ``script -q /dev/null`` run a shell, and no word on either line carries code — the
    name of the wrapper is the whole of what this build can say, which is why it is a reason and not a
    ``Code``.
    """
    nested: tuple[tuple[str, ...], ...] = ()
    """Programs this command runs from inside its own arguments, each as its own argv.

    ``find . -name '*.pyc' -exec rm {} ;`` runs ``rm`` without ever naming it as the command, so a
    judgement that read only :attr:`base` and :attr:`wrappers` would call that a plain ``find``. Empty
    for every program that has no such option.
    """

    @property
    def command(self) -> tuple[str, ...]:
        """The program and its arguments (the whole argv when nothing unwrapped)."""
        return self.argv[self.offset :]


def basename(argv0: str) -> str:
    """Lower-cased basename of an executable token (``\\`` separators, ``.exe``)."""
    name = argv0.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name.removesuffix(".exe")


def is_interpreter(base: str) -> bool:
    """Whether *base* runs code from its own command line.

    Version suffixes are ignored, so ``python3.12`` / ``node20`` / ``php8.2``
    count as interpreters too.
    """
    return base in _INTERPRETERS or _VERSION_SUFFIX.sub("", base) in _INTERPRETERS


@dataclass(frozen=True, slots=True)
class Code:
    """Where the text an interpreter is about to run comes from, and what to say when it is not a file.

    ``text`` is a program the command carries on its own line (``-c`` / ``-e``), ``path`` is the script it
    names as spelled, relative to where the command runs, and ``stdin`` is the one that reads its program
    from its own input. ``says`` is what a question says in place of a code — the module an interpreter
    finds on its own path, an option this build does not know — and is empty for the rest.
    """

    text: str = ""
    path: str = ""
    stdin: bool = False
    says: str = ""
    language: str = ""
    """What the text is written in, for a client that paints it: the family's own name, and empty for a
    family that has none.
    """

    spelled_at: int = 0
    """Which argument of the command *text* came from, and ``0`` when it came from anywhere else.

    A question that names the command must not read a program out loud, and this is the only thing that
    says which argument to keep out of it: the text is the same string a person's own file could hold.
    """


def code_of(command: Sequence[str]) -> Code:
    """Where the text an interpreter is about to run comes from, read off one command.

    Which options eat the next argument is a table per family (:data:`_SYNTAX`), so the first position
    that eats nothing is the script: ``python -W ignore run.py`` names ``run.py``. ``--`` ends the
    options, ``-`` is the interpreter's own input, and an option the table does not list stops the walk
    and says so, because guessing that it is a flag is how a script would be read as one — and this build
    would then show a person the wrong file. A family with no table answers with nothing at all, and the
    question about it keeps the sentence it had.

    The reading is of the command line and never of a file: what the script says is the gate's business,
    because only the gate knows where the command runs.
    """
    if not command:
        return Code()
    base = basename(command[0])
    syntax = _SYNTAX.get(_VERSION_SUFFIX.sub("", base))
    if syntax is None:
        return Code()
    at = _script_at(command, syntax)
    if isinstance(at, Code):
        answer = at
    elif at >= len(command):
        answer = Code(stdin=True)
    elif syntax.bare:
        answer = Code(text=command[at], spelled_at=at)
    else:
        answer = Code(path=command[at])
    # Said once, at the one place every answer passes through: where the code is comes from the walk, and
    # what it is written in comes from the family the walk looked it up in. An answer that names a file
    # carries no text to paint, so it says nothing.
    if not answer.text and not answer.stdin:
        return answer
    return replace(answer, language=answer.language or syntax.language)


def _script_at(command: Sequence[str], syntax: _Syntax) -> int | Code:
    """Where the script starts in *command*, or the answer itself when it runs no file of its own."""
    index = 1
    while index < len(command):
        token = command[index]
        if token == "--":
            return index + 1
        if token == "-":
            return Code(stdin=True)
        if not token.startswith("-"):
            return index
        step = _past_option(command, index, syntax)
        if isinstance(step, Code):
            return step
        index = step
    return index


def _past_option(command: Sequence[str], index: int, syntax: _Syntax) -> int | Code:
    """Where the walk looks next after the option at *index*, or the answer a command with no file gives.

    The three spellings ``getopt`` accepts are read alike, because a program handed ``-e'BEGIN{…}'`` carries
    the same code as one handed ``-e 'BEGIN{…}'``: the value may be the next argument, written on after the
    option, or written after an ``=``. The four kinds are asked in the order that tells them apart, since an
    option is one of them and the first that answers is the answer.
    """
    token = command[index]
    value = command[index + 1] if index + 1 < len(command) else ""
    for answer in (
        _code_at(token, value, syntax, index),
        _module_at(token, value, syntax),
        _script_at_option(token, index, syntax),
        _values_at(token, index, syntax),
        _flag_at(token, index, syntax),
    ):
        if answer is not None:
            return answer
    return Code(says=f"the option {token} is not one this build knows, so where its code is, is a guess")


def _flag_at(token: str, index: int, syntax: _Syntax) -> int | None:
    """Where the walk looks after an option this family has and that takes no value.

    A bundle is read the way ``getopt`` reads one — ``-nE`` is two flags — so every letter has to be one
    this build knows before the word is stepped over. A long option is itself, and one carrying a value
    after an ``=`` is not this kind at all.
    """
    if token.startswith("--"):
        return index + 1 if token in syntax.flags else None
    letters = token[1:]
    if not letters or "=" in letters:
        return None
    if token[:2] in syntax.attached:
        # ``-i.bak`` is one option and its own value: the suffix is not a word of the command line.
        return index + 1
    if not all(f"-{letter}" in syntax.flags for letter in letters):
        return None
    return index + 1


def _code_at(token: str, value: str, syntax: _Syntax, spelled: int) -> Code | None:
    """The code *token* carries as an option value, when it is one of the code options.

    The answer says which argument it read the text out of (``spelled_at``), because a question that names
    the command has to keep a program out of its own sentence, and the option is where that program sits.
    """
    for option in sorted(syntax.code):
        if token == option:
            return Code(text=value, spelled_at=spelled + 1) if value else Code(stdin=True)
        inline = _inline(token, option)
        if inline is not None:
            return Code(text=inline, spelled_at=spelled)
    return None


def _module_at(token: str, value: str, syntax: _Syntax) -> Code | None:
    """What the question says about a module named on the command line, when one is."""
    for option in sorted(syntax.module):
        named = value if token == option else _inline(token, option)
        if named is not None:
            return Code(says=f"its code is the module {named!r}, which is not a file in this workspace")
    return None


def _script_at_option(token: str, index: int, syntax: _Syntax) -> int | Code | None:
    """Where the file an option names begins, or the file itself when it is written inside the option."""
    for option in sorted(syntax.script):
        if token == option:
            return index + 1
        inline = _inline(token, option)
        if inline is not None:
            return Code(path=inline)
    return None


def _values_at(token: str, index: int, syntax: _Syntax) -> int | None:
    """Where the walk looks after an option that eats a value and means nothing else."""
    for option in sorted(syntax.values):
        if token == option:
            return index + 2
        if _inline(token, option) is not None:
            return index + 1
    return None


def _inline(token: str, option: str) -> str | None:
    """The value *token* carries inside itself for *option*, or ``None`` when it carries none."""
    if token.startswith(option + "="):
        return token[len(option) + 1 :]
    if not option.startswith("--") and token.startswith(option) and len(token) > len(option):
        return token[len(option) :]
    return None


def escalators_in_chain(argv: Sequence[str]) -> tuple[str, ...]:
    """Escalation programs *argv* runs: the program itself or a wrapper around it.

    ``sudo -u root python …`` and ``doas bash`` both count, whatever program they
    finally run. Code an interpreter only carries as text is out of scope here —
    this reads the command line.
    """
    scan = unwrap_command(argv)
    names = (scan.base, *scan.wrappers)
    return tuple(dict.fromkeys(name for name in names if name in ESCALATION_PROGRAMS))


def unwrap_command(argv: Sequence[str]) -> UnwrappedCommand:
    """Resolve *argv* to the program behind any wrappers and ``run`` launchers.

    Wrappers are unwrapped outer → inner as long as a program still follows
    them; their own options and ``FOO=bar`` assignments are read by ``getopt``
    (:func:`_parse_options`), and an option that carries a command line is
    collected in ``command_strings``.

    ``ssh`` / ``mosh`` are unwrapped the same way — the program under review is
    the one after the destination (``ssh prod rm -rf /`` runs ``rm``), and the
    hop is reported in :attr:`UnwrappedCommand.remote`. A client with no command
    opens a remote shell (``remote.shell``); nothing behind it can be resolved
    here.

    An option the wrapper's spec does not know stops the unwrap at that wrapper
    and is reported in :attr:`UnwrappedCommand.unparsed`: the program behind it
    is unknown, so the review asks a person (the wrapper itself is
    still judged, so ``sudo <new flag> rm -rf /`` keeps its ``sudo`` prompt).
    """
    parts = list(argv)
    wrappers: list[str] = []
    command_strings: list[CommandString] = []
    remote: RemoteTarget | None = None
    unparsed = ""
    shell = ""
    index = 0
    while index < len(parts):
        name = basename(parts[index])
        step = _step(name, parts, index + 1, command_strings=command_strings)
        if step.unparsed:
            unparsed = f"{name} {step.unparsed}"
            break
        if step.remote is not None:
            remote = step.remote
        if step.shell:
            shell = name
        if step.index is None:
            break
        wrappers.append(name)
        index = step.index
    base = basename(parts[index]) if index < len(parts) else ""
    chain = dict.fromkeys((*wrappers, base))
    return UnwrappedCommand(
        argv=tuple(parts),
        offset=index,
        wrappers=tuple(wrappers),
        base=base,
        self_review=tuple(name for name in chain if name in _SELF_REVIEW),
        command_strings=tuple(command_strings),
        remote=remote,
        unparsed=unparsed,
        shell=shell,
        nested=_exec_commands(base, parts[index:]),
    )


_EXEC_OPTIONS: frozenset[str] = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
"""The ``find`` options that run a program of their own.

Everything after one of these, up to the token that ends it, is another command — which is why a
judgement that read only the command's first word would call ``find … -exec rm {} ;`` a plain ``find``. A
shell hands that ``;`` over escaped, and what arrives in an argv is the one character it stands for.
"""

_TERMINATORS: frozenset[str] = frozenset({";", "+"})
"""What ends one of those: ``;`` for one program per match, ``+`` for one program with all of them."""


def _exec_commands(base: str, command: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    """The programs one command runs from inside its own arguments, each as its own argv.

    Only ``find``'s family has this shape, so the name is the test. What is answered here is a *list*,
    because ``find`` may carry several — and a terminator nobody wrote ends the program at the end of the
    arguments, so the judgement errs towards asking about a command.
    """
    if base != "find":
        return ()
    found: list[tuple[str, ...]] = []
    index = 0
    while index < len(command):
        if command[index] not in _EXEC_OPTIONS:
            index += 1
            continue
        index += 1
        start = index
        while index < len(command) and command[index] not in _TERMINATORS:
            index += 1
        if index > start:
            found.append(tuple(command[start:index]))
        index += 1
    return tuple(found)


@dataclass(frozen=True)
class _Parsed:
    """A wrapper's own options, where its command starts, and what it did not know."""

    options: tuple[tuple[str, str], ...] = ()
    index: int = 0
    unparsed: str = ""


@dataclass(frozen=True)
class _Step:
    """One wrapper resolved: its command, the hop it reaches, or its parse error."""

    index: int | None = None
    unparsed: str = ""
    remote: RemoteTarget | None = None
    shell: bool = False
    """This wrapper names no program, and its own use is a shell (``chroot /``, ``script -q /dev/null``)."""


def _step(name: str, parts: list[str], start: int, *, command_strings: list[CommandString]) -> _Step:  # noqa: PLR0911 — one answer per shape
    """Resolve the wrapper *name* at ``parts[start - 1]`` past its own options."""
    spec = _spec_for(name)
    # Two ways there is nothing to unwrap: the name wraps nothing, or it is a shell whose command line was
    # collected (`_shell_step`).
    if _shell_step(parts, start, name=name, command_strings=command_strings) or spec is None:
        return _Step()
    index = start
    if spec.applet:
        return _applet_step(parts, index)
    if spec.launcher:
        if index >= len(parts) or parts[index] != "run":
            return _Step()  # ``npm install``: the launcher is the whole command
        index += 1
    parsed = _parse_options(parts, index, spec)
    if parsed.unparsed:
        return _Step(unparsed=parsed.unparsed)
    for option, value in parsed.options:
        if option in spec.command_opts:
            command_strings.append(CommandString(wrapper=name, option=option, text=value))
    index = _skip_prefixes(parts, parsed.index, spec)
    if spec.remote:
        return _remote_step(name, parts, index, parsed.options)
    carried = any(one.wrapper == name for one in command_strings)
    if spec.own or index >= len(parts):
        return _Step(shell=spec.shell and not carried)
    return _Step(index=index)


def _applet_step(parts: list[str], index: int) -> _Step:
    """The applet a multiplexer runs: ``busybox rm -rf /`` runs ``rm``, ``busybox --list`` runs nothing.

    A multiplexer has few options of its own and none of them names a program, so a token that starts with
    ``-`` ends the unwrap: the program behind it is the multiplexer itself.
    """
    if index >= len(parts) or parts[index].startswith("-"):
        return _Step()
    return _Step(index=index)


def _shell_step(parts: list[str], index: int, *, name: str, command_strings: list[CommandString]) -> bool:
    """Collect the command line a shell was handed as an option; ``True`` when *name* was one of these.

    ``cmd /c dir`` and ``pwsh -EncodedCommand <base64>`` do not unwrap to a program: what they run is a
    *string*, which this build does not read through. So the shell stays the command, the string is
    collected for a person to be shown, and the interpreter rule covers the rest. ``getopt`` cannot read
    these — one is spelled with a slash, the other takes the whole rest of its line — which is why this is
    the one place that reads a shell's options by hand.
    """
    switches = _SHELL_SWITCHES.get(name)
    if switches is None:
        return False
    for at in range(index, len(parts)):
        token = parts[at]
        if not token.startswith(("-", "/")):
            break
        spelled, _, inline = token.partition(":")
        encoded = switches.get(spelled.lower())
        if encoded is None:
            continue
        text = inline or (parts[at + 1] if at + 1 < len(parts) else "")
        command_strings.append(CommandString(wrapper=name, option=spelled, text=_decoded(text) if encoded else text))
        break
    return True


def _decoded(text: str) -> str:
    """PowerShell's ``-EncodedCommand``: base64 of UTF-16LE, decoded so a person can read what would run."""
    try:
        return base64.b64decode(text, validate=True).decode("utf-16-le", "replace")
    except ValueError:
        return text


def _spec_for(name: str) -> _Spec | None:
    """The option spec of a wrapper, or ``None`` when *name* wraps nothing."""
    spec = _WRAPPERS.get(name) or _REMOTE_WRAPPERS.get(name)
    if spec is None and name in _RUN_LAUNCHERS:
        return _LAUNCHER_SPEC
    return spec


def _skip_prefixes(parts: list[str], index: int, spec: _Spec) -> int:
    """Skip the ``FOO=bar`` assignments and the positional arguments a wrapper takes before its command.

    A positional of the wrapper's own is what it works on; the program it runs comes later on the line:
    ``timeout 5 cmd`` waits five seconds, ``chroot / /bin/sh`` changes root to ``/``. The skip stops at a
    token that starts with ``-``, because that is an option the wrapper did not declare and the step
    after this one answers for it.
    """
    while index < len(parts) and _ASSIGNMENT.match(parts[index]):
        index += 1
    skipped = 0
    while skipped < spec.bare and index < len(parts) and not parts[index].startswith("-"):
        index += 1
        skipped += 1
    return index


def _parse_options(parts: list[str], start: int, spec: _Spec) -> _Parsed:
    """Read a wrapper's own options, stopping at the first token that is not one.

    ``getopt`` (POSIX order, which permutes) consumes the
    wrapper's options and leaves the rest, so the length of that remainder is
    where the wrapped program starts. Jammed forms (``-p2222``,
    ``-oBatchMode=yes``, ``--with=pkg``) are its business. An option
    the spec does not know is *not* skipped as a flag — that is how a flag ended
    up eating the program — but reported, so the review can ask.
    """
    try:
        options, rest = getopt.getopt(list(parts[start:]), spec.short, list(spec.long))
    except getopt.GetoptError as exc:
        return _Parsed(index=start, unparsed=f"(cannot read its options: {exc})")
    return _Parsed(options=tuple(options), index=len(parts) - len(rest))


def _remote_step(name: str, parts: list[str], index: int, options: Sequence[tuple[str, str]]) -> _Step:
    """The hop a remote client reaches, and where its command starts (if any).

    The destination is the first token that is not one of the client's options;
    the command follows it, or — for ``mosh`` — follows an explicit ``--``. No
    token after the destination means the client just opens a remote shell.
    """
    if index >= len(parts):
        return _Step()
    host = parts[index]
    index += 1
    if name == "mosh" and index < len(parts) and parts[index] == "--":
        index += 1
    batch = _batch_mode(options)
    if index >= len(parts):
        return _Step(remote=RemoteTarget(wrapper=name, host=host, batch=batch, shell=True))
    return _Step(index=index, remote=RemoteTarget(wrapper=name, host=host, batch=batch))


def _batch_mode(options: Sequence[tuple[str, str]]) -> bool:
    """Whether ``-o BatchMode=yes`` was given: the client never prompts."""
    for option, value in options:
        key, _, setting = value.partition("=")
        if option == "-o" and key.strip().lower() == "batchmode":
            return setting.strip().lower() in {"1", "on", "true", "yes"}
    return False


# -- what could not be answered for ------------------------------------------------


class Review(StrEnum):
    """One reason this build will not answer for a command by itself.

    A reason is not a refusal: it says the judgement cannot be made here, so a person has to make it —
    and because nothing about it is certain, a yes is worth one call and never the rest of the session.
    That is the difference between this and a denylisted program, whose yes is remembered by name.
    """

    INTERPRETER = "interpreter"
    """The program is an interpreter, so what runs is text given on its own command line."""
    DETACHED = "detached"
    """It starts something that outlives the call, and its output does not come back."""
    COMMAND_STRING = "command-string"
    """A wrapper option carries a command line, which this build does not read through."""
    REMOTE_SHELL = "remote-shell"
    """A client with no command: it opens a shell whose input is not checked."""
    REMOTE_BATCH = "remote-batch"
    """A command on another machine whose client cannot prompt at either end."""
    OPTIONS = "options"
    """An option the wrapper's spec does not know, so the program behind it is a guess."""
    ESCALATION = "escalation"
    """The command runs with rights this session does not have."""
    IRREVERSIBLE = "irreversible"
    """The command takes something away that cannot be put back where it was."""
    ENVIRONMENT = "environment"
    """The command sets a variable that decides what code a program loads before it starts."""
    SCRIPT = "script"
    """The command is a file named by its path, and what runs is the text inside it."""
    EGRESS = "egress"
    """The command reaches another machine, and what leaves and returns is not read here."""
    HOOK = "hook"
    """The command runs a hook file the repository keeps, and the file's text is the code."""
    OVERWRITE = "overwrite"
    """The command writes a file that is already there, and what is in it now is gone afterwards."""
    SHELL = "shell"
    """The program is a shell when nothing is named for it, and what is typed into it is not read here."""
    PACKAGE = "package"
    """An installer runs the scripts the package carries, and nothing on the line says what they do."""


_WORD_MEANS: dict[tuple[str, str], Review] = {
    ("ansible-test", "shell"): Review.SHELL,
    ("code", "tunnel"): Review.EGRESS,
}
"""Programs whose first word decides it, with what that word means.

``ansible-test shell`` opens a shell and ``code tunnel`` publishes one here to a service elsewhere;
neither names a program on its command line, and neither is a fact about the program as a whole —
``ansible-test units`` and ``code .`` are the same binaries doing their ordinary work.
"""

REVIEW_SAYS: Mapping[Review, str] = {
    Review.INTERPRETER: "{about} runs code given on its own command line",
    Review.DETACHED: "{about} starts something that outlives this call, so its output never comes back",
    Review.COMMAND_STRING: "{about} carries a command line this build does not read through",
    Review.REMOTE_SHELL: "{about} opens a shell on another machine, and nothing typed into it is checked",
    Review.REMOTE_BATCH: "{about} runs on another machine with no prompt at either end",
    Review.OPTIONS: "{about} has options this build does not understand, so the program behind them is a guess",
    Review.ESCALATION: "{about} runs with rights this session does not have",
    Review.IRREVERSIBLE: "{about} cannot be undone",
    Review.ENVIRONMENT: "{about} decides what code a program loads before it starts",
    Review.SCRIPT: "{about} is a file this workspace runs as a program",
    Review.EGRESS: "{about} reaches a machine that is not this one, and neither direction is read here",
    Review.HOOK: "{about} runs when this command does, whether or not the command was written for it",
    Review.OVERWRITE: "{about} is already there, and this command writes over it",
    Review.SHELL: (
        "{about} opens a shell of its own when nothing is named to run, and nothing typed into it is read here"
    ),
    Review.PACKAGE: "{about} runs the scripts the package carries, and nothing on this line says what they do",
}
"""What each reason says, with ``{about}`` the program, wrapper or host it is about.
One table because the kind is for a client and the sentence is for a person, and two places deciding
what a kind means is how the two drift; the text a reason carries, when it has any, is appended.
"""

_QUOTED = 160
"""How much of a carried command line a reason quotes: enough to recognise."""

ENVIRONMENT_CODE: Mapping[str, str] = {
    "BASH_ENV": "a startup file",
    "EDITOR": "a program",
    "ENV": "a startup file",
    "GIT_ASKPASS": "a program",
    "GIT_EDITOR": "a program",
    "GIT_EXTERNAL_DIFF": "a program",
    "GIT_PROXY_COMMAND": "a program",
    "GIT_SSH": "a program",
    "GIT_SSH_COMMAND": "a program",
    "LD_AUDIT": "a library",
    "LD_PRELOAD": "a library",
    "LESSOPEN": "a program",
    "NODE_OPTIONS": "an option set",
    "PAGER": "a program",
    "PATH": "a list of places programs are looked for in",
    "PERL5OPT": "an option set",
    "PYTHONSTARTUP": "a startup file",
    "RUBYOPT": "an option set",
    "VISUAL": "a program",
}
"""The variables whose value is code, and what the value is.

An assignment on a command line is how a wrapper is told to change what runs, and these are the names
whose value is loaded or executed by something the program starts: a preloaded library runs inside the
process before its first instruction, a startup file is read before the script that was asked for, and a
program named here is what another program execs in place of the editor or the pager it would have chosen.
``PATH`` is the same fact one step out: it decides which file a name on the command line resolves to.

The list is a policy and not a complete one. What is not here is still a way to run code, and what is here
is what a build does by accident as well as what an attacker does on purpose.
"""


def environment_reasons(argv: Sequence[str]) -> tuple[Reason, ...]:
    """The assignments on *argv* that decide what code a program loads before it starts.

    Every token is read: an assignment may stand in front of the program, behind ``env``, or after the
    name of a program that exports what it is given, and none of those positions is the wrapper's spec's
    business. A token that is not an assignment, or whose name says nothing about code, is not a reason.

    The value travels with the reason, because a library named on the line is the part a person has to
    recognise: ``LD_PRELOAD`` alone does not say whether it loads ``libc`` or somebody's payload.
    """
    reasons: list[Reason] = []
    for token in argv:
        name, has_value, value = token.partition("=")
        if not has_value or not _ASSIGNMENT.fullmatch(f"{name}="):
            continue
        kind = ENVIRONMENT_CODE.get(name.upper())
        if kind is not None:
            reasons.append(Reason(Review.ENVIRONMENT, f"{name.upper()}, {kind}", value))
    return tuple(dict.fromkeys(reasons))


@dataclass(frozen=True, slots=True)
class Reason:
    """One thing this build could not answer for: what kind, about what, and the text behind it."""

    kind: Review
    detail: str = ""
    """The program, the wrapper and its option, the host — whatever the sentence says ``{about}``."""
    text: str = ""
    """The command line the reason is about, when there is one (``-c``'s code, ``env -S``'s argument)."""

    def says(self) -> str:
        """The sentence a person reads: what kind, about what, and — quoted — the text it carries."""
        said = REVIEW_SAYS[self.kind].format(about=self.detail or "this call")
        return f"{said}: {_quoted(self.text)}" if self.text else said


def egress_reasons(argv: Sequence[str]) -> tuple[Reason, ...]:
    """What about *argv* leaves this machine.

    Two shapes and one sentence: a program whose work is another machine (:data:`NET_CLIENTS`), and a word
    that is a URL, which is what a clone, an install and a download all look like. The word is carried so a
    person reads the destination they are agreeing to, and the sentence says the thing argv cannot — that
    what goes out and comes back is not read here.
    """
    scan = unwrap_command(argv)
    if not scan.command:
        return ()
    url = next((token for token in scan.command[1:] if "://" in token), "")
    if scan.base not in NET_CLIENTS:
        return (Reason(Review.EGRESS, scan.base, url),) if url else ()
    if not url:
        url = next((token for token in scan.command[1:] if ":" in token and not token.startswith("-")), "")
    return (Reason(Review.EGRESS, scan.base, url),)


def reasons_for(argv: Sequence[str]) -> tuple[Reason, ...]:
    """What about *argv* this build cannot answer for, read off one scan of it.

    Empty for a command nothing is in doubt about, which is most of them. The order is the order a person
    reading one line wants: what the program is, then what the chain around it does.
    """
    scan = unwrap_command(argv)
    reasons: list[Reason] = list(environment_reasons(argv))
    if scan.unparsed:
        reasons.append(Reason(Review.OPTIONS, scan.unparsed))
    if scan.shell:
        reasons.append(Reason(Review.SHELL, scan.shell))
    if is_interpreter(scan.base):
        reasons.append(Reason(Review.INTERPRETER, scan.base, code_of(scan.command).text))
    elif "/" in scan.command[0]:
        # A program named by its path is a file the workspace runs, so what it does is its text — and a build
        # that declined to read it would be asking somebody to allow a program nobody can see.
        reasons.append(Reason(Review.SCRIPT, scan.command[0]))
    reasons.extend(code_option_reasons(scan.command))
    reasons.extend(_subordinate(scan.command))
    reasons.extend(egress_reasons(argv))
    reasons.extend(Reason(Review.DETACHED, name) for name in scan.self_review)
    quoted = {reason.text for reason in reasons if reason.text}
    reasons.extend(
        Reason(Review.COMMAND_STRING, span.label, span.text) for span in scan.command_strings if span.text not in quoted
    )
    remote = scan.remote
    if remote is not None and remote.shell:
        reasons.append(Reason(Review.REMOTE_SHELL, f"{remote.wrapper} {remote.host}"))
    elif remote is not None and remote.batch:
        reasons.append(Reason(Review.REMOTE_BATCH, f"{remote.wrapper} {remote.host}"))
    reasons.extend(Reason(Review.ESCALATION, name) for name in escalators_in_chain(argv))
    for nested in scan.nested:
        # A program ``find -exec`` runs is judged as the command it is, escalation and irreversibility
        # alike, because those judgements are the same ones about a different argv.
        reasons.extend(reasons_for(nested))
    irreversibles = _undoable(scan)
    if irreversibles:
        reasons.extend(irreversibles)
    return tuple(dict.fromkeys(reasons))


def _subordinate(command: Sequence[str]) -> tuple[Reason, ...]:
    """The reason a program's own word carries, when it carries one."""
    found = subcommand_reason(command)
    return () if found is None else (found,)


def _undoable(scan: UnwrappedCommand) -> tuple[Reason, ...]:
    """The reasons this command cannot be taken back: what it removes, and what it installs over itself.

    Three questions with three tables — ``find -delete`` takes away what its predicates matched,
    :data:`_GIT_IRREVERSIBLE` names the words that rewrite what others already have, and
    :data:`_INSTALLERS` the ones that run a package's own scripts. Read off the scan so a ``git`` behind
    a wrapper is judged as the ``git`` it is.
    """
    asked = (git_is_irreversible(scan.command), installer_reason(scan.command), find_deletes(scan))
    return tuple(one for one in asked if one is not None)


def find_deletes(scan: UnwrappedCommand) -> Reason | None:
    """The reason a ``find`` cannot be answered for, or ``None`` when it only looks.

    ``-delete`` takes away every file the predicates matched, and it matched them by a rule this build
    never saw — which is the same thing ``git clean`` is refused for. Read off the scan, so that a
    ``find`` behind a wrapper is judged as the ``find`` it is.
    """
    if scan.base != "find":
        return None
    words = {basename(token) for token in scan.command[1:]}
    if "-delete" not in words:
        return None
    return Reason(Review.IRREVERSIBLE, "find -delete")


def git_is_irreversible(command: Sequence[str]) -> Reason | None:
    """The reason a git command cannot be answered for, or ``None`` when it is one git can.

    Git's global options come before the subcommand (``git -c k=v -C dir status``) and a few of them take
    their value as the next token, which is the whole difficulty of reading git's own argv. What is at
    stake afterwards is not the program — it is the subcommand, and the words that make it take something
    away that cannot be put back (``_GIT_IRREVERSIBLE``).
    """
    parsed = git_subcommand(command)
    if parsed is None:
        return None
    subcommand, rest = parsed
    words = _GIT_IRREVERSIBLE.get(subcommand)
    if words is None:
        return None
    if not words:
        return Reason(Review.IRREVERSIBLE, f"git {subcommand}")
    said = next((token for token in rest if any(_word_in(token, word) for word in words)), None)
    return None if said is None else Reason(Review.IRREVERSIBLE, f"git {subcommand} {said}")


def git_subcommand(command: Sequence[str]) -> tuple[str, tuple[str, ...]] | None:
    """The subcommand of a git command and its own arguments, or ``None`` when this is not git's.

    Git's global options come before the subcommand, and a few of them take their value as the next token,
    which is the whole difficulty of reading git's own argv. Two things ask: what a subcommand can take
    away (``git_is_irreversible``), and which tool already answers for it (``alternatives``).
    """
    if not command or basename(command[0]) != "git":
        return None
    index = 1
    while index < len(command):
        token = command[index]
        if not token.startswith("-"):
            return token, tuple(command[index + 1 :])
        index += 2 if token in _GIT_GLOBAL_VALUES else 1
    return None


def _word_in(token: str, word: str) -> bool:
    """Whether one argument says *word*: exactly, as a ``--flag=value``, or inside a short cluster."""
    if token == word:
        return True
    if word.startswith("--"):
        return token.startswith(f"{word}=")
    clustered = token.startswith("-") and not token.startswith("--")
    return clustered and len(word) > 1 and word[1] in token[1:]


def _quoted(text: str) -> str:
    """One line of carried text: newlines flattened, and cut where a question stops being readable."""
    said = " ".join(text.split())
    return said if len(said) <= _QUOTED else f"{said[:_QUOTED]}…"
