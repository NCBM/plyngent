"""The configuration file: what it may say, and everything it refuses to be read as.

Two halves, neither of which needs a person at a terminal. :func:`plyngent.config.load` is a pure function
of a file and a mapping of the environment, so what it accepts and what it will not start with are asserted
here, with no program to bring up to say anything. The
credential is the one thing worth a real server: a secret that arrived as a value and never as a header
would pass every assertion about ``Settings`` and fail the only one that matters.

Every refusal is a sentence, and the sentence is what a person reads at the terminal — so each case here
asserts the words that name the mistake.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from plyngent import config, places
from plyngent.__main__ import main
from plyngent.kernel.command import DEFAULT_COMMAND_DENYLIST, Nudge
from plyngent.kernel.journal import DEFAULT_CHECKPOINT_ROWS
from plyngent.kernel.lm import ToolCalls
from plyngent.kernel.lm.caps import DEFAULT_MAX_OUTPUT, NO_LIMIT, PromptUpdate, ToolUpdate
from plyngent.kernel.lm.route import Listed, ModelEntry, Posted, PrefixCache, RouteWeb
from plyngent.kernel.lm.thinking import Adaptive, Budget, Effort, Level, Off, Toggle
from plyngent.kernel.model import Request, User
from plyngent.kernel.net.web import DEFAULT_TIMEOUT as WEB_TIMEOUT
from plyngent.kernel.pty.registry import (
    DEFAULT_MAX_PER_SESSION,
    DEFAULT_MAX_SESSIONS,
    DEFAULT_SESSION_OUTPUT_BUDGET,
    Limits,
)
from plyngent.kernel.retry import DEFAULT_RETRY_DEPTH
from plyngent.kernel.running import DEFAULT_RUNNING
from plyngent.kernel.skills import Skills
from plyngent.kernel.subagents import Quota
from plyngent.kernel.trail import TrimOldThinking
from plyngent.kernel.turn import (
    DEFAULT_DEPTH,
    DEFAULT_GOAL_DEPTH,
    DEFAULT_GOALS,
    DEFAULT_PLAN_WAIT_EDIT_SECONDS,
    DEFAULT_ROUNDS,
)
from plyngent.wire.ask import Severity
from plyngent.wire.event import PersistProblem
from tests.loopback import answered

if TYPE_CHECKING:
    from pathlib import Path

    from tests.loopback import Site

ROUTE = """
[[route]]
name = "local"
dialect = "chat-completions"
base = "{base}"
{rest}
[route.models."m"]
max_output = 64
"""
"""One route to the loopback server this module is handed, spelled the way a file spells one. The base is a
placeholder because the port is only known once a server exists, and ``rest`` is where a test puts the
route's own keys: the model table goes last, because everything after a sub-table belongs to it.
"""


def _written(tmp_path: Path, text: str, name: str = "config.toml") -> Path:
    """One file, written where a person would have written it."""
    path = tmp_path / name
    _ = path.write_text(text, encoding="utf-8")
    return path


def test_a_server_is_handed_what_a_program_needs_and_nothing_else(tmp_path: Path) -> None:
    """A program the file starts is somebody else's program: it is found by ``PATH``, and told nothing more.

    ``PATH`` and its neighbours are lent to every server, because a launcher that is not found is a server
    that never speaks. Every other name is the file's to ask for, and this process's credentials are not
    handed over because they happen to be set.
    """
    path = _written(tmp_path, '[[mcp.server]]\nname = "one"\ncommand = ["npx", "server"]\n')

    settings = config.load(path, env={"PATH": "/usr/bin", "HOME": "/home/somebody", "OPENAI_API_KEY": "sk-x"})

    (server,) = settings.mcp.servers
    assert server.env == {"PATH": "/usr/bin", "HOME": "/home/somebody"}, "the lent names, and no others"


def test_a_server_that_draws_is_told_which_display_to_draw_on(tmp_path: Path) -> None:
    """A graphical session is where this program runs, and a server that opens a window has to be told.

    What is lent is the name of a display and the authority to use it. A socket that acts as the person —
    the session bus, the ssh agent — is not lent, because a program holding one can do the person's work
    under their name.
    """
    path = _written(tmp_path, '[[mcp.server]]\nname = "one"\ncommand = ["./server"]\n')

    settings = config.load(
        path,
        env={
            "PATH": "/usr/bin",
            "DISPLAY": ":0",
            "WAYLAND_DISPLAY": "wayland-0",
            "XAUTHORITY": "/run/user/1000/xauth",
            "XDG_RUNTIME_DIR": "/run/user/1000",
            "XDG_SESSION_TYPE": "wayland",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
            "SSH_AUTH_SOCK": "/run/user/1000/ssh-agent",
        },
    )

    (server,) = settings.mcp.servers
    assert server.env["DISPLAY"] == ":0" and server.env["WAYLAND_DISPLAY"] == "wayland-0"
    assert server.env["XDG_SESSION_TYPE"] == "wayland", "which kind of session it is, which the program reads"
    assert "DBUS_SESSION_BUS_ADDRESS" not in server.env, "the session bus acts as the person"
    assert "SSH_AUTH_SOCK" not in server.env, "and so does the agent"


def test_a_server_is_handed_the_names_its_file_asks_for(tmp_path: Path) -> None:
    """``inherit`` is how a server that needs a token says which one, and an unset name is refused."""
    path = _written(
        tmp_path,
        '[[mcp.server]]\nname = "one"\ncommand = ["./server"]\ninherit = ["GITHUB_TOKEN", "TZ"]\n\n'
        '[mcp.server.env]\nTZ = "UTC"\n',
    )

    settings = config.load(path, env={"PATH": "/usr/bin", "GITHUB_TOKEN": "gh-x", "TZ": "Asia/Shanghai"})

    (server,) = settings.mcp.servers
    assert server.env["GITHUB_TOKEN"] == "gh-x", "a name the file asked for is handed over"
    assert server.env["TZ"] == "UTC", "and the file's own value still wins over the borrowed one"

    missing = _written(
        tmp_path, '[[mcp.server]]\nname = "two"\ncommand = ["./server"]\ninherit = ["GITHUB_TOKEN"]\n', name="b.toml"
    )
    with pytest.raises(config.ConfigError, match="does not have it"):
        _ = config.load(missing, env={"PATH": "/usr/bin"})


def test_a_file_that_means_it_can_hand_a_server_everything(tmp_path: Path) -> None:
    """``inherit_all`` is written down because a file that did that meant to, and it is not the default."""
    path = _written(tmp_path, '[[mcp.server]]\nname = "one"\ncommand = ["./server"]\ninherit_all = true\n')

    settings = config.load(path, env={"PATH": "/usr/bin", "OPENAI_API_KEY": "sk-x"})

    (server,) = settings.mcp.servers
    assert server.env == {"PATH": "/usr/bin", "OPENAI_API_KEY": "sk-x"}, "everything, because it said so"


def test_a_program_nobody_configured_is_the_one_this_tree_ships(tmp_path: Path, monkeypatch) -> None:
    """No file at the default place is not an error: it is a kernel with nothing to ask and its own budgets.

    The default place is moved into ``tmp_path`` for the length of this test, because the real one is the
    person's own data directory and a suite may not read or write what is there.
    """
    monkeypatch.setattr(config, "default_path", lambda: tmp_path / "absent" / "config.toml")

    settings = config.load()

    assert settings.routes.routes == ()
    assert settings.persona is None and settings.directives is None, "nothing said is not something empty"
    assert settings.skill_paths == () and settings.discover_skills
    assert settings.journal is None
    assert settings.pty == Limits(), "the budgets this tree shipped with"


def test_a_conversation_holds_four_subagents_unless_the_file_says_otherwise(tmp_path: Path, monkeypatch) -> None:
    """Nobody configured is four open and eight opened: the count that raises a question is twice the other."""
    monkeypatch.setattr(config, "default_path", lambda: tmp_path / "absent" / "config.toml")

    settings = config.load()

    assert settings.subagents == Quota()
    assert settings.subagents.quota == 4
    assert settings.subagents.openings == 8


def test_the_file_counts_how_many_subagents_one_conversation_may_have(tmp_path: Path) -> None:
    """Two numbers, and each is read as the count it is: what stands open, and what was ever opened."""
    path = _written(tmp_path, "[subagents]\nquota = 2\nopen_quota = 7\n")

    settings = config.load(path)

    assert settings.subagents.quota == 2
    assert settings.subagents.openings == 7
    assert Quota(quota=2).openings == 4, "a file that states one number gets twice it"


def test_a_conversation_may_be_allowed_no_subagent_at_all(tmp_path: Path) -> None:
    """``0`` is a real answer here: the tool that opens a child is refused before anything is prepared."""
    path = _written(tmp_path, "[subagents]\nquota = 0\n")

    settings = config.load(path)

    assert settings.subagents.quota == 0
    assert settings.subagents.openings == 0


def test_a_negative_subagent_quota_is_refused(tmp_path: Path) -> None:
    path = _written(tmp_path, "[subagents]\nquota = -1\n")

    with pytest.raises(config.ConfigError):
        _ = config.load(path)


def test_the_default_place_is_the_configuration_directory_of_this_program() -> None:
    """One machine's configuration is one directory, and it is the one a person edits and a backup keeps."""
    assert config.default_path() == places.config() / config.CONFIG_FILE, "the file is filed under the app's name"
    assert config.default_path().parent.name == "plyngent", "which is the directory this program is installed as"


def test_a_file_the_flag_named_has_to_be_there(tmp_path: Path) -> None:
    """A person who typed a path meant it, and starting with the defaults instead would ignore them."""
    with pytest.raises(config.ConfigError, match="does not exist"):
        _ = config.load(tmp_path / "nothing.toml")


def test_a_flag_that_names_nothing_is_one_line_and_an_exit_code(tmp_path: Path) -> None:
    """The program reads the file before it takes a terminal, so a bad one is a sentence."""
    result = CliRunner().invoke(main, ["--config", str(tmp_path / "nothing.toml")])

    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "does not exist" in result.output


def test_a_key_this_build_does_not_know_is_refused(tmp_path: Path) -> None:
    """An unknown key is a typo whose effect a person cannot see, so the file is not read at all."""
    path = _written(tmp_path, "[agent]\npersna = 'x'\n")

    with pytest.raises(config.ConfigError, match="persna"):
        _ = config.load(path)


def test_a_model_that_omits_its_output_ceiling_takes_the_program_default(tmp_path: Path) -> None:
    """``max_output`` is a program-wide number: a model that states nothing gets the one nobody had to write.

    A file that had to write a ceiling for every id would make a person copy one decision down a table, and
    an id discovered from an endpoint states no number at all — so the cap has a default, and a table
    written by ``--persist`` is a list of names.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[route.models."m"]\npictures = true\n',
    )

    route = config.load(path).routes.named("one")

    assert route is not None
    assert route.models[0].caps.max_output == DEFAULT_MAX_OUTPUT, "the kernel's own number, and not an absence"
    assert route.models[0].caps.pictures is True, "and what the table did state is still what it gets"
    settings = config.load(path)
    route = settings.routes.named("one")

    assert route is not None
    assert route.models[0].caps.max_output == DEFAULT_MAX_OUTPUT, "the kernel's own number, and not an absence"
    assert route.models[0].caps.pictures is True, "and what the table did state is still what it gets"
    settings = config.load(path)
    route = settings.routes.named("one")

    assert route is not None
    assert route.models[0].caps.max_output == DEFAULT_MAX_OUTPUT, "the program's own number, from the kernel's table"


def test_a_file_can_ask_for_no_limit_at_either_place_it_states_one(tmp_path: Path) -> None:
    """Zero is "let the endpoint decide", and it is a number the two places a ceiling is written both take.

    No second shape is needed for it: ``[agent]`` states it for the program and a model's own row overrides
    it, exactly as a stated number does — and which rows may say it is the dialect's question, asked where
    the file is read.
    """
    path = _written(
        tmp_path,
        "[agent]\nmax_output = 0\n\n"
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[route.models."m"]\nmax_output = 64\n',
    )

    route = config.load(path).routes.named("one")

    assert route is not None
    assert route.unlisted.max_output == NO_LIMIT, "the program asked for none, and the route's own row says so"
    assert route.models[0].caps.max_output == 64, "and a model that states a number still gets that number"


def test_a_route_that_cannot_leave_the_field_out_may_not_ask_for_no_limit(tmp_path: Path) -> None:
    """``messages`` requires an answer's room, so a file that asks for none there is refused, not translated.

    The sentence names the row to fix, because the number can only come from the file: a request with no
    ``max_tokens`` is refused by that endpoint on every turn, and inventing one here would be this build
    deciding what a conversation may answer.
    """
    inherited = _written(
        tmp_path,
        '[agent]\nmax_output = 0\n\n[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://x"\n',
    )
    named = _written(
        tmp_path,
        '[[route]]\nname = "two"\ndialect = "messages"\nbase = "http://x"\n\n[route.models."m"]\nmax_output = 0\n',
        name="named.toml",
    )

    with pytest.raises(config.ConfigError, match="route 'one' asks for no limit"):
        _ = config.load(inherited)
    with pytest.raises(config.ConfigError, match="model 'm' of route 'two' asks for no limit"):
        _ = config.load(named)


def test_rules_that_disagree_about_one_models_answer_are_refused(tmp_path: Path) -> None:
    """Protocol and caps are checked after every matching row, because no row states the pair alone.

    One rule names the protocol that needs an answer's room and another leaves the room to the endpoint:
    either row is fine on its own, and the model they answer for is one no request could be made of.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[[route.model_rule]]\nmatch = ["*"]\ndialect = "messages"\nmax_output = 1234\n'
        '\n[[route.model_rule]]\nmatch = ["*"]\nmax_output = 0\n'
        '\n[route.models."m"]\n',
    )

    with pytest.raises(config.ConfigError, match="model 'm' of route 'one' asks for no limit"):
        _ = config.load(path)


def test_an_exact_model_can_answer_for_what_the_rules_leave_unsaid(tmp_path: Path) -> None:
    """The same rules are fine for a model whose own row states the room they left to the endpoint."""
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[[route.model_rule]]\nmatch = ["*"]\ndialect = "messages"\nmax_output = 1234\n'
        '\n[[route.model_rule]]\nmatch = ["*"]\nmax_output = 0\n'
        '\n[route.models."m"]\nmax_output = 64\n',
    )

    route = config.load(path).routes.named("one")

    assert route is not None
    asked = route.asking("m")
    assert asked is not None and asked.dialect == "messages" and asked.caps.max_output == 64


def test_a_model_overrides_the_global_output_ceiling(tmp_path: Path) -> None:
    """The file's default is what a model inherits, and a stated field is what that model gets."""
    path = _written(
        tmp_path,
        "[agent]\nmax_output = 32\ncontext_window = 1000\ncontext_limit = 500\n"
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[route.models."m"]\n'
        '[route.models."n"]\nmax_output = 8\ncontext_window = 4\ncontext_limit = 0\n',
    )

    settings = config.load(path)
    route = settings.routes.named("one")

    assert route is not None
    assert route.models[0].caps.max_output == 32
    assert route.models[0].caps.context_window == 1000
    assert route.models[0].caps.working_window == 500
    assert route.models[1].caps.context_limit == 0
    assert route.models[1].caps.max_output == 8
    assert route.models[1].caps.context_window == 4
    assert settings.max_tool_result_chars == 32_000


def test_a_cached_directory_supplies_a_protocol_and_an_explicit_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("plyngent.places.cache", lambda: tmp_path)
    cache = tmp_path / "models.dev"
    cache.mkdir()
    _ = (cache / "api.json").write_text(
        '{"vendor":{"id":"vendor","npm":"@ai-sdk/openai-compatible","api":"https://other.invalid",'
        '"models":{"m":{"id":"m","limit":{"context":90000,"input":80000,"output":512}}}}}',
        encoding="utf-8",
    )
    path = _written(
        tmp_path,
        "\n".join(
            (
                "[[route]]",
                'name = "one"',
                'provider = "vendor"',
                'base = "https://local.invalid"',
                "[[route.model_rule]]",
                'match = ["alias-*"]',
                'catalog_model = "m"',
                "[route.models.alias-off]",
                "catalog = false",
                "[route.models.alias-small]",
                "context_window = 50000",
            )
        ),
    )
    routes = config.load(path).routes
    for name, window in (("m", 90000), ("M", 0), ("alias-a", 90000), ("alias-off", 0), ("alias-small", 50000)):
        asked = routes.asking("one", name)
        assert asked is not None and asked.dialect == "chat-completions"
        assert asked.model == name and asked.base == "https://local.invalid"
        assert asked.caps.context_window == window
        if window:
            assert asked.caps.max_input == 80000
            assert asked.caps.max_output == 512
    _ = path.write_text(
        "[agent]\ncontext_window = 70000\nmax_input = 0\n" + path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    selected = config.load(path).routes.asking("one", "m")
    assert selected is not None
    assert selected.caps.context_window == 70000
    assert selected.caps.max_input == 0
    assert selected.caps.max_output == 512


def test_a_route_has_one_credential(tmp_path: Path) -> None:
    """``secret`` and ``secret_from_env`` are the two forms, and a route names one of them."""
    both = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        'secret = "literal"\nsecret_from_env = "KEY"\n\n[route.models."m"]\nmax_output = 8\n',
    )
    with pytest.raises(config.ConfigError, match="one credential"):
        _ = config.load(both)

    literal = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        'secret = "literal"\n\n[route.models."m"]\nmax_output = 8\n',
        name="literal.toml",
    )
    route = config.load(literal).routes.named("one")
    assert route is not None and route.secret == "literal"


def test_assume_public_is_the_ranges_the_file_names(tmp_path: Path) -> None:
    """A synthetic address range is a value the file states, and a word that is not a range is refused."""
    path = _written(tmp_path, '[net]\nassume_public = ["198.18.0.0/15"]\n')

    settings = config.load(path)

    assert [str(one) for one in settings.assume_public] == ["198.18.0.0/15"]
    bad = _written(tmp_path, '[net]\nassume_public = ["not-a-range"]\n', name="bad.toml")
    with pytest.raises(config.ConfigError, match="not an address range"):
        _ = config.load(bad)


def test_a_server_at_none_is_not_asked(tmp_path: Path) -> None:
    """``severity = "none"`` is a server whose calls are not questions."""
    path = _written(
        tmp_path,
        '[[mcp.server]]\nname = "local"\ncommand = ["server"]\nseverity = "none"\n',
    )

    settings = config.load(path)

    assert settings.mcp.servers[0].severity is Severity.NONE


def test_a_route_that_never_states_its_window_is_a_route_without_a_denominator(tmp_path: Path) -> None:
    """``context_window`` is the opposite case: it changes nothing a request carries, so silence is allowed.

    A third-party endpoint's window is a fact its provider knows and this file may not, and a required
    field would refuse a configuration that was complete apart from a number nothing is sent with.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[route.models."m"]\nmax_output = 8\n',
    )

    settings = config.load(path)
    route = settings.routes.named("one")

    assert route is not None, "the file named it, so the table has it"
    assert route.models[0].caps.context_window == 0, "zero is 'this model never said'"


def test_a_dialect_this_build_does_not_speak_is_refused(tmp_path: Path) -> None:
    """A route naming a dialect nobody implemented is an endpoint nothing can post to, said at the start."""
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "carrier-pigeon"\nbase = "http://x"\n'
        '\n[route.models."m"]\nmax_output = 8\n',
    )

    with pytest.raises(config.ConfigError, match="carrier-pigeon"):
        _ = config.load(path)


def test_a_route_that_asks_for_a_shape_its_dialect_lacks_is_refused(tmp_path: Path) -> None:
    """Thinking is a shape a dialect has a word for, checked where the file is read.

    The alternative is a body carrying a field the endpoint never reads, and the only report of it a 400
    on the first turn — after a key was spent and a conversation was started.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://x"\n'
        '\n[route.models."m"]\nmax_output = 64\n\n[route.models."m".thinking]\nshape = "effort"\nlevel = "high"\n',
    )

    with pytest.raises(config.ConfigError, match="no word for"):
        _ = config.load(path)


def test_a_thinking_shape_is_read_into_the_value_the_dialect_writes(tmp_path: Path) -> None:
    """The file's shape is the value the dialect has a branch for, on either wire."""
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://x"\n'
        '\n[route.models."m"]\nmax_output = 64\n\n[route.models."m".thinking]\nshape = "budget"\ntokens = 8000\n',
    )

    route = config.load(path).routes.named("one")

    assert route is not None and route.models[0].caps.thinking == Budget(tokens=8000)

    speaking = _written(
        tmp_path,
        '[[route]]\nname = "two"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[route.models."m"]\nmax_output = 64\n\n[route.models."m".thinking]\nshape = "toggle"\nenabled = false\n',
        name="toggle.toml",
    )

    other = config.load(speaking).routes.named("two")

    assert other is not None and other.models[0].caps.thinking == Toggle(enabled=False), (
        "a vendor's own switch is a shape like any other"
    )


def test_a_cap_a_dialect_obeys_is_spelled_as_the_model_is_asked(tmp_path: Path) -> None:
    """``pictures`` and ``tools`` are the model's two, and a route that states them is read as it meant.

    Both are words: "one call
    at a time" and "a batch" are today's, and a limit that is a number is a different fact.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://x"\n'
        '\n[route.models."m"]\nmax_output = 8\npictures = true\ntools = "parallel"\n',
    )

    route = config.load(path).routes.named("one")

    assert route is not None
    assert route.models[0].caps.pictures is True
    assert route.models[0].caps.tools is ToolCalls.PARALLEL


def test_a_route_offers_its_models_as_a_table_of_their_own(tmp_path: Path) -> None:
    """One gateway, several models, and what each of them can do is its own fact.

    The order is the file's, because that is the order the list will be read in, and one model's numbers
    never stand for another's.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[route.models."small"]\nmax_output = 64\n'
        '\n[route.models."big"]\nmax_output = 4096\npictures = true\n',
    )

    route = config.load(path).routes.named("one")

    assert route is not None
    assert [(one.name, one.caps.max_output, one.caps.pictures) for one in route.models] == [
        ("small", 64, False),
        ("big", 4096, True),
    ]


def test_a_model_that_states_nothing_is_a_name_and_the_program_s_defaults(tmp_path: Path) -> None:
    """Naming a model and describing it are two decisions, and a file may make only the first.

    ``{}`` is a model whose every number the program supplies — the same caps a model gets when it says
    nothing about one field, applied to all of them. A route whose models are all named this way is the
    ordinary case: one gateway serves several ids and most of them answer the same way.
    """
    path = _written(
        tmp_path,
        '[agent]\nmax_output = 512\n\n[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        "\n[route.models]\nsmall = {}\nlarge = {}\n",
    )

    route = config.load(path).routes.named("one")

    assert route is not None
    assert [one.name for one in route.models] == ["small", "large"], "the order the file named them in"
    assert {one.caps.max_output for one in route.models} == {512}, "and each takes the file's own default"


def test_a_route_that_names_no_model_is_a_route_somebody_is_trying_out(tmp_path: Path) -> None:
    """A model table is a description, so a route that describes nothing is still a route.
    A new profile is a base, a dialect and a key — the ids an endpoint answers are usually not something a
    person can type from memory, and a file that could not be started without them would make "try this
    endpoint" impossible. What an id it does not describe is asked with is the ``[agent]`` defaults, which
    is the same row every field a described model leaves out falls back to.
    """
    path = _written(
        tmp_path,
        "[agent]\nmax_output = 512\ncontext_window = 4096\n"
        '[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://x"\n',
    )

    route = config.load(path).routes.named("one")

    assert route is not None and route.models == (), "nothing was described, and nothing had to be"
    assert route.unlisted.max_output == 512 and route.unlisted.context_window == 4096, (
        "and an id nobody described is asked with the file's own numbers"
    )


def test_a_model_can_override_the_routes_dialect_and_cache_policy(tmp_path: Path) -> None:
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\nprefix_cache = "implicit"\n'
        '\n[route.models."resp"]\nmax_output = 8\ndialect = "responses"\n'
        '\n[route.models."plain"]\nmax_output = 8\nprefix_cache = "none"\n',
    )

    settings = config.load(path)
    route = settings.routes.named("one")

    assert route is not None
    assert [(one.name, one.dialect, one.prefix_cache) for one in route.models] == [
        ("resp", "responses", None),
        ("plain", "", PrefixCache.NONE),
    ]
    resp = route.asking("resp")
    plain = route.asking("plain")
    assert resp is not None and resp.dialect == "responses" and resp.prefix_cache is PrefixCache.IMPLICIT
    assert plain is not None and plain.dialect == "chat-completions" and plain.prefix_cache is PrefixCache.NONE

    written = config.Writer(settings.source, settings.text).write_models(route.name, route.models, route.unlisted)
    assert written.problem is None
    assert config.load(path).routes.named("one") == route, "overrides survive a model write-back"


def test_a_model_override_of_an_unknown_dialect_is_refused_by_name(tmp_path: Path) -> None:
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[route.models."m"]\ndialect = "not-a-dialect"\n',
    )

    with pytest.raises(config.ConfigError, match="model 'm' of route 'one'"):
        _ = config.load(path)


def test_model_rules_apply_in_file_order_and_exact_models_win(tmp_path: Path) -> None:
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[[route.model_rule]]\nmatch = ["claude-*", "anthropic/*"]\ndialect = "messages"\nmax_output = 16384\n'
        '\n[[route.model_rule]]\nmatch = ["claude-opus-*"]\nmax_output = 32768\n'
        '\n[[route.model_rule]]\nmatch = ["gpt-*"]\ndialect = "responses"\nprefix_cache = "implicit"\n'
        '\n[[route.model_rule]]\nmatch = ["*-mini"]\nmax_output = 8192\n'
        '\n[route.models."gpt-5-mini"]\nmax_output = 4096\n',
    )

    route = config.load(path).routes.named("one")

    assert route is not None
    assert [rule.match for rule in route.model_rules] == [
        ("claude-*", "anthropic/*"),
        ("claude-opus-*",),
        ("gpt-*",),
        ("*-mini",),
    ]
    sonnet = route.asking("claude-sonnet-4-6")
    opus = route.asking("claude-opus-4-6")
    mini = route.asking("gpt-5-mini")
    retired = route.asking("retired")
    assert sonnet is not None and sonnet.dialect == "messages" and sonnet.caps.max_output == 16384
    assert opus is not None and opus.dialect == "messages" and opus.caps.max_output == 32768
    assert mini is not None and mini.dialect == "responses" and mini.caps.max_output == 4096
    assert mini.prefix_cache is PrefixCache.IMPLICIT
    assert retired is not None and retired.dialect == "chat-completions"
    assert retired.caps.max_output == DEFAULT_MAX_OUTPUT and retired.prefix_cache is PrefixCache.NONE
    upper = route.asking("CLAUDE-sonnet-4-6")
    assert upper is not None and upper.dialect == "chat-completions", "globs match case-sensitively"


def test_route_session_headers_keep_the_configured_header_names(tmp_path: Path) -> None:
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        'session_headers = ["x-opencode-session", "CommandCode-Session-Id"]\n',
    )

    route = config.load(path).routes.named("one")

    assert route is not None
    assert route.session_headers == ("x-opencode-session", "CommandCode-Session-Id")


def test_invalid_or_colliding_session_headers_are_refused(tmp_path: Path) -> None:
    cases = (
        ("invalid", 'session_headers = ["Bad Header"]\n', "not a valid HTTP header name"),
        ("duplicate", 'session_headers = ["X-Session-Id", "x-session-id"]\n', "more than once"),
        ("reserved", 'session_headers = ["Authorization"]\n', "collides"),
        ("configured", 'headers = { X-Trace = "1" }\nsession_headers = ["x-trace"]\n', "collides"),
    )
    for name, rest, match in cases:
        path = _written(
            tmp_path,
            f'[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n{rest}',
            name=f"{name}.toml",
        )
        with pytest.raises(config.ConfigError, match=match):
            _ = config.load(path)


def test_a_model_rule_needs_a_match_and_a_known_dialect(tmp_path: Path) -> None:
    empty = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[[route.model_rule]]\ndialect = "responses"\n',
    )
    with pytest.raises(config.ConfigError, match="model rule 1 of route 'one'"):
        _ = config.load(empty)

    unknown = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[[route.model_rule]]\nmatch = ["*"]\ndialect = "not-a-dialect"\n',
    )
    with pytest.raises(config.ConfigError, match="model rule 1 of route 'one'"):
        _ = config.load(unknown)


def test_a_model_asking_for_a_shape_its_dialect_lacks_is_refused_by_name(tmp_path: Path) -> None:
    """Every model gets the check the route's own caps get, and the sentence says which one."""
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://x"\n\n[route.models."m"]\nmax_output = 8\n'
        '\n[route.models."thinker"]\nmax_output = 64\n\n[route.models."thinker".thinking]\nshape = "template"\n',
    )

    with pytest.raises(config.ConfigError, match="model 'thinker' of route 'one'"):
        _ = config.load(path)


def test_a_route_states_how_all_of_its_models_are_asked_to_think(tmp_path: Path) -> None:
    """One wire, one word: a route says how its models think, and a model of it says nothing extra.

    The shapes are the wire's — a token budget or the model's own choice on ``messages``, an effort level
    on ``responses`` — so one program-wide shape is not a thing every route can honour, and a decision made
    for a route must not have to be copied down the table of every id that route answers.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://x"\n'
        '\n[route.thinking]\nshape = "adaptive"\n'
        '\n[route.models."talker"]\nmax_output = 64\n'
        '\n[route.models."thinker"]\nmax_output = 64\n'
        '\n[route.models."thinker".thinking]\nshape = "budget"\ntokens = 8000\n',
    )

    route = config.load(path).routes.named("one")

    assert route is not None
    assert route.unlisted.thinking == Adaptive(), "an id the table does not describe is asked the route's way"
    assert [one.caps.thinking for one in route.models] == [Adaptive(), Budget(tokens=8000)], (
        "and a model that states its own shape keeps it"
    )


def test_a_route_stating_a_shape_its_dialect_lacks_is_refused(tmp_path: Path) -> None:
    """A route's own word is a claim about this endpoint, and a claim its wire cannot carry is a mistake."""
    path = _written(
        tmp_path,
        '[[route]]\nname = "one"\ndialect = "messages"\nbase = "http://x"\n'
        '\n[route.thinking]\nshape = "effort"\nlevel = "high"\n',
    )

    with pytest.raises(config.ConfigError, match="route 'one'"):
        _ = config.load(path)


def test_a_program_wide_shape_a_wire_cannot_spell_asks_nothing_on_that_route(tmp_path: Path) -> None:
    """An inherited shape is a default and not a claim, so a wire without the word for it still loads.

    ``[agent]`` answers for a whole program and the wires spell thinking differently: one level for the
    route that has the word, and nothing at all for the route that has none. Refusing the file instead
    would make every route pay for the most specific shape any of them needs.
    """
    path = _written(
        tmp_path,
        '[agent.thinking]\nshape = "effort"\nlevel = "high"\n'
        '[[route]]\nname = "words"\ndialect = "messages"\nbase = "http://x"\n'
        '[[route]]\nname = "levels"\ndialect = "responses"\nbase = "http://x"\n',
    )

    settings = config.load(path)
    words = settings.routes.named("words")
    levels = settings.routes.named("levels")

    assert words is not None and words.unlisted.thinking == Off(), "the wire with no word for it asks nothing"
    assert levels is not None and levels.unlisted.thinking == Effort(level=Level.HIGH), (
        "and the wire that has the word is asked it"
    )


def test_a_complete_model_keeps_its_capacity_across_matching_rules(tmp_path: Path) -> None:
    path = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "messages"\nbase = "http://x"\n'
        '[[route.model_rule]]\nmatch = ["*"]\nmax_output = 1024\n',
    )
    settings = config.load(path)
    route = settings.routes.named("local")
    assert route is not None
    models = (ModelEntry(name="small", caps=route.unlisted),)
    written = config.Writer(settings.source, settings.text).write_models(route.name, models, route.unlisted)
    assert written.problem is None
    again = config.load(path).routes.named("local")
    assert again is not None
    small = again.asking("small")
    assert small is not None and small.caps == route.unlisted


def test_a_write_back_keeps_a_field_a_model_states_beside_a_rule(tmp_path: Path) -> None:
    """A number equal to the route's own is still that model's word, because a rule would take the field.

    The write-back compares nothing here: an id that states a field writes it, so reading the file again
    finds the same id asked with the number somebody wrote for it, whatever the rules matching it say.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "messages"\nbase = "http://x"\n'
        '\n[[route.model_rule]]\nmatch = ["*"]\nmax_output = 1024\n'
        f'\n[route.models."small"]\nmax_output = {DEFAULT_MAX_OUTPUT}\n',
    )
    settings = config.load(path)
    route = settings.routes.named("local")
    assert route is not None
    asserted = route.asking("small")
    assert asserted is not None and asserted.caps.max_output == DEFAULT_MAX_OUTPUT

    written = config.Writer(settings.source, settings.text).write_models(route.name, route.models, route.unlisted)

    assert written.problem is None
    again = config.load(path).routes.named("local")
    assert again is not None
    small = again.asking("small")
    other = again.asking("other")
    assert small is not None and small.caps.max_output == DEFAULT_MAX_OUTPUT, "the model keeps its own number"
    assert other is not None and other.caps.max_output == 1024, "and the rule still answers for every other id"


def test_a_listing_s_prompt_fact_is_written_down_and_read_back(tmp_path: Path) -> None:
    """The two facts a listing states about a model are the file's to keep once an id is discovered.

    Both halves survive a write-back: what the endpoint said about the tool block, and what it said about a
    prompt arriving late, are keys a model row states and reads back as the same caps.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "messages"\nbase = "http://x"\n',
    )
    settings = config.load(path)
    route = settings.routes.named("local")
    assert route is not None
    described = route.described(
        (Listed(name="small", tool_update=ToolUpdate.IN_HISTORY, prompt_update=PromptUpdate.IN_HISTORY),)
    )

    written = config.Writer(settings.source, settings.text).write_models(route.name, described, route.unlisted)

    assert written.problem is None
    text = path.read_text(encoding="utf-8")
    assert "tool_update" in text and "prompt_update" in text, "both facts the listing stated are written"
    again = config.load(path).routes.named("local")
    assert again is not None
    assert again.models == described, "and the rows read back as the ones the endpoint answered for"


def test_a_write_back_leaves_the_file_as_the_kernel_reads_it(tmp_path: Path) -> None:
    """One method, four gates, and a file that says what the kernel holds and nothing more.

    The table written is the one the kernel is serving, and a key that only restates the program's default
    stays out of it: a write-back that said "somebody chose this" about a line they never wrote would be
    making a decision nobody asked for.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "messages"\nbase = "http://x"\n'
        '\n[route.models."small"]\nmax_output = 64\n',
    )
    settings = config.load(path)
    route = settings.routes.named("local")
    assert route is not None

    written = config.Writer(settings.source, settings.text).write_models(route.name, route.models, route.unlisted)

    assert written.problem is None and Path(written.path) == path
    text = path.read_text(encoding="utf-8")
    assert "route.models.small" in text and "max_output = 64" in text, "a number the file chose is still a choice"
    assert "pictures" not in text, "a key that restates a default is not a choice somebody made"
    assert config.load(path).routes.named("local") == route, "and what was written reads back unchanged"


def test_a_write_back_writes_no_default_value(tmp_path: Path) -> None:
    """A model stated as a name alone comes back as a name alone, and the program's numbers stay out.

    Naming a model and stating what it can do are two decisions. A model whose caps are the ones the file's
    ``[agent]`` table already gives it is a name in the file, and a write-back that spelled out those
    numbers would turn "nobody said" into "somebody chose", which is exactly what keeps a table from
    shrinking again once it has been through ``--persist`` once.
    """
    path = _written(
        tmp_path,
        '[agent]\nmax_output = 2048\n\n[[route]]\nname = "local"\ndialect = "messages"\nbase = "http://x"\n'
        '\n[route.models."small"]\n\n[route.models."big"]\nmax_output = 64000\n',
    )
    settings = config.load(path)
    route = settings.routes.named("local")
    assert route is not None

    written = config.Writer(settings.source, settings.text).write_models(route.name, route.models, route.unlisted)

    assert written.problem is None
    text = path.read_text(encoding="utf-8")
    assert text.count("max_output") == 2, "the file's one [agent] number and the one model that stated its own"
    assert "64000" in text and "2048" in text
    plain = config.load(path).routes.named("local")
    assert plain is not None and [one.caps.max_output for one in plain.models] == [2048, 64000]


def test_a_write_back_leaves_the_route_s_own_shape_where_it_was_stated(tmp_path: Path) -> None:
    """A table of names stays a table of names: the route already says how its models think.

    What a row is compared against is the row the route asks an id it does not describe with, so a shape
    stated once on the route is not copied into every id: one decision stays one line, whatever the number
    of models the endpoint happens to offer.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "messages"\nbase = "http://x"\n\n[route.thinking]\nshape = "adaptive"\n',
    )
    settings = config.load(path)
    route = settings.routes.named("local")
    assert route is not None

    written = config.Writer(settings.source, settings.text).write_models(
        route.name, route.described((Listed(name="small"), Listed(name="large"))), route.unlisted
    )

    assert written.problem is None
    text = path.read_text(encoding="utf-8")
    assert text.count("shape = ") == 1, "the one line the route states, and nothing per model"
    again = config.load(path).routes.named("local")
    assert again is not None and [one.name for one in again.models] == ["small", "large"]
    assert {one.caps.thinking for one in again.models} == {Adaptive()}, "and each reads back with the route's shape"


def test_a_file_somebody_edited_is_not_overwritten(tmp_path: Path) -> None:
    """The gate that costs the most to get wrong: an edit made after this process read the file wins."""
    path = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "messages"\nbase = "http://x"\n'
        '\n[route.models."small"]\nmax_output = 64\n',
    )
    settings = config.load(path)
    route = settings.routes.named("local")
    assert route is not None
    _ = path.write_text(path.read_text(encoding="utf-8") + "\n# mine\n", encoding="utf-8")

    written = config.Writer(settings.source, settings.text).write_models(route.name, route.models, route.unlisted)

    assert written.problem is PersistProblem.STALE
    assert path.read_text(encoding="utf-8").endswith("# mine\n"), "and the other person's edit is still there"


def test_a_route_the_file_does_not_declare_has_no_table_to_write(tmp_path: Path) -> None:
    path = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "messages"\nbase = "http://x"\n'
        '\n[route.models."small"]\nmax_output = 64\n',
    )
    settings = config.load(path)
    local = settings.routes.named("local")
    assert local is not None

    written = config.Writer(settings.source, settings.text).write_models("elsewhere", (), local.unlisted)

    assert written.problem is PersistProblem.NOT_IN_FILE


def test_a_write_that_would_not_read_back_is_not_made(tmp_path: Path, monkeypatch) -> None:
    """The last gate before the rename: a document this build cannot read again never reaches the disk."""
    path = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "messages"\nbase = "http://x"\n'
        '\n[route.models."small"]\nmax_output = 64\n',
    )
    settings = config.load(path)
    route = settings.routes.named("local")
    assert route is not None

    def refuse(text: str, where: Path) -> tuple[config.ConfigFile, object]:
        msg = f"{where}: what was written does not read"
        raise config.ConfigError(msg)

    monkeypatch.setattr(config, "_decoded", refuse)
    before = path.read_text(encoding="utf-8")

    written = config.Writer(settings.source, settings.text).write_models(route.name, route.models, route.unlisted)

    assert written.problem is PersistProblem.INVALID
    assert path.read_text(encoding="utf-8") == before, "and nothing was replaced"


def test_the_only_thing_a_configuration_may_be_asked_to_write_is_a_route_s_models() -> None:
    """The surface is one method, which is what makes ``[sandbox]``, ``[plugins]`` and ``[journal].path``
    unreachable: no caller can name a key at all."""
    asked = {name for name in dir(config.Writer) if not name.startswith("_")}

    assert asked == {"write_models"}, "a second writer is a decision somebody has to make here"


def test_a_credential_named_but_not_set_is_refused_and_the_variable_is_named(tmp_path: Path) -> None:
    """One file is one profile, and a profile whose key is missing is not one to fall back from."""
    path = _written(tmp_path, ROUTE.format(base="http://x", rest='secret_from_env = "NOT_SET_ANYWHERE"\n'))

    with pytest.raises(config.ConfigError, match="NOT_SET_ANYWHERE"):
        _ = config.load(path, env={})

    settings = config.load(path, env={"NOT_SET_ANYWHERE": "s3cr3t"})
    route = settings.routes.named("local")
    assert route is not None and route.secret == "s3cr3t", "and the name itself goes no further than here"


def test_two_routes_with_one_name_are_refused(tmp_path: Path) -> None:
    """A name written twice is a session's setting that could mean either, so neither is offered."""
    twice = (
        '[[route]]\nname = "one"\ndialect = "chat-completions"\nbase = "http://x"\n'
        '\n[route.models."m"]\nmax_output = 8\n'
    )

    with pytest.raises(config.ConfigError, match="two routes are named 'one'"):
        _ = config.load(_written(tmp_path, twice + twice))


def test_a_route_may_say_which_implementation_serves_its_web_half(tmp_path: Path) -> None:
    """``provider`` and ``[route.web]`` are the channel's own half: who it is, and what it may be spent on.

    Nothing about them is a second route: the base URL and the key stay the route's, and the numbers are
    overrides of the program's — which is why a route that says nothing here shares nothing.
    """
    path = _written(
        tmp_path,
        ROUTE.format(
            base="http://x",
            rest='provider = "deepseek"\n\n[route.web]\nshare = true\ncount = 3\ntimeout = 5.0\n',
        ),
    )

    route = config.load(path).routes.named("local")

    assert route is not None and route.provider == "deepseek"
    assert route.web == RouteWeb(share=True, count=3, timeout=5.0), "and the three words land where they were meant"


def test_a_provider_this_build_does_not_have_is_refused_and_the_ones_it_has_are_named(tmp_path: Path) -> None:
    """A typo in the one field that decides what a channel can do is refused where a person can see it."""
    path = _written(tmp_path, ROUTE.format(base="http://x", rest='provider = "deepske"\n'))

    with pytest.raises(config.ConfigError, match="does not have") as refused:
        _ = config.load(path)

    assert "deepseek" in str(refused.value), "and the refusal says what it does have"


def test_an_engine_no_route_can_be_configured_with_is_refused(tmp_path: Path) -> None:
    """An engine with no endpoint is named in ``[web].engines``: a route naming it has nothing to give it."""
    path = _written(tmp_path, ROUTE.format(base="http://x", rest='provider = "bing"\n'))

    with pytest.raises(config.ConfigError, match=r"\[web\]\.engines"):
        _ = config.load(path)


def test_a_provider_and_a_dialect_that_do_not_pair_are_refused(tmp_path: Path) -> None:
    """The pair is the implementation's to declare: it knows which wire format it answers in.

    ``bing`` is the one this build ships that no route may be configured with at all, so the pair it
    refuses is every dialect — which is the same statement the test above makes about a route,
    now about the pairing. What matters here is the check itself: a route naming a provider that cannot speak
    its dialect is refused where the file is read, and the sentence names both.
    """
    path = _written(
        tmp_path,
        ROUTE.format(base="http://x", rest='provider = "bing"\n'),
    )

    with pytest.raises(config.ConfigError, match=r"\[web\]\.engines"):
        _ = config.load(path)


def test_a_route_may_ask_a_provider_any_dialect_the_implementation_speaks(tmp_path: Path) -> None:
    """A vendor that speaks all three wires is configured with all three, and none of them is a special case.

    The search and fetch endpoints and a completion are two axes: naming ``deepseek`` says who the endpoint
    is, and the dialect says how the model is asked. Restricting a route to one of them would put a
    conversation's wire format and its web half on the same line for no reason the vendor has.
    """
    for dialect in ("messages", "chat-completions", "responses"):
        path = _written(
            tmp_path,
            ROUTE.format(base="http://x", rest='provider = "deepseek"\n').replace(
                'dialect = "chat-completions"', f'dialect = "{dialect}"'
            ),
            name=f"{dialect}.toml",
        )

        route = config.load(path).routes.named("local")

        assert route is not None and (route.provider, route.dialect) == ("deepseek", dialect)


def test_a_route_that_names_no_provider_may_speak_any_dialect_this_build_knows(tmp_path: Path) -> None:
    """A third-party lookalike needs no provider, and restricting it to one dialect would refuse it."""
    path = _written(
        tmp_path,
        ROUTE.format(base="http://x", rest="").replace('dialect = "chat-completions"', 'dialect = "messages"'),
    )
    route = config.load(path).routes.named("local")

    assert route is not None and (route.provider, route.dialect) == ("", "messages")


def test_a_provider_gives_the_whole_base_and_the_file_may_override_it(tmp_path: Path) -> None:
    """``base`` is one field with two sources, and what reaches the route is always a complete address.

    A route that names a provider and writes no base gets the one the implementation knows — its model
    API's own address, and not a prefix this program finishes. A base the file wrote wins whole, which is
    how the same provider is reached at another region or through a gateway.
    """

    written = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "chat-completions"\nprovider = "deepseek"\n'
        'secret_from_env = "KEY"\n\n[route.models."m"]\nmax_output = 8\n',
        name="default.toml",
    )

    route = config.load(written, env={"KEY": "k"}).routes.named("local")

    assert route is not None and route.base == "https://api.deepseek.com", "the provider's own address, whole"

    overridden = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "chat-completions"\nprovider = "deepseek"\n'
        'base = "https://gateway.example/v1"\nsecret_from_env = "KEY"\n\n[route.models."m"]\nmax_output = 8\n',
        name="overridden.toml",
    )

    other = config.load(overridden, env={"KEY": "k"}).routes.named("local")

    assert other is not None and other.base == "https://gateway.example/v1", "and what the file wrote is kept whole"


def test_a_provider_gives_the_address_of_the_wire_the_route_speaks(tmp_path: Path) -> None:
    """One vendor's model API is one address per wire, so a request posts at its protocol's address.

    The Anthropic-compatible API sits a segment under the root the OpenAI-shaped wires share, so a route
    speaking ``messages`` posts under that segment while its siblings post at the root. The route keeps
    the platform's root, which is the address of the vendor's own endpoints.
    """
    path = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "messages"\nprovider = "deepseek"\n'
        'secret_from_env = "KEY"\n\n[route.models."m"]\nmax_output = 8\n',
        name="messages.toml",
    )

    route = config.load(path, env={"KEY": "k"}).routes.named("local")

    assert route is not None and route.base == "https://api.deepseek.com", "the platform's root, whole"
    asked = route.asking("m")
    assert asked is not None and asked.base == "https://api.deepseek.com/anthropic", (
        "the address of the wire this route speaks"
    )


def test_a_models_dialect_override_takes_the_address_of_that_wire(tmp_path: Path) -> None:
    """The protocol that finally applies chooses the address, whether a rule or a model row named it."""
    path = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "chat-completions"\nprovider = "deepseek"\n'
        'secret_from_env = "KEY"\n'
        '\n[route.models."claude"]\ndialect = "messages"\nmax_output = 8\n'
        '\n[route.models."plain"]\nmax_output = 8\n'
        '\n[[route.model_rule]]\nmatch = ["anthropic-*"]\ndialect = "messages"\n',
    )

    route = config.load(path, env={"KEY": "k"}).routes.named("local")

    assert route is not None
    claude = route.asking("claude")
    plain = route.asking("plain")
    ruled = route.asking("anthropic-one")
    assert claude is not None and claude.base == "https://api.deepseek.com/anthropic", "talked to a model row"
    assert plain is not None and plain.base == "https://api.deepseek.com", "talked to the vendor's root"
    assert ruled is not None and ruled.base == "https://api.deepseek.com/anthropic", "talked to a rule"


def test_a_route_with_no_base_and_no_provider_has_nowhere_to_post(tmp_path: Path) -> None:
    """A base is the one address this program never finishes, so one source of it has to be there."""
    path = _written(
        tmp_path,
        '[[route]]\nname = "local"\ndialect = "chat-completions"\n\n[route.models."m"]\nmax_output = 8\n',
    )

    with pytest.raises(config.ConfigError, match="writes no base"):
        _ = config.load(path)


SHARING = """
[[route]]
name = "ds-a"
dialect = "chat-completions"
base = "https://vendor.example"
provider = "deepseek"

[route.models."m"]
max_output = 64

[route.web]
share = true

[[route]]
name = "ds-b"
dialect = "chat-completions"
base = "https://vendor.example"
provider = "deepseek"

[route.models."m"]
max_output = 64

[route.web]
share = true

[web]
engines = ["deepseek", "bing"]
count = 4
"""
"""Two routes of one implementation, sharing the same accounts, and the web table that names both engines."""


def test_the_web_table_is_which_engines_a_program_has_and_in_what_order(tmp_path: Path) -> None:
    """Written, it is exactly the engines the program has — which is the only way a keyless one arrives."""
    settings = config.load(_written(tmp_path, SHARING))

    assert settings.web.names() == ("deepseek", "bing"), "the order is the order it asks them in"
    assert [(one.name, one.accounts) for one in settings.web.engines] == [
        ("deepseek", ("ds-a", "ds-b")),
        ("bing", ()),
    ], "an account is a route that shared itself, and an engine with nothing to configure has none"
    assert (settings.web.count, settings.web.timeout) == (4, WEB_TIMEOUT), "and the numbers it shares"


def test_the_accounts_a_program_will_spend_are_said_once_for_a_person(tmp_path: Path) -> None:
    """The one line a person reads: which engines, in order, and whose key a search may charge."""
    assert config.load(_written(tmp_path, SHARING)).web.notice() == "deepseek: ds-a → ds-b; bing"


def test_with_no_web_table_a_program_has_the_engines_its_routes_install(tmp_path: Path) -> None:
    """Naming a provider is what installs an engine, and sharing is only about whose key pays."""
    body = """
[[route]]
name = "ds"
dialect = "chat-completions"
base = "https://vendor.example"
provider = "deepseek"

[route.models."m"]
max_output = 64
"""

    settings = config.load(_written(tmp_path, body))

    assert settings.web.names() == ("deepseek",), "one route that names it, so the engine is there"
    assert settings.web.notice() == "deepseek", "and it shares nothing, so it has no account to list"


def test_a_program_whose_routes_name_no_provider_has_no_engine_at_all(tmp_path: Path) -> None:
    assert config.load(_written(tmp_path, ROUTE.format(base="http://x", rest=""))).web.names() == ()


def test_an_engine_the_web_table_names_but_this_build_lacks_is_refused(tmp_path: Path) -> None:
    """A typo in the enable list would be a program with no web tools and no reason why."""
    with pytest.raises(config.ConfigError, match="does not have") as refused:
        _ = config.load(_written(tmp_path, '[web]\nengines = ["googel"]\n'))

    assert "bing" in str(refused.value), "and the refusal says which names would have worked"


def test_a_syntax_error_says_where_it_is(tmp_path: Path) -> None:
    """A line and a column, because that is what a person needs to fix a file they just wrote."""
    with pytest.raises(config.ConfigError, match=r"config\.toml: .*at line \d+ col \d+"):
        _ = config.load(_written(tmp_path, "[agent]\npersona = \n"))


async def test_the_credential_named_in_the_file_is_the_header_the_route_sends(tmp_path: Path, serve) -> None:
    """Against a real server: a variable, a template, and a header on the wire.

    Nothing here is a second code path — ``Posted`` is the model a kernel with routes and no installed model
    asks — so what this asserts is what a session would do: the file says where the secret is, the
    environment holds it, the route's ``auth`` says which header, and a request arrives carrying it. The
    request names the route, because a conversation is what says where it wants to be asked.
    """
    site: Site = serve()
    base = site.says(answered({}))
    path = _written(
        tmp_path,
        ROUTE.format(
            base=f"{base}/v1",
            rest='secret_from_env = "PLYNGENT_TEST_KEY"\nauth = ["x-api-key", "{secret}"]\n',
        ),
    )

    settings = config.load(path, env={"PLYNGENT_TEST_KEY": "s3cr3t"})
    reply = await Posted(settings.routes).respond(
        Request(messages=(User(text="hi"),), route="local", model="m", cache_key="main:0:0")
    )

    assert reply.text == "hello"
    assert site.asked == ["/v1/chat/completions"], "the dialect's path under the route's base"
    assert site.headers[0]["x-api-key"] == "s3cr3t", "the credential arrived where the route said it would"
    assert "authorization" not in site.headers[0], "and not also in the header it was told to replace"


def test_paths_in_the_file_are_taken_against_the_file(tmp_path: Path) -> None:
    """A relative directory means "beside the file", because the file is the thing somebody wrote.

    ``~`` expands for the same reason: both spellings are how a person names a place, and neither may
    depend on the directory the program happened to be started in.
    """
    inside = tmp_path / "settings"
    inside.mkdir()
    path = _written(inside, '[skills]\npaths = ["../mine", "~/theirs"]\n[journal]\npath = "../history.db"\n')

    settings = config.load(path)

    assert settings.skill_paths == (tmp_path / "mine", Path("~/theirs").expanduser())
    assert settings.journal == tmp_path / "history.db"


def test_the_plugins_a_file_enables_are_names_the_program_resolves(tmp_path: Path) -> None:
    """``[plugins] enable`` is a list of entry-point names, and a name is the whole of what a file says.

    What the name brings is a fact about this machine, so it is resolved where a kernel is brought up and
    never here: a frontend that reads a file to reach somebody else's kernel builds nothing.
    """
    chosen = config.load(_written(tmp_path, '[plugins]\nenable = ["acme", "mcp"]\n', "plugins.toml"))

    assert chosen.plugins == ("acme", "mcp")
    assert config.load(_written(tmp_path, "", "plain.toml")).plugins == (), "a program nobody configured has none"
    with pytest.raises(config.ConfigError, match="no plugin named 'nowhere' is installed"):
        _ = config._plugin_declarations(
            config.load(_written(tmp_path, '[plugins]\nenable = ["nowhere"]\n', "bad.toml"))
        )


def test_the_checkpoint_cadence_is_a_number_the_program_may_set(tmp_path: Path) -> None:
    """``[journal] checkpoint_rows`` is how many rows a conversation gathers before its fold is kept.

    A cadence: a smaller number writes the snapshot more often, and a number a fold could
    never be taken at — zero, or less — is refused where the file is read.
    """
    chosen = config.load(_written(tmp_path, "[journal]\ncheckpoint_rows = 8\n", "eight.toml"))
    assert chosen.checkpoint_rows == 8
    assert config.load(_written(tmp_path, "", "plain.toml")).checkpoint_rows == DEFAULT_CHECKPOINT_ROWS, (
        "a program nobody configured writes a fold every sixty-four rows"
    )
    with pytest.raises(config.ConfigError):
        _ = config.load(_written(tmp_path, "[journal]\ncheckpoint_rows = 0\n", "zero.toml"))


def test_the_configured_skill_roots_come_first_and_the_standard_three_still_follow(tmp_path: Path) -> None:
    """``paths`` is a place to look *before* the ones this tree would have looked in anyway.

    ``discover = false`` is the other half: a host that reads only what it was told to, standard three and
    all. With no ``paths`` at all and ``discover`` left alone the answer is byte for byte the list this
    tree had before there was a file to say anything.
    """
    root = tmp_path / "workspace"
    mine = tmp_path / "mine"
    configured = config.load(_written(tmp_path, f'[skills]\npaths = ["{mine.as_posix()}"]\n')).skills(root)

    assert configured.roots[0].path == mine
    assert configured.roots[0].origin == "plyngent" and configured.roots[0].scope == "user"
    assert configured.roots[1:] == Skills.standard(root).roots, "the standard three, unchanged and after it"
    write_root = configured.write_root()
    assert write_root is not None and write_root.path == mine, "a new skill goes into the first one listed"

    alone = config.load(
        _written(tmp_path, f'[skills]\npaths = ["{mine.as_posix()}"]\ndiscover = false\n', "alone.toml")
    )
    assert alone.skills(root).roots == configured.roots[:1], "nothing else is read when discovery is off"

    plain = config.load(_written(tmp_path, "", "plain.toml"))
    assert plain.skills(root).roots == Skills.standard(root).roots


def test_the_file_is_kept_as_it_was_written(tmp_path: Path) -> None:
    """The document survives the read, comments and order included, so an edit need not reflow it.

    Nothing writes yet. What is asserted is the reason ``tomlkit`` is here: a future ``config set`` edits
    the document somebody wrote, and a reader that kept only the values
    could only ever write the file back as a machine would have laid it out.
    """
    path = _written(tmp_path, "# why it is four\n[pty]\nmax_sessions = 4\n")

    settings = config.load(path)

    assert settings.document is not None, "a file that was read is a file whose text is still in hand"
    assert "# why it is four" in settings.document.as_string()
    assert config.Settings().document is None, "a program nobody configured has no file behind it"


def test_the_two_prompt_sections_are_absent_only_until_the_file_says_something() -> None:
    """``None`` and the empty string are two answers: nothing said, and a program that has none.

    A persona of ``""`` is a program saying it has no persona — the section then is not there — which is why
    the file's field is nullable and why this is asserted as a distinction.
    """
    assert config.Settings().persona is None and config.Settings().directives is None

    quiet = config.AgentFile(persona="", tool_directives="")
    assert quiet.persona == "" and quiet.tool_directives == "", "an empty section is a decision, not a default"


def test_the_pty_table_is_the_three_a_terminal_spends(tmp_path: Path) -> None:
    """The one table whose numbers are how much of the host its terminals take."""
    defaults = config.load(_written(tmp_path, "[pty]\n", "empty.toml")).pty

    assert defaults == Limits(
        max_sessions=DEFAULT_MAX_SESSIONS,
        max_per_session=DEFAULT_MAX_PER_SESSION,
        session_output_budget=DEFAULT_SESSION_OUTPUT_BUDGET,
    )

    chosen = config.load(
        _written(
            tmp_path,
            "[pty]\nmax_sessions = 1\nmax_per_session = 1\nsession_output_budget = 4096\n",
            "one.toml",
        )
    ).pty

    assert chosen == Limits(max_sessions=1, max_per_session=1, session_output_budget=4096)


def test_how_many_turns_run_at_once_is_one_number(tmp_path: Path) -> None:
    """`[turn] running` is the process's budget, and a number a kernel could not run one with is refused."""
    assert config.load(_written(tmp_path, "", "none.toml")).turn.running == DEFAULT_RUNNING
    assert DEFAULT_RUNNING == 8
    assert config.load(_written(tmp_path, "[turn]\nrunning = 2\n", "two.toml")).turn.running == 2

    with pytest.raises(config.ConfigError, match="running"):
        _ = config.load(_written(tmp_path, "[turn]\nrunning = 0\n", "zero.toml"))


def test_how_far_one_turn_may_go_is_two_numbers_and_absent_is_no_wall(tmp_path: Path) -> None:
    """`[turn] rounds` is per turn, `soft` is what its wall does, and absent is this tree's own answer.

    Zero rounds is the reading ``Caps.context_window`` gets for the same kind of absence: nobody named a
    number, so nothing here counts rounds at all — which is what makes every unconfigured program the one
    it always was.
    """
    plain = config.load(_written(tmp_path, "", "none.toml"))

    assert plain.turn.rounds == DEFAULT_ROUNDS == 0, "a program nobody configured stops when the model is done"
    assert plain.turn.soft is False, "and a wall it does not have cannot be one that asks"

    chosen = config.load(_written(tmp_path, "[turn]\nrounds = 3\nsoft = true\n", "three.toml"))

    assert (chosen.turn.rounds, chosen.turn.soft) == (3, True)
    with pytest.raises(config.ConfigError, match="rounds"):
        _ = config.load(_written(tmp_path, "[turn]\nrounds = -1\n", "negative.toml"))


def test_how_far_a_chain_may_go_is_three_numbers_and_zero_is_one_of_them(tmp_path: Path) -> None:
    """`[turn] goals`/`depth`/`goal_depth` bound a plan that drives itself, and `0` reads twice.

    ``goals = 0`` is "nobody named a number", the reading ``rounds`` gets, so the chain goes on. ``goal_depth
    = 0`` is a floor: the bottom group is a group a plan may drive from, so a program
    that says nothing drives from any of them — which is the same answer, reached the other way.
    """
    plain = config.load(_written(tmp_path, "", "none.toml")).turn

    assert (plain.goals, plain.depth, plain.goal_depth) == (DEFAULT_GOALS, DEFAULT_DEPTH, DEFAULT_GOAL_DEPTH)
    assert plain.goals == 3, "a program nobody configured drives three turns and stops"
    assert plain.depth == 3, "and its plan may be three groups deep"
    assert plain.goal_depth == 0, "and any group is deep enough to drive from"

    chosen = config.load(_written(tmp_path, "[turn]\ngoals = 0\ndepth = 5\ngoal_depth = 2\n", "chain.toml")).turn

    assert (chosen.goals, chosen.depth, chosen.goal_depth) == (0, 5, 2)
    with pytest.raises(config.ConfigError, match="goal_depth"):
        _ = config.load(_written(tmp_path, "[turn]\ngoal_depth = -1\n", "negative.toml"))


def test_how_long_a_plan_question_waits_is_a_number_a_program_sets(tmp_path: Path) -> None:
    """`[turn] plan_wait_edit_seconds` is how long plan mode's own question waits, and it has to be a wait."""
    plain = config.load(_written(tmp_path, "", "none.toml")).turn

    assert plain.plan_wait_edit_seconds == DEFAULT_PLAN_WAIT_EDIT_SECONDS == 30.0, "half a minute, unwatched"

    chosen = config.load(_written(tmp_path, "[turn]\nplan_wait_edit_seconds = 2.5\n", "plan.toml"))

    assert chosen.turn.plan_wait_edit_seconds == 2.5
    with pytest.raises(config.ConfigError, match="plan_wait_edit_seconds"):
        _ = config.load(_written(tmp_path, "[turn]\nplan_wait_edit_seconds = 0\n", "zero.toml"))


def test_a_second_count_for_cut_answers_is_not_a_setting(tmp_path: Path) -> None:
    """A cut answer is held to `[turn] retry_depth` like every other request, so the old key is a typo now.

    Refused with the file's own name in the sentence, which is the whole point of refusing an unknown key: a
    number somebody meant to take effect must not be read as nothing.
    """
    with pytest.raises(config.ConfigError, match="max_truncation_continues"):
        _ = config.load(_written(tmp_path, "[turn]\nmax_truncation_continues = 0\n", "gone.toml"))


def test_how_deep_a_turn_retries_goes_below_zero_on_purpose(tmp_path: Path) -> None:
    """`[turn] retry_depth` counts attempts, and a negative one is "until somebody stops it".

    It is the one `[turn]` number with no floor: nothing in a configuration file can express "wait for
    ever" as a count, so the sign carries it.
    """
    plain = config.load(_written(tmp_path, "", "none.toml")).turn

    assert plain.retry_depth == DEFAULT_RETRY_DEPTH == 4

    chosen = config.load(_written(tmp_path, "[turn]\nretry_depth = -1\n", "for ever.toml")).turn

    assert chosen.retry_depth == -1, "a negative depth is a real answer, and one the host must keep"
    assert config.load(_written(tmp_path, "[turn]\nretry_depth = 0\n", "never.toml")).turn.retry_depth == 0


def test_how_far_back_an_older_answer_s_thinking_travels_is_three_words(tmp_path: Path) -> None:
    """`[turn] trim_old_thinking` is the projection's one rule about thinking, and a word nobody knows is
    refused where the file is read."""
    plain = config.load(_written(tmp_path, "", "none.toml")).turn

    assert plain.trim_old_thinking is TrimOldThinking.NO, "a program that said nothing keeps every thought"

    for word in ("no", "eager", "lazy"):
        chosen = config.load(_written(tmp_path, f"[turn]\ntrim_old_thinking = {word!r}\n", f"{word}.toml")).turn

        assert chosen.trim_old_thinking.value == word
    with pytest.raises(config.ConfigError, match="trim_old_thinking"):
        _ = config.load(_written(tmp_path, "[turn]\ntrim_old_thinking = 'always'\n", "bad.toml"))


def test_the_kernel_file_says_nothing_about_a_screen(tmp_path: Path) -> None:
    """Every table in ``config.toml`` is read by the kernel, and a client's own tables are in its own file.

    A file that states something the program ignores is a file whose typo nobody can see, so the two tables
    a client answers for itself (``[display]`` and ``[notify]``, in :mod:`plyngent.cli.profile`) are refused
    here as the unknown keys they would be.
    """
    for table in ("[display]\nthoughts = 'hide'\n", "[notify]\nenabled = false\n"):
        with pytest.raises(config.ConfigError, match="unknown field"):
            _ = config.load(_written(tmp_path, table, "screen.toml"))


def test_the_sandbox_is_two_lists_and_its_commands_only_ever_get_longer(tmp_path: Path) -> None:
    """`[sandbox]` is the first real caller of ``WorkspaceConfig``, and `[trash]` of the host's flag."""
    plain = config.load(_written(tmp_path, "", "none.toml"))

    assert plain.sandbox.path_denylist == (), "nothing is denied until a person writes something down"
    assert plain.sandbox.command_denylist == DEFAULT_COMMAND_DENYLIST
    assert plain.trash is True, "a delete goes where it can be taken back"

    chosen = config.load(
        _written(tmp_path, '[sandbox]\npath_denylist = ["/secrets/"]\ncommand_denylist = ["curl"]\n', "mine.toml")
    )

    assert chosen.sandbox.path_denylist == ("/secrets/",)
    assert "curl" in chosen.sandbox.command_denylist
    assert chosen.sandbox.command_denylist > DEFAULT_COMMAND_DENYLIST, (
        "a file adds to the built-in list and never shortens it: taking sudo off would be a way to run as root"
    )
    assert config.load(_written(tmp_path, "[trash]\nenabled = false\n", "no-trash.toml")).trash is False


SERVERS = """
[mcp]
wait_seconds = 0

[[mcp.server]]
name = "files"
command = ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"]

[mcp.server.env]
LOG = "debug"

[[mcp.server]]
name = "lookup"
command = ["./lookup"]
cwd = "servers"
severity = "routine"
"""
"""Two servers: one spelled with every key a row may hold, one with the least a row can be."""


def test_the_file_names_the_servers_this_program_may_ask(tmp_path: Path) -> None:
    """`[mcp]` is what to run, where, and how heavy a call through it is.

    A row is a value: the group a server brings is a fact about a program on the
    other end, and the file can no more name its tools than it can name its version. ``cwd`` is taken
    against the file like every other path, so a person's ``servers`` directory means the one beside the
    file they wrote in.
    """
    settings = config.load(_written(tmp_path, SERVERS))

    assert settings.mcp.wait_seconds == 0.0
    assert [(one.name, one.argv) for one in settings.mcp.servers] == [
        ("files", ("npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp")),
        ("lookup", ("./lookup",)),
    ]
    assert settings.mcp.servers[0].env.items() >= {"LOG": "debug"}.items(), "the file's own name reaches the server"
    assert settings.mcp.servers[0].env != {"LOG": "debug"}, "and this process's environment is under it"
    assert settings.mcp.servers[0].cwd is None
    assert settings.mcp.servers[0].severity is Severity.DANGER, "a server is a program, so its calls are heavy"
    assert settings.mcp.servers[1].cwd == tmp_path / "servers"
    assert settings.mcp.servers[1].severity is Severity.ROUTINE, "and a row may say lighter, by name"


def test_a_program_nobody_configured_asks_no_server_and_waits_as_long_as_it_says(tmp_path: Path) -> None:
    """Absent is the program this tree always was: nothing to talk to, and the wait a round may spend."""
    plain = config.load(_written(tmp_path, "", "none.toml"))

    assert plain.mcp == config.Mcp(), "no server, so no group that could arrive late"
    assert config.Mcp().wait_seconds == config.DEFAULT_MCP_WAIT == 2.0
    with pytest.raises(config.ConfigError):
        _ = config.load(_written(tmp_path, "[mcp]\nwait_seconds = -1\n", "negative.toml"))


def test_two_servers_under_one_name_are_refused(tmp_path: Path) -> None:
    """A tool call naming a group has no second word to say *which* server it meant."""
    twice = '[[mcp.server]]\nname = "files"\ncommand = ["files"]\n'

    with pytest.raises(config.ConfigError, match="names two servers 'files'"):
        _ = config.load(_written(tmp_path, twice + twice))


def test_a_server_name_that_could_not_be_half_of_a_tool_name_is_refused(tmp_path: Path) -> None:
    """``__`` is what separates a server from a tool inside one name, and a space is nothing at all."""
    with pytest.raises(config.ConfigError, match="separates a server from a tool"):
        _ = config.load(_written(tmp_path, '[[mcp.server]]\nname = "my__files"\ncommand = ["x"]\n', "split.toml"))

    with pytest.raises(config.ConfigError, match="holds a space"):
        _ = config.load(_written(tmp_path, '[[mcp.server]]\nname = "my files"\ncommand = ["x"]\n', "space.toml"))

    with pytest.raises(config.ConfigError, match="has no name"):
        _ = config.load(_written(tmp_path, '[[mcp.server]]\nname = ""\ncommand = ["x"]\n', "anon.toml"))

    with pytest.raises(config.ConfigError, match="has no command"):
        _ = config.load(_written(tmp_path, '[[mcp.server]]\nname = "files"\ncommand = []\n', "empty.toml"))


def test_the_servers_a_file_names_are_declared_beside_this_program_s_own(tmp_path: Path) -> None:
    """Each server is one tool set, so "/plugins" says which file brought which group.

    One set per server: the row a person reads names the group and where it
    came from, and a single set holding six servers would print one line for six of them. The ``cwd`` an
    empty row leaves out is the directory this program was started in, resolved at the door and never
    inside the kernel.
    """
    settings = config.load(_written(tmp_path, SERVERS))

    declared = config._mcp_declarations(settings)

    assert [one.instance for one in declared] == ["mcp-files", "mcp-lookup"]
    servers = [one.build().providers[0] for one in declared]
    assert [one.name for one in servers] == ["files", "lookup"]
    assert servers[1].cwd == tmp_path / "servers"
    assert servers[0].cwd == Path.cwd(), "an empty cwd is where this program was started"
    assert {one.kwargs["origin"] for one in declared} == {str(tmp_path / "config.toml")}
    assert config._mcp_declarations(config.load(_written(tmp_path, "", "plain.toml"))) == ()


def test_a_command_that_has_a_tool_is_remarked_on_until_a_person_turns_it_off(tmp_path: Path) -> None:
    """`[tools] nudge` is a preference, so it lives where the command rules do and defaults to on."""
    assert config.load(_written(tmp_path, "", "none.toml")).sandbox.nudge is Nudge.REMIND

    quiet = config.load(_written(tmp_path, '[tools]\nnudge = "off"\n', "quiet.toml"))

    assert quiet.sandbox.nudge is Nudge.OFF
    assert quiet.sandbox.command_denylist == DEFAULT_COMMAND_DENYLIST, "and it changes nothing else about a command"
    with pytest.raises(config.ConfigError):
        _ = config.load(_written(tmp_path, '[tools]\nnudge = "refuse"\n', "typo.toml"))


def test_history_budgets_are_positive_and_independent(tmp_path: Path) -> None:
    chosen = config.load(
        _written(tmp_path, "[history]\nmax_files = 2\nmax_file_bytes = 3\nmax_sweep_bytes = 4\nauto_sweep = false\n")
    )
    assert (chosen.history.max_files, chosen.history.max_file_bytes, chosen.history.max_sweep_bytes) == (2, 3, 4)
    assert chosen.history.auto_sweep is False
    assert config.load(_written(tmp_path, "")).history.auto_sweep is True, "a tree is swept unless somebody says no"
    for key in ("max_files", "max_file_bytes", "max_sweep_bytes"):
        with pytest.raises(config.ConfigError, match=key):
            _ = config.load(_written(tmp_path, f"[history]\n{key} = 0\n"))
    with pytest.raises(config.ConfigError, match="auto_sweep"):
        _ = config.load(_written(tmp_path, "[history]\nauto_sweep = 1\n"))
