"""What a typed line means, as pure functions: a split, a value, and what completion offers beside it.

One line goes in and an :data:`~plyngent.cli.grammar.Intent` comes out — no loop, no kernel, no
terminal — which is what makes this file possible at all and is also the reason the grammar is a
module of its own. The two things it can get wrong that nobody would notice by hand are the ones the
tests below are about: where an argument ends (a space is sometimes part of a value), and what the
person is shown while they are still typing it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from plyngent.cli import grammar
from plyngent.cli.grammar import (
    YOLO,
    Answers,
    Catalog,
    Help,
    Reads,
    Runs,
    SlashCompleter,
    Travels,
    Wrong,
    Yolos,
    build,
    decode,
    help_text,
    word_help,
)
from plyngent.cli.policy import AfkMode, YoloMode
from plyngent.wire.command import (
    Cancel,
    Goal,
    Inherit,
    Open,
    PersistModels,
    Rollback,
    SetModel,
    SetRoute,
    Submit,
    Ungrant,
)
from plyngent.wire.event import GoalMode
from plyngent.wire.manifest import KernelManifest, command_specs
from plyngent.wire.query import Grants, Listed, Models, Routes, Skills, Trajectory


def _catalog() -> Catalog:
    """The vocabulary, held against the kernel's own manifest."""
    return build(KernelManifest(commands=command_specs()))


def test_a_quoted_argument_is_one_argument() -> None:
    intent = decode('/route "a b"', _catalog(), session="main")

    assert intent == Runs(command=SetRoute(session="main", route="a b")), "a value with a space in it is one value"


def test_an_unclosed_quote_is_a_sentence_rather_than_a_crash() -> None:
    intent = decode('/route "a b', _catalog(), session="main")

    assert isinstance(intent, Wrong), "the person is still typing; the line is answered, not thrown"
    assert "quotation" in intent.text


def test_a_windows_path_in_a_word_keeps_its_backslashes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A backslash separates a path on Windows, so a typed path reaches the word as it was written."""
    monkeypatch.setattr(grammar, "os", SimpleNamespace(name="nt"))

    intent = decode(r"/ungrant --path C:\notes\elsewhere", _catalog(), session="main")

    assert intent == Runs(command=Ungrant(session="main", path=r"C:\notes\elsewhere")), (
        "the separators of the path are characters, not an escape shlex took away"
    )


def test_an_empty_argument_is_still_an_argument() -> None:
    intent = decode('/route ""', _catalog(), session="main")

    assert intent == Runs(command=SetRoute(session="main", route="")), (
        "a value the person wrote as empty is empty, not a missing option"
    )


def test_the_route_word_reads_with_no_argument_and_writes_with_one() -> None:
    """A setting's word has two shapes: the question, and the answer. A noun, not ``set-route``.

    ``/route`` with nothing after it asks where this conversation is being answered; one name points it
    there. The read is the route table's own, and not the model table's: a route that describes no model
    still has a name, and "where am I" is answered before any id exists.
    """
    asked = decode("/route", _catalog(), session="main")
    pointed = decode("/route local", _catalog(), session="main")

    assert asked == Reads(query=Routes(session="main")), "no argument is the question"
    assert pointed == Runs(command=SetRoute(session="main", route="local")), "one argument is the answer"


def test_the_model_word_has_three_shapes_and_one_of_them_sends_a_command() -> None:
    """``/model`` says what answers, ``/model list`` says what could, and ``/model use`` chooses.

    The first two are the same question asked twice and printed differently, and ``use`` is the command
    the wire already had — no second spelling of it, and no menu: the kernel asks on its own lane when a
    conversation has not chosen, so a picker here would be a second way to answer the same question.
    """
    catalog = _catalog()

    assert decode("/model", catalog, session="main") == Reads(query=Models(session="main"), brief=True)
    assert decode("/model list", catalog, session="main") == Reads(query=Models(session="main"))
    assert decode("/model use big", catalog, session="main") == Runs(command=SetModel(session="main", model="big"))
    assert decode("/model list --persist", catalog, session="main") == Runs(command=PersistModels(session="main")), (
        "the one shape that writes, and it is a command"
    )
    assert decode("/model list --endpoint", catalog, session="main") == Reads(query=Listed(session="main")), (
        "the one shape that asks the route itself, and it is still a read"
    )
    assert isinstance(decode("/model use", catalog, session="main"), Wrong), "a line that forgot its value"
    assert isinstance(decode("/model list everything", catalog, session="main"), Wrong)


def test_a_word_whose_argument_is_one_of_two_words_takes_it_bare() -> None:
    """``/goal on`` is the value, and ``/goal`` alone is the question.

    A word whose head is a closed set has no option for it: naming the option would make a person type a
    word they can already see in the help, and the value they type is the same value the wire carries —
    ``GoalMode``.

    The head is the *first* field the struct declares, and the schema's own order cannot answer which one
    that is: it is alphabetical, so ``/open``'s first property is ``inherit``, a closed set that is
    nobody's head — it stays an option.
    """
    catalog = _catalog()

    assert decode("/goal on", catalog, session="main") == Runs(command=Goal(session="main", mode=GoalMode.ON))
    assert decode("/goal", catalog, session="main") == Runs(command=Goal(session="main")), (
        "no word at all is the question, which is a mode nobody stated"
    )
    assert isinstance(decode("/goal sideways", catalog, session="main"), Wrong), (
        "a word the command does not have is a complaint, not a mode"
    )
    assert decode("/open --inherit approvals", catalog, session="main") == Runs(
        command=Open(session="main", inherit=Inherit.APPROVALS)
    ), "a closed set that is not the head is a named option"
    assert isinstance(decode("/open approvals", catalog, session="main"), Wrong), (
        "and nothing outside the head is typed bare"
    )


def test_the_goal_word_carries_a_floor_beside_the_switch() -> None:
    """``--depth`` moves the floor alone, and the switch moves alone, and neither names the other."""
    catalog = _catalog()

    assert decode("/goal --depth 2", catalog, session="main") == Runs(command=Goal(session="main", depth=2)), (
        "a floor with no word about the switch leaves the switch where it is"
    )
    assert decode("/goal on --depth 0", catalog, session="main") == Runs(
        command=Goal(session="main", mode=GoalMode.ON, depth=0)
    ), "and zero is a floor, which a call can say"


def test_completion_of_a_bare_value_says_which_words_it_takes() -> None:
    offered = list(SlashCompleter(_catalog()).get_completions(Document("/goal o"), CompleteEvent()))

    assert [one.text for one in offered] == ["off", "on"], "and only the values that start with what was typed"


def test_a_switch_is_a_word_without_a_value() -> None:
    intent = decode("/rollback --force", _catalog(), session="main")

    assert intent == Runs(command=Rollback(session="main", force=True)), (
        "a switch says itself; nothing is typed after it"
    )


def test_a_path_marked_with_at_is_completed_from_the_workspace(tmp_path) -> None:
    """An ``@`` word is completed from the tree, and the line is left as typed — nothing is checked.

    Completion is a way to spell a path the model will be told about; whether it exists is the model's
    question to ask with a tool, so a name that is not there survives the line unchanged.
    """
    (tmp_path / "src").mkdir()
    _ = (tmp_path / "src" / "main.py").write_text("x", encoding="utf-8")
    _ = (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    completer = SlashCompleter(_catalog(), tmp_path)

    offered = list(completer.get_completions(Document("look at @"), CompleteEvent()))
    deeper = list(completer.get_completions(Document("look at @src/ma"), CompleteEvent()))

    assert [one.text for one in offered] == ["@notes.txt", "@src/"], "a directory is offered with its slash"
    assert [one.text for one in deeper] == ["@src/main.py"]
    assert decode("look at @nowhere.txt", _catalog(), session="main") == Runs(
        command=Submit(session="main", text="look at @nowhere.txt")
    ), "the word reaches the model as it was typed"


def test_completion_of_a_word_says_what_the_word_does() -> None:
    offered = list(SlashCompleter(_catalog()).get_completions(Document("/ne"), CompleteEvent()))

    assert [one.text for one in offered] == ["/new"]
    assert offered[0].display_meta_text == _catalog().words["open"].summary, "the line beside the name is why it exists"


def test_completion_of_an_option_says_what_the_option_takes() -> None:
    offered = list(SlashCompleter(_catalog()).get_completions(Document("/new --ses"), CompleteEvent()))

    assert [one.text for one in offered] == ["--session"]
    assert offered[0].display_meta_text == "the conversation to act on"


def test_completion_of_an_option_value_comes_from_the_option_itself() -> None:
    """``--inherit`` is declared as a choice, so the choice is what is offered after it — space or ``=``."""
    completer = SlashCompleter(_catalog())

    after = list(completer.get_completions(Document("/new --inherit "), CompleteEvent()))
    inline = list(completer.get_completions(Document("/new --inherit=ap"), CompleteEvent()))

    assert [one.text for one in after] == ["approvals", "none"], "every value the option takes, in name order"
    assert [one.text for one in inline] == ["approvals"], "and the part after the equals is what was typed"


def test_a_positional_is_completed_in_its_own_slot() -> None:
    """The slot being typed is the one that answers, and an option's value fills none of them."""
    completer = SlashCompleter(_catalog())

    offered = [one.text for one in completer.get_completions(Document("/space "), CompleteEvent())]
    filled = [one.text for one in completer.get_completions(Document("/space add "), CompleteEvent())]
    still = [one.text for one in completer.get_completions(Document("/goal --depth 2 "), CompleteEvent())]

    assert {"add", "drop", "list"} <= set(offered), "the verb is offered before anything is typed"
    assert set(filled) == {"--path", "--label", "--session"}, "the verb is filled, so only options are left"
    assert {"off", "on"} <= set(still), "a value given to an option left the mode still to be typed"


def test_a_name_only_the_kernel_can_list_is_completed_from_what_was_heard() -> None:
    """``--session`` and ``--begin-after`` are ids, so the list is the kernel's, and the prompt keeps a copy."""
    completer = SlashCompleter(_catalog())
    completer.retold({"session": ("main", "spike"), "entry": ("e1", "e2")})

    sessions = list(completer.get_completions(Document("/close --session "), CompleteEvent()))
    entries = list(completer.get_completions(Document("/retry --begin-after e"), CompleteEvent()))
    routes = list(completer.get_completions(Document("/route "), CompleteEvent()))

    assert [one.text for one in sessions] == ["main", "spike"]
    assert [one.text for one in entries] == ["e1", "e2"], "and only the ones that start with what was typed"
    assert routes == [], "nothing was heard about endpoints, so nothing is claimed about them"

    completer.retold({"route": ("openai",)})
    assert [one.text for one in completer.get_completions(Document("/route "), CompleteEvent())] == ["openai"], (
        "a word with no click command behind it declares the kind it wants instead"
    )


def test_a_choice_is_still_a_choice_and_a_live_name_is_still_empty_until_heard() -> None:
    """The two lists do not leak into each other: what is declared is what answers."""
    completer = SlashCompleter(_catalog())
    completer.retold({"session": ("main",)})

    assert [one.text for one in completer.get_completions(Document("/new --inherit "), CompleteEvent())] == [
        "approvals",
        "none",
    ], "an enum keeps its own values however much the kernel has said"


def test_the_shapes_of_a_word_are_completed_from_its_own_command() -> None:
    """``/afk``, ``/yolo`` and ``/model`` offer what parses them, so the list is the command's own."""
    completer = SlashCompleter(_catalog())

    def offered(text: str) -> list[str]:
        return [one.text for one in completer.get_completions(Document(text), CompleteEvent())]

    assert offered("/afk ") == ["danger", "off", "on"], "every state that word has, in name order"
    assert offered("/afk o") == ["off", "on"], "and only the ones that start with what was typed"
    assert offered("/yolo ") == ["off", "on"], "the lighter switch has two"
    assert offered("/model ") == ["list", "use"], "the two shapes of the model word"
    assert offered("/model u") == ["use"], "and only the one being typed"
    assert offered("/model list --") == ["--persist", "--endpoint"], "and the options that shape takes"
    assert offered("/model use ") == [], "a shape's own argument is completed where it is declared"


def test_every_shape_a_word_offers_is_one_it_takes() -> None:
    """A shape is offered from the command and accepted by the same command, so this cannot drift.

    Both halves are read the same way a person's line is: what completion offers, the line accepts.
    """
    catalog = _catalog()
    completer = SlashCompleter(catalog)

    for name in catalog.words:
        offered = [one.text for one in completer.get_completions(Document(f"/{name} "), CompleteEvent())]
        for shape in (one for one in offered if not one.startswith("-")):
            said = decode(f"/{name} {shape}", catalog, session="main")
            assert not (isinstance(said, Wrong) and "No such command" in said.text), (
                f"/{name} offers {shape} as a shape and the parser has never heard of it"
            )


def test_a_command_whose_argument_no_line_can_carry_is_withheld() -> None:
    """A tuple of objects has no spelling on a line, and offering it would build a value the kernel refuses."""
    catalog = _catalog()

    assert "offer" in catalog.withheld, "the shape is what makes it unspellable, not the command"
    assert catalog.word("offer") is None, "and it is not reachable through any alias either"
    assert isinstance(decode("/offer --tools x", catalog, session="main"), Wrong), (
        "a half-parsed argument is worse than no word at all"
    )


def test_the_stop_word_takes_a_conversation_and_nothing_a_person_cannot_say() -> None:
    """``/cancel`` stops this conversation, and the three fields only another frontend can fill stay unsaid.

    ``reason`` names who decided, and the words other than ``user`` are a client that went away, a
    budget, a rule or a session going down: offering them would be offering to write a false
    attribution. ``detail`` reaches nothing that reads it. ``scope`` is for a frontend holding several
    turns of one conversation, which this one does not, so the struct's own defaults are the answer.
    """
    catalog = _catalog()

    assert decode("/cancel", catalog, session="main") == Runs(command=Cancel(session="main")), (
        "one conversation, and no narrower scope than that"
    )
    assert decode("/cancel --session other", catalog, session="main") == Runs(command=Cancel(session="other"))
    for field in ("--scope", "--reason", "--detail"):
        assert isinstance(decode(f"/cancel {field} x", catalog, session="main"), Wrong), (
            f"{field} is not a thing a person types"
        )


def test_a_read_word_asks_instead_of_asking_for_something() -> None:
    """A word that reads comes back as a query, and its one argument is which conversation it means."""
    assert decode("/grants", _catalog(), session="main") == Reads(query=Grants(session="main"))
    assert decode("/grants --session other", _catalog(), session="main") == Reads(query=Grants(session="other"))
    assert decode("/history", _catalog(), session="main") == Reads(query=Trajectory(session="main")), (
        "two reads, one shape: the word is the query's tag and the session is what it is about"
    )


def test_the_word_that_moves_where_this_client_stands_sends_nothing() -> None:
    """Where a frontend is reading is its own state, so this word is a value here and no command at all."""
    assert decode("/travel --entry e7", _catalog(), session="main") == Travels(entry="e7")
    assert isinstance(decode("/travel", _catalog(), session="main"), Wrong), "a place has to be named"


def test_a_read_word_takes_an_argument_it_cannot_and_nothing_else() -> None:
    """The shape is the query's own: a read that grew a second argument would be a command."""
    catalog = _catalog()
    intent = decode("/grants --path somewhere", catalog, session="main")

    assert isinstance(intent, Wrong)
    assert "--path" in intent.text, "the line is refused by name, so the person sees what it did not take"
    assert "--session" in word_help(catalog, "grants"), "and the one it does take is in its own help"


def test_the_word_about_the_program_takes_no_conversation_to_be_about() -> None:
    """A skill table is what this program found at startup, so there is no session in the question."""
    assert decode("/skills", _catalog(), session="main") == Reads(query=Skills())
    assert isinstance(decode("/skills --session other", _catalog(), session="main"), Wrong), (
        "and naming a conversation is not a smaller answer, it is a different question"
    )


def test_the_listing_names_the_words_that_read() -> None:
    """A word a person cannot find is a word that does not exist, and the listing is where they look."""
    listed = help_text(_catalog())

    assert "/grants" in listed
    assert "Which paths outside its workspace" in listed, "and it says what asking it will tell them"


def test_a_word_describes_itself_and_the_listing_answers_nothing_else() -> None:
    """One answer per question: ``/help`` lists, and a word's own ``--help`` describes that word.

    The old shape answered both — ``/help <word>`` — and that was two texts to keep in step for one answer
    a person wanted, while the word's own was already there and cannot go stale.
    """
    catalog = _catalog()

    assert decode("/help", catalog, session="main") == Help(text=help_text(catalog))
    assert decode("/help open", catalog, session="main") == Wrong(
        text="/help takes no argument; a word describes itself, as /open --help"
    ), "and a word after it is told where the answer actually is"
    assert decode("/help nope", catalog, session="main") == Wrong(
        text="/help takes no argument; a word describes itself, as /open --help"
    ), "a word nobody has is not the one the sentence points at"
    assert decode("/open --help", catalog, session="main") == Help(text=word_help(catalog, "open"))


def test_every_word_describes_itself_with_the_text_the_listing_names() -> None:
    """No word keeps a help text of its own: what ``/x --help`` says is what the listing's ``/x`` names."""
    catalog = _catalog()

    for word in catalog.words:
        helped = decode(f"/{word} --help", catalog, session="main")
        assert helped == Help(text=word_help(catalog, word)), f"/{word} describes itself some other way"


def test_the_policy_word_is_a_switch_with_three_words_of_its_own() -> None:
    """``/afk`` asks where it stands, and the same word moves it: the two halves every switch has."""
    catalog = _catalog()

    assert decode("/afk", catalog, session="main") == Answers(), "no argument is the question"
    assert decode("/afk off", catalog, session="main") == Answers(mode=AfkMode.OFF)
    assert decode("/afk on", catalog, session="main") == Answers(mode=AfkMode.ON)
    assert decode("/afk danger", catalog, session="main") == Answers(mode=AfkMode.DANGER)
    said = decode("/afk maybe", catalog, session="main")
    assert isinstance(said, Wrong) and "maybe" in said.text and "[off|on|danger]" in said.text, (
        "a word the switch does not have is refused with the ones it does"
    )
    assert isinstance(decode("/afk on off", catalog, session="main"), Wrong), (
        "one word for the switch, so two of them is a line that did not mean anything"
    )
    assert "afk" in help_text(catalog), "and the listing says the word exists"


def test_the_yolo_word_is_a_switch_with_two_words_of_its_own() -> None:
    """``/yolo`` asks where it stands, and the same word moves it: the two halves every switch has.

    Two words and not three: the switch says yes to the lighter questions or it does not, and it never
    claimed the heaviest one, so a third state here would be promising what the flag never did.
    """
    catalog = _catalog()

    assert decode("/yolo", catalog, session="main") == Yolos(), "no argument is the question"
    assert decode("/yolo off", catalog, session="main") == Yolos(mode=YoloMode.OFF)
    assert decode("/yolo on", catalog, session="main") == Yolos(mode=YoloMode.ON)
    said = decode("/yolo danger", catalog, session="main")
    assert isinstance(said, Wrong) and "danger" in said.text and "[off|on]" in said.text, (
        "the switch never claimed the heaviest one, and says which two it has"
    )
    assert isinstance(decode("/yolo on off", catalog, session="main"), Wrong), (
        "one word for the switch, so two of them is a line that did not mean anything"
    )
    assert YOLO in help_text(catalog), "and the listing says the word exists"
    assert "/yolo [off|on]" in help_text(catalog), "the word describes itself the way the rest do"
