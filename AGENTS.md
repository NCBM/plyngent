# AGENTS.md

plyngent is an LLM chat and agent toolkit (Python 3.14+, PDM): a kernel that talks to a model, a client that
draws it, and a wire between them that another program may speak.

This file is the map. It carries the commands, the rules for what a sentence says, the rules for what a
commit is, and where every other claim lives; a claim restated here is a second copy that can disagree, so
a restatement is a bug in this file.

## Commands

```bash
pdm install                                    # first time; pdm sync after a pull
pdm run pytest -q -o faulthandler_timeout=120  # the whole suite, about two minutes
pdm run pytest -q tests/test_kernel            # one bucket while working
pdm run ruff check src tests extras
pdm run ruff format --check src tests extras
pdm run basedpyright src tests extras
```

`prek install` wires those three, and the message check below, as the commit gateway (`prek.toml`);
`prek run --all-files` runs the three on demand.

## Writing

Docs, docstrings, code comments and commit messages carry statements: the subject and the claim first, the
reason after. An invariant may be stated negatively (`a field set after the attach is never read`).

Wording that sets one reading against another stays out — `although`, `rather than`, `instead of`,
`not X but Y`. What the tree refused is named where the refusal is made (a `Failure` member, a `Refusal`,
the sentence in `cli/render.py`), and a claim about the code stands on its own.

What documents a name is written after it. A constant, a field and a type alias carry their sentence as the
string that follows the statement, which is where pdoc and Sphinx look for an attribute's documentation; a
`class`, a `def` and a statement inside a body carry a plain `#`, since a string there documents nothing and
one between decorators is a syntax error. `#:` is a mark only Sphinx consumes, and this tree wires no Sphinx,
so it appears nowhere.

A fact is said by the kernel — which refusal, which entry, which route — and the sentence is written where
the reader is. `cli/render.py` holds one line per `Refusal`, and `set(_REFUSALS) == set(Refusal)` is
asserted so the table cannot fall behind the set; a `Failure` travels with the message the tool wrote, and
the frontend does not re-word it.

## Commits

A message reads `scope: statement`, then one paragraph giving the reason, in the state the change leaves the
tree. The statement is one sentence, and the paragraph holds at most five, written on one line, because a
wrap belongs to whatever width the reader's window has; a clause past fifteen words counts as a sentence of
its own. The exploration that produced it does not appear, and neither does a correction of something the
same change introduced. One coherent change per commit.

`tools/commit_message.py` holds every message to that shape, and `prek install` wires it at the
`commit-msg` stage beside the three lint hooks. It reports each break with the line it is on, and a message
it refuses is not written.

Work stays unstaged while it is worked out: staging, amending, rebasing and resetting are how a change comes
to have the commits it should, and a commit is settled once its content is the content to keep. Unpushed
history is rewritten freely. A pushed commit is rewritten when the change itself was wrong, and the remote is
brought to the rewritten history in the same breath.

## Where the truth is

| What you need to know | Where it is written |
|---|---|
| what the program does, and why that is the specification | `tests/stories/` — a story drives the real program through a real connection, and every story runs on each transport the platform can open (`KERNEL_TRANSPORTS`) |
| the contract a second frontend speaks | `src/plyngent/wire/SPEC.md`, `wire/manifest.py` |
| what no story can express — import rules, exhaustive unions, declared schemas, help text | `tests/test_structure.py`, `tests/cli/` |
| what this program is allowed to write where | nothing inside a workspace, and two directories of its own (`places.py`, the one rule that names them): `user_config_path("plyngent")` holds what a person edits — the config, the profile and the user's skills — and `user_data_path("plyngent")` holds what the program made — the journal, the versions, the documents and the line history, with one directory per tree under `workspaces/` (`places.workspace`, where that tree's journal, history, label and reading marks all go) and the space pointers under `spaces/` |
| what landed, in order, and why | `git log` — the message is the record; this tree keeps no changelog |
| how the program is assembled and started | `src/plyngent/__main__.py` (`run`), `src/plyngent/boot.py`, `config.py` |
| lint, type and test rules | `pyproject.toml`, `prek.toml` |
