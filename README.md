# plyngent

An LLM chat and agent toolkit for the terminal: a kernel that talks to a model, a client that draws
it, and a wire between them that another program may speak.

Python **3.14+**.

## Install

```bash
uv tool install --pre plyngent     # or: pipx install plyngent
plyngent --help
```

This is an alpha, so it is published as a pre-release: without `--pre`, `pip` and `uv tool` resolve
to the newest stable release instead.

## Configure

plyngent reads one file. Without `--config` that is `config.toml` in your data directory
(`~/.local/share/plyngent` on Linux, `~/Library/Application Support/plyngent` on macOS,
`%LOCALAPPDATA%\plyngent` on Windows). Nothing is written for you, so the first run of a fresh
install has no route and refuses every turn.

The smallest file that works names one endpoint and its dialect, and the conversation picks which model
to ask for:

```toml
[[route]]
name = "local"
dialect = "chat-completions"
base = "https://vendor.invalid/v1"
secret_from_env = "PLYNGENT_KEY"
```

`secret_from_env` is the *name* of the variable that holds the key, and never the key itself. An
endpoint that wants a different header spells `auth`.

`[route.models."<id>"]` describes a model — the room its answers get, what can be said to it, whether it
reads pictures — and it is a description rather than a list of what exists, so a route that names none
still answers every id its endpoint knows. Write one when a particular model needs numbers the program's
defaults do not give it; the conversation chooses which id answers, and `/model list` shows the ones the
file described.

Four wires ship as dialects — `chat-completions`, `chat-completions-legacy`, `messages` and
`responses`. A gateway that only looks like one of them is still a plain compatible endpoint, and
needs no `provider`.

## Run

```bash
plyngent                                   # a conversation in the current directory
plyngent -p "summarise this repo"          # one message, then exit
plyngent --serve                           # serve a kernel at this user's address
plyngent --connect --workspace .           # a frontend of that kernel, in one tree
```

`--serve` starts empty and takes its trees from the clients that name them, so a `--connect` run is
what decides which directory is worked in.

Inside the client, `/help` lists the commands; `/travel` moves to another conversation in this tree and
`/afk` says who answers the questions put to you while you are away. Everything else you type is a message.

## More

- `plyngent --help` — every flag, one line each.
- `plyngent-admin --help` — the offline program that reads the ledgers under one data directory.
