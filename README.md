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
to ask for. A second route and the thinking sections below are what the paragraphs that follow add:

```toml
[agent.thinking]
shape = "effort"
level = "high"

[[route]]
name = "local"
dialect = "chat-completions"
base = "https://vendor.invalid/v1"
secret_from_env = "PLYNGENT_KEY"

[[route]]
name = "anthropic"
dialect = "messages"
base = "https://api.anthropic.com/v1"
secret_from_env = "ANTHROPIC_KEY"

[route.thinking]
shape = "adaptive"
```

`secret_from_env` is the *name* of the variable that holds the key, and never the key itself. An
endpoint that wants a different header spells `auth`.

`[route.models."<id>"]` describes a model — the room its answers get, what can be said to it, whether it
reads pictures — and it is a description rather than a list of what exists, so a route that names none
still answers every id its endpoint knows. Write one when a particular model needs numbers the program's
defaults do not give it; the conversation chooses which id answers, and `/model list` shows the ones the
file described.

Run `/catalog update` to download [models.dev](https://models.dev/api.json) into the user cache.
`/catalog` shows the download and check times. Restart the kernel after a manual update.
Updates are manual by default. Set `auto_update = true` in `[catalog]` to check at kernel startup.
`update_interval` sets the minimum seconds between successful startup checks (default 86400).
The check uses HTTP validators when available. A failed download leaves the previous snapshot available.
Set `enabled = false` in `[catalog]` to skip loading the snapshot.

A route can name a catalog `provider` and supply its own `base`. An explicit `dialect` takes
precedence over built-in defaults and recognized SDK package names. Keep the address and credential
settings in your file. A route that relies on a catalog provider needs the snapshot at startup.

The directory fills missing `context_window`, `max_input` and `output_capacity` values by exact
provider and model ID. Use
`catalog_provider` on a route to look up models under another provider. A `[[route.model_rule]]`
or model table can set `catalog_provider` and `catalog_model` together or separately. Patterns match
the original request ID, which also goes to the endpoint. Set `catalog = false` on a model to skip
its lookup. Local window settings take precedence, including an explicit zero.

Set `context_window` to the endpoint's capacity and `context_limit` to an optional working budget
in `[agent]` or a model table. For example, `context_window = 1000000` and `context_limit = 250000`
let ordinary turns use 250,000 tokens and `/compact` use the full million. Both budgets reserve
room for the requested output. The smaller positive value governs ordinary turns. When capacity is unknown,
`/compact` uses the working budget too. Set `context_limit = 0` to clear an inherited limit.

`output_capacity` caps a positive `max_output` before the request is measured and sent.
On protocols with an optional output limit, `max_output = 0` leaves the choice to the endpoint.
`max_input` bounds the input alone, including for `/compact`. For example, a 200,000-token window
with 12,288 tokens reserved for output and `max_input = 168000` allows 168,000 input tokens.

`thinking` is the one setting a route states for all of its models, because the shape is the wire's:
`[agent.thinking]` is where a program starts, `[route.thinking]` overrides it for every id that route
answers, and a wire with no word for an inherited shape asks nothing. That is how the file above keeps an
effort level for the endpoint that takes one and the model's own choice for the one that does not.

Four wires ship as dialects — `chat-completions`, `chat-completions-legacy`, `messages` and
`responses`. A gateway that only looks like one of them is still a plain compatible endpoint, and
needs no `provider`.

Give each `[[mcp.server]]` an optional `description` to explain its tools before startup.
The model sees the description next to `mcp:<name>` and loads the group with `tool_require`.

For recurring Python commands, set `project_scripts = ["tools/test_parallel.py", "tools/wine_pdm.py"]`
in `[sandbox]`. This offers a choice of approval scopes for those workspace paths. The first run
still requires review. The decision covers the entry file, command arguments and working directory.
Imported modules, test files and dependencies can change independently. Reserve lasting grants for
trusted projects. Inspect them with `/grants` and revoke them with `/ungrant decision <id>`.

## Run

```bash
plyngent                                   # a conversation in the current directory
plyngent -p "summarise this repo"          # one message, then exit
plyngent --serve                           # serve a kernel at this user's address
plyngent --connect --workspace .           # a frontend of that kernel, in one tree
```

`--serve` starts empty and takes its trees from the clients that name them, so a `--connect` run is
what decides which directory is worked in.

Inside the client, `/help` lists commands. `/new` starts an empty session. Give it a name with
`/new work`, then use `/switch main` to return to the original session. `/sessions` marks the
current session with `>`. Within a session, `/travel e7` continues from entry `e7`.

Use `/context` to see where the current model’s limits came from and how much input fits in a
turn or a summary. `/compact` asks the model for a summary. `/afk` sets who answers questions
while you are away. The terminal pauses the question timer briefly while you read. Each keystroke
renews the pause. The timer resumes after the pause expires.

## More

- `plyngent --help` — every flag, one line each.
- `plyngent --check-mcp` — check each configured MCP server. Use `--config PATH` to select a file.
- `plyngent-admin --help` — the offline program that reads the ledgers under one data directory.
