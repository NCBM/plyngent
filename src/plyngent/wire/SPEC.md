# The plyngent wire, version 3

This is the contract two programs agree on when one of them is this kernel. It is written for the
program on the other side — a frontend with buttons, a plugin that replaces somebody else's kernel with
this one — and not for a reader of this repository: the shapes live in
`src/plyngent/wire/*.py` and are the reference, while what follows is the part no struct can state on its
own.

**Version.** The client and kernel require matching versions in `KernelManifest` and `Bind`.
Upgrade both ends together and restart persistent kernels. `1.0.0a3` used version 1 and `1.0.0b1`
used version 2. Version 3 adds session admission constraints to `Open` and retires `Prune`.

## Frames

A stream carries bytes, not messages, so a value says where it ends:

```
[4 bytes: length, big-endian][1 byte: lane][body]        length counts the lane and the body
```

`body` is msgpack. The lane is a byte of its own, because the two ends
have to agree about *where* a value goes before either can read what it says. Lane numbers are fixed
forever: a new lane is a new number, never a renumbering.

| byte | lane | direction | what a transport may do with it |
|---|---|---|---|
| 0 | `hello` | kernel → client, once | the first frame on the stream, and never repeated |
| 10 | `bind` | client → kernel, once | the client's first frame, before any command |
| 1 | `command` | client → kernel | never dropped, never reordered |
| 2 | `ack` | client → kernel | never dropped; it is the resume point |
| 3 | `answer` | client → kernel | never dropped; one per question |
| 4 | `returned` | client → kernel | never dropped; one per call |
| 5 | `event` | kernel → client | may be folded, and dropped if the client is presumed gone |
| 6 | `question` | kernel → client | never folded, never dropped |
| 7 | `invocation` | kernel → client | the same lane's rules, for a tool the client offered |
| 8 | `query` | client → kernel | correlated by a number, answered once |
| 9 | `reply` | kernel → client | the answer to one query, carrying its number |
| 11 | `ready` | client → kernel | never dropped; one per question, and before its answer |
| 12 | `settled` | kernel → client | never dropped; one per question the kernel stopped waiting for |
| 13 | `ping` | kernel → client | one round trip; the connection's own clock |
| 14 | `pong` | client → kernel | the answer to one ping, repeating its number |
| 15 | `call_settled` | kernel → client | never dropped; one per call the kernel stopped waiting for |

## The handshake

1. **The kernel greets.** The first frame it writes is `hello`, whose body is the manifest.
2. **The client binds.** The first frame *it* writes is `bind`, whose body says which version of this
   contract it speaks, and — when it has one — the tree this connection means when a command names none.
   An empty `workspace` is *no default*: a client that names a tree on every command may say that, and a
   kernel serving one tree answers such a connection with that one. A name this kernel does not serve is
   answered by the command that named it, never by refusing the connection.
   A later `bind` on the same connection moves the default tree and carries no receipt; the version it
   names is ignored, because the first frame is where that question was settled.
3. **A mismatch ends the connection.** No error value crosses the wire, because an error would have to be
   written in the contract and this is the one case where the two ends have not agreed about what the
   contract is. The kernel that is sent a version it does not speak serves none of that connection; the
   client that is greeted with one does not send `bind` at all. Each side's sentence is its own.
4. **Then everything else**, in any order the two lanes allow.

The manifest is what a client builds itself from, and it carries: `protocol_version`, `kernel`, `epoch`
(which run of this kernel this is), `workspaces` (one row per tree it serves: the path it resolved, and a
short label to show for it), `commands` and `queries` (one row each: a tag, a one-line summary, and the
JSON Schema of the arguments), `caps` (advertised capabilities), `ack_interval` and `dead_after` (the two
numbers liveness is measured with).

`workspaces` is a **snapshot**, not an allowlist: it is what this kernel had open when it greeted. A client
must not read it as the set of trees it may reach — where a kernel's set can grow, it grows — and must not
assume the table it read is complete for another connection: it is what this kernel offers, read once. A
tree that is opened after the greeting is not in it; a client learns of one by having asked for it with
`open`.

No row is privileged: which tree *this* connection means is what its `bind` says, and a client that has to
ask a person which tree to work in reads the greeting first and declares afterwards — which is why the
declaration is a lane of its own and not a field of the greeting.

## Commands

A command changes the world and has **no reply**: what came of it arrives on the event lane, including
every refusal. `session` names the conversation, `workspace` names the tree, and an empty value of either
means the caller's default — the tree this connection declared, and (in a kernel serving one tree) that
one.

`id` is the connection's number, stamped by the link and left at `0` by a caller, exactly as a read's is.
It is what pairs a command with the answer only its sender is told: the refusals, the new value of a
setting, and a listing a command was written to produce all carry it back in `cause`, and `0` means
nothing sent one. Three of the twenty-two are the exception, and it is worth knowing before wondering
where the answer went: `submit`, `retry` and `steer` answer with an event the whole tree hears — a
`turn-started`, or the `steered` that says a line joined the running turn at an entry — so a client
recognises its own by turn number or by entry, and only a `turn-refused` says which command it was.

Commands of one connection are handled in the order that connection sent them, and an answer is not a
receipt for the ones after it: a client that wants to know everything it said has been dealt with counts
the answers it is still owed.

A tree that is not open is opened by `open` and by nothing else. Every other command naming a tree this
kernel does not serve is refused whole (`no-workspace`): a command that opened a tree
behind the client's back would start writing a conversation somewhere nobody asked for.

`open` refuses three structures and one path, and none of them is about permission — reaching this socket
*is* the permission:

- `not-a-workspace`: the path is not a directory, so there is nothing there to work in;
- `nested-workspace`: it is inside, or around, a tree already open. Two trees over one set of files would
  each keep their own locks and their own versions, and change the same files without knowing it;
- `too-many-workspaces`: this process already has as many trees open as it opens at once;
- `no-host`: the tree was going to be opened and the machine said no. That one tree stays out of the
  table and everything else carries on.

`open` is idempotent: naming a tree that is already open says nothing and changes nothing.

`close-workspace` is `open`'s other end: it closes one tree and every conversation open in it, and their
history stays on disk. It refuses only two facts — `no-workspace` for a tree nothing has open, and
`turn-running` for one whose own work has not ended — and the second is a refusal that clears itself. A
client standing in the tree it names refuses for itself: its declaration can name another tree, and
closing the one under its feet would leave it nothing to draw.

| word | what it asks for |
|---|---|
| `open` | start a conversation, or copy another one's text into a new one |
| `close` | stop serving a conversation; its entries stay on disk |
| `close-workspace` | close one tree and every conversation open in it; its history stays on disk |
| `submit` | say something in a conversation; the kernel answers with a turn |
| `steer` | say something to the turn that is running, for its next round to read |
| `retry` | ask the model again from the end of the chain, without repeating a call |
| `cancel` | stop one piece of work, or everything a conversation is doing |
| `route` | point a conversation at another model route, or back at the default |
| `set-model` | choose which of that route's models answers the conversation |
| `persist-models` | write that route's models back into the file the kernel was started from |
| `goal` | read or move the switch that lets the kernel continue a plan on its own |
| `plan` | read or move the switch that makes every write wait for a person's yes |
| `compact` | write one summary entry standing in for a stretch of the conversation |
| `resume` | continue in the store a conversation was left in |
| `list-sessions` | list the conversations this kernel holds |
| `export` | write this conversation out as a document, and answer with its handle |
| `offer` | say what tools this client can run |
| `rollback` | put a path back to the version an earlier entry recorded |
| `ungrant` | take back one path a conversation was allowed to reach |
| `rename` | name a conversation, or clear its name with an empty one |
| `delete` | take a conversation out of the list, keeping every row it holds |
| `space` | read the trees this one reaches, gather another tree into them, or take one out |

`submit.kind` is a `TurnKind` — `chat`, `compact`, `aside`, `goal`, `retry` — and two of the five are not a
client's to send: `goal` is started by the kernel when an unfinished plan says the work is not done
(`no-goal`), and `retry` is asked for with the command of that name (`no-retry`). Each is refused by name,
which is a refusal a client can be written against. `aside` is a client's to send, and what makes it one is
that the kernel runs it with the tools that write nothing and leaves its rows out of the model's history
until a person keeps them.

`retry` asks one more request against the chain as it stands: the tool calls already on it stay where they
are, with their results, and none of them runs again. `begin_after` names the entry to continue, and an
empty one is the end of the chain — a conversation with nothing in it has nothing to ask again
(`nothing-to-retry`).

`open.seed_from` is `(session, entry)`. `latest` selects the source head at open time. Only projected text
travels: no pointer, no grants, no todo, no route, no name. `open.inherit` is an `Inherit`, `none` (the
default) or `approvals`, and it is the one thing a client may ask to carry beside the text: a conversation
whose predecessor was just folded into it should not put the same questions to a person again. Nothing
else is inherited, and `approvals` has to be said explicitly.

## Reads

| word | answer | what it asks |
|---|---|---|
| `grants` | `grant-table` | which paths outside the workspace a conversation may reach, and how far on each |
| `models` | `model-table` | which models the route answering a conversation offers, and which one it asks for |
| `routes` | `route-table` | which endpoints this program has, and which one a conversation asks |
| `listed` | `listing` | which model ids the conversation's endpoint says it has, in the order it said them |
| `versions` | `version-page` | workspace snapshots and read-only rollback previews |
| `trajectory` | `forest` | every row of a conversation, in the order it was written |
| `skills` | `skill-table` | which skills this kernel can see, and what was wrong with the rest |
| `turns` | `live-turns` | which turns of a conversation are running, right now |
| `plugins` | `plugin-table` | which plugins this program was started with, and whether each is up |
| `servers` | `server-table` | what each group this program can ask is doing, and the variables its program was given |

A read is a question and one answer, and it is on its own lane because the event lane is allowed to fold
what it carries: a folded answer is a frontend waiting forever. `id` is the connection's number: a client
leaves it at `0` and the link stamps it. A read is never answered by an event, and its answer is the same
kind as the question — never an envelope with a status in it. A read names the tree it is about with
`workspace`, and a tree this kernel does not serve answers with the empty value of its own kind: a read has
no lane to refuse on, and a tree nothing opened holds no conversations, no grants and no turns.

`turns` is a snapshot and not a wait. A client that wants to know when a conversation went idle asks
again after the next event; the kernel does not notify.

**`listed` is the one read that asks a machine**, and a reader of this document has to know that before
wondering why a read is slow: every other answer is held by the kernel, and this one is the conversation's
endpoint saying which ids it has, because a build that answered it alone would be carrying a list of every
vendor's models. It waits `5` seconds and then answers with `problem` filled and `ids` empty — the same
closed set `persist-models` reports, because both are "the endpoint did not answer the question".

## Events

`seq` is the kernel's number for **one tree**: it is assigned at emission, never reused, and is a
*transport* number (how far a client has rendered). It is not a history selector — that is `begin_after`.
Every event carries the `workspace` it happened in, filled by the kernel, so a client reading one
connection that serves several trees can put each event under the one it belongs to. The count stays per
tree, which is why an acknowledgement carries one mark per tree (see *Resuming*).

Events **fan out**: everything a tree says goes to every connection watching that tree, so a second
frontend on one tree is a second view of one conversation and not a competitor for the stream. Questions
do not fan out — a question a turn asks goes back to the connection that started that turn.

- **A turn**: `turn-started`, `turn-finished` (`reason` says why it ended, `ends_at` is the entry a client
  may continue from), `turn-refused`, `answer-cut` (`reason` is how the answer ended, one of `length`,
  `refused`, `paused`, `failed`, `unknown`; it is said outward and written nowhere, so a history read
  back cannot say it), `retrying` (`attempt` is which retry this is, `delay` the seconds it waits, and
  `depth` how many the program allows — negative for "as many as it takes"), `usage`.
- **An answer arriving**: `assistant-text`, `assistant-delta`, `assistant-thought`, `tool-called`,
  `tool-returned`.
- **The bookkeeping a person asked for**: `sessions-listed`, `compacted`, `compact-refused`, `pruned`,
  `export-refused`, `document-stored`, `seeded`, `seed-refused`, `rolled-back`,
  `rollback-refused`, `grant-revoked`, `goal-set`, `goal-refused`, `plan-set`, `routed`, `route-refused`,
  `model-set`, `persisted`, `persist-refused`, `changed`, `noticed`, `offer-refused`.
- **The connection itself**: `kernel-leaving` (the stream ends after it), `workspace-refused` (a command
  named a tree this kernel does not serve, or one it will not open or close: `session`, `workspace` as the
  tree the command *meant* — its own name, or this connection's default when it named none — and
  `reason`), `workspace-closed` (a tree this kernel was serving is gone, and `sessions` names the
  conversations that went with it; a mark a client remembers for that tree is stale from then on),
  `batch`.

A refusal carries one word from a closed set; the sentence a person reads is the frontend's to write.

**The opening is answered.** `open` comes back as `routed` and `model-set`, both with `opening` set, saying
where the conversation stands: the endpoint it asks, and the id it asks there, each empty when choosing one
is the client's. A frontend may wait for those two before its first `submit`, because a message is the one
command with no answer of its own: a turn sent while a client is still choosing is a turn with nowhere to go,
and what comes back is a failure about the kernel's table.

**Events may be folded**: a `batch` carries items that keep their own `seq`, so an acknowledgement of a
batch covers all of them. Folding changes how many messages arrive and nothing else.

### What a client must adopt, not just read

Two events move where a client stands, and a client that ignored them would grow a branch that never saw
them:

- **`compacted`** names the summary entry. What was written after the compaction continues past it, so the
  client's next `begin_after` is `compacted.entry`.
- **`pruned`** names the row where the window moved: a budget stopped sending some results with their
  text. What is written after it must not continue from before it, so the client's next `begin_after` is
  `pruned.entry` — otherwise a client's own history would be assembled from a stretch that reached the
  model differently.

## Entries and the cursor

An `Entry` is one row: `id`, `begin_after` (the row it continues, or `null` for a root), `kind` (the
record's own tag), `session`, `turn`, `preview` (one line, for picking a place), and `children` (how many
rows continue it — the row nothing continues is the head).

`forest.entries` is the whole conversation in the order it was written, parents included, so a client
draws the tree without a second read. `forest.unfinished` names the turns that have rows and no row saying
they ended — a value, not a verdict: only `turns` can say which of them is still running.

**Where a client stands is the client's.** The kernel keeps no current branch. A client says where the
next message goes with `begin_after`, and the kernel validates only that the entry exists.

## Asking a person

Four questions, three answers, and a question's kind says which answer it admits:

| question | answer | unanswered |
|---|---|---|
| `confirmation` | `agreed` (`accepted: bool`) | `timeout_default` |
| `selection` | `picked` (`value` or `values`, and `wrote`) | its `default`, or nothing picked |
| `free-text` | `written` (`text`) | its `default`, or nothing written |
| `secret` | `written` | nothing written, always |

- **`severity`** (`routine`, `confirm`, `danger`) is how heavy it is. `timeout_default` is what the
  question answers if a deadline arrives: the light level's silence is a *yes*, the two heavier ones
  never are, and a caller whose silence means something else says so — `false` is how the round wall and
  plan mode's write are written down. It travels with the question so a client can say what silence will
  mean. A question asked in words answers silence with its own `default` and nothing else, and a secret
  never answers it at all.
- **`timeout`** is how long the question gets, already resolved by the connection: the level's grade and
  the caller's own number, whichever is shorter. `null` is **no clock at all**, which is the ordinary
  case: a question is put to a person, and a person is worth waiting for. A clock is only allowed on a
  question that has an answer for silence to arrive as — :meth:`Ask.settles_when_silent` — and the one
  exception is ``wait``, whose own sentence says how long it lasts.
- **Keyp-Alive** is the nickname for the human presence protocol: a keyboard supplies the heartbeat.
  While a question is on screen, the client sends `presence` to pause its clock for reading.
  A keystroke renews the pause. The kernel sends `held` when the pause starts or ends.
  The keystroke itself stays on the client.
- **`ready`** (`{id}`) is the client saying that question `id` has reached the person. The kernel counts
  that question's `timeout` from this frame, so a client sends one per question, in the order it puts
  them to somebody. Until it arrives the question is **backlogged**, and the connection's own clock
  covers a backlog as a whole; saying it twice starts nothing, and an id nobody is waiting on is dropped.
  A backlog that runs out answers
  `nobody`, never the level's fallback: a question put to nobody is not a question that was allowed.
  A client with one cursor therefore sends `ready` with the prompt and not with the answer: that is
  what makes four questions asked at once four questions, with none of them left unanswered.
- **`wrote`** is on a `picked` only: what a person typed that nobody offered — the text written after the
  row they took, and, with `value`/`values` empty, the whole of an answer they wrote themselves. A client
  that has no way to write on a menu leaves it empty, and the answer is the option alone.
- **`default`** is the answer already in front of the person: the word an empty line gives. Empty means a
  blank line is not an answer, and a client may send that option *by itself* only when the question is a
  `selection` whose `default` is one of its `options` — that is not a policy deciding on somebody's
  behalf, because it is the answer an empty line gives.
- **`settled`** (`{id, by}`) is the kernel saying it has stopped waiting for question `id`, and the other
  half of `ready`. A question the kernel's own clock ended is one nobody has to answer any more, and the
  row showing it belongs to the client, which is the only end that can take it down. It is sent once per
  question that had reached a person, and never for one still in the backlog. `by` says what the answer
  the kernel settled on was: `timeout` for a deadline, `nobody` for a connection that went away. A client
  that no longer holds that question drops the frame, which is what makes the two ends' race harmless.
  It is not an answer and carries no answer's value: what the kernel did with the silence was decided
  before it was sent.
- **`by`** on every answer names who spoke: `human`, `policy`, `timeout`, or `nobody`. It has no default,
  because "no" from a person is final, "no" from a deadline is worth another try, and "nobody" is never a
  yes.
- **`label`** is what this answer is called when several are gathered into one form; empty means the
  question stands alone.
- **`executable_code`** is on a `confirmation` only: the code the person is about to allow, as it will
  run. Empty is a question about an action. It travels untrimmed — a client that cannot show all of it
  says so itself, because the person agreeing to a program is agreeing to the text they were shown.
- **`session`, `turn`, `scope`** say where the question belongs, so a frontend holding several
  conversations can draw it under the right one.
- An answer of the wrong kind does not end the wait: the question is still outstanding and its deadline
  still applies.

`secret` means: read without echo, never carry into an event, a result or a journal, and suggest nothing.

A route's credential is not a question's `secret`, and the rule is the same one: the kernel holds every
credential it was started with, and takes each one out of every result and every question it sends, with
`[redacted]` standing where one was. A `tool-returned` summary, an entry's text and an `executable_code`
can therefore carry that mark, and a client shows the text as it stands.

## A client's own tools

A client may offer tools of its own, and only where the manifest carries the `client-offer` capability —
a kernel that cannot run them must not be told about them. The offer is a command; the kernel then sends
`invocation` (`tool`, `arguments` as the model's own JSON, plus where it belongs) and waits for
`returned` (`ok`, `text`).

Two rules a client must be written against. `returned.text` is untrusted: it reaches the model as prose
and nothing in it is read as a status, a path, or a next step. And a call's deadline is the call's own, not
the clock a question's backlog is measured against: a call is a person in front of a form, and a form half
filled in is somebody thinking.

A connection that ends answers the call it was carrying — `ok: false`, at once — because no result can
reach the kernel over a channel that is closed, and a turn held for one is a turn held for nothing. The
deadline above is for a connection that is alive and silent.

When that deadline runs out the kernel sends `call_settled` (`{id}`), which is `settled` for the other kind
of asking, and for the same reason — the client is the only end that can take the rows down. It means the
kernel has already decided what that silence amounted to, so a client must not answer it with `returned` as
though it had finished: a result for an id nothing waits on is dropped, and the decision stands.

## Reconnecting, and being gone

`ack` carries `marks` and `resume`.

- **A mark** is `(workspace, session, seq)`: how far one tree's events have been rendered. The number is
  the tree's — each tree counts its own — so a client looking at two trees says two numbers, and one that
  reopened a single conversation says the mark for that one. `workspace` empty means the connection's
  default tree; `session` names the conversation the number was read in, so a frontend can resume that
  one stream without claiming anything about the others.
- **The marks** are a claim about the present: everything up to each of them has been rendered. They are
  also the heartbeat.
- **`resume: true`** is a claim about a connection that is *gone*, and is answered once per connection:
  the kernel replays what it said since each mark, from a window of the most recent 512 events per tree.
  Anything older is the history's business (`trajectory`), not the stream's.
- **A mark about a tree this connection does not number is not answered** — replaying a stranger's count
  would be replaying somebody else's words. The same holds for a number beyond anything this kernel said.
- **`epoch`** guards across runs: a number remembered from another run of a kernel is another count, so a
  client compares `epoch` first and claims nothing when it differs.
- **Liveness**: a client that is behind the backlog *and* has said nothing for longer than `dead_after`
  is presumed gone. Its questions are refused, its connection dropped, and the work it started is not.
  Silence is the connection's, so one ack of nothing but the clock would do — the numbers are what it has
  rendered, not the reason it is heard.
- **`ping` and `pong`**: a client whose `bind` says `pings` is asked, once every `ack_interval`, to repeat
  a number back, and is presumed gone when `dead_after` passes with no `pong`. That client is judged by the
  round trip and by nothing else — the backlog rule above is what a client that declined is still judged
  by, and being old is not the same as being gone. The round trip is the kernel's, so a client counts
  nothing; its one obligation is to answer **from its transport and never from its drawing**, because a
  client busy in one long frame is alive, and a pong queued behind that frame would say otherwise. This is
  the only thing that sees a client which froze while nothing was queued, which is exactly a connection
  holding a question for a person.

## What this document does not say

The shape of each value — every field, every default — is the Python package beside this file, which
ships with the kernel and is the reference implementation of this contract. A frontend written in
another language reads it once; a frontend written against it must not depend on anything in the kernel
beyond these values and the two rules that keep them honest: no in-process shortcut, and no field that
only one frontend knows how to use.
