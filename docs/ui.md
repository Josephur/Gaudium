# The Web UI

The server serves a chat UI for its models at `/` (files from `--ui-dir`, default `./ui`). It is plain
ES modules with Preact and htm vendored under `ui/vendor/`: no build step, no package manager. Everything
it knows about the server comes from the HTTP API and the live event stream (`server.md`); everything it
stores stays in the browser.

## 1. Pages and state

- One page: the conversation list on the left, the open conversation, the composer at the bottom, and the
  live readout above the composer while a reply streams.
- **Conversations** are kept in the browser's IndexedDB (database `gaudium-ui`, schema 2,
  `ui/js/lib/migrate.js`), never on the server. A conversation is a tree: editing a message or
  regenerating a reply makes a branch, and the arrows on a message switch between branches. **Export all
  chats** writes them to one JSON file; **Import chats** reads such a file back.
- **Settings** are kept in `localStorage` (`gaudium-ui.settings.v1`): section 11.
- With an API key on the server, the key goes in Settings; the UI sends it as a Bearer token.

## 2. The connection

On load the UI reads `/props` and `/gaudium/ui`, and opens `/gaudium/events`. The `hello` event names the
resident model, its context, its methods and what the server offers; `engine` events drive the card chip
in the header (`card ready`, `card parked`, `waiting for the card`, `loading <model>` with the seconds, `engine failed`,
`server not reachable`). A
closed event stream is reopened after 3 s, and a stream that has heard nothing (not even the server's
10 s `ping`) for 25 s is taken for dead and reopened, as it is when the browser comes back online or a page
returns from the back/forward cache; a new stream starts with the current `hello` and `engine`. While the
engine is not ready the composer says so: its placeholder and a status chip follow a model switch (releasing
the card, then loading the new model, with the seconds), a load, a park, the card queue or a failed load, and
the new model's name replaces the old one as soon as its load starts. **Engine & Model** shows the engine state and its actions
(load a model, release the card, hold the card while idle) and the model's description.

The server writes the identity of the page's files into the page and names it in every `hello`. A page left open over an
update sees at its next connection that the two differ and shows **A new version of this page is ready** with **Reload**
and **Later** (hidden until the next version). It never reloads by itself, and **Reload** waits for a running reply. The
open chat and the text in the message box are there again after the reload. If attached files or an edit in progress would
be lost, the page names them and asks first. In a browser that stores no chats, the open chat is carried over and the page
names how many others would be lost. An update that leaves the page's files alone shows no notice.

Choose a model and, for a Direct model, exactly what is loaded: the format of its weights, of the cache's keys and
of its values, the drafter (or none) and the drafter's format. The server lists them; every format that Gaudium runs
anywhere is always shown. A grey one says which of two things it is, and tells the reason when you tap it or open
**Why are some greyed out?**: **Not built yet** is open work for this model, with its issue number, and **Not possible**
does not apply to this model, has no file on this machine or does not fit the card. Choosing one part can change
another (FP8 values need FP8 weights in some models); the screen says what changed with it. Below the choice stand
what the format covers, the card memory the load needs and a note when no card run of this combination is on record.
Changing formats needs the same access as **Add model** and restarts the server. Saved formats are checked
again at startup. If a saved choice has become unusable, the screen shows why it was skipped and reports
the formats the server started with when the entry can still run. When format editing is unavailable,
the screen shows the loaded formats and lets you pick among served entries.
The screen applies your choices when you press the load button. The running model
remains visible above your selection. Clicking outside,
pressing Escape or closing with unapplied changes asks whether to keep editing or discard the changes.

The screen can be closed while a model loads: the load goes on and the header follows it. A change that restarts the
server needs no open page either: the restarted server loads the chosen model by itself.
The server remembers the model you loaded last here and loads it at every later start. While a model loads,
the screen names it, says since when, and who started it: this screen, another tab, a chat message or another
request, another program, or the server's start. **Load … next** waits for that load and then runs yours.
When the selected settings are what runs, the button says **Running now**.

If the server is away (a restart, a proxy's 502, 503 or 504, a lost connection), the page says that it is not
reachable, keeps your choices, tries again by itself and goes on when it is back. **Stop waiting** ends that. A server that stops can take
minutes, because its worker closes the card first: the page then says what it waits for, in the words of `GET /health`.

**Context size** has a slider and a field that accepts values such as `131072`, `128k` and `1m` up to
the limit for the selected entry. The screen shows the configured total and the checkpoint's own maximum
per slot, with a reason if editing is unavailable. The server runs startup checks on the offered sizes.
For Direct entries it plans card memory for the selected settings and shows the largest size that fits
when a card memory estimate is available. A refusal can include the memory required and the amount
available. A listed entry that is refused at its current size can become available at a smaller size.
The screen also warns if the chosen size leaves too little room for image input.

The field rounds up to a multiple of 4,096 tokens within the entry's limit. Applying a new size needs
the same access as **Add model**, restarts the supervised server and saves the size for later starts.
**Parallel slots** is how many replies run at once. The slots share the context evenly, and the screen shows
the tokens each one gets and the largest number that fits. **Default draft tokens** chooses the model's `--draft-tokens`
default right below the slots (**As started**, `auto`, `off`, an exact count or `at most <n>` within the planned drafter's
range, or disabled with the reason when the selected drafter or slot count runs without speculation; per-request
`gaudium_draft_tokens` still overrides it). **Images** chooses whether the model reads images, and
whether the card or the server's processor does it. **Kept prompt positions** chooses `--prefix-cache` for that model
(**Automatic** up to the default 8, **Off**, or an explicit **Number**, with the plan showing how many fit beside the context,
slots and images and refusing an explicit count above what fits). For a model with Qwen4's per-layer lookup table,
**Qwen4 lookup table** offers **As started**, **Automatic**, **Host memory**, **Disk** and **Card memory** (greyed out on Direct
with its refusal reason). **Host memory cache** shows the server-wide `--cache-ram` budget and how much of it is in use across
all models, without changing it. A choice that does not fit is grey, and a tap on it gives the reason.
**As started** (or matching the server's start) goes back to the options of the server's command line. None of these changes a format, and nothing
loads before you press the button.

If changing the context, slots, images or formats of an existing entry passes startup checks but the device load
fails, the screen reports the error and tries to restore the previous settings. It can undo the change
only once, and only if nobody has saved settings for any model since. If the restart interrupted the reply
that identifies the change, the screen asks you to check the current settings instead.

**Add model** registers a text model. Pick a supported checkpoint folder or enter its absolute path
on the server, inside a configured model store. For Direct text serving the folder needs a model
configuration, tokenizer and Safetensors weights. The picker can also list GGUF files. Direct GGUF
text loading is still pending. [Issue #783](https://github.com/Josephur/Gaudium/issues/783)

Give the entry a unique name and optionally choose a drafter in a separate compatible checkpoint
folder. The form starts at 4,096 tokens and one parallel slot (lane). The context is the total budget
across all slots. With several slots, each gets an even share rounded down to a whole 4,096-token
chunk. The form previews the split. Direct checks the lane count and context for the chosen checkpoint
and settings. A new entry defaults to automatic weight precision, which the Direct load resolves
from the checkpoint and its execution settings. Explicit per-model command-line settings take
precedence over the registration defaults, and saved context and format changes are reapplied
when they still pass startup checks.

**Add and load** checks the files and Direct load settings before asking the supervisor to restart.
The registry replaces its previous version after startup validation succeeds. If startup refuses a
trial, the next supervised start uses the previous registry. Device loading follows startup
validation, and the engine status reports any load error.

Configure image-generation models at server startup and use the image composer at `/images.html`
on a mixed server. [Image serving](qwen-image.md#mixed-serving)

The mock engine still checks registration files and settings such as the name and context, then
serves test replies without Direct admission or a card load.

**Use DFusion** and **Learn from new replies** are separate. With learning off, inference uses a
promoted draft when available and otherwise uses the base drafter. The saved draft list checks the
model, drafter and precision against the checkpoint binding. **Create new** starts a separate draft.
Switching checkpoints saves the previous one and restarts the server. Only one checkpoint is active
across the server. Learning starts paused on restart. The advanced live controls apply immediately.

The **Features** tab on the model page can turn startup NIC features (`disabled_taps`: 1 for
context radar, 2 for observatory and 4 for mind reader) and per-model live views (`live_views`: 1
for Brain Scan X-Ray `--xray`, 2 for Ghost drafts `--ghost-drafts` and 4 for Interactive interfaces
`--a2ui`) on or off per model, while keeping unavailable choices visible and disabled with their
reason. Applying changes updates `/props`, `/props?model=<id>` and `/gaudium/a2ui`; changing only
live views on the resident model applies without reloading the card.

#### Optional supervised model management

Set `GAUDIUM_MODEL_REGISTRY` to a private absolute directory outside the UI and model stores.
Use a single server with automatic restart on clean exit and failure. Keep the directory writable
only by the server operator. Supply one absolute model storage directory per line in `roots`.
Use only trusted stores. The engine setup response includes registered paths. DFusion uses the
directory of the launch checkpoint and lists compatible `.dfusion` and `.dfusion-head` files.

Before registering the first alias of a Direct family without a configured owner, pass `--h6 FILE`
or set `GAUDIUM_H6` in the supervised server's startup configuration. The H6 file must be available
to the server. If the family already has an owner, the new alias uses that owner's H6 file.
A `--q4-direct-nic` profile given at startup also applies when the registry supplies the only Qwen4
model.

For passwordless LAN management, list trusted HTTPS authorities (including nondefault ports) in
`hosts` and private IPv4 client networks (/24 through /32) in `networks`, one entry per line.
All clients in those networks can manage models, change learning and trigger restarts.
The server checks the direct peer, TLS, host and browser origin. Avoid a proxy that would make
untrusted clients appear to come from a trusted network. Existing API authentication still applies.
Without this opt-in, remote browser management requires an authenticated server.

After a reload, the UI asks `POST /v1/streams/lookup` which of its replies are still running; such a reply
is shown as running and can be stopped (`POST /v1/chat/completions/control`), but its text is not taken
over: it reaches only the connection that asked for it.

## 3. The composer

Enter sends, Shift+Enter starts a new line, Esc stops a streaming reply, Ctrl+/ lists the shortcuts.

### 3.1 Settings of a reply

The message box has the controls for every day: thinking, effort, drafts and the way to draft. Settings,
Replies has these and all others in groups, each with one line of help:

| Group | Settings |
|---|---|
| Sampling | temperature, top-p, top-k, min-p, seed, presence, frequency and repetition penalty |
| Output | text, JSON or JSON by a schema (`response_format`), stop texts, longest reply, answers (`n`, 3.5) |
| Thinking | on or off, effort, longest thinking (`thinking_budget_tokens`) |
| Speed | draft tokens, drafting method, reuse of what was read (`cache_prompt`) |
| Tools | whether the model calls tools (`tool_choice`), several calls at once |
| Rarely needed | loop guard, token bias, `coupled`, `draft_trunc`, `ignore_eos`, with X-Ray on the number of `top_logprobs` |

Values are kept in this browser for each model. A value from before that applies to every model until it is
changed for one.

- An empty field uses the model's own default, which the field shows.
- A value that is not at its default is marked "changed". The message box then shows how many of the
  settings it does not show itself are changed, and opens the panel. **Reset to defaults** puts all of them
  back for the loaded model.
- A number out of range is marked with the range. If it is sent anyway, the server refuses it.
- A setting that the loaded model cannot use, or that does not go together with another one, stays in
  place, switched off, with the reason. It is not sent then.
- "At least one" tool holds for your message. After a tool's answer the model may write its own.
- A summary of the chat (compaction) is not shaped by the output settings.

### 3.2 Draft tokens and the speculative method

**Draft tokens** ("drafts:" beside the message box, and Settings, Replies) sets how many tokens the
drafter guesses ahead in each step. It is there for every model that is loaded with a drafter, and its
numbers are the range the server reports (`draft_tokens`, see `server.md` 7.4):

- **auto**: the engine chooses. This is the default unless the server was started with `--draft-tokens`,
  and the first entry always names the default
- **off**: no drafts. The readout then shows plain decoding
- **Exactly this many**: 1 to the drafter's maximum
- **Engine chooses, at most**: automatic, never above the number

The reply is the same at every setting. Only the speed changes. The choice is sent as
`gaudium_draft_tokens` when it differs from the default, is kept in this browser for each model, and the
line under a reply names it. A kept number that a newly loaded drafter cannot do is not sent: the default
applies and the control says so. With a drafter that works at temperature 0 only, the control is off
while the request samples, and its tooltip gives the reason.

The method picker lists the method IDs the server says a request may name (`hello.methods.selectable`,
see `server.md` 7.4) when the engine has more than one way to draft. With one, its name is a badge. An
older server without the list offers the greedy and sampled IDs from `hello.methods`.
Each ID is sent intact as `gaudium_method`, including any commas in its draft-width list.
At temperature 0 the sampled-only method is not offered. Picking a greedy-only method while the request would sample:

- with the temperature left empty (the server's default is to sample): the request is sent at
  temperature 0 and a `greedy` chip says so;
- with a temperature above 0 set by hand: the request uses the engine’s sampled method. The
  `sampled: <method>` chip names it. Set the temperature to 0 to run the selected greedy method.

A saved choice the loaded model does not run is treated as `default` while that model is loaded and comes
back when a model that runs it is loaded.

### 3.3 Thinking, effort, and steering

**Thinking** turns the model's reasoning on or off (`chat_template_kwargs`); with it on, the effort picker
lists the template's reasoning-effort levels (`/props` `chat_template_caps`). For a model whose chat format
cannot leave the reasoning out (`supports_thinking_off` is false there), Thinking stays on and the button
says why. Earlier turns' reasoning is sent back by default (setting `sendReasoning`), so the template renders the history as the model wrote it
and the engine can reuse the prompt's rows.

**The date.** Every request of a chat names a day (`gaudium_date`, `server.md` 3), for a model whose
template writes the date into the prompt: the browser's local day when the chat's first message was sent. The
chat keeps that day over midnight and in another time zone, so its prompt still begins with what the engine
kept. After 12 hours without a message the next one (also a regenerated or edited one, or a compaction) names
the local day it is then, and the chat keeps that one. The chat is then read once from its start. An imported
chat takes the present day with its next message.

**Steering** appears beside Thinking whenever the server runs `--steer`, even when the insights column is
hidden. For every model whose `/props` reports `insight.steer.enabled` and `apply.wired`, steering
(`enabled`, `mode`, and strength `alpha`) is kept per chat — starting from the server's mode and strength
with steering **off by default** — and sent with each request as `gaudium_steer`, requiring no admin key
and never affecting other chats or API clients. Mode and strength stay in the Dimmer card and edit this
chat's copy (with no `POST /gaudium/patch` calls from the chat page); changes made while a reply is
running take effect from the next message. For a model without a patch or on a read-only engine, the
switch is shown disabled with the server's reason and `gaudium_steer` is never sent (including after
switching models mid-chat); on a server started without `--steer` the switch is not shown.

### 3.4 Attachments

The clip button, drag and drop, and paste attach files:

- images, for a model with a vision tower;
- videos and animations, drawn into frames in the browser (settings `videoFps`, `videoMaxFrames`,
  `videoMaxSide`);
- text files and PDFs; a PDF is read in the browser (setting `pdfMode`: `text` sends its text layer,
  `images` its pages as images, for a vision model);
- pasted text longer than `pasteToFile` characters becomes a text attachment.

The composer's limits follow `/props` (image size, image tokens per request).

### 3.5 Several answers

**Answers** (Settings, Replies, Output) asks for several answers to one message (`n`). The default is one. The
highest number is the server's `--max-choices`, which `/props` names as `max_choices`. An older server does not
say it, and refuses a number that is too high with its limit.

- Each answer is a branch of the chat, beside the ones a regenerated reply makes. They are written together, and
  the arrows switch between them already while they are. The next message goes on from the answer on the screen.
- Each keeps its own text, reasoning, end, seed and numbers. The live model insights, the prefix details and the
  record of each step belong to the first answer, and so does the card's record (HBM flow, step split): the others
  say that it is measured there. Ghost drafts are not shown.
- **Tools** do not run by themselves for one answer among several. An answer that asks for one says so and has a
  button, **Continue with this answer**. Only then its tools run, with the same question before each as always.
  If you write a message there instead, the model is told that the tool was not run.
- Only the first request of a reply asks for several. A tool loop, a branch from an X-Ray token, a summary and a
  count of the context always go on with one, also when the extra request JSON names `n`.
- Together with **Longest thinking** the setting is switched off and says why: the server refuses the two together.
  With a server that gives one answer only it is switched off as well. At temperature 0 all answers are the
  same, and the setting says that.
- **Stop** ends all of them, because they are one request. Each keeps what it has. A request that is refused, or
  stopped before any text came, leaves one reply and no empty branches. The server marks an answer as finished
  only when all are done, so one that was already complete is shown as stopped too.

## 4. Replies

The reply streams as Markdown (headings, lists, tables, code with a copy button and highlighting, maths
with KaTeX; both load on first need). The reasoning goes
into a block above the answer, open while it streams and folded once the answer starts (setting
`showReasoning`). A reply carries its numbers under it (tokens, time to first token, decode rate, the method
that ran) and can be copied, regenerated or branched. **Stop** ends a reply; the engine stops at its next
launch.

## 5. Tools

- The built-in tool `get_datetime` (setting `builtinTools`) runs in the browser.
- MCP servers (Settings → Tools): tools declared read-only are offered by default. To add a tool for a
  non-file action, enable it individually in the server's tool list. Tools with standard file-writing names
  such as `write_file`, `edit_file`, and `move_file` are blocked. This applies to existing connections too.
  A server is reached directly,
  or through the server's MCP proxy (`/cors-proxy`, `--mcp-proxy`, `mcp-proxy-https.md`) when the browser
  cannot reach it itself.
- The chat asks the model to return requested file contents in its reply. MCP servers enforce their own
  filesystem permissions. Use accounts without file write access for tools that could write through a
  general-purpose operation. A tool's read-only declaration comes from the server.
- A call waits for approval (**Run**, **Decline**, **Always allow**; setting `askTools`) unless the tool
  is in `allowedTools`. Its result goes back to the model and the reply continues, for at most
  `maxToolTurns` rounds.

## 6. The live readout

While a reply streams, the docked readout above the composer shows the method, precision, temperature and
seed, then decode rate, time to first token, prefill rate, time per step and steps, from the stream's
`timings` and the `live` events. Its strip splits each step's time (verify, drafts, readout, other) and
shows the HBM traffic from the engine's level-0 profile (`profiling.md`): counted by the card on a Direct
engine, else modelled, which the tile's tooltip and foot say. A number the card does not give is replaced by
the reason. For a speculative method its chart draws the
tokens of each decode step: while streaming from the chunks' cumulative `launches`, after the reply from
`gaudium.aseq`. A reply with neither (an engine without a launch feed) shows "per-step record not available"
in place of the chart, never bars spread from a total. The readout can be folded to one line. After the
reply, the same panel opens from the reply's numbers.

## 7. X-ray

Setting `xray` asks for `top_logprobs` and shades each token by its entropy; hovering a token shows the
alternatives the model weighed, and clicking one forks the reply from there.

## 8. NIC-core panels and ghost drafts

On a server that offers them (`/props`), the UI asks for the NIC-core readouts (`gaudium_insight`,
setting `insight`: `context-radar.md`, `mind-reader.md`, `steering.md`) and draws their panels, and shows ghost drafts
(`gaudium_ghost`, setting `ghost`: `ghost-drafts.md`), the drafts of each speculative step in grey ahead of
the reply.

With a steering patch (`--steer`) the same column holds the Dimmer: the on/off switch (synced with the
composer's **Steering** switch), Auto or Manual mode, and the dose slider — all per chat when
`apply.wired` is true (sent via `gaudium_steer`, no `POST /gaudium/patch`; changes during a reply take
effect from the next message) — plus the reply's verdict, a layer-by-token map with three views and the
tokens shaded by their reading. `steering.md` says how each number is made.

## 9. Interactive interfaces (A2UI)

With setting `a2ui` on a server started with `--a2ui`, requests declare the page's renderer
(`gaudium_a2ui`) and the model may answer with an interactive interface, drawn in the reply. The format is
[A2UI 1.0](https://a2ui.org/specification/v1.0-a2ui/) with its basic catalog: all 18 components, the 14
functions, checks, templates and `@accessibility`. `ui/js/lib/a2ui.js` reads the messages and keeps the
surfaces, `ui/js/lib/a2ui_functions.js` evaluates values, `ui/js/ui/a2ui.js` draws.

- **Transport.** The model writes a JSON array of messages between `<a2ui-json>` tags in its reply. A pressed
  button goes back as a user turn with one `action` message in the same tags. With `sendDataModel` the
  action carries the surface's data under `metadata.extensions.gaudium_data_model`.
- **Mistakes.** What cannot be drawn or cannot work is listed under the interface, and **Ask the model to fix
  it** sends the list back with the protocol's error codes. Nothing is sent by itself. What is drawn but not
  written to the standard is counted beside **Show the JSON**. An unknown component shows its children, or a
  line that says it cannot be shown. A check that cannot be evaluated is reported and skipped.
- **Older chats.** Interfaces without a version or of version 0.9, bindings and checks without the `@`, and
  heading variants of `Text` still draw. A version the page does not know is drawn as 1.0 with a remark.
- **Limits.** 10,000 drawn parts, 50 levels, 500 elements per template, list indexes up to 10,000, patterns of
  256 characters that cannot backtrack without bound. Over the first two the interface is not drawn and says why.
- **Addresses.** Only `http(s)` and base64 image, audio and video data load; links may also be `mailto:` and
  `tel:`. `Text` takes Markdown without HTML and pictures. A relative address is refused, which is stricter than the standard: it would reach the engine's server.
- **Not used.** Functions of the agent (`callAgentFunction`) and catalogs other than the basic one.

`ui/test/a2ui-spec.test.mjs` runs the protocol's own conformance cases, schemas and examples
(`third_party/a2ui-spec/`) against the page and against the instructions the model gets.

## 10. The context ring and compaction

**The ring** around the send button shows how much of the model's context the next turn takes: the
conversation as it would be sent, plus the draft. Green up to 80 %, yellow up to 90 %, red above (the
percentage is rounded up, so it agrees with the colour); the tooltip gives the numbers. The size is counted
by the server (`POST /gaudium/count_tokens`, the same template, tools and image spans as the request);
only a server without that route gets an estimate (3.4 characters per token, one token per character
outside ASCII).

**Automatic compaction** (setting `autoCompact`, threshold `compactAt`, 90 % by default, 50 to 99): before
a turn whose prompt plus the reply's reserve (the `max_tokens` setting, else 4,096 tokens, at most a
quarter of the context) would pass the threshold, the UI asks the model for a summary of the conversation
so far and sends the turn with the summary in place of the earlier messages. The summary has a budget of
about a twelfth of the context (256 to 6,144 tokens). It is added to the system message, so no turn is
put in the model's mouth. The earlier messages stay in the conversation for the user; a marker shows where
the compaction is, and its summary can be read.

**By hand:** `/compact` (optionally with a focus: `/compact the API design`), Ctrl+Shift+L, or the
ring's panel. A reply that failed because the conversation no longer fits offers **Compact and retry**.

## 11. Settings

| Setting | Default | Meaning |
|---|---|---|
| `apiKey` | empty | the server's API key, sent as a Bearer token |
| `system` | empty | the system message of new turns |
| `theme` | `system` | `system`, `light` or `dark` |
| `thinking`, `effort` | `on`, `default` | reasoning, and its effort level (3.2) |
| `showReasoning` | `stream` | open while it streams then fold, `always` or `never` |
| `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `max_tokens` | empty | sampling; empty = the model's defaults |
| `answers` | empty | answers to one message (3.5); empty = 1 |
| `method` | `default` | `gaudium_method` (3.1) |
| `draftTokens` | empty | `gaudium_draft_tokens` of each model (3.1); no entry = the server's default |
| `sendReasoning` | on | send earlier turns' reasoning back |
| `pdfMode` | `text` | PDFs as text or page images (3.3) |
| `videoFps`, `videoMaxFrames`, `videoMaxSide` | 2, 64, 768 | how video files are drawn into frames |
| `pasteToFile` | 2500 | pasted text longer than this becomes an attachment (0 = never) |
| `telemetry` | on | the live strip under a streaming reply |
| `builtinTools`, `askTools`, `maxToolTurns` | on, on, 12 | tools (5) |
| `autoCompact`, `compactAt` | on, 90 | compaction (10) |
| `a2ui`, `insight`, `ghost`, `xray` | see `ui/js/lib/settings.js` | sections 7 to 9 |
| `custom` | empty | extra request JSON, merged last into every request |
| `mcpServers`, `allowedTools` | none | MCP servers and the tools that run without asking |

## 12. Tests

- `node --test test/` in `ui/`: unit tests of the pure modules (stream parsing, the context ring, the
  conversation tree, media, MCP, A2UI and the rest), no browser and no server.
