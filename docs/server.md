# The HTTP server: API and live protocol

`gaudium --serve` serves the models it is given over HTTP (and HTTPS, see `mcp-proxy-https.md`): three
generation APIs (chat completions, Messages, Responses), plain completions, tokenizer routes, the Files
API, the live event stream the Web UI draws from, and the Web UI itself (`ui.md`). Every flag is in
`gaudium --help-all` (copied in `reference.md`). This page describes what goes over the wire; the code is in
`gaudium/src/server/`.

For the experimental [Direct-SCAL server](g2cfirm.md#serving-qwen4-text),
use one BF16 Qwen4-35B-A3B checkpoint. Clients share one generation lane
under an external card lease. The ordinary server still supports multiple
models, drafters, media and active NIC services.

## 1. Requests, the API key and errors

- One request per connection (`Connection: close`); bodies are JSON unless stated. `OPTIONS` gets `204`
  for every path (CORS preflight); responses allow any origin, the methods `GET, HEAD, POST, DELETE,
  OPTIONS` and the headers `Content-Type, Authorization, X-Api-Key`.
- **The API key** (`--api-key`, or `GAUDIUM_API_KEY`): a request presents it as
  `Authorization: Bearer <key>` or `x-api-key: <key>`. With no key configured every route is open. With
  one, only `GET /health` and the Web UI's files are answered without it; every other route, listed or
  not, gets `401` (the gate is the verified `route_admit` in `gaudium/decisions/src/route_auth.rs`; the route table
  is `server/routes.rs`). A request under `/v1/` or `/gaudium/` that the table does not list also needs
  the key, so a new route is closed by default.
- **Errors** are JSON. The chat, completion and Responses routes answer in the OpenAI shape
  `{"error": {"message", "type", "code"}}`; `/v1/messages` and any request with an `anthropic-version`
  header in the Messages shape `{"type": "error", "error": {"type", "message"}}`. Types:
  `invalid_request_error` (400, 405, 409), `authentication_error` (401), `not_found_error` (404),
  `server_error` (500, 503).
- **Unknown request fields are never refused.** Each top-level field of a chat or Responses request is
  applied, or accepted and named in the reply's `gaudium.ignored` with the reason (for example
  `"store (not applied: completions are not stored)"`), or (for a field whose silent dropping would
  change the reply) refused with a 400 that names it. A field the server does not know is reported as
  `"<name> (unknown field)"`. The tables are `server/chat_fields.rs` and `server/responses.rs`.

- **Images, videos, audio clips and files never block a conversation.** A chat client sends its earlier media
  again with every turn, also after the user picked another model, so refusing one would refuse every later turn too. What cannot be used is left
  out instead: the prompt holds a short note in its place, and `gaudium.ignored` names it with the
  reason. The same rule holds for every model:

  | Media | In the last user message | In any other message |
  |---|---|---|
  | Malformed, remote or of an unknown format | 400 | left out |
  | Images, videos or audio for a model that takes none | 400 | left out |
  | A file or document that cannot be read, is no longer stored, or passes the document limits of a request | 400 | left out, the oldest first |
  | An image or video over the decode limits, or with no host memory to encode it | left out | left out |
  | An audio clip longer than the model takes | 400 | left out |
  | More images and videos than `--vision-max-tokens` allows | the oldest are left out | the oldest are left out |
  | More audio than `--audio-max-tokens` allows | 400 | the oldest are left out |

  In the Messages API a tool's result comes in a `user` message; it counts as any other message.

  Before that, every model with a vision tower resizes an image to the size its tower was planned for
  (`--vision-max-patches`).

## 2. Routes

| Method, path | Key needed | What it does |
|---|---|---|
| `GET /health` | never | `{"status":"ok"}`, also while a model loads or loads again after a failed request. 503 with `"status":"error"` and `"reason":"card_closed"` once the card stays closed after a fault: the server has to be started again. 503 with `"status":"stopping"` while the server stops, with `"waited_s"`, `"limit_s"` and what it waits for: `"reason":"request_ending"` (a request or other work on the card), `"load_ending"` (the load of a model), `"card_closing"` (its worker closes the card) or `"stopping"` (the rest). Every other route then answers 503 |
| `GET /v1/health` | with a key set | the same, under the API prefix |
| `POST /v1/chat/completions`, `/chat/completions` | yes | chat completions (section 3) |
| `POST /v1/chat/completions/control` | yes | `{"id": "<reply id>"}` stops that running reply (also one waiting for the card); `{"ok": true}` when it was running |
| `POST /v1/messages` | yes | the Messages API (section 5) |
| `POST /v1/messages/count_tokens` | yes | `{"input_tokens": n}` for a Messages body, rendered exactly as it would run |
| `POST /v1/responses`; `GET`, `DELETE /v1/responses/{id}`; `POST /v1/responses/{id}/cancel`; `GET /v1/responses/{id}/input_items`; `POST /v1/responses/input_tokens` | yes | the Responses API (section 6) |
| `POST /completion`, `/completions`, `/v1/completions` | yes | plain-text completion of a `prompt` (section 10); `GET` on these paths is a 405 |
| `POST /tokenize` | yes | `{"content": "...", "model"?, "parse_special"?: true}` → `{"tokens": [...]}` |
| `POST /detokenize` | yes | `{"tokens": [...], "model"?}` → `{"content": "..."}` |
| `POST /apply-template` | yes | a chat body → `{"prompt": "..."}`, the text the model's chat template renders |
| `POST /gaudium/count_tokens` | yes | a chat body → `{"n_prompt_tokens", "n_ctx", "max_tokens", "fits", "images", "videos", "image_tokens"}`: its exact prompt size and the reply room left (`"return_tokens": true` adds the ids; the Web UI's context ring, `ui.md` 10) |
| `GET /v1/models`, `/models` | yes | the served models, in both list shapes (section 8) |
| `GET /v1/models/{id}` | yes | one model entry; 404 when it is not served |
| `GET /props[?model=id]` | yes | a model's properties: context, template capabilities, modalities, methods, generation defaults (section 8) |
| `GET /models/sse` | yes | the model list again whenever a model's state changes (server-sent events) |
| `POST /models/load`, `/models/unload` | yes | `{"model": id}`: load that model on the card now / park the engine (section 8) |
| `GET /gaudium/engine`, `POST /gaudium/engine` | yes | the engine's state; actions `start`, `park`, `release`, `hold`, `unhold` (section 8) |
| `GET /gaudium/events` | yes | the live event stream (section 9) |
| `GET /gaudium/live` | yes | the latest live snapshot (section 9) |
| `GET /slots` | yes | one entry per lane of the resident model (`--parallel`) |
| `POST /v1/streams/lookup` | yes | `{"ids"?: [...]}` → which of those reply ids are still running (a reloaded page asks) |
| `GET /gaudium/requests` | yes | the recent requests, with `--debug-endpoints` only (404 otherwise) |
| `GET /gaudium/ui` | yes | what the Web UI needs to know: `{"root","gaudium":"/","events":true,"files":0|1}` |
| `GET /gaudium/a2ui` | yes | the interactive-interface (A2UI) capability (`--a2ui`) |
| `POST /gaudium/patch` | yes | `{"enabled"?, "mode"?: "auto" \| "manual", "alpha"?, "model"?}` → `{"model", "steer"}`: the live control of activation steering (`--steer`, `steering.md`); a 400 with the reason on a model served without it. `{"weights": {"name", "strength"?}, "model"?}` → `{"model", "weight_patch"}` selects a registered weight patch while the model is idle; a Direct model is loaded again for it (`steering.md`) |
| `GET /gaudium/insight/passage?from&to[&job]` | yes | the text of a span of a NIC-core readout request's context, by its `job` (the last 8 are kept; `context-radar.md`) |
| `POST /v1/files`; `GET /v1/files`; `GET`, `DELETE /v1/files/{id}`[`/content`] | yes | the Files API (`--files-dir`, `files-api.md`) |
| `POST`, `GET /v1/messages/batches`; `GET`, `DELETE /v1/messages/batches/{id}`; `GET .../{id}/results`; `POST .../{id}/cancel` | yes | request batches, Messages-API shape (`--batch-dir`, `batches.md`) |
| `POST`, `GET /v1/batches`; `GET /v1/batches/{id}`; `POST /v1/batches/{id}/cancel` | yes | request batches, OpenAI shape, input and output in the Files API (`batches.md`) |
| `/cors-proxy` (any method), `GET /gaudium/proxy` | yes | the MCP proxy and its status (`--mcp-proxy`, `mcp-proxy-https.md`) |
| any other `GET` / `HEAD` | never | a Web UI file (`--ui-dir`, default `./ui`) |
| anything else | | `404 unknown endpoint` |

A request names its model with `model` (a served id). An unknown or missing name means the resident
model, else the first one served. Only one model holds the card at a time: a request for another one
waits in the card's turn queue while the server parks the resident model and loads the asked one.

After a fault the worker process of a Direct model may stay and still hold the card. The server then
logs its process id and state (`worker <pid> is still there`), never ends it, and starts no other one.
With `--exit-on-card-fault` it also leaves only once that worker has.
The log says `worker <pid> has left` once it has, however late.

**Stopping the server.** Asked to stop (SIGTERM, SIGINT, SIGHUP or SIGQUIT), the server ends only once its worker has
closed the card and left, or after `--stop-limit` seconds (default 320). The log and `GET /health` say
what it waits for. The limit counts from the signal and covers the whole wait, also for a request or a
load that hangs. At its end the log names the worker process that is still there; the server leaves it
alone and ends, at most 20 s later. A second signal does not shorten the wait. This matters because a
service manager kills what is left: some as soon as the server itself has ended (systemd with `KillMode=mixed`; a
container whose first process is the server), others after a time of their own (systemd by default,
`TimeoutStopSec`). A worker killed with work under way can reset the card, or leave it unusable until
it is reset by hand.
SIGHUP is what a program gets when its terminal goes, SIGQUIT is Ctrl-\\. A signal of these two that was ignored when the
server started stays ignored, so `nohup gaudium ...` goes on without its terminal.

Requests for a reply that wait for the card when the stop comes get the same 503 as new ones; embedding
requests that wait still get their turn. Replies that run have
15 s to finish (a third of `--stop-limit` where that is less); then they end at their next step, also
while they still read their prompt, as if they had been cancelled. The client sees `"finish_reason":
"cancelled"` with the text so far (Responses API: status `cancelled`; `/completion`: `"stop_type": "none"`).
The Messages API has no word for a cut reply. One that the stop cut says `"stop_reason": "max_tokens"`, so that
the client knows that it is not finished. One that was cancelled by its id says `end_turn`, so that an agent
stops there; where it holds tool calls it says `max_tokens`, because the last call may be half. On every route
`gaudium.cut` tells them apart (section 7.2). The log names the replies that the stop cut. A batch request that was cut runs again at the
next start.

Where the worker is still there at the end, the exit code is 0 whatever happened before, so that a service
manager that restarts a failed server starts no second one beside it. Code 0 is therefore no proof that the card is free: look for
"may still hold the card" or "still holds the card" in the log.

Whatever starts the server, its own stop limit must be at least 30 s longer than `--stop-limit`. The
packaged unit sets `TimeoutStopSec=360`. Where the limit cannot be raised, lower `--stop-limit` instead;
a worker that needs longer is then killed. If the log says that the worker still holds the card at the
end, look at that process before you start the server again: until it has left, a new one cannot open the
card.

**After a fault signal** (SIGILL, SIGTRAP, SIGABRT, SIGBUS, SIGFPE, SIGSEGV: a processor instruction that is not there,
`abort()`, a panic of Rattle code, a mapped file that became shorter, a division by zero or a wrong address in code below
Rust, a full stack, or the signal from outside) the server has two more exit codes. The thread that caused it stays parked; the
server stops as above, and requests under way are cut. This holds for every build for Linux on x86-64.

| Code | Meaning | May it be started again by itself? |
|---|---|---|
| 70 | the stop went well and the card is closed; this start is counted | yes |
| 71 | the stop did not go well, another thread faulted during it, or starts are not counted, or there were too many | no: look at the log first |

Starts behind a panic are counted together with the card faults, in the directory of `--exit-on-card-fault`: at most 2
within 30 minutes. Without that option nothing counts them, and the code is 71. The packaged unit has
`RestartPreventExitStatus=71`; other service managers need the same rule. In both cases the process ends only once no
worker is left, however long that takes, and it never ends a worker. When it cannot ask a worker to close the card any
more, it ends the connection, and the worker drains and closes the card by itself. Do not kill either of them.

SIGSEGV, SIGBUS and SIGFPE can mean that the memory of the process is damaged. If the process caused one of them itself, a
prompt that was on its way to `--prompt-store` is not kept.

A worker that gets such a signal closes the card and ends with the same two codes; its server goes on. That card stays
closed for the server until the server is started again, also behind code 70. From the signal on `GET /health` answers 503
with the reason `worker_failed` (`card_closed` once a request has met it), and the model is shown as `failed`.

**When a process keeps the card.** A process that cannot close its card does not end, not even at the limit of its stop:
to end it with work under way can reset the card. This happens when the thread that drives the card is itself the parked
one, or waits for it. The log then says every minute `NOT IN ORDER`, why, the number of the process and its card
(`/dev/accel/accel<N>`), and a server's `/health` is 503. What to do:

1. Let nothing else open that card: no second server, no test, no tool that runs work on it.
2. Wait at least as long as `--stop-limit`. A process that only needs longer closes the card and ends by itself.
3. If it is still there, see with the vendor's monitoring tool that the card does no work, ahead of the next step: a service
   manager kills by itself what is left at its own stop limit (`TimeoutStopSec`, 360 s in the packaged unit).
4. Stop the server (SIGTERM, `systemctl stop`), then end the process that the log names with SIGKILL if it is still there.
   The card may reset itself now.
5. Wait until the process is gone and the monitoring tool shows the card as well, without new ECC errors. Only then start the server.

## 3. Chat completions

`POST /v1/chat/completions` takes the usual body (`messages`, `model`, `stream`, `temperature`,
`top_p`, `max_tokens` / `max_completion_tokens`, `stop`, `seed`, `tools`, `tool_choice`,
`parallel_tool_calls`, `reasoning_effort`, `response_format`, `logprobs` / `top_logprobs`, `n`,
`presence_penalty`, `frequency_penalty`, `logit_bias`). Message content may hold text, images
(`image_url` with a data URL) and videos for a model with a vision tower, and `file` parts (a text file
or a PDF, inline, as a Files API `file_id`, or by URL through the MCP proxy's outbound rules). A PDF is
reduced to its text layer (`server/documents.rs`). On a model that takes images, a page without
text (a scanned page) is read as the images it draws: a JPEG as it is stored, other bitmaps
(Flate, LZW or unfiltered samples in grey, RGB, CMYK, ICC-based or indexed colour) converted to
RGB, reduced by a whole factor when larger than the media limits allow. The images follow the
document, and its text says which image shows which page. Pages are not rendered: vector
drawings and text drawn as outlines are not seen, and JPEG 2000, CCITT fax and JBIG2 images are
not decoded (the page's note names the filter). A page with text stays text.

The markers a chat template writes to open and end a turn, a channel or a call (`<|im_start|>`,
`<|turn>`, `<|message_user|>`), the end tokens, and those for an image, a video or a clip
(`<|image|>`, `<|image_pad|>`) are plain text when they come inside a message, a tool result or a
tool definition: such text can neither end its turn nor open another, and only an attachment of the
request takes a place in the prompt. The assistant's own text keeps the markers of its reasoning and
its calls (`<think>`, `<tool_call>`, `<|channel>`), as clients send them back and templates read them.
In the raw prompts of the completion endpoints the turns are the client's to write; only the
attachments' markers are text there.

The reply grammar of `response_format` (`json_object`, `json_schema`) and of strict tools' arguments
bounds the whitespace between two JSON tokens, so a model cannot pad the reply until its token limit.
A run is empty, one space or tab, or one newline (`\n` or `\r\n`) followed by at most 4 bytes of
indentation (spaces or tabs) per object or array open around it, plus 4. Compact JSON and 2-space,
4-space and tab pretty printing fit. Outside the JSON value (before or after it, around a tool call)
a run may also hold one blank line. Whitespace inside strings is not limited. Speculative requests
are masked with the same grammar, so the bound holds for drafts too.

On Qwen4-MoE, a request with penalties, `logit_bias`, structured output, strict tools
or `logprobs` runs at K = 0. Other lanes can keep using their drafter. Each request
has its own generated-token counts and grammar. A masked request scores the adjusted
logits, including the first token. Asking only for log probabilities preserves the
sampler's chosen token. If a mask leaves no valid continuation, the request ends
with an error and its lane is released. The batched K = 0 recipe reserves one BF16
vocabulary row per slot and copies only requested rows back to the host.

On Gemma 4 and Inkling 2, a request with `logprobs` runs K = 0 steps and the host reads
each token's logits row after its launch. Served one request at a time, it runs the plain
loop: no drafter and no enqueue-ahead. In lanes, its slot runs the batched K = 0 step, which
keeps one logits row per slot; the other lanes keep their drafter. Inkling 2's row is
soft-capped on the host as its sampler caps it.

**Prompts beside decoding lanes.** With `--parallel`, a request joins a free lane without
running its prompt. The lanes then share the card turn by turn: one prefill slice of one lane,
or one step of every decoding lane. After a slice the decoding lanes are owed a share of its
time (at most 4 s) before the next slice. A slice is one prompt tile, so a decoding lane keeps
producing tokens while a long prompt is read in. On Qwen3 / Qwen3.5 / Qwen3.8 a lane that has the
card to itself runs its full tiles two in flight, one pair per slice, as a single request does;
beside another lane it runs one tile per slice. Both give the same tokens. A request with images
or audio holds the card alone until its prompt is in; on Direct Qwen3.8 and Muse Glimmer one with
images does not: each image is encoded between two steps of the other lanes, or on the host beside them.

**Audio.** Check `modalities.audio` in `/props` before sending a clip. The
[Gemma 4 audio guide](gemma4-audio.md) covers WAV input on E2B, E4B and
12B with the image path loaded. The Web UI sends 16 kHz mono 16-bit WAV. Set
`--audio-max-tokens 0` to turn off audio input. An unsupported audio request
receives HTTP 400.

**Compressed media.** Prompt counting and admission inspect image and
video sizes without opening a compute device. CPU images, animations and
frame lists can be prepared while waiting for the card. A model that
takes video also takes MP4 and WebM files. Who decodes them depends on
`--vdec`, and the log names it for every file:

| Video | `cpu` (default) | `auto`, `gaudi2` |
|---|---|---|
| H.264 with CABAC coding (most files) | processor | processor |
| H.264 with a missing picture (damaged, or left out on purpose) | processor | processor |
| H.264 with a unit whose first bit says that it is damaged | processor | processor |
| H.264 with CAVLC coding | processor | card |
| HEVC (Main, Main 10) | HTTP 400; with `--vdec-cpu-hevc` the processor | card |
| VP9 (profiles 0 and 2) | HTTP 400 | card |

The processor also takes what the card would get when no loaded model
lends its decoder cores, as long as it is H.264. HEVC on the processor is
off by default. With `--vdec-cpu-hevc` the processor treats HEVC like
H.264, and with `auto` it also gets the HEVC videos that the card does not
take: those with a side of up to 32 pixels, with stored (PCM) blocks,
with unequal bit depths or with a unit whose first bit says that it is
damaged. Without the option there is no processor to turn to, and the
request ends with an error when the decoding comes to such a unit. One in
a part of the file that is not decoded, such as the tail behind the last
frame that is asked for, goes unnoticed. All formats need
progressive pictures in 4:2:0 with 8 or 10 bits a sample, up to 4096
pixels a side. On the card each side must be larger than 75 pixels in
VP9 and 32 in HEVC; H.264 with a side of 16 pixels goes to the processor.
AV1, VP8, interlaced video, 4:2:2, 4:4:4 and 12-bit samples are not
decoded.

**Switch on `--vdec auto`, `--vdec gaudi2` or `--vdec-cpu-hevc` only on a
server that takes files from people you trust.** With the default settings
no video goes to the card and no HEVC is decoded. Before a core gets a
picture, the server checks its headers and that the pictures it refers to
are there, but not the data behind them: a file with wrong bits inside a
picture still reaches the card. A few hundred damaged copies of each format
ran there without a fault, which does not prove that every file does.

A damaged video can make a decoder core report a memory error, and the
driver then resets the card. This was measured with H.264 in CABAC
coding, so the card never gets it. On the processor a file is decoded in
processes of its own. They have no access to files, devices, the network
or the server's memory, run at low priority, and are ended when they take
too much time or memory. A crash there costs only the request. One video
at a time is decoded this way, by up to 4 processes that together use at
most 3 GiB (one process may use more if the pictures need it).

A video that a phone recorded on its side is turned upright, as the MP4
file asks (turns by 90 degrees and mirrored pictures; WebM has none).

A file that cannot be decoded gets HTTP 400 with the reason, and so does
one whose samples add up to more bytes than the file, or whose pictures
are larger than its header says. Decoding stops when the client hangs up,
or with HTTP 400 after 120 seconds. Each frame is resized as soon as it
is decoded, so host memory does not grow with the length of the video.
The web chat sends a video as single pictures, which the browser decodes.
With `--vdec auto`, JPEG stays on the CPU. `--vdec gaudi2` also permits
hardware decode of eligible baseline JPEGs.

Gemma 4 takes video on Direct-SCAL. As its own processor does, 32 frames
are kept, the first of each of 32 equal parts of the clip, each resized
to at most 70 tokens and written with its time (`mm:ss`). A clip with
fewer frames shows each of them once. The sound of a video is not read;
E2B, E4B and 12B take it as an audio clip beside the video. The model
card gives 60 seconds as the longest clip, at one frame a second.

A model on Direct-SCAL runs in a worker that has the card open. The
server uses the decoder cores of that open card with its own driver, so
no decoder library is needed. If the model is loaded, a request's media is
decoded as soon as the request arrives, while the model writes other
replies; one request decodes at a time. The decoder keeps up to 2 GiB of pinned
host memory for the next video until the model closes. Otherwise the request decodes in
its turn, after the model is loaded. The server checks that the decoded inputs still have the admitted
prompt IDs and tower dimensions. With `--parallel`, a request that decodes
in its turn returns the turn before joining the model's lanes.

Defaults come from the model's `generation_config.json`. With no `seed` a sampled request takes one from
the clock; the reply's `gaudium.sampling.seed` names it, so a run can be repeated. A request that names
no token limit may generate to the end of the served context. The tokens that file lists under
`suppress_tokens` are never emitted by a Direct engine, whatever the request's `logit_bias` says:
Gemma 4 masks them on the card, the others ban them in the request's pick, with the same tokens at
K = 0 and with a drafter.

A sampler field no engine can sample with is a 400 that names the field and its range, for every model,
before the request takes a lane: `temperature` is 0 (greedy) or above, `top_p` and `min_p` are from 0 to 1.
`null`, and a negative `top_k` or `seed`, count as left out: the model's own `top_k`, a random `seed`.
`top_k` 0 keeps every token.

Extensions:

| Field | Meaning |
|---|---|
| `top_k`, `min_p`, `repetition_penalty` | sampler settings beside `top_p` |
| `reasoning_format` | `"none"` leaves the reasoning in `content`; otherwise it goes to `reasoning_content` |
| `thinking_budget_tokens` | cap on the reasoning span; when it is reached the end of thinking is forced and the answer follows (also with `reasoning_format: "none"`, where the reasoning and the marker stay in the content). Sampling penalties count the kept reasoning and the marker in the answer as well; a `logit_bias` that bans a token of the marker, structured output and `n > 1` are refused with a budget (400) |
| `chat_template_kwargs` | extra variables for the chat template (e.g. `{"enable_thinking": false}`) |
| `gaudium_date` | the day, `"YYYY-MM-DD"`, that a chat template is told where it writes the date into the prompt (Muse Glimmer's does). Without it the template is told the current day in UTC, anew for each request, so a chat that goes on past midnight UTC is read again from its first tokens. A client that sends the same day for a whole chat keeps the reuse of its prompt; the Web UI does that with the browser's local day and takes a new one after 12 hours without a message. Anything that is no day is a 400. A template without a date takes nothing from it |
| `gaudium_dfusion` | Set to `false` to skip both learning and the trained head for this request. An existing base drafter can still run. |
| `gaudium_dfusion_category` | A configured [DFusion](dfusion.md) label, such as `code.rust`. Does not grant permission to use the prompt. |
| `continue_final_message`, `add_generation_prompt` | continue the last assistant message instead of opening a new turn |
| `cache_prompt` | `false`: do not reuse the previous request's prompt rows (prefix reuse is on by default), and do not keep this prompt in host memory (`--cache-ram`) or on disk (`--prompt-store`). Once its prompt is read, no later request goes on from its rows on the card |
| `timings_per_token` | streamed chunks carry `timings` (default: on when streaming) |
| `return_progress` | a streamed request gets `prompt_progress` chunks during a long prefill |
| `gaudium_method` | the speculative method label the request expects (section 7.4); a 400 when the loaded engine runs another one for this request. `"0"` runs the request without speculation (the plain K = 0 decode) on a model with a drafter, where `selectable` lists it. `"default"` or empty: whatever it runs |
| `gaudium_draft_tokens` | how many draft tokens a step of this request may use (section 7.4): `"auto"` (the engine chooses), `"off"` or `0` (none), a number such as `3` (that many in every step with room for them) or `"max:3"` (the engine chooses, never above 3). Absent or null: the server's `--draft-tokens`, else `"auto"`. The reply is the same at every number. A number outside the drafter's range is a 400 that names the range |
| `coupled`, `draft_trunc` | sampled speculative decoding: drafts follow the verify's noise (default `true`); drafts truncated to the sampler's support (default `true`) |
| `gaudium_return_tokens` | the reply's `gaudium.tokens` lists the generated token ids (exactness checks between runs) |
| `ignore_eos` | [continue past end tokens](reference.md#continuing-past-end-tokens) when true. Defaults to false. Null means unset. Incompatible with structured output and enabled tools. |
| `gaudium_loop_guard` | the repetition guard of this request (section 7.9): `false` turns it off, `true` turns it on, `{"repeats": R, "tokens": T}` sets its thresholds |
| `gaudium_ghost` | streamed chunks carry the drafts of each speculative step (`ghost-drafts.md`) |
| `gaudium_insight` | streamed chunks carry the NIC-core readouts of this request only, or the reason a step gives none (`unavailable`; `context-radar.md`, `mind-reader.md`, `steering.md`) |
| `gaudium_steer` | `{"enabled"?, "mode"?, "alpha"?}`: the steering control of this request's lane only (`--steer`, `steering.md`); a 400 on a server or model without steering, or for a dose outside the patch's range |
| `gaudium_a2ui` | the client's A2UI renderer (`--a2ui`): the model may answer with an interactive interface. The protocol's renderer capabilities, `{"1.0":{"supportedCatalogIds":[...]}}`, or `true` for the basic catalog |
| `gaudium_hidden_tools` | tools the template renders but the reply does not report as calls (used by the Messages translation) |

The answer: `choices[].message` with `content`, `reasoning_content` (when the model reasoned) and
`tool_calls`; `finish_reason` `stop`, `length` or `tool_calls`; `usage`; and two additions, `timings` and
`gaudium` (section 7).

## 4. Streaming

With `"stream": true` the reply is server-sent events: `data: {chunk}` lines, ended by `data: [DONE]`.

- **One chunk per decode launch.** The text a launch committed goes out as one chunk when the launch is
  complete, so a speculative step that accepted five tokens is one chunk. Each chunk's `timings` are
  cumulative (`predicted_n`, `launches`, `draft_n`, `draft_n_accepted`, section 7.1), which is how a client
  draws tokens per step. This holds in every serving mode: a request served alone takes the launches from
  the engine's own launch feed, a request in a lane (`--parallel`) from its lane's per-launch reports (each
  lane's share of a batched step). An engine without a launch feed sends one chunk per token, with no
  `launches`: a client then has no per-step record and must not draw one.
- `delta.reasoning_content` carries the reasoning, `delta.content` the answer, `delta.tool_calls` the calls
  (each call's arguments arrive in pieces, as usual).
- With `return_progress`, chunks with `prompt_progress: {"total", "cache", "processed", "time_ms"}` come at
  most every 100 ms during the prefill.
- The last chunk carries `finish_reason`, `usage`, `timings` and `gaudium`; then `[DONE]`.
- A comment line `: keep-alive` keeps a quiet stream open. A client that goes away cancels the request at
  the next write or keep-alive: the engine stops at its next launch.
- A reply that is not streamed, and an embedding request, stop within about half a second of their client
  going away. A client that closed only its sending side still gets its answer: since the two look alike, the
  server sends it one `100 Continue` first (HTTP/1.1 only), which HTTP clients skip. An HTTP/1.0 client that
  closed its side is answered as if it were there.
- An error after the stream began comes as a chunk `{"error": {"message", "type": "server_error"}}` before `[DONE]`.

## 5. The Messages API

`POST /v1/messages` is a translation onto the chat path: the request is rewritten into a chat body, so
the template, tokenizer, tools, reasoning and sampling are the same. Supported: `system` (string or
blocks), text and image blocks, document blocks (PDF or text: base64, a URL fetched through the MCP
proxy, or a Files API `file_id`),
`tools` and `tool_choice` (`auto`, `any`, `tool`, `none`), `tool_use` / `tool_result` turns,
`thinking: {"type": "enabled", "budget_tokens"}` (at least 1024 and below `max_tokens`, as the API
requires) with `thinking` blocks returned and accepted back in the history, `stop_sequences`,
`temperature`, `top_p`, `top_k`, `metadata`, and the MCP connector (`mcp_servers`, with `--mcp-proxy`:
the server runs those tools itself over several rounds, `mcp-proxy-https.md`). The streamed form sends
the API's events (`message_start`, `content_block_start` / `_delta` / `_stop`, `message_delta`,
`message_stop`; `ping` keeps a quiet stream open; an error after the start is an `error` event), and the accumulated stream equals the non-streamed message. `count_tokens` renders
the request exactly as it would run.

The Anthropic Python SDK and Claude Code are clients of this endpoint.

## 6. The Responses API

`POST /v1/responses` is a translation onto the chat path too: input items become chat messages,
`instructions` the system turn, function tools and `tool_choice`, `max_output_tokens`,
`reasoning.effort`, `text.format` (as `response_format`). Output items are `reasoning`, `message`
(`output_text`) and `function_call`, streamed as the API's semantic events. Responses are kept in a
bounded in-memory store (`--response-store`, `--response-store-mb`) so `previous_response_id`,
`GET /v1/responses/{id}`, `input_items`, `cancel` and `DELETE` work. Fields whose dropping would change the
reply silently (`background`, `conversation`, built-in tools, log probabilities) are refused with a 400.
`POST /v1/responses/input_tokens` answers `{"object":"response.input_tokens","input_tokens":N}` for the
same body: the prompt is prepared exactly as `POST /v1/responses` prepares it (instructions, tools, files,
images, `previous_response_id`), nothing is generated and no response is stored.

## 7. What a reply reports

### 7.1 `timings`

Cumulative, in every streamed chunk and the final body:

| Field | Meaning |
|---|---|
| `cache_n` | prompt tokens taken over from the previous request (prefix reuse), not prefilled |
| `prompt_n` | prompt tokens this request prefilled (`cache_n + prompt_n` = the prompt) |
| `prompt_ms`, `prompt_per_second` | the engine's prefill time (its own clock, to the first token) |
| `predicted_n`, `predicted_ms`, `predicted_per_second` | tokens generated so far (the first included), first token to the newest launch |
| `launches`, `draft_n`, `draft_n_accepted` | decode launches, drafted and accepted tokens (absent for an engine without a launch feed) |
| `shortlist_rows`, `full_rows` | The Direct engines, final timings only: rows whose token came from the best scores the card lists (Qwen4 on one lane: the top 64 of a row; all others: the best six of each 128th of the row), and rows the host read in full because the card makes no list, or the request or the row is outside what the list decides exactly (absent when neither happened) |

### 7.2 `gaudium`

The final chunk or body's `gaudium` object: `method` (the label the request ran, 7.4), `engine_method`
(the engine's own name for it), `queued_ms` (received → the engine took it), `reset_ms`, `prefill_ms`,
`ttft_ms` (the engine took it → first token), `decode_loop_ms`, `steps`, `ms_per_step`, `tok_per_step`,
`decode_tok_s`, `aseq` (one base-32 digit per decode launch: the tokens that launch committed minus one,
at most `v` for 32; the first token is the prefill's and has no digit, so the digits plus one each add up to
`predicted_n - 1` when no launch committed more than 32; absent without a launch feed; in a lane, `steps`
counts the same launches as the digits; a reply that ended inside a launch, at a stop string, a tool call
or the repetition guard, counts its launches and their tokens up to its last kept token, so `usage`,
`predicted_n` and the digits do not depend on the method, the lane count or whether the engine ran past
the end),
`tool_calls`, `ignored` (section 1) and `sampling` (`greedy`, `temperature`, `top_k`, `top_p`, `min_p`,
`seed`; `seed` is `null` for a greedy request). Further sections appear when they apply: 7.5 to 7.9.

A request that waits 500 ms or more before the engine takes it leaves a line in the server's log with the
time of each stage: template, tokenizing, fields, queue turn, model load, parameters, card lock or lane, engine.
For a model with several lanes, "card lock or lane" also holds the wait for the turn and the model load.

`cut` appears where the reply is not whole: `"stop"` if a stop of the server ended it, `"cancel"` if it was
cancelled by its id. With several choices at least one is not whole, and each one's `finish_reason` says which.

When a thinking budget forces a close, the stream carries the launch and draft totals over
to the answer. The reply token count includes the forced marker and the first token of the
resumed run. Neither is a decode launch, so the final object omits `aseq` for a forced cut.

### 7.3 Greedy and sampled requests

A request is greedy when its temperature is 0. (A sampled one cut down to the best token, such as
`top_k` 1, gives the same reply up to the first exact tie of two tokens.) Every default method is token-identical to
the engine's own non-speculative run (K = 0) with the same seed: greedy streams equal the greedy K = 0
stream, sampled ones the sampled K = 0 stream of that seed. A penalised request (presence / frequency /
repetition penalty or a logit bias) or a constrained one (structured output, strict tools) has its
tokens picked on the host. On the Qwen3 / Qwen3.5 / Qwen3.8 engine with a DSpine or DFlash2 chain
drafter (no draft tree, MTP, layer-skip or MME verify rows), it keeps the drafter, served alone or in
lanes: the verify runs one step at a time, the host reads each row the step emits, picks its token
with the same per-position pick as K = 0 (penalties, `logit_bias` and the grammar's mask, then greedy
or the position's sample), stops the step at the first draft that differs from its pick, and resumes
the next step from its own token. The stream equals the request's K = 0 stream. `gaudium_method: "0"`
still runs it at K = 0. Qwen4 Direct with DFlash2 (one lane in process, or one or more lanes of a worker whose parent
picks) keeps its drafter the same way: the request's picker picks each verified row in order and the
block stops at the first draft that differs.

The Direct engines pick such a token from a list of the row's best scores that the card makes, when
the list proves the whole row's pick, and read the row in full otherwise (`shortlist_rows`,
`full_rows`). The list also says how large a score it leaves out can be. Penalties and biases are
applied to the listed tokens, and to that bound for a token they raise. A greedy pick is proven when
the best admitted token beats the bound, a draw when the bound ends below everything the sampler
weighs. A grammar is asked about the best tokens one by one; its mask over the whole vocabulary is
built only where that does not decide. Requests for log probabilities read every row, and so do
several Qwen4 lanes and Inkling 2 where the command pages have no room left for the program that
makes the lists (Qwen4 says so when it loads). Several lanes of these two also read the one row
behind a prompt in full.

Direct Gemma 4 and Direct Muse Glimmer keep their drafters too, on one lane or several: they read the verify
rows in order, hand each to the request's own picker (the server's, across a worker process's
socket) and stop the block at the first draft that differs. A request on one Direct lane that asks
for log probabilities is read the same way and keeps the drafter; each emitted row is scored once.
Every other engine decodes such requests at K = 0. A pick that fails (a grammar with no way on, a
non-finite row) ends only that request.
Muse Glimmer batched lanes pick on
the server per lane. Teacher forcing (`force_tokens`) with penalties, a grammar or sampled log
probabilities is refused there (400). Strict tools are held to their schemas in the form each model
writes its calls: parameter blocks, JSON objects, Gemma 4's bare keys and tagged strings, Inkling 2's
typed blocks and Muse Glimmer's ATEM tags. Two limits of the form are a 400 that says so: a string
argument with a constraint besides `enum` or `const` (`pattern`, `minLength`) where the form writes
strings raw (all but the JSON forms), and `response_format` beside tools on Muse Glimmer and Inkling 2,
whose calls start with a message header.

In Qwen3 / Qwen3.5 / Qwen3.8 lanes, the card picks greedily for such a request (sampling and log-probabilities come from the
host's picks), so it needs neither the on-card sampler nor a logprob readout. Its lane shares the
batched speculative step with the other lanes. While it is in the group, the group stops queueing a
step ahead of the one in flight: the next step waits until this one is collected and the
constrained lane's rows are read back and picked. The other lanes therefore pay that readback (one
vocabulary row per row picked, up to the first refused draft) and lose the overlap of the host's
launch work with the card's step. Once the request ends, queueing ahead resumes.

### 7.4 Method labels

The label of a request's decoding method, from the model's drafter (`--draft-model`, `--spec`) and
whether the request samples:

| Label | Method |
|---|---|
| `0` | no drafter (K = 0), a greedy-only drafter on a sampled request, or a request that asked for no speculation |
| `ds<K>p`, `ds-ap` | DSpine block drafts of width K, or adaptive widths |
| `df<K>p`, `df-ap` | DFlash2 block drafts |
| `dfusion:<K>` | A promoted DFusion seed using its fixed verifier width |
| `<K>`, `adaptive` | the model's own MTP head, chain of K drafts or adaptive K |
| `T<tree>` | MTP draft tree (`--tree`) |
| `<kind>:<K,...>` | another drafter kind with its widths |

Qwen4 DFlash2 uses `df-ap` for adaptive greedy decoding. The
[Direct DFlash2 worker](g2cfirm.md) also verifies ordinary sampled requests.
A sampled request on the greedy-only path uses `0`. Constraints and penalties
and log probabilities keep the Direct DFlash2 label (section 7.3); forced
tokens on the Direct DFlash2 worker select `0`.

Under `--serve`, `--draft-k` sets the widths of DSpine drafters. Omit it
when serving only MTP, DFlash2 or assistant models. Server startup rejects
a width list if no served model uses DSpine or a DFusion seed. It decides which steps a load prepares.
How many drafts a request uses of them is `--draft-tokens` below.
On a mixed server the other drafters keep their engine defaults. To compare
explicit MTP widths on a model that supports them, use
`--generate --spec mtp --draft-k` with `--compare-k0`.

**The number of draft tokens** is the user's choice with every drafter: DSpine, DFlash2, MTP and the
assistant checkpoints.

| Where | How |
|---|---|
| Start | `--draft-tokens <n>` for every model with a drafter, `--draft-tokens <id>=<n>` for one (repeatable). A number that a served drafter cannot do ends the start with the allowed range |
| Request | `gaudium_draft_tokens` on every endpoint that writes text |
| Web page | **Default draft tokens** beside **Parallel slots** on **Engine & Model** (the model's `--draft-tokens` default), and "drafts" beside the message box and in Settings, Replies (`ui.md` 3.2) for one request |

`<n>` is `auto`, `off`, a number, or `max:` and a number. `auto` is the default: the engine picks the
number of each step from how many drafts were right and how long the steps took. A plain number is used
in every step, and `max:3` lets the engine pick up to 3. A step has fewer drafts than named only where
no more fit: at the end of the reply or of the context, or where the drafter has none to offer.

The range is 1 to the most drafts that the loaded drafter verifies in one step. The server reports it as
`draft_tokens` in the `hello` event, in `engine_info`, in each model of `/gaudium/engine` and in the
`meta` of each entry of `/v1/models`:
`{"min":1,"max":15,"default":"auto","drafter":"dspine","widths":[7,15],"sampled":true}`. `widths` are the
steps the load prepared. Another number runs in the next wider one, with only that many drafts counted, so
no number needs a new program. (NemoChonk shortens the drafter's chain instead.) Where a prompt lookup beside
the drafter may draft further than the drafter itself (NemoChonk with `GAUDIUM_DIRECT_PROMPT_LOOKUP` and
`GAUDIUM_NEMO_LOOKUP_MAX`), `max` is the longer of the two and `lookup` names the lookup's: a number above
`widths` then counts for the lookup, and the drafter gives all it has. Without a drafter `max` is 0 and `reason`
says why. `sampled: false` marks a drafter that works at temperature 0 only.

The reply is the same tokens at every number, greedy or with a seed. Several requests at once may each
name their own. Their steps are shared, so a wide number of one request can slow the others, and a step
of several requests may run without drafts where that is measured to be faster.
A plain number is refused (400) when the request cannot use the drafter at all, with the reason. A number together
with `gaudium_method: "0"` is refused too. The reply's `gaudium.draft_tokens` says what it was made with.

The `hello` event names the labels the resident model runs (`methods.greedy`, `methods.sampled`,
`methods.loaded`) and those that only run greedy (`methods.greedy_only`); each model entry's `meta`
names its greedy and sampled labels. A request may ask for one with
`gaudium_method`; the Web UI's method picker uses this (`ui.md` 3.2).

`methods.selectable` (in the `hello` event; `selectable` in `engine_info` and in each model of
`/gaudium/engine`) is a JSON array of every method id a request may name, each id whole (an id
may hold commas): the greedy label first, the sampled label when it differs, and `0` when the
model has a drafter that its engine can leave out of one request. A request with
`gaudium_method: "0"` then decodes without speculation, the K = 0 stream every speculative run
is exact to, and its readout and stats report the method `0`. `gaudium_draft_tokens: "off"` does the
same. Every engine can do this, alone or in lanes, where each lane chooses for itself.

For models with [DFusion](dfusion.md), `GET /gaudium/dfusion` reports the current learning
state. `POST /gaudium/dfusion` accepts owner controls. Both follow the usual API key rules.
Changing state requires a configured key or a loopback connection. Browser controls must
use the same origin. See [DFusion controls](dfusion.md#control-a-running-server) for examples.

Both `gaudium_dfusion` and `gaudium_dfusion_category` apply to chat,
Messages, Responses, text completions and native `/completion` requests.
Omit the category when setting `gaudium_dfusion` to `false`. Request
settings only apply to that request.

On Direct, a seed starts at K=0 until it passes validation. The base
drafter can run immediately when one is supplied. A batch session with
`teacher_only: true` trains a seed at K=0. Resume the same checkpoint
with `--parallel 1` to validate, promote and serve the learned head.
Use the [HTTP check](dfusion.md#check-a-running-server) to compare the
selected model's replies with target-only generation.

### 7.5 `spec`, `thinking`, `prefix`

- `spec` (a request that drafted): `drafted`, `accepted`, `rate`, `steps`, `tok_per_step`.
- `thinking` (a request with a thinking budget): `cap`, `reasoning_tokens`, `forced_close`.
- `prefix` (prefix reuse on): `hit`, `reused_tokens`, `common_tokens` (prompt rows equal to the rows the
  engine held), `tier` (`device`, `host` or `prefilled`), `host` (what the host-RAM tier, `--cache-ram`,
  copied) and `park` (what prefix parking copied, `prefix-park.md`).

### 7.6 `vision`

A request with images or videos: their counts, the host's decode and resize time, the vision encoder's
time and the image tokens.

### 7.7 Several choices and token ids

- `n > 1` (bounded by `--max-choices`): `n`, `generations` and per choice its `seed` (choice `i` equals the
  request sent alone with that seed and `n = 1`), `completion_tokens`, `finish_reason`, `prompt_ms`,
  `reused_tokens`, `decode_tok_s`, and its drafts.
- `gaudium_return_tokens`: `tokens`, the generated ids (per choice as well).

### 7.8 The model description

The engine describes its model once it is loaded (`model_desc`, in the `hello` event and in
`GET /gaudium/engine`'s `info`): `name`, `arch`, `kind` (`dense` or `moe`), layers and attention,
`n_ctx`, the precision of each part (`weights`, `kv`, the drafter's), the drafters, and for a
mixture-of-experts model `moe` (`experts`, `top_k`, `expert_width`, `form`, and the expert `placement`:
`mode` `card` or `hybrid`, the gigabytes on the card and in host memory, `packed_layers` (layers that
keep their experts as FP8 codes), and for a hybrid load `layers` (`[layer, slots]`) and the slot
`cache`). The Web UI's readout shows a panel only for what the description or
the request's sections carry.

### 7.9 The repetition guard (`--loop-guard`)

A model can fall into a loop: it writes the same lines again and again until the token limit or the
context ends it. The server watches every reply for this and cuts it. The guard is on by default.

- **What is cut.** A reply whose newest tokens repeat, token for token, a passage of up to 2048 tokens:
  once the passage has been repeated `repeats` whole times and the repeats cover at least `tokens`
  tokens (defaults: 4 and 2048). With the defaults, a 40-token passage is cut after about 51 repeats
  (2048 tokens), a 1000-token passage after 4 repeats (4000 tokens). The reasoning counts like the
  answer. The reply keeps everything up to the token that reached the threshold.
- **What is not.** A reply that repeats something a few times (a table rule, similar lines of code, a
  passage quoted once) is far below the thresholds and is the reply the engine wrote: the guard only
  reads the tokens. Passages that differ in one token (a counter, a line number) are not a repeat.
- **How it ends.** As a reply that ran out of tokens: `finish_reason` `length` (Messages API:
  `stop_reason` `max_tokens`; Responses API: `incomplete`, reason `max_output_tokens`), with what was
  written so far. As with any reply that ran out of tokens, one that already holds tool calls reports
  them (`finish_reason` `tool_calls`); the server's own tool loop does not run the calls of a cut
  reply. The details say that the guard ended it: `gaudium.loop_guard` =
  `{"cut": true, "period": P, "repeated_tokens": N, "at_token": T}` (the passage's length in tokens,
  how many tokens repeated it, and the reply token it was cut at; per choice as well). The object is
  absent from a reply that was not cut. The server's log has one line per cut, and the Web UI says
  under the reply that the guard stopped it.
- **The same for every method.** The guard reads the reply's tokens in order, so the cut does not
  depend on the speculative method, on `K`, on the lane or on how many tokens a launch commits: a
  launch that commits tokens past the cut has them dropped, and `usage.completion_tokens` and
  `gaudium.tokens` are the same as without speculation. The tokens a launch still delivers after the
  reply ended at a stop string or at a tool call, or after the client cancelled, are not read: they
  never cut a reply, and a cancelled reply ends as `cancelled`.
- **Settings.** `--loop-guard <repeats>,<tokens>` sets the server's thresholds, `--loop-guard off`
  watches no reply. A request sets its own with `gaudium_loop_guard`: `false` (off: for work that asks
  for the same text many times), `true`, or `{"repeats": R, "tokens": T}` (each optional; 1 to 1024 and
  1 to 1048576). `GET /props` reports the server's setting as `loop_guard` (`enabled`, `repeats`,
  `tokens`, `max_period`).

The rules are verified (`gaudium/decisions/src/loop_guard.rs`: when a run of repeats counts and trips, and
that a cut is final; `gen_end_guarded` in `gaudium/decisions/src/tool_calls.rs`: how a cut reply ends; `cb_loop_need` in
`gaudium/decisions/src/circuit_breaker.rs`: the threshold of each period).

**In place of `--circuit-breaker`**, which is retired: `--loop-guard 8,128` ends a loop at the breaker's thresholds.
The logits of every request are checked for NaN and infinity without an option, and a request with such a value ends
with an error. Three things have no successor: the nudges (a higher temperature before a loop was ended), the file
with a line per trip, and a loop that ends as an error. The guard is part of the server. A reply of `--generate` that
repeats itself ends at `--max-new`.

## 8. Models and the engine

- `GET /slots` reports weight precision in `precision`. Generation models with full attention
  also report the trunk cache format in `kv_cache` (`bf16`, `fp8`, `k8v4`, or `bf16-fp8` for BF16
  keys and FP8 values). Check `loaded`
  to distinguish the resident engine from a planned configuration. For `k8v4` the model
  description shows `FP8 K / INT4 V` in `precision.kv`, and `BF16 keys, FP8 values` for `bf16-fp8`.
- `GET /v1/models` lists every served model in both list shapes at once (`object: "list"` with
  `data[]`, and `has_more` / `first_id` / `last_id` of the Messages shape; `limit`, `after_id`,
  `before_id` page it). Each entry carries `id`, `object`, `type`, `created`, `created_at`,
  `display_name`, `owned_by`, `context_length`, `architecture.input_modalities` (the inputs it takes),
  and `meta` (`n_ctx_train`, `speculative`, `precision`, the greedy and sampled method labels, `family`,
  `layers`, `hidden`, `drafter`, and for a generation model `context_budget`, see 8.3); with several
  models served also `status.value` and `resident`.
- `GET /props` adds what a client needs to build requests for one model: `default_generation_settings`
  (`n_ctx`, the sampling defaults), `chat_template` and `chat_template_caps` (system role, tools,
  `supports_thinking_off`: whether `enable_thinking: false` is taken; `false`: it is refused,
  parallel calls, reasoning and its effort levels), `modalities` and the image / video limits a request
  must fit, `bos_token` / `eos_token`, `total_slots` (lanes), `model_desc`, `prefix_cache`, `cache_ram`
  (null for a model whose engine keeps nothing in the host-RAM tier), `max_choices` (the highest `n` of a chat
  completion, `--max-choices`), and which optional features the
  server offers (`a2ui`, `xray`, the NIC-core `insight`, ghost drafts, `cors_proxy_enabled`). After the
  model's first load, `options_off` lists each load option asked for (and `--observatory`) that its engine does not honour
  (`{"flag", "why"}`): a server of several models serves that model without it, and a process that
  serves one model refuses the option at the start instead.
- `POST /models/load` loads the named model on the card and answers when it is ready (503 when the load
  fails); `POST /models/unload` parks the engine (409 while a request runs).
- `GET /gaudium/engine`: `available`, `mock` (true for a stand-in engine that never opens the card), `state`
  (`ready`, `parked`, `loading`, `stopping`, `failed`, ...), `detail`, `state_for_s`, `holder` (who holds
  the card), `waiting_jobs`, `idle_s`, the idle yield / release / park times, and `info` (the resident
  model's run facts, `context_budget` and `model_desc`), `load` (below), and `switching_to`: the model a switch is for, from the moment the
  old model starts releasing the card until the new one is ready (null otherwise). The `hello` names
  the model the card holds until the switch releases it, then the new one. A server started with `--card-queue` (8.1) adds the states
  `queued` (waiting for the card) and `stuck`, and the object `card_queue`.
- `POST /gaudium/engine` with `{"action": ..., "model"?}`: `start` (also `unpark`, `load`) loads the
  model in the background; `park` (also `stop`) frees the card but keeps the server's own state;
  `release` gives the card up entirely; `hold` keeps the engine resident through idle time; `unhold`
  ends that. The answer is `{"ok": true, "message", "status"}` or a 409. A `model` the server does not have
  is a 400 and loads nothing. `client` (up to 64 letters, digits and `-`) names the page that asks.
- `load` in the engine record is the load that runs, else the last one (null before the first): `model`,
  `active`, `for_s` (seconds since its start, or since its end once `active` is false), `error`, `by`
  (`screen`: the model screen of a page, `client` gives its name back; `program`: an engine action without
  `client`, or `/models/load`; `request`: a chat or another request that needed the model; `start`: the
  server's own start). The server log has the same in a line `loading model '...', asked by ...`.
- `{"action": "setup"}` is the model screen's catalog. It is read from files and the configuration and, like the
  other reads (`management`, `heads`, `context_limits`, `load_options`), never loads, stops or changes a model. Each
  profile has `context` (what the entry is set to), `contextMax` (the largest total that can be asked for)
  and `modelMax` (the checkpoint's own limit for one conversation, null when it states none).
  `context_limits` also has `images`: the largest context up to which the model keeps its images, null
  where the largest one keeps them, and `images_reason`. The answer to `set_context` has a `notice` when
  the new size serves the model without the images it has now.
- `{"action": "load_options", "id", "formats"?, "context"?}` describes what a Direct model can be loaded in, for the
  choice given (default: what the entry loads now). `parts` lists the weights, the cache's keys and values, the
  drafter, the drafter's format and the output layer; every format that some engine of Gaudium runs is always
  among the `options`, and `note` says what the chosen weights cover. An option's `state` is `ok` (with `formats`, the whole choice it leads to, `entry`, the served
  model that choice belongs to, and `also`, the other parts it changes), `later` (this family does not run it yet:
  `why` and the `issue`) or `never` (it does not apply to this model, its file is not on this machine, or it does not fit:
  `why`, with the numbers). An `ok` option has passed the checks of a server start. One with a `why` fits only
  with a smaller context. `plan` has the `bytes` of card memory, or why the choice is `refused`; `limit` is what a
  load may use. `untested` says that no card run of this combination is on record for the model's family. The table behind it is
  `gaudium/src/engine/load_formats.rs`, and a host test holds it to those checks.
- `{"action": "set_formats", "id", "formats", "context"?}` checks the choice, saves it in the model registry and
  restarts the server with it, as `set_context` does (`set_context` and `select_head` take `formats` too, so all of it is
  one restart). The choice replaces `--precision`, `--kv-cache`, `--draft-model` and `--draft-fp8` of that model before
  anything is planned from them, so admission, the memory plan, the worker, `/props` and the names of kept
  prompts follow it. A choice equal to the start's own options is not kept. A kept choice that can no longer be
  loaded (a file is gone) is not swapped silently: the model starts with the options of the command line and its profile in
  `setup` has the reason in `formatsLost`. A later change of only the context drops such a choice, because the
  new context was not checked with it; the screen says so before the restart. Both actions need the rights of `set_context`.
- `{"action": "undo", "id", "change"}` puts back, in one restart, everything the last change of the registry replaced: context, slots,
  images, formats and draft. Send the same model `id` and the `change` ID returned by the server for that edit.
  Only the server assigns IDs. It ignores a `change` sent with a new edit. Undo works once, even after an identical
  save, and only until the next edit of any model. If a load fails, the page asks for undo only when it received
  the ID. If the restart lost that reply, the page asks you to check the current settings.
- Slots, default draft tokens, images, kept prompt positions and Qwen4's lookup table go beside the context: `set_context`,
  `set_formats` and `select_head` take `slots` (any number that fits, the parallel slots that share the context), `drafts`
  (`"auto"`, `"off"`, a number or `"max:<n>"`, replacing `--draft-tokens` for that model), `images` (`on`: on the card, `host`:
  on the server's processor, `off`), `kept` (`"auto"`, `"off"` or a whole number of kept prompt positions on the card, replacing
  `--prefix-cache` for that model) and `ple` (`"auto"`, `"ram"`, `"nvme"` or `"hbm"` for `--ple-tier` on a model that has a Qwen4
  per-layer lookup table). With any of them `context` must be there too, because they travel in one room record. Left out keeps
  what was chosen before, `null` goes back to `--parallel`, `--draft-tokens`, `--model-vision`, `--prefix-cache` and `--ple-tier`
  / `--model-ple-tier` of the start. They never change a format: a choice that does not fit or that the planned drafter cannot do
  is refused with the reason, and images or an explicit kept-position count asked for on the screen are never left out silently.
  `context_limits` and `load_options` take all five and answer for them. `load_options` adds `slots` (`value`: chosen, or null;
  `start`; `most` that the context can be split into; `fits`, the largest number that passes the checks; `reason` for the next
  one), `draftTokens` (null for embeddings, else `value`, `start`, `max`, `drafter`, `widths`, `sampled`, `lookup`, `reason` and
  `refused`), `vision` (null for a model without images, else `value`, `start` and the `options`, each with the reason it is
  `refused` for, or null), `kept` (`value`, `start`, `default`, `most`, `fits`, `auto`), `ple` (null for a model without the
  lookup table, else `value`, `start`, `bytes` and `options`, where `"hbm"` is refused on Direct with its reason) and `cacheRam`
  (read-only `budget`, `used`, `entries` and `named` for the server-wide `--cache-ram` store). A profile of `setup` has the
  choices as `slotsSet`, `imagesSet`, `keptStart`, `keptSet`, `pleSet`, `draftsStart` and `draftsSet`.
- Each profile of `setup` also carries `tapWhy` (why each unavailable NIC feature is off, or null) and the per-model live
  views (`views`, `viewsOn`, `viewsStart`, `viewWhy`: 1 for Brain Scan X-Ray `--xray`, 2 for Ghost drafts `--ghost-drafts`
  and 4 for Interactive interfaces `--a2ui`). `load`, `set_formats`, `set_context`, `select_head`, `register` and `undo`
  accept optional `live_views` (`0..=7`, masked to what the model supports) alongside `disabled_taps`.
- The restart of `set_formats`, `set_context`, `select_head` or `register` loads the model of the change by itself, once,
  also when the page that asked is gone. `disabled_taps`, `live_views` and `client` mean what they mean for `load`.
- With a model registry, every other start loads the model that a person loaded last with the button of the page, with
  its features. Until there is one, or when it is not served or does not load any more, that is the first `--model`.
  Only a load that succeeded counts, and only one that a browser sent from the server's own page: requests, chats and
  programs that use this interface change nothing. A browser marks its requests only over HTTPS or on `localhost`, so a
  page opened over plain HTTP remembers nothing. The registry keeps it in the file `last`. With `--lazy` a start loads
  nothing by itself.

### 8.1 Sharing the card with other jobs (`--card-queue`)

With `--card-queue <tool>` the server is an ordinary member of the site's card queue
(`card-sharing.md`, the protocol): it opens the card only after the queue granted it, and gives it back
by the idle rules (`--idle-yield`, `--card-fair-wait`, `--card-fair-pause`, `--card-fair-max-wait`,
`--idle-release`). Without
the flag nothing changes (`--idle-park`).

A request that finds the card with another job queues for it in the user lane: next after the running
job, which is never interrupted. While it waits:

- `GET /gaudium/engine` and the `engine` events say `state: "queued"` and, in `card_queue`, `member`
  (`off`, `queued`, `opening`, `held`, `yielding`, `stuck`), `position`, `eta_s` with `eta_basis`
  (`history`: every part comes from past jobs and a measured start; `lease`: at least one part is a
  lease or an assumed start, so an upper figure), `waiters`, `oldest_wait_s`, `holder` (owner, note,
  how long, lease left) and `limits`. `eta_s` is null while the card is stuck;
- a streamed reply (`"stream": true`) gets SSE comment lines such as
  `: waiting for the card, position 2, about 340 s; dev/sweep has it`, which clients ignore;
- a client that closes its connection (its sending side included) stops waiting, and when no request waits the server leaves the
  queue;
- a refusal (the card is stuck, the queue tool failed) is a 503 (or an error event) with the reason.

`park` gives the card back and keeps the server out of the queue until `start`; `release` only gives it
back; `hold` beats every idle rule. An eager start (no `--lazy`) queues for the card once at start-up.
A server that stops answering the queue (a crash, SIGKILL) loses its place: the kernel stops its
waiter, and the queue reaps its lock once the device is free.

#### A machine without a card queue

A load is refused unless something hands it the card. On a machine where nothing does that, say so with
`--own-card-lock` in front of the command:

```bash
gaudium --own-card-lock --serve --model <model_dir> --kernels <kernel_dir> --h6 auto
```

The program then takes a lock of its own on the machine's one card and keeps it until it ends, also while the model
is parked. The system gives the lock back however the program ends, and a second program with the option is refused.
First it asks the driver whether another program has the card open: then it refuses to start. A card that was just
given back is waited for, up to 60 seconds. It also compares the driver library with the builds it knows and refuses
another one with its SHA-256; on a machine whose installed `habanalabs-thunk` package compiled its own
`libhl-thunk.so`, verify the file and accept its digest with `--accept-thunk-sha256 <sha256>` or
`GAUDIUM_ACCEPT_THUNK_SHA256=<sha256>` ([what a machine needs](upgrading.md#what-a-machine-needs)).

The option holds one card. With several cards in the machine, name the one to use in `GAUDIUM_CARD_CONTROL`. A model
on several cards is refused (`--cards`, `GAUDIUM_CARDS`, `IG_PCI`). It is refused as well on a machine with a card queue:
with `--card-queue`, where `/etc/gaudium-live` is installed, or where `GAUDI_CARD_OWNER`, `GAUDI_CARDLOCK_DIR`,
`GAUDI_LIVE_DIR`, `GAUDIUM_LIVE_ROOT` or `GAUDIUM_QUEUE_CONFIG` is set.

A container that has the same card may not see the lock of the host. There the question to the driver is the only guard,
so do not start two programs at the same moment.

### 8.2 Card power, temperature and utilization (`--card-telemetry`)

With `--card-telemetry` a thread samples the card every 2 s, apart from requests and the card's
command path, and the readout and the card dialog show the readings. It is off by default.

| Source | Readings |
|---|---|
| `hlml`, or `hlml:LIBRARY` | the vendor management library, loaded when the server starts sampling (no link-time dependency); `--card-telemetry-device N` picks its device index (default 0). Power, the on-chip temperature and utilization. |
| `mW:PATH`, `uW:PATH` | a power sensor file in milliwatts or microwatts (the `--dfusion` power cap reads the same format). Power only. |

The `telemetry` object (in `GET /gaudium/engine` and the `telemetry` event) holds `source`, `power_w`,
`temp_c`, `util_pct`, `age_s` (seconds since the reading) and `error`. A reading the source does not
give is `null`.

- `util_pct` is the library's own figure. It is derived from power, not from engine activity, and can
  exceed 100%. It is not the MME and TPC busy time that the `live` profile reports.
- The library reads the card through its management interface, and so it does not open the compute
  device or join the card queue. Its device index counts the cards that the library sees, which can
  differ from the order of the compute devices.
- A source that cannot be read leaves serving alone. `error` gives the reason and the readout shows it.
  A library that fails to load or open is tried again after 30 s.

### 8.3 Context and parallel slots

`--max-ctx` (or a model's own `--model-ctx <id>=N`) is the **total** context of a model, shared by its
`--parallel` slots. Each slot gets an even share in whole chunks of 4,096 tokens: `--max-ctx 1048576
--parallel 4` serves four slots of 262,144 tokens, and one request may use up to one slot's share. One
slot keeps the whole budget. The slots are the lanes the model is really served with: a model that
falls back to one lane (its engine or drafter has no batched steps; the start log says why) keeps the
whole budget, and a Direct alias serves the lanes asked or refuses to start. The server splits the budget once, before memory planning, and plans,
admits and reports with the per-slot figure; the slots together never exceed the total. A split that
leaves part of the budget unused (whole chunks per slot) is logged at start with the nearest totals that
split exactly. A total below one chunk per slot is refused at start with the smallest total that works.
An embedding model's context is split the same way: a slot's share is the longest input it takes.

The API reports the split: `context_length` in `GET /v1/models` and `n_ctx` elsewhere are one slot's
share, and `meta.context_budget` (also in `info` of `GET /gaudium/engine`) is
`{"total", "slots", "per_slot"}`. The Web UI's model registration form takes the total and the number
of slots, and shows the per-slot figure as either is edited, before anything loads.

**Migrating a deployment that gave the context per lane.** Until this change each lane received the
whole `--max-ctx` / `--model-ctx`, so `--max-ctx 262144 --parallel 2` planned two lanes of 262,144
tokens. The same flags now plan two lanes of 131,072. To keep the old per-lane context, multiply the
configured value by the lane count (`--max-ctx 524288 --parallel 2`); the memory plan is then the same
as before. A server with one lane, and a model registered from the Web UI before this change (saved with
one slot), is unaffected.

## 9. The live protocol

`GET /gaudium/events` is a server-sent event stream of JSON objects, each with a `type`. On connect it
sends `hello`, then `engine`, then the last `live` record if a request ran; after that every event as it
happens, and after 10 s of silence a named `ping` event (`event: ping`, `data: {}`): a reader that only
handles unnamed events never sees it, and a client that listens for it can tell a quiet stream from a dead one.

| `type` | When | Content |
|---|---|---|
| `hello` | connect, and every engine state change | the resident model, `n_ctx`, `vision`, `speculative`, `logprobs`, `precision`, `methods` (7.4), `engine_info`, `model_desc` (7.8), `build`, `state`, `ui` (`page`: the identity of the chat page's files, null without a Web UI), and `api` (the paths of `events`, `live`, `engine`, `count_tokens`, protocol `version` 1) |
| `engine` | connect, and every state change | the same object as `GET /gaudium/engine` |
| `request` | a request is queued, starts its prefill, ends or is cancelled | `job`, `phase` (`queued`, `prefill`, then at the end its finish reason: `stop`, `length`, `tool_calls`, `cancelled`, or `error`), `method`, `greedy`, `prompt_tokens`, `images`, `max_new`, `queued_ms`; at the end also `timings` and `details` (the reply's `gaudium` object) |
| `live` | about every 400 ms while a request runs | `job`, `source`, `record`: `phase`, `method`, the request's rolling numbers (`gen_tokens`, `launches`, `decode_tok_s`, `ttft_ms`, `tok_per_launch`, `ms_per_launch`, `accept_rate`), `hbm` (GB per category: weights, KV, state, scratch, other) and the engine's level-0 `profile` (time split of a step and HBM traffic: `profiling.md`) |
| `telemetry` | every 2 s, with `--card-telemetry` | the card readings (8.2); the `engine` object carries the latest as `telemetry` |

`GET /gaudium/live` answers the latest snapshot (the last `hello`, `engine`, `request` and `live`) in one
object, for a client that polls instead. `GET /models/sse` sends the model list (as `GET /v1/models`) on
connect and again whenever it changes.

For concurrent requests the live rates cover the reporting lane's completed
decode launches over the last five seconds, including a launch that spans
the boundary. The first token comes from prefill. A forced thinking-budget
cut and a second prefill interrupt that window, so its rates are then null.
The final event carries the engine's actual method and whole-request
`decode_tok_s_run` when decode was timed. The card profile can include
work for other lanes in the same launch.

The Web UI is the main reader of this protocol: its readout (the live strip, the card state, the model
panel, the X-ray view) is drawn from these events (`ui.md`).

## 10. Plain completions and tokenizer routes

- `POST /completion` (and `/completions`, `/v1/completions`): `prompt` (text or token ids), the sampling
  fields of section 3, `n_predict` / `max_tokens`, `stream`. The text is generated as is (no template,
  no reasoning split), behind the begin token of a model that has one (Gemma 4, Muse Glimmer);
  `add_special_tokens: false` leaves that token out, and token ids run as given. `/completion` answers `{"content", "stop_type", "stopping_word",
  "tokens_predicted", "tokens_evaluated", "tokens_cached", "usage", "timings", "gaudium"}` (its stream has
  no `[DONE]` marker); `/completions` and `/v1/completions` answer in the OpenAI text-completion shape
  (`choices[].text`).
- `POST /tokenize`: `parse_special` (default `true`) matches the template's added tokens in the text.
- `POST /apply-template`: the prompt text a chat body renders to. `gaudium --apply-template <dir> <file>`
  does the same on the command line, and `gaudium --tokenize <dir> <text>` encodes without a server.

## 11. Embeddings

`POST /v1/embeddings` (and `/embeddings`) turns inputs into vectors. It needs an embedding checkpoint, or
`--embeddings` for a model that is not marked as one.

- `input`: a text, token ids, or a list of them. Each entry gives one vector, in order. An input may be as
  long as the model's context; a longer one is refused with status 400.
- `pooling` (`last`, `mean` or `cls`; default: the checkpoint's own), `normalize` (default `true`, length 1),
  `dimensions` (the first N numbers, then normalized again) and `encoding_format` (`float` or `base64`).
- A Direct model with a vision tower also takes objects in `input`: `text`, `image` and `video` (a data URL,
  `{"url": ...}` or a list of either) and `instruction`, which replaces the checkpoint's own instruction.
  An object may leave out any of the first three. `messages` in place of `input` embeds one chat
  conversation. An image that cannot be read refuses the request; it is not left out.

```json
{"model": "my-embedder", "input": [
  "a red bicycle against a wall",
  {"image": "data:image/png;base64,...", "text": "photo from the shop"}
]}
```

Short texts of one or several requests are read together. A text past 512 tokens, or one with images, is
read alone. A text has the same vector, bit for bit, whichever texts it is read with, in whatever order. For
that a text takes the next power of two of rows in the shared tile, or beyond 128 tokens a multiple of 128, so
texts just past 32, 64 or 128 tokens fill a tile less well.
[`tools/quality/check_embeddings.py`](../tools/quality/check_embeddings.py) checks a running server:

```bash
python3 tools/quality/check_embeddings.py --url http://127.0.0.1:8080 --model my-embedder
```

Clients that send one text after the other share tiles too: behind an answer the card waits up to 3 ms for the
clients just answered. A client alone never waits. At most `--parallel` requests share a read: with one slot
every request is read by itself, and its texts still share tiles. The slots cost no card memory of their own;
the context of one slot does. [Measured with 1 and 16 slots](measurements/qwen3-embedding-slots/README.md).

To compare two loads, keep the record of the first and check the second against it:

```bash
python3 tools/quality/check_embeddings.py --url $URL --slots 1 --clients 16 --out one.json
python3 tools/quality/check_embeddings.py --url $URL --slots 16 --clients 16 --same-as one.json --rate
```
