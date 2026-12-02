# Context radar (`--context-radar`)

A minimap of the context that lights up where the model's queries land. While a reply is generated, one
of the card's idle NIC cores (`docs/nic-cores.md`) keeps a summary of every chunk of the context and, for
each decode step, scores the step's queries against all of them. The Web UI draws the scores as a grid of
cells, one per chunk, and shows a chunk's text when its cell is clicked.

Opt-in and off by default. Without the flag nothing changes: no extra buffer, the same tokens, the same speed.

```
gaudium --no-comm-layer --nic-firmware eng_gaudium_nic.bin --context-radar --serve ...
gaudium --no-comm-layer --nic-firmware eng_gaudium_nic.bin --context-radar --generate ...   # prints a summary per request
```

| Option | Meaning |
|---|---|
| `--context-radar` | turn the radar on (needs `--nic-firmware`); taken before the mode |
| `--context-radar-layer <l>` | the full-attention layer the radar reads (default: the one nearest four fifths of the depth) |

## What the scores are, and what they are not

For one full-attention layer the core keeps, per chunk of the context, the **sum of the chunk's keys** (per
kv head), and for a decode step it takes the **sum of the step's queries** (every query head, every token the
step accepted). A chunk's score is the dot product of the two. A dot product of sums is the sum of the dot
products, so the score is exactly the sum of the layer's pre-softmax attention scores over the chunk's
positions, the step's tokens and all heads, in the core's fixed-point rounding (the keys in the cache and the
queries the step computes are the ones the attention itself multiplies; nothing is recomputed).

It is a **similarity of the queries to a chunk as a whole**. It is not the attention the model pays: the
softmax weighs single positions and one strong position in a chunk can carry the attention, while the sum
treats every position alike. Three things are bright in almost every step and say little: the start of the
context, the most recent text, and the passage the reply is currently reading. Only the last is what a reader
looks for; the first two are how every query looks at a context.

The server turns a step's scores into one byte of heat per chunk: how far the chunk stands above the middle of
all chunks' scores in that step, in robust units (median and median absolute deviation), full heat at eight of
them. The minimap keeps a fading trail of earlier steps.

### How well it points (measured)

Five documents of 96 short unrelated sections (about 6,700 tokens) with a question one section answers; the
reply quotes that section. From the captured queries and keys of all 16 attention layers of the 27B
(`tools/nic_insight/radar_check.py`), per layer, over the 13 decode steps of the five replies, with 32
positions per chunk (about 208 chunks):

| layer | attention on the passage | passage's rank by attention (median) | by radar score (median) | radar: among the 3 hottest | rank correlation radar ~ attention |
|---|---|---|---|---|---|
| 3 | 2.1 % | 7 | 59 | 0 % | 0.88 |
| 19 | 3.4 % | 4 | 13 | 8 % | 0.85 |
| 35 | 15.6 % | 2 | 2 | 69 % | 0.87 |
| 47 | 19.1 % | 2 | 2 | 54 % | 0.87 |
| **51** | **35.0 %** | **1** | **2** | **77 %** | 0.85 |
| 55 | 27.5 % | 1 | 3 | 77 % | 0.81 |
| 59 | 20.4 % | 1 | 4 | 38 % | 0.81 |
| 63 | 8.8 % | 3 | 7 | 31 % | 0.85 |

"Attention on the passage" is the share of the layer's real attention that goes to the passage's chunks: the
softmax of every query head over all the positions a token sees, as the engine computes it. The early layers hardly look at the passage and the radar cannot show what the layer does
not do; from layer 35 on the passage is among the radar's hottest chunks in most steps, and what outranks it
is the first chunk and the question itself. With those two left out, the passage is the hottest chunk at
layer 51 in 9 of the 13 steps; the other four are the steps that finish the sentence after the quote. With
256 positions per chunk (the size at a 256K context) the passage is among the 3 hottest in 69 % of the steps
at layer 51 and 77 % at layer 55. Hence the default layer: the attention layer nearest four fifths of the depth.

The feature itself on the card, with the same five documents (layer 51, 32 positions per chunk, replies of
about 20 tokens in two or three steps): at the first decode step the passage's chunk was the hottest in two
replies and the third hottest in one; in the other two the passage lay behind the 127 chunks summarised by
then (see "What it costs"), and in one of those it had its summary two steps later and was the hottest. On
the served configuration (256K context, 256 positions per chunk, a second turn that asks for one section to be
quoted) the section's chunk was the second hottest after the first chunk of the context in the first steps,
the hottest in one step, and fell behind the first chunks of the context as the quote went on.

## How it works

- **No compiled graph changes.** The keys are read from the layer's key cache, and the queries from the
  attention layer's query block (`L<l>_qb`), a tensor every decode step already writes into its own buffer.
  The engine gives that tensor three more buffers and has the steps write the four in turn, so a step's
  queries stay readable while the next steps run (the fast decode loops launch a step two ahead of the one
  they collect). Recipes and their cache entries are those of an engine without the flag.
- **Every buffer a core reads in one go lies in one address window.** A core reads a summary buffer and a
  step's query block through one window setting, and its firmware refuses a range that crosses a window's
  end (256 MiB apart). The allocator decides where a buffer lands, so the plan gives each of these buffers
  twice its bytes and the engine places the buffer in that room once it knows the address: at the start, or
  in the second half when the start would cross a window's end. The placed range is checked at load, and a
  buffer that cannot be placed (one longer than half a window) fails the load with a message. At a 256K
  context the query blocks are 12.6 MiB (verify steps) and 0.8 MiB (single-row steps): four buffers of twice
  that each, about 107 MiB in all, of which 13 MiB were there without the radar.
- **Summaries.** The context is cut into chunks of 32 to 1024 positions: the smallest size that covers the
  served context with at most 1024 chunks (32 up to a 32K context, 256 at 256K). Whenever the prefill has
  synchronised with the card (after its tiles in flight, and after each single tile), and after each decode
  step, the core sums the keys of every chunk that is complete by then. A summary is one signed
  byte per key element with one exponent per kv head; the summary buffer (about 1 MiB at 256K) is in the
  memory plan. Summaries are kept from one request to the next for the chunks whose tokens are unchanged and
  lie before the first image; every request, also one that asks for no readout, tells the core where the new
  prompt departs from the old, and the core reads nothing of the key cache until the request has written it.
- **Scores.** After a step is collected the engine sends the core the step's accepted rows; the core sums
  their queries and writes one score per chunk. The engine never waits: the report is a channel send, and a
  score set is dropped and counted when the launch that writes the step's buffer again had been made before
  the core finished reading it: the engine numbers every launch before it submits it, and a launch cannot run
  before it is made. (What the engine has collected would prove nothing: a step queued behind another starts
  when that one ends on the card.)
- **K/V element types.** BF16 keys and queries, and FP8 (`--kv-cache fp8`): the engine hands the core the value
  of each FP8 code. Another type is refused at load.
- **Where it runs.** The Qwen3 engine, one lane, the non-speculative loops of a greedy request and the DSpine
  verify loop (greedy and sampled). A model that cannot take it (another engine, more than one lane, another
  drafter, a layer, head shape, K/V type or context the firmware does not take) is never served with it
  silently missing (`nc_feature_use` in `verified/nic_core.bend`):
  - on a server of several models it loads with the radar off, and `/props` for that model says why
    (below); the Web UI shows the reason in place of the panel;
  - a process that serves that model alone (`--generate`, or a server of one model) refuses the load with
    the message;
  - cores that do not answer fail the load either way.

  A sampled request without a drafter runs on steps that are not reported: it gets no scores.

## On the wire

Nothing changes for a client that does not ask, also on a server with the radar on.

- `/props` carries `"insight": {"request_field": "gaudium_insight", "decided": true, "radar": {"enabled": true}}`,
  per model (`/props?model=<id>`, or the resident model). For a model loaded with the radar off,
  `"radar": {"enabled": false, "unavailable": "<why>"}`. `decided` is false until the model has been loaded
  in this process: its load decides.
- A streamed chat request with `"gaudium_insight": true` gets, on the chunk that follows a step's scores, one
  more top-level member beside `timings`:

  ```json
  "gaudium_insight": {"job": 41,
                      "radar": {"step": 12, "from": 96, "to": 104, "chunk_tokens": 32, "n": 208,
                                "heat": "<base64, one byte per chunk>", "top": [[154, 255], [208, 201]], "core_us": 2890}}
  ```

  `job`: the server's number of the request; `from`/`to`: the reply tokens the step accepted; `n`: chunks
  with a summary; `top`: the hottest chunks.
- `GET /gaudium/insight/passage?from=<position>&to=<position>&job=<job>` returns the text of those context
  positions (at most 4096) for a click on the minimap. The server holds the context of the last request that
  asked for readouts; with `job` it answers 409 once another request has asked since, instead of that
  request's text. The Web UI always sends it: a minimap of an older reply, or of another chat, says that its
  text can no longer be looked up.

The Web UI asks for the readouts when `/props` offers them (Settings: "Enable model insights") and shows the panel
beside the chat in a full-height, scrollable sidebar. Use **Hide model insights** at the top of the sidebar to tuck it away. **Show model insights** stays on the right edge on desktop
and below the chat on narrow screens. Long passages and probe text scroll with the sidebar.
On narrow screens the sidebar starts closed and opens below the toolbar.

## What it costs

One NIC core (ARC 45). Measured on the card (`gaudium --nic-selftest`, 27B shapes): a summary of 256
positions takes 7.3 ms with BF16 keys and 4.0 ms with FP8 keys; the scores of 1024 chunks take 12 to 15 ms per
step, of 208 chunks about 3 ms. A decode step at 256K takes about 53 ms, so one core keeps up with one score
set per step. More cores are not needed for the scores: the work per step is bounded by the chunk count, which
the chunk size keeps at 1024.

**A new long prompt is summarised after it is prefilled, and that takes a while.** The prefill runs most of
its tiles in flight and tells the host only at the end that their keys are written, so the core starts on a
new prompt when the prefill is nearly done: about 1.3 ms per 32 positions (0.3 s for a prompt of 6,700 tokens,
about 7 s for a whole 256K context with BF16 keys). Until then a step is scored against the chunks summarised
so far, and the minimap shows only those (measured: 127 of 208 chunks at the first step after a 6,700-token
prompt, 157 two steps later). A short reply to a new long document can end before its passage has a summary.
The summaries are kept for the next request of the chat, so the second turn on the same document sees all
of it from its first step.

Tokens and speed with the radar on (27B, FP8 weights, DSpine, 4096 context, two prompts, greedy; decode
tok/s, prefill tok/s):

| Run | Decode 1 | Decode 2 | Prefill | Tokens |
|---|---|---|---|---|
| `main` | 387.65 | 151.32 | 1587.9 / 1244.9 | reference |
| `main` again | 387.66 | 151.36 | 1586.1 / 1246.6 | identical |
| `--nic-firmware --context-radar` | 387.64 | 151.27 | 1587.4 / 1245.5 | identical |
| the same again | 387.62 | 151.28 | 1587.2 / 1245.2 | identical |
| with `--compare-k0` | | | | identical to the engine's K=0, 200 tokens x 2 |
| FP8 K/V (`--kv-cache fp8`), radar and mind reader, `--compare-k0` | 389.11 | 151.70 | 1637.8 / 1278.7 | identical to the engine's K=0 |

A long prompt (five documents of about 6,700 tokens, 8192 context, radar and mind reader on, the core
summarising beside the prefill): prefill 6,946 to 6,964 tok/s against 6,944 to 6,965 for `main`, the same
tokens.

Every step was scored (26 and 70 score sets for 26 and 70 steps, none dropped), 1.8 ms and 0.7 ms on the core
per set.

## What is verified

`verified/radar.bend`: which chunk size is taken (`rd_chunk_ok`: it divides the cache chunk, one summary holds
its positions, the context needs no more summaries than the core keeps), how many chunks cover a run of
positions and how many are whole inside it (`rd_chunks_for`, `rd_ready`), where a chunk's rows lie in the key
cache (`rd_per`, `rd_kv_chunk`, `rd_row0`, with `kv_batch_off` and `kv_range_inside`), and which summaries are
kept for the next request (`rd_keep`). With `verified/nic_core.bend`: the cutting at address-window ends, the
summary rows, the query rows, where a buffer is placed in the room planned for it so that it lies in one
window (`nc_window_room`, `nc_window_place`: never outside the room; `nc_in_window`, checked at load), which
of a tapped tensor's buffers a launch writes (`nc_tap_slot`,
`nc_turn_next`: no two of the launches that can be in flight together share one), and whether a buffer is
still its launch's when a core has read it (`nc_fresh`, by launch numbers).

The sums, the products, the heat and the minimap are a readout: they decide nothing, and are tested in Rust,
in the firmware's scenario files and on the card (`--nic-selftest`).

## Tools

- `gaudium --tap-capture <dir> --tap-capture-tensors L<l>_qb,...` writes the queries of every decode step and
  the layers' keys to `<dir>/taps.bin` (the host reads them back; no firmware needed). A server that loads its
  engine again writes `taps-2.bin` and so on, and leaves the earlier files alone.
- `tools/nic_insight/radar_check.py` computes the table above from such a capture (of the BF16 K/V cache: with
  FP8 K/V the attention needs the layers' score multipliers, which a capture does not hold, and the tool says so);
  `tools/nic_insight/make_prompts.py` writes the documents and questions.

## Measuring adaptive DSpine widths

Pass `--draft-radar-width shadow` with `--nic-firmware` and `--context-radar` before
`--serve` or `--generate`. Use single-lane Qwen with a DSpine drafter configured for both
7 and 15 drafts. The default is `off`. Shadow mode records observations while the existing
adaptive policy chooses the width. A client can leave model insights hidden and still
contribute observations.

The experiment asks whether a change in the target's strongest matches to passages beyond
the drafter's sliding window predicts the value of verifying drafts 8 through 15. The relevant
frame is the newest one available **when the host chooses the width**. A later frame can
describe an earlier step and still arrive too late for that decision. Look for the
`[gaudium] draft-radar-width ` records in the engine's standard error. They contain numeric
summaries of decode steps. Prompt text and generated token IDs are unnecessary for this experiment.

To evaluate the signal, run a mix of copy, edit, code and prose requests longer than the
drafter's window, including second turns on the same documents. Include short requests as
a control. Record width, accepted drafts and elapsed step time. Among wide steps with an
observable tail, compare the number of accepted drafts beyond seven with the prediction
from recent acceptance and the drafter's gate or lookup report. Track how often a usable
frame arrived in time and how often it changed the prediction on held-out documents.
A narrow step leaves the tail unobserved. Benchmark runs that pin each width help avoid
learning only from the steps the existing policy already considered worth widening.

Group records by `pid` and `run` within a capture. `step` is the launch whose width was
chosen. `frame_step` and `previous_frame_step` identify earlier collected steps whose
frames were already available. `frame_rows` matters because the score sums queries over
the accepted rows. A successful long step and a one-row miss contribute different amounts
of evidence. `status` describes frame availability and coverage. For a usable pair,
`shift` records whether the strongest eligible outside-window chunk entered the top three
among shared chunks (omitting the first context chunk and ranking ties conservatively).
A null `shift` means there was insufficient evidence to compare. `tail_8_15` records the
number of accepted drafts past seven on an uncapped 15-wide verification that emitted its whole result. Null means the
full-width outcome was unobserved. The accompanying `draft-radar-width-summary` record
reports records dropped by its bounded queue. A failed request can end without this summary.
Keep stderr draining during a study: output is asynchronous during decode and the writer
finishes after device drain.

`fits_15` reports the context and row-area limits at enqueue, independently of a benchmark's
width pin. `gate_class` describes the available gate report even on pinned runs.
`previous_accepted` is the last collected outcome, which can precede the immediately prior
launch when `pending` is nonzero. `step_ms` is a host completion interval; warm the recipes
before timing. Coverage counts the complete chunks available before the frame's step started.
A busy frame publisher and an empty frame history both yield `no_frame` for that decision.
