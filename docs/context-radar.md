# Context radar (`--context-radar`)

A minimap of the context that lights up where the model's queries land. While a reply is generated, one
of the card's idle NIC cores (`docs/nic-cores.md`) keeps a summary of every chunk of the context and, for
each decode step, scores the step's queries against all of them. The Web UI draws the scores as a grid of
cells, one per chunk, and shows a chunk's text when its cell is clicked.

Opt-in and off by default. Without the flag nothing changes: no extra buffer, the same tokens, the same speed.

On Direct-SCAL the radar is a feature of the engine, not of a model: see
[On Direct-SCAL](#on-direct-scal). For Qwen4 Direct, follow the [NIC
profile and active readout
example](g2cfirm.md#nic-discovery-and-readouts-on-direct-scal). It uses
the Reports token schedule and adds synchronous work. For Wave, use
the process flags below.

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
  they collect). Recipes and their cache entries are those of an engine without the flag, with two
  exceptions, both batched lane steps (`--parallel` above 1) that hold the tapped tensors inside the
  compiled graph:
  - Inkling 2's keeps its query blocks there, so with a NIC-core feature on that step keeps the tapped
    tensors in buffers of their own and was compiled as a recipe of its own on historical Wave builds
    (its name ends in `_NC` and the tapped tensors, e.g. `_NCq35o47`; `--build-cache` is retired on
    Direct, where engines compile no Synapse recipes).
  - Gemma 4's hold their layer rows and query blocks in workspace that the compiler reuses, so with a
    feature on they keep the tapped ones (`L<l>_out`, `s<j>_L<l>_qb`) in device memory of their own, which
    is planned and reported like every other lane buffer. On historical Wave builds those steps were
    separate recipes; Direct engines compile no Synapse recipes and require `--direct-nic` without
    `--build-cache`.

  The tokens stay those of the run without the flag.
- **Every buffer a core reads in one go lies in one address window.** A core reads a summary buffer and a
  step's query block through one window setting, and its firmware refuses a range that crosses a window's
  end (256 MiB apart). The allocator decides where a buffer lands, so the plan gives each of these buffers
  twice its bytes and the engine places the buffer in that room once it knows the address: at the start, or
  in the second half when the start would cross a window's end. The placed range is checked at load, and a
  buffer that cannot be placed (one longer than half a window) fails the load with a message. At a 256K
  context the query blocks are 12.6 MiB (verify steps) and 0.8 MiB (single-row steps): four buffers of twice
  that each, about 107 MiB in all, of which 13 MiB were there without the radar.
- **Summaries.** The context is cut into chunks of 32 to 4096 positions: the smallest size that covers the
  served context of every lane with at most 1024 chunks in all (32 up to a 32K context, 256 at 256K, 1024 at
  1M; two lanes of 1M take 2048, three or four 4096). In a summary of more than 1024 positions the core
  decodes every element one bit coarser per doubling, so that its 32-bit sums cannot overflow. Whenever the
  prefill has synchronised with the card (after its tiles in flight, and after each single tile), and after
  each decode step, the core sums the keys of every chunk that is complete by then. A summary is one signed
  byte per key element with one exponent per kv head; the summary buffer (about 1 MiB at 256K) is in the
  memory plan. Summaries are kept from one request to the next for the chunks whose tokens are unchanged and
  lie before the first image; every request, also one that asks for no readout, tells the core where the new
  prompt departs from the old, and the core reads nothing of the key cache until the request has written it.
- **Scores.** After a step is collected and its tokens are handed over, the engine sends the core the rows of
  the tokens it handed over (none past the request's token limit or its end-of-text token); the core sums
  their queries and writes one score per chunk. The engine never waits: the report is a channel send, and a
  score set is dropped and counted when the launch that writes the step's buffer again had been made before
  the core finished reading it: the engine numbers every launch before it submits it, and a launch cannot run
  before it is made. (What the engine has collected would prove nothing: a step queued behind another starts
  when that one ends on the card.)
- **K/V element types.** BF16 keys and queries; FP8 (`--kv-cache fp8`): the engine hands the core the value
  of each FP8 code; and packed 8-bit rows (`--kv-cache int8`): signed codes and one BF16 step per row. The
  core multiplies each code with its row's step, which it reads from the steps' own buffer, and the engine
  hands it the place of each channel, because a packed row keeps its channels in another order than the
  queries. Another type is refused at load.
- **The firmware image.** Chunks of more than 1024 positions and packed rows need an image built from this
  tree: an image says what it can do in word `caps` of its control block. With an older one those two loads
  go without the radar, or are refused (below), with a message that says which image is missing. Every other
  load works with either.
- **Lanes.** With `--parallel` above 1 the summary table is split evenly between the lanes: lane `j` owns
  chunks `j*per .. (j+1)*per` (`rd_lane_chunk` in `verified/insight_taps.bend`), the chunk size is chosen so
  that one lane's context fits in its share, and a lane's scores are read only from its own chunks. A lane's
  summaries are never mixed with another's, and a readout reaches only the request of the lane whose buffers
  the core read. Every batched step of the lanes reports: the `K = 0` groups (on-card and host-picked
  tokens), the speculative groups of every drafter (a step queued ahead included) and a lane's single-row
  steps near the end of its context. A batched step holds every slot's hidden rows one slot after the other
  (`it_next_row0`, proved equal to the step's packing `ln_pack_end`) and each slot's own query block
  (`s<j>_L<l>_qb`; on Inkling 2 `s<j>_A<a>_qb`); a lane's report names only its slot's rows. Every launch of the lanes takes the next of
  the four buffers in turn (`it_turn_slot`), so no four launches in a row write one, whichever lanes they
  serve.
  The firmware knows nothing of lanes: a score request names how many chunks to score from the table's
  start, so a lane's request scores the lanes before it too and the host keeps its own slice (a first-chunk
  argument for the score request would save that work; not built).
- **Where it runs.** Every engine whose step taps are described for the shared tap layer
  (`src/engine/insight/`): the Qwen3 engine (Qwen3 and Qwen3.5, dense and MoE), the Qwen4-MoE engine, the
  Gemma 4 engine and the Inkling 2 engine (below). No family is pending today (a new one is described or
  listed in `engine::insight::PENDING` with its issue, and
  `tests/tap_contract.rs` fails for a family that is neither described nor listed there). Every decode loop
  of one stream reports: greedy, host-sampled and on-card-sampled single steps, the pipelined greedy loop,
  the chain verify of every drafter (DSpine, oracle, DFlash2, MTP, layer-skip), tree verify, prompt-lookup
  rows and the single-row step near the end of a reply. On Inkling 2: the plain step, the enqueue-ahead
  loop, the MTP chain verify (and the host-oracle drafter's), the single steps a speculative reply falls
  back to near the end of its context, and the batched `K = 0` and MTP steps of the lanes. On Gemma 4: the plain loop (greedy, host-sampled,
  on-card sampled), the enqueue-ahead loop, the chain verify of both drafters (the size's `-assistant`
  drafter and the block drafter) for greedy and sampled requests, and the lanes' batched steps (`K = 0` and
  speculative, a step queued ahead included). A model that cannot take it (a pending engine, a layer, head shape, K/V type or context the
  firmware does not take) is never served with it silently missing (`it_use` in
  `verified/insight_taps.bend`):
  - on a server of several models it loads with the radar off, and `/props` for that model says why
    (below); the Web UI shows the reason in place of the panel;
  - a process that serves that model alone (`--generate`, or a server of one model) refuses the load with
    the message;
  - cores that do not answer fail the load either way.

### On Inkling 2

Inkling 2 has no rotary positions. A score of its attention is the content term (the query, scaled per row
by the model's positive length factor tau, times the key after the short convolution), plus a learned bias
of the relative position for the last 1024 positions (zero further back), and a softmax sink: one common
logit that every row's softmax also weighs. The radar on Inkling 2 reads the query block of a global
(full-context) application, `A<a>_qb` (default: application 35 of Inkling-2-Mini's 48, the global
application nearest four fifths of the depth; `--context-radar-layer` takes the number of another global
one, never a sliding-window one), and that application's key cache. Its score is the sum of the content
terms. It leaves out:

- the relative-position bias, which is the same for every chunk more than 1024 positions back and so does
  not change their order. Within the last 1024 positions it favours what is near; the radar does not see
  that;
- the sink, which is one logit for every chunk of a row and so changes no chunk's rank.

With FP8 K/V the engine's multipliers for an application's queries and keys are powers of two common to
every head, so the radar's value table of the FP8 codes is the same as on Qwen3, and ranks are unchanged.

Measured with `tools/nic_insight/radar_check.py` on Inkling-2-Mini (BF16 K/V, greedy): two of the needle
documents of `make_prompts.py` (6.8K tokens, about 213 chunks of 32 positions, the needle in chunks 16-18 and
108-110), 63 answer tokens each, 126 decode steps. The attention the tool computes is the softmax of the
content terms only (the bias and the sink left out, as above), so it is the radar's own measure of what the
model reads, not the model's exact attention:

| application | needle rank by attention (median) | by radar score (median) | radar top-1 | top-3 | rank corr. |
|---:|---:|---:|---:|---:|---:|
| 5  | 12 | 33 | 0 % | 0 % | 0.65 |
| 11 | 6 | 16 | 4 % | 16 % | 0.71 |
| 17 | 8 | 16 | 1 % | 6 % | 0.70 |
| 23 | 12 | 13 | 4 % | 23 % | 0.60 |
| 29 | 4 | 11 | 2 % | 11 % | 0.66 |
| 35 | 6 | 9 | 6 % | 31 % | 0.57 |
| 41 | 3 | 8 | 13 % | 29 % | 0.64 |
| 47 | 4 | 10 | 8 % | 17 % | 0.54 |

The readout means on Inkling 2 what it means on Qwen3, less sharply: the passage being read ranks near the
top (a random order would put it near rank 107), but it is the hottest chunk in few steps. The default
(application 35; 41 is as near four fifths of the depth and the lower one is taken) is among the best two.
Two prompts are a small sample; the replies spent their first tokens in the model's reasoning.

### On Gemma 4

What the scores are on this architecture, and what the radar reads:

- **Global layers only.** Gemma 4 interleaves sliding-window layers (keys of the last window only, in a
  ring) with global layers that attend over the whole context. Only a global layer's keys cover the context,
  so the radar reads a global layer: by default the one nearest to four fifths of the depth (layer 29 of 35
  on E2B, 35 of 42 on E4B, 35 of 48 on 12B). `--context-radar-layer` takes any global layer; a sliding layer
  is refused.
- **Layers without keys of their own.** The upper layers of E2B and E4B reuse the keys of a lower layer of
  their kind (`num_kv_shared_layers`). At such a layer the radar scores the layer's own queries against its
  source layer's keys, which is what that layer's attention reads (the default layer on E2B and E4B is one
  of them: 29 reads layer 14's keys, 35 reads layer 23's).
- **Normalised queries and keys.** The engine normalises queries and keys per head before attention and
  scales the scores by 1. The radar's scores are dot products of those normalised queries with each chunk's
  summed keys: a long chunk does not score higher for being long, but a chunk whose keys point in many
  directions scores lower than its best rows alone would. As everywhere, the scores rank chunks by
  similarity to the queries; they are not the model's attention weights.
- **Head shapes the firmware takes.** The radar's core takes at most 8 KV heads of at most 1024 / heads
  channels each. E2B, E4B and 12B fit (global heads 512 wide, one or two KV heads). 31B's global layers have
  4 KV heads of 512, more than the core reads in one row: the radar is refused for it (on a server of several
  models it loads with the radar off and `/props` says why). The mind reader and the NIC scan of the
  circuit breaker read the hidden rows and work on every size.
- **Images and audio.** A prompt's image and audio placeholder rows hold the media's keys, not the
  placeholder's, so the summaries a later request keeps stop at the first image or audio clip.

### Qwen4-MoE

- **Its taps are made for the load that asks.** The Qwen4-MoE decode graphs hold a layer's query block
  (`L<l>_qb`) and its output (`L<l>_R_out`) as compiler intermediates. A load with a feature on makes the
  tapped ones persistent (`GraphBuilder::expose`): those recipes are other entries of the recipe cache, their
  nodes unchanged, and the extra buffers are in the memory plan (the `step-taps` part). With every feature
  off nothing is exposed: recipes, cache entries, tokens and speed are those of an engine without the flags
  (on historical Wave builds `--build-cache` compiled the tapped recipes; on Direct no Synapse recipes are
  compiled — pass `--q4-direct-nic` directly).
- **Its default layer** is the attention layer nearest four fifths of the depth, as for every model (layer 31
  of the 35B-A3B); the DeltaNet layers keep no keys, and `--context-radar-layer` refuses one.
- **The scores are of keys the layer may not have read.** Qwen4-MoE attention is sparse: an indexer picks
  the blocks of the context each query reads. The radar's summary of a chunk sums all its keys, so a hot
  chunk is one whose keys are like the step's queries, whether or not the indexer picked its blocks this
  step. Treat it as where the context resembles the reply, not as what the layer attended to. (How the hot
  chunks relate to the blocks the indexer picked is not measured yet.)
- **Every loop reports:** the single stream's `K = 0` loop and its verify loop (DFlash2, DFlash2 with the MTP
  gate, native MTP), and the lanes' batched steps (`K = 0`, speculative, a step queued ahead, a lane's
  single-row steps near its end).

### On Direct-SCAL

- **No radar code per model.** A Direct engine describes its model and says where a step's query block
  and a layer's key cache live ([the tap interface](observatory.md#the-tap-interface)). The shared module
  picks the unit, plans the core's workspace into the load's memory plan, summarises the keys, scores each
  drained step and delivers the frames. Qwen3.8, Qwen3-8B, Qwen4, Muse Glimmer 1.5 and Gemma 4 Direct run on it. The
  process needs a staged NIC profile (`--direct-nic`, or `--q4-direct-nic` for Qwen4, whose profile also
  carries its compute image).
- **Mixed sliding-window and full attention** (Muse Glimmer 1.5: every fourth layer is full attention, the
  others read a ring of the last positions). Only a full-attention layer has keys for the whole context,
  so only those are attention units in the description. The default is the one nearest four fifths of the
  depth (layer 39 of 52), and `--context-radar-layer` refuses a sliding-window layer by name.
- **Layers without rotary positions** need nothing: the scores are products of the query rows and the key
  sums as the layer wrote them.
- **A layer's query block is kept only for a load that asks.** Glimmer's layers share one query scratch.
  A load with the radar on gives the radar's layer a block of its own (and its own attention programs
  over it); every other layer and every load without the flag is unchanged.
- **Qwen3, Qwen3.6 and Qwen3.8 keep every head of a position in one key row.** Each query head there fills
  only the channels of its own key head, so the radar's sum over the heads is one row. The steps of a load with
  the radar on write that row for its layer with one short launch; the attention is unchanged. FP8 rows are the
  mean over the query heads, so that they stay in range; the heat compares chunks and does not depend on it.
- **A prompt's keys are summarised beside its prefill** where the engine reports finished tiles (Glimmer:
  after each 512-row tile, and every model below with several lanes), otherwise at the first decode step.
- **Lanes.** Gemma 4, Inkling 2, Muse Glimmer 1.5, Qwen3.8, Qwen3-8B and Qwen4 run the radar for every lane of `--parallel` too.
  The lanes share the core: each keeps summaries of its own keys and has its share of the core's chunk table. A step copies the
  rows the core reads and goes on, so no lane waits for the core. A readout that comes so late that its copy was
  written over is dropped, and the next one takes its place. The core compares a step before it sums up the
  chunk that step has filled, so with several lanes such a chunk shows one step later than with one.

**Measured on the card** (greedy, one lane, 4,096-token context, 160 new tokens of one prompt of 635 to
743 tokens, medians of repeated requests; decode tok/s, with the time of one target step in brackets):

| Model, loop | Radar off | Radar on | Change |
|---|---|---|---|
| Qwen3.8-27B BF16, DSpine K=15 | 145.50 (28.20 ms) | 141.94 (28.90 ms) | -2.4 % |
| Qwen3.8-27B BF16, K=0 | 42.11 | 41.77 | -0.8 % |
| Qwen4-35B-A3B BF16, DFlash2 | 218.83 (10.02 ms) | 214.53 (10.22 ms) | -2.0 % |
| Qwen4-35B-A3B BF16, K=0 | 147.95 | 145.54 | -1.6 % |
| Muse Glimmer 1.5 30B BF16, DFlash2 block verifier | 275.8 (44.63 ms) | 258.0 (47.70 ms) | -6.5 % |
| Muse Glimmer 1.5 30B BF16, K=0 | 35.99 | 35.91 | -0.2 % |
| Muse Glimmer 1.5 30B FP8 dense weights, DFlash2 block verifier | 344.6 (33.17 ms) | 317.7 (35.97 ms) | -7.8 % |
| Muse Glimmer 1.5 30B FP8 dense weights, K=0 | 58.86 | 58.67 | -0.3 % |

- The replies are the same text with the radar on and off, in every row.
- **Where Glimmer's 3 ms a step go.** Its verifier runs a block of 16 rows per step, so one step hands the radar
  16 query row groups, where a K=0 step hands it one. Scoring and delivery run beside the next step and
  cost it nothing; copying the 16 groups out of the step's plane and staging them for the core is still
  done between two steps. That copy is the whole loss and is the next thing to move off the step.
- **Frames.** One frame per target step. A streamed chunk carries the newest radar frame, so when two
  frames are ready for one chunk the client sees the later one (12 of the 13 block steps of the BF16 run above).

All three taps together, and each of the others alone, are in
[What each tap costs](observatory.md#what-each-tap-costs).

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
  with a summary; `top`: the hottest chunks. A step that gives no readout puts
  `"unavailable": "<why>"` in the member instead (once per reason), for example a request served in a lane.
- `GET /gaudium/insight/passage?from=<position>&to=<position>&job=<job>` returns the text of those context
  positions (at most 4096) of request `job`, for a click on the minimap. The server keeps the contexts of the
  last 8 requests that asked for readouts, each under its own job, so two requests served at once each look
  up their own text. A context no longer kept answers 409, never another request's text; a `job` that is not
  a number answers 400. Without `job` it answers from the newest request. The Web UI always sends it: a
  minimap of an older reply says that its text can no longer be looked up.

The Web UI asks for the readouts when `/props` offers them (Settings: "Enable model insights") and shows the panel
beside the chat in a full-height, scrollable sidebar. Use **Hide model insights** at the top of the sidebar to tuck it away. **Show model insights** stays on the right edge on desktop
and below the chat on narrow screens. The sidebar has one tab for each part the model has (context radar, mind reader,
steering, weights); the browser remembers the chosen one. Long passages and probe text scroll below the tabs.
On narrow screens the sidebar starts closed and opens below the toolbar.

## What it costs

One NIC core (ARC 45). Measured on the card (`gaudium --nic-selftest`, 27B shapes: 4 heads of 256 channels):

| Keys | Summary of 256 positions | Largest summary measured |
|---|---|---|
| BF16 | 7.3 ms | 59.0 ms for 2048 positions |
| FP8 (one byte per element) | 4.0 ms | 64.0 ms for 4096 positions |
| packed 8-bit rows (`--kv-cache int8`) | 3.3 ms | 52.1 ms for 4096 positions |

The scores of 1024 chunks take 12 to 15 ms per step whatever the keys' form, of 208 chunks about 3 ms. A decode
step of the 27B at 256K takes about 53 ms, so one core keeps up with one score set per step. More cores are not
needed for the scores: the work per step is bounded by the chunk count, which the chunk size keeps at 1024.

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

- `gaudium --tap-capture <dir> --tap-capture-tensors L<l>_qb,...` (Inkling 2: `A<a>_qb,...`) writes the queries of every decode step and
  the layers' keys to `<dir>/taps.bin` (the host reads them back; no firmware needed). A server that loads its
  engine again writes `taps-2.bin` and so on, and leaves the earlier files alone.
- `tools/nic_insight/radar_check.py` computes the table above from such a capture (of the BF16 K/V cache: with
  FP8 K/V the attention needs the layers' score multipliers, which a capture does not hold, and the tool says so);
  `tools/nic_insight/make_prompts.py` writes the documents and questions.
