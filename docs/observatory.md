# Direct inference observatory

Use the same capture to find a slow step from an agent, inspect its expert
IDs or activation samples in the browser, and compare two runs. The collector
is opt-in. The reader needs no device, SDK session or card lease.

## Start with the bundled captures

Build the usual Rust binary and run this from the repository root.

```sh
gaudium --observatory-report ui/observatory/replay.json 20
```

Open `/ui/observatory.html` or choose **Observatory** in the chat
sidebar. Both pages share the same `ui/` folder. The server uses
`--ui-dir`, then `GAUDIUM_UI_DIR`, then a `ui/` directory in its working
directory. It reads the files on each request. Edit or replace the served
assets and refresh the tab. This needs no binary rebuild or server restart.

Live collection is built into `gaudium` and **off by default**. Pass
`--observatory` before `--serve` to enable it with a supported Direct
profile. With collection off, the viewer can still open traces and
replays. The agent endpoint returns `enabled: false` and no records.
A load without an observatory (embeddings) runs without it: after its
first load `options_off` in `/props` names the reason.

When `--observatory` is on, card-side row/route copy programs and staging
downloads run **only while `/gaudium/observatory` is actively watched**
(polled or exported within the last ~10 seconds, or always when
`--observatory-trace` writes to a file). When nobody is polling, decode
steps skip those copy programs so ordinary requests pay no copy or D2H
cost, and the server removes its own watch marker once the 10-second window
expires and on shutdown so a restart never starts with copies switched on;
the first poll recreates the marker and enables collection for the very next
step. The viewer goes on polling from a hidden tab, about every five seconds and for
up to 15 minutes, so that a reply written in another tab is recorded with
its `cells`. The tab's title begins with "● Recording" for as long. **Keep
recording in the background** in the source menu switches this off for the
browser: a hidden tab then sends no request, also one that was open before.
A tab hidden while the demo is paused sends none either. On multi-lane servers unwatched steps skip both row copies and NIC
line reads (`sample: "idle"`); on single-lane dense models the NIC core
still reads activation peaks asynchronously (`sample: "ok"`, without
`cells`) while skipping cell gathers. Command pages for the copy programs
are counted upfront in the Direct command plan (which may trade optional
short views on tight Qwen3 loads), and tap binding runs after the vision
tower and prefix cache so tight loads plan smaller or fall back to
activation peaks rather than failing mid-load.

The viewer opens at the live steps of its server. Without any it shows the
bundled card captures, says **Demo** at the top and goes over to the first
live step. The source menu brings the demo captures back.
Pick a run from the model menu. With several lanes a live view stays with
the run it shows until that run ends, while the others go on beside it.
`moe-replay` shows steady routed decode, `dense-replay` shows speculative
rows and `moe-spikes` shows three long steps. All three ran on one Gaudi 2.

* **Token flow** shows a sheet per decoder layer. Select one with the mouse
  or the up and down arrows, or click any layer in the **All layers** strip.
  On a routed step the **Expert matrix** sizes its grid and active slots from
  the frame (`experts`, `routes[layer].length`), hovering shows the count in the
  selected layer across this window, and **All layers** renders all layers'
  selected experts across the full model. Routed models that also sample layer
  outputs show **Activation peaks** beneath the expert slots.
  On a dense step, **Channel activations** shows a 16 × 16 grid of contiguous
  channel groups for the selected layer (each cell is the strongest `|BF16|`
  value in its channel range, with the top 8 strongest groups highlighted and
  listed below) alongside **All layers** and the **Activation peaks** heat map.
  The strongest groups and the selected experts also light up as squares on
  every layer of the scene, in a wave that runs from the first layer to the
  last. A dense step without `cells` has no squares: the sheet of each layer
  glows as a whole instead, by its strongest sampled value in `bf16_peaks`.
  Pace and direction of the wave are illustrative.
  When a capture has no cell data (older server or replay), the viewer shows
  **Activation peaks** and a per-layer peak overview and states that cell data
  is unavailable. When some steps skipped cell capture, the panel reports the
  exact coverage (`cells: N of M steps`). Dim columns in Activation peaks show
  the uncommitted suffix, and color encodes the logarithm of the sampled peak.
* **Gaudi 2** groups the device resources logically and lights each unit and
  connecting bus from the current step's recorded evidence: submission share,
  descriptor counts, compute increments, host/outside intervals, active row
  width, layer samples and NIC readback. The NIC beacon identifies the
  collector. Select a block on the board or a unit in the inspector to see
  its step signal and recent history. Matrix and data mover blocks share bank
  totals. Tensor block lights group recorded routes or layer peaks for display.
  Physical positions, utilization, temperatures and HBM traffic remain
  unavailable. SRAM shows the planned footprint when the capture includes it.
* **Analyze** pauses the window. Inspect the wall-time split, median and
  nearest-rank p95. Toggle the step number for host totals. Select a slow
  step to move the playhead to its sample. An amber bar flags an unavailable
  sample or a gap. On very long windows the plot preserves each pixel
  column's maximum. Scrubbing still selects individual records.
* Drag to orbit, pinch or scroll to zoom, press **R** to reset, **F** for
  fullscreen and **Space** to pause. Left and right move one step. **Recorded**
  uses the measured intervals and can advance multiple steps per display refresh.
  The renderer button shows the active device, drawing size, frame rate and
  quality settings. WebGL 2 uses instancing, cached geometry and bloom, a
  bounded number of frames in flight and adaptive resolution. The browser
  chooses the actual GPU or software driver. Without WebGL 2 the viewer uses
  Canvas 2D. Reduced motion starts replays paused.
* **Export** saves the selected run in the current window. Open or drop JSON
  and JSON Lines files locally. The viewer does not upload files. The live
  browser history retains 512 records across runs, of several lanes 512 for
  each and 4,096 at most. A paused follower resumes
  from its last server cursor. Replaying a live snapshot detaches it.
  On connection the viewer opens at the latest step. It then paces each
  batch at recorded readout times with up to 350 ms of playback buffering.
  Reduced motion goes straight to the newest step. Every received frame
  remains available to scrub within the history limit.

## Capture on one card

Every Direct-SCAL target with one lane can capture, and Gemma 4, Inkling 2,
Muse Glimmer 1.5, Qwen3.6, Qwen3.8, Qwen3-8B and Qwen4 with several (see
[the tap interface](#the-tap-interface)). Qwen4 uses 4,096 positions. Qwen3.8
DSpine supports any multiple of 4,096 positions up to 262,144. Muse Glimmer 1.5 serves any
context it loads. Use the [Direct setup and lease rules](g2cfirm.md). The
observatory requires the observer release of the
[Gaudium NIC firmware](../firmware/nic-core/README.md). Its full SHA-256 is
`33ba639103de244b938a6d4ec81a0fa372cbd0ae325bbebe19c9fdc84def3130`.
The engine still accepts the older pinned images for their existing features.
Restage the profile before requesting the observer. Leave the installed
firmware untouched.

Set `NIC` to the checked image and `H6` to the verified coefficient source.
Stage each required profile in its own new private absolute directory.
For Qwen4, `MME` must be the pinned Reports image. Direct DSpine and Muse
Glimmer use stock compute firmware and can share one profile
(`--direct-nic-profile`, of which `--q3-nic-profile` is the older
spelling). The setup and preflight commands run off the card.

```sh
direct_profile() (
    profile=$1
    shift
    unset HABANA_SCAL_DEBUG_BIN_PATH
    export HABANA_SHIM_DISABLE=1
    export HABANA_SCAL_BIN_PATH="$profile/images"
    export SCAL_CFG_OVERRIDE_PATH="$profile/config.json"
    "$@"
)

gaudium --q4-nic-profile stage "$MME" "$NIC" "$Q4_PROFILE"
direct_profile "$Q4_PROFILE" gaudium --q4-nic-profile preflight "$Q4_PROFILE"

gaudium --direct-nic-profile stage "$NIC" "$DS_PROFILE"
direct_profile "$DS_PROFILE" gaudium --direct-nic-profile preflight "$DS_PROFILE"
```

Run **one** of the following in an exclusive card lease. Keep the lease
and the private profile until the owner has drained and closed. Set the
model and kernel paths to the matching Direct assets. Place the capture
flag before the mode. A trace path must be new. The engine creates the
file with owner-only permissions.

```sh
direct_profile "$Q4_PROFILE" gaudium --observatory-trace "$TRACE" --generate \
  --model "$Q4_MODEL" --kernels "$KERNELS" --precision bf16 --max-ctx 4096 \
  --q4-direct "$H6" --q4-direct-g2r1 reports --q4-direct-plan token \
  --q4-direct-nic "$Q4_PROFILE" --prompt 'Explain merge sort.' \
  --chat --no-think --temperature 0 --max-new 128
```

```sh
direct_profile "$DS_PROFILE" gaudium --observatory --serve \
  --model "dense=$DS_MODEL" --draft-model "dense=$DSPINE" --draft-k 15 \
  --kernels "$KERNELS" --precision dense=bf16 --max-ctx 4096 --parallel 1 \
  --q3-direct "$H6" --direct-nic "$DS_PROFILE" --no-vision \
  --ui-dir "$UI" --host 127.0.0.1 --port "$PORT"
```

```sh
direct_profile "$DS_PROFILE" gaudium --observatory --serve \
  --model "glimmer=$MG_MODEL" --kernels "$KERNELS" --precision glimmer=bf16 \
  --max-ctx 4096 --parallel 1 --mg-direct "$H6" --direct-nic "$DS_PROFILE" \
  --ui-dir "$UI" --host 127.0.0.1 --port "$PORT"
```

`--direct-nic` gives the staged profile to every stock-firmware Direct
alias of the server. Every target supports both modes. A server that is
asked for the radar, the mind reader or the observatory without the
profile does not start, and names the option to add. For [mixed servers](g2cfirm.md), give
each Direct alias its matching staged profile and use `--observatory` before
`--serve`. Only Direct workers publish these frames. The parent serves
the stream while workers forward completed observations over their existing
private link. Leave the profile environment to the worker. A standalone
Direct server needs the process-local profile paths shown above.

Capture applies to **all Direct requests in the process**. It does not
depend on a client asking for insights. The status API follows the server's
authentication policy. Restrict access to trusted operators, especially on
a shared server. The records omit prompt text, token IDs, logits, raw
activation vectors and addresses. Lengths, timings, expert IDs and activation
statistics remain sensitive. Keep traces private. Only the small bundled
captures from a synthetic workload are intended for distribution.

## Agent interface

`GET /gaudium/observatory` returns JSON with `Cache-Control: no-store`.
Read the newest page for a quick diagnosis. For a complete capture, save
the initial `stream` and `latest` before starting a request. Poll with that
stream and the previous `next` as `since`. Catch up while `next < latest`.
The reader never opens the card. In the examples `BASE` is the server
origin and `AUTH` is the appropriate authorization header.

```sh
curl -fsS -H "$AUTH" "$BASE/gaudium/observatory?view=report&run=latest&limit=256"
curl -fsS -H "$AUTH" "$BASE/gaudium/observatory?stream=$STREAM&since=$CURSOR&limit=256"
curl -fsS -H "$AUTH" "$BASE/gaudium/observatory?run=$RUN&limit=256" |
  gaudium --observatory-report - 20
gaudium --observatory-report "$TRACE"
```

| Parameter | Behavior |
|---|---|
| `view` | `frames` by default, or `report` for an on-demand reduction |
| `limit` | Records scanned, 1 to 1,024, default 128. Of a load with several lanes every lane writes a record a step, so scan as many times more. |
| `since` | Exclusive unsigned cursor. Omit for the newest page. `0` starts at the oldest retained record and reports any expired prefix. |
| `stream` | Send the last stream ID with the cursor. A changed stream or future cursor resets to a new newest page. |
| `run` | Optional exact run ID or `latest` for the last run in **this page**. Applied after pagination. Unmatched records still advance the cursor. |
| `layer` | Report only. A zero-based index in each selected run. Use `run` to select a dense model for layers 40 through 63 in a mixed window. |

Both views include `enabled`, `stream`, `capacity`, `latest`, `next`, `lost`
and `reset`. A restart invalidates a previous cursor. A slow reader can
miss `lost` records from the fixed 1,024-record ring. Count that separately
from producer drops. `enabled: false` means the server was started without
the feature. A page can have no matches, even when the cursor advances.
For continuous analysis, page unfiltered frames, group by `run`, and
deduplicate by `(run, step)`. Switching alias workers does not reset the
parent's cursor. Keep client-side snapshots bounded.

### Frame format

The envelope and each frame carry `schema = gaudium.observatory.v1`.
A CLI trace is one frame per line. The viewer also accepts a frame, an
array or a `frames` envelope. File readers accept up to 4,096 frames and
32 MiB. Slice longer files at line boundaries. Captures are ordered per
run. Step zero is aggregate prefill and includes the first prediction.
The decode axis starts at one. A window may start partway through a run.

| Field | Meaning |
|---|---|
| `run`, `step`, `phase` | Opaque request identifier, step number and `prefill` or `decode` |
| `backend`, `model`, `precision`, `layers` | Direct target (the name of its checkpoint directory) and weight precision. See the model details below. |
| `kind` | `routed` (the steps carry `routes`) or `dense` (they carry `bf16_peaks`). Captures of before this field have none. |
| `lane`, `lanes` | Only of a load with several lanes: the one the request ran on, counted from zero, and how many there are. Their records come in turns. |
| `prompt`, `reused` | Prompt length and positions reused by the owner |
| `position`, `rows`, `committed` | First input position, program width and committed predictions. Prefill reports uncached prompt length and one prediction. Dense speculative suffixes can be rejected. |
| `wall_us`, `elapsed_us`, `ttft_us` | Monotonic host intervals. Time since the previous prediction readout, time since request start and time to first readout. The first wall interval equals TTFT. |
| `target` and `draft` | Per-step sums of `runs`, `submit_us`, `doorbell_ns`, `increments`, `patched`, `skipped` and `passthrough`. The last three count descriptors per reporting MME ARC. |
| `host` | Optional disjoint decode measurements outside submissions. `prepare_us` covers lease checks and Qwen4 position-dependent embedding work. `upload_us` covers input staging calls. `readout_us` covers token or candidate reads and selection, including logits and host selection when applicable. |
| `arc`, `sample_us`, `arc_ticks` | Collector ID, asynchronous worker request through readback, and raw uncalibrated ARC ticks. No extra wall time should be added for this overlap. |
| `sample`, `dropped` | Sample status and cumulative producer record loss in this run |
| `experts` | Routed only, optional total expert count per layer (defaults to 256 on older captures). |
| `routes` | Routed only, `[layers][k]` unsigned expert IDs in `0..experts` (distinct per layer). Present for `ok` decode steps only. Single-lane Qwen4 reads row 0 via NIC ARC 49; Qwen3.6 and multi-lane Qwen4 gather each lane's own row directly from `L{l}_rid`. |
| `channels`, `bf16_peaks`, `sampled_rows` | 16 channels and `[layers][rows]` unsigned BF16 magnitude bits. Always present on `ok` dense decode steps, and also emitted alongside `routes` on routed engines whose NIC core samples layer outputs (Qwen3.6, multi-lane Qwen4). With `sampled_rows` the reader took only that many leading rows of the step. |
| `cells` | Dense only, optional additive object `{"count", "hidden", "row", "encoding": "bf16-u8-v1", "data"}`. Gathers one committed output row (`row < committed`, all `hidden` BF16 channels) per layer via a planned eDMA staging buffer and reduces it on the observer thread into `count` (up to 256) contiguous channel-group peak magnitudes, base64-encoded as `layers × count` bytes (`0` = zero, `1..254` = 8 steps/octave from `2^-15`, `255` = nonfinite). Omitted when unavailable or skipped under backpressure. |
| `sram_used`, `sram_capacity` | Optional planned peak SRAM footprint and backing capacity in bytes. Captured at observer bind from the session’s prepared programs, before the observer prepares its own copies. Frames omit the pair when the session has no SRAM footprint to report. |

One completed drain precedes each sample. `prefill` has no layer sample.
`late` means a buffer could have been reused, `busy` means the read could
not be queued (with several lanes: the reader still had an earlier step),
`invalid` means the payload failed checks, and `fault`
means the collector could not complete its command. An unavailable sample
has no layer payload. Keep its timing record. Gaps in step numbers indicate
missing records. Never fill gaps by repeating a previous sample.

A step that several lanes take together is in the record of each, with that
lane's rows and tokens and the time of the whole step. Its `target` and
`draft` are therefore not to be added up over runs: two lanes that report
30 ms each had one program of 30 ms, not two. `wall_us` is the time between
two steps of the same lane. It holds what the owner did for the other lanes
in between, such as reading a prompt. Drafts that the drafter makes behind a
step, for all its lanes at once, are in the next record of each of them.

A record counts the programs of the model and of its drafter, in the first
record of a request those that read its prompt. No record counts the encoder
of a picture, a video or a sound: with one lane the record begins behind it,
with several its time is outside. Neither are counted the copies of kept rows
and states, and on Muse Glimmer the embedding of a tile with pictures and,
with one lane, the readout behind the prompt.

### Report format

`gaudium.observatory.report.v1` returns `runs` in encounter order. Each
run contains the window bounds, status counts, missing steps, cumulative
drops, TTFT, committed decode tokens, tokens per step, decode throughput,
wall p50 and p95, median NIC interval, totals, the largest wall-time bucket
and up to five slowest steps. The optional layer selects just the routing
or activation statistics. Timings remain whole-step measurements.

* `decode_tok_s` divides captured committed decode tokens by captured
  decode wall time. `recorded_e2e_tok_s` includes the first prediction
  and is available only from prefill through a contiguous prefix. It can
  describe an in-flight run. HTTP queueing, transport and final flush are
  outside that clock.
* `totals_us` partitions wall time into target submission, draft submission
  and the remainder. The draft is charged to the step that consumes it.
  Each submit-to-drain interval includes waits. Doorbell time is nested.
  `host_us` subdivides time outside submissions into `prepare`, `upload`,
  `readout` and `remaining`. The remainder includes dispatch overhead,
  output delivery and any other work or waits. Missing measurements or
  inconsistent subtractions return `null`.
* `routing` counts distinct layer and expert pairs, the most frequent
  pairs and reuse across consecutive valid steps. A selected layer adds
  the 256-entry `counts_by_expert` histogram. There is no reuse comparison
  across a gap. IDs reveal routing, without router scores, weights or
  shared-expert gate values.
* `activation` separates committed from uncommitted samples and counts
  nonfinite results for both. Its largest finite committed peak includes
  step, layer and zero-based row. Each cell samples only the **first 16**
  channels of the layer output. Decode finite values by placing the bits
  in the high half of a float32 word. Values at or above `0x7f80` flag
  a nonfinite channel. A clean sample cannot certify every channel.

The queue and host counters cannot establish physical MME or TPC busy
time, execution overlap, zero-engine bubbles, stalls, active HBM bytes
or achieved bandwidth. `physical_activity` and `hbm_bytes` stay `null`.
That requires independently calibrated device events with matching run
and dispatch identities. See [the physical event request](https://github.com/Josephur/G2CFirm/issues/14).


## The tap interface

Context Radar, Mind Reader and the Observatory are features of the
Direct-SCAL engine, not of a model. A Direct engine implements one small
interface once. The shared module
([`engine/insight/direct/source.rs`](../gaudium/src/engine/insight/direct/source.rs))
owns every reader on top of it. No engine names a feature, a layer, a
probe or a NIC core.

**What an engine says about its model** (`TapModel`): its name, what a
trunk unit is (a layer or one pass of a looped block) and how many there
are, the hidden width and the bytes between two rows of a unit's output,
whether those rows are BF16, which units are full attention and their
head shape (KV heads, query heads per KV head, channels), the order of a
query block, the key cache's element type and positions per cache chunk,
and the unit the head reads.

**Where a step's rows live** (`TapSource`):

| Method | Returns |
|---|---|
| `widths()` | the step widths (rows per target program) the engine runs |
| `hidden(unit, lane, width, odd)` | the output rows of a unit for a step of that width |
| `query(unit, lane, width, odd)` | the query block of an attention unit |
| `keys(unit, lane)` | the whole key cache of an attention unit |

A view must stay intact from the node that writes it until the step's
drain has been read. A scratch plane that a later layer reuses is not a
tap: the engine keeps such rows in planes of their own when a load asks
for a feature, and only then.

Every view must come from the session the readers bind with. The key
caches and the rows and routes that the observatory copies are asked for by
their handle before anything is prepared from them. A handle of a closed
session ends the load, though its bytes may be the new session's.

**The step hook** (`Taps`): the engine binds once after discovery,
calls `begin` per request, `prefilled` once the prompt's keys are in the
cache, `step` after each drained target program with the lane, the
context position, the rows the program ran and how many of them were
committed, and `end` at the request boundary. It runs the program that
follows a step through `beside`, and closes the taps before its
session. `step` copies the rows the readers need out of the step's
planes. `beside` publishes them on a thread of its own while the card
runs the next program, so a reader's time is not added to the step. The
readouts of a step are always published before the next step is staged
or the request ends, and the worker link sends each one after the tokens
of its own step. Everything else is decided in shared code from the
description and the process flags: the radar's unit (the attention unit
nearest four fifths of the depth unless `--context-radar-layer` names
one), the probes' unit (the one their file was made on), the NIC
workspace and its place in the memory plan, staging, scoring, frame
delivery and the worker link's frames.

A new Direct engine gets all three features by writing those two
descriptions and six calls. Qwen3.8, Qwen3-8B, Qwen4, Muse Glimmer 1.5,
Gemma 4 and Inkling 2 Direct are on it. No size is fixed: Qwen3.8 and Qwen3-8B are
one engine, and its description comes from the checkpoint (layers,
channels, attention layers, heads).

The frames name the model by its checkpoint directory and say what they
sample, and the viewer and the report go by that, not by a list of models.

| Model shape | How the shared module handles it |
|---|---|
| Mixed sliding-window and full attention | The radar reads a full-attention unit, taken from the description. A sliding-window unit keeps no cache of the whole context and `--context-radar-layer` refuses one by name. |
| Layers without rotary positions | Nothing to do: the radar scores query rows against key sums, and both are read as the layer wrote them. |
| Image and audio rows | The rows come from the host tower, not the token table. Their keys and hidden rows are read as the layer wrote them, so a chunk of image rows is scored like any other. An engine that keeps summaries across requests says how many leading positions are still valid (`begin`); one that does not passes zero and the prompt's keys are summarised again. |
| Routed experts | The observer packs expert IDs instead of row magnitudes when the description says so. |
| Several step widths, or planes that depend on step parity | The engine lists them in `widths()` and `parities()` and the shared module binds one plane set per combination. |

**Computed limits.** A model the interface cannot describe is refused
with the number that does not fit, never by name and never silently.

* *Probes*: the hidden rows must be BF16 and at most 8,192 values wide
  (the probe core's row buffer). A file's unit and width must match the
  model's.
* *Radar*: one query row group and the key chunks of the served context
  must fit the radar core's window and chunk table. The check uses the
  description's head shape and the load's context.
* *Observatory, dense rows*: the observer firmware steps the rows of a
  plane by a build-time constant of 10,240 bytes (5,120 BF16 values). On
  a model with another row stride only the first row of a step is at an
  address the core can form, so the observer samples row 0 of each step
  and says so in the frame (`sampled_rows`). Muse Glimmer 1.5 (6,656
  values) and Qwen3-8B (4,096) are such models. Their K=0 steps all write
  that row, where the 27B's write two rows in turn, so more of their
  samples can be `late`. Lifting it needs the stride in the observer's
  configuration word, which is a firmware change. With several lanes
  every model has all its rows read, up to 16 of a lane and 64 of a step
  (one of each of 64 lanes): there the card copies the first cache line of
  each row to a place whose rows lie as far apart as the core expects.
* *Lanes*: with `--parallel` above 1 Gemma 4, Inkling 2, Muse Glimmer 1.5,
  Qwen3.6, Qwen3.8, Qwen3-8B and Qwen4 run all three for every lane (`LaneTaps`).
  There the engine also names the rows of a step the lanes take together
  (`shared`, `hidden_of_all`, `query_of_all`), and passes on what the
  lane loop says of its lanes (`LaneEngine::tell`). An engine whose steps
  may have some of the lanes, as Inkling 2's do, names those steps too
  (`sets`, `hidden_of_set`, `query_of_set`). The lanes never wait
  for the observatory: while its core reads the lines of one step, those
  of the next are not copied, and the records of that step say `busy`.
  Of several Qwen3.6 and Qwen4 lanes the records carry both each lane's
  own routed expert IDs (gathered from per-layer router IDs in one shared
  eDMA transfer per layer) and the layer output activation peaks (`bf16_peaks`).
  Inkling 2 runs its 24 blocks twice, and its records have a layer for each
  of the 48 applications, with its rows and its experts. Its drafter runs
  inside the step's own program, so its records have no programs of a
  drafter, and the time of the drafts is in the model's.

### What each tap costs

Measured on the card: greedy, one lane, 4,096-token context, 160 new tokens
of one fixed prompt, medians of repeated requests. Each cell is decode
tok/s of the speculative loop, then of `K=0`. "Off" is the same NIC
profile with no tap flag. The mind reader's probes are the ones the model
made at its load.

| Model, loop (one target step, mean accepted tokens) | Off | Radar | Mind Reader | Observatory | All three |
|---|---|---|---|---|---|
| Qwen3.8-27B BF16, DSpine K=15 (28.20 ms, 4.10) | 145.50 / 42.11 | 141.94 / 41.77 | 145.05 / 42.04 | 145.41 / 42.10 | 141.51 / 41.72 |
| Qwen4-35B-A3B BF16, DFlash2 (10.02 ms, 2.19) | 218.83 / 147.95 | 214.53 / 145.54 | 217.47 / 147.17 | 217.45 / 142.85 | 212.17 / 140.59 |
| Muse Glimmer 1.5 30B BF16, DFlash2 block verifier (44.63 ms, 12.31) | 275.8 / 35.99 | 258.0 / 35.91 | 276.3 / 35.92 | 275.2 / 35.98 | 259.2 / 35.83 |
| Muse Glimmer 1.5 30B FP8 dense weights, DFlash2 block verifier (33.17 ms, 11.43) | 344.6 / 58.86 | 317.7 / 58.67 | 344.7 / 58.72 | 342.3 / 58.87 | 316.9 / 58.60 |

* The replies are the same text in every cell of a row, and the
  speculative loop's reply is the `K=0` reply.
* Device memory for all three taps: two buffers and 12.6 MiB on Glimmer
  (10.70 MiB of kept planes, 1.77 MiB of reader workspace; 1.89 MiB with a
  full probe set during calibration), two buffers of reader workspace on
  the Qwen models. All of it is in the load's memory plan before the first
  step.
* Mind Reader and the Observatory are within run-to-run noise of off on
  the speculative loops. The radar is the tap with a cost: 2 % on the
  Qwen models, 6.5 % (BF16) and 7.8 % (FP8) on Glimmer's block verifier,
  whose one step hands over 16 query row groups: about 3 ms a step at
  either precision ([Context Radar on Direct-SCAL](context-radar.md#on-direct-scal)).
* On one lane of a dense model `cells` are the only part that depends on
  somebody watching. Muse Glimmer 1.5 30B, FP8 weights, DFlash2, 1,048,576
  positions, 240 greedy tokens: 1.852 ms a token with nobody watching, 1.866
  watched (+0.76 %) and 1.850 again 11.5 s after the last poll, with the
  same tokens. Four requests at once took 1.0 % longer a step watched,
  2.5 % with sampling and 4.7 % with two of them without drafts.
* Qwen4's `K=0` loop loses 3.4 % with the observatory on: its steps are
  the shortest (6.8 ms), and the Qwen owners still deliver a step's
  readouts between two steps (`stage`), not beside the next one
  (`step` and `beside`, which Glimmer's owner uses).

With several lanes: four lanes of 32,768 positions, greedy, BF16 weights
and K/V, replies of 300 tokens on all four at once, every lane read.
Milliseconds a token of one lane, medians of the rounds: Radar and Mind
Reader on and off in turns on one server, the Observatory as six rounds on
a server without it and six on one with it.

| Model, loop | Off | Radar and Mind Reader | Off | Observatory |
|---|---:|---:|---:|---:|
| Gemma 4 E4B, its assistant | 8.38 | 8.30 | 8.16 | 8.33 |
| Qwen3-8B, `K=0` | 12.23 | 12.29 | 12.29 | 12.34 |
| Muse Glimmer 1.5 30B, `K=0` | 29.87 | 29.88 | 29.73 | 29.91 |
| Qwen3.8-27B, `K=0` | 28.93 | 29.02 | 28.95 | 29.40 |
| Qwen4-35B-A3B, DFlash2 | 12.76 | 12.84 | 12.72 | 12.91 |

* Every reply is the one of a server without them, and the one its request
  gets alone. The readouts are the values of one lane.
* The rounds of Gemma's drafting loop differ by up to 8 %, so neither of its
  two differences means anything. Of Qwen3.8's six rounds with the
  Observatory the first three took 29.7 ms and the last three 29.0.
* On several lanes the readers run beside the steps, so their own time
  (0.1 to 0.15 ms a lane and step for the observatory) does not add to a
  step. What does is the copy of the rows they read.
* The plan of a load has the memory for this: up to 18 MiB for Radar and
  Mind Reader, 0.1 to 0.4 MiB for the Observatory, and for it also the
  output rows of all layers of a step where the engine does not keep them
  anyway (2.6 MiB on Muse Glimmer).

## Collection and ownership

The feature assigns **one** scale-up NIC ARC, physical ID 49. It uses
the existing Direct session, without allocating extra HBM or adding
instructions to the compute program. A host thread owns the mailbox,
checks responses and serializes frames. Serving, report reduction and
rendering run on the host or in the client. The browser never controls
the NIC. The other NIC services are independent opt-ins.

1. Verify the pinned profile, image digest, live identity, role and
   mailbox before issuing commands. Resolve every layer from the owning
   program. Check allocation ownership, length, alignment, disjointness
   and each sampled range against the address window. The NIC reads
   completed HBM rows and returns packed results in its own DCCM.
2. For Qwen4-35B-A3B, check both compact projection lists for agreement
   before packing eight unique expert IDs per layer. The Direct DFlash2
   worker projects just the first row after the target drains. The router
   opens slots in first-seen order, so the first eight are always that
   row's choices. Later rows can reuse those experts or open more slots.
   Reject the entire sample on a bad pair. The observation contains no
   scores and says nothing about the additional rows' expert choices.
3. For Qwen3.8-27B, read one BF16 magnitude per row per layer, preserving
   nonfinite indications. With collection enabled, a one-row program
   alternates between two rows of its existing 16-row output allocation.
   Both the producers and all consumers use the matching binding. An
   eight- or sixteen-row program owns the whole range.
4. After the normal target drain, enqueue a read without waiting. Before
   the next overwrite, advance the affected row generation. Accept a
   response only if the generation stayed current through acknowledgment.
   A bounded 16-message queue favors inference when the collector falls
   behind. A saturated producer preserves the last step number and loss
   count. Flush at the request boundary and join before releasing the
   session. A trace file on slow storage can increase the final flush time.

See the [firmware checks](../firmware/nic-core/README.md), the
[retained row reader](../gaudium/src/engine/insight/direct/observer.rs)
and the [report reducer](../gaudium/src/observatory/report.rs).

## Single-card controls

Tier A measurements on one Gaudi 2 HL-225. Each pair used the same
release binary, staged firmware and input with collection off and on.
The client polled the frames endpoint every 50 ms in both arms. One
lane, context allocation 4096, no prompt reuse, greedy chat, thinking
off, seed 42, 160 generated tokens. The first request warmed the model.
Each entry is a median over the following four requests. Rates use
159 tokens after the first readout for decode and all 160 for the
prompt-plus-decode wall rate, excluding HTTP transport. These short
runs measure collection cost on this workload. They do not establish a
general performance guarantee.

| Direct target | Capture | Decode tok/s | Wall tok/s | ms/step | AL | TTFT ms | Prefill tok/s | HBM plan GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | Off | 147.315 | 113.307 | 6.788 | 1.000 | 332.715 | 141.262 | 65.61 |
| Qwen4-35B-A3B | On | 147.185 | 113.139 | 6.794 | 1.000 | 333.910 | 140.757 | 65.61 |
| Qwen3.8-27B | Off | 172.226 | 156.739 | 32.972 | 5.679 | 97.605 | 368.834 | 56.33 |
| Qwen3.8-27B | On | 172.190 | 156.707 | 32.979 | 5.679 | 97.615 | 368.796 | 56.33 |

Both targets used BF16 weights, head and KV with FP32 recurrent state.
Qwen4 used BF16 experts, K=0, a 47-token prompt and 1,024 planned buffers.
Qwen3.8 used a 36-token prompt, a BF16 DSpine drafter with K=15 after
K=0 warmup and 3,020 planned buffers. The user message was “Give a short
Python implementation of a topological sort with a cycle check, including
one test and an explanation of complexity.”

* All five response messages per target matched their controls by hash.
  All 795 routed steps and 271 dense steps, including warmup, had valid
  observations. There were no dropped frames or changes in the reset counter.
  Median decode throughput changed by −0.088% and −0.021% respectively.
* In warm Qwen4 frames the median target submission took 6.675 ms,
  time outside submissions 0.117 ms and asynchronous collection 0.162 ms.
  For dense decode the corresponding medians were 29.011 ms target,
  3.725 ms draft, 0.184 ms outside and 1.824 ms collection. Medians are
  calculated independently. Physical engine timing and achieved HBM GB/s
  were unavailable in both arms.
* Separate 192-token greedy CLI checks matched token IDs between dense
  K=0, K=7 and K=15 within BF16, and between K=0 and K=15 within FP8.
  Matching by position and layer also gave identical sampled peak bits
  across all 12,224 committed cells per comparison. FP8 used the matching
  FP8 draft path, BF16 head and KV, and FP32 recurrent state.
* The bundled CLI replays use a different prompt from the server controls.
  Compare `moe-replay` with `moe-spikes`. All 61,120 route IDs match
  exactly across the two captures. In the latter run, step 107 took
  55.395 ms with 6.672 ms in target submission and 48.723 ms outside
  submissions. Investigate the latter interval first. That capture
  predates the detailed host timers and cannot identify the exact cause.

## Verify rendering

From the repository root, run the mock server browser checks with a
matching local model directory. No device or firmware is needed.

```sh
node ui/e2e/run.mjs --gaudium "$BINARY" --model-dir "$DS_MODEL" --webgl
```

The optional `--webgl` check leaves graphics enabled and requires
WebGL 2. It reports the renderer string, drawing size, retired frames per
second and maximum outstanding fences for token flow, orbit, Gaudi 2 and
dense playback. It uses a 1920 × 1080 viewport at recorded replay speed.
The drawing size covers the 3D scene and adapts to load. The test checks
progress, fence retirement, API errors, the three-frame bound and the
paused playhead. Completion rate depends on the renderer and does not
measure physical monitor scanout. Check the reported driver before
attributing results to hardware.

The scene uses one instanced pass for the plates, caches the glow and
reflections, and animates particles with shaders. Camera changes rebuild
the cache. If the driver falls behind, the playhead and animation keep
moving while the inspector and its highlighted sample update together
at a lower rate. Pause or scrub to read an individual step. The scene
stops animating while hidden, on **Pause** and with reduced motion. When no
new samples arrive it goes on at a slower pace on the last live observation,
at 15 frames a second at most where the processor draws it. Canvas 2D draws
the same squares and sheets without motion between two steps.
