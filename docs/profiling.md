# Built-in profiling: the live record's `profile` block

The engine writes a live-stats record while it serves (`gaudium/card/src/live_report.rs`; the record's
fields and the card-sharing side are in [card-sharing.md](card-sharing.md)). Its optional
`profile` object is the level-0 profiler of `gaudium/card/src/live_profile.rs`, always on. It has two
parts, a decode window and the current request's prefill entry. GB are 1e9 bytes. `peak_gbps` is
the Gaudi 2 HBM2E specification, 2450 GB/s (vendor white paper and architecture page, tier B),
and is only a scale.

What the numbers rest on depends on the engine, and the block names it:

| | Direct engines | graph engines |
|---|---|---|
| HBM traffic | counted by the card itself (`hbm_basis`); where it cannot be, `hbm_why` says why | modelled from the recipe's graph: no `hbm_basis` |
| parts of a step | the host's clock (`split_basis`) | the step's time shared out by modelled bytes (`split_basis`) |

## Decode on a Direct engine

```json
"profile": {"level": 0, "phase": "decode", "window_steps": 41, "step_ms": 24.2,
  "dev_ms": 23.4, "busy_pct": 96.7, "idle_pct": 3.3,
  "hbm": {"gbps": 2145.3, "read_gbps": 2140.1, "write_gbps": 5.2, "gb_per_step": 51.9,
          "window_ms": 1003.1, "peak_gbps": 2450},
  "hbm_basis": "counted at two of the card's twelve memory controllers, ...",
  "split_ms": {"verify": 23.4, "drafts": 0.0, "readout": 0.3, "other": 0.5},
  "split_basis": "host clock: ...", "timing_basis": "host clock: ...",
  "prefill": {"ms": 812.0, "gb": 1400.2, "gbps": 1724.0, "launches": 12,
              "basis": "counted ...", "hbm": {"tiles": 12, ...}}}
```

- `split_ms` adds up to `step_ms`: the time the host waited for the model's programs (`verify`) and the
  drafter's (`drafts`), the time it took to choose the tokens (`readout`), and everything else (`other`:
  uploads, the reply's way to the server and back, other requests' prompts read in between). `dev_ms` is
  `verify` + `drafts`, an upper bound of the card's time. The engine marks what it works on with
  `live_profile::part`, on the thread that runs its card.
- `hbm` covers the newest window of about a second (the first one 0.1 s), all traffic of the card in it.
  `gb_per_step` is `null` for a window that also read prompt rows.
- A model on several cards adds `cards` and the rate of each (`card_gbps`) to `hbm`. `gbps`, `gb_per_step`
  and `peak_gbps` are then sums over the cards, and nothing is shown until every card has a window. Each
  card's worker counts and sends its windows with its answers (`engine/multi_card/telemetry.rs`); the split
  is the one of the process that runs the requests, whose `verify` includes the way between the cards.
- During a reply the block describes about the last second, and the one after its end the whole reply.
- The count comes from two of the card's twelve memory controllers, times six (`gaudium/base/src/card_meter.rs`).
  The controllers share the traffic evenly: with replies of Qwen3.8, Gemma E4B, Glimmer and Qwen4 any two of
  them gave the bytes of all twelve within 1.3 % in every 0.2 s, and the two that are read within 0.5 %.
  Copies of known size between host and card were counted within 0.1 % (all measured on the card, tier A).
  Starting and reading the count takes the host 0.2 ms per window, and replies were as fast with it as without.
- Only the process that has the card open can count, and only where the driver offers its debug interface.
  A count has 32 bits, which the memory's full speed fills in 21.5 s: a window longer than 20 s (the engine
  was at one step all that time) is dropped. Wherever a step's traffic is missing, `hbm_why` names the
  reason, and the Web UI shows it in the tile.

An engine that runs in a process of its own sends the block to the server with its tokens, so a reply's
`live` events carry it whatever the engine.

## Decode on a graph engine

All HBM figures are an **engine model, not a hardware counter**: every node of a recipe's graph
description is charged the bytes of the persistent tensors it reads and writes (`Traffic`),
split by data kind (`weights`, `kv`, `state`, `act`), and divided by host-clock time.

Over the launches of about the last second:

```json
"profile": {"level": 0, "phase": "decode", "window_steps": 31, "step_ms": 7.69,
  "dev_ms": 7.6, "busy_pct": 98.8, "idle_pct": 1.2, "gap_ms_mean": 0.05, "gap_ms_max": 0.2,
  "gap_hist": [10, 20, 1, 0, 0], "host": {"enqueue_us": 40, "launch_us": 30, "wait_ms": 7.5},
  "hbm": {"gbps": 1300.5, "gb_per_step": 10.0, "gbps_busy": 1316.2, "weights_gbps": 1250.0,
          "kv_gbps": 30.1, "state_gbps": 15.2, "act_gbps": 5.2, "peak_gbps": 2450},
  "tflops": 1.2, "split_ms": {"verify": 6.1, "drafts": 0.9, "readout": 0.6, "other": 0.0},
  "split_basis": "...", "timing_basis": "...",
  "prefill": { ... }}
```

A decode loop that keeps several launches in flight leaves out the device timing (`dev_ms`,
`busy_pct`, gaps, `host`, `gbps_busy`); `timing_basis` and `split_basis` say which basis applies.

### Lanes (`--parallel`)

With lanes, one batched launch runs a step of every busy lane, and the engine's one reporter sees
every launch. The decode window then describes **the whole card**, not one request: `hbm.gbps` is
the HBM flow of every busy lane's steps together, `gb_per_step` the bytes of one batched launch
(the weights once, plus each busy lane's caches, state and activations), and `step_ms` the
interval between batched launches. That is the meaning the Web UI readout's HBM flow and step
split show for a reply served in a lane. With one lane busy, a batched launch reads what a
single stream's step reads. A Direct engine counts the same way: its steps are those of all lanes.

On a graph engine, a batched step's byte model is built from the graph description its recipe is compiled from
(`LiveReporter::step_with` for a speculative step, which may be queued ahead; a marked launch,
`launch_begin_with`, for a `K = 0` step, which also gives `dev_ms` and `busy_pct`). Per slot,
its caches, state and checkpoint writes are charged as in a single stream's step; the weights
once for all slots, a routed expert stack for the experts the rows of every slot are expected to
select. Covered: Qwen3 / Qwen3.5 / Qwen3.8, Qwen4 and Gemma 4 lanes. Inkling 2 lanes report
their steps without a byte model, so their decode window has no `hbm` or `split_ms`.

The server reads the block through the lane session (a lane's engine runs on the session's
thread) and puts it in every `live` event of a reply served in a lane, with that reply's own
`job`. The counts of such an event (`gen_tokens`, `launches`, `ttft_ms`, ...) are the reply's
own, from its lane events; the reporter's request rates mix the lanes and are not used, so its
`decode_tok_s` fields are `null`.

## The output handlers (`--verbose`)

The gap above includes what the server does with each token before the engine launches again.
Two handlers share that work, and whichever completes a launch's tokens writes the chunk to the
client:

- the **token callback** decodes the token's bytes, feeds the reply parser and applies the
  thinking budget;
- the **launch feed** receives one event per launch (the tokens it accepted) and updates the
  live record. A decode loop that accepts several tokens per launch writes its chunk here.

A server started with `--verbose` logs how long each took, once per request:

```
[server] request 1 (chatcmpl-gaudium-1): token callback on the engine thread: 256 calls, mean 5.0 us,
  max 60.2 us, total 1.274 ms, calls by duration [<10us, <100us, <1ms, <10ms, >=10ms] = [245, 11, 0, 0, 0]
[server] request 1 (chatcmpl-gaudium-1): launch feed on the engine thread: 160 calls, mean 17.0 us,
  max 41.4 us, total 2.718 ms, calls by duration [<10us, <100us, <1ms, <10ms, >=10ms] = [3, 157, 0, 0, 0]
```

The example is a speculative request (256 tokens in 160 launches), whose chunks the launch feed
writes. `engine thread` is a request the engine serves alone: the handlers run between two launches (or,
in a decode loop that enqueues ahead, while the next launch runs). `request thread (lane)` is a
request served in a lane (`--parallel`): its tokens cross a channel and the handlers run on the
request's own thread, outside the engine's loop. The times are reported only.
[docs/measurements/host-gap](measurements/host-gap/README.md) records them, with the host gap
and the card's own view of the gap between launches, for every decode path.

## A reply that takes far longer than its tokens

Without any option, the server logs a request that waited 500 ms or more before the engine took it, and
a reply that then took 500 ms or more beyond the reading and writing the engine reports:

```
[server] request 7 (chatcmpl-gaudium-7): took 16100.0 ms, 11100.0 ms more than its reading (100.0) and writing (4900.0)
  (ms: to the first token 120.0, to the last token 4900.0, to the end of the reply 11080.0)
```

The three times at the end say where the wait was. Behind the last token it can also be a client that
reads slowly. A request with several generations (`n`) has no such line.

The lines written while a request is served, those of saved prompts that cannot be read back among them,
come from a thread of their own, so a log on a busy disk does not hold a reply up. When a write took 500 ms
or more the next line says so: `[gaudium] log: the line above waited 9700 ms until it was written`. More
than 4,096 waiting lines are left out, and `[gaudium] log: 12 lines are left out` follows the next written
line. If the log never takes a line again, that number is lost too. A normal stop waits up to a second for
the last lines. A process that ends hard loses the ones still waiting. Faults of the engine, the card and
the server are therefore written where they occur, before anything goes on.

## Prefill

From the first finished prefill tile on (and kept through decode), the `prefill` entry. On a graph engine:

```json
"prefill": {"ms": 41200.0, "gb": 58000.0, "gbps": 1407.8, "tflops": 9.1, "launches": 40000,
  "weights_gbps": 1340.2, "kv_gbps": 60.3, "state_gbps": 4.1, "act_gbps": 3.2,
  "hbm": {"gbps": 1395.0, "window_ms": 1012.4, "tiles": 23, "weights_gbps": 1330.0,
          "kv_gbps": 58.0, "state_gbps": 4.0, "act_gbps": 3.0, "tflops": 9.0, "peak_gbps": 2450}}
```

| field | meaning |
|---|---|
| `ms` | time since the request began while prefilling; the time to first token afterwards |
| `gb`, `launches` | modelled bytes and launches of every prefill tile so far |
| `gbps`, `tflops` | running average: `gb` / `ms` (includes the time before the first tile) |
| `weights_gbps` ... `act_gbps` | the running average by data kind (sums to `gbps`) |
| `hbm` | the tiles that finished in about the last second: `gbps` and the per-kind rates over `window_ms`, from the newest tile mark at or before one second back to the newest tile; with tiles longer than a second, the last tile alone. `tiles` = tiles in the window |

An engine family reports a tile's bytes with `LiveReporter::prefill_tile` once the tile has
synchronised; one that only calls `prefill_progress` has no `prefill` entry while prefilling.

## What the byte model charges

- Weights: each launch reads the matrices it multiplies once. A routed mixture-of-experts stack
  is charged for the expected share of experts that `rows` rows touch,
  `1 - (1 - k / E)^rows` for `k` of `E` experts per row (exact for one row; rows of a real
  prompt share experts more than uniform routing, so this is an upper estimate).
- Attention caches: a cache update writes the pass's rows; a cache read is charged in full over
  the chunks the recipe was built for. A prefill tile is charged at the chunk count its recipe
  actually ran with (the context filled so far), never the configured maximum context.
- A custom gather kernel (`gaudium_*gather*`, e.g. the sparse attention's block gather) reads at
  most as many cache bytes as it writes into its largest output: it copies the selected rows.
- RoPE tables are charged for the pass's rows, recurrent state one slot per read, checkpoint
  rings one slot per row; compiler intermediates (workspace) are not counted.

A modelled rate above `peak_gbps` is a model error, not a measurement: the model then counts
bytes the recipe does not move. Before the fixes above, a Qwen4 prefill past the chunked
attention limit charged every 64-row tile (the width such tiles had then) the whole cache of
the maximum context (10 layers x 2.1 GB at a 1M context) and every expert of the stack, and so
reported 2.56-2.59 TB/s.
