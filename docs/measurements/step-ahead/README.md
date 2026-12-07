# Enqueue-ahead `K = 0` for sampled and routed-MoE steps

The enqueue-ahead `K = 0` loop submits the next step while the current one runs. Before this
change only greedy requests of the dense models took it. Now a request sampled by the on-card
sampler and a request of a routed MoE model (packed tier) take it too.

**A sampled Qwen3.8-27B request decodes 1.8 % faster and a Qwen3.6-35B-A3B request 3.7 to 4.0 %
faster, with the same tokens.** The card waits 0.19 to 0.22 ms between two steps where it
waited 0.44 to 0.55 ms. A step queued behind the end of an answer costs one step, so these
requests decode one step at a time until they have produced 64 tokens (`--k0-hold`): an answer
of up to 64 tokens ends exactly as it did.

## Decode speed

256 generated tokens after a 32 to 43-token prompt, one stream, medians of three timed rounds
after one warm-up. Client tok/s, with the engine's ms per step in brackets.

| Model | Sampling | Plain loop | Enqueue-ahead, hold 64 (default) | Enqueue-ahead, hold 0 |
|---|---|---:|---:|---:|
| Qwen3.8-27B | sampled | 65.38 (15.296) | 66.55 (15.026), **+1.8 %** | 66.94 (14.938), +2.4 % |
| Qwen3.6-35B-A3B | greedy | 125.78 (7.950) | 130.82 (7.644), **+4.0 %** | 132.44 (7.550), +5.3 % |
| Qwen3.6-35B-A3B | sampled | 123.07 (8.126) | 127.58 (7.838), **+3.7 %** | 129.18 (7.741), +5.0 % |
| Qwen3.8-27B | greedy (as before) | 66.06 (15.138) | 67.70 (14.772) | 67.69 (14.773) |

The card's own view (flight recorder, median gap between two launches, and the share of the
time the gaps take):

| Model | Sampling | Plain loop | Hold 64 | Hold 0 |
|---|---|---:|---:|---:|
| Qwen3.8-27B | sampled | 0.485 ms, 2.9 % | 0.191 ms, 1.6 % | 0.176 ms, 1.0 % |
| Qwen3.6-35B-A3B | greedy | 0.548 ms, 6.6 % | 0.220 ms, 3.7 % | 0.165 ms, 2.0 % |
| Qwen3.6-35B-A3B | sampled | 0.441 ms, 5.7 % | 0.187 ms, 3.5 % | 0.108 ms, 1.4 % |

With the hold, the first 64 steps of each request are the plain loop's. The step time of the
hold-64 column is what 64 plain steps and 191 enqueue-ahead steps give (15.028, 7.650 and
7.838 ms computed, against 15.026, 7.644 and 7.838 ms measured).

## The end of an answer

A launch the runtime accepted runs to its end. A step queued behind the one that yields the
end of the answer is waited for: one step. Whole request in ms (send to end of stream), with the
time from the last content chunk to the end of the stream in brackets.

| Model, sampling | Answer | Plain loop | Hold 64 (default) | Hold 0 |
|---|---:|---:|---:|---:|
| Qwen3.8-27B, sampled | 2 tokens | 40.17 (15.38) | 40.25 (15.43) | 55.01 (30.23) |
| Qwen3.8-27B, sampled | 75 tokens | 1,155.97 (15.42) | 1,167.23 (29.95) | 1,144.18 (29.95) |
| Qwen3.6-35B-A3B, greedy | 2 tokens | 148.44 (7.03) | 148.41 (6.99) | 154.81 (13.35) |
| Qwen3.6-35B-A3B, greedy | 37 tokens | 440.67 (9.03) | 440.55 (9.04) | 436.71 (17.92) |
| Qwen3.6-35B-A3B, sampled | 2 tokens | 148.70 (7.09) | 148.63 (7.10) | 155.15 (13.52) |
| Qwen3.6-35B-A3B, sampled | 37 tokens | 444.57 (9.17) | 444.46 (9.13) | 440.93 (18.17) |
| Qwen3.8-27B, greedy (as before, no hold) | 2 tokens | 39.94 (15.30) | 54.65 (29.97) | 54.62 (29.99) |
| Qwen3.8-27B, greedy (as before, no hold) | 71 tokens | 1,083.57 (15.29) | 1,073.67 (29.67) | 1,073.75 (29.63) |

- **Up to 64 tokens** a sampled or MoE answer ends as on the plain loop (within 0.1 ms).
- **Past the hold** an answer waits for one more step and saves 0.36 ms per token on
  Qwen3.8-27B and 0.39 to 0.40 ms on the MoE model. It ends later than on the plain loop until the
  saving has paid for the step: the 75-token sampled answer by 11.3 ms (1.0 %). From about 106
  tokens on (Qwen3.8-27B) and about 84 (MoE) it ends sooner. The worst case is one step on an
  answer of 65 tokens, 1.5 % of its decode time.
- **Without a hold** a 2-token answer takes 37 % longer on Qwen3.8-27B (15 ms) and 4 % longer
  on the MoE model (6.4 ms), and every answer of more than about 42 tokens (20 on the MoE model)
  ends sooner. Greedy requests of the dense models have run this way since the loop exists, and
  this change leaves them as they are.

## Token identity

Each arm against the plain loop of the same binary (`--k0-pipeline 0`), on both models, at the
default hold and at hold 0. Every stream equal:

| Check | Requests per arm |
|---|---|
| `tools/lanes_check.py --serial --image`: eight text prompts and one image prompt, greedy and sampled (seeded), 200 tokens | 18 |
| An answer that ends at an end-of-sequence token, greedy and sampled | 2 |
| Thinking on with `thinking_budget_tokens` 48, greedy and sampled | 2 |
| A stream the client closes after 20 and after 100 content chunks (a prefix of the reference), then the same request to its end | 8 |
| Conversations of three turns with `cache_prompt` on (two short openers and one of several prefill tiles), greedy and sampled | 18 |

`tools/step_ahead_check.py` runs the last four rows.

## Memory

The plan is the plain loop's: the loop adds no buffer (the second cursor buffer and the
alternate bindings existed for the greedy loop).

| Model | HBM plan, GiB | weights | KV | state rings | prefix reuse | activations | workspace | HBM left free, GiB | Largest context loaded | Host peak RSS, GiB | Host RSS serving, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 34.85 | 28.47 | 0.50 | 0.29 | 1.17 | 4.17 | 0.25 | 60.21 | 8,192 | 4.5 | 1.1 |
| Qwen3.6-35B-A3B | 49.09 | 44.17 | 0.16 | 0.12 | 0.49 | 3.65 | 0.50 | 45.97 | 8,192 | 32.0 | 1.1 |

The card had 95.06 of 95.11 GiB free at each start and the host 83.5 GiB of memory available
while each server ran. The activations include the vision tower (up to 4,096 patches).

## Method

Card measurements (tier A) on one HL-225, driver 1.24.2, one server process per arm, one
stream (`--parallel 1`).

| Model | Precision | Context | Prefill of the prompt |
|---|---|---:|---:|
| Qwen3.8-27B | FP8 weights per output channel, BF16 KV, F32 recurrent state, on-card sampler | 8,192 | 22 ms |
| Qwen3.6-35B-A3B | FP8 weights, routed MoE with packed experts (40 GiB cap), BF16 KV, on-card sampler | 8,192 | 141 ms |

Sampled requests use temperature 0.8, top-k 40, top-p 0.95 and a fixed seed. Every server ran
with the communication layer off, a 16 MiB recipe ring and a 20 MiB firmware pool, stock
firmware, the flight recorder at `--flight-recorder-sleep-us 0`, no host cache, and recipes
compiled on demand.

```sh
# one arm: plain (GAUDIUM_K0_PIPELINE=0), default, or hold 0 (GAUDIUM_K0_HOLD=0)
ENABLE_EXPERIMENTAL_FLAGS=true INIT_HCCL_ON_ACQUIRE=false HBM_GLOBAL_MEM_SIZE_MEGAS=16 \
gaudium --no-comm-layer --flight-recorder "$RUN/$ARM.fr.bin" --flight-recorder-sleep-us 0 \
  --serve --host 127.0.0.1 --port 18289 --kernels "$KERNELS" --cache-dir "$RECIPES" \
  --prepare-recipes on-demand --cache-ram 0 --verbose --vision-max-patches 4096 \
  --model "$ID=$MODEL" --max-ctx 8192 --parallel 1 2> "$RUN/$ARM.server.log"

# identity: references from the plain arm, then each arm against them
python3 tools/lanes_check.py --base http://127.0.0.1:18289 --model "$ID" --prompts 8 \
  --max-tokens 200 --image --write-ref "$RUN/ref.json"          # plain arm
python3 tools/lanes_check.py --base http://127.0.0.1:18289 --model "$ID" --prompts 8 \
  --max-tokens 200 --image --check "$RUN/ref.json" --serial     # arm under test
python3 tools/step_ahead_check.py http://127.0.0.1:18289 "$ID" --write-ref "$RUN/extra.json"
python3 tools/step_ahead_check.py http://127.0.0.1:18289 "$ID" --check "$RUN/extra.json"
```

The speed rows come from the streaming client and the report of the host-gap baseline
(`tools/bench/host_gap.py`, `tools/bench/host_gap_report.py`): three timed rounds of 256 tokens,
of a short question (`--short`) and five of a one-word answer (`--prompt`).

In the recorder's view, the one launch per request at which the loop goes from one step in
flight to two shows 7.5 to 9.3 ms without a counter change before a shortened launch. The two
together are one step, and the request's step time has no such wait in it (the computed and
measured step times above agree to 0.006 ms). The medians are not affected.

Not measured: lanes (`--parallel 2` and more run their own loop, which this change does not
touch), speculative requests, and contexts past 8,192.

[Per-row medians](summary.csv) · [Device gap histograms](device-gaps.csv)
