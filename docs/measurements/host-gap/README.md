# The gap between launches, by decode path

Between two decode launches the card waits for the host. This run measures that wait on every
decode path of the engine, on `main` before any change, to say where it is worth removing.

**On the plain `K = 0` loops the card stands still for 0.45 to 0.53 ms between two steps
(2.7 to 6.4 % of the step). Where the next step is already enqueued while the current one runs
(dense greedy Qwen), it stands still for 0.18 ms.** The token callback and the stream write take
10 to 22 µs per token of that, which is 0.05 to 0.25 % of a step. A request served in a lane
already runs them on its own thread, and its device gap is no smaller. A path whose token the
host picks from the logits waits 1.1 to 1.2 ms. A step that was enqueued behind the end of an
answer costs one step (14.3 ms on the 64-layer hybrid model).

## Single stream

One server process per row, `--parallel 1`, a 32 to 43-token prompt, 256 generated tokens, greedy
and sampled (temperature 0.8, top-k 40, top-p 0.95, seed 2026). Medians of three timed rounds
after one warm-up. Each cell gives **greedy / sampled**.

| Model, decode path | Loop | Client tok/s | ms per launch (tokens per launch) | Device gap, median ms | Gap share of the time | Output handlers, µs per token |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B, `K = 0` | enqueue-ahead / plain | 67.69 / 65.39 | 14.77 / 15.29 | 0.184 / 0.486 | 1.2 % / 3.0 % | 19.0 / 19.0 |
| Qwen3.8-27B, DSpine | two flights | 107.76 / 100.76 | 18.49 (1.99) / 19.03 (1.92) | 0.197 / 0.097 | 0.9 % / 1.4 % | 10.4 / 10.5 |
| Qwen3.6-35B-A3B (routed MoE), `K = 0` | plain | 126.11 / 123.09 | 7.93 / 8.12 | 0.502 / 0.446 | 6.4 % / 5.7 % | 18.7 / 18.9 |
| Gemma 4 31B, `K = 0` | plain; the host samples | 52.18 / 50.33 | 19.17 / 19.87 | 0.510 / 1.188 | 2.7 % / 6.2 % | 21.3 / 17.4 |
| Inkling 2 Mini, `K = 0` | plain | 88.20 / 87.15 | 11.43 / 11.57 | 0.526 / 0.510 | 4.7 % / 4.4 % | 20.6 / 22.1 |
| Inkling 2 Mini, MTP | one flight | 92.10 / 80.93 | 17.75 (1.62) / 18.98 (1.53) | 0.329 / 0.287 | 3.7 % / 4.0 % | 15.3 / 16.3 |
| Qwen4-35B-A3B, `K = 0` | plain; the host samples | 147.21 / 131.61 | 3.68 (0.54) / 4.11 (0.54) | 0.340 / 1.131 | 5.2 % / 15.2 % | 16.8 / 16.6 |

- **ms per launch** and **tokens per launch** are the engine's own (`ms_per_step`, tokens over
  launches). The Qwen4 `K = 0` loop reports 0.54 tokens per launch: a token takes 6.79 / 7.60 ms.
- **Device gap**: from the last counter change of one launch to the first change of the next,
  as the flight recorder saw it (one pass over the card's sync counters every 40 to 73 µs).
  **Gap share** is the sum of those gaps over the time from the first to the last content chunk.
- **Output handlers**: the token callback plus the launch feed's writers, per generated token,
  from the server's `--verbose` lines ([docs/profiling.md](../../profiling.md)). On these rows
  they run on the engine's thread. The DSpine and MTP figures are from the supplementary run,
  whose binary also times the launch feed (that is where those loops write the chunk).
- The host's own clock around a `K = 0` launch: 0.04 to 0.05 ms from the moment a launch's token
  is on the host to the next launch call, which holds the callback, and 0.26 to 0.78 ms inside
  the launch call. The card's wait is mostly the submission of the next launch and the token's
  read-back. The callback is about 4 % of it.

The same binary with the enqueue-ahead loop switched off (`--k0-pipeline 0`) decodes greedy
Qwen3.8-27B at 66.09 tok/s with a device gap of 0.447 ms. The loop is worth 2.4 % there, from
0.26 ms less waiting per step.

## Lanes

`--parallel 2`, one stream and two streams at once. Throughput is the sum over the streams. The
handlers run on each request's own thread here (1 to 4 µs per token).

| Model, decode path | Streams | Client tok/s | ms per launch | Device gap, median ms | Gap share of the time |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B, `K = 0` | 1 | 65.96 / 65.27 | 15.16 / 15.32 | 0.446 / 0.448 | 3.0 % / 2.9 % |
| | 2 | 125.07 / 122.88 | 16.00 / 16.28 | 0.555 / 0.529 | 3.9 % / 3.9 % |
| Qwen3.6-35B-A3B, DFlash2 | 1 | 98.13 / 93.47 | 23.62 / 24.36 | 0.100 / 0.080 | 0.5 % / 0.5 % |
| | 2 | 118.93 / 102.99 | 42.02 / 44.22 | 0.155 / 0.098 | 2.3 % / 2.2 % |
| Gemma 4 31B, `K = 0` | 1 | 52.54 / 52.17 | 19.03 / 19.17 | 0.362 / 0.363 | 2.0 % / 1.9 % |
| | 2 | 94.82 / 93.60 | 21.10 / 21.36 | 0.367 / 0.388 | 2.2 % / 2.3 % |
| Inkling 2 Mini, `K = 0` | 1 | 81.77 / 80.70 | 12.33 / 12.49 | 1.459 / 1.433 | 11.7 % / 11.5 % |
| | 2 | 110.51 / 108.36 | 18.88 / 19.23 | 1.831 / 1.799 | 10.3 % / 9.9 % |
| Qwen4-35B-A3B, DFlash2 (greedy), `K = 0` (sampled) | 1 | 148.52 / 146.36 | 9.13 / 6.83 | 0.406 / 0.307 | 4.8 % / 4.7 % |
| | 2 | 234.88 / 231.03 | 11.96 / 8.65 | 0.584 / 0.352 | 7.9 % / 7.2 % |

The Qwen3.8-27B lane rows carry the plain loop's gap (0.45 ms) although their callback runs off
the engine's thread: moving the output elsewhere does not shorten the card's wait. The Inkling 2
lane loop waits 1.4 to 1.8 ms per launch, three times its single-stream loop.

## The end of an answer

A launch the runtime accepted runs to its end, so a step enqueued behind the one that yields the
end of the answer is waited for. A short question (71 greedy and 75 sampled tokens) on
Qwen3.8-27B:

| Loop | Last content chunk to the end of the stream | Whole request |
|---|---:|---:|
| Greedy, enqueue-ahead | 29.69 ms | 1,073.9 ms |
| Greedy, plain (`--k0-pipeline 0`) | 15.38 ms | 1,083.8 ms |
| Sampled, plain | 15.44 ms | 1,155.1 ms |

The plain loop's 15.4 ms is the step that yields the end-of-sequence token. The enqueue-ahead
loop adds 14.3 ms, one step. At 71 tokens the request still ends 10 ms sooner than on the plain
loop: 0.36 ms saved per token pays for the extra step from about 40 tokens on.

## What this says about the paths

- **Output off the engine's thread.** The handlers take 10 to 22 µs of a 3.7 to 19.9 ms launch
  on a single-stream request, and nothing on a lane request. Moving them saves at most 0.25 %.
- **Enqueue-ahead for the plain loops.** Bringing 0.45 to 0.53 ms down to the 0.18 ms of the
  loop that exists is worth about 0.3 ms per step: 2 % on sampled Qwen3.8-27B, 3 to 4 % on the
  routed MoE model, 3 % on Inkling 2, 1.7 % on greedy Gemma 4. It costs one step at the end of
  an answer.
- **Host sampling.** Sampled Gemma 4 and sampled Qwen4 read the logits back and pick on the
  host: 1.1 to 1.2 ms per token, 15 % of a Qwen4 step. Their steps cannot be enqueued ahead until
  the card samples for them.

## Memory

Planned HBM by category and the host's memory, per process. The card had 95.06 of 95.11 GiB free
at each start. Host RSS is the server's while serving. The peak is the load (weight packing).
The host had 82.7 to 83.7 GiB available while each server ran.

| Row | HBM plan, GiB | weights | KV | state | scratch | other | HBM left free, GiB | Largest context loaded | Host peak RSS, GiB | Host RSS, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q38-k0-p1` | 34.85 | 27.48 | 0.50 | 1.46 | 0.34 | 5.07 | 60.21 | 8,192 | 2.1 | 1.0 |
| `q38-dspine-p1` | 44.07 | 31.77 | 0.66 | 5.84 | 0.34 | 5.46 | 50.99 | 8,192 | 13.2 | 1.3 |
| `q38-k0-p2` | 37.13 | 27.48 | 1.00 | 2.92 | 0.34 | 5.39 | 57.93 | 8,192 | 4.6 | 1.2 |
| `q36-k0-p1` | 49.09 | 43.21 | 0.16 | 0.61 | 0.03 | 5.08 | 45.97 | 8,192 | 27.4 | 1.0 |
| `q36-df2-p2` | 51.55 | 44.39 | 0.47 | 1.30 | 0.03 | 5.37 | 43.51 | 8,192 | 34.0 | 1.7 |
| `g431-k0-p1` | 36.39 | 29.95 | 1.25 | 1.56 | 0.95 | 2.68 | 58.67 | 16,384 | 28.3 | 1.0 |
| `g431-k0-p2` | 39.20 | 29.95 | 2.50 | 3.12 | 0.95 | 2.68 | 55.86 | 16,384 | 59.4 | 1.1 |
| `ik2-k0-p1` | 26.18 | 18.95 | 0.50 | 0.93 | 0.40 | 5.40 | 68.88 | 16,384 | 19.1 | 0.9 |
| `ik2-mtp-p1` | 27.06 | 19.64 | 0.58 | 0.95 | 0.40 | 5.50 | 68.00 | 16,384 | 19.6 | 0.9 |
| `ik2-k0-p2` | 27.61 | 18.95 | 1.00 | 1.86 | 0.40 | 5.40 | 67.45 | 16,384 | 19.2 | 1.1 |
| `q4-k0-p1` | 74.26 | 65.51 | 5.60 | 0.18 | 0.00 | 2.96 | 20.80 | 253,952 | 60.5 | 1.8 |
| `q4-df2-p2` | 81.86 | 66.88 | 11.42 | 0.53 | 0.00 | 3.03 | 13.20 | 253,952 | 69.4 | 2.0 |

## Method

Card measurements (tier A) on one HL-225, driver 1.24.2, engine `main` at 86ae8273 with the
`--verbose` timing lines of this change (they decide nothing: the token streams are those of
`main`). Binary SHA-256 `55d580ff6ab11dbce99600b772d56e71f77ce09001197663d36c24b7f0491617`;
supplementary run `4050d4bfe27266f515c7299a0cbf2893b672abea8b11b9a1c1e3bbfc24ce7ab2`, which also
times the launch feed.

| Row prefix | Model and precision | Context | Prefill of the prompt |
|---|---|---:|---:|
| `q38` | Qwen3.8-27B, FP8 weights per output channel, BF16 KV, F32 recurrent state; DSpine-b16 drafter with FP8 layers and readout, adaptive width | 8,192 | 21.9 ms |
| `q36` | Qwen3.6-35B-A3B, FP8 weights, routed MoE with packed experts (40 GiB cap), BF16 KV; DFlash2 drafter, draft vocabulary 98,304 | 8,192 | 141 ms |
| `g431` | Gemma 4 31B, FP8 weights per output channel, BF16 KV | 16,384 | 24.5 ms |
| `ik2` | Inkling 2 Mini, BF16 weights and KV, on-card sampler; MTP block drafter | 16,384 | 317 ms |
| `q4` | Qwen4-35B-A3B, BF16 weights, routed MoE, vision on the host; DFlash2 drafter without the MTP gate | 253,952 | 76 ms |

Every server ran with the communication layer off, a 16 MiB recipe ring and a 20 MiB firmware
pool, stock firmware, the flight recorder at `--flight-recorder-sleep-us 0` (one host core),
no prefix or host cache, and recipes compiled on demand. The suffix of a row names the decode
path (`k0`, `dspine`, `df2`, `mtp`) and the lanes (`p1`, `p2`).

```sh
ENABLE_EXPERIMENTAL_FLAGS=true INIT_HCCL_ON_ACQUIRE=false HBM_GLOBAL_MEM_SIZE_MEGAS=16 \
gaudium --no-comm-layer --flight-recorder "$RUN/$LABEL.fr.bin" --flight-recorder-sleep-us 0 \
  --serve --host 127.0.0.1 --port 18289 --kernels "$KERNELS" --cache-dir "$RECIPES" \
  --prepare-recipes on-demand --cache-ram 0 --verbose \
  --model "$ID=$MODEL" --max-ctx "$CTX" --parallel "$LANES" 2> "$RUN/$LABEL.server.log"

python3 tools/bench/host_gap.py http://127.0.0.1:18289 "$ID" "$RUN/runs.jsonl" \
  --label "$LABEL" --concurrency 1 --repeats 3 --max-tokens 256
python3 tools/bench/host_gap_report.py "$RUN" --csv summary.csv --gaps device-gaps.csv
```

The client sends one warm-up and three timed rounds per sampling mode, with `cache_prompt` off
and thinking off, and keeps every request's token ids. It reads the engine's `profile` block
after each round. The report takes the launches of a round from the recorder file by the wall
clock of the round's first and last content chunk. `--short` asks the short question of the
table above.

Three rounds per cell resolve differences of about 0.2 %: the rounds of a cell differ by 0.1 %
or less, and the two runs of the same DSpine row agree to 0.01 %. Slow clients, TLS and network
latency are outside this run (loopback, plain HTTP).

[Per-row medians](summary.csv) · [Device gap histograms](device-gaps.csv) ·
[Supplementary rows](supplement.csv)
