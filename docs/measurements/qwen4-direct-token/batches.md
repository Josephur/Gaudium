# Choosing a lane count for a closed Qwen4 batch

For a queue of 72 varied requests with natural stopping, **16 lanes
finished first**. At 32 lanes the 95th percentile time to a first
prediction was about one second shorter. For 64 equal-length jobs,
64 lanes finished first and sustained 404.50 output tokens/s. Eight
lanes delivered the fastest streams after admission on all three
workloads.

These are individual tier A runs on one HL-225. Qwen4-35B-A3B Direct
used BF16 embeddings, dense projections, routed experts, head and KV,
FP32 recurrent state, 4,096 positions per lane and no drafter.
Every active lane advanced one real position on each step. The last
prompt position produced the first output. Each subsequent decoding
step committed one token per decoding lane. The 16-lane tests ran
the native 16-row program. The other widths used the grouped batch
capacity change. All used the published SDK and Reports firmware.

## Variable lengths with natural stops

The same 36 coding, math, structured output and tool prompts appeared
twice in different orders. Inputs spanned 45 to 556 tokens. Each run
processed 13,626 input tokens and generated 3,554 tokens. All output
IDs and stop flags matched greedy single-lane controls, including
68 EOS stops and four length limits. Identity preserves errors
already present in those controls.

| Lanes | Wall (s) | Output/s | Mean active | ms/step | Decode/s per lane | TTFT from admission (s) | First from start p50 (s) | First from start p95 (s) | Plan (GiB) | Host RSS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 50.44 | 70.46 | 6.7 | 19.89 | 48.55 | 2.31 | 23.18–23.24 | 43.22–43.87 | 68.39 | 1,200.0 |
| 16 | 47.35 | 75.06 | 11.8 | 32.79 | 28.97 | 3.81 | 19.41–19.55 | 39.08–39.23 | 71.23 | 1,222.8 |
| 32 | 51.17 | 69.46 | 18.1 | 54.15 | 17.99 | 6.24 | 14.28–14.35 | 38.04–38.22 | 76.91 | 1,273.3 |
| 64 | 64.16 | 55.39 | 24.2 | 90.75 | 10.73 | 10.68 | 11.06–11.10 | 50.86–50.93 | 87.63 | 1,310.5 |

Pooled input tokens per lane-second were 49.03, 29.29, 17.95, 10.65, in
ascending lane count. At 64 lanes the final 98 steps served just
one request. This explains why a shorter median queue wait can
coexist with a longer time to finish the batch.

## Fixed lengths

Each of 64 distinct inputs had 64 prompt and 96 output tokens.
Greedy decoding ignored EOS. All 6,144 output IDs and 64 stops
matched the eight-lane run.

| Lanes | Wall (s) | Output/s | Mean active | ms/step | Decode/s per lane | TTFT from admission (s) | First from start p50 (s) | First from start p95 (s) | Plan (GiB) | Host RSS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 27.22 | 225.70 | 8.0 | 21.40 | 41.64 | 1.08 | 13.38–13.39 | 25.04–25.05 | 68.39 | 1,193.1 |
| 16 | 20.05 | 306.46 | 16.0 | 31.52 | 29.73 | 1.78 | 9.37–9.38 | 16.84–16.85 | 71.23 | 1,216.7 |
| 32 | 18.11 | 339.19 | 32.0 | 56.96 | 16.71 | 3.29 | 7.91–7.92 | 12.46–12.47 | 76.91 | 1,262.2 |
| 64 | 15.19 | 404.50 | 64.0 | 95.53 | 10.18 | 5.69 | 5.85–5.86 | 5.85–5.86 | 87.63 | 1,303.5 |

Pooled input tokens per lane-second were 58.10, 35.98, 19.46, 11.25.
Every lane remained occupied until the last step.

## Seeded sampling and refills

This run used 81 distinct inputs of 9 to 58 tokens, temperature 0.7,
top-k 32, top-p 0.9, seed 8842 and EOS disabled. The 8- and 64-lane
runs matched all 1,650 generated tokens and 81 length limits on
3,489 input tokens. Pooled input rates were 38.11 and 10.59
tokens per lane-second.

| Lanes | Wall (s) | Output/s | Mean active | ms/step | Decode/s per lane | TTFT from admission (s) | First from start p50 (s) | First from start p95 (s) | Plan (GiB) | Host RSS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 17.67 | 93.36 | 7.8 | 27.40 | 33.97 | 1.18 | 9.59–9.66 | 16.97–17.08 | 68.39 | 1,193.3 |
| 64 | 9.63 | 171.28 | 52.7 | 100.34 | 9.18 | 4.45 | 5.03–5.04 | 8.88–8.89 | 87.63 | 1,300.2 |

## Reading the timings

The [offline checker](../../../tools/quality/sixlet/README.md) replays
the FIFO queue from the submitted order. Wall time starts after loading
and prompt parsing, before the first admission. Output/s includes
prefill and decode. The admission column measures median time from
assignment to the lane's first prediction. The two batch-start columns
also count waiting for a free lane. Their bounds come from printed
clock precision and event order. They do not describe run-to-run
variation. HTTP delivery and card scheduling are outside these clocks.

Per-lane prefill divides input count by summed admission-to-first
times. Per-lane decode divides subsequent tokens by summed lane
decode times. Simultaneous lanes contribute overlapping intervals to
both denominators. Physical HBM traffic was unavailable for these runs.

## Planned memory by lane count

| Lanes | Weights (GiB) | KV (GiB) | Recurrent (GiB) | Scratch (MiB) |
|---:|---:|---:|---:|---:|
| 8 | 65.28 | 0.81 | 1.66 | 310.7 |
| 16 | 65.28 | 1.54 | 3.14 | 621.0 |
| 32 | 65.28 | 2.98 | 6.10 | 1242.0 |
| 64 | 65.28 | 5.87 | 12.01 | 1824.0 |

The plan column in each results table includes staging and alignment.
Allow another 160 MiB for the runtime reserve. The host column is
peak resident memory of the measured process.
