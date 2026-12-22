# Qwen4 Direct batch capacity

The grouped expert publisher uses lists of 64 slots. Each slot holds eight
rows. A 16-row step needs two lists, a 32-row step needs four and a 64-row step needs five. The
batched planner now reserves exactly those gather, projection, activation
and output views. Model weights, cache precision and the routed operations
are unchanged. Tests bind both parities at every layer, check alignment and
disjoint storage, and reject references past the last list.

## Memory admission

One HL-225, Qwen4-35B-A3B Direct, 4,096 positions per lane. The target
uses BF16 for the dense, routed, embedding, head and KV tensors, with FP32
GDN accumulation. All paths use the existing SDK and Reports MME firmware.

| Lanes | Previous plan with reserve | Current plan with reserve | Routed and other scratch | KV | Recurrent | Free command pages |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 68.55 GiB | 68.55 GiB | 310.7 MiB | 0.81 GiB | 1.66 GiB | 14,125 |
| 16 | 79.65 GiB | 71.39 GiB | 621 MiB | 1.54 GiB | 3.14 GiB | 12,681 |
| 32 | 79.65 GiB | 77.07 GiB | 1,242 MiB | 2.98 GiB | 6.10 GiB | 9,607 |
| 64 | 95.31 GiB | 87.79 GiB | 1,824 MiB | 5.87 GiB | 12.01 GiB | 5,915 |

The plan also counts 65.28 GiB of weights, staging, step I/O and 160 MiB
of reserve. The prior 64-lane plan exceeded the 93 GiB admission budget
and was refused before opening the device. The new plan ran ten sequential
sections per step. Its 30,275 matrix descriptors use 121,100 bytes of the
131,072-byte route allocation. Both parities use the same route offsets.
Extending the context still requires a fresh admission check.

## Throughput and latency

One standalone JSONL batch per width. The same 64 distinct 64-token
prompts generated 96 tokens each. Per-request reply limits took precedence
over the CLI default. Greedy K=0 commits one token per decoding lane per
step. EOS stopping was disabled to keep the workload constant. There
were no prefix hits. The order of completion can vary, so comparisons
use request IDs. Each larger run matched the eight-lane control on all
6,144 generated IDs and all 64 length stops.

| Lanes | Wall s | Output/s | Decode/s per active lane | First group TTFT s | First group prefill/s | Mean ms/step | HBM GiB | Peak host KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 27.222 | 225.7 | 41.64 | 1.264 | 405 | 21.40 | 68.39 | 1,221,740 |
| 16 | 20.048 | 306.5 | 29.73 | 1.780 | 575 | 31.52 | 71.23 | 1,245,928 |
| 32 | 18.114 | 339.2 | 16.71 | 3.290 | 623 | 56.96 | 76.91 | 1,292,536 |
| 64 | 15.189 | 404.5 | 10.18 | 5.687 | 720 | 95.53 | 87.63 | 1,334,824 |

Wall time covers batch execution including prompt processing, output
and lane reuse, excluding queue wait and model loading. Active-lane
decode divides tokens after the first by the sum of lane decode times.
First-group prefill divides the initially admitted tokens by that group's
median time to first token. Mean step time also includes prompt steps.
HBM in the timing table excludes reserve. Physical HBM transfer counters
were unavailable. The step timing and concurrency comparisons do not
measure a speed change at fixed width.

At 64 lanes this workload finished in 56% of the time needed at eight
lanes. The first group waited longer and individual responses streamed
more slowly. Choose a smaller batch when first response or streaming
latency matters. Fixed lengths cannot test natural stops or sampling.

## Sixteen-row dispatch

Nine through sixteen lanes now use a 16-row program. Previously they
allocated 32 rows. For 16 real lanes the new step reduces the number of
sequential sections from six to three and the number of routed lists per
projection from four to two. A layer makes at most 128 assignments. Even
if each assignment needs its own slot, two lists suffice. Both program
widths keep one independent recurrent state and KV cursor per active lane.

The fixed-width comparison used 16 distinct prompts of 40 to 130 tokens
and 160 generated tokens per prompt, with the same precision and stopping
policy as above. Both runs used host timing and a single queue capture
at step 120. All 2,560 IDs and all length stops matched.

| Metric | 32 rows | 16 rows |
|---|---:|---:|
| Execution, 289 steps | 16.188 s | 11.987 s |
| Overall output/s | 158.1 | 213.6 |
| Median first token | 4.44 s | 3.15 s |
| All lanes decoding, aggregate tokens/s | 278.4 | 408.5 |
| Median step | 56.53 ms | 33.89 ms |
| 95th percentile step | 67.62 ms | 79.35 ms |
| Median input preparation | 2.81 ms | 2.62 ms |
| Median runtime | 53.72 ms | 31.25 ms |
| Median drain inside runtime | 51.40 ms | 29.85 ms |
| Median gap inside runtime | 0.267 ms | 0.178 ms |
| Logical matrix inputs | 32.65 GB | 27.20 GB |
| Median logical input rate | 576.6 GB/s | 797.3 GB/s |
| Share of 2,450 GB/s | 23.5% | 32.5% |
| Peak host KiB | 1,305,584 | 1,243,980 |

Step statistics cover the 73 launches at steps 131 through 203 when all
lanes were decoding. All timings include the input pauses. Runtime fell
on every such step, yet eight 16-row steps spent 45 to 60 ms preparing
input. This accounts for the larger 95th percentile. The logical estimate
counts each non-routed B operand view and 3 MiB per active routed matrix
descriptor. Medians were computed separately.

The earlier queue sample includes prompt work. Queue intervals include
dependency waits. For the 32-row program the 51.632 ms span comprised
0.926 ms uncovered, 0.389 ms MME alone, 10.521 ms TPC alone and
39.797 ms with both queues outstanding. For 16 rows the 30.029 ms span
comprised 0.547 ms uncovered, 0.195 ms MME alone, 2.955 ms TPC alone
and 26.333 ms with both outstanding.
