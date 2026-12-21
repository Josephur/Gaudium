# Verified suffix proposals for Qwen4 Direct DFlash2

Use the opt-in Cargo feature `q4-direct-lookup` on a single-lane Qwen4
Direct DFlash2 build. The default build leaves the proposer off. It has no
effect on K=0, other engines or the separate batch runner. Look for
`dflash2+lookup` in method telemetry. That label means the feature was
enabled. The usual draft and acceptance counts combine both sources.

Each request indexes only its own committed IDs. A matching four-token
suffix starts a bounded backward search of up to 128 prior occurrences
with at most 32 tokens compared per occurrence. A hit supplies an anchor
plus 1, 3 or 7 candidate tokens, constrained by the position, configured
width and remaining reply. The drafter still updates its context from
committed rows. A context-only step produces no confidence scores to read.
Each token still passes target verification with the request's sampler and
stop policy. A partial match commits the accepted prefix and target token.
Rejected proposals and padded prompt tails stay out of the index.

## Card screen

One HL-225, Qwen4-35B-A3B Direct, BF16 target and DFlash2, BF16 head and
KV, FP32 recurrent state, B=1, 4,096 positions, 3,968 served positions.
The greedy runs used adaptive K=1/3/7, EOS enabled, up to 320 tokens and
uncached inputs. The 3,917-token input left only 51 reply positions.
Each pair used identical inputs. A measurement build alternated the
first arm within one process. The two warmup pairs were checked and
excluded from timings. A separate unmodified K=0 run supplied the exact
reference for all seven prompts. All 5,560 output IDs per arm and all
30 stops matched. The copy, edit and ordered JSON goals passed.

| Workload | Arm | Prompts | Mean TTFT ms | Input tok/s | ms/cycle | AL | Decode tok/s | Output tok/s incl. prefill |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Copy and edit | DFlash2 | 16 | 288.88 | 1112.1 | 11.905 | 2.923 | 245.57 | 186.38 |
| Copy and edit | Lookup | 16 | 286.47 | 1121.4 | 12.801 | 7.073 | 552.50 | 322.33 |
| Integer series | DFlash2 | 8 | 107.05 | 952.8 | 13.645 | 6.618 | 484.99 | 395.81 |
| Integer series | Lookup | 8 | 101.59 | 1004.1 | 13.453 | 6.618 | 491.91 | 404.30 |
| Near limit | DFlash2 | 4 | 3224.50 | 1214.8 | 12.508 | 3.133 | 250.50 | 14.07 |
| Near limit | Lookup | 4 | 3348.10 | 1169.9 | 14.106 | 5.222 | 370.22 | 13.81 |

The first generated token belongs to prefill. AL includes the target
token. Rates use summed durations and exclude process startup and loading.
The median paired decode speedup for copy and edit was 2.22×, with 16
wins in 16 comparisons. The series used identical launch counts and
a median speedup of 1.00×. Near the limit prefill dominated the reply.
The extra host index requires no additional device allocation. The
device plan was 79.43 GiB, including 66.39 GiB weights, 0.09 GiB KV,
0.87 GiB state, 11.95 GiB scratch and 0.13 GiB other. Peak process RSS
was 2,329,188 KiB. This run had no physical HBM bandwidth counters.

## Sampled and cancelled requests

A separate loopback run checked eleven pairs against same-seed K=0.
All 1,201 IDs and stop reasons matched. Nine pairs used adaptive sampled
DFlash2 with lookup. Per-step instrumentation counted 104 actual lookup
steps on those pairs, before cancellation and recovery. The logprob
and penalty requests ran through the full K=0 path. Changes to the high seed bits
and penalties changed a control output. All 32 logprob rows matched.
The two fixed-width sampled aliases returned HTTP 400. A cancelled
nine-token prefix was exact, followed by a successful 214-token replay.
These results cover the 4K single-lane path only.
