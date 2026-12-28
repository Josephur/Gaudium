# Verified suffix proposals for Qwen4 Direct DFlash2

Single-lane Qwen4 Direct DFlash2 uses prompt lookup by default. Set
`GAUDIUM_DIRECT_PROMPT_LOOKUP=0` before starting the server to disable it.
The minimum suffix length defaults to five. Values from four through 32
set a floor that the adaptive policy can raise. The old Cargo feature
`q4-direct-lookup` is retained for compatibility. K=0, DFusion and the
separate joint batch runner keep their own paths. The method label
`dflash2+lookup` means lookup is available on that request. The draft and
acceptance counts combine both sources.

The target and drafter already have programs for the loaded context.
The old restriction to one 4,096-position KV chunk came from host checks.
Both proposal and verification now use the lane's loaded limit. At the end
of a lane the verifier replays one row if a full block would cross that limit.

Each request indexes its committed prompt, including any restored prefix,
and appends only verified tokens. The shared suffix index can also search
line-number-stripped code from the same request. Those extra tokens never
advance the live cursor. Masked picture positions and the boundary of the
extra text break a match. A proposed continuation that reaches either
falls back to DFlash2.

A matching four-token
suffix starts a bounded backward search of up to 128 prior occurrences
with at most 32 tokens compared per occurrence. A hit supplies an anchor
plus 1, 3 or 7 candidate tokens, constrained by the position, configured
width and remaining reply. The drafter still updates its context from
committed rows. A context-only step produces no confidence scores to read.
Each token still passes target verification with the request's sampler and
stop policy. A partial match commits the accepted prefix and target token.
Rejected proposals and padded prompt tails stay out of the index.

## Longer contexts

Qwen4-35B-A3B `c93e56b8`, one HL-225, Direct, B=1, FP8-all,
BF16 KV and BF16 DFlash2 `cb9d9b21`, FP32 recurrent state, vision
budget 4,096, loaded for 262,144 positions. Each request starts fresh.
The first output ID belongs to prefill. All 447 subsequent IDs count
toward decode, including each verifier step's target token. Accepted/step
counts only accepted drafts. Wall throughput includes prefill and all
448 output IDs. Each pair below gives ordinary DFlash2 followed by
DFlash2 with lookup. Rates use summed durations. HBM is the mean of
the engine's decode estimates from two of twelve memory controllers.

The 8,192, 32,768 and 131,072 prompts ran on/off/off/on with separate
loads of the same build. The 65,536 and 250,000 prompts ran once per
arm, on then off. The edit removes a line-number gutter and changes a
factor. The copy changes two configuration values. The prose control
retrieves three codes near the start, middle and end before writing
a story. The output cap tests a prefix of each requested document.

| Input | Task | TTFT s | Prefill tok/s | Decode tok/s | Wall tok/s | ms/step | Accepted/step | HBM GB/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | edit | 1.191 / 1.201 | 6887 / 6827 | 418.55 / 540.88 | 197.86 / 220.57 | 10.680 / 11.019 | 3.470 / 4.960 | 937.4 / 930.9 |
| 8,192 | copy | 1.189 / 1.190 | 6894 / 6888 | 375.46 / 697.57 | 188.00 / 244.24 | 10.536 / 10.680 | 2.956 / 6.450 | 944.1 / 910.6 |
| 8,192 | prose | 1.213 / 1.277 | 6757 / 6419 | 185.43 / 186.56 | 123.47 / 121.79 | 8.429 / 8.619 | 0.563 / 0.608 | 877.2 / 861.0 |
| 32,768 | edit | 4.576 / 4.669 | 7163 / 7020 | 417.49 / 510.67 | 79.26 / 80.70 | 10.707 / 11.222 | 3.470 / 4.731 | 943.2 / 936.5 |
| 32,768 | copy | 4.593 / 4.625 | 7137 / 7086 | 355.48 / 671.76 | 76.50 / 84.59 | 10.567 / 11.090 | 2.756 / 6.450 | 941.2 / 918.1 |
| 32,768 | prose | 4.632 / 4.661 | 7075 / 7031 | 200.72 / 202.56 | 65.20 / 65.13 | 8.565 / 8.654 | 0.719 / 0.753 | 875.5 / 868.8 |
| 65,536 | edit | 10.397 / 10.442 | 6304 / 6277 | 398.97 / 506.71 | 38.87 / 39.52 | 10.878 / 11.457 | 3.340 / 4.805 | 941.5 / 930.1 |
| 65,536 | copy | 10.422 / 10.463 | 6289 / 6265 | 369.34 / 645.68 | 38.47 / 40.12 | 10.903 / 11.538 | 3.027 / 6.450 | 932.6 / 890.8 |
| 65,536 | prose | 10.470 / 10.453 | 6260 / 6270 | 176.65 / 183.33 | 34.40 / 34.70 | 8.786 / 8.615 | 0.552 / 0.580 | 856.9 / 874.7 |
| 131,072 | edit | 22.553 / 22.485 | 5812 / 5830 | 378.72 / 490.43 | 18.86 / 19.13 | 11.686 / 11.993 | 3.426 / 4.882 | 881.3 / 889.3 |
| 131,072 | copy | 22.606 / 22.311 | 5799 / 5875 | 325.45 / 613.62 | 18.67 / 19.43 | 11.739 / 11.942 | 2.821 / 6.328 | 866.5 / 884.1 |
| 131,072 | prose | 22.724 / 22.753 | 5768 / 5761 | 172.80 / 178.60 | 17.68 / 17.71 | 9.271 / 9.168 | 0.602 / 0.637 | 807.2 / 818.0 |
| 250,000 | edit | 47.063 / 47.009 | 5313 / 5318 | 376.21 / 476.02 | 9.28 / 9.34 | 12.776 / 13.226 | 3.806 / 5.296 | 846.4 / 836.5 |
| 250,000 | copy | 47.022 / 46.962 | 5317 / 5324 | 313.55 / 575.13 | 9.24 / 9.38 | 12.290 / 12.741 | 2.853 / 6.328 | 826.8 / 833.7 |
| 250,000 | prose | 47.036 / 47.181 | 5315 / 5299 | 155.50 / 157.17 | 8.96 / 8.94 | 9.745 / 9.773 | 0.515 / 0.536 | 770.9 / 771.0 |

Every one of the 48 measured replies matched its corresponding uncached
K=0 reference in all 448 IDs and the finish reason. All 15 retrieval
codes were present in order. Separate comparisons matched K=0 for
sampling with a fixed seed, penalties, a JSON schema, stop strings,
recovery after cancellation, prefix reuse (8,064 cached tokens) and text
beside an image. The device plan stayed at 53,348,085,760 bytes.
Each of six loads reported engine progress and drained cleanly.

Across the edit and copy requests, accepted drafts per step rose from
3.15 to 5.57. The mean host time waiting for the drafter fell from
1.23 to 0.56 ms per step. Verification cost more per step, but fewer
steps were needed. Decode rose from 372 to 568 tokens/s. Including
prefill, output rose from 28.94 to 29.79 tokens/s. Prose decode rose
from 180 to 183 tokens/s. Prose wall throughput rounded to 26.61 tokens/s
in both arms, down 0.01% overall and 1.35% at 8,192. The small number
of loads limits conclusions about differences this small.

## Original 4,096-position card screen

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

## Original 4,096-position sampling and cancellation checks

A separate loopback run checked eleven pairs against same-seed K=0.
All 1,201 IDs and stop reasons matched. Nine pairs used adaptive sampled
DFlash2 with lookup. Per-step instrumentation counted 104 actual lookup
steps on those pairs, before cancellation and recovery. The logprob
and penalty requests ran through the full K=0 path. Changes to the high seed bits
and penalties changed a control output. All 32 logprob rows matched.
The two fixed-width sampled aliases returned HTTP 400. A cancelled
nine-token prefix was exact, followed by a successful 214-token replay.
These results cover the 4K single-lane path only.
