# DFusion on one Gaudi 2

These [DFusion](../../dfusion.md) screens measure passive collection overhead, test
whether a small learned drafter can speed up a repeated task and exercise resizing
and recovery. All jobs used one lane, separate uncached requests and a 64 MiB host
learning budget. The context allocation was 4,096 tokens unless otherwise stated.
Training added no HBM reservation or NIC workload. Speculative verification has its
own memory plan. The target verifier determined the output in every run.

See the [Direct model checks](direct.md) for Qwen3.8, Qwen4 and Muse Glimmer,
including target-only startup, checkpoint compatibility and vision.
The [Direct passive measurements](passive.md) compare reply times with and
without learning on all eight profiles and check the five streaming APIs.

## Passive learning on Direct DSpine

Qwen3.8-27B with FP8 weights and FP8 DSpine, BF16 head and KV, FP32 recurrent state,
K=7, no prefix cache. A warm HTTP server alternated four pairs per prompt in AB, BA,
AB, BA order. A bypass request kept ordinary DSpine and opted out of DFusion.
The other request enabled passive learning at the default 1% budget. No learned
head had been promoted. Each request generated 224 tokens greedily.

| Request | Median wall ms | Client tok/s | Engine E2E tok/s | Decode tok/s | ms/step | AL | Accepted / proposed | Prefill ms | Prefill tok/s | Logical GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code, bypass | 655.46 | 341.74 | 342.09 | 356.63 | 18.473 | 6.559 | 189 / 238 | 26.715 | 1,460 | 1,597 (65.2%) |
| Code, passive | 656.22 | 341.35 | 341.71 | 356.21 | 18.495 | 6.559 | 189 / 238 | 26.700 | 1,460 | 1,595 (65.1%) |
| Prose, bypass | 1,962.42 | 114.14 | 114.18 | 115.75 | 18.256 | 2.104 | 117 / 742 | 26.590 | 1,429 | 1,616 (66.0%) |
| Prose, passive | 1,965.44 | 113.97 | 114.01 | 115.57 | 18.285 | 2.104 | 117 / 742 | 26.595 | 1,429 | 1,613 (65.9%) |

The ratio of median client times gives an increase of **0.115% for code** and
**0.154% for prose**. Four pairs are too few for a general latency guarantee.
A deployed head needs candidate scores on every speculative step. These numbers
measure the passive collection path only. The resident allocation including SDK
reservations was 34.38 GiB. Peak process RSS was 31,144,716 KiB.

The 39-token code prompt requested a Rust function merging sorted arrays and tests.
The 38-token prose prompt requested four paragraphs about a submerged city. Assistant
messages matched K=0 in every pair and on a separate seeded code sample. A separate
CLI test on the same model compared all 192 token IDs with K=0, both greedy and at
temperature 0.65, top-k 40, top-p 0.9, min-p 0, seed 91234. Both matched.

The server resumed a 172-example checkpoint, collected live responses, switched to
idle and autonomous modes, and saved at 1,632 examples. Of these, 1,419 had a label
in the shortlist and 213 missed. An early six-prompt validation suite measured
**42.26% → 43.06%** on code and **15.43% → 14.59%** on prose. The prose regression
prevented promotion. The suite has since gained more varied programming exercises.

A foreground request arriving during validation returned 64 tokens in 260.0 ms
including 26.69 ms of prefill and 220.81 ms of decode. The remaining 12.5 ms includes
HTTP, scheduling and interruption. It does not isolate cancellation latency.
Paused collection, manual save, freeze, bypass and clean server shutdown were exercised.

### Resuming and resizing a Direct draft head

A second server run used the isolated Direct worker with the same model and
precision settings, both prompt and assistant sources, and a 512-example evaluation
interval. The first response contributed 14 examples. Idle replay of the prompt
brought the count to 27 before synthetic lessons started. Switching from idle to
all three modes, then pausing, freezing and reopening the file preserved progress.
Both code and prose matched the K=0 responses in greedy and seeded sampling tests.

With an open rank lock, aggressive growth and a ceiling of 16, the learner grew
from rank 8 to 16 after two trials. After four trials and 19 synthetic lessons it
stopped at the limit. Of 2,048 labels, 1,654 were in the shortlist and 394 missed.
The new suite measured 50.34% acceptance for code and 15.43% for prose on both
the original and candidate, short of the 80% and 30% goals. The slower candidate
was rejected. **The original DSpine remained in use.**

One foreground code request interrupted validation and returned the same 96 tokens
as its baseline. Client wall time was 329.96 ms (291.0 tok/s), engine E2E 307.6 tok/s,
prefill 26.08 ms (1,496 tok/s), decode 285.99 ms (335.68 tok/s), 17.87 ms/step,
AL 5.938, 79/112 accepted and about 1,650 logical GB/s (67.4%). The HBM plan
was 34.38 GiB and peak process RSS 31,074,484 KiB. The background jobs took
81.36 seconds. Their 5.16 Wh estimate used the higher of two sensor readings
per job and includes other card activity.

### Checking labels and acceptance at BF16

The Direct BF16 test used Qwen3.8-27B with BF16 weights, DSpine, head and KV,
FP32 recurrent state and K=7. The 38-token prompt requested a Rust merge function
with tests. The HBM allocation was 57.05 GiB and peak process RSS was 9,479,976 KiB.
The two CLI requests matched all 192 K=0 token IDs with the same sampling settings
as above. The original drafter supplied the proposals throughout.

| Request | Decode tok/s | Engine E2E tok/s | ms/step | AL | Accepted / proposed | Prefill ms | Prefill tok/s | Logical GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy, K=0 | 41.69 | 41.59 | 23.98 | 1.000 | — | 35.8 | ~1,061 | 2,138 (87.2%) |
| Greedy, DSpine | 261.18 | 250.29 | 28.13 | 7.346 | 165 / 182 | 35.8 | 1,061 | 1,988 (81.2%) |
| Sampled, K=0 | 41.38 | 41.28 | 24.17 | 1.000 | — | 35.8 | ~1,061 | 2,121 (86.6%) |
| Sampled, DSpine | 257.71 | 247.04 | 28.51 | 7.346 | 165 / 182 | 36.1 | 1,054 | 1,962 (80.1%) |

Both sources and all modes were enabled. The detector identified two Rust
responses and attributed 330/364 accepted proposals to code (90.66%).
On the six held-out prompts, automatic labels agreed with all three code labels
and all three prose labels. These are small, deliberately clear examples.
The held-out acceptance rates were **55.91% for code** and **14.19% for prose**
for both the original and candidate. The live Rust result alone would have
given a misleading impression that the 80% coding goal was met.

With a rank ceiling of 8, aggressive growth and checks every 512 examples,
the learner stopped at its limit after ten lessons and two trials. The
shortlist contained 840 of the 1,024 labels. It dropped no samples and used
64.33 seconds of background generation. The original retained its lead in
both categories (4.02× and 1.70× K=0 wall speed versus 4.00× and 1.69×).

## Wave DFlash2 on the same 27B target

Qwen3.8-27B Wave with FP8 weights, BF16 head, KV and DFlash2, FP32 recurrent
state and K=7. The draft readout used 98,304 of 248,320 rows. The HBM plan
totaled 35.53 GiB, including 4.53 GiB of draft weights. Peak process RSS was
31,331,040 KiB. This CLI run used a 56-token prompt for the JSON schema below,
192 output tokens and the same seeded sampling settings as the Direct run.

| Request | Decode tok/s | Engine E2E tok/s | ms/step | AL | Accepted / proposed | Prefill ms | Prefill tok/s | Logical GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy, K=0 | 66.01 | 65.82 | 15.15 | 1.000 | — | 23.4 | ~2,393 | 1,778 (72.6%) |
| Greedy, DFlash2 | 407.70 | 390.56 | 18.74 | 7.640 | 169 / 175 | 23.1 | 2,426 | 1,683 (68.7%) |
| Sampled, K=0 | 65.61 | 65.44 | 15.24 | 1.000 | — | 23.2 | ~2,414 | 1,767 (72.1%) |
| Sampled, DFlash2 | 402.62 | 385.85 | 18.98 | 7.640 | 169 / 175 | 23.2 | 2,411 | 1,661 (67.8%) |

Both DFlash2 requests used the original drafter with collection enabled. Both
matched every K=0 token ID. Per-launch enqueue, wait and readback took 0.537,
17.802 and 0.016 ms for greedy generation and 0.517, 18.050 and 0.016 ms for
sampling. The wait includes device execution.

With all three modes enabled, both live sources, an 85% JSON goal and an
evaluation every 256 examples, the learner completed five synthetic lessons
and two trials in 17.07 background seconds. It consumed 512 examples, made
280 optimizer updates and dropped no samples. Live acceptance was 338/350.
On four held-out prompts the original drafter scored **95.24%** at 5.38× K=0
wall speed. The rank-8 candidate scored **92.44%** at 5.31×. Both cleared the
goal. DFusion retained the faster original drafter and settled. The speedups
in the table come from pre-existing DFlash2 speculation.

### Passive collection after a restart

A warm server resumed the 512-example CLI checkpoint, switched to code and prose
goals, and changed the prose target from 30% to 35% through the control endpoint.
The server used the same two prompts and alternating request order as the Direct
test. Capture was limited to assistant output. Peak process RSS was 31,356,936 KiB.

| Request | Median wall ms | Client tok/s | Engine E2E tok/s | Decode tok/s | ms/step | AL | Accepted / proposed | Prefill ms | Prefill tok/s | Logical GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code, bypass | 662.24 | 338.25 | 339.99 | 352.22 | 18.705 | 6.559 | 190 / 238 | 22.895 | 1,704 | 1,686 (68.8%) |
| Code, passive | 662.22 | 338.26 | 339.99 | 352.24 | 18.704 | 6.559 | 190 / 238 | 22.895 | 1,703 | 1,686 (68.8%) |
| Prose, bypass | 1,575.23 | 142.20 | 142.51 | 144.62 | 18.662 | 2.687 | 141 / 581 | 22.835 | 1,664 | 1,690 (69.0%) |
| Prose, passive | 1,575.11 | 142.21 | 142.52 | 144.62 | 18.661 | 2.687 | 141 / 581 | 22.830 | 1,664 | 1,690 (69.0%) |

Median wall times differed by less than 0.01% per prompt. Individual differences
ranged from −0.041% to +0.026%. These differences are too small to establish a
speed change. Each 224-token greedy answer and each separate 112-token seeded
sample matched the corresponding K=0 token IDs. A one-token completion contributed
no examples. The server attributed 3,710 proposals using explicit request labels
and detected Rust in five responses. The saved file reopened frozen at 2,001
examples and 1,003 optimizer updates. No samples were dropped by the queue.

## A new seed on a repeated JSON schema

Dense Qwen3-8B Wave, BF16 weights, head and KV, no recurrent state. The verifier
reserved 16.51 GiB in its HBM plan. In a fresh process the exported rank-8 CPU head
used K=3. Peak process RSS was 1,550,712 KiB. The 56-token test request asked for ten
records beginning at ID 501. Each answer contained 183 tokens including the first
token from prefill.

| Greedy request | Decode tok/s | Engine E2E tok/s | ms/step | AL | Accepted / proposed | Prefill ms | Prefill tok/s | Logical GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Same-process K=0 | 124.04 | 123.77 | 8.06 | 1.000 | — | 11.3 | ~4,956 | 1,878 (76.6%) |
| Exported seed | 344.56 | 339.33 | 8.25 | 2.844 | 118 / 192 | 11.1 | 5,050 | 1,834 (74.9%) |

The speculative output matched all 183 K=0 token IDs. The same seeded sampling
settings as above used the documented K=0 fallback and also matched. Timings here
come from one CLI invocation after reload. Engine E2E excludes process startup,
model load, checkpoint I/O and training. There is no HTTP round trip in this test.

The [practice set](practice.tsv) and [held-out set](exam.tsv) use one `json` row
per starting ID in each [tab-separated prompt file](../../dfusion.md). Each row requests a valid JSON
array of ten records with an integer ID increasing by one, status queued, enabled
false, amount zero and no commentary. Training starts were 1, 101, 201, 301, 401
and 1501. The four validation starts were 701, 801, 901 and 1001. These are distinct
prompts with deliberately identical structure. They do not test general JSON skills.

To reproduce the experiment, start in the repository root with a fresh private
working directory in `$RUN`, the Qwen3-8B model directory in `$MODEL` and the
kernel directory in `$KERNELS`. Run these commands in order with exclusive use
of the card. Inspect the result before exporting. An export requires a promotion.

```sh
cases=docs/measurements/dfusion
prompt='Return a valid JSON array of ten records, with fields id (integer), status (queued), enabled (false) and amount (zero). Start the ids at 501 and increment by one. No commentary.'
gaudium --generate --model "$MODEL" --kernels "$KERNELS" --precision bf16 \
  --max-ctx 4096 --draft-k 3 --chat --no-think --prompt "$prompt" --max-new 192 \
  --temperature 0 --dfusion-file "$RUN/records.dfusion" \
  --dfusion-modes autonomous --dfusion-source synthetic --dfusion-interval 256 \
  --dfusion-prompts "$cases/practice.tsv" --dfusion-eval "$cases/exam.tsv" \
  --dfusion-threshold json=45% --dfusion-time 60s --dfusion-max-rank 16
gaudium --dfusion-inspect "$RUN/records.dfusion"
gaudium --dfusion-export "$RUN/records.dfusion" "$RUN/records.dfusion-head"
gaudium --generate --model "$MODEL" --kernels "$KERNELS" --precision bf16 \
  --max-ctx 4096 --draft-k 3 --chat --no-think --prompt "$prompt" --max-new 192 \
  --dfusion-file "$RUN/records.dfusion-head" --compare-k0 \
  --sampling 0 --sampling 0.65:40:0.9:0:91234
```

The cold request used K=0. Six lessons, 512 examples and two evaluations took
13.96 seconds of background generation. The head reached 67.20% validated acceptance
and 2.82× validation wall speed relative to K=0. It was promoted once and settled.
The resumable file occupied 772,777 bytes and the inference export 297,734 bytes.
Later checkpoint revisions add aggregate attribution, label checks and rollback
counters.

### Where time went during verification

A separate instrumented invocation used the same 56-token prompt and exported
rank-8 head, with `--compare-k0 --profile-steps 4-9@0 --profile-steps 4-9@1`.
Each window covered six launches. Both executions returned the same 183 token
IDs and the seed accepted 118 of 192 proposals. The 16.51 GiB HBM plan includes
the trace buffer. Peak process RSS was 1,696,128 KiB. Profiling, fresh compilation
and trace extraction affect wall time. The throughput measurements above use a
separate run with tracing off.

| Trace window | Events | ms/launch | MME ms | TPC ms | MME or TPC ms | Any engine ms | No engine ms | Next command gap ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target K=0 | 31,068 | 8.095 | 7.103 | 0.201 | 7.304 | 7.334 | 0.762 | 0.116 |
| Seed K=3 | 55,812 | 8.237 | 7.144 | 0.324 | 7.467 | 7.496 | 0.740 | 0.118 |

These are device observations (tier A) from the
[Gaudi profiler](https://docs.habana.ai/en/latest/Profiling/Intel_Gaudi_Profiling/Analysis.html)
engine tracks (vendor documentation, tier B). Times are unions of the selected
intervals divided by six. The any-engine column includes DMA. The next command
gap averages the five intervals from the end of device-to-host readback to the
next host-to-device command transfer. It includes submission and synchronization
work and does not isolate CPU time. Across all 64 seed launches the host reported
0.167 ms enqueue, 8.044 ms wait and 0.016 ms readback per launch.

The seed spent slightly longer per verification step and emitted more tokens per
step. Most of the step time in both windows overlapped matrix execution.

### Long inputs, retrieval and rollback

The same 8B model and rank-8 seed ran in a 40,960-token context with one lane,
no prefix cache and the head frozen for the length tests. The HBM plan was
25.17 GiB and peak process RSS 1,629,712 KiB. For each input length, a separate
request placed a different starting ID at approximately 5%, 50% or 95% of the
filler. The reply used the same ten-record schema. The 40,640-token case left
128 positions for the engine and 192 for the response, reaching the model's
context limit. This model cannot take 128K or 256K inputs.

**All nine paired requests retrieved the correct ID and matched all 183 output
tokens per reply.** The table shows medians over the three positions per length.
The reference is K=0 on the same warmed server. Client wall time includes HTTP.

| Input / K | Wall ms | Client tok/s | Engine E2E tok/s | Decode tok/s | ms/step | AL | Accepted / proposed | Prefill ms | Prefill tok/s | Logical GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 / 0 | 2,648 | 69.10 | 69.38 | 115.24 | 8.725 | 1.000 | — | 1,049.56 | 7,805 | 1,735 (70.8%) |
| 8,192 / 3 | 1,685 | 108.59 | 108.71 | 288.74 | 9.464 | 2.716 | 115 / 201 | 1,049.56 | 7,805 | 1,599 (65.3%) |
| 32,768 / 0 | 10,341 | 17.70 | 17.72 | 96.40 | 10.430 | 1.000 | — | 8,425.85 | 3,889 | 1,451 (59.2%) |
| 32,768 / 3 | 9,190 | 19.91 | 19.92 | 241.13 | 11.290 | 2.758 | 116 / 198 | 8,426.01 | 3,889 | 1,341 (54.7%) |
| 40,640 / 0 | 14,112 | 12.97 | 12.98 | 93.48 | 10.756 | 1.000 | — | 12,137.21 | 3,348 | 1,407 (57.4%) |
| 40,640 / 3 | 12,918 | 14.17 | 14.17 | 236.13 | 11.697 | 2.758 | 116 / 198 | 12,136.84 | 3,348 | 1,294 (52.8%) |

Median client wall speedups were 1.57×, 1.13× and 1.09×. The drafter saved
decode time at every length. Prefill accounted for most of the longer requests.

After the length tests, the server reopened the rank lock and resumed training
on the same schema. It promoted rank 4, with 4,448 trainable coefficients and a
280,070-byte portable head. A rank-2 probe scored 63.36%, below rank 4's 67.20%
and was rejected. The learner settled after seven total validations at 1,792
examples. Manual rollback restored rank 8 and the same 183-token output.

## Reading the measurements

- Times, counts and outputs are direct card observations (tier A). Prefill includes
  the first output token. AL is generated tokens after prefill divided by decode
  launches. It includes the verifier's guaranteed token. Acceptance excludes that
  token. The HTTP API uses the entire completion count for its decode rate. The CLI
  uses the tokens produced after prefill.
- Logical bandwidth is an estimate (tier D). It divides one matrix traversal by
  time per step and compares it with 2,450 GB/s. Direct uses the
  [29.50 GB FP8 DSpine estimate](../qwen38-direct/README.md#logical-matrix-traffic),
  55.93 GB for BF16 DSpine and 51.26 GB for BF16 K=0.
  The 27B Wave estimate uses the same table's 26.93 GB for K=0. DFlash2 adds
  4,600,627,200 bytes from two-dimensional draft weights, excluding two sparse
  lookup tables and including the reduced BF16 readout.
  For the seed, the model shard headers give 15,136,194,560 bytes of two-dimensional
  target weights excluding the embedding table. The estimate excludes activations,
  KV traffic, repeated reads and reuse. No physical HBM byte counters were
  collected. Only the 8B seed has the separate device trace above.
- Results are specific to these workloads, models, precisions and one lane.
  The long-input runs exercise the learned seed on a repeated schema. They
  give no estimate of general-domain acceptance or sustained power use.
