# Qwen4 Wave MME controls for the G2R1 decoder

**The Wave MME baseline held.** The release with the new Direct-SCAL
options ran the standard Wave MME BF16 decoder at 129.95 tok/s.
The previous release ran it at 129.94 tok/s. Running the
[opt-in Direct-SCAL decoder](direct-g2r1.md) with paired G2R1 reports
and TPC trains still cost about **5.39 ms more per decoded token**.
Serving continues to use Wave MME.

## Unmarked BF16 tests

Tier A, December 13, 2026, 12:58–1:07 AM EST. One HL-225, B=1,
Qwen4-35B-A3B, greedy K=0, AL=1, no drafter, context 4,096,
128 output tokens maximum, BF16 weights, head and KV, FP32 recurrent
state, host-backed PLE. The Wave runs used the original Compact-capable
image with `0x1ff` on both cores, the ordinary K=0 routing path,
`--busy-wait 50000` and the same cached recipes and kernels. Direct
used the paired `0x3ff` image with the
[checked reports reader](direct-g2r1.md#what-changed).

Each row ran twice under independent exclusive leases, first in table
order and then in reverse. Each process ran the [six prompts](mme-v2.md#method)
twice from fresh states. Medians cover the five measured requests of
the second pass in each process. Wall rate includes prompt processing
and the first output token, excluding load and compilation. Effective
GB/s uses 6.904 logical GB per decoded token including SRAM hits.
Peak share uses 2,450 GB/s. Each memory figure is the backend's
reported HBM plan in GiB. Direct includes private and shared device
allocations and excludes host staging. The plans are independent of
total board usage.

| Execution and prompt processing | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | GB/s | Peak | GiB |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Wave `db517f57`, tile 64 | 129.94 | 117.02 | 7.696 | 116.4 | 1,048.6 | 897.1 | 36.62% | 66.06 |
| Wave with SDK update, tile 64 | 129.95 | 117.05 | 7.695 | 116.2 | 1,052.6 | 897.2 | 36.62% | 66.06 |
| Wave with SDK update, tile 1 | 130.13 | 72.49 | 7.685 | 789.7 | 146.9 | 898.5 | 36.67% | 66.06 |
| Direct, paired reports and TPC trains | 76.44 | 41.14 | 13.083 | 1,449.5 | 80.0 | 527.8 | 21.54% | 65.58 |

The two tile-64 Wave builds matched every output ID, 735 per pass.
Summing tokens and time over all ten warm requests gives a change
of −0.01% decode and −0.005% wall. Each build was faster on five of
the ten pairs for each metric.

The tile-1 diagnostic set `EngineConfig.prefill_tile` to one in a
test driver linked against the same release library. It still used
the **prefill** recipe for each row. Four of six continuations differed
from tile 64 and five differed from Direct. Reducing the tile explains
part of the wall-time gap. It does not reproduce Direct's input
processing. We therefore used a separate control for exact agreement.

## Matched input processing

The Wave diagnostic kept the original prompt admission, state reset,
input IDs, output budget and greedy stopping rules. It prefills only
the first token with the ordinary Wave prompt path. For each additional
prompt position it executes the K=0 decode loop with that input ID
and cursor, advancing PLE and alternating state buffers. Each row runs
the regular Wave MME setup, recipe, four-byte device argmax readback
and sync. The argmax from the last prompt row supplies the first output.
The normal greedy continuation then runs without modification.

This was a timing driver in a separate release build. No sample checks,
logit dumps, restore or teacher-forced completion entered those
timings. A driver using the public generation API to *score* the
same rows can instead provide the first token as the prompt and force
the rest followed by the completion. That forces extra readbacks for
scoring and must run separately.

We ran Wave, Direct, Direct, Wave in independent leases from
1:11–1:16 AM EST. The unmarked method, kernels and input files match
the first table. The six prompt lengths after chat formatting were
36, 173, 116, 127, 97 and 80. The 36-token prompt warmed the decoder
and is excluded from throughput. Every process produced **1,460
matching output IDs** including both warm-ups.

| Execution | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | GB/s | Peak | GiB |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Wave, one prefill row then K=0 | 130.00 | 68.44 | 7.692 | 893.2 | 129.9 | 897.6 | 36.64% | 66.06 |
| Direct, paired reports and TPC trains | 76.44 | 41.15 | 13.082 | 1,449.4 | 80.0 | 527.8 | 21.54% | 65.58 |

Using summed tokens and times for the ten scored requests, Direct
trailed Wave by **41.21% decode and 39.87% wall**. All ten
comparisons favored Wave on both measures. With identical prompt
processing and outputs, a Direct step took about 5.390 ms longer.
Matching Wave would require cutting Direct's latency by 41.2%, or
increasing its decode throughput by 70.1%.

### Where to look for the remaining time

We recorded separate `--profile-steps 0-15` runs on the 173-token
JSON prompt. All 128 IDs agreed across every configuration, including
the tile variants. On Wave the span runs from the first compute event
to the end of the last for each row. Busy times are interval unions.
Idle excludes MME, TPC and DMA work within the span. The gap runs to
the next row's first compute event. Values are medians in milliseconds.

| Wave configuration | Span | MME | TPC | MME or TPC | Idle | Between rows |
|:--|--:|--:|--:|--:|--:|--:|
| `db517f57`, tile 64 | 7.469 | 4.389 | 1.915 | 6.086 | 1.381 | 0.249 |
| SDK update, tile 64 | 7.468 | 4.386 | 1.914 | 6.086 | 1.380 | 0.245 |
| SDK update, tile 1 | 7.456 | 4.388 | 1.910 | 6.082 | 1.373 | 0.242 |
| Wave, one prefill row then K=0 | 7.466 | 4.385 | 1.917 | 6.086 | 1.381 | 0.247 |

For the matched one-row case, we split Wave's compute events at the
first `L20_ahc_dn_gemm` and `F_dn_gemm` of each row. The first
section includes embedding and PLE. These three non-overlapping
sections cover the work of the three resident Direct programs.
The Direct entries are from the two
[paired reports and TPC trains profiles](direct-g2r1.md#device-markers-and-host-phases).
The 40-layer span includes the gap between the two bodies.

| Boundary, ms | Layers 0–19 | Layers 20–39 | All 40 layers | Head |
|:--|--:|--:|--:|--:|
| Wave, first to last compute event | 3.515 | 3.482 | 6.999 | 0.464 |
| Direct, first to last rank-zero marker | 5.731 / 5.733 | 5.674 / 5.675 | 11.650 / 11.654 | 0.687 / 0.679 |
| Direct, summed submit to drain | 5.371 / 5.371 | 5.314 / 5.315 | 10.685 / 10.687 | 0.704 / 0.696 |

Most of the difference is in the two 20-layer programs. The markers
include waits and intermediate drains. The host measures submission
through drain separately for each window. These boundaries differ
from the Wave device trace, so the table cannot identify the time
spent doing arithmetic or the exact Direct zero-engine gap.

The [unmarked Direct comparison](direct-g2r1.md#where-the-time-went)
provides another bound. Summed submission through drain alone cost
11.388 ms per decoded token. Even removing every cost outside those
intervals would still leave about **3.7 ms** to recover to match
Wave's complete step. That makes the work inside the body schedules
the first target for another comparison.

### Work descriptors in the Wave control

We read the single-step BF16 Wave recipe from the same cache used by
both builds. The two exact control runs reported a hit for that step.
The serialized file matched its SHA-256 sidecar. Gaudium's
[recipe reader](../../../gaudium/card/src/mme/recipe_map.rs) and an
independent offline command walk agreed on **1,459 MME and 691 TPC
activations**. This is recipe structure (Tier C), measured separately
from device utilization.

Each dynamic list staged eight contexts before the first work
descriptor and kept eight outstanding before each descriptor until
the final seven. We counted scheduled context loads minus consumed
descriptors in command order. This does not measure simultaneous
hardware execution. We also found 434 MME descriptors with a nonzero
virtual TPC wait.

For each static list we summed the byte lengths referenced by
`STATIC_DESC_V2` through each yield, including repeated references
and patch data. The same two MME lists covered 80 trains of eight
routed descriptors each. The remaining 819 were ordinary descriptors.

| Static program group | Count per list | Mean bytes, MME 0 / 1 | Median bytes, MME 0 / 1 |
|:--|--:|--:|--:|
| Ordinary | 819 | 310.73 / 360.44 | 368 / 488 |
| First of each routed train | 80 | 366.4 / 374.4 | 352 / 360 |
| Remaining routed descriptors | 560 | 16 / 16 | 16 / 16 |

The SDK's [ordinary full MME program](https://github.com/Josephur/G2CFirm-SDK/blob/81edf6239e58af82d4c4b1b59ecf1cadd0260c73/crates/g2cf-exec/src/packets/tests.rs)
occupies 736 bytes per engine. The Direct Compact path already shortens
subsequent writes within a train. The [upstream investigation](https://github.com/Josephur/G2CFirm/issues/81)
will test shorter ordinary writes with the schedule held fixed. Neither the byte counts
nor the queue markers establish how much time those writes cost.

## Wave MME with speculative decoding

Tier A, December 13, 2026, 1:36–1:44 AM EST. We ran
`--compare-k0 --sweep-draft-k` with DFlash2, `--draft-k 1,3,7`
and `--mme-buckets-v2` on the candidate release. These checks include
fixed K=1, 3 and 7 and the adaptive policy over all three widths.
Each of the six requests ran twice per width policy and precision.
Every verifier recipe reported resident Compact mode 3 for T=2, 4
and 8. K=0 and tile-64 prefill used the V1 path. The tests kept BF16
KV, FP32 recurrent state and the BF16 drafter, and changed the target
weight and head precision as shown.

| Target dense / experts / head | IDs per six prompts | Comparisons | Output IDs checked | Differences |
|:--|--:|--:|--:|--:|
| BF16 / BF16 / BF16 | 735 | 48 | 5,880 | 0 |
| BF16 / FP8 / FP8 | 726 | 48 | 5,808 | 0 |
| FP8 / FP8 / BF16 | 728 | 48 | 5,824 | 0 |
| FP8 / FP8 / FP8 | 722 | 48 | 5,776 | 0 |
| **Total** | | **192** | **23,288** | **0** |

Every comparison used the K=0 output **at the same precision**.
The first three settings also matched the saved K=0 and K=7
[Compact release controls](compact.md). For the FP8 target with
an FP8 head we checked a separate, freshly generated K=0 reference.
The identity tests do not contribute to the timing tables.

### Warm adaptive decoding

Tier A, December 13, 2026, 1:44–1:59 AM EST. We compared `db517f57`
(base) and the release with the Direct-SCAL options (candidate).
Both ran **Wave MME** with the same model, context, batch, kernel
objects, original Compact image and cached recipes as the tile-64
comparison above. We added the BF16 DFlash2 drafter, `--spec dflash2`,
`--draft-k 1,3,7` and `--mme-buckets-v2`. The precision column
gives dense, expert and head formats in that order. Use
`--precision hybrid-moe-fp8 --lm-head fp8` for the second pair and
`--precision fp8` for the last two, adding `--lm-head fp8` for the last.

Each row had two exclusive leases, first in table order then in
reverse, with the same two passes per process. Each metric is the
median of ten warm requests. Every recorded request reported zero
compilation time. AL counts decoded tokens per verification cycle.
GB/s uses the actual number of cycles at each width times the
[logical bytes per cycle](../../../tools/bench/q4_direct_pair.py).
For an FP8 head on the FP8 target we used 6,081,960,022, 8,160,203,022
and 11,821,850,276 bytes for K=1, 3 and 7 respectively. Deduplicated
routing can reduce physical HBM reads, so peak share is an estimate.

| Dense / experts / head | Build | Decode tok/s | Wall tok/s | ms/cycle | AL | TTFT ms | Prefill tok/s | GB/s | Peak | Plan GiB |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| BF16 / BF16 / BF16 | Base | 223.10 | 175.70 | 11.162 | 2.49 | 123.3 | 978.8 | 1,273.9 | 52.00% | 68.15 |
| BF16 / BF16 / BF16 | Candidate | 223.08 | 175.69 | 11.163 | 2.49 | 123.3 | 977.8 | 1,273.9 | 52.00% | 68.15 |
| BF16 / FP8 / FP8 | Base | 239.06 | 182.38 | 10.923 | 2.65 | 123.7 | 971.5 | 936.1 | 38.21% | 37.80 |
| BF16 / FP8 / FP8 | Candidate | 239.06 | 183.31 | 10.854 | 2.65 | 123.4 | 970.5 | 937.0 | 38.25% | 37.80 |
| FP8 / FP8 / BF16 | Base | 232.20 | 181.64 | 10.515 | 2.49 | 123.3 | 972.9 | 830.8 | 33.91% | 36.96 |
| FP8 / FP8 / BF16 | Candidate | 235.91 | 181.69 | 10.514 | 2.49 | 123.2 | 971.9 | 830.8 | 33.91% | 36.96 |
| FP8 / FP8 / FP8 | Base | 227.86 | 181.82 | 10.321 | 2.35 | 123.1 | 973.4 | 797.2 | 32.54% | 36.49 |
| FP8 / FP8 / FP8 | Candidate | 227.90 | 180.62 | 10.319 | 2.35 | 122.9 | 972.9 | 796.0 | 32.49% | 36.49 |

The following changes use **summed tokens divided by summed time**
for each build. All 40 pairs count. The adaptive policy observes
elapsed time as well as acceptances, so identical tokens can involve
different numbers of cycles at each width.

| Dense / experts / head | Decode change | Wall change | Pairs with identical K counts |
|:--|--:|--:|--:|
| BF16 / BF16 / BF16 | +0.032% | +0.020% | 8/10 |
| BF16 / FP8 / FP8 | +0.630% | +0.518% | 9/10 |
| FP8 / FP8 / BF16 | +0.304% | +0.252% | 10/10 |
| FP8 / FP8 / FP8 | −0.181% | −0.150% | 9/10 |

For the all-FP8 target, the nine pairs with equal K counts gave
+0.017% decode and +0.012% wall. This is a post-hoc diagnostic.
The fixed-width control below removes the policy choice in advance.

### Fixed K=7 control

Tier A, December 13, 2026, 2:00–2:14 AM EST. We repeated the same
forward and reverse leases for BF16 and all-FP8 with `--draft-k 7`.
All 20 pairs had identical cycle counts, complete token identity
against their K=0 controls and zero compile time on the second pass.
One queue waiter exited before receiving a lease. We confirmed that
it never launched and submitted only the two outstanding jobs.

| Dense / experts / head | Build | Decode tok/s | Wall tok/s | ms/cycle | AL | TTFT ms | Prefill tok/s | GB/s | Peak | Plan GiB |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| BF16 / BF16 / BF16 | Base | 199.39 | 165.99 | 13.901 | 2.76 | 123.4 | 959.8 | 1,505.5 | 61.45% | 68.15 |
| BF16 / BF16 / BF16 | Candidate | 199.42 | 165.99 | 13.900 | 2.76 | 123.4 | 978.8 | 1,505.7 | 61.46% | 68.15 |
| FP8 / FP8 / FP8 | Base | 199.73 | 158.86 | 13.791 | 2.76 | 123.0 | 974.4 | 857.2 | 34.99% | 36.49 |
| FP8 / FP8 / FP8 | Candidate | 199.65 | 158.84 | 13.795 | 2.76 | 123.2 | 975.4 | 857.0 | 34.98% | 36.49 |

Summing tokens and time gives +0.011% decode and +0.105% wall
for BF16 and −0.010% decode and −0.007% wall for all-FP8. The
fixed-width differences are small in both directions. These controls
give no evidence of a material change in Wave MME throughput.

## Full-vocabulary quality at each precision

Tier A, December 13, 2026, 2:14–2:21 AM EST. We ran K=0 separately
from the timing and speculative checks, once per release and precision.
The two builds used the same [16-token prefix and 1,708 forced positions](direct-decode.md#full-vocabulary-comparison),
`--max-new 1708 --no-eos --verbose --dump-tokens --sample-check`,
and identical `--prompt-ids-file` and `--force-tokens-file` inputs.
We checked the ordered SHA-256 of every complete BF16 logit row,
the top 20 values and IDs, and the positions where the greedy token
differed from the supplied text. All matched between builds.

| Dense / experts / head | Mean NLL in both | PPL in both | Top-1 vs text | Different rows between builds |
|:--|--:|--:|--:|--:|
| BF16 / BF16 / BF16 | 1.293489 | 3.645483 | 68.85% | 0 / 1,708 |
| BF16 / FP8 / FP8 | 1.293450 | 3.645342 | 68.27% | 0 / 1,708 |
| FP8 / FP8 / BF16 | 1.291630 | 3.638712 | 68.62% | 0 / 1,708 |
| FP8 / FP8 / FP8 | 1.291219 | 3.637217 | 68.74% | 0 / 1,708 |

These comparisons cover **1,696,522,240 logit values** across the four
same-precision pairs. Matching rows give PPL ratio 1, zero change in
NLL and zero KL under identical normalization. This test checks the
effect of the release change at each precision. It does not measure
KL across different precisions or the speculative verifier's logits.

We repeated the forced check in the standalone BF16 Direct-SCAL
release with the paired image, reports and TPC trains in a separate
lease at 2:21–2:23 AM EST. All 1,708 complete vocabulary rows and
top-20 records matched the freshly measured BF16 Wave build. The 532
positions where the model chose a different token from the forced
text agreed as well. Host rescoring found zero argmax mismatches.

## Batched T=12, 14 and 16 on silicon

Tier A, December 13, 2026, 2:26–2:28 AM EST. We used two BF16 lanes
with DFlash2, replay verification, a 67.83 GiB HBM plan, tile-64
prefill, 4,096 context and the same Compact `0x1ff` image as above.
This extends the earlier [batched coverage](compact.md).

The server selects the standard Qwen4 width set. An initial isolated
HTTP check rejected a fixed K=5 method with status 400 and released
the card cleanly. To control the width we used a separate test driver
linked to the unchanged release library. We set `EngineConfig.lanes`
to two, enabled MoE lanes and supplied DFlash2 widths 5 and 7 in
`SpecConfig`. The driver used `GenEngine::serve_lanes` with one or two
text jobs in the feed at admission, disabled prompt caching and set
`GenParams.spec_k` for each speculative request. It left the server
and its width policy untouched.

The chat prompts contained 30 and 29 tokens. We captured one solo
64-token K=0 baseline per prompt, then ran 14 two-request batches.
Each lane's token callbacks and final report had to agree with that
prompt's solo output. For each reported step the number drafted had
to equal the pinned width. The engine logs one count per batched
launch, while each participating request counts that step. Subtracting
the batched count from the sum of the two step counts gives the
number of launches shared by both requests.

| K per lane | Joint T | Pairs | All launches | Joint launches | IDs compared | Differences |
|:--|--:|--:|--:|--:|--:|--:|
| 0, 0 | 2 | 2 | 144 | 108 | 256 | 0 |
| 5, 5 | 12 | 4 | 116 | 76 | 512 | 0 |
| 5, 7 and 7, 5 | 14 | 4 | 114 | 78 | 512 | 0 |
| 7, 7 | 16 | 4 | 112 | 80 | 512 | 0 |

All three batched speculative recipes used Compact mode 3 with
201 records and 10,240 routed descriptors each. These are exactness
and dispatch checks. T is the total number of verifier rows across
two lanes. The result does not establish single-request K=11 or K=15
support, nor a speedup for those widths.
