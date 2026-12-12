# Grouped Direct-SCAL decode on Qwen4-35B-A3B

On one HL-225, grouping 20 layers at a time raised single-row BF16
Direct-SCAL decode from 44.19 to 63.20 tokens/s with fresh prompts.
Two repeats of the final binary reached 61.84 and 63.14 tokens/s,
compared with 45.07 for the deployed one-layer build between those runs.
It preserved all 730 generated IDs from the initial Direct-SCAL build.
Synapse Wave MME still reached 129.96 tokens/s at K=0. Direct-SCAL
remains an opt-in CLI backend. The server keeps [Compact Wave MME](compact.md).

The [parallel readback follow-up](direct-readback.md) measures the cost
of checking both MME cores at every window boundary.

## What changed

The [initial implementation](direct-decode.md) switched MME tables once
per layer. Each row spent a median 8.959 ms between device markers of
successive programs. The new schedule keeps one immutable table across
each group of 20 layers. A separate program runs the prediction head.
The two state parities have their own body programs and share the head.

| Program | Operations | Stock WDs | Routed WDs | Windows | Graph increments |
|:--|--:|--:|--:|--:|--:|
| Embedding and layers 0–19 | 755 | 388 | 320 | 14 | 1,644 |
| Layers 20–39 | 745 | 385 | 320 | 13 | 1,620 |
| Prediction head | 67 | 64 | 0 | 1 | 75 |

* Each body program uses 60 records in a 64-record table. Each layer
  has one stock interval and two eight-slot expert runs. Each stock WD
  consumes one zero-valued route word. Both descriptors of a paired
  reduction advance the cursor.
* Each TPC publisher writes 16 words for W12 and W3. It binds a descriptor
  at the previous 128-byte boundary and passes a scalar offset from 0 to 31
  words. The authenticated output contract covers exactly the 16 words.
  Two eight-word stores preserve the prefix and adjacent layers. A separate
  HL-225 test ran two passes at all 32 offsets with all 256 expert IDs,
  invalid IDs, 4 KiB guards and exact output checks. The kernel simulator
  passed all 34 cases.
* The [pinned SDK](https://github.com/Josephur/G2CFirm-SDK/tree/096291f03ce9fbf790003b02779b52e0bfcdded1)
  prepares the body with `prepare_windowed` and the stock head with
  `prepare_grouped`. A window uses at most 127 of the 128 live credits.
  The runtime retains both ARC checks at every drain, producer waits,
  table validation and the cursor reset. With one reset the measured
  total is 3,340 increments. Each core must report 640 patches, no skips
  and the expected stock count per program. A row changes state parity
  only after the entire sequence drains.
* Restoring a prompt runs a separate normalization before the shared head.
  An early build omitted the width scalar on that path and failed the
  launch contract at preparation. A regression test requires the original
  width of 2,048, even when route offsets vary.

The image is unchanged. Both live MME cores require G2M1 ABI 1 and
caps `0x1ff` with Compact mode enabled. The MME SHA-256 is
`ea2502fe92eb28deb6eb275d5452bf463209eed1b05de97644c40f94a73a2269`.
The process checked that `libSynapse.so` was absent. All 26 TPC programs
were authenticated, with verified H6 coefficients for lookup kernels.

## Decode scorecard

Tier A, December 12, 2026, EST. The [reference runs](direct-decode.md#generation-scorecard)
used the same card, checkpoint and prompts. The new runs used exclusive
leases with a fresh process per variant. The [six prompts](mme-v2.md#method)
were greedy chat with thinking disabled and up to 128 new tokens. Each
column uses the median of the five requests after warm-up. No profiler,
logit readback or forced tokens ran during timing.

All rows use B=1, K=0, AL=1.00, a 4,096-token context with 128 reserved,
BF16 dense, experts, head and KV, FP32 recurrence, host PLE on NVMe and
no drafter. Wall throughput includes the first token and prompt time.
Model loading is excluded. Effective bandwidth uses 6.904 logical GB per
step times decode tokens/s and includes SRAM hits. Peak share uses
2,450 GB/s. Physical HBM traffic was unmeasured.

| Fresh prompt | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | GB/s | Peak share |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Synapse Wave MME, tile 64 | 129.96 | 114.46 | 7.69 | 141.1 | 875.5 | 897 | 36.62% |
| Direct-SCAL, one layer per program | 44.19 | 24.05 | 22.63 | 2,498.7 | 46.4 | 305 | 12.45% |
| Direct-SCAL, 20 layers per program | 63.20 | 33.96 | 15.82 | 1,759.9 | 65.9 | 436 | 17.81% |

A second comparison restores the same tiled prompt state before decode.
TTFT includes archive verification, upload and first prediction. Creating
the archive ran separately. There is no prefill throughput for these rows.

| Direct-SCAL with restored prompt | Decode tok/s | Wall tok/s | ms/step | TTFT ms | GB/s | Peak share |
|:--|--:|--:|--:|--:|--:|--:|
| One layer, [initial SDK](https://github.com/Josephur/G2CFirm-SDK/tree/b7bba184506b1dc1ee097285f1058bb9c1f39050) | 45.10 | 40.76 | 22.17 | 324.7 | 311 | 12.71% |
| One layer, [grouped signals](https://github.com/Josephur/G2CFirm-SDK/tree/f58f0b91a1bf122951f244c0a219fbd084e5b1b6) | 47.84 | 42.92 | 20.90 | 327.9 | 330 | 13.48% |
| 20 layers, windowed | 63.21 | 54.73 | 15.82 | 329.5 | 436 | 17.81% |
| 20 layers, [paired relays](https://github.com/Josephur/G2CFirm-SDK/tree/a9d15b89957e0681607ac8cf744ffc9eb1685ea8) | 60.83 | 52.95 | 16.44 | 330.6 | 420 | 17.14% |

The grouped-signal control changed only the SDK pin in the initial
Gaudium source. The paired-relay experiment changed the SDK pin and
called `prepare_paired_relays` for the two body programs. It cut the
number of windows from 28 to 26. All 735 tokens still matched, but the
extra submit-to-drain time outweighed the savings on checks. The release
uses `prepare_windowed`.

### Repeatability

The first grouped timing and quality runs took place between 11:43 AM
and 11:57 AM EST. The final build adds the three-column check breakdown
described below. A second timing round from 11:56 AM to 12:06 PM EST
ran the final binary, the installed one-layer release and the final binary
again in that order. Each set used fresh prompts in a separate process.
Other card users could run between leases.

| Fresh direct run | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | GB/s | Peak share |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 20 layers, first repeat | 61.84 | 33.57 | 16.17 | 1,759.3 | 65.9 | 427 | 17.43% |
| Installed one-layer release | 45.07 | 24.07 | 22.19 | 2,499.5 | 46.4 | 311 | 12.70% |
| 20 layers, second repeat | 63.14 | 33.95 | 15.84 | 1,759.1 | 65.9 | 436 | 17.79% |

All repeats preserved the original 730 direct IDs. With restored state
the final build reached 63.24 decode and 53.94 wall tokens/s,
15.81 ms/step and 364.4 ms TTFT. Effective bandwidth was 437 GB/s
(17.82%). The initial direct baseline, the grouped candidate and the
repeats are separate runs. Each rate above is a per-set median.

## How to interpret the traces

Separate untimed runs used the 173-token JSON prompt and
`--profile-steps 0-15:steps.tsv`. Each instrumented row ran once.
All 128 tokens agreed with the untraced run. For each quantity, sum
across the programs in a row, then take the median over 16 rows.
The last row of the table uses the 15 intervals between consecutive rows.

| Direct-SCAL metric | One layer | Grouped signals | 20 layers | Paired relays |
|:--|--:|--:|--:|--:|
| Completion increments | 3,722 | 3,340 | 3,340 | 3,092 |
| Rank-zero marker span, ms | 21.681 | 20.464 | 15.152 | 15.765 |
| Within programs, ms | 12.718 | 12.013 | 14.628 | 15.246 |
| Between programs, ms | 8.959 | 8.453 | 0.524 | 0.520 |
| Host MME setup, ms | 4.517 | 3.974 | 0.620 | 0.621 |
| Host submit to drain, ms | 13.416 | 12.715 | 12.453 | 13.248 |
| Host completion checks, ms | 4.075 | 4.101 | 2.521 | 2.340 |
| Gap to next traced row, ms | 0.929 | 0.904 | 0.876 | 0.863 |

Within-program intervals now include 25 intermediate drains and their
checks. Inter-program gaps can include other ranks finishing and the
host switching tables. The gap to the next row also includes trace
readback and preparation. Independent medians need not add up.
Host timings overlap device intervals.

The release trace adds three columns to the existing TSV. A second
20-layer run measured 2.212 ms checking both MME cores, 0.272 ms checking
synchronization objects and 0.031 ms clearing and reading them back.
Their sum matched the combined field for all 48 program records.
The median combined time was 2.515 ms. The marker span was 15.139 ms,
including 0.518 ms between programs. The [offline reader](../../../tools/bench/q4_direct_profile.py)
accepts either trace format for consecutive decode rows.

```bash
python3 tools/bench/q4_direct_profile.py --rows 16 before.tsv after.tsv
```

The [Synapse device trace](direct-decode.md#device-timing-and-remaining-gap)
measured 7.467 ms per row, including 4.389 ms of MME activity, 1.913 ms
of TPC activity, 6.087 ms of either, and 1.380 ms with all engines idle.
The inter-row gap was 0.249 ms. The Direct-SCAL boundaries do not measure
all-engine idle time. This experiment cannot establish that the Synapse
bubbles disappeared.

## Per-worker diagnostic

A separate diagnostic used [SDK 9f8eac4](https://github.com/Josephur/G2CFirm-SDK/tree/9f8eac4e7fbb6245cde89c7d10f668c839fe13d3)
for both layouts. Its one-layer control includes grouped signals.
The diagnostic replaced the selected rows' rank-zero call with one
`DagSession::run_sequence_queues` call per row. It returned the same
reports to the normal decode loop. It ran separately from all timing
and quality gates. Both layouts needed 2,257 trace pages and captured
18,314 intervals per row. The 128 JSON tokens matched the untraced
run in both cases.

| Median per row over 16 rows, ms | One layer | 20 layers |
|:--|--:|--:|
| First to last worker marker | 21.404 | 16.239 |
| MME queues | 6.563 | 6.644 |
| TPC queues | 9.980 | 9.872 |
| Both queue groups | 4.358 | 4.316 |
| Either queue group | 12.186 | 12.200 |
| Outside both groups | 9.224 | 4.040 |

These are unions of queue intervals. For each row, divide
`coverage.span_ticks`, the two `union_ticks` values, `ticks[3]` and
`ticks[0]` by 50,000 for milliseconds. Subtract the uncovered ticks
from the span before computing the median for either group. The
[queue markers](https://github.com/Josephur/G2CFirm-SDK/blob/9f8eac4e7fbb6245cde89c7d10f668c839fe13d3/crates/g2cf-exec/src/runtime/dag/session/sequence/queues.rs)
include waits and ranks with no assigned work. Uncovered time includes
unmarked control traffic. The intervals cannot establish arithmetic
overlap or engine occupancy.

## Memory and quality

The planner reserves disjoint activation storage for every write within
a group, then recycles the space at a checked program boundary. This
leaves less SRAM for weights. The model loaded 894 weights and tables
with 21,566 bounded writes and verified the ends of all 80 expert banks.
The direct session reserved 65.583 GiB in HBM. The initial version used
65.561 GiB and the Synapse baseline planned 66.060 GiB.

| Grouped allocation | Bytes |
|:--|--:|
| SRAM hot weights | 20,485,632 |
| SRAM activation scratch | 29,845,760 |
| SRAM unused | 256 |
| Packed HBM weights and tables, aligned | 70,069,836,416 |
| KV in HBM | 96,993,280 |
| Recurrent state and checkpoints | 198,475,776 |
| Step I/O | 384 |
| Model slab before page alignment | 70,365,305,856 |
| Model allocation | 70,365,306,880 |
| Private and shared HBM | 3,964,928 and 50,343,936 |
| Separate host staging | 8,388,608 |

The two body programs at both parities plus the shared head occupy
6,683 command pages. The optional prefill normalization uses one more.
Initial load for the fresh prompt timing run took 42.43 s.

The [paired check](direct-decode.md#reproduce-the-paired-check) and
[teacher-forced comparison](direct-decode.md#full-vocabulary-comparison)
use the original protocols. Run each process under its own card lease.
Use the rebuilt kernels from this revision with the grouped executable.

* With identical restored Synapse prompt state, all 735 IDs from the
  six timing prompts and 162 IDs from the seven additional checks
  matched Synapse. The checks cover math, JSON, a tool call, Python and
  retrieval near 10%, 50% and 90% of the context.
* On the forced stream, all 1,708 full BF16 vocabulary hashes matched
  Synapse, covering 424,130,560 logits. All top-20 entries and all 532
  fork records agreed. Mean NLL was 1.293489, PPL 3.645483, PPL ratio
  1.000000 and top-1 agreement 68.85%. Identical logits imply zero KL
  under identical normalization on these rows.
* Fresh single-row prefill still differs from tiled Synapse prefill.
  Five of the six timing completions differ. The grouped schedule
  reproduced the initial direct results exactly, including all 164 IDs
  on the seven additional checks. Six of those seven answers matched
  Synapse exactly. Each passkey was correct at 3,792, 3,805 and 3,780
  prompt tokens. On the first, Direct-SCAL added Markdown bold around
  the correct key. All 164 predictions agreed with host rescoring.

The kernel log showed no new accelerator faults, resets, RAZWI or ECC
errors during the comparisons above.
