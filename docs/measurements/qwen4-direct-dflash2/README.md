# Qwen4 Direct DFlash2

On a single Gaudi 2 HL-225, the Direct verifier decoded faster than Wave on
all five calibration prompts and on ten of twelve held-out prompts. End to
end it won four of five and eight of twelve. The calibration set favors
Direct more strongly than the held-out set. Its longer prompts also show
a first-token penalty.

See [the later 64-row prompt comparison](../qwen4-direct-prompt/README.md)
for the change in time to first token and memory use.

## What ran

The same executable ran both paths. Qwen4-35B-A3B used BF16 dense weights,
experts, output head and KV, FP32 recurrent state, and a BF16 five-layer
DFlash2 drafter with block size eight and 98,304 draft vocabulary rows.
Each process used one lane, a 4,096-position context, greedy chat with
thinking off, seed zero and up to 128 output tokens. Each request ran
against its own target at K = 0 as well. Both used the G2R1 Reports image
(`abcfd127`). Wave used the bucketed MME path with busy wait. Direct used
the token plan, H6 coefficients, stock NIC image and SDK `6181e1fd`.
No insight streams or diagnostic traces were enabled for timing.

To select this path, use the following options on a BF16 Qwen4 generation
command with the matching reader and compiled kernels.

```sh
--q4-direct "$H6" --q4-direct-plan token --q4-direct-g2r1 reports \
  --precision bf16 --max-ctx 4096 --spec dflash2 --draft-model "$DRAFT" \
  --chat --no-think --temperature 0 --seed 0 --compare-k0
```

Omit `--draft-k` for automatic selection or pin one of 1, 3 or 7.
The standalone generator refuses incompatible options such as sampling,
prefix reuse and profiling. Omitting speculation keeps the existing
[one-row token plan](../qwen4-direct-token/README.md). The K = 0 rows
below use the multi-row program's own one-row decode and batched prefill.

## Timings on the card

A denotes Wave and B denotes Direct. For the first set, run ABBA BAAB with
a new process per letter. Run six prompts twice in each process and score
the last five replies of the second pass. Those inputs had 173, 116, 127,
97 and 80 tokens. For the held-out set, run ABBA with twelve different
prompts of 42 to 114 tokens each, twice per process. Score the second pass.
That gives 20 and 24 scored replies per mode and engine, respectively.
All scored replies had 128 tokens, one from prefill and 127 from decode.

Values below are medians of per-request measurements. First token includes
prompt processing and the first token. Input rate divides the input length
by that time. End-to-end rate includes first token and decode, with model
loading excluded. Emissions per cycle count committed output tokens,
including the target token. The columns have independent medians.

| Set | Path | Decode tok/s | End to end tok/s | First token ms | Input tok/s | ms/cycle | Emissions/cycle |
|---|---|---:|---:|---:|---:|---:|---:|
| Calibration | Wave K = 0 | 131.08 | 118.41 | 113.65 | 1,062 | 7.629 | 1.00 |
| Calibration | Direct K = 0 | 147.60 | 128.64 | 134.50 | 876 | 6.775 | 1.00 |
| Calibration | Wave DFlash2 | 234.99 | 189.62 | 115.95 | 1,040 | 10.597 | 2.54 |
| Calibration | Direct DFlash2 | 268.50 | 211.10 | 136.90 | 858 | 10.676 | 2.82 |
| Held out | Wave K = 0 | 131.21 | 122.74 | 74.25 | 620 | 7.621 | 1.00 |
| Held out | Direct K = 0 | 147.61 | 138.27 | 64.85 | 733 | 6.774 | 1.00 |
| Held out | Wave DFlash2 | 232.72 | 203.96 | 76.70 | 602 | 10.814 | 2.52 |
| Held out | Direct DFlash2 | 244.45 | 218.11 | 66.45 | 713 | 10.374 | 2.60 |

Pooling by elapsed time gives slower requests more weight. On the first
set, the pooled gain comes mainly from more emissions per cycle. On the
held-out set the two paths emitted almost exactly the same number per
cycle, and the gain came from shorter cycles.

| DFlash2 set | Path | Pooled decode tok/s | Pooled end to end tok/s | ms/cycle | Emissions/cycle |
|---|---|---:|---:|---:|---:|
| Calibration | Wave | 214.90 | 182.08 | 10.591 | 2.276 |
| Calibration | Direct | 240.25 | 192.45 | 10.365 | 2.490 |
| Held out | Wave | 218.08 | 192.98 | 10.548 | 2.300 |
| Held out | Direct | 227.87 | 203.19 | 10.088 | 2.299 |

## Exactness and limits

Each speculative reply matched every ID of its own K = 0 control. Across
the twelve processes, this checked 24,008 generated positions including
the warm-up passes. The two targets can produce different greedy text.
Only one of the five scored calibration replies and five of the twelve
held-out replies matched between engines. The differences already occur
without drafting. On the five held-out replies with identical outputs,
median decode was 260.47 tokens/s on Wave and 263.46 on Direct, and end
to end was 228.96 and 235.86. On the one matching calibration reply,
Direct lost end to end, 175.32 versus 189.62.

A separate check compared adaptive verification against the original
single-row Direct plan over 3,720 IDs on 31 prompts. These included 19
length cases ranging from one through 3,967 input tokens, with 128
positions reserved from the context. Each pinned width also matched
its own K = 0 on 620 IDs over the length cases. An earlier verifier
readback checked 5,412 target positions, including all 248,320 BF16
logits and 2,048 hidden elements per position. The benchmark does not
establish equal quality across targets, longer context performance or
multi-user throughput.

## Where the time went

The drafter supplies a table of seven transitions among 16 candidates.
A temperature of 1.4 on those scores was calibrated on the first six
prompts. The selector adds successive prefix survival probabilities to
the guaranteed token, clips expected output at the remaining budget and
divides by measured cycle costs of 8.82, 10.31 and 13.41 ms for two,
four and eight rows. Only target predictions can commit a draft.

A separate replay with identical IDs and counts on the five scored prompts
recorded 74 two-row, 148 four-row and 33 eight-row cycles. It counted
397,416 active and 245,144 skipped expert descriptors. Charging 3 MiB per
active descriptor on average, 4.638 GB of other matrix inputs per target
and 0.962 GB per drafter pass (250 passes) gives 10.484 GB per cycle.
Dividing by total measured decode time gives a logical read rate of
1,011 GB/s, 41.3% of 2,450 GB/s. The one-row control gives 982 GB/s
(40.1%) on the same basis. These estimates exclude other accesses,
including state and command traffic.

On a separate trace of the first prompt, the first 32-row prefill target
took 31.975 ms. Time between retirements grouped by operation was 18.652
ms for expert work, 9.310 for recurrence, 3.471 for attention and 0.543
for readout. MME and TPC queue intervals overlapped for 26.102 ms and
neither queue had an interval for 0.792 ms. A four-row target took
9.132 ms with 8.290 ms of overlap and 0.159 ms uncovered. Queue intervals
include waits. Physical engine utilization, host launch gaps and physical
HBM traffic were unavailable.

The Direct HBM plan was 72.27 GiB and peak process RSS was 2.12 GiB.
Wave planned 93.06 GiB and reached 66.88 GiB RSS. All twelve processes
exited successfully with no device reset. One held-out process had a final
health sample after the device allocation was released. That sample is
excluded from active-clock checks.

## HTTP serving check

Use a [routed Direct alias](../../g2cfirm.md#serving-a-direct-alias-alongside-wave)
with a DFlash2 checkpoint. The following three requests exercised a
single server with the same BF16 settings, a 208-token chat prompt and
40 greedy output tokens. The prompt contained twelve numbered freight
records and asked for a summary of the first eight. Observatory was on.
The active request also asked for draft previews, Context Radar and
seven Mind Reader probes. Prefix reuse was off throughout.

| Request | Decode tok/s | Wall tok/s | ms/step | Tokens/step | TTFT ms | Prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|
| K=0 | 141.53 | 79.61 | 7.066 | 1.0 | 226.86 | 916.93 |
| Adaptive | 332.30 | 114.76 | 11.736 | 3.9 | 231.20 | 899.73 |
| Adaptive with readouts | 235.75 | 100.88 | 16.543 | 3.9 | 231.09 | 900.38 |

These are single functional checks. Wall rate divides all 40 tokens
by server TTFT plus decode time and excludes admission and model load.
Decode rate counts 39 tokens after the first. The Direct reservation
was 72.27 GiB including the SDK. Both adaptive replies recorded 20,946
patched and 13,614 skipped expert descriptors and nine in-loop drafts.
That gives 120.93 GB of logical reads by the estimate above. The rates
were 1,030 GB/s (42.1% of peak) with readouts off and 731 GB/s (29.8%)
with them on. K=0 gave 941 GB/s (38.4%). Physical traffic was unavailable.
For comparisons across workloads, use the repeated trials above.

All three replies had the same IDs. Both adaptive requests accepted
29 of 44 proposals in ten launches. The active stream settled all ten
previews, delivered ten Radar frames and reported all 39 committed
decode rows to Mind Reader. The Observatory routing record describes
the first input row of each launch. The extra rows do not contribute
expert IDs to that record.

Seventeen token-array prompts from 1 through 3,944 positions also
matched K=0. Seeded sampling and log probabilities used K=0 and matched
their explicit target controls. Disconnects during prefill and after a
draft preview each allowed a clean subsequent request. The same server
switched to Qwen3.8 DSpine with host vision in both FP8 and BF16. Each
precision matched its own K=0 on two color fixtures and a text request,
with and without Radar and Mind Reader.
