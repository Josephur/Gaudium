# Qwen4-35B-A3B compact Mode 3

**Decision.** Keep compact routing opt-in. In the warmed runs it raised
median decode throughput by 6.6–13.4% and wall throughput by 6.4–10.5%.
All 15 warmed speed checks passed. The first pass missed four checks,
including a BF16 K=7 regression. The best warmed result was adaptive
hybrid at 239.13 decode and 182.39 wall tokens/s. Every tested greedy
sequence matched within its own precision. These comparisons cover one
card, one paired run per condition and five scored prompts. They do not
establish a gain for every serving workload.

## Contract and test setup

One Gaudi 2 HL-225, December 12, 2026, Indianapolis (EST). All silicon runs
used separate exclusive card leases. A single release build and the same
private image copy served both arms. No service configuration changed.
The control uses V1 routing. The candidate adds `--mme-buckets-v2` after
`--mme-firmware <image>`. Both keep K=0 and prefill on V1.

The compact ABI requires G2CFirm `44437fa45deaa6ace04d1744fd5d73a56a126265`,
image SHA-256 `ea2502fe92eb28deb6eb275d5452bf463209eed1b05de97644c40f94a73a2269`,
ABI 1, and live `0x1ff` on both MME ARCs in this test. The host checks the
image digest, both core identities and their common capabilities before it
sends Mode 3 with flag `0x100`. It retains the virtual TPC waits and dispatch
reset. The immutable run table binds the audited A and C rows to the recipe,
with one strided B bank for each projection. TPC writes one 32-bit word per
routed descriptor with valid rows in the upper half, expert in the lower
half and zero for an empty slot. Static passthrough runs retain stock work.
Both cores must account for all descriptors after the step fence.

T=2, 4 and 8 have separate resident tables and routers. Each tested single-lane
recipe has 121 runs and 1,280, 2,560 or 5,120 routed descriptors respectively.
Expert deduplication keeps first-use order and the inverse permutation.
Each active matrix product runs only its live rows. The static graph keeps
its original pitch, storage and empty descriptor positions. Additional
recipes can reuse shared space after synchronization. The older `0xff`
images use [the original Mode 3 layout](mme-v2.md) when requested.

Timing follows [the six-prompt protocol](mme-v2.md#method). B=1, context
4,096, prefill tile 64, NVMe PLE, BF16 KV, FP32 recurrent state, greedy,
no thinking or vision. K>0 uses the BF16 DFlash2 drafter, 98,304 draft
rows, a 2,432-row context ring, 8,192 positions, checkpoint verification
and no MTP gate. BF16 uses BF16 target weights. Hybrid uses BF16 dense,
FP8 experts and `--lm-head fp8`. FP8 uses per-channel FP8 dense and
expert weights with a BF16 head. We reused identical weights and
calibration across both arms of each comparison.

## Repeated runs without the flight recorder

Each fresh process runs the six prompts twice. V1 goes first in each pair.
Both passes count toward token verification. The table scores the second
pass only. Every column is an independent median of the five prompts after
the 36-token warm-up. Decode and wall are tokens/s. Wall includes TTFT and
the first generated token. Clean wall and prefill tokens/s exclude reported
compilation time. TTFT and cycle times are milliseconds. AL is decoded tokens
per cycle. GiB is the total planned HBM footprint.

| Target | K | Routing | Decode | Wall | Clean wall | ms/cycle | AL | TTFT | Prefill | GiB | GB/cycle | GB/s | Peak |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| BF16 | 7 | V1 | 180.01 | 152.89 | 152.89 | 15.409 | 2.761 | 123.3 | 979.1 | 68.150 | 20.929 | 1358 | 55.44% |
| BF16 | 7 | Compact | 199.37 | 165.95 | 165.95 | 13.905 | 2.761 | 123.3 | 979.9 | 68.151 | 20.929 | 1505 | 61.44% |
| BF16 | 1,3,7 | V1 | 208.20 | 164.27 | 164.27 | 11.858 | 2.490 | 123.4 | 977.2 | 68.150 | 14.173 | 1196 | 48.82% |
| BF16 | 1,3,7 | Compact | 222.03 | 174.86 | 174.86 | 11.216 | 2.490 | 123.3 | 978.1 | 68.151 | 14.311 | 1274 | 51.98% |
| Hybrid | 7 | V1 | 196.75 | 159.20 | 159.20 | 15.012 | 2.953 | 123.5 | 971.9 | 37.795 | 13.224 | 881 | 35.96% |
| Hybrid | 7 | Compact | 223.16 | 175.87 | 175.87 | 13.238 | 2.953 | 123.6 | 972.9 | 37.795 | 13.224 | 999 | 40.77% |
| Hybrid | 1,3,7 | V1 | 212.20 | 168.73 | 168.73 | 11.767 | 2.592 | 123.7 | 971.7 | 37.795 | 9.993 | 846 | 34.53% |
| Hybrid | 1,3,7 | Compact | 239.13 | 182.39 | 182.39 | 10.737 | 2.646 | 123.6 | 970.6 | 37.795 | 10.065 | 937 | 38.26% |
| FP8 | 7 | V1 | 177.92 | 145.52 | 145.52 | 15.357 | 2.761 | 123.4 | 969.0 | 36.961 | 12.329 | 803 | 32.77% |
| FP8 | 7 | Compact | 196.90 | 157.04 | 157.04 | 13.987 | 2.761 | 123.5 | 972.2 | 36.962 | 12.329 | 881 | 35.98% |
| FP8 | 1,3,7 | V1 | 212.20 | 166.51 | 166.51 | 11.735 | 2.490 | 123.3 | 974.0 | 36.961 | 8.740 | 753 | 30.74% |
| FP8 | 1,3,7 | Compact | 234.06 | 181.71 | 181.71 | 10.511 | 2.490 | 123.3 | 971.7 | 36.962 | 8.736 | 831 | 33.92% |

### Sensitivity to warm-up

The two passes below used the same loaded process per row. Both rates
are in tokens/s. Each pass excludes its own warm-up prompt.

| Target | K | Routing | Pass 1 decode | Pass 2 decode | Pass 1 wall | Pass 2 wall |
|:--|:--|:--|--:|--:|--:|--:|
| BF16 | 7 | V1 | 146.57 | 180.01 | 120.38 | 152.89 |
| BF16 | 7 | Compact | 199.47 | 199.37 | 166.08 | 165.95 |
| BF16 | 1,3,7 | V1 | 208.03 | 208.20 | 152.62 | 164.27 |
| BF16 | 1,3,7 | Compact | 206.50 | 222.03 | 163.08 | 174.86 |
| Hybrid | 7 | V1 | 187.04 | 196.75 | 152.84 | 159.20 |
| Hybrid | 7 | Compact | 223.12 | 223.16 | 175.87 | 175.87 |
| Hybrid | 1,3,7 | V1 | 217.54 | 212.20 | 168.40 | 168.73 |
| Hybrid | 1,3,7 | Compact | 239.08 | 239.13 | 179.17 | 182.39 |
| FP8 | 7 | V1 | 173.64 | 177.92 | 140.40 | 145.52 |
| FP8 | 7 | Compact | 196.96 | 196.90 | 157.04 | 157.04 |
| FP8 | 1,3,7 | V1 | 211.98 | 212.20 | 163.00 | 166.51 |
| FP8 | 1,3,7 | Compact | 235.93 | 234.06 | 176.36 | 181.71 |

## First pass with the flight recorder

Here compact ran first in each pair and each process ran one six-prompt
sequence. This includes first-use compilation and any host scheduling
outliers. Each timed process recorded device signals without a profile trace.

| Target | K | Routing | Decode | Wall | Clean wall | ms/cycle | AL | TTFT | Prefill | GiB | GB/cycle | GB/s | Peak |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| BF16 | 0 | V1 | 129.82 | 113.20 | 114.85 | 7.703 | 1.000 | 152.2 | 851.9 | 66.060 | 6.904 | 896 | 36.58% |
| BF16 | 0 | Compact | 129.57 | 113.01 | 114.95 | 7.718 | 1.000 | 152.6 | 869.7 | 66.061 | 6.904 | 895 | 36.51% |
| BF16 | 7 | V1 | 179.91 | 116.24 | 152.96 | 15.398 | 2.761 | 159.3 | 828.1 | 68.150 | 20.929 | 1359 | 55.48% |
| BF16 | 7 | Compact | 164.89 | 109.71 | 142.10 | 16.848 | 2.761 | 159.5 | 824.0 | 68.151 | 20.929 | 1242 | 50.70% |
| BF16 | 1,3,7 | V1 | 208.13 | 162.31 | 162.31 | 11.872 | 2.490 | 159.4 | 796.7 | 68.150 | 14.173 | 1196 | 48.83% |
| BF16 | 1,3,7 | Compact | 206.27 | 164.31 | 164.31 | 11.973 | 2.490 | 150.0 | 826.3 | 68.151 | 14.311 | 1190 | 48.56% |
| Hybrid | 0 | V1 | 133.60 | 116.14 | 118.04 | 7.485 | 1.000 | 151.7 | 866.3 | 35.705 | 5.394 | 721 | 29.41% |
| Hybrid | 0 | Compact | 133.38 | 115.95 | 117.84 | 7.498 | 1.000 | 151.8 | 864.0 | 35.705 | 5.394 | 719 | 29.37% |
| Hybrid | 7 | V1 | 196.62 | 121.60 | 159.09 | 15.021 | 2.953 | 158.7 | 823.0 | 37.795 | 13.224 | 880 | 35.93% |
| Hybrid | 7 | Compact | 218.29 | 127.85 | 172.76 | 13.582 | 2.953 | 159.1 | 821.9 | 37.795 | 13.224 | 974 | 39.74% |
| Hybrid | 1,3,7 | V1 | 217.39 | 168.40 | 168.40 | 11.796 | 2.592 | 150.4 | 826.0 | 37.795 | 9.993 | 844 | 34.46% |
| Hybrid | 1,3,7 | Compact | 238.32 | 183.88 | 183.88 | 11.055 | 2.646 | 151.3 | 822.1 | 37.795 | 10.310 | 937 | 38.24% |
| FP8 | 0 | V1 | 132.04 | 115.07 | 116.75 | 7.573 | 1.000 | 150.8 | 864.1 | 34.871 | 4.499 | 594 | 24.25% |
| FP8 | 0 | Compact | 131.78 | 114.70 | 116.59 | 7.588 | 1.000 | 152.3 | 862.9 | 34.872 | 4.499 | 593 | 24.20% |
| FP8 | 7 | V1 | 178.10 | 120.04 | 145.39 | 15.377 | 2.761 | 157.7 | 822.0 | 36.961 | 12.329 | 802 | 32.73% |
| FP8 | 7 | Compact | 196.84 | 119.17 | 156.88 | 13.998 | 2.761 | 158.0 | 818.3 | 36.962 | 12.329 | 881 | 35.95% |
| FP8 | 1,3,7 | V1 | 212.13 | 163.29 | 163.29 | 11.739 | 2.490 | 152.9 | 821.2 | 36.961 | 8.740 | 753 | 30.74% |
| FP8 | 1,3,7 | Compact | 235.62 | 176.24 | 176.24 | 10.569 | 2.490 | 153.4 | 819.2 | 36.962 | 8.740 | 830 | 33.88% |

The GB columns estimate effective traffic from `readout::step` and
`readout::spec_step` for this configuration. For each prompt, sum the bytes
for its actual width histogram, then divide by cycles or measured decode
seconds. Peak is 2,450 GB/s. This model assumes independent uniform top-8
draws from 256 experts and can substantially overestimate physical traffic.
It does not count physical HBM transactions.

## K=7 device measurements

Separate untimed `--profile-steps` runs cover steps 5 through 20 inclusive
of the 173-token JSON prompt. All values are milliseconds. Span runs from
the first compute event to the last. Union counts simultaneous MME and TPC
activity once. Neither excludes both compute engines. Idle also excludes DMA.
W12 and W3 cover the per-layer first-to-last intervals of the two routed
products. Plan is the routing TPC kernel. Signal span and the gap to the
next launch come from the first-pass flight recorder after warm-up, excluding
the first decode launch per prompt. A signal gap includes host and submission
work. The profile and recorder use different timing boundaries.

| Target | K=7 routing | Span | MME | TPC | Union | Neither | Idle | W12 | W3 | Plan | Signal span | Gap | Gap p99 |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| BF16 | V1 | 15.143 | 9.747 | 3.745 | 13.300 | 1.836 | 1.821 | 3.283 | 2.800 | 0.610 | 14.947 | 0.451 | 0.763 |
| BF16 | Compact | 13.675 | 8.093 | 4.043 | 11.949 | 1.725 | 1.710 | 2.571 | 1.784 | 0.919 | 13.443 | 1.140 | 52.726 |
| Hybrid | V1 | 14.706 | 8.747 | 4.161 | 12.702 | 1.998 | 1.983 | 2.819 | 2.620 | 0.621 | 14.538 | 0.451 | 0.733 |
| Hybrid | Compact | 12.776 | 6.736 | 4.466 | 11.004 | 1.772 | 1.757 | 1.780 | 1.491 | 0.930 | 12.704 | 0.835 | 4.586 |
| FP8 | V1 | 14.993 | 8.359 | 4.554 | 12.752 | 2.235 | 2.196 | 2.845 | 2.627 | 0.614 | 14.839 | 0.509 | 0.687 |
| FP8 | Compact | 13.559 | 6.829 | 4.820 | 11.481 | 2.080 | 2.040 | 2.171 | 1.660 | 0.889 | 13.404 | 0.552 | 0.873 |

Compact reduced the median device span by 1.468 ms in BF16, 1.930 ms
in hybrid and 1.434 ms in FP8. The shorter routed projections more than
paid for the roughly 0.3 ms increase in TPC planning time. All-engine idle
remained between 1.710 and 2.040 ms.

Four of the 15 initial speed comparisons went backwards. BF16 K=7 lost
decode and wall throughput. Its compact signal span was 1.504 ms shorter
but the p99 inter-launch gap grew from 0.763 to 52.726 ms. The mean gap
rose from 0.464 to 3.711 ms. Adaptive BF16 decode lost 0.9% while wall
throughput increased. FP8 K=7 wall fell 0.7% while compile-excluded wall
increased from 145.39 to 156.88 tokens/s. The repeated experiment changes
run order, warm-up and recorder use together, so it cannot isolate the
cause of any individual outlier.

## Exactness and compatibility

All six prompts matched the saved K=0 reference within each precision
for K=0, K=7 and adaptive K=1,3,7 in both arms. Each sequence contained
735 BF16, 726 hybrid or 728 FP8 output IDs. The 128-token JSON profile
outputs also matched. The FP8 teacher-forcing run at K=0 agreed at all
1,708 positions and all 34,160 reported top-20 entries. Both runs gave
NLL 1.291630, PPL 3.638712 and 68.62% top-1 agreement on the same prefix
and continuation. This tests the unchanged single-row path.

A separate untimed diagnostic compared every verify logit at K=7 for
the 173-token JSON prompt. The build made the final verify graph's
`logits` tensor persistent through `add_lm_head`, leaving the arithmetic
unchanged. The normal plan reserved its full size. After each compute
sync and ARC check, a synchronous read copied 8 × 248,320 BF16 values.
The diagnostic rejected nonfinite encodings and compared the ordered
triples of step number, input cursor and SHA-256 of the raw tensor bytes.
Each pair used the same diagnostic build. No readback or hash runs in
the timed builds. This check includes rejected drafts and does not
estimate perplexity on a forced multi-row continuation.

| Precision | K=7 launches per arm | BF16 logits compared | Different step digests |
|:--|--:|--:|--:|
| BF16 | 47 | 93,368,320 | 0 |
| Hybrid | 48 | 95,354,880 | 0 |
| FP8 | 46 | 91,381,760 | 0 |

Two additional full-FP8 K=7 compatibility checks used the same release
binary with the opt-in switch. With the older `0x7f` image, both cores
retained V1 routing. The `0xff` image beginning `c604f705` admitted
original Mode 3 without the compact flag. Both returned all 728 expected
IDs. These single runs used different images, so keep them separate from
the same-image speed comparison.

An isolated BF16 two-lane process compared two concurrent 64-token
responses against their solo K=0 references for both K=0 and adaptive
K=1,3,7. Both pairs matched token for token. The live recipes included
compact T=2, 4, 8, 10 and 16. The batched T=16 recipe had 201 runs and
10,240 routed descriptors. Registration is evidence of a valid plan.
It does not establish throughput at every width. T=12 has simulator
and table coverage only.

The private-image self-test finished on each core with 14 descriptors,
nine patched, one skipped and zero faults. The kernel simulator passed all
30 cases, with BF16 and FP8 coverage through T=12 and T=16.

The on-card dense bias self-test verified all seven power-of-two products
and restored passthrough. The [dense scale audit](mme-v2.md#dense-fp8-eligibility)
found **zero eligible groups out of 4,240** aligned 128-channel groups in
the named projections. One register setting cannot represent their different
per-channel products. The graph retains those TPC scales to preserve quality.

## Recheck the logs offline

These logs were checked with `q4_wave_gate.py`, which left the tree with the Wave
engine (last in commit `d1658de7c`):
`python3 q4_wave_gate.py <directory> --control cv1 --candidate cm3`
for the first pass, with `--warm` for the repeated comparison. The tool
checks live negotiation, recipes and widths, greedy IDs, forced logits,
timing summaries and complete profile traces. A failed speed comparison exits
1 and incomplete or inconsistent evidence exits 2. K=0 checks identity and
reports timing as a control. The speed checks compare decode and wall for
both speculative policies and the fixed K=7 device span at each precision.

Use `<arm>.<precision>.<width>.<kind>.log` with arm `cv1` or `cm3`,
precision `bf16`, `hybrid-moe-fp8` or `fp8` and width `0`, `7` or `137`.
Supply `timed` logs for every cell and `repeat` logs for speculative cells
with `--warm`. Each K=7 `profile` log needs its matching `.tsv`. Each FP8
K=0 `ppl` log needs verbose teacher-forced output. Keep raw prompts, tokens
and logits private.

## Mixed-server release check

On December 12, 2026, 8:43–8:50 AM EST in Indianapolis, a fresh release
build ran both arms under separate exclusive HL-225 leases. The server
accepts `--mme-buckets-v2` when at least one served model is a supported
Qwen4 target. A secondary embedding or chat model keeps its own execution
path. The same check runs before off-card recipe preparation. A single
unsupported family, a mismatched Qwen4 geometry and a collision with the
40-layer, 256-expert window layout are rejected.

We used the B=1, context 4,096, six-prompt protocol above with greedy
DFlash2 K=1,3,7. The first prompt warmed each arm. BF16 and FP8 also
repeated the entire set before scoring the second pass. Hybrid used a
single pass. All three comparisons ran during off-card recipe compilation.
These are CLI medians for the release binary. They do not measure network
latency, serving concurrency or the separate Direct-SCAL prototype.

| Target | Routing | Decode tok/s | Wall tok/s | ms/cycle | AL | TTFT ms | Prefill tok/s | Plan GiB | Est. GB/cycle | Est. GB/s | Peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | V1 | 206.91 | 163.18 | 11.962 | 2.490 | 124.1 | 935.0 | 68.15 | 14.173 | 1,183 | 48.27% |
| BF16 | Compact | 221.22 | 174.22 | 11.257 | 2.490 | 124.3 | 971.9 | 68.15 | 14.311 | 1,261 | 51.47% |
| Hybrid | V1 | 210.47 | 136.03 | 12.838 | 2.592 | 159.7 | 795.4 | 37.79 | 9.993 | 782 | 31.90% |
| Hybrid | Compact | 237.38 | 165.55 | 10.886 | 2.646 | 159.9 | 816.4 | 37.80 | 10.065 | 927 | 37.82% |
| FP8 | V1 | 209.50 | 164.65 | 11.886 | 2.490 | 124.1 | 968.5 | 36.96 | 8.740 | 743 | 30.32% |
| FP8 | Compact | 232.90 | 179.60 | 10.631 | 2.490 | 124.0 | 970.3 | 36.96 | 8.736 | 821 | 33.52% |

The gate compared all token IDs to the stored, precision-matched K=0
reference. Both arms matched all 735 BF16, 726 hybrid and 728 FP8 IDs
per set, including the warm-up. The repeated sets matched too. Every
adaptive width ran on both arms. HBM traffic uses the same active-byte
model as the earlier results.
