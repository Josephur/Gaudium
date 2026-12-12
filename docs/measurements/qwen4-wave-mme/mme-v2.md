# Qwen4-35B-A3B Wave MME mode 3 on Gaudi 2

This is the original 32-byte slot experiment. See the [compact follow-up](compact.md)
for the new image, four-byte slots, repeated timings and verification.

**Original decision.** Keep the V1 router as the default. Exact variable heights preserved every
tested token but added about 5 ms per fixed K=7 device step. The two routed projections
account for almost all of that increase. Loading the V2 firmware alone does not require
switching routers.

## Method

Tier A, one HL-225, December 12, 2026 (Indianapolis, EST). The control was Gaudium
`3562dd64`. All timing arms used the same Stage-5 image
`c604f7051c1fbda8b978aef7b4473907ab240d7c5ebab0736779c8cdf604c70a`,
ABI 1 with V2 extension, caps `0xff`. The control used V1 routing. Mode 3 was the
experimental branch before adding the opt-in switch. Default was the branch with the
switch off. The K=0 Mode 3 rows also use V1 because a single row cannot shrink.
Only the fallback and compatibility tests below used the older image. Every acquisition
ran under the exclusive card queue.

B=1, context 4,096, prefill tile 64, BF16 KV, FP32 recurrent state, NVMe PLE,
greedy, no thinking, no vision. DFlash2 used BF16 weights, checkpoint verification,
8,192 positions and the MTP gate off. BF16 uses BF16 throughout the target weights.
Hybrid uses BF16 dense, FP8 routed experts and `--lm-head fp8`. FP8 uses per-channel
FP8 dense and FP8 routed weights with the default BF16 head. The same calibration
and cached FP8 weights were used across each precision's runs.

Use `--no-comm-layer --busy-wait 50000 --mme-firmware <image>` and, for Mode 3,
`--mme-buckets-v2` before `--generate`. Add `--flight-recorder <file>
--flight-recorder-mib 64 --flight-recorder-sleep-us 0` before generation for gap
measurements. Generation used `--max-ctx 4096 --prefill tile=64 --chat --no-think
--temperature 0 --max-new 128 --verbose --dump-tokens --ple-tier nvme`, plus model,
kernels, precision, cache and calibration paths. For K>0 add `--spec dflash2`,
the draft model and `--draft-k 7` or `--draft-k 1,3,7`. Preserve prompt order
across runs. The warm-up was 36 tokens, followed by JSON (173), table (116),
Rust (127), Python/math (97) and prose (80).

## Timed generation

Each column is the median of the five prompts after warm-up. Decode excludes the
prefill token. Wall counts all generated tokens over TTFT plus decode, excluding
startup. Clean wall and clean TTFT remove reported recipe compilation, as does
prefill throughput. AL is generated decode tokens per step. Rates are tok/s,
times are ms, memory is the planned HBM total in GiB.

| Weights | K | Arm | Decode | Wall | Clean wall | ms/cycle | AL | TTFT | Clean TTFT | Prefill | GiB | GB/cycle | GB/s | % peak |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| BF16 | 0 | Control | 123.25 | 108.84 | 108.84 | 8.11 | 1.00 | 160.7 | 154.3 | 790.4 | 66.060 | 6.904 | 851 | 34.73% |
| BF16 | 0 | Mode 3 | 129.30 | 112.23 | 114.15 | 7.73 | 1.00 | 158.3 | 139.2 | 833.2 | 66.066 | 6.904 | 893 | 36.44% |
| BF16 | 7 | Control | 159.72 | 105.18 | 138.29 | 17.28 | 2.76 | 165.1 | 146.2 | 793.6 | 68.150 | 20.929 | 1211 | 49.42% |
| BF16 | 7 | Mode 3 | 112.08 | 76.66 | 100.05 | 24.56 | 2.76 | 175.0 | 146.3 | 792.8 | 68.156 | 20.929 | 852 | 34.78% |
| BF16 | 7 | Default | 161.50 | 108.89 | 135.01 | 17.73 | 2.76 | 165.1 | 146.3 | 793.0 | 68.150 | 20.929 | 1180 | 48.18% |
| BF16 | 1,3,7 | Control | 205.84 | 152.09 | 152.09 | 12.10 | 2.49 | 165.0 | 160.9 | 769.6 | 68.150 | 14.173 | 1171 | 47.82% |
| BF16 | 1,3,7 | Mode 3 | 133.36 | 106.76 | 108.39 | 18.48 | 2.49 | 158.1 | 146.8 | 790.5 | 68.156 | 13.897 | 745 | 30.40% |
| BF16 | 1,3,7 | Default | 163.68 | 131.89 | 131.89 | 15.19 | 2.49 | 157.7 | 150.7 | 768.1 | 68.150 | 14.173 | 947 | 38.63% |
| Hybrid | 0 | Control | 122.74 | 106.22 | 107.52 | 8.15 | 1.00 | 160.6 | 160.6 | 790.9 | 35.705 | 5.394 | 662 | 27.02% |
| Hybrid | 0 | Mode 3 | 133.29 | 115.30 | 117.22 | 7.50 | 1.00 | 157.7 | 139.4 | 832.3 | 35.710 | 5.394 | 719 | 29.35% |
| Hybrid | 7 | Control | 172.38 | 107.35 | 141.99 | 17.88 | 2.95 | 164.8 | 149.6 | 775.3 | 37.795 | 13.224 | 740 | 30.19% |
| Hybrid | 7 | Mode 3 | 137.89 | 98.04 | 117.58 | 21.42 | 2.95 | 167.6 | 146.6 | 791.0 | 37.800 | 13.224 | 617 | 25.20% |
| Hybrid | 7 | Default | 186.78 | 110.15 | 151.55 | 16.15 | 2.95 | 164.6 | 146.4 | 792.7 | 37.795 | 13.224 | 819 | 33.42% |
| Hybrid | 1,3,7 | Control | 211.17 | 166.71 | 166.71 | 12.03 | 2.54 | 164.2 | 157.8 | 773.6 | 37.795 | 9.929 | 825 | 33.69% |
| Hybrid | 1,3,7 | Mode 3 | 172.22 | 139.04 | 139.04 | 14.71 | 2.54 | 156.0 | 145.9 | 794.7 | 37.800 | 9.563 | 651 | 26.55% |
| Hybrid | 1,3,7 | Default | 209.35 | 166.02 | 166.02 | 12.37 | 2.54 | 156.1 | 146.1 | 794.1 | 37.795 | 9.929 | 802 | 32.75% |
| FP8 | 0 | Control | 130.99 | 104.27 | 108.55 | 7.63 | 1.00 | 211.3 | 140.2 | 827.5 | 34.871 | 4.499 | 589 | 24.05% |
| FP8 | 0 | Mode 3 | 131.53 | 114.02 | 115.54 | 7.60 | 1.00 | 157.1 | 141.6 | 819.5 | 34.877 | 4.499 | 592 | 24.16% |
| FP8 | 7 | Control | 144.34 | 106.63 | 124.80 | 19.56 | 2.76 | 163.4 | 148.0 | 783.9 | 36.961 | 12.329 | 630 | 25.72% |
| FP8 | 7 | Mode 3 | 122.18 | 97.60 | 105.57 | 22.12 | 2.76 | 173.0 | 147.4 | 787.0 | 36.967 | 12.329 | 557 | 22.75% |
| FP8 | 7 | Default | 173.81 | 114.95 | 141.42 | 15.78 | 2.76 | 163.6 | 147.1 | 788.4 | 36.961 | 12.329 | 782 | 31.90% |
| FP8 | 1,3,7 | Control | 197.69 | 160.24 | 160.24 | 12.49 | 2.49 | 158.7 | 147.0 | 789.1 | 36.961 | 8.740 | 695 | 28.36% |
| FP8 | 1,3,7 | Mode 3 | 162.66 | 135.51 | 135.51 | 14.80 | 2.49 | 159.3 | 147.4 | 786.8 | 36.967 | 8.668 | 583 | 23.81% |
| FP8 | 1,3,7 | Default | 201.89 | 159.54 | 159.54 | 12.20 | 2.49 | 158.9 | 147.1 | 788.2 | 36.961 | 8.740 | 739 | 30.15% |

Traffic is **modeled effective traffic** from the Qwen4 step and speculative-step
graph readouts, weighted by each prompt's actual width counts. GB/s divides those
bytes by measured decode time. Peak is 2,450 GB/s. These are estimates, with no
physical transaction counter. In particular, independent uniform top-8 draws
from 256 experts predict 57.42 distinct experts for T=8. The BF16 control trace
suggests only 34.39. The table can overstate real bandwidth substantially.

### BF16 adaptive repeat

The initial default run fell to 163.68 tok/s. Its dominant same-width K=3
device span was 11.410 ms against 11.403 ms in the control, but the p99 signal
gap was 50.195 ms against 0.924 ms. To check sensitivity to warm-up, the branch
and then the control each ran the six-prompt sequence twice in one process.
Both sequences matched all 735 reference IDs per arm. On the second pass the
K=3 p99 gap was 0.790 ms for the branch and 0.789 ms for the control. This
makes the initial result unsuitable as an estimate of persistent device cost.
The repeat does not establish a throughput advantage for either V1 client.

| Arm | Pass | Decode | Wall | ms/cycle | AL | TTFT | Prefill | GiB | GB/cycle | GB/s | % peak |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Default | 1 | 199.67 | 151.02 | 12.08 | 2.49 | 155.1 | 796.2 | 68.150 | 14.173 | 1,147 | 46.80% |
| Control | 1 | 206.26 | 159.86 | 11.99 | 2.49 | 156.7 | 799.0 | 68.150 | 14.173 | 1,183 | 48.29% |
| Default | 2 | 208.88 | 162.97 | 11.92 | 2.49 | 129.0 | 935.8 | 68.150 | 13.897 | 1,183 | 48.27% |
| Control | 2 | 207.53 | 162.31 | 11.99 | 2.49 | 128.7 | 936.3 | 68.150 | 14.035 | 1,183 | 48.27% |

## Untimed device attribution

A separate JSON run used `--no-eos --profile-steps 5-20:<file>`. Values in ms are
medians over 16 launches, from embedding to the final compute event. Union counts
concurrent MME and TPC work once. Neither excludes both compute engines. Idle also
excludes DMA. W12 and W3 are the unions of the 40 per-layer first-to-last intervals.
Plan is time in the TPC routing planner. The final two columns come from the timed
flight recorder, using device signal span and the signal gap between consecutive
same-width launches after warm-up. Independent medians need not add up.

| Weights | K=7 arm | Span | MME | TPC | Union | Neither | Idle | W12 | W3 | Plan | Signal span | Gap |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| BF16 | Control | 15.530 | 10.168 | 3.617 | 13.608 | 1.923 | 1.908 | 3.490 | 3.057 | 0.539 | 15.331 | 1.004 |
| BF16 | Mode 3 | 20.563 | 13.538 | 3.697 | 17.043 | 3.542 | 3.527 | 5.920 | 5.514 | 0.564 | 20.213 | 1.166 |
| Hybrid | Control | 15.089 | 9.120 | 4.121 | 13.044 | 2.046 | 2.031 | 3.046 | 2.809 | 0.576 | 14.923 | 0.987 |
| Hybrid | Mode 3 | 20.158 | 11.436 | 4.166 | 15.409 | 4.759 | 4.744 | 5.514 | 5.260 | 0.589 | 19.841 | 1.139 |
| FP8 | Control | 15.341 | 8.708 | 4.506 | 13.063 | 2.278 | 2.238 | 3.064 | 2.813 | 0.536 | 15.184 | 1.166 |
| FP8 | Mode 3 | 20.412 | 10.989 | 4.534 | 15.362 | 5.050 | 5.011 | 5.524 | 5.268 | 0.580 | 20.045 | 0.939 |

The TPC assigns one slot per expert in first-use order and retains the inverse
mapping. Both MMEs use the actual row count. The graph still reserves fixed-pitch
buffers, and the static recipe still submits empty descriptors. At T=8, 40 layers
times two projections times 64 slots gives 5,120 routed descriptors per launch.
In the BF16 control, classifying slots by median of four MME durations above
1.15 µs gave one contiguous occupied prefix per group and matching W12/W3 totals.
That estimates 22,011 occupied and 18,949 empty slots per projection over 640 groups.

Two dispatch costs are reproducible on the same image. The BF16 median time between
successive earliest MME starts, in µs, changed as follows.

| Slot transitions | W12 V1 | W12 mode 3 | W3 V1 | W3 mode 3 |
|:--|--:|--:|--:|--:|
| [First eight starts to their successors](https://github.com/Josephur/G2CFirm/issues/2) | 1.748 | 3.120 | 1.520 | 2.823 |
| [Indices 56 through 62 to their successors](https://github.com/Josephur/G2CFirm/issues/3) | 0.777 | 1.337 | 0.766 | 1.314 |

These are dispatch intervals. They do not identify an individual ARC instruction.
Gaudium also synchronizes and uploads the per-recipe table and slots on a width
change. Median switch gaps rose from 0.468 to 2.428 ms in hybrid and 0.448 to
2.518 ms in FP8. This cost is separate from the fixed-width slowdown.

## Exactness and limits

* Compared lengths and every generated ID, including warm-up, against the control
  K=0 stream within **each** precision. There were zero differences across K=0,
  K=7 and adaptive for both binaries. Each policy produced 735 BF16, 726 hybrid
  and 728 FP8 tokens. Both default speculative runs per precision also matched.
  With the explicit switch, FP8 K=7 matched all 728 IDs on both V2 and the older
  `0x7f` fallback. No comparison across different precisions is implied.
* A separate BF16 B=2 run compared two 64-token responses with their solo K=0
  references. Both matched at K=0 and adaptive. The recipes included T=2, 4 and
  16 with batched GDN replay. Single-lane speculation exercised T=2, 4 and 8.
  T=12 has simulator and table coverage only. The SDK kernel simulator passed
  all 30 cases.
* Full FP8 K=0 teacher forcing on a 16-token prefix and 1,708 scored positions
  from the quality prose and code samples gave NLL 1.291630, PPL 3.638712 and
  68.62% top-1 agreement in both runs. This checks unchanged single-row behavior.
  It does not measure PPL for a multi-row mode 3 graph.
* Both ARC hearts and capabilities must pass the pinned
  [G2CFirm contract](https://github.com/Josephur/G2CFirm/blob/47989d3/docs/FIRMWARE_V2_AND_DIRECT_SCAL_RESULTS.md).
  The live planner emits the stable permutation on the TPC to avoid a host routing
  round trip. The host validates both static templates, operand spans, expert table,
  slot bounds and both ARC completion deltas. Only audited templates are admitted.
  The V2 image self-test finished each ARC at 14 descriptors, nine patched, one
  skipped, zero faults. The older image finished at five, two, one and zero.

## Dense FP8 eligibility

The V2 dense-bias self-test wrote register `0xB298` and recovered the exact
expected BF16 results for all seven supported products, powers of two with
exponents −16, −12, −8, −4, 0, 4 and 8. Passthrough was restored. One bias pair
can represent only one scalar product per descriptor. The pack and T=8 recipe
audit found fewer descriptors than distinct products in **every** matrix.

| Matrix | Count | Distinct scales per matrix | Descriptors per matrix | Eligible aligned 128-channel groups |
|:--|--:|--:|--:|--:|
| W_qkvz | 30 | 5–8 | 3 | 0 / 2,880 |
| W_down shared | 40 | 4–7 | 1 | 0 / 640 |
| W_qg | 10 | 5–6 | 2 | 0 / 640 |
| W_k | 10 | 3–6 | 1 | 0 / 40 |
| W_v | 10 | 3–6 | 1 | 0 / 40 |

Only 133,727 of 542,720 individual products fit. Retain the per-channel TPC
operations. The live dense patch is exercised by the self-test. There is no
automatic graph rewrite for other packs. Reproduce the offline audit from the
Rust crate with `cargo run --locked --example q4_dense_scales -- <pack>
<activation-scales> <T8-recipe>`.
