# Qwen4 Direct token scheduling

The new schedule took **5.948 ms per generated token**, down from
6.774 ms on the previous Direct schedule. The time between submission
and completion fell by 0.825 ms. Host time outside the sequence stayed
near 0.062 ms.

## Workload

One Gaudi 2 HL-225, Qwen4-35B-A3B, one lane, 4,096 positions, BF16
dense and expert weights, BF16 output head and KV, FP32 recurrent
state. Greedy K = 0 emits one token per decode step. These results cover
the Direct token plan with the G2R1 Reports reader and stock NIC image.
Both builds use G2CFirm-SDK `6181e1fd` and the same kernel objects,
coefficients, model, reader and CPU affinity.

The control is `7ba246ed` and the candidate is `e51ddf4e`. Each of
eight fresh processes ran six text prompts twice, with at most 128
new tokens per reply. The order was ABBA BAAB, control first. Score
the last five replies of the second pass in each process. Medians
below cover 20 replies per version. End-to-end rate includes the time
to first token and all generated tokens. Model loading is separate.

| Metric | Previous Direct | New schedule |
|---|---:|---:|
| Decode, tokens/s | 147.61 | 168.12 |
| End to end, tokens/s | 78.29 | 89.17 |
| First token, ms | 774.90 | 680.05 |
| Input tokens per second to first token | 149.70 | 170.58 |
| Decode step, ms | 6.774 | 5.948 |
| Sequence, ms | 6.712 | 5.886 |
| Submission to completion, ms | 6.677 | 5.852 |
| Emitted tokens per step | 1 | 1 |
| HBM plan, GiB | 65.61 | 65.61 |
| Peak host RSS, MiB, median per process | 440.0 | 440.5 |
| Ready time, s, median per process | 41.34 | 41.85 |
| Estimated logical decode traffic, GB/s | 1,019 | 1,161 |
| Logical rate as a fraction of 2,450 GB/s | 41.6% | 47.4% |

All 20 matched requests decoded faster, with gains from 13.80% to
13.93%. End-to-end gains ranged from 13.74% to 14.17%. Rates, times
and memory plans come from card runs. Logical traffic is an estimate
using 6.904 GB per decode step. These runs did not measure physical
HBM traffic, combined engine activity or idle time inside the sequence.
The 48 MiB SRAM allocation retained 19.54 MiB of weights and
27.53 MiB of scratch.

## What changed

* Six instruction windows group 23 authenticated TPC programs. Each
  entry retains its tensor layout, scalar arguments and local memory mode.
* The scheduler pairs 120 narrow projections with identical activation
  inputs and independent outputs. Each pair occupies one physical work
  descriptor. The route publisher accounts for that change before the
  next expert train.
* The SDK checks 122 adjacent pairs for independent execution.
  The full token program drops from 1,567 to 1,447 nodes, from 27 to 25
  completion increments and from 1,516 to 1,276 command pages. It still
  fits in one submission. Per engine, 640 routed descriptors remain,
  and ordinary descriptors drop from 837 to 717.

## Correctness and limits

All 11,680 generated token IDs across both passes of the eight runs
matched the stored reference. A separate 128-step comparison matched
the full logits digest at each step (31,784,960 values) and all 262,144
hidden values. The serving check matched all 19,840 ordered expert
selections, 31 Radar maps and 217 Mind Reader values on the greedy
control. Seeded requests with 400 and 2,809 input tokens produced
identical replies with readouts on and off. No reset was observed.

The timing figures apply to the single-row text route. They do not
measure speculative decoding, concurrent lanes, the optional readouts
or other execution plans. The [Direct-SCAL command](../../g2cfirm.md#direct-scal)
shows the model and schedule options.

## Follow-up measurements

[Precision and expert dispatch screens](precision.md) compare FP8
experts, FP8 output projection and a BF16 TPC expert path against
the Direct token schedule. They include changes in individual task
answers and the reasons for keeping the BF16 control.
