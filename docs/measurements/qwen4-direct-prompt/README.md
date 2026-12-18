# Qwen4 Direct prompt processing

Increasing the largest prompt pass from 32 to 64 rows cut the time to first
token in all 104 matched requests on one Gaudi 2 HL-225. The median paired
reduction was 17.5% for the first token and
7.6% for the full 24-token response. The tradeoff
is 7.17 GiB of extra HBM.
The improvement came from prefill and reset. Total decode time changed by
-7.97 ms across all 104 requests.

## Workload

Both builds ran the [Qwen4-35B-A3B Direct DFlash2](../qwen4-direct-dflash2/README.md)
server with one lane, 4,096 positions, BF16 dense weights, experts, head,
KV and five-layer drafter, FP32 recurrent state, block size eight and
98,304 draft rows. Each used SDK `6181e1fd`, H6, the Reports MME image
`abcfd127`, Observer NICs and Observatory. The timed requests used greedy
chat without thinking, prefix reuse, readouts or previews. Requests used
the same chat template and inputs in each pair. The seed was the prompt
length plus 45.

Run four fresh loads in order 32, 64, 64, 32. Discard three warmups of
128 prompt tokens per load. Send all 26 lengths below in both directions,
reversing the starting order in the second pair. This gives four
comparisons at each length. Short inputs repeat a word. Longer inputs ask
for more entries in a synthetic shift log, padded to the indicated length
after templating. The timings exclude weight upload, queue time and model
switching. One interrupted control load ended during warmup and was
repeated in full.

## Results

Each row shows medians. First token is measured by the engine. Client
time runs from sending the local HTTP request through receiving the final
stream event. Percentage reductions use the median of paired changes.

| Prompt tokens | First token, 32 (ms) | First token, 64 (ms) | Reduction | Client, 32 (ms) | Client, 64 (ms) |
|---:|---:|---:|---:|---:|---:|
| 24 | 36.92 | 35.05 | 5.1% | 143.59 | 141.34 |
| 32 | 37.14 | 35.23 | 5.3% | 167.79 | 165.38 |
| 33 | 45.53 | 43.47 | 4.5% | 156.64 | 154.17 |
| 34 | 45.62 | 43.67 | 4.3% | 178.47 | 176.03 |
| 36 | 46.84 | 44.90 | 4.2% | 165.50 | 163.08 |
| 37 | 49.53 | 47.69 | 3.8% | 188.68 | 186.52 |
| 40 | 49.91 | 47.98 | 3.9% | 238.82 | 236.30 |
| 41 | 57.64 | 50.45 | 12.4% | 177.57 | 171.13 |
| 44 | 59.04 | 50.64 | 14.2% | 226.16 | 218.18 |
| 47 | 61.62 | 50.78 | 17.5% | 170.97 | 161.02 |
| 48 | 61.97 | 50.83 | 17.9% | 188.37 | 178.04 |
| 64 | 68.48 | 50.78 | 25.9% | 176.51 | 159.47 |
| 65 | 76.91 | 59.90 | 22.1% | 253.98 | 236.33 |
| 86 | 104.53 | 87.04 | 16.6% | 216.94 | 199.46 |
| 96 | 104.58 | 87.38 | 16.3% | 228.12 | 210.82 |
| 97 | 113.25 | 95.82 | 15.4% | 196.76 | 179.38 |
| 104 | 118.81 | 101.20 | 14.8% | 229.99 | 212.19 |
| 128 | 138.82 | 105.16 | 24.3% | 246.70 | 213.59 |
| 161 | 181.02 | 146.76 | 19.0% | 301.33 | 266.74 |
| 192 | 206.78 | 156.26 | 24.5% | 306.37 | 256.50 |
| 256 | 274.40 | 207.41 | 24.4% | 386.58 | 320.04 |
| 385 | 418.11 | 318.93 | 23.7% | 515.57 | 416.34 |
| 512 | 546.30 | 412.66 | 24.5% | 646.21 | 513.21 |
| 1025 | 1102.86 | 834.70 | 24.3% | 1201.73 | 933.39 |
| 2047 | 2187.11 | 1651.83 | 24.5% | 2318.98 | 1784.28 |
| 3944 | 4234.38 | 3210.81 | 24.2% | 4351.71 | 3328.11 |

For prompts up to 40 tokens, the median paired reduction to first token was
4.3%. For 256 to 3,944 tokens, the median reductions
were 24.3% to first token and 21.4%
for the whole reply. The following rates are per-request medians unless
marked as totals.

| Measure | 32 rows | 64 rows |
|---|---:|---:|
| Prompt tokens/s | 856.8 | 1019.8 |
| Decode tokens/s | 201.56 | 202.38 |
| Output tokens/s including first token | 105.74 | 113.92 |
| Output tokens/s at the client | 105.31 | 113.40 |
| Decode ms/step | 9.706 | 9.732 |
| Committed tokens/step | 1.917 | 1.917 |
| Estimated decode GB/s | 980.5 | 978.6 |
| Estimated share of 2,450 GB/s (%) | 40.0 | 39.9 |
| Total client time (ms) | 54,335.1 | 44,726.0 |
| HBM plan including SDK reservations (GiB) | 72.27 | 79.43 |

The bandwidth estimate counts 4,638,015,488 dense bytes per target step,
3 MiB per active routed descriptor and 962,068,480 bytes per drafter
submission during decode. The counters record routed work and elapsed
time. They do not measure physical HBM bytes, MME or TPC busy time, or
the host launch gap.

## Why it works

A 64-row pass shares an expert weight read across up to eight rows per
slot. With 512 assignments to at most 256 experts, even the worst case
uses at most 288 slots. Five lists of 64 cover that bound. Splitting
the target at layer 20 keeps each half within the existing command
limits. The second half starts after the first drains. The readout uses
two groups of 32 rows. The new post kernel visits two panels to stay
within the vector memory budget.

With 33 to 40 input tokens left, the scheduler uses 32 rows and a short
tail. It switches to 64 at 41. The per-request reset still clears real
KV, recurrent state and replay data. It skips clearing temporary K/V
gather outputs after load because the gather overwrites every slot,
including padding. This also benefits short prompts.

## Checks

The 104 timed pairs matched all 2,496 output IDs and 1,296 recorded
routing decisions across all 40 layers. Both runs accepted 1,096 of
2,560 proposals. An independent set of 93 requests per build covered
32 input lengths, seeded sampling, K=0 and active readouts. The builds
matched all 2,232 token positions, 1,694 routing records, 77 Radar maps
and 1,127 Mind Reader values. The K=0 comparison uses the same precision.
The simulator checked the new post kernel against two 32-row passes
on 786,432 BF16 outputs with guards. The device reset counter stayed
unchanged.

This changes the Direct DFlash2 program, including its K=0 fallback.
The standalone single-token plan, other model families, context limit,
firmware and SDK pin are unchanged. Rebuild the TPC kernel set together
with the executable.
