# Qwen3.8-27B FP8 prompt processing

## What changed

A 256-row tile on the earlier Direct build took 60.75 ms near the
5,120-token position. The 48 recurrent layers and their feed-forward
networks took 42.33 ms. Paged attention products, softmax and value
packing together took 6.70 ms. These are submission-to-drain timings
from one Gaudi 2. The wall time is the median over 15 unmarked
tiles. Queue intervals include waits. They cannot distinguish physical
engine activity from stalls or give a measured HBM bandwidth.

The new Direct path splits the work before and after the recurrent
matrix products. It runs convolution over groups of channels, then
normalizes the resulting rows. On the output side one pass computes
the normalization factors and a separate pass applies the gate and
writes FP8 values. A partially filled tile advances the convolution
state only over its valid prefix. This applies to both single and
paired 256-row tiles on the long FP8 path.

## Matched Wave control

We ran the same four [three-code retrieval prompts](README.md) on
Wave with Qwen3.8-27B FP8, BF16 KV, FP32 recurrent state and DSpine
using a 16-row block. The FP8 drafter also used an FP8 readout.
One request was active at a time. Wave reserved two lanes and
92.43 GiB of HBM. Direct reserved one lane. Both had vision enabled
and received text only. Each request specified greedy decoding, seed
2745, thinking off, Radar, Mind Reader and draft previews, and
returned 32 tokens. The Wave server ran the same release executable
as the previous Direct deployment, SHA-256 prefix `2fbc09d5e075`.
The Wave client disabled prefix reuse. The Direct client requested
prefix storage for the replay checks. Every timed prefill reported
zero reused tokens.

| Input tokens | Wave prefill s | Prefill tok/s | TTFT s | Decode tok/s | ms/step | Steps | End-to-end tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1.090 | 7,512 | 1.093 | 197.6 | 52.30 | 3 | 25.602 |
| 32,768 | 4.958 | 6,610 | 4.960 | 147.0 | 42.18 | 5 | 6.188 |
| 131,072 | 27.822 | 4,711 | 27.825 | 110.6 | 46.71 | 6 | 1.139 |
| 261,984 | 79.989 | 3,275 | 79.991 | 150.4 | 34.35 | 6 | 0.399 |

These are single observations. TTFT and end-to-end rates use the
engine clock and exclude queue time and host prefix saves after the
response. Wave used two 512-row tiles in flight, with sixteen
attention groups, BF16 scores and FP8 probabilities. The Wave
log recorded decode recipe waits at 8K, 32K and 128K. Treat those
decode rates as observed request behavior. The reported draft
counters can extend past the final output limit. The 31 tokens
emitted after the first token give 10.33, 6.20, 5.17 and 5.17
emitted tokens per step respectively.

The four Wave answers matched the previous Direct build at all 128
output positions. This check covers these prompts only. Sampled answers
can differ across backends.

## Direct before and after

The split kernels increased FP8 prefill throughput by **13.0% at 8,192
tokens** and **5.0% at 261,984 tokens**. Wave still processed fresh
prompts faster at all four lengths. At the longest length the split
saved 6.03 seconds of prefill and left a 40.87-second gap to Wave.
The BF16 control retained its original kernels and was 0.2–0.8%
slower on this run.

The earlier Direct executable was `8c17d267d11b` from the
[long-context measurements](README.md). The split build was
`2bac5c5de08b`. Both used SDK `4b5e01c5` and the same images.
Both precision settings used a BF16 target vocabulary projection,
BF16 KV, FP32 recurrent state and a matching precision drafter.
Both ran one request per model at a time. The prompt limit reserves
128 positions for verification and 32 for output.

| Target | Input tokens | Earlier s | Split build s | Earlier tok/s | Split build tok/s | TTFT s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 | 8,192 | 1.806 | 1.599 | 4,537.0 | 5,124.5 | 1.599 |
| FP8 | 32,768 | 8.224 | 7.434 | 3,984.2 | 4,407.7 | 7.434 |
| FP8 | 131,072 | 46.199 | 43.051 | 2,837.1 | 3,044.5 | 43.052 |
| FP8 | 261,984 | 126.896 | 120.862 | 2,064.6 | 2,167.6 | 120.863 |
| BF16 | 8,192 | 2.362 | 2.371 | 3,467.8 | 3,454.6 | 2.371 |
| BF16 | 32,768 | 10.947 | 11.030 | 2,993.5 | 2,970.8 | 11.030 |
| BF16 | 131,072 | 72.555 | 72.954 | 1,806.5 | 1,796.6 | 72.955 |
| BF16 | 261,984 | 221.893 | 222.269 | 1,180.7 | 1,178.7 | 222.270 |

The table below reports the same requests. The first token comes
from prefill. Decode covers the remaining 31 tokens. AL counts
accepted draft tokens per launch. The end-to-end rate divides 32 by
engine TTFT plus decode time in seconds.

| Target | Input tokens | Earlier decode tok/s | Split build decode tok/s | Split build ms/step | Steps | AL | Earlier end-to-end tok/s | Split build end-to-end tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 | 8,192 | 260.98 | 261.04 | 29.69 | 4 | 6.75 | 16.627 | 18.632 |
| FP8 | 32,768 | 224.13 | 224.12 | 34.58 | 4 | 6.75 | 3.826 | 4.226 |
| FP8 | 131,072 | 100.80 | 100.42 | 51.45 | 6 | 4.17 | 0.688 | 0.738 |
| FP8 | 261,984 | 73.27 | 73.06 | 70.72 | 6 | 4.17 | 0.251 | 0.264 |
| BF16 | 8,192 | 197.31 | 196.40 | 39.46 | 4 | 6.75 | 12.701 | 12.652 |
| BF16 | 32,768 | 175.39 | 173.89 | 44.57 | 4 | 6.75 | 2.877 | 2.855 |
| BF16 | 131,072 | 84.89 | 83.83 | 61.63 | 6 | 4.17 | 0.439 | 0.436 |
| BF16 | 261,984 | 54.41 | 54.22 | 81.68 | 7 | 3.43 | 0.144 | 0.144 |

Long FP8 reserves an additional 21 MiB of recurrence scratch for three
disjoint pairs of buffers. The HBM plan totals 52.89 GiB for FP8 and
75.55 GiB for BF16. At full coverage, the FP8 program with host vision
used 29,892 command pages and 38 code windows. Text-only used 29,942
pages and 38 windows. BF16 with host vision used 31,041 pages and 31
windows. The short-context and BF16 layouts keep their earlier scratch
sizes.

## Output checks

Every fresh answer contained all three codes and matched the earlier
Direct run, covering 256 generated positions across both precisions.
For each fresh prompt, three full-prefix hits checked target-only
decoding, DSpine with taps disabled, then DSpine with taps enabled.
All 32 responses had the expected IDs. Active repeats reproduced
the heat maps and probe values. The UI stream parser recovered 82
maps and 3,968 probe values. No Observatory frames were dropped.
The cached target-only run tests decoding from the saved state.
The earlier fresh run checks the change to prefill.

A separate sampling check used six prompts of 8,249 to 9,257 tokens.
Each request generated 128 tokens at temperature 0.7 and top-p 0.9
with no prefix reuse. We replayed the original per-request seeds.
The arithmetic mean of prompt tokens divided by client time to the
first output was 4,463 tok/s on the earlier Direct build, 5,044 on
the split build and 6,549 on Wave. Median client decode rates were
178.8, 179.9 and 196.5 tok/s respectively. Both Direct runs returned
the same text on all six prompts. Wave diverged on all six. This is
a single timing sample per prompt and does not establish quality
equivalence across backends.
