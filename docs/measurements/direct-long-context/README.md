# Qwen3.8-27B Direct at 262,144 positions

The [FP8 prefill follow-up](prefill.md) compares the split recurrent
kernels with this build and a matched Wave run. A later build processes
FP8 prompts about 1.8 times as fast as the one measured here. See
[FP8 prompts in 512-row tiles](../direct-prompt-tiles/README.md).

Processing a fresh 261,984-token prompt took **126.90 seconds in FP8**
and **221.89 seconds in BF16**. The first Direct implementation at
this context size needed 341.53 and 357.21 seconds respectively. All
eight prompt and precision pairs returned the same 32 output IDs as
their earlier Direct runs.

## Scope and controls

One Gaudi 2, one lane, dense Qwen3.8-27B, stock MME and DSpine with
a 16-row draft block. The verifier checked up to seven or fifteen
proposals per step. The dense weights and drafter used the precision
in each row. Both targets used a BF16 vocabulary projection, BF16 KV
and FP32 recurrent state. The FP8 drafter used an FP8 readout.
The host vision tower was enabled. The measured prompts were text only.

Each row represents **one complete request per build** with zero
reused tokens. Position 262,144 is the configured limit. Reserving
128 positions for verification and 32 for output leaves 261,984
positions for input. We used greedy decoding with thinking disabled,
seed 2745, live Radar, Mind Reader, draft previews and Observatory.
The model was loaded before timing. These timings exclude queueing,
loading and network latency. Use them as point measurements.

The updated executable used [G2CFirm-SDK 4b5e01c5](https://github.com/Josephur/G2CFirm-SDK/commit/4b5e01c57c77bcf9e4a3f0e2f580465470f339a6).
Its SHA-256 starts with `8c17d267d11b`. The earlier FP8 build was
`1c583797`. Earlier BF16 used `ff3ad951` for the first three
lengths and the completed `cc409acc` run at 261,984. Some earlier
builds logged timing by phase. We retained the completed longest
BF16 result when a duplicate run was stopped early. No interrupted
trial contributed an extrapolated time. The packaged build
`2fbc09d5e075` changed how the parent matches a worker's memory plan
and repeated the 8,192-token checks in both precisions.

## Fresh input

TTFT is the updated engine time to first token, including reset.

| Target | Input | Earlier s | Updated s | Earlier tok/s | Updated tok/s | Speedup | TTFT s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 | 8,192 | 2.435 | 1.806 | 3,365 | 4,537 | 1.35× | 1.806 |
| FP8 | 32,768 | 13.761 | 8.224 | 2,381 | 3,984 | 1.67× | 8.225 |
| FP8 | 131,072 | 105.458 | 46.199 | 1,243 | 2,837 | 2.28× | 46.200 |
| FP8 | 261,984 | 341.530 | 126.896 | 767 | 2,065 | 2.69× | 126.897 |
| BF16 | 8,192 | 2.925 | 2.362 | 2,801 | 3,468 | 1.24× | 2.362 |
| BF16 | 32,768 | 15.712 | 10.947 | 2,086 | 2,994 | 1.44× | 10.947 |
| BF16 | 131,072 | 113.260 | 72.555 | 1,157 | 1,806 | 1.56× | 72.556 |
| BF16 | 261,984 | 357.210 | 221.893 | 733 | 1,181 | 1.61× | 221.894 |

These runs compare two Direct implementations. The earlier
[Wave single-code measurement](../kv-k8v4-292/README.md) reached
4,914 tok/s at 120,251 tokens and 3,525 tok/s at 240,353 with FP8
weights and BF16 KV. It used different prompts, lengths and decoding
settings. These Direct results do not establish parity with Wave.

## Where the time went

The target now uses batched FP32 recurrence on long prompt tiles,
keeps selected projection inputs in SRAM, and reads groups of four
4,096-position KV pages in place for full tiles. The FP8 prompt path
after the first page uses BF16 scores and temporary FP8 probabilities
and values. Stored KV and verification precision stay unchanged.
Radar processes completed key blocks while the following prompt tile
runs. It can retain summaries on a validated prefix hit.

The first three timing columns below cover prefill. Target and drafter
times include waiting for their device submissions. The remainder
includes host work and synchronization. The final column measures the
first verification step **after** the first output token and includes
readouts. At the longest length, processing Radar summaries during
prefill removed a delay of about 7.8 seconds from this step.

| Target | Input | Target s, earlier → updated | Drafter s | Remainder s | First step ms, earlier → updated |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 | 8,192 | 2.367 → 1.735 | 0.015 | 0.056 | 272.3 → 34.9 |
| FP8 | 32,768 | 13.342 → 7.831 | 0.059 | 0.334 | 1,012.1 → 37.8 |
| FP8 | 131,072 | 102.314 → 44.028 | 0.236 | 1.935 | 3,946.6 → 54.4 |
| FP8 | 261,984 | 331.535 → 121.387 | 0.472 | 5.037 | 7,862.4 → 68.3 |
| BF16 | 8,192 | 2.855 → 2.292 | 0.015 | 0.056 | 281.9 → 44.5 |
| BF16 | 32,768 | 15.273 → 10.550 | 0.059 | 0.337 | 1,019.7 → 47.7 |
| BF16 | 131,072 | 110.018 → 70.411 | 0.236 | 1.909 | 3,955.5 → 64.0 |
| BF16 | 261,984 | 347.218 → 216.328 | 0.471 | 5.094 | 7,870.7 → 77.9 |

Physical HBM traffic, MME and TPC active intervals, idle intervals
and the isolated host launch gap were unavailable in these captures.
The submission totals cannot establish achieved GB/s or utilization.

## Short replies

Arrows compare earlier and updated runs. Decode rate covers the 31
tokens after the first token. AL here counts accepted draft tokens
per verification step. The counts show accepted and proposed tokens
for the updated build. End-to-end engine rate divides all 32 output
tokens by TTFT plus the decode loop. The long first-step delay
strongly affects these short replies.

| Target | Input | Decode tok/s | ms/step | AL | Accepted / proposed | Engine end-to-end tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 | 8,192 | 85.4 → 261.0 | 90.78 → 29.70 | 6.75 → 6.75 | 27 / 52 | 11.437 → 16.627 |
| FP8 | 32,768 | 27.4 → 224.1 | 283.17 → 34.58 | 6.75 → 6.75 | 27 / 36 | 2.149 → 3.826 |
| FP8 | 131,072 | 7.2 → 100.8 | 716.72 → 51.26 | 4.17 → 4.17 | 25 / 58 | 0.292 → 0.688 |
| FP8 | 261,984 | 3.6 → 73.3 | 1213.44 → 70.51 | 3.43 → 4.17 | 25 / 50 | 0.091 → 0.251 |
| BF16 | 8,192 | 77.1 → 197.3 | 100.48 → 39.28 | 6.75 → 6.75 | 27 / 52 | 9.618 → 12.701 |
| BF16 | 32,768 | 26.5 → 175.4 | 292.40 → 44.19 | 6.75 → 6.75 | 27 / 36 | 1.896 → 2.877 |
| BF16 | 131,072 | 7.1 → 84.9 | 726.43 → 60.86 | 4.17 → 4.17 | 25 / 58 | 0.272 → 0.439 |
| BF16 | 261,984 | 3.6 → 54.4 | 1223.08 → 81.39 | 3.43 → 3.43 | 24 / 65 | 0.087 → 0.144 |

## Memory and correctness

| Target | Earlier GiB | Updated GiB | Weights | KV | State | Scratch | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 | 52.87 | 52.86 | 32.26 | 16.20 | 0.63 | 3.65 | 0.12 |
| BF16 | 75.56 | 75.55 | 55.10 | 16.20 | 0.63 | 3.50 | 0.12 |

These are planned HBM allocations with one prefix slot. Categories
are rounded separately. The stock command allocations including
setup were 124,149,760 bytes in FP8 and 129,245,184 bytes in BF16.
The driver reset counter stayed unchanged.

* All fresh answers contained the codes near 2%, 50% and 96% of the
  input. The long-context test covers retrieval of those three codes.
* For each of the eight fresh prompts we replayed the whole cached
  prefix with K=0, DSpine with readouts disabled, and DSpine with
  readouts enabled. All 32 requests agreed within each prompt and
  precision. Cached active Radar and probe values matched the fresh
  replies. All 403 Observatory frames arrived. Cached time to first
  token was 3.96–5.26 ms with readouts enabled.
* The cached K=0 replays check decoding from the same prompt state.
  Separate fresh K=0 checks covered page boundaries, seeded sampling
  and images. In the packaged server, red and blue images followed by
  text gave 120 identical tokens per precision across DSpine with
  readouts on, off and K=0. An 8,192-token fresh prompt per precision
  matched all 32 IDs from the measured executable.
* A different prompt calculation can change model output. These
  checks establish neither general numerical equivalence nor a
  perplexity or task-quality result.

## Reproduce the four fresh prompts

Use a loaded [Direct DSpine model](../../g2cfirm.md#qwen38-direct-dspine)
at 262,144 positions. Select the same precision and readout options
on both builds. Run the [screening client](../../../tools/bench/direct_prefill.py)
from the repository root, providing the server URL and model ID.

```sh
python3 tools/bench/direct_prefill.py --server "$URL" --model "$MODEL" --insight --output first.jsonl
python3 tools/bench/direct_prefill.py --server "$URL" --model "$MODEL" --insight --reference first.jsonl --output trial.jsonl
```

The client disables prefix storage to keep each prompt fresh. The
measurements above allowed storage for subsequent controls and verified
zero initial hits. The client checks for the three codes, records the
output IDs and client wall time and compares cumulative progress at
equal token counts. Starting at 8,192 tokens, a slowdown over 8%
sustained for at least 2,048 more tokens closes the request and stops
the sweep. A slow completed case or a missing code also stops the
sweep. Keep the partial record for diagnosis. Only full requests
qualify a length.
