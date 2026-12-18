# Qwen3.8-27B on Direct-SCAL and Wave

One Gaudi 2 HL-225, one request at a time, a 4,096-position allocation,
and DSpine-b16. These measurements cover short prompts, streamed generation,
and a warm model with prefix reuse disabled. They exclude model loading.
The timed build is `d7ecf7ed` with G2CFirm-SDK `6181e1fd`.

For the later prompt algorithm, including longer prompts and cache reuse,
see [the batched FP32 comparison](../direct-prompt/README.md).

## How to read the comparison

* **Wave** uses the serving default. With calibrated draft scales available,
  it selected FP8 layers and an FP8 draft readout on **both** targets.
  **Wave¹** sets `GAUDIUM_DRAFT_FP8=0` on the same BF16 target. Both
  modes were confirmed in the startup log.
* **Direct** uses the target precision for the drafter. It can rank
  proposals over the first 98,304 vocabulary entries while recent text
  stays in range. All scored prompts met that condition. Both backends
  verify against the full 248,320-entry target vocabulary, with a BF16
  target readout, BF16 KV and FP32 recurrent state.
* **First Direct** is one historical run per precision before batched
  prefill and the decode changes. Its requests and output IDs match
  the new Direct run. Use the interleaved Wave and Direct runs for a
  comparison on the same executable.
* **K=0** disables drafting per request on a server that has the drafter
  loaded. The memory figures include it. The Wave K=0 row uses the
  automatic load.

## Method

Each grant starts a fresh HTTP server with one lane, host vision selected,
the stock MME image and the same two-role NIC image. Radar and Mind Reader
are available. Requests turn off insights and thinking. Send six chat
prompts twice, each at temperature zero, seed zero and a 128-token limit,
first with `gaudium_method` set to `"0"` and then with adaptive DSpine.
The inputs have 24, 161, 104, 115, 85 and 68 tokens. Score the final five
prompts of the second pass. They cover JSON, a table, code, math and prose.
Every scored reply reached 128 tokens. Also check the JSON and math prompts
with 96 output tokens, temperature 0.65, top-k 40, top-p 0.9 and seed 91234.

The FP8 order was Direct, Wave, Wave, Direct. The BF16 order was Wave,
Wave¹, Direct, Direct, Wave¹, Wave. Each row below reports medians across
the individual scored responses, ten per current configuration. HBM is
the engine plan, and RSS is the maximum host resident set across runs.
TTFT measures time to first token. Decode counts the 127 tokens after it.
E2E divides all 128 tokens by TTFT plus decode time. Client timing includes
the HTTP stream. AL counts tokens emitted per decode step, including the
target token and clipping the final step to the remaining budget.


## Results

Direct processed the complete set of scored responses at 254.65 tok/s
in FP8 and 167.98 tok/s in BF16. Wave with automatic draft precision
reached 231.46 and 162.44 tok/s respectively. This calculation divides
total output tokens by total server time. It gives greater weight to
slow prompts than a median of per-request rates does.

Direct won 10 of 10 FP8 and 8 of 10 BF16 paired DSpine requests on
server time. On BF16, the median request rate was still 1.1% below
Wave with automatic draft precision. Direct spent 4.4% less time per
step but took 13.7 ms longer to produce the first token. With BF16
draft weights on both sides, Direct won 10 of 10 and improved median
E2E throughput by 6.8%. Wave had lower TTFT throughout.

### DSpine

| Target and path | Decode tok/s | E2E tok/s | Client tok/s | ms/step | AL | TTFT ms | Prefill tok/s | HBM GiB | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP8 First Direct | 210.08 | 171.88 | 171.60 | 21.59 | 4.54 | 163.73 | 614 | 33.65 | 7,204 |
| FP8 Wave | 238.81 | 228.00 | 227.39 | 18.99 | 4.54 | 29.99 | 3,801 | 37.77 | 9,021 |
| FP8 Direct | 252.68 | 235.68 | 235.17 | 18.63 | 4.70 | 42.65 | 2,441 | 33.78 | 7,271 |
| BF16 First Direct | 152.09 | 123.93 | 123.79 | 32.12 | 4.88 | 231.13 | 435 | 56.33 | 10,336 |
| BF16 Wave | 178.62 | 170.45 | 170.12 | 29.60 | 5.29 | 40.53 | 2,744 | 60.57 | 13,344 |
| BF16 Wave¹ | 164.72 | 157.84 | 157.58 | 30.84 | 5.08 | 40.56 | 2,742 | 60.78 | 12,132 |
| BF16 Direct | 179.56 | 168.57 | 168.30 | 28.29 | 5.08 | 54.23 | 1,919 | 56.46 | 10,397 |

### K=0

| Target and path | Decode tok/s | E2E tok/s | Client tok/s | ms/step | AL | TTFT ms | Prefill tok/s | HBM GiB | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP8 First Direct | 63.08 | 34.94 | 34.92 | 15.85 | 1.00 | 1649.54 | 63 | 33.65 | 7,204 |
| FP8 Wave | 67.70 | 67.16 | 67.08 | 14.77 | 1.00 | 29.95 | 3,807 | 37.77 | 9,021 |
| FP8 Direct | 69.41 | 68.37 | 68.30 | 14.41 | 1.00 | 42.30 | 2,460 | 33.78 | 7,271 |
| BF16 First Direct | 40.11 | 22.22 | 22.21 | 24.93 | 1.00 | 2594.23 | 40 | 56.33 | 10,336 |
| BF16 Wave | 40.84 | 40.63 | 40.60 | 24.49 | 1.00 | 40.51 | 2,745 | 60.57 | 13,344 |
| BF16 Direct | 41.85 | 41.45 | 41.42 | 23.89 | 1.00 | 53.88 | 1,932 | 56.46 | 10,397 |

### Logical matrix traffic

| Mode | Target and path | GB/step | GB/s | Share of 2,450 GB/s |
|---|---|---:|---:|---:|
| DSpine | FP8 Wave | 30.26 | 1,593 | 65.0% |
| DSpine | FP8 Direct | 29.50 | 1,583 | 64.6% |
| DSpine | BF16 Wave | 54.59 | 1,844 | 75.3% |
| DSpine | BF16 Wave¹ | 57.46 | 1,863 | 76.0% |
| DSpine | BF16 Direct | 55.93 | 1,977 | 80.7% |
| K=0 | FP8 Wave | 26.93 | 1,823 | 74.4% |
| K=0 | FP8 Direct | 26.93 | 1,869 | 76.3% |
| K=0 | BF16 Wave | 51.26 | 2,093 | 85.4% |
| K=0 | BF16 Direct | 51.26 | 2,145 | 87.6% |

The bandwidth table is an **estimate**. It divides one traversal of
the logical matrix weights per step by the median step time. It includes
the drafter and the selected proposal readout on speculative steps. It
omits activations, KV, placement, repeated reads and on-chip reuse.
There was no physical HBM counter in these runs. The earlier queue
traces include waits and cannot establish the physical engine busy time.

## Correctness and limits

The ten current grants returned 31,728 token IDs in 280 responses.
All 15,864 speculative IDs and all streamed text matched K=0 on their
own backend and precision. Both runs of each configuration repeated
the same answers. All BF16 answers also agreed across backends. In FP8,
four of the five scored prompts produced different text between backends.
Those rates compare the same prompts and output lengths, with different
continuations. The device reset count did not change.

Separate development builds tested the target distributions by forcing
the same continuation at 1,708 positions and reading all 248,320 logits
at each position. Mean KL is from Wave to Direct in nats. These checks
preceded the final changes to prefill and prefix reuse.

| Target | Wave perplexity | Direct perplexity | Mean KL | Top-1 agreement |
|---|---:|---:|---:|---:|
| FP8 | 3.38255 | 3.36373 | 0.004499 | 1,664 / 1,708 |
| BF16 | 3.35365 | 3.35345 | 0.000534 | 1,690 / 1,708 |

On a separate 27-case development suite, Direct passed 22 at each
precision. Wave passed 23 in FP8 and 22 in BF16. One additional FP8
math answer passed on Wave. All four combinations passed the three JSON
checks, three tool-call checks and nine retrieval checks at 512, 2,048
and 3,936 tokens. Each scored 70/128 on an additional arithmetic set.
These small samples do not establish a general quality ranking.

## Prompt processing and serving

The final build reduced prefill time on all 52 affected comparisons
against the previous Direct build by limiting attention to the first
512 keys for the first pair of prompt tiles. On 385–512 input tokens,
median savings were 5.65 ms in FP8 and 12.17 ms in BF16. Tests covered
K=0 and DSpine, both precisions and 16 input lengths through 3,936.
All 768 returned token IDs and 2,176 recorded alternative scores agreed.

With prefix reuse enabled separately, the build matched fresh runs on
ten edited prompts per precision, including reuse through position 3,072
and recovery after a cancelled prefill. Replaying the same 75-token chat
through the UI reported 75 cached and zero fresh tokens. Red and blue
image prompts and a subsequent text request agreed across DSpine with
live previews and NIC taps, DSpine without taps and K=0. The timed rows
do not measure the cost of those optional features.

See [Direct DSpine configuration](../../g2cfirm.md#qwen38-direct-dspine)
for the model, cache, kernel and profile requirements.
