# Qwen3.8-27B prompt processing with batched FP32 products

On the five longer prompts (448 to 3,584 tokens), the median paired
reduction in time to first token was **8.5% for FP8** and
**5.6% for BF16**. Total client time for the same requests,
including all 16 output tokens, fell 6.3% and 4.7% respectively.
The improvement comes from processing the input. The decoder is unchanged.
Different rounding during prefill can change the answer and how many
steps the drafter needs.

## What changed

Each of 48 recurrent layers previously ran one serial chain per head.
On an earlier Direct trace, a 256-row target tile took 57.66 ms in FP8
and 72.70 ms in BF16. An isolated recurrence measured about 1.9 µs per
active row per layer. That puts about 23 ms of each full tile in the
serial recurrence, before accounting for overlap.

Direct now processes 64 positions per chunk. Each bulk FP32 matrix
product covers 48 heads times the number of chunks. The state update
still runs in order, so each chunk reads its predecessor's state.
The last state update fuses the multiply and addition. The other
residual additions are separate. A complete chunk preserves the
sequence length. Masks prevent padded positions from advancing state.

An unpaired first tile uses this calculation starting at 96 of 128
rows or 192 of 256 rows. Other single tiles use the serial path.
When two 256-row text tiles run together, FP8 batches the first and
switches the second to batched products at 192 valid rows. BF16 keeps
both serial until the second has 224 valid rows, then batches both.
The same rules apply with drafting disabled. A saved
prefix is reusable only if the new request would have computed the
same state over those positions.

## Matched card runs

* One HL-225, one request at a time, 4,096 positions, host vision enabled,
  Qwen3.8-27B with DSpine-b16, stock MME and the Observer NIC profile.
  Both targets use BF16 KV and target readout, FP32 recurrent state and
  the matching precision for the dense target weights, drafter and draft
  readout. The target uses the full vocabulary. All timed requests met
  the 98,304-entry draft shortlist condition.
* The serial control used the application at `a038bfc3` with G2CFirm-SDK
  `409f2de1`. The adaptive build uses `89df0b7e` and the additional
  prompt kernels. These measurements include the complete serving path
  with Observatory recording. Radar and Mind Reader were off for timing.
* Each grant loaded a fresh server and discarded three 512-token
  warmups. For each length, use the same synthetic shift log with station,
  team, count and status fields. Ask for a continuation, using one user
  message with thinking off, greedy sampling, no prompt caching and a
  16-token budget. Adjust the prompt length with repeated words before
  the instruction. The counts include the chat template.
* Each grant sent the lengths once in increasing order and once in
  decreasing order. The second pair of grants reversed that order.
  FP8 ran serial, adaptive, adaptive, serial. The final BF16 comparison
  uses the two saved serial runs followed by two runs with the new
  cutoff. The earlier FP8 binary uses the same FP8 policy and kernel
  bank as the final build. Each cell below is the median of four requests for
  one text. This measures repeatability on these inputs. The samples
  at one length are not four independent prompts.

## Time to first token

Milliseconds from the engine, serial → adaptive. The percentages here
compare the two medians. Across individual matched requests taking
the batched path, the first token arrived sooner in 44 of 44 FP8
and 32 of 32 BF16 cases. Both builds used the serial calculation
at 68 and 161 tokens. In BF16 the 385-, 417- and 448-token cases also
used the serial calculation in both builds.

| Input tokens | FP8 ms | Change | BF16 ms | Change |
|---:|---:|---:|---:|---:|
| 68 | 38.61 → 38.62 | +0.0% | 50.25 → 50.25 | -0.0% |
| 96 | 41.83 → 41.07 | -1.8% | 53.39 → 52.64 | -1.4% |
| 128 | 45.53 → 41.78 | -8.3% | 57.12 → 53.36 | -6.6% |
| 161 | 61.44 → 61.46 | +0.0% | 76.28 → 76.27 | -0.0% |
| 192 | 65.00 → 62.11 | -4.5% | 79.81 → 76.98 | -3.5% |
| 256 | 72.41 → 63.51 | -12.3% | 87.22 → 78.41 | -10.1% |
| 385 | 108.85 → 104.10 | -4.4% | 133.00 → 132.99 | -0.0% |
| 417 | 112.33 → 107.75 | -4.1% | 136.71 → 136.71 | +0.0% |
| 448 | 115.83 → 111.82 | -3.5% | 140.24 → 140.25 | +0.0% |
| 512 | 123.20 → 113.19 | -8.1% | 147.62 → 142.18 | -3.7% |
| 1,024 | 249.07 → 227.65 | -8.6% | 304.76 → 287.67 | -5.6% |
| 2,051 | 523.74 → 479.45 | -8.5% | 651.41 → 611.74 | -6.1% |
| 3,584 | 890.98 → 812.35 | -8.8% | 1100.53 → 1028.76 | -6.5% |

## Choosing the BF16 cutoff

We swept 22 prompt lengths separately, with one increasing and one
decreasing pass per setting. Each run used the same input IDs. The
first policy applied the FP8 rule to both precisions. It spent more
time on the partly filled BF16 pair between 385 and 456 tokens. The
new policy keeps both tiles serial until at least 480 positions are
valid. Later pairs follow the same rule. This leaves some small
potential gains near the crossover unused. For the partial second
pairs ending at 897 to 976 tokens the earlier rule saved another
3.8 to 7.0 ms. Supporting it alongside the first-pair rule would
require an additional resident program.

Median first-token time in milliseconds, two requests per cell.

| Tokens | Serial | Earlier cutoff | Final BF16 |
|---:|---:|---:|---:|
| 385 | 132.97 | 134.76 | 133.16 |
| 417 | 136.70 | 138.57 | 136.72 |
| 448 | 140.23 | 141.20 | 140.27 |
| 456 | 141.15 | 141.41 | 141.18 |
| 460 | 141.63 | 141.38 | 141.63 |
| 464 | 142.07 | 141.43 | 142.07 |
| 472 | 143.01 | 141.59 | 143.04 |
| 480 | 143.94 | 141.69 | 141.65 |
| 488 | 144.88 | 141.83 | 141.78 |
| 496 | 145.86 | 141.94 | 141.89 |
| 511 | 147.55 | 142.24 | 142.14 |
| 512 | 147.69 | 142.26 | 142.15 |
| 897 | 290.48 | 280.94 | 284.85 |
| 928 | 294.18 | 284.56 | 288.38 |
| 960 | 297.77 | 286.72 | 292.09 |
| 976 | 299.55 | 286.91 | 293.89 |
| 1023 | 304.92 | 287.64 | 287.61 |

## Longer prompts and decode

Each column is the median of 20 responses per arm from 448 tokens
onward. TTFT includes reset. Prompt rate uses prefill time. Decode
counts the 15 tokens after the first. Server rate divides all 16 tokens
by TTFT plus decode time. Client rate includes the loopback stream
through its final timing event. AL counts tokens emitted per step,
including the target and clipping the last step to the answer budget.

| Target | TTFT ms | Prompt tok/s | Decode tok/s | Server tok/s | Client tok/s | ms/step | AL | Est. GB/s (% peak) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP8 serial | 249.07 | 4,023 | 205.79 | 55.98 | 55.66 | 18.36 | 3.75 | 1,607 (65.6%) |
| FP8 adaptive | 227.65 | 4,412 | 206.03 | 56.60 | 56.27 | 18.35 | 3.75 | 1,608 (65.6%) |
| BF16 serial | 304.76 | 3,257 | 134.88 | 44.36 | 44.16 | 27.94 | 3.75 | 2,002 (81.7%) |
| BF16 adaptive | 287.67 | 3,484 | 134.90 | 46.58 | 46.36 | 27.93 | 3.75 | 2,002 (81.7%) |

The bandwidth estimate counts the target matrices, drafter matrices
and shortlist readout once per decode step, divided by elapsed decode
time. These represent about 29.50 GB per FP8 step and 55.93 GB per
BF16 step. The reference peak is 2,450 GB/s. Physical HBM traffic,
simultaneous engine busy time and host launch gaps were not counted
in this HTTP comparison.

Among timed lengths, output IDs changed from the serial control at
these input sizes.

* FP8 — 417, 1024.
* BF16 — 512.

On the 417-token FP8 input, the first token arrived earlier but
decoding took 6 steps instead of 4.
Median client time rose from 185.57 to 216.76 ms.
The separate BF16 sweep also saw a tradeoff at 488 tokens. An
extra decode step increased median client time from 256.56 to
280.86 ms despite a 3.10 ms faster first token. These prompt-specific
changes matter when choosing the reply budget.

## Accuracy and state

The separate functional run used 27 greedy and 12 seeded requests
per precision. It included partial tiles, pair boundaries and a
3,944-token prompt. Each path reproduced all 936 generated positions
of its own K=0 reference in each precision. Comparing the new path
to the old one, 9 of 39 FP8 and 3 of 39 BF16 responses changed. The
first difference appeared at output token eight. The seeded requests
used temperature 0.76, top-k 32, top-p 0.93 and seed 45 plus prompt
length.

An earlier instrumented pilot scored 542 fixed continuation tokens
in 17 windows, reading every target logit with drafting off. Replaying
the same history after each prediction separates logit differences
from changes in generated text. KL is measured in nats from the serial
distribution to the adaptive one.

| Precision | Serial perplexity | Adaptive perplexity | Change | Mean KL | Same top token |
|---|---:|---:|---:|---:|---:|
| FP8 | 3.47847 | 3.49094 | +0.359% | 0.004853 | 524/542 |
| BF16 | 3.46450 | 3.46008 | −0.128% | 0.000488 | 535/542 |

The windows share prefixes in one text stream. This is a limited
fidelity sample. It predates the final BF16 cutoff and cannot establish equivalence on other corpora.
The serving build also passed these separate checks in each precision.

* Python, arithmetic, JSON schema and tool calls, plus nine retrieval
  prompts covering three depths at about 1K, 2K and 3.9K tokens.
* All 40 prompt extensions per precision matched fresh execution. FP8
  reused 18 prefixes and BF16 reused 20. Another 40 BF16 extensions
  around the cutoffs, including 479/480 and 991/992, matched with
  24 prefix hits. Each precision also matched on 12 exact repeats,
  including the corresponding K=0 control.
* Red and blue image fixtures and a return to text matched with
  Radar and Mind Reader on, off and drafting disabled. Streaming
  preview, cancellation and recovery checks also passed.

## Memory

The plan includes model weights, caches, telemetry and SDK reservations.
The stock MME command area grew from 64 to 96 MiB. Free command pages
are 4 KiB each. Three 178 MiB work areas and four 64 KiB identity
tables bring the total increase to 566.25 MiB. The other model
profiles and firmware images are unchanged.

| Target | Plan | Free command pages |
|---|---:|---:|
| FP8 serial | 34.74 GiB | 80 |
| FP8 adaptive | 35.29 GiB | 501 |
| BF16 serial | 57.42 GiB | 902 |
| BF16 adaptive | 57.98 GiB | 1,998 |
