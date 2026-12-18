# Qwen3.8-27B Direct: FP8 prompts in 512-row tiles

A fresh 8,192-token FP8 prompt takes **1.02 seconds instead of 1.59**
(8,053 tok/s), and 131,072 tokens take 25.6 seconds instead of 42.9.
BF16 prompts take 4.0–7.8% less time. The FP8 path reserves **6.85 GiB
more card memory**, and long FP8 replies can be worded differently.
Measured against BF16, FP8 accuracy did not drop.

## What changed

* At 262,144 positions, FP8 prompts use 512-row tiles from the first
  row. The earlier build started them after row 4,096.
* Two full tiles run one layer apart, each pair of layers as one program.
* Row-wise steps run as two 256-row halves, and recurrent layers issue
  their calls in an order chosen from estimated durations. MME and TPC
  work overlaps more.
* Attention scores stay in SRAM. A retained FP8 copy of the values is
  converted only where a tile changed it.
* After each program the host reads only the counters it signals, and
  all eight every 64 programs.

All of this is on by default. The
[reference](../../reference.md) lists an off switch for each step under
"Qwen prefill environment variables".

## Fresh prompts

Median engine prefill time with zero reused tokens. The last column
counts the earlier and the new runs.

| Target | Input | Earlier s | New s | Earlier tok/s | New tok/s | Less time | Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 | 8,192 | 1.593 | 1.017 | 5,143 | 8,053 | 36.1% | 3 + 3 |
| FP8 | 32,768 | 7.412 | 4.484 | 4,421 | 7,307 | 39.5% | 2 + 2 |
| FP8 | 65,536 | 17.113 | 10.210 | 3,830 | 6,419 | 40.3% | 2 + 2 |
| FP8 | 131,072 | 42.946 | 25.554 | 3,052 | 5,129 | 40.5% | 2 + 2 |
| FP8 | 261,984 | 120.491 | 71.888 | 2,174 | 3,644 | 40.3% | 1 + 1 |
| BF16 | 8,192 | 2.357 | 2.262 | 3,475 | 3,621 | 4.0% | 3 + 3 |
| BF16 | 32,768 | 10.928 | 10.228 | 2,999 | 3,204 | 6.4% | 2 + 2 |
| BF16 | 65,536 | 26.650 | 24.793 | 2,459 | 2,643 | 7.0% | 2 + 2 |
| BF16 | 131,072 | 72.479 | 67.107 | 1,808 | 1,953 | 7.4% | 2 + 2 |
| BF16 | 261,984 | 221.770 | 204.486 | 1,181 | 1,281 | 7.8% | 1 + 1 |

Repeats of one cell differed by at most 4.4 ms.

Only full tiles run in pairs. FP8 prompts a few rows short of a multiple
of 512 took 32–74 ms longer than the exact multiple, at 8,192 to 131,072
tokens. Prompts of 8,163–8,188 tokens ran at about 7,800 tok/s. The
earlier build had no such gap.

## Replies

* Fixed answers were identical in every run, between builds and with
  drafting off: 81 tokens, or 32 at 261,984. Each contained the three
  planted codes.
* Free-form FP8 replies of 384 tokens were worded differently from the
  earlier build on all 21 prompts tried, at 8,192 to 131,072 tokens.
* Starting 512-row tiles at row 0 is the only cause. With
  `GAUDIUM_DIRECT_EARLY_TILES=0` the new build matched the earlier one
  on 14 of 14 replies and on 320 of 320 raw-text prompts, including the
  20 log-probabilities reported per token. That setting added up to
  194 ms per prompt, measured with section tracing on.
* BF16 did not change: 10 of 10 replies and the log-probabilities of 70
  of 70 raw-text prompts matched.
* DSpine accepted 30.0% of FP8 drafts on both builds. Replies with and
  without drafting were identical on 14 of 14 prompts.

## FP8 accuracy against BF16

Both FP8 builds continued 340 windows of real text. BF16 is the
reference. Later tokens count only while all three continuations agree.

| Measure | Earlier FP8 | New FP8 |
| --- | ---: | ---: |
| Same top token as BF16, first token (340) | 96.5% | 97.6% |
| Same top token as BF16, later tokens (3,395) | 97.2% | 97.9% |
| Mean KL divergence from BF16, first token | 0.0085 | 0.0070 |
| Mean KL divergence from BF16, later tokens | 0.0062 | 0.0061 |
| Continuations identical to BF16 | 221 of 340 | 241 of 340 |
| First token matches the text (BF16: 78.2%) | 80.3% | 79.1% |

The divergence differences are within noise. The 95% interval for later
tokens is −0.0007 to +0.0005. The last row differs on four prompts.

Only four windows were close to 131,072 tokens. On their later tokens
the new build was slightly further from BF16, 0.0055 against 0.0042.
Four prompts are too few to judge that length. This test covers
next-token predictions. It is not a task-quality benchmark.

## Costs

* **Card memory** at 262,144 positions: FP8 plans 59.74 GiB instead of
  52.89, and BF16 75.59 instead of 75.55. Of the extra FP8 memory, 4 GiB
  is the retained copy of the values. The rest is mainly workspace for
  the second tile. The 4,096-position setups grew by 0.02 GiB.
* **Very short prompts:** 25-token FP8 prompts took 26.5 ms instead of
  25.3.
* **Reply speed** on the fixed FP8 answers rose at four lengths and fell
  at 65,536 tokens, from 334 to 309 tok/s.

## How it was measured

* One HL-225, one request at a time, 262,144 positions, DSpine with a
  16-row draft block, host vision loaded, and Observatory, Radar and Mind
  Reader enabled on the server. Greedy decoding, thinking disabled, seed
  2745 and no prompt caching.
* Up to 131,072 tokens the order was earlier, new, new, earlier, with a
  fresh server each time.
* The new executable's SHA-256 starts with `4b74e55cbcb5` and the earlier
  one's with `2bac5c5de08b`. The new build used the crates published as
  [G2CFirm-SDK 2e334ce3](https://github.com/Josephur/G2CFirm-SDK/commit/2e334ce37c22e3b375b86a737e1b6ca8818758b9).
* Accuracy windows came from this repository's documents and sources, as
  token IDs through `/v1/completions`: 240 of up to 2,048 tokens, 80 of
  up to 8,192, 16 of up to 32,768 and 4 of up to 131,072. Drafting was
  off. Replies ran for 8, 32, 64 and 128 tokens respectively. Divergence
  uses the 20 reported tokens plus one bucket for the rest.
