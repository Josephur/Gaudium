# Why the first word of a reply can change between builds

The first token of a Qwen4-35B-A3B reply can differ between two builds, two weight formats, or two
ways of cutting the prompt into blocks, while the text after it is as good as before. For example, a
reply starts with `##` in one build and with `#`, `**` or plain text in another. This was examined in
December 2026. It is rounding at a sensitive position, and no fault of the engine was found.

## What was measured

All distances are the KL divergence from the original model run in 32-bit arithmetic on a CPU. The
weights are BF16 unless stated otherwise, the K/V is BF16.

- **The position is sensitive, not the engine.** With thinking off, a prompt ends in
  `<think></think>`. The original model itself, run in BF16 on a CPU, moves as far there as the
  engine does. For one prompt of 43 tokens it gives `##` 73 % when that row is computed as an inner
  row of a longer text, and `#` 100 % when it is the last row. In 32-bit both ways agree to 0.0001.
- **The first token is far off in every build.** At the same uncertainty of the model, its distance
  was 0.14 to 0.34 in three BF16 builds (83 to 89 texts). Inside a reply it was 0.02.
- **The end of the prompt is not special.** With the recurrence and the attention summed in one
  order, the row behind the prompt has the same bits as the last row of the prompt, as an inner row
  of a longer one, and as a step of the reply. Four prompts, each cut at up to 11 places.
- **The words after it are not affected.** Over 15,124 positions of 89 texts, the build with the one
  order is as close to the original as the build before it: 0.018 against 0.020 in BF16, and 0.031
  against 0.034 with FP8 weights.
- **The recurrent state does not drift.** Behind 1,024, 4,096 and 8,192 tokens its distance from
  the original is the same in both builds, in all 30 recurrent layers. Longer prompts were checked by
  perplexity only.

## What follows

- **Do not judge a build by first tokens.** A changed heading, or a refusal that appears on one
  prompt, says little alone. Compare many prompts, and score a stretch of forced tokens
  (`--force-tokens-file` with `--dump-logprobs`, or `--score-rows`; see `tools/quality/rows.py`).
- **Use a yardstick.** Read the same prompts with the same build in other block sizes. A build that
  sums in an order depending on the block moved its own first tokens by 0.40 that way (FP8 weights,
  26 prompts). The change under test had moved them by 0.27.
- **Expect the same first token from the same build.** Where the order of the sums does not depend
  on the block, `tools/quality/block_exact.py` must find no difference between block sizes.
