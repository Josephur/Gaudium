# FP8 against BF16 on tasks and in speed

**Seven of nine models keep at least 99 % of BF16's score on published tasks with FP8. For Gemma 4 E2B and E4B the test does not decide it.**
On the six models timed here FP8 is faster with a drafter and, without drafts, at most 0.9 % slower. These are tasks asked in the chat template, no
pass for other text: Gemma 4 12B [misses the suite's bar on plain text](../gemma4-direct-fp8/README.md) (perplexity ratio 1.099, at most 1.03 allowed),
and BF16 stays its default. All numbers are card measurements (A) of 2026-12-24 to 2026-12-26 on Gaudi 2, one card for each load.

FP8 means what `--precision fp8` gives for the model: FP8 weights with BF16 keys and FP8 values on Qwen3-8B, Qwen3.8 and Muse Glimmer; FP8 weights
with BF16 keys and values on Gemma 4 and Qwen3.6; FP8 experts, everything else BF16, on Qwen4 and on Inkling 2 (there the name is `hybrid-moe-fp8`).
The output layer is BF16 in all. The activation scales are those the engine measures itself at a first start, but Muse Glimmer and Gemma 4 E4B used
tables made before that existed. "Published file" is a ready FP8 checkpoint: Qwen's own for the four Qwen models, a third party's for Muse Glimmer
(one scale per block of 128 x 128, weights only) and Gemma 4 E4B, whose makers offer none.

Inkling 2 Mini is published in a low-bit format (NVFP4 with some FP8). Its BF16 column is that file unpacked to BF16, so it shows what the change to
FP8 costs, not what the publisher's own rounding cost.

## Tasks

`tools/quality/bar.py`: GSM8K (1,319 questions), HumanEval (164) and MBPP (427), temperature 0, thinking off, no drafter, 16 lanes (Qwen3.6: 8). The two
right columns are paired over the same questions, with the 95 % range. The bar is met where the whole range is at or above 99 %.

| Right of 1,910 | BF16 | FP8 | Published file | FP8 against BF16 | FP8 against the published file |
|---|---:|---:|---:|---:|---:|
| Gemma 4 E2B | 1,640 | 1,632 | – | 99.51 % (98.28–100.74) | – |
| Gemma 4 E4B | 1,706 | 1,700 | 1,699 | 99.65 % (98.80–100.49) | 100.06 % (99.05–101.07) |
| Gemma 4 12B | 1,795 | 1,790 | – | 99.72 % (99.01–100.44) | – |
| Qwen3-8B | 1,681 | 1,692 | 1,691 | 100.65 % (99.58–101.73) | 100.06 % (98.89–101.22) |
| Inkling 2 Mini | 1,776 | 1,772 | – | 99.77 % (99.09–100.46) | – |
| Qwen3.8-27B | 1,787 | 1,796 | 1,797 | 100.50 % (99.84–101.17) | 99.94 % (99.21–100.68) |
| Muse Glimmer 1.5 30B | 1,801 | 1,802 | 1,807 | 100.06 % (99.47–100.64) | 99.72 % (99.14–100.31) |
| Qwen3.6-35B-A3B | 1,800 | 1,802 | 1,790 | 100.11 % (99.41–100.82) | 100.67 % (99.90–101.44) |
| Qwen4-35B-A3B | 1,780 | 1,793 | 1,799 | 100.73 % (100.01–101.45) | 99.67 % (98.94–100.39) |

- Gemma 4 E2B and E4B: inconclusive, each range reaches below 99 %. Exploratory only: E2B, E4B and 12B pooled (5,730 questions) are at 99.63 %
  (99.09–100.17). They were pooled after the first two had not decided it, so this is no result for either model.
- Gemma 4 12B: the bar is met by a hair (99.01 %). For its tested chat and task use FP8 is an option for speed, for plain text BF16 is recommended.
- Against the published file, Qwen3-8B and Qwen4 are inconclusive too: no loss shown, but the range reaches just below 99 %.
- A share above 100 % is no better model, only no loss.

Sets made by the tool (few templates, repeated, so they do not decide), each BF16 / FP8 / published file:

| | JSON, right of 240 | Tool calls, right of 192 |
|---|---:|---:|
| Gemma 4 E2B | 25 / 18 / – | 192 / 192 / – |
| Gemma 4 E4B | 119 / 119 / 115 | 192 / 192 / 192 |
| Gemma 4 12B | 204 / 203 / – | 192 / 192 / – |
| Qwen3-8B | 47 / 45 / 49 | 192 / 192 / 192 |
| Inkling 2 Mini | 160 / 159 / – | 192 / 191 / – |
| Qwen3.8-27B | 200 / 195 / 196 | 192 / 192 / 192 |
| Muse Glimmer 1.5 30B | 198 / 200 / 198 | 190 / 192 / 192 |
| Qwen3.6-35B-A3B | 161 / 164 / 160 | 170 / 185 / 172 |
| Qwen4-35B-A3B | 193 / 196 / 193 | 184 / 187 / 172 |

Gemma 4 E2B gets 18 JSON answers right in FP8 against 25 in BF16 (8 lost, 1 gained): 72 % of its score, and the whole range
(46–98 %) lies below the bar. Five of the eight lost ones are questions whose wording leaves open what counts as "checked". The missed
tool calls of Qwen3.6 and Qwen4 are mostly currency questions the model answers itself.

Passkeys in FP8, all found: Qwen3.8 and Muse Glimmer 24 at about 8,000 tokens (7,100 on Glimmer), 12 at about 32,000 (27,700) and 6 at 131,000.

With a drafter the replies are the same: 191 of 191 task replies on Qwen3.8 with DSpine (8 lanes) and on Muse Glimmer with DFlash2 (16 lanes).

## Speed

One lane, 131,072 positions, the best time of each of six topics over five rounds; prompts are fresh, the mean of two. Each cell BF16 → FP8. The replies
of the two formats differ, so part of the change with a drafter comes from how many drafts were taken.

| Model, drafter | ms a step without drafts | tok/s with the drafter | Prompt of 15,000 tokens, tok/s | Prompt of 60,000 tokens, tok/s | Planned HBM, GiB |
|---|---:|---:|---:|---:|---:|
| Gemma 4 12B, its assistant | 12.80 → 8.24 | 218.6 → 320.5 | 7,594 → 9,638 | 5,920 → 7,095 | 32.53 → 22.38 |
| Qwen3-8B, DSpine | 8.11 → 6.18 | 273.0 → 339.8 | 5,098 → 10,955 | 2,095 → 5,378 | 42.05 → 31.00 |
| Inkling 2 Mini, its own | 9.88 → 8.67 | 133.7 → 146.9 | 4,361 → 4,645 | 3,552 → 3,776 | 80.95 → 58.14 |
| Qwen3.8-27B, DSpine | 24.30 → 15.17 | 137.4 → 217.5 | 4,133 → 7,732 | 2,962 → 6,431 | 69.34 → 44.78 |
| Muse Glimmer 1.5 30B, DFlash2 | 25.37 → 14.62 | 128.7 → 227.6 | 5,603 → 10,327 | 4,784 → 8,327 | 61.38 → 36.64 |
| Qwen3.6-35B-A3B, DFlash2 | 5.66 → 5.71 | 367.7 → 398.6 | 6,158 → 6,895 | 4,765 → 5,257 | 72.85 → 41.55 |

Qwen4: [its own page](../qwen4-direct-token/precision.md#fp8-on-1910-published-tasks). The drafters
ran in FP8 beside FP8 weights on Qwen3.8 and Muse Glimmer, else in BF16.

## Not measured

Tasks with thinking on, with images, or with FP8 keys; Gemma 4 31B on tasks; the speed of Gemma 4 E2B and E4B with a drafter
([without one](../gemma4-direct-fp8-e/README.md) FP8 decodes 27 % and 36 % faster); HBM traffic of these runs.
