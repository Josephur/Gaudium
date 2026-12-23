# Gemma 4 E2B and E4B on Direct: FP8 against BF16 matrices

Both sizes meet every bar of the quality suite ([docs/quality.md](../../quality.md)) with FP8
matrices, on the plain texts that [12B misses](../gemma4-direct-fp8/README.md) as well. FP8 decodes
27 % (E2B) and 36 % (E4B) faster. BF16 stays the default for every size.

One Gaudi 2, one lane, 2026-12-23. The attention and MLP matrices are FP8-143 with one power-of-two
scale each and calibrated activation scales: 140 on E2B, 168 on E4B, none past the FP8 range. The
table was measured on 17,294 rows of four prompts, with the layers a prompt tile leaves out run in
full. The embedding table (which is the readout), the per-layer inputs, the norms, the drafter and
the K/V cache are BF16 in both. Every number is a card measurement (A) unless it says otherwise.

## Quality

| Test | Tokens | E2B | E4B | Bar |
|---|---:|---:|---:|---|
| Plain text, one document: perplexity ratio to BF16 | 1,704 | 1.0009 | 1.0112 | 1.03 |
| Six framed texts, pooled: ratio | 4,400 | 0.9729 | 0.9911 | 1.03 |
| The same: BF16's greedy token | 4,400 | 93.7 % | 94.7 % | 90 % |
| BF16's own greedy reply: its token | 203 / 189 | 91.1 % | 94.7 % | 90 % |
| The same: ΔNLL | 203 / 189 | +0.049 | +0.020 | – |
| Passkeys in 8K, 32K and 120K prompts, at 10, 50 and 90 % | – | 9 of 9 | 9 of 9 | all |

| Framed text: ratio, BF16's greedy token | Tokens | E2B | E4B |
|---|---:|---:|---:|
| `docs/api-checks.md` | 800 | 0.9755, 92.5 % | 1.0082, 94.3 % |
| A model's usage policy | 800 | 0.9100, 95.0 % | 0.9980, 95.6 % |
| `anthropic_sdk_check.py` | 700 | 0.9982, 93.9 % | 0.9956, 95.3 % |
| `cache_ram.rs` | 700 | 0.9963, 91.4 % | 0.9846, 92.4 % |
| Measurement notes (maths-like) | 700 | 0.9667, 92.4 % | 0.9996, 93.7 % |
| `a2ui.bend` (maths-like) | 700 | 1.0025, 96.9 % | 0.9582, 96.9 % |

A ratio below 1 is not a gain of FP8. These models are very unsure of such texts (BF16's perplexity
is 9 to 135 on E4B's), and a small shift of the logits moves the figure either way. The share of equal
greedy tokens is the steadier number.

- Three codes in a 130,517-token prompt, near its start, middle and end, are found by both.
- Short tasks with FP8: code 3 of 3 on both (the replies were run), tool calls 2 of 2 on both, sums 4 of 4
  on E4B and 3 of 4 on E2B, which answers 37 × 48 − 59 with 1776 and leaves out the last step. JSON
  schema 2 of 2 on E2B. E4B's two schema replies are not scored: it thought for all of the 160 tokens
  the test allowed (raised to 900 before E2B's turn); a third schema request, answered without thinking,
  is right. BF16 was not given these tasks.

## Speed and memory

Greedy, the model card's 131,072 positions, the size's own assistant drafter loaded, eight kept
prompts. BF16 is the text build of the same day ([#612](https://github.com/Josephur/Gaudium/pull/612)),
on the same prompts and settings.

| | E2B BF16 | E2B FP8 | | E4B BF16 | E4B FP8 | |
|---|---:|---:|---:|---:|---:|---:|
| Decode, K=0, 38-token prompt (tok/s) | 269.9 | 342.5 | +27 % | 160.7 | 218.6 | +36 % |
| Decode, K=0, behind 36,391 tokens | 242.1 | 299.7 | +24 % | 146.1 | 192.2 | +32 % |
| Decode, K=0, behind 125,468 tokens | 206.1 | 246.1 | +19 % | 120.1 | 149.6 | +25 % |
| Drafted, code | 521.8 | 595.9 | +14 % | 407.3 | 528.2 | +30 % |
| Drafted, prose | 382.2 | 418.0 | +9 % | 244.3 | 336.1 | +38 % |
| Prompt of 3,941 tokens (ms) | 68.6 | 64.3 | −6 % | 143.8 | 125.3 | −13 % |
| Prompt of 36,391 tokens (ms) | 790 | 749 | −5 % | 1,501 | 1,332 | −11 % |
| Prompt of 125,468 tokens (ms) | 4,409 | 4,276 | −3 % | 7,224 | 6,658 | −8 % |
| HBM plan (GiB) | 10.90 | 9.19 | −1.71 | 17.92 | 14.29 | −3.63 |
| Weights (GiB) | 8.62 | 6.91 | −1.71 | 13.90 | 10.28 | −3.62 |

A 38-token prompt takes 5.3 ms on E2B and 9.7 ms on E4B with FP8. The BF16 load above did not have the
shorter prompt tile yet, so there is no FP8 share to read from 12.1 and 24.4 ms. The drafted replies of
200 tokens take 80 (E2B) and 64 (E4B) steps on code, 114 and 100 on prose; BF16's took 77, 65, 105 and
108, and the replies differ between the formats.

## Equal replies with FP8

On both sizes drafted replies equal K=0 on prose, code, a 2,312-token prompt and a seeded sampled
request. A follow-up that continues a kept prompt, and a long prompt that comes back from host memory,
equal the same request read cold. A cancelled prompt leaves the next reply unchanged.

## Not measured

- KL divergence, a full coding, maths or tool suite, and HBM traffic in GB/s.
- FP8 with images: this build runs the two sizes on text only.
