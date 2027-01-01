# Qwen3 family: the FP8 output layer at the maximum context

Card check of #1412: a prompt that ends at the model's maximum, with the output layer in BF16 and in FP8, without
drafts and with them. **All 16 replies are as they should be.** This is a check of correctness, and no speed is claimed.

One card, one slot, FP8 weights, native build of commit 9b32747d4fa3d5c420106bf42b1100cd1c8880b2. Greedy, uncached,
thinking off, 160 tokens of reply. The engine keeps 128 positions back, so prompt, reply and reserve fill the context.

| Model, context, prompt | K/V | Drafter | Output layer | Accepted of drafted | Verify steps | Memory plan, GiB | Reply, with and without drafts |
|---|---|---|---|---:|---:|---:|---|
| Qwen3.8-27B, 262,144, 261,856 | BF16 keys, FP8 values | DSpine FP8 | BF16 | 85 of 542 | 74 | 51.34 | `14d1aaeebbd24bd4` |
| | | | FP8 | 82 of 579 | 77 | 48.98 | `b55e5112c2c63132` |
| Qwen3.6-35B-A3B, 262,144, 261,856 | BF16 | DFlash2 BF16 | BF16 | 91 of 476 | 68 | 45.00 | `26b9e7441d65c801` |
| | | | FP8 | 90 of 483 | 69 | 44.53 | `13a40edf7c9f6618` |
| Qwen3-8B, 40,960, 40,672 | BF16 keys, FP8 values | DSpine FP8 | BF16 | 98 of 595 | 61 | 21.97 | `a024173dd3868826` |
| | | | FP8 | 101 of 606 | 58 | 20.81 | `449574104b965557` |
| | | DSpine BF16 | BF16 | 97 of 570 | 62 | 22.19 | `a024173dd3868826` |
| | | | FP8 | 101 of 590 | 58 | 22.78 | `449574104b965557` |

The last column is the start of the SHA-256 of the 160 token ids, written as a JSON list. One value stands for both replies.

- **Drafts:** in all eight loads the reply with drafts equals the one without, token for token.
- **Facts:** all 16 replies give the three codes from 2, 50 and 96 % of the prompt, in order, as their first line.
- **Output layer:** the FP8 one gives another text, as expected of another precision. The replies part at token 116
  (Qwen3.8-27B), 42 (Qwen3.6-35B-A3B) and 49 (Qwen3-8B). The format of the drafter changes no reply.
- **Memory:** with an FP8 DSpine or with DFlash2 the FP8 output layer saves its half of the matrix, or twice that where the
  drafter shares it (#1515). Beside a BF16 DSpine the plan grows, because that drafter keeps its BF16 copy.
- **Health:** no fault, NaN or failed drain in any of the eight engine logs, and each load reported itself live while it
  loaded, read and wrote.

[rows.jsonl](rows.jsonl) holds the full replies with their token ids, what the server said of each load, and the lines of
its log. Judge it again with:

```bash
python3 tools/bench/max_context.py judge --plan tools/bench/qwen3_head_max.json \
  --build 9b32747d4fa3d5c420106bf42b1100cd1c8880b2 docs/measurements/qwen3-head-max/rows.jsonl
```

**Not covered:** speed (one run each, with builds on the same host; the times in the rows are not a comparison), HBM
traffic, sampling, several slots, and Qwen3.8-27B with DFlash2 at this length. One prompt per model.
