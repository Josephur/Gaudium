# Gemma 4 12B on Direct: FP8 against BF16 matrices

**FP8 misses the suite's bar on plain text.** On `prose.txt` and `code.rs`, read as a document
without a conversation around them, its perplexity is 1.099 times BF16's. The bar is 1.03. After that
result a second test was chosen: texts framed as the model's reply to a request in its chat template.
That is the form in which a chat model is used, and the plain texts are far from it (BF16's own
perplexity there is 55). On framed texts the ratio is 1.005. Because this test was chosen afterwards,
its six texts were fixed by a written rule before any variant was scored on them
([docs/quality.md](../../quality.md)). BF16 stays the default and is recommended for plain text. FP8 is an
opt-in for speed in the chat and task use that was tested: later it scored 99.72 % (95 % range
99.01–100.44) of BF16's score on [1,910 published tasks](../fp8-tasks/README.md), asked in the
chat template.

One Gaudi 2, one lane, 2026-12-23. The attention and MLP matrices are FP8-143 with one power-of-two
scale each and calibrated activation scales. The embedding table (which is the readout), the norms,
the image embedder, the drafter and the K/V cache are BF16 in both. Every number is a card
measurement (A) unless it says otherwise.

## Quality

| Test | Tokens | Ratio to BF16 | BF16's greedy token | Bars |
|---|---:|---:|---:|---|
| Plain text, one document | 1,704 | **1.0991** | – | 1.03: **missed** |
| Six framed texts, pooled | 4,400 | 1.0050 | 94.7 % | 1.03 and 90 %: met |
| Three framed texts scored before, pooled | 4,420 | 1.0075 | – | reported only |
| BF16's own greedy reply | 225 | nll +0.019 | 92.9 % | 90 %: met |

| Framed text | Tokens | BF16 perplexity | Ratio | BF16's greedy token |
|---|---:|---:|---:|---:|
| `docs/api-checks.md` | 800 | 19.49 | 0.9929 | 94.1 % |
| A model's usage policy | 800 | 11.44 | 1.0072 | 96.5 % |
| `anthropic_sdk_check.py` | 700 | 12.29 | 1.0045 | 95.4 % |
| `cache_ram.rs` | 700 | 65.12 | 1.0169 | 93.3 % |
| Measurement notes (maths-like) | 700 | 26.91 | 1.0049 | 92.6 % |
| `a2ui.bend` (maths-like) | 700 | 7.20 | 1.0051 | 95.9 % |
| BF16's long reply (scored before) | 2,048 | 1.20 | 1.0068 | 97.2 % |
| `quality.py` (scored before) | 1,100 | 28.60 | 1.0137 | 94.4 % |
| Worked exercises (scored before) | 1,272 | 2.39 | 1.0033 | 98.3 % |

- A passkey at 10 %, 50 % and 90 % of prompts of about 8,080, 32,070 and 131,000 tokens is found every
  time, 9 of 9 in both formats. Three codes in a 261,426-token prompt are found with FP8.
  Later tests with other prompts above 131,072 tokens missed facts in both formats
  ([facts in long prompts](../../quality.md#gemma-4-12b-facts-in-long-prompts)).
- Short tasks with FP8: code 3 of 3 (the replies were run), sums 4 of 4, JSON schema 2 of 2, tool calls
  2 of 2. BF16 was not given these tasks, and they are too few to rank the formats.

## Speed and memory

Greedy, K=0, a 135,168-position load without a drafter:

| | BF16 | FP8 | |
|---|---:|---:|---:|
| Decode, 42-token prompt (tok/s) | 78.1 | 121.2 | +55 % |
| Decode, forced tokens, one readout a step (tok/s) | 72.4 | 108.3 | +50 % |
| Prompt of 8,087 tokens (tok/s) | 7,902 | 10,222 | +29 % |
| Prompt of 32,074 tokens (tok/s) | 6,849 | 8,513 | +24 % |
| Prompt of 131,071 tokens (tok/s) | 4,410 | 5,039 | +14 % |
| HBM plan (GiB) | 26.76 | 16.61 | −10.15 |
| Weights uploaded (GiB) | 22.18 | 12.03 | |
| Upload time in this job (s) | 85 | 161 | |

The FP8 matrices are made from the BF16 checkpoint at every load unless `--fp8-cache` names a
directory. The same upload took 39 s in the next process of the job, so its time depends mostly on
the host.

With the whole 262,144-token context, images, the assistant drafter and kept prompts, the FP8 plan is
26.98 GiB. K=0 decodes at 122.5, 122.2, 115.7 and 104.4 tok/s behind prompts of 38, 2,319, 36,391 and
125,468 tokens. Prompts of the last three sizes are read at 9,134, 8,187 and 5,123 tok/s, one of
261,426 at 3,255. Drafted, greedy replies ran at 202 tok/s on prose and 348 on code.

## Equal replies with FP8

Drafted replies equal K=0 on prose, code, a 2,316-token prompt and a seeded sampled request. A follow-up
that continues a kept prompt equals the same request read cold, for text and with an image. A
cancelled prompt leaves the next reply unchanged. BF16 on this build picks the same token as the
earlier build at all 2,048 positions of the long reply.

The calibration pass, now the one all Direct engines share, repeats the stored table: the same largest
value at all 192 sites and none clipping.

## Not measured

- KL divergence on the card and HBM traffic. (Coding, maths and tool-call tasks were run later:
  [FP8 on tasks](../fp8-tasks/README.md).)
- A 36,388-token prompt read cold against the same prompt kept: the first of the two had already been
  kept by an earlier request.
- The effect of the repeat and presence penalties: the prompt's next token led by too much for either
  to change the reply. The frequency penalty and token bias do show.
- 31B with FP8. The code derives its plan from the checkpoint, but no card has run it.
