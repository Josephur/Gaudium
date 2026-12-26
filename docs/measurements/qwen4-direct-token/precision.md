# Qwen4 Direct precision and expert dispatch screens

**FP8 weights lose nothing measurable on tasks.** BF16 passed 101 of 120
coding, math, JSON and tool tasks, full FP8 105 and experts-only FP8 107,
and [1,910 published tasks](#fp8-on-1910-published-tasks) confirm it.
All three found every passkey in prompts of up to 120,130 tokens. The plan
shrinks from 75.41 GiB to 44.04 (full FP8) or 45.28 GiB (experts only) at
131,072 positions. FP8 replies differ from BF16's, so BF16 stays the
default. See [the larger sample](#fp8-on-a-larger-sample). The two screens
of eight prompts further down came first and are too small to rank the
formats.

## FP8 on 1,910 published tasks

This decides what `--precision fp8` means for this model: the routed experts
in FP8 and everything else in BF16. `fp8-all` converts the dense projections
too. HL-225, 2026-12-25, BF16 K/V, head and recurrent state. Tasks: 16 lanes,
greedy, no thinking, no drafter, the same prompts for every format. The
publisher's file is Qwen4-35B-A3B-FP8, which has its experts and its word
table in FP8. The last column is the form that was dropped.

| | BF16 | Publisher's FP8 file | `fp8` | `fp8-all` | `fp8-all`, attention output BF16 |
|---|---:|---:|---:|---:|---:|
| GSM8K, 1,319 | 1,263 | 1,276 | 1,272 | 1,280 | 1,268 |
| HumanEval, 164 | 153 | 152 | 155 | 154 | 152 |
| MBPP, 427 | 364 | 371 | 366 | 362 | 364 |
| Published sets together | 93.19 % | 94.19 % | 93.87 % | 94.03 % | 93.40 % |
| Share of BF16's score (95 % range) | 100 % | 101.07 (100.24–101.90) | 100.73 (100.01–101.45) | 100.90 (100.06–101.74) | 100.22 (99.42–101.03) |
| Share of the publisher's score (95 % range) | | 100 % | 99.67 (98.94–100.39) | 99.83 (98.95–100.71) | 99.17 (98.34–99.99) |
| Generated math, 288 | 238 | 238 | 239 | 240 | 239 |
| Generated JSON, 240 | 193 | 193 | 196 | 195 | 192 |
| Generated tool calls, 192 | 184 | 172 | 187 | 192 | 187 |
| Passkeys, 48 | 48 | 48 | 48 | 48 | 48 |
| Same next token as BF16, 9,934 positions | | 93.7 % | 93.9 % | 92.8 % | 93.3 % |
| KL divergence from BF16 | | 0.0385 | 0.0346 | 0.0468 | 0.0411 |
| Perplexity against BF16 | | 1.0156 | 1.0166 | 1.0221 | 1.0190 |

One lane, 262,144 positions, the same card and one load of each format, best
of five rounds. Rounds of one load differed by up to 16 %, so differences of
a few percent are no ranking:

| | BF16 | `fp8` | `fp8-all` | `fp8-all`, attention output BF16 |
|---|---:|---:|---:|---:|
| Step without drafts | 6.26 ms | 6.13 ms | 6.15 ms | 6.23 ms |
| Reply with DFlash2 | 232.7 tok/s | 242.0 tok/s | 244.5 tok/s | 242.0 tok/s |
| Step with drafts, tokens a step | 10.28 ms, 2.39 | 10.07 ms, 2.44 | 9.75 ms, 2.38 | 9.85 ms, 2.38 |
| Prompt of 15,000 tokens | 6,258 tok/s | 6,071 tok/s | 6,940 tok/s | 6,740 tok/s |
| Prompt of 63,000 tokens | 5,775 tok/s | 6,162 tok/s | 6,145 tok/s | 6,155 tok/s |
| Card memory planned | 86.67 GiB | 56.54 GiB | 53.31 GiB | 53.64 GiB |
Several users and long prompts, BF16 and `fp8` in one job on one card, DFlash2.
Four users: four lanes, 262,144 positions in all, four rounds of twelve
400-token replies. Long prompts: one lane, three fresh prompts of 130,971 to
131,291 tokens, 200-token replies.

| | BF16 | `fp8` | Change of the mean |
|---|---:|---:|---:|
| Four users together, mean of the rounds (range) | 315.0 tok/s (313.0–316.8) | 343.2 tok/s (340.7–347.6) | +9.0 % |
| Reading about 131,000 tokens, mean (range) | 5,432 tok/s (5,397–5,457) | 5,699 tok/s (5,661–5,753) | +4.9 % |
| Writing behind them (range) | 194.3–212.7 tok/s | 193.9–218.2 tok/s | within the spread |
| Card memory planned, four lanes | 84.70 GiB | 54.58 GiB | −30.1 GiB |

With 1,048,576 positions on one lane `fp8` plans 76.64 GiB. A prompt of 1,041,269 tokens was read in 362.2 s
(2,875 tok/s), all three codes in it (near 3, 50 and 97 % of its length) were found, and the reply ran at 117.1 tok/s
with DFlash2. That is one run, without a BF16 run beside it.

The replies of the two formats differ, so part of a change with drafts can
come from how many drafts were taken.

What it does not show: the scores above BF16's mean no loss, not a better
model (the standard error of a perplexity ratio is about 0.007, and the
ranges of the tasks nearly reach 100 %). Against the publisher's file only totals were
kept, so that comparison is not paired, and its range reaches down to 98.9 %.
The generated sets repeat few templates (19 of the publisher's 20 missed tool
calls are one of them), so the published sets decide. Replies with thinking
were not scored.

## One-lane throughput

These are tier A observations on one Gaudi 2 HL-225 with Qwen4-35B-A3B
Direct, a 4,096-position allocation and greedy K=0. There was no draft
model. The control used BF16 dense projections, experts, output head
and KV, with FP32 recurrent state. Each trial targets the named component. Expert dispatch also
changes scratch placement. All four runs used the same four prompts twice, 44–54 tokens
each, 128 new tokens per request and EOS disabled. The first pass warms
the process. The second pass covers 193 input tokens and 508 decode
steps, with one committed token per step. Every prompt was processed
again. The timing excludes model loading and queueing.

| Component | Median first token (ms) | Input tok/s | Decode tok/s | ms/step | Output tok/s including prompt | Plan (GiB) | Peak host RSS (KiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 control | 297.35 | 160.02 | 168.08 | 5.949 | 121.09 | 65.61 | 454,572 |
| FP8 routed experts | 277.45 | 171.10 | 181.18 | 5.519 | 130.22 | 35.73 | 452,332 |
| FP8 head, amax scaling | 297.15 | 160.07 | 174.00 | 5.747 | 124.12 | 65.14 | 1,792,428 |
| BF16 24-TPC expert path | 282.30 | 168.63 | 115.67 | 8.645 | 92.48 | 65.59 | 450,300 |

The respective weight plans were 65.26, 35.37, 64.79 and 65.26 GiB.
KV and recurrent state took 0.09 and 0.18 GiB in each. The control
read about 6.90 GB of logical weight operands per step, equivalent
to 1,160 GB/s or 47% of 2,450 GB/s. Physical HBM traffic was
unavailable. A smaller reservation alone says little about traffic.
Process throughput across both passes including startup was 11.41,
15.07, 9.61 and 12.53 output tokens/s respectively. The process
figures reflect variable load time and are unsuitable for ranking
the kernels.

Across both passes, the FP8 expert, FP8 head and TPC expert runs
matched 2, 4 and 2 of 8 full BF16 sequences. The TPC path matched
602 of 1,024 individual token positions. The first pass diverged at
zero-based output positions 51, 56 and 50 on prompts one, two and
four. Its slower decode alone rules it out. Neither a common output
prefix nor matching individual positions establishes equal quality
after the first divergence.

## Forced-token checks

With an identical prefix and continuation, 1,708 steps each supplied
248,320 logits. The BF16 reference perplexity was 3.645483. The KL
column uses the BF16 distribution as the reference and reports nats
per row. These are short-text diagnostics. They do not establish
accuracy at a long context.

| Component | PPL ratio | Mean change in NLL | Mean KL | Same top token | Identical rows |
|---|---:|---:|---:|---:|---:|
| FP8 routed experts | 0.997784 | −0.002218 | 0.025726 | 1,615 | 0 |
| FP8 head, amax scaling | 1.003142 | +0.003137 | 0.002341 | 1,672 | 0 |

The routed expert throughput and task runs used separate builds.
Both builds reproduced the same forced-token summary. The head's
perplexity increased, and its 2.5% gain including prefill fell below
the performance threshold. Neither candidate advanced to full-length
qualification.

## FP8 on a larger sample

One HL-225, one load per format, 2026-12-23. K/V, recurrent state, the
prediction head and the drafter are BF16 (state FP32) in every form.

### Tasks and passkeys

120 tasks with one right answer each (`tools/quality/tasks.py`), greedy,
thinking off, up to 768 tokens, DFlash2. Then eight prompts with five
labelled passkeys each, at depths of 2, 25, 50, 75 and 97 %.

| Weights | Code | Math | JSON | Tools | All | Passkeys at 8,125 / 32,157 / 120,130 tokens |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 26/30 | 36/36 | 18/30 | 21/24 | 101/120 | 20/20, 15/15, 5/5 |
| Full FP8 | 27/30 | 36/36 | 19/30 | 23/24 | 105/120 | 20/20, 15/15, 5/5 |
| Experts-only FP8 | 27/30 | 36/36 | 23/30 | 21/24 | 107/120 | 20/20, 15/15, 5/5 |

Full FP8 lost 4 tasks that BF16 passes and gained 8; experts-only FP8 lost 2
and gained 8. Changes this small in both directions show no loss, and no
gain either. Most JSON misses are sums done without thinking.

### Token by token

`--score-rows` wrote the logits of 9,921 forced positions per form at K=0,
and `tools/quality/rows.py` compared them with BF16's: 3,813 positions of
BF16's own greedy replies to 16 chat prompts, 4,400 of six texts framed as
replies, and the suite's 1,708 plain ones. A second BF16 load gave the same
logits at every position. A near tie is a position where BF16's own top
token led the other choice by at most 0.25 logits.

| Weights | Same top token | Differ | Near ties among them | Mean KL | Change in NLL (std. error) | Perplexity ratio |
|---|---:|---:|---:|---:|---:|---:|
| Full FP8 | 92.4 % | 753 | 325 | 0.0503 | +0.0188 (0.0036) | 1.0189 |
| Experts-only FP8 | 94.1 % | 581 | 301 | 0.0353 | +0.0090 (0.0029) | 1.0090 |

**The 81.6 % of the first run belongs to that one reply.** It scored 256
positions of a single piece of free prose, where many words fit almost
equally well. The same prompt is the first of the 16 here, on a newer build.
On that reply even a load with one small matrix rounded to FP8, out of 300,
stays below 90 %:

| Same top token on BF16's own reply to | Full FP8 | Experts-only FP8 | One 512 x 2,048 matrix of layer 0 |
|---|---:|---:|---:|
| the prompt of the first run (free prose) | 85.5 % | 89.1 % | 89.1 % |
| "Write the opening of a detective story" | 84.0 % | 88.3 % | 87.1 % |
| the other 14: code, maths, JSON, lists, explanations | 89.8 to 98.8 % | 94.0 to 99.2 % | 94.1 to 100 % |
| all 16, 3,813 positions | 94.0 % | 96.0 % | 96.3 % |

**The perplexity loss is on text that BF16 wrote.** Such text favours BF16 by
construction. On the other 6,108 positions the NLL changes by −0.0018
(standard error 0.0049) with full FP8 and by −0.0045 (0.0041) with the
experts only.

### Where the difference comes from

These loads kept BF16 programs and gave them weights rounded to FP8 and back,
so activations stayed exact.

| Weights rounded, the rest BF16 | Same top token | Mean KL | Change in NLL (std. error) |
|---|---:|---:|---:|
| Routed experts | 94.6 % | 0.0311 | +0.0118 (0.0028) |
| All dense matrices | 93.9 % | 0.0371 | +0.0127 (0.0030) |
| `W_o`, the attention output, of every layer | 94.4 % | 0.0329 | +0.0105 (0.0029) |
| Attention inputs | 94.6 % | 0.0294 | +0.0094 (0.0028) |
| Shared expert | 94.9 % | 0.0274 | +0.0090 (0.0025) |
| One 512 x 2,048 matrix of layer 0 | 94.9 % | 0.0264 | +0.0120 (0.0025) |
| The same matrix of layer 20 | 98.1 % | 0.0050 | +0.0027 (0.0011) |

It is the conversion of the weights. Rounding the experts' activations as well
only moves the experts' KL from 0.0311 to 0.0353.

The parts do not add up. Any one kind of matrix, or a single small matrix at
the start, already gives more than half of what all 300 give together. An
error grows on its way through the layers, and errors from many places
overlap. So there is no small group of matrices to blame, and taking one out
helps in proportion to its size:

| Full FP8 with these in BF16 | More HBM | Same top token | Mean KL | Change in NLL (std. error) |
|---|---:|---:|---:|---:|
| none | | 92.4 % | 0.0503 | +0.0188 (0.0036) |
| layer 0 | 0.78 GiB | 92.7 % | 0.0477 | +0.0208 (0.0036) |
| layers 0 to 3 | 3.13 GiB | 93.5 % | 0.0456 | +0.0170 (0.0033) |
| layers 0 to 7 | 6.27 GiB | 93.9 % | 0.0394 | +0.0134 (0.0030) |
| shared expert | 0.10 GiB | 92.7 % | 0.0474 | +0.0161 (0.0035) |
| attention inputs | 0.81 GiB | 93.3 % | 0.0463 | +0.0154 (0.0033) |
| `W_o` | 0.32 GiB | 93.5 % | 0.0409 | +0.0116 (0.0032) |
| all dense matrices: the experts-only form | 1.24 GiB | 94.1 % | 0.0353 | +0.0090 (0.0029) |

`W_o` gives the most for its size. `gaudium --fp8-keep core <table> <new table>`
writes an activation table that keeps it in BF16
([quality guide](../../quality.md)).

**New activation scales change nothing.** `--fp8-calibrate` on the Direct
engine read 24 other texts (61,076 rows) in two and a half minutes, loading
included. Of its 160 scales 105 are those of the table in use, 47 are one step
coarser, 7 one step finer, and one differs by more. Full FP8 with them has the
same top token at 92.7 % of the positions, a KL of 0.0504 and an NLL change of
+0.0202 (0.0037). The old table clips nothing on these texts either.

### The attention output in BF16

`fp8-wo-bf16` is no option any more: on [1,910 published tasks](#fp8-on-1910-published-tasks) it was no
better than the other forms. An activation table can still keep these matrices in BF16.
In this record `fp8` is what `--precision fp8-all` is now.

`--precision fp8-wo-bf16` keeps `W_o` of every layer in BF16 without a
hand-made table. HL-225, 2026-12-25, one lane, K/V in BF16. Speeds: 262,144
positions, one load of each format, DFlash2 or no drafter. Distances: 8,192
positions, against the original checkpoint calculated in 32-bit on a
processor, 118 texts of 340 places, 40,120 places in all.

| | `fp8` | `fp8-wo-bf16` | Difference |
|---|---:|---:|---:|
| KL to the 32-bit model | 0.05421 | 0.04696 | -13.4 % (95 % range -17.2 to -9.4) |
| Perplexity ratio to the 32-bit model | 1.0029 (0.0023) | 1.0022 (0.0025) | none measurable |
| Same first choice | 94.11 % | 94.86 % | +0.75 points |
| Step, K=0 | 6.639 ms | 6.739 ms | +1.5 % |
| Step, DFlash2, at equal drafted width | | | +1.6 % |
| Time a token, DFlash2 (the replies differ) | 3.96 ms | 4.10 ms | +3.5 % |
| Prompt of 2,000 tokens | 4,684 tok/s | 4,616 tok/s | -1.4 % |
| Prompt of 32,600 tokens | 7,432 tok/s | 7,250 tok/s | -2.4 % |
| HBM plan | 54.42 GiB | 54.74 GiB | +0.32 GiB |

The range comes from drawing whole texts again and again. 92 texts got closer
and 26 farther. By kind:

| Texts | Number | KL | 95 % range |
|---|---:|---:|---:|
| Code | 34 | -14.3 % | -21.8 to -5.0 |
| Other languages | 34 | -14.8 % | -19.0 to -10.4 |
| Prose | 35 | -18.8 % | -24.2 to -13.0 |
| Tables | 15 | +10.1 % | -3.7 to +22.3 |

So tables are not shown to be better. Replies were the same in every block
size, with drafts and after a resume. Several lanes and prompts above 32,600
tokens were not run on a card in this format. Achieved HBM bandwidth was not
recorded. It is a choice, and `fp8` stays what it was.

### Speed

One rented HL-225 on PCIe x8, 2026-12-24, one lane at 131,072 positions, K/V
in BF16, greedy. Every prompt ran twice in one load and only the second pass
counts, so that the n-gram table came from memory and not from the server's
disk. Nothing came from a prompt cache, and both passes gave the same reply.
Each form was loaded twice, the second time in the opposite order; both
values are shown. The 16 short prompts have 37 to 74 tokens and the replies
up to 256.

| Weights, with DFlash2 | HBM plan (GiB) | First token (ms) | Writes (tok/s) | ms/step | Tokens/step |
|---|---:|---:|---:|---:|---:|
| BF16 | 75.41 | 54, 55 | 225, 225 | 10.66, 10.66 | 2.53 |
| Experts-only FP8* | 45.28 | 51, 51 | 228, 231 | 10.40, 10.29 | 2.54 |
| Full FP8 with `W_o` in BF16* | 44.36 | 51, 51 | 239, 240 | 10.22, 10.17 | 2.59 |
| Full FP8 | 44.04 | 50, 50 | 238, 237 | 10.12, 10.18 | 2.60 |

\* The first and the third load. Other work on the server disturbed the second
one, which wrote at 211 tok/s with the experts only and at 209 with `W_o` in
BF16.

| Reads a prompt of (tok/s) | 8,125 | 32,157 | 120,130 tokens |
|---|---:|---:|---:|
| BF16 | 4,182, 4,293 | 4,354, 4,427 | 3,702, 3,710 |
| Experts-only FP8 | 4,517, 4,504 | 4,560, 4,561 | 3,780, 3,790 |
| Full FP8 with `W_o` in BF16 | 4,586, 4,627 | 4,688, 4,664 | 3,888, 3,874 |
| Full FP8 | 4,897, 4,857 | 5,004, 4,981 | 4,085, 4,084 |

Without a drafter the forms write at 156 (BF16), 159 (full FP8), 155 (`W_o`
in BF16) and 155 tok/s (experts only), one load each.

A later build keeps the n-gram table in host memory. The replies are the same,
token for token. One load each, with DFlash2:

| Weights | First token (ms) | Writes (tok/s) | ms/step | Reads 8,125 | 32,157 | 120,130 tokens (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 53 | 232 | 10.34 | 4,273 | 4,356 | 3,641 |
| Experts-only FP8 | 50 | 241 | 9.89 | 4,515 | 4,590 | 3,768 |
| Full FP8 | 49 | 245 | 9.81 | 4,906 | 4,983 | 4,095 |

Eight lanes of 4,096 positions worked through the 120 tasks without a drafter:

| Weights | HBM plan (GiB) | ms/step | A lane writes (tok/s) | All lanes, prompts included in the time (tok/s) |
|---|---:|---:|---:|---:|
| BF16 | 73.92 | 22.84 | 40.7 | 217 |
| Experts-only FP8 | 43.79 | 21.21 | 43.7 | 238 |
| Full FP8 | 42.55 | 21.15 | 43.9 | 245 |

**Which form to take.** All of them save 30 GiB or more. Full FP8 is the fast
one: it reads prompts 10 to 17 % faster than BF16 and writes 5 % faster with
the drafter. The experts-only form stays closest to BF16 and needs no
activation table, but it gains only 2 to 8 % on prompts. With `W_o` in BF16
the model writes as fast as in full FP8; its prompt speed and its perplexity
lie in between.

### Rounding with error compensation: not kept

Here every column of a matrix makes up for the rounding of the columns before
it, weighted by the covariance of the layer's real inputs. An FP32 run on the
CPU recorded them over 24,576 tokens of 24 texts that are not scored here.
It costs no speed and no memory.

| Weights | Same top token | Mean KL | Change in NLL (std. error) |
|---|---:|---:|---:|
| Full FP8, plain rounding | 92.4 % | 0.0503 | +0.0188 (0.0036) |
| Full FP8, compensated | 93.8 % | 0.0442 | +0.0194 (0.0032) |
| Experts-only FP8, plain rounding | 94.1 % | 0.0353 | +0.0090 (0.0029) |
| Experts-only FP8, compensated | 94.4 % | 0.0375 | +0.0101 (0.0030) |

The rule was fixed before the scores: keep it if it closes a third of the
distance between full FP8 and the load with one rounded matrix in layer 0, a
KL of 0.0423 or less. It missed.
On unseen text it lowered the output error of the experts' first product by
about 30 % (12 experts of layer 20), and the experts-only score did not
improve. Keeping `W_o` in BF16 does more and needs no calibration run.

## The FP8 release of the model

Qwen4-35B-A3B-FP8 (revision 96ea0a85) has the routed experts in FP8, in
blocks of 128 x 128 with a scale each, and the n-gram table in FP8 with one
scale. Every other tensor is that of the BF16 checkpoint. The folder takes
57 GB instead of 106 GB, and the table 19.07 GiB of host RAM instead of
38.15 GiB.

On Direct its experts run in FP8 by default. The engine has one scale per
output row, so the experts are rounded a second time while loading: the RMS
error against BF16 grows from 2.66 to 3.75 %. With `--precision bf16` they are
turned into BF16 without that step.

One HL-225, one load per form, 2026-12-24, compared with the BF16 checkpoint.
K/V BF16. The 9,921 forced positions and the 120 tasks are those
[above](#fp8-on-a-larger-sample). The rows of "converted here" are repeated
from there.

| Weights | Same top token | Mean KL | Change in NLL (std. error) | Perplexity ratio | Tasks |
|---|---:|---:|---:|---:|---:|
| BF16 checkpoint | reference | 0 | 0 | 1 | 101/120 |
| Converted here, experts only | 94.1 % | 0.0353 | +0.0090 (0.0029) | 1.0090 | 107/120 |
| Converted here, full FP8 | 92.4 % | 0.0503 | +0.0188 (0.0036) | 1.0189 | 105/120 |
| Release, read as BF16 | 94.5 % | 0.0331 | +0.0121 (0.0030) | 1.0122 | not run |
| **Release, FP8 experts (default)** | 94.1 % | 0.0393 | +0.0173 (0.0032) | 1.0174 | 110/120 |
| Release, full FP8 | 92.8 % | 0.0499 | +0.0180 (0.0036) | 1.0182 | not run |

Every form passes the bars of 90 % and 1.03. The default form also found all
40 passkeys in prompts of 8,125 to 120,130 tokens.

Speed of the two FP8 forms, loaded one after the other on one card: converted,
release, converted. One lane, DFlash2, context 131,072, greedy, K/V BF16, 16
short prompts and four long ones per pass, mean of the three passes with the
n-gram table fully in RAM. The server's CPUs were 43 % busy with other work.

| Weights | HBM | First token | Writes | Per step | Reads 8,125 / 8,168 / 32,157 / 120,130 tokens |
|---|---:|---:|---:|---:|---|
| Converted here, experts only, first load | 45.28 GiB | 51 ms | 233.7 tok/s | 10.20 ms | 4,433 / 4,350 / 4,449 / 3,856 tok/s |
| Release, FP8 experts (default) | 45.28 GiB | 51 ms | 238.9 tok/s | 10.18 ms | 4,464 / 4,401 / 4,508 / 3,820 tok/s |
| Converted here, experts only, second load | 45.28 GiB | 53 ms | 224.2 tok/s | 10.63 ms | 4,310 / 4,332 / 4,436 / 3,770 tok/s |

This shows no difference between the forms: the two loads of the converted one
are 4 % apart in writing, and the release is 2 % above the better of them. Both
run the same programs in the same memory.

BF16 was not part of that series. In an earlier one, with one load per form and
CPUs 62 % busy, it took 75.41 GiB and wrote 227.2 tok/s at 10.58 ms per step;
on a quieter server it wrote 232.1 tok/s and the converted form 241.1. What FP8
experts give for certain is 30 GiB of HBM.

HBM by part, in GiB: weights 66.63 in BF16 and 36.75 with FP8 experts, scratch
4.82 and 4.58; K/V 2.89, recurrent state 0.87 and other 0.19 in both.

### Long contexts and several lanes

The release in its default form, K/V BF16, DFlash2. State includes 7.14 GiB for
eight kept prompt positions; the last column is what the plan leaves of the
card's 95.25 GiB.

| Context | Weights | K/V | State | Scratch | Other | Planned | Left |
|---|---:|---:|---:|---:|---:|---:|---:|
| 262,144 | 37.00 | 5.78 | 8.01 | 4.98 | 0.19 | 55.96 GiB | 39.3 GiB |
| 1,048,576 | 38.50 | 23.12 | 8.01 | 5.98 | 0.19 | 75.81 GiB | 19.4 GiB |

| Prompt | Context | Reads | Writes after it |
|---:|---:|---:|---:|
| 32,768 | 262,144 | 4,499 tok/s | 166 tok/s |
| 261,760 | 262,144 | 3,366 tok/s | 145 tok/s |
| 1,048,192 | 1,048,576 | 2,085 tok/s | 87 tok/s |

Each prompt had codes at 2, 50 and 96 % of its length, and all were found. At
262,144 the drafted replies equal the undrafted ones over 256 tokens. The
engine used 21.7 GiB of host RAM at most, 19.07 of them for the table.

Four lanes of 65,536 plan 55.51 GiB. Their replies equal those of one chat at a
time without a drafter: greedy, seeded, and as a follow-up beside a cancelled
chat.

## FP8 on the block verifier

This is the first, smaller sample. One load per engine scored the same forced stream of 1,980 tokens at
K=0: 256 greedy BF16 tokens, 16 joining tokens, then the 1,708 text
tokens. The texts have the first part in front of them here, so their
numbers are not comparable with the table above row by row.

| | Direct BF16 | Direct FP8 | Wave FP8 | Direct FP8 experts only |
|---|---:|---:|---:|---:|
| NLL, whole stream | 1.245120 | 1.273426 | 1.273426 | 1.252423 |
| Perplexity ratio to BF16 (bar 1.03) | 1 | 1.0287 | 1.0287 | 1.0073 |
| Match with the 256 BF16 tokens | 100 % | 81.6 % | 81.6 % | 81.6 % |
| Same top token as BF16, 1,708 text positions | — | 91.2 % | 91.2 % | 93.0 % |

Direct and Wave FP8 reported the same 603 disagreements, with the same
logits at each. The loss is the FP8 conversion's, not Direct's.

### Against an FP32 reference

These runs first had a second bar: 90 % of BF16's greedy tokens. Both FP8
forms missed it. That bar treats BF16 as exact, which it is not, so an
independent CPU implementation scored the same stream with FP32 sums and
FP32 stored values throughout. The table compares each card run with it.

| Same top token as FP32 | Positions | Direct BF16 | Direct FP8 | FP8 experts only |
|---|---:|---:|---:|---:|
| Whole stream | 1,980 | 91.7 % | 88.7 % | 90.3 % |
| BF16's greedy tokens | 256 | 84.0 % | 82.0 % | 77.7 % |
| Text | 1,708 | 93.0 % | 90.0 % | 92.5 % |
| Perplexity ratio to FP32 (NLL 1.2640) | 1,980 | 0.981 | 1.009 | 0.988 |

BF16 itself agrees with FP32 at only 84.0 % of the greedy positions. A 90 %
bar there would reject BF16 too. The suite now asks for 75 % on this model,
only to catch a broken format. The bar is perplexity: at most 1.03 times
BF16's. Full FP8 passes at 1.029, close to the limit, and the experts-only
form at 1.007. Over the whole stream full FP8 agrees with FP32 3.0 points
less often than BF16 does, and the experts-only form 1.4 points less often.

All positions are inside the assistant's turn of the chat template. The
card's own pick at each position comes from the scoring log.

### Where BF16 and FP8 differ

Experts-only FP8 disagrees with BF16 at 47 of the 256 greedy positions, as
many as full FP8 but not the same ones: the two FP8 forms differ from each
other at 50. It ran at a context of 36,864 instead of 4,096 and on a later
SDK.

The 47 positions are spread over the stream, 0 to 12 in each stretch of 32,
in both forms. FP8's own pick led BF16's token by at most 1 logit at 30 of
them. It led by more than 2 at 6 (full FP8) and 7 (experts only), and by
4.4 at most. Many are close calls, but not all. BF16's own margins were not
logged.

The BF16 stream was made with `GAUDIUM_Q4_DIRECT_PREFILL_COMMIT` off, as
were all four scoring runs. A second BF16 load, at another context,
reproduced all 256 tokens.

Sampled rows of every expert and dense matrix in all 40 layers show
where the weight error is: everywhere alike. It is 2.66 % (RMS) per
matrix type, 3.09 % in the worst expert matrix and 4.85 % in the worst
row. No weight saturates and at most 0.07 % are subnormal. That is the
rounding error of a format with three mantissa bits, so finer weight
scales would not lower it.

No activation clips either. The CPU implementation recorded the largest
input of all 160 sites that the activation table scales. On the scored
stream none passes 90 % of what its scale can hold. The largest is 1.52
times the value the table was calibrated on, and the scales leave more
room than that. Eleven other texts, with user, assistant, mixed and no
chat framing, clip nothing either (1,760 pairs of site and text). A new
table would not bring the 3.0 points back. The rounding error of the
activations was not measured on its own.

## FP8 prompts in 512-row steps

FP8 loads used to read long prompts in 64-row steps. They now have the same
512, 256 and 128-row prompt steps as BF16. One load each on HL-225: one lane of
262,144 positions, DFlash2, greedy, FP32 recurrent state,
`GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=1`, 2026-12-23, no prompt row from the prefix
cache. The host was busy, with a load of 37 to 53. The 256-row numbers come
from the same build with the wider step left out.

| Prompt tokens | FP8, 64 rows | FP8, 256 rows | FP8, 512 rows | Experts only, 512 rows | BF16, 512 rows |
|---:|---:|---:|---:|---:|---:|
| 8,050 | 1,381 | 2,403 / 2,408 / 2,408 | 2,567 / 2,572 / 2,571 | 2,443 / 2,448 / 2,450 | 2,483 |
| 29,538 | 1,382 | 2,419 / 2,421 / 2,422 | 2,641 / 2,644 / 2,644 | 2,511 / 2,512 / 2,513 | 2,565 |

All values are prompt tokens per second. A reply of 100 tokens decoded at 199
to 203 tok/s in FP8 and at 186 to 188 with FP8 experts only.

The device programs of one FP8 step of 512 rows took 189 ms. The matrix engines
worked for 136 ms of it, the TPC cores for 180 ms, both together for 130 ms and
neither for 2.9 ms. From position 65,536 on, a step takes 211 ms, rising to
229 ms at 133,000. HBM traffic was not measured.

| GiB | FP8 | FP8 experts only |
|---|---:|---:|
| Weights | 36.77 | 38.07 |
| KV | 5.78 | 5.78 |
| State, 7.14 of it kept prompts | 8.01 | 8.01 |
| Scratch | 5.38 | 5.31 |
| Other | 0.19 | 0.19 |
| Total | 56.13 | 57.37 |

95.25 GiB were free before each load. The host process peaked at 33.8 GB while
loading and held 2.4 GB afterwards.

**The step width does not change the result.** In one FP8 load, two turns of a
chat with an image, three more prompts with an image, three text prompts and
the two prompts above were read with steps of up to 512 and of up to 64 rows.
The chat was also read in 8-row steps. Replies and log-probabilities were
identical each time. So were resumed and cold turns, and drafted and undrafted
replies, in both FP8 forms.

Three keys were planted in a log at depths of 1, 50 and 99 %:

| Prompt tokens | FP8 keys found | FP8 tok/s | Experts-only keys found |
|---:|---:|---:|---:|
| 8,049 | 3 of 3 | 2,515 | 3 of 3 |
| 32,878 | 3 of 3 | 2,625 | not measured |
| 135,307 | 3 of 3 | 2,471 | not measured |
| 256,540 | 3 of 3 | 2,273 | not measured |

With a fourth line about a "secret code" in the text, full FP8 names that code
and leaves out one of the three planted ones. It does the same with 64-row
steps.

A newer build (2026-12-24) read 250,167 tokens with FP8 experts only at
3,280 tok/s and found five of five passkeys, at depths of 2 to 97 %. One lane
of 262,144 positions with DFlash2 and without vision or kept prompts planned
48.82 GiB.

## Which answers changed

The [task screen](../../../tools/quality/sixlet/README.md) uses two
coding, two math, two JSON and two tool-call prompts, with a 768-token
limit, natural stops and no grammar. Strict grading also checks answer
format. All changes below are relative to the same greedy BF16 run.

| Expert precision | Strict | Content | Lost content passes | Gained content passes |
|---|---:|---:|---|---|
| BF16 control | 5/8 | 6/8 | — | — |
| All 40 layers in FP8 | 4/8 | 4/8 | code-rotate, math-boxes, json-stations | tool-parcel |
| First and last four in BF16 | 5/8 | 5/8 | code-rotate, json-stations | tool-parcel |
| First and last eight in BF16 | 6/8 | 6/8 | code-rotate | tool-parcel |

The FP8 head alone preserved all eight raw answers on these tasks.
That observation does not override the forced-token regression.
