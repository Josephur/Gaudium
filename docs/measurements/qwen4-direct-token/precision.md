# Qwen4 Direct precision and expert dispatch screens

**Keep BF16 for the target.** Packing the routed experts in FP8 saved
29.88 GiB in the device plan and raised warm decode by 7.8%. It also
broke three previously correct answers. Leaving the outer layers in
BF16 narrowed the loss to one coding task. Counting only the number
of passes would hide that regression.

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

## FP8 on the block verifier

One load per engine scored the same forced stream of 1,980 tokens at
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
