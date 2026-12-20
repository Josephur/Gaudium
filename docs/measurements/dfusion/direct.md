# DFusion on Direct

The test for a working integration has three parts. The target must still
choose the same tokens. Training must advance and survive a restart. A learned
head must pass evaluation before the engine can use its proposals.

See the [passive learning measurements](passive.md) for paired reply
times, acceptance, throughput and the five streaming API checks on each
profile. They also cover a pause and resume while a request is waiting.

## Startup and checkpoint compatibility

With `--lazy`, one server configuration registered all three families. Each
in turn was selected with `--dfusion-model` as a parallel teacher, a single
target with a seed and a target with its own drafter. All nine configurations
selected the expected training backend.

Separate startup checks reopened the same seed at different lane counts and
context capacities. Switching the target, weight precision or drafter was
refused. A 4,096-position BF16 teacher plan fit at 2, 8, 16 and 32 lanes on
all three targets. The 64-lane Qwen4 plan required 95.23 GiB, exceeding the
93 GiB batch budget. The planner refused it before opening the card. These
checks cover configuration and memory admission only.

For each of the four target and precision combinations, two exports of a
promoted seed opened on the matching target at rank 8 with no optimizer
steps and learning paused. Each file was also tested with the target's
native drafter and with a different target or precision. All 16 mismatches
were refused before device use. All eight files stayed byte-identical to
their respective originals through both successful and refused opens.

With one lane, host vision and no prefix cache, the planner admitted all
eight of the following configurations at maximum capacity. The token counter
fit the indicated input including the template and one image. The reply
allowance and the engine's 128-position reserve fill the remaining space.
The two HBM columns include the SDK reservations. They describe the whole
engine, including the block verifier needed to evaluate a seed.

| Target | Capacity | Prompt tokens | Image tokens | Reply allowance | Seed plan GiB | Native drafter plan GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B BF16 | 262,144 | 261,952 | 77 | 64 | 69.56 | 74.75 |
| Qwen3.8-27B FP8 | 262,144 | 261,952 | 77 | 64 | 53.84 | 58.91 |
| Qwen4-35B-A3B BF16 | 1,048,576 | 1,048,384 | 77 | 64 | 91.42 | 93.56 |
| Muse-Glimmer-1.5-30B BF16 | 1,048,576 | 1,048,192 | 40 | 256 | 67.01 | 72.13 |

These are startup and request-budget checks. The card results below identify
the lengths actually generated.

## Single-lane checks

These runs used one Gaudi 2, one HTTP request at a time, 4,096 positions,
BF16 KV and target readout, host vision, no prefix cache and a separate
private checkpoint for each target, precision and proposal source. The
trainable head and optimizer used the host. No NIC engine was needed.

Each run first requested the target alone with `"gaudium_method":"0"`,
then switched DFusion off for a request, then enabled it. The harness compared
the token arrays from `"gaudium_return_tokens":true` directly. It
checked greedy code, sampled prose, a greedy image reply, and the original
text request again after the image. Sampling used temperature 0.6, top-k 30,
top-p 0.92, min-p 0.07 and seed 91234. The [image](../../../gaudium/tests/data/vision/inkling2/img_200x120.png)
was passed as a PNG with a question about its colors.

| Target and drafter | Weight precision | Code | Sampled prose | Image | Text after image | Training examples | Held-out code / prose |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| Qwen3.8-27B with DSpine | BF16 | 64/64 | 64/64 | 64/64 | 64/64 | 389 | 78.25% / 15.87% |
| Qwen3.8-27B from a seed | BF16 | 64/64 | 64/64 | 64/64 | 64/64 | 557 | 2.97% / 0.68% |
| Qwen3.8-27B with DSpine | FP8 | 64/64 | 64/64 | 64/64 | 64/64 | 425 | 67.14% / 16.56% |
| Qwen3.8-27B from a seed | FP8 | 64/64 | 64/64 | 64/64 | 64/64 | 557 | 1.20% / 0.79% |
| Qwen4-35B-A3B with DFlash2 | BF16 | 64/64 | 64/64 | 64/64 | 64/64 | 483 | 43.88% / 9.39% |
| Qwen4-35B-A3B from a seed | BF16 | 64/64 | 64/64 | 64/64 | 64/64 | 601 | 0.47% / 0.15% |
| Muse-Glimmer-1.5-30B with DFlash2 | BF16 | 64/64 | 64/64 | 64/64 | 64/64 | 1,043 | 18.93% / 8.69% |
| Muse-Glimmer-1.5-30B from a seed | BF16 | 64/64 | 64/64 | 64/64 | 64/64 | 2,077 | 0.81% / 0.48% |

The four fractions count token IDs matching K=0. The last column measures
draft acceptance on the exam. A request can match K=0 perfectly even when
almost all proposals are rejected. The example counts include DSpine misses.
The 90% code and 25% prose goals are inputs to the promotion and settling
policy. None of these short runs established that both goals were met.
These initial seed tests used fixed blocks and 96-token background cases.
The current seeds can skip unfamiliar continuations. Muse Glimmer now has
a longer allowance for reasoning. Both changes affect validation.

The Qwen3.8 BF16 seed passed the test setting of 1.0× on both categories
(1.154× on code and 1.004× on prose) and was promoted at rank 8. The small
prose margin is within typical timing noise. On a repeat of its training
prompt, the seed got 55 of 56 proposals accepted, and all 64 emitted tokens
matched the original target. This is why the engine uses separate exam
prompts. A repeated prompt greatly overstates performance on new tasks.

After a restart, the 297,734-byte inference-only export ran the learned
Qwen3.8 head at K=7. All 96 token IDs matched K=0 on each of the four
standard requests. The file was byte-identical before and after serving.
On a new task asking for JSON records starting at ID 501, the same head
accepted just 7 of 1,288 proposals. All 192 emitted tokens still matched the
target. The warm target alone decoded at 41.63 tok/s and the export at
41.41 tok/s. A pass on code and prose gives no assurance about JSON.

The writable Qwen3.8 BF16 seed reopened at 557 examples. Each of Chat
Completions, Messages, Responses, Completions and native completion produced
the same 32 token IDs as its own K=0 control. Each opt-out left the example
count unchanged and each opted-in request added 31 examples, reaching 712.
The checks included streamed responses and HTTP 400 for invalid controls.

The Muse Glimmer seed resumed at 960 examples after reaching the first run's
background time budget. It completed an additional trial and an autonomous
lesson. The candidate ran at 0.908× and 0.869× K=0 on code and prose
respectively, so the target kept generating on its own. After saving and
freezing, all four comparisons also matched at 256 output tokens each.

With the Muse Glimmer assistant, a foreground code request interrupted
validation. All 64 tokens matched the target. The trial then finished
and retained the original assistant. Offline inspection confirmed 1,043
examples and three lessons. After freezing, the assistant also matched all
four 256-token controls, including the image and the text request after it.

### Reproduce the short training run

Start with the [Direct launch instructions](../../dfusion.md#start-and-resume)
and a new file. For the checks above the server used the following settings
from the repository root.

```sh
cases=docs/measurements/dfusion
args=(
  --dfusion-file "$RUN/short.dfusion" --dfusion-lock open
  --dfusion-threshold code=90%,prose=25% --dfusion-modes idle
  --dfusion-interval 320 --dfusion-min-speedup 1.0
  --dfusion-source both --dfusion-idle-after 1s --dfusion-autonomous-after 1s
  --dfusion-time 100s --dfusion-prompts "$cases/direct-practice.tsv"
  --dfusion-eval "$cases/direct-exam.tsv"
)
```

Pass `"${args[@]}"` to the server in Bash. The short timers, open rank lock and
1.0 minimum speedup are test settings. They differ from the defaults.
For Muse Glimmer the resumed seed and the assistant used a 768-example
interval, a 180-second budget and low reasoning effort.
The [practice](direct-practice.tsv) and [exam](direct-exam.tsv) prompts are
synthetic. Some use closely related tasks. Three exam prompts per category
are enough to exercise the controls but cannot predict everyday acceptance.

The code request asked for a Rust function merging two sorted integer
vectors, including tests for duplicates and empty inputs. The prose request
asked for four paragraphs about a submerged city. The harness supplied
explicit category labels. After the foreground checks it turned on
`passive,idle,autonomous`, submitted another request during validation,
waited for a complete trial and a lesson, paused, froze and saved. It then
checked that a new request left the saved training counter unchanged.

### Warm request measurements

Each row is one greedy code request for 64 tokens after load. Decode rate
counts the 63 tokens after prefill. End-to-end rate counts the entire reply
and includes the local HTTP round trip. AL includes the target's correction
or bonus token. The last column includes runtime reservations.

| Target and proposal source | Prompt tokens | Prefill ms | Prefill tok/s | Decode tok/s | End-to-end tok/s | ms/step | AL | Accepted / proposed | HBM GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 BF16 DSpine | 38 | 35.93 | 1,058 | 310.48 | 267.20 | 28.99 | 9.000 | 56 / 89 | 57.05 |
| Qwen3.8 BF16 cold seed | 38 | 35.46 | 1,072 | 41.64 | 41.30 | 24.02 | 1.000 | 0 / 0 | 52.33 |
| Qwen3.8 BF16 trained seed, repeated prompt | 38 | 35.45 | 1,072 | 311.59 | 252.45 | 25.27 | 7.875 | 55 / 56 | 52.33 |
| Qwen3.8 FP8 DSpine | 38 | 26.68 | 1,424 | 460.69 | 389.97 | 19.54 | 9.000 | 56 / 89 | 34.38 |
| Qwen3.8 FP8 cold seed | 38 | 26.11 | 1,456 | 66.87 | 66.05 | 14.95 | 1.000 | 0 / 0 | 29.84 |
| Qwen4 BF16 DFlash2 | 49 | 53.38 | 918 | 293.54 | 238.06 | 11.30 | 3.316 | 44 / 79 | 79.43 |
| Qwen4 BF16 cold seed | 49 | 52.28 | 937 | 147.18 | 132.99 | 6.79 | 1.000 | 0 / 0 | 78.28 |
| Muse Glimmer BF16 DFlash2 | 178 | 179.09 | 994 | 101.79 | 80.07 | 44.21 | 4.500 | 50 / 210 | 72.13 |
| Muse Glimmer BF16 seed before promotion | 178 | 177.78 | 1,001 | 35.20 | 32.51 | 28.41 | 1.000 | 0 / 0 | 67.01 |

Timings and counts are card observations (tier A). Physical HBM traffic,
engine overlap and bubble time were not collected. These functional checks
do not establish a throughput improvement or a bound on latency.

## Train a seed on a recurring schema

To try a short autonomous run, use a single-lane Direct server with no
draft checkpoint and `--prefix-cache 0`. From the repository root, add the
following options to the regular model, kernel and device flags. Use a fresh
file in a private directory. The short timers are for this test.

```sh
cases=docs/measurements/dfusion
args=(
  --dfusion-file "$RUN/records.dfusion" --dfusion-threshold json=45%
  --dfusion-modes autonomous --dfusion-source synthetic
  --dfusion-prompts "$cases/practice.tsv" --dfusion-eval "$cases/exam.tsv"
  --dfusion-interval 512 --dfusion-time 180s
  --dfusion-idle-after 1s --dfusion-autonomous-after 1s --idle-park 0
)
```

Pass `"${args[@]}"` to the server. The six [practice prompts](practice.tsv)
and four [exam prompts](exam.tsv) ask for the same fields with different
starting IDs. When the first trial finishes, pause training in the DFusion
panel. Check for a positive `active_rank`. A rejected candidate leaves a
cold seed running at K=0. Keep the rejection and inspect the per-category
validation and speed figures before drawing a conclusion.

Use the base URL without `/v1`. Add `--effort low` for Muse Glimmer and
`--image` to include an unrelated image and a return to the text task.

```sh
python3 tools/quality/check_dfusion.py --base "$SERVER" --records \
  --max-tokens 192 --require-proposals
```

The probe starts at ID 501. A strong result on this repeated schema gives
little information about other JSON shapes, prose or programming tasks.

### Results with a new seed

Each test used a separate file, 4,096 positions, host vision and BF16 KV
and readout. After the first promotion we paused learning and measured
the seed and the warm target without prefix reuse. Both greedy and sampled
192-token responses matched the corresponding K=0 controls. The table
reports greedy performance. Acceptance in the exam column comes from the
four held-out prompts. The last column includes device reservations.

| Target | Exam | Prompt tokens | Prefill ms | Prefill tok/s | Target decode tok/s | Seed decode tok/s | Seed end-to-end tok/s | Seed ms/step | AL | Accepted / proposed | HBM GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 BF16 | 47.40% | 56 | 37.53 | 1,492 | 41.64 | 210.48 | 203.02 | 25.21 | 5.306 | 155 / 252 | 52.33 |
| Qwen3.8 FP8 | 50.34% | 56 | 28.19 | 1,987 | 66.86 | 335.62 | 321.06 | 16.26 | 5.457 | 156 / 245 | 29.84 |
| Qwen4 BF16 | 65.76% | 67 | 63.62 | 1,053 | 147.71 | 347.28 | 312.50 | 11.22 | 3.898 | 142 / 252 | 78.28 |
| Muse Glimmer BF16 | 63.22% | 194 | 177.86 | 1,091 | 35.18 | 161.76 | 141.23 | 31.91 | 5.162 | 155 / 270 | 67.01 |

The Qwen seeds each trained on 570 examples in six synthetic lessons.
The first evaluation finished after 25.70 seconds of total background
generation for Qwen3.8 BF16, 16.02 seconds for Qwen3.8 FP8 and 8.35
seconds for Qwen4 BF16. Each detector matched all four exam labels.
Offline inspection of the Qwen3.8 BF16 seed confirmed a fixed rank of
eight and 8,864 trainable coefficients.

Muse Glimmer used low reasoning effort and up to 256 tokens per lesson
and exam case. The checkpoint contained 765 examples after three lessons
and the first trial. These took 58.47 seconds of background generation.
The training interval was 512 examples for all four seeds. Each lesson
can supply more examples than the remaining interval. The learner resumes
with those examples after validation.

### Checking what the detector saw

In the original 96-token Muse Glimmer exam, the four JSON replies spent
66 to 71 tokens on reasoning and nine on message framing. Only 16 to 21
tokens described the requested records. The detector left all four
unassigned. The updated detector excludes framing and unselected reasoning
from the content vote. With 256 tokens for the same questions, 176 to 181
tokens went to the answer. The detector matched all four labels. The
acceptance scores use the supplied exam categories throughout. These
cases measure a narrow, repeated format.

For a separate check we sent all six [code and prose prompts](direct-exam.tsv)
to K=0 at low effort. At 96 tokens, one code and one prose reply ended
before producing any visible answer. At 256, all six produced visible
content. The two previously empty answers contained 71 and 43 visible
tokens respectively. A visible answer can still be incomplete.

We also reopened copies of the original 96-token checkpoints without
loading the target. Each exported head matched its own 297,734-byte export
from before the restart, byte for byte. Rank and training counts stayed
fixed. The three Qwen seeds kept their validation scores. Muse Glimmer cleared
its old score because the new exam allows longer replies.

### Reusing the same trained head on unfamiliar replies

The first version always verified a full block. Each target trained its own
rank-8 seed on the six lessons, passing the promotion test at 570 examples.
We then reopened the same files under the policy that can skip unfamiliar
continuations. The weights and training counts stayed fixed. The validation
scores cleared because changing the proposal policy changes the exam.

The following checks used single-lane 4,096-position servers with host
vision, BF16 KV and readout, no prefix reuse, and the same PNG as above.
Each image answer matched all 68 target tokens. These are single decode
times for the 67 tokens after prefill, excluding vision processing.

| Target | Always draft, accepted / proposed | Always draft ms | K=0 ms in first run | Allow skips, accepted / proposed | Allow skips ms | K=0 ms after restart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 FP8 | 0 / 469 | 1,077.94 | 1,002.20 | 0 / 0 | 1,003.12 | 1,002.48 |
| Qwen4 BF16 | 0 / 469 | 820.08 | 473.94 | 0 / 0 | 456.48 | 493.19 |
| Muse Glimmer BF16 | 3 / 960 | 2,262.15 | 1,903.55 | 2 / 15 | 1,857.97 | 1,903.84 |

The trade-off depends on the reply. For the 192-token JSON probe, Qwen4
fell from 381.89 to 336.93 decode tok/s when allowed to skip. The warm
target alone ran at 146.63 tok/s after restart. Qwen3.8 FP8 went from
335.52 to 335.33 tok/s, compared with 66.82 tok/s for the warm target.
Muse Glimmer went from 141.56 to 111.40 tok/s with a 35.19 tok/s target.
All 192 greedy IDs and all 68 IDs of a separate sampled prefix matched
K=0 in both configurations.

On a 96-token Rust reply, the FP8 seed still attempted 455 proposals
and accepted three. Qwen3.8 keeps using block verification after the
first match to replay its recurrent state. The request took 1,476 ms
versus 1,448 ms with the seed bypassed. Qwen4 tried 14 proposals on its
Rust reply, with none accepted. Both skipped drafting on the sampled
96-token prose request. These observations cannot bound overhead on
other inputs.

## Qwen4 long prompts with vision

The single-lane BF16 Qwen4-35B-A3B server used DFlash2, adaptive width, host
vision, 1,048,576 positions and a 93.56 GiB HBM plan. Each fresh request
included a 77-token image, the chat template and three five-digit codes
inserted near 10%, 50% and 90% of a synthetic log. The server counted the
prompt before generation. All requests used greedy decoding, a 64-token
output allowance and zero cached tokens. The trial used assistant-only
capture, so the long prompt itself contributed no training examples.

| Prompt tokens | Mode | Codes in order | Output tokens | Prefill s | Prefill tok/s | Decode tok/s | End-to-end tok/s | ms/step | AL | Accepted / proposed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | K=0 | 3 | 18 | 17.64 | 464.4 | 92.57 | 0.142 | 10.80 | 1.000 | 0 / 0 |
| 8,192 | DFusion | 3 | 18 | 17.43 | 470.1 | 189.69 | 1.027 | 14.94 | 2.833 | 11 / 22 |
| 32,768 | K=0 | 3 | 18 | 67.65 | 484.4 | 85.89 | 0.265 | 11.64 | 1.000 | 0 / 0 |
| 32,768 | DFusion | 3 | 18 | 67.87 | 482.8 | 131.15 | 0.265 | 18.52 | 2.429 | 10 / 21 |
| 131,072 | DFusion | 3 | 18 | 275.66 | 475.5 | 90.18 | 0.047 | 23.56 | 2.125 | 9 / 22 |
| 262,144 | DFusion | 3 | 18 | 566.95 | 462.4 | 118.15 | 0.027 | 17.98 | 2.125 | 9 / 24 |
| 1,048,384 | DFusion | 3 | 18 | 2,740.65 | 382.5 | 100.09 | 0.006 | 28.31 | 2.833 | 11 / 18 |

The 8K and 32K pairs matched on every output token and retrieved all three
codes. The longer requests check retrieval with DFusion enabled. The first
K=0 request and each fresh server at 128K and above include model loading
in end-to-end time. The checkpoint learned four examples across the two
shorter enabled replies. The three longer runs reopened the file at four,
five and seven examples. Offline inspection after the last shutdown
confirmed nine examples. No head had been promoted.

At the maximum prompt length the response contained only the three codes,
in order. The local HTTP request took 2,856.43 seconds including loading,
with 169.84 ms of decode after prefill. This short reply took six launches.
The 100.09 tok/s figure describes just the 17 tokens after the first token.
There was no K=0 timing or token comparison at this length.

Use the [retrieval check](../../dfusion.md#check-a-running-server) with
`--image --retrieval 8192 --compare-k0` to repeat this type of check.
Retrieval accuracy and exact token agreement are separate tests.

## Muse Glimmer verifier regression

With the assistant enabled and DFusion bypassed, the first code comparison
diverged at zero-based token index 48. The old 16-row verifier rounded the
normalized short-context probabilities before multiplying by the values. It
also accumulated long contexts in 4K pages. The target-only decoder used
16K chunks and normalized after accumulating values. The verifier now uses
the same chunk schedule and order of operations as the target-only decoder.
This applies to the native assistant and learned seeds.

On the original greedy request, target-only generation took 1,790 ms for
63 decode tokens. The old assistant path took 536 ms in 14 steps and gave
different output. With the correction it took 667 ms in 15 steps and
matched the target. The two runs used 4,096 and 32,768 positions
respectively. The different outputs, step counts and capacities prevent a
controlled speed comparison. Both assistant runs bypassed training.

The 32,768-position check repeated the four 64-token comparisons and
compared four more pairs of 173-token replies, including a sampled image
request. Pairs with 2,041, 2,551, 16,376 and 16,435 prompt tokens tested
the sliding-window and chunk boundaries. The assistant matched all
target IDs. Those last four checks used the template's default reasoning
effort and exhausted 64 tokens before producing any visible answer. They
provide evidence of verifier agreement only.

## Two-lane teacher checks

The BF16 test used 4,096 positions and text requests with no draft
checkpoint. It compared one greedy reply against K=0, ran two concurrent
requests, and compared a two-choice sampled request with and without
learning. Each sampled choice had its own token sequence. Each matched the
corresponding bypassed choice. One autonomous lesson followed. The batch
owners performed no speculative validation or deployment.

These initial runs also illustrate why token parity and training progress
need separate checks. The original queue could lose a whole group of
examples when two replies finished together. The drop counts are from
the server before shutdown. They exclude intentionally bypassed requests.

| Target | Matched greedy tokens | Matched sampled tokens per choice | Training examples | Dropped examples | HBM GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 32/32 | 42/42, 42/42 | 334 | 69 | 51.40 |
| Qwen4-35B-A3B | 32/32 | 42/42, 42/42 | 447 | 0 | 66.30 |
| Muse-Glimmer-1.5-30B | 32/32 | 42/42, 42/42 | 866 | 97 | 52.19 |

### Resume a teacher on one lane

We copied each two-lane file, reopened it on a single BF16 verifier lane
with the same model and set `--dfusion-lock open`. The two-lane tests had
frozen their files at the end. The first exam ran before any new training.
It used the example counts above and the settings in the short training
run, with 256-token cases for Muse Glimmer. Each run passed all six held-out
label checks. The detector had permission to use the prompt and output.

A greedy code request and a sampled prose request then matched all 64 IDs
of their respective K=0 controls. We used `--dfusion-source both` and
stopped each server immediately after the prose reply. The last column
comes from `--dfusion-inspect` in a separate process after shutdown.

| Target | Steps at first exam | Steps at stop | Queued examples | Steps on disk |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8 BF16 | 334 | 434 | 99 | 533 |
| Qwen4 BF16 | 447 | 558 | 110 | 668 |
| Muse Glimmer BF16 | 866 | 1,106 | 239 | 1,345 |

The previous shutdown path saved 434 and 558 examples in the same Qwen3.8
and Qwen4 runs. The new path finished the pending examples on the CPU.
No shutdown run started an additional lesson or trial.

Qwen3.8 kept its candidate inactive. It reached 1.564× target wall speed
on code but 0.973× on prose. Qwen4 measured 34.45% acceptance on code.
It had fewer than 64 proposals on prose, so the prose score stayed blank
and the candidate stayed inactive. Muse Glimmer promoted a rank-8 candidate at
the test minimum of 1.0×. Its category wall speed ratios were 1.059× and
1.006×, with acceptance of 5.53% and 2.63%. A result this close to 1.0×
is sensitive to timing noise. These short checks establish that a seed
can move between owners and reach a real verifier. They do not establish
that it will reach particular acceptance goals.
