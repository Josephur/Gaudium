# DFusion

DFusion learns which tokens to propose while the target model continues to verify every
token. It is opt-in. Supplying `--dfusion-file` creates or resumes one private checkpoint
for one selected generation model. All categories share one head.

See [passive learning on Direct](measurements/dfusion/passive.md) for measured
overhead on each target with and without a drafter. The
[one-card measurements](measurements/dfusion/README.md) cover promotion
checks for DSpine and DFlash2 and a seed trained on a fixed JSON schema.

## Choose a starting point

On Direct, use the generation model's normal H6 flag and add `--dfusion-file`.
With a matching `--draft-model`, DFusion learns to improve that drafter's proposals.
Omit the draft checkpoint to train a **seed**. A cold seed runs the target at K=0.
The engine starts using its proposals only after a candidate passes validation and
is promoted. A positive `steps` count means learning has started. A positive
`active_rank` means there is a deployed head.

| Direct target | Target weights | Single-lane context | With a draft checkpoint | Without one |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B (`--q3-direct`) | BF16 or FP8 | any multiple of 4,096 up to 262,144 | Matching DSpine, K=7 or 15, or adaptive | Seed, K=7 or 15 |
| Qwen4-35B-A3B (`--q4-direct`) | BF16, FP8, or BF16 with FP8 experts | Multiples of 4,096 through 1,048,576 | DFlash2, adaptive K=1, 3, 7 | Seed, K=1, 3 or 7 |
| Muse-Glimmer-1.5-30B (`--mg-direct`) | BF16, or FP8 dense weights | Up to 1,048,576 | Matching DFlash2 assistant, K=15 | Seed, K=15 |

The limits are context capacities. The engine reserves 128 positions. At
1,048,576 positions, a 64-token response leaves room for 1,048,384 prompt tokens,
including the image and chat template. The server's `POST /gaudium/count_tokens`
checks the exact request without opening the card. The full device plan must
fit available HBM. Use the supported
checkpoint directories, BF16 KV and readout, stable weights and the Direct runtime
for the selected family. A model supported only by another backend cannot run on
Direct by selecting a different flag. Embedding-only models do not generate draft
tokens.

All three single-lane paths support greedy and seeded sampled requests, and host
vision when the target has a tower. A request that needs a target-only readout
can still run at K=0. A media prompt never enters a replay, classifier or the
training buffer. With permission to learn from assistant text, the generated
reply may still be used. Such a reply can describe private input.

The trainable coefficients and optimizer live on the CPU. DFusion uses the
existing device owner for target generation and verification. It needs no NIC
engine, extra device context, or saved hidden states.

* **DSpine** uses the drafter's shortlist of 16 candidates and their transition
  scores. A low-rank adjustment learns from the verified prefix and first
  correction. A label outside the shortlist counts as a miss.
* **DFlash2** uses the proposed token IDs. Each original token has a prior.
  A correction must win the learned score and have at least four counts with
  no competing successor in the longest available suffix bucket, covering at
  least two tokens. The target still verifies the resulting block.
* **Seed** uses up to eight recent token IDs, two frequent successors per
  bucket and a low-rank scoring head. This can help on recurring structures
  such as records with a common schema.

On unfamiliar text a deployed seed can let the target take one step without
proposing anything. After the first generated token it looks for at least
a two-token match. Qwen4 and Muse Glimmer check again after each step.
Qwen3.8 can wait for a match at the start of the reply. After its first
block it keeps the selected width because each new block replays the
preceding block's accepted updates to the recurrent state. Target-only
steps can still supply training examples. They add nothing to the
acceptance numerator or denominator.

The target and any original drafter remain frozen. The export is a compact
proposal head. Training a full BF16 transformer drafter is a separate workflow.
See [offline draft training measurements](measurements/draft-distill-294/RESULTS.md).

## Start and resume

Use a private writable directory. Set the model, kernel, H6 and optional draft
paths for your installation. These examples assume the normal Direct card grant
and device configuration. Qwen4 block verification uses the Reports MME images
and token schedule. DFusion selects those options by default. A staged NIC
profile is only needed for separate NIC features.

For Qwen4 with DFlash2 and vision, a single served model can use the following
configuration. It waits for quiet periods to train and has separate held-out
acceptance goals for code and prose.

```sh
gaudium --serve --host 127.0.0.1 --model "local=$MODEL" --kernels "$KERNELS" \
  --q4-direct "$H6" --q4-direct-model local --q4-direct-g2r1 reports --q4-direct-plan token \
  --max-ctx 1048576 --parallel 1 --model-vision local=host \
  --draft-model "local=$DRAFT" --prefix-cache 0 \
  --dfusion-file personal.dfusion --dfusion-modes idle \
  --dfusion-threshold code=90%,prose=25%
```

With one model and a DFusion file, the engine can infer the Direct model ID
and the Qwen4 block settings. Keeping them explicit also lets you remove the
DFusion options to run the original drafter alone.

To start from the target alone, omit `--draft-model` and choose a **different**
file, such as `seed.dfusion`. For Muse Glimmer, replace the line of Qwen4
options with `--mg-direct "$H6" --mg-direct-model local` and use the
matching model and optional assistant directory. The standalone Muse Glimmer
generator also accepts `--mg-dflash2 "$DRAFT"` in place of `--draft-model`.

For a Qwen3.8 seed without any live text training, a dedicated server can generate
its own lessons between 22:00 and 06:00 UTC, for up to four hours of background
generation in this process.

```sh
gaudium --serve --host 127.0.0.1 --model "local=$MODEL" --kernels "$KERNELS" \
  --q3-direct "$H6" --max-ctx 4096 --parallel 1 --no-vision --idle-park 0 \
  --dfusion-file seed.dfusion --dfusion-modes autonomous \
  --dfusion-source synthetic --dfusion-threshold code=90%,prose=25% \
  --dfusion-autonomous-after 2m --dfusion-window 22-6 --dfusion-time 4h
```

On a dedicated card, `--idle-park 0` keeps the model resident even after training
ends. A parked model stays parked. With a managed card queue, use the normal queue
release controls. When serving multiple models, use `--dfusion-model local` and
route the intended aliases with `--q3-direct-model`, `--q4-direct-model` or
`--mg-direct-model`. Each ID must belong to its selected family. Use the same
model ID for the draft path. On Direct the route selects the drafter type even
when its directory has been renamed.

For a server with Qwen4 and stock Direct aliases, keep Qwen4's MME settings in
`SCAL_CFG_OVERRIDE_PATH` and `HABANA_SCAL_BIN_PATH`. Set
`GAUDIUM_DIRECT_STOCK_CONFIG` to the absolute path of the SDK's
`stock-sram.json`. Stock Qwen3.8 and Muse Glimmer workers use this patch and
clear the private image path in their own processes. Explicitly staged
profiles keep their own images and configuration. Each worker still verifies
its inputs on open. Set `GAUDIUM_MG_KERNELS` if the Muse Glimmer kernels are
neither in the `--kernels` directory nor in the default build directory.

For a standalone FP8 Qwen3.8 generation with DSpine, check token identity and
drain the collected examples before exit.

```sh
gaudium --generate --model "$MODEL" --kernels "$KERNELS" --max-ctx 4096 \
  --precision fp8 --q3-direct "$H6" --draft-model "$DRAFT" --draft-k 7 \
  --chat --no-think --prompt 'Write a Rust function that merges two sorted arrays.' \
  --max-new 256 --temperature 0 --compare-k0 \
  --dfusion-file dspine.dfusion --dfusion-modes passive,idle \
  --dfusion-source assistant --dfusion-threshold code=90%,prose=25%
```

Omit `--draft-k` to use the family defaults. A Qwen3.8 or Qwen4 seed defaults
to K=7. A Muse Glimmer seed uses K=15. Direct Qwen4 DFlash2 serving selects
width dynamically. Under `--generate` it can also pin a supported width.

### Check a running server

From the repository root, use the server's base URL without `/v1`. The
[HTTP check](../tools/quality/check_dfusion.py) reads the selected model ID
and sends synthetic code and sampled prose requests. It compares every
returned token ID at K=0, with DFusion bypassed, and with DFusion enabled.
The enabled requests can train the checkpoint. Use a disposable file if
you want to keep test data out of a personal model.

```sh
python3 tools/quality/check_dfusion.py --base "$SERVER" --image
```

Omit `--image` for text-only serving. Add `--wait-steps 60` to check for
training progress when the configured source and modes permit it. Add
`--require-proposals` for a drafter or a deployed seed that should be
active on these tasks. Omit it when testing a seed trained on a different
workload. Authentication can use `--api-key-env KEY_NAME`.
The check reports visible characters separately because a short answer
budget can expire before a reasoning model emits any visible text.

The check also reports pending examples and the increase in the server's
drop counter. Add `--require-no-drops` to fail on any new loss, even if
training advanced and all replies matched. Run this on a private server
because the counter covers all traffic. Pair it with `--wait-steps` to
verify progress. An inactive learner can have zero drops.

To check streaming and request controls on all five generation APIs, use
a private server with idle or passive learning, `--dfusion-source assistant`
and no other traffic. This check can train the file. It uses short
synthetic text and the default template for each endpoint.

```sh
python3 tools/quality/check_dfusion.py --base "$SERVER" --apis \
  --max-tokens 32 --wait-steps 60
```

Each endpoint gets its own target-only reference. The check compares
both streamed replies against that reference and expects HTTP 400 for
an invalid category, a non-boolean control and conflicting controls.
With `--wait-steps`, the check also verifies that K=0 and opt-out leave
the training queue and step count unchanged. It then waits up to the
specified number of seconds per endpoint for the enabled request to
advance training and empty the queue. Allow time for the configured
idle delay. Omit `--wait-steps` for inference-only testing.

To measure the cost of learning during generation, use a private server
with `--prefix-cache 0` and `--dfusion-modes passive`. Keep other requests
off the server during the comparison.

```sh
python3 tools/quality/check_dfusion.py --base "$SERVER" --pairs 8 --max-tokens 192 \
  --wait-steps 60 --require-no-drops
```

For each task the tool checks K=0, bypass and enabled replies, then times
eight more bypass and enabled pairs in alternating order. It checks every
token against the target. A positive median change means the enabled request
took longer. The comparison includes both collection and any change in
drafting caused by a deployed head. Use a fresh file and a long evaluation
interval to isolate collection.

For Muse Glimmer, try `--effort low --max-tokens 256`. When a template
cannot disable reasoning, background lessons and exams use the lowest
level the template supports and allow up to 256 output tokens, subject to
the available context. The other templates use 96. All cases in an exam
get the same limit. Changing that limit clears the old validation and staged
promotion when you resume. The deployed head and training progress survive.
Live requests keep the caller's settings.

To test a seed on a recurring task, follow the
[JSON seed exercise](measurements/dfusion/direct.md#train-a-seed-on-a-recurring-schema).
The `--records` check uses the same fields and a starting ID absent from the
supplied practice and exam prompts. It compares greedy and sampled output
tokens, including truncated replies. It does not validate JSON syntax.

To test long prompts, start a server with `--prefix-cache 0`. The following
check asks the server to count the full prompt, including the image and
chat template, before generation. It puts three codes near 10%, 50% and
90% of the text and requires all three in order in the visible reply.

```sh
python3 tools/quality/check_dfusion.py --base "$SERVER" --image \
  --retrieval 8192 --compare-k0 --wait-steps 60
```

`--retrieval N` replaces the short checks with one uncached prompt of
exactly N tokens. `--compare-k0` runs a second prefill to check token
identity. Omit it for a single retrieval check. With Qwen4 at 1,048,576
positions and a 64-token reply, try `--retrieval 1048384 --timeout 14400`.
The timeout is per request in seconds. A full prefill can take much longer
than a short request on a server configured for the same capacity.

### Learn on parallel lanes

The Direct text batch workers run at K=0, over the weight formats their engine
loads in several lanes. To collect verified training examples from several
lanes, serve without a drafter, set `--parallel 2` or another supported lane
count, and use a seed checkpoint.
Each choice has its own history. A shared prompt is counted once. The runtime
reports `teacher_only: true`, collects and trains, and can run autonomous
lessons. It cannot measure speculative acceptance, validate, promote or
deploy proposals on these lanes. Resume the same file with `--parallel 1`
to validate and use the seed. A batch teacher needs a resumable seed file.
It rejects inference-only exports, draft checkpoints and explicit vision.

To check concurrent collection, use a private teacher with
`--dfusion-source assistant`, an empty queue, and idle or passive training.
Set the client count to the number of lanes you want to exercise. For
Muse Glimmer, add `--effort low`.

```sh
python3 tools/quality/check_dfusion.py --base "$SERVER" --clients 8 \
  --max-tokens 48 --wait-steps 60
```

Each client gets a target-only reference. Two groups of concurrent requests
then reverse which clients opt in. The check compares every token. With
`--wait-steps` it also requires exactly one example per opted-in reply token
after the first, no losses, and correct attribution when both code and
prose goals are configured. Keep other traffic off this server. Omit
`--wait-steps` to check just the generated tokens.

The standalone `--q3-direct-batch`, `--q4-direct-batch` and
`--mg-direct-batch` commands can also teach a seed, even with one lane.
Use the same target, precision and checkpoint when you switch between a
batch command and a server. For example, given a JSONL file with one
`{"id":"example","prompt_ids":[50,96,3037,785]}` request per line,
you can run a batch and drain its verified replies into the seed.

```sh
gaudium --q3-direct-batch --model "$MODEL" --kernels "$KERNELS" --h6 "$H6" \
  --lanes 2 --max-ctx 4096 --prompts requests.jsonl --out replies.jsonl \
  --dfusion-file seed.dfusion --dfusion-source assistant --dfusion-modes idle
```

Use target-specific token IDs. Muse Glimmer uses `--prompts-jsonl` and
`--out-jsonl`. Keep all output paths separate from the checkpoint. Batch
commands append no synthetic requests to the result stream. With
`--dfusion-modes idle,autonomous` and no explicit time limit, one eligible
lesson can run after the queue drains. Use `--generate` or `--serve` with a
single verifier lane for deployment.

### Resume safely

Use separate files for different backends, target weights, tokenizers or draft
checkpoints. Reuse the same file and model to resume with a different mode. The file
retains the initial rank, shape lock, active and working weights, optimizer, promotion
history, curriculum position, aggregate results and category targets. Pass the same
custom lesson and exam files on subsequent runs. A change of evaluation suite,
thresholds or width invalidates the old validation and staged candidate. Source
permissions, modes and run budgets come from the current launch. An interrupted
validation can be repeated from the last saved learning state.

### A file belongs to the formats it was made with

A checkpoint is tied to the target, its tokenizer, the drafter and the formats of the
weights and of the cached keys. LBF16 holds the same numbers as BF16, so the two share
their files. The file keeps these requirements in words, and `--dfusion-inspect` prints
them as `needs`.

On a server with a model registry, a draft made on the model screen has them in its name:
"coding" becomes `coding.bf16.dflash2.dfusion`. The screen also lists the drafts made for
other formats. When the draft and the selected formats do not go together, it says what is
selected and what the draft was made for, and offers to load the matching settings or to
keep the settings with DFusion off.

On such a server a kept draft that does not fit its model any more does not stop a start.
One that does not go with the formats, the drafter, the lanes or the cards its model has
now, or that cannot be read, is left out, and the screen gives the reason. A file that
another program holds open for writing still ends the start. Without a registry the command line names the file and the
formats, and a server refuses them when they do not go together, as `gaudium generate`
does.

Files of earlier versions are read, and rewritten with their requirements when they are
opened. Earlier versions cannot read the new files. A file made with LBF16 weights before
this change fits no load any more: make a new one.

## Decide when to learn

Pass any combination of `passive,idle,autonomous` to `--dfusion-modes`. A new run with
only `--dfusion-file` defaults to `idle`.

| Mode | Behavior |
| --- | --- |
| `passive` | Collect permitted examples and train a shadow head in small, throttled CPU batches during use. |
| `idle` | Collect permitted examples and wait for a quiet engine before training. The default wait is 30 seconds. |
| `autonomous` | Generate synthetic exercises on the resident model once the server is quiet. The default wait is two minutes. |
| `paused` | Keep using the deployed head and stop collecting, training and validating. |
| `disabled` | Bypass DFusion completely. The original DSpine or DFlash2 drafter remains available. |

The last two modes stand alone. A queued request interrupts background generation at
the engine's cancellation boundary. Chats on other models, requests that bypass
DFusion and embeddings also keep the idle learner on hold until they finish.
The server checks permission when it receives a generation request. Pausing
and resuming collection cannot enroll a request already in the queue, another
choice of the same reply or a later round of a server-side tool call. Send a
new request after resuming to contribute examples.

A CLI run drains admitted examples at the end
without waiting for a server idle timer. With autonomous mode it generates one lesson
by default. Use a time budget for a longer CLI session.

**Data permissions are independent of modes.** The default source is `assistant`.
Use `--dfusion-source prompts` for prompt tokens only, `both` for both sides, or
`synthetic` to exclude live text. Live sources require passive or idle mode. Autonomous
lessons have a separate switch. DSpine can replay permitted prompt slices during
quiet periods. When a slow category automatically switches to target-only
generation, DSpine can also replay up to 256 tokens of the permitted reply so
that learning can continue. An explicit request for method `0` skips collection.
For the seed and DFlash2, prompt
tokens train the host suffix predictor directly. Mode controls cannot grant additional
source permissions. Assistant responses may quote prior context even with prompt
learning off. Prefer synthetic-only learning on a shared server.

A client can set `"gaudium_dfusion": false` to skip collection and the learned
head for one request. An existing drafter can still run. To use the target alone,
send `"gaudium_method": "0"`. These controls work on `/v1/chat/completions`,
`/v1/messages`, `/v1/responses`, `/v1/completions` and `/completion`.
An explicit `"gaudium_dfusion_category": "code"` must match a configured goal.
Leave the category out when opting out. A conflicting category or a non-boolean
`gaudium_dfusion` returns HTTP 400 before generation.
For a Direct media request these settings govern the verified text reply only.
An explicit label can classify it without inspecting the prompt. Other runtimes
continue to bypass media requests and reject explicit enrollment of media.

## Measure acceptance

`--dfusion-threshold 50%` gives the whole evaluation suite one target. To protect
different workloads separately, choose up to 32 distinct labels, for example
`--dfusion-threshold code=80%,prose=30%,json=70%`. A number with or without
`%` represents percentage points. Supply either one global target or a list.

Acceptance is the number of **accepted proposals divided by verified proposals**.
The target's guaranteed token is excluded. For instance, five accepted proposals
out of seven give 71.4% acceptance. A step that also emits the target's extra token
has an accepted length of six. The two measurements answer different questions.

* **Observed** acceptance comes from eligible live traffic. The request label takes
  priority. With permission to read prompts, short cues can tag a request with
  overlapping tasks such as `coding`, `analysis`, `math`, `technical`, `creative`,
  `conversation`, `transformation` or `agentic`. A streaming detector tracks output
  such as `code`, `code.rust`, `json`, `prose`, `tool`, `reasoning`, `markup` or
  `math_expression`. The detector reads delimiters and syntax cues. It separates
  Muse Glimmer's reasoning and tool recipients from visible content. A code fence
  in a reasoning or tool message does not register a programming language. If no
  goal covers that channel, its output can stay unassigned. To measure a whole
  programming request, including its explanation, use `coding` with prompt
  permission or supply an explicit request category. Use `code` to track code
  segments. Unmarked text, mixed blocks and languages can be misclassified. Task and
  output counts can overlap, so adding them together is not meaningful. For a
  category list, the live proposal counters `labelled`, `detected` and `unassigned`
  count each proposal once. These measure coverage. They cannot establish accuracy.
* **Validated** acceptance uses explicitly labeled held-out prompts at a fixed block
  width (K=7 for adaptive Direct Qwen4 DFlash2, the smallest loaded K for DSpine).
  Each case runs greedy K=0,
  the incumbent and the candidate. A cold seed uses K=0 as its incumbent. Automatic
  mode also measures the previous head if rollback is available and the rank lock
  allows it. Prompts are uncached, run order rotates and every continuation must match K=0
  token for token. A mismatch pauses training. Each category needs at least 64 verified
  proposals. If a Direct seed proposes too few tokens, the candidate score for that
  category stays blank. The panel explains why. The API returns a measured
  `candidate_speedup` with a null `candidate` acceptance rate. A target without
  a deployed seed also has no `validated` rate. Such a trial cannot promote
  a candidate or justify increasing rank. The last reliable acceptance floor
  for the deployed head still applies.
  After repeated stalls, use more representative practice and exam prompts before
  resuming. Daily chat statistics cannot declare success.

**Check your labels.** After a completed validation, each named category shows how
often the automatic detector agreed with its held-out labels. The detector receives
the K=0 output without the label. In assistant or synthetic mode it uses only that
reply. With `both` it can also use the prompt, and in prompt-only mode it sees
only the prompt. A reply needs a majority of content tokens for one primary
category. Role headers and control tokens abstain. Reasoning and tool content
only vote when you select those categories. Unclassified visible text still
counts toward the total, so a single line of code in a long paragraph cannot
win by default. A response with no eligible content has no output label.
An overlapping prompt task can independently match. Each case counts once as a
match, a different label or unassigned. The API reports these as `label_check`
with the source in effect during that trial. A single global goal skips this check.
Agreement on a small suite does not establish accuracy on everyday traffic.
Use explicit request labels for custom categories or frequent disagreements.
The original held-out labels always determine acceptance and promotion.

The default built-in exercises are a small initial check. Supply your own representative
workloads to set meaningful targets. `--dfusion-prompts train.tsv` and
`--dfusion-eval heldout.tsv` accept UTF-8 lines of **category, one tab, prompt**.
Use at least three distinct held-out prompts per goal. Each file is limited to 128 KiB,
512 prompts and 1,024 bytes per prompt. Blank lines and lines starting with `#` are
ignored. The loader rejects duplicate held-out text or exact overlap with the lesson
set. Built-in practice also checks each generated variation against the held-out
prompts. Keep paraphrases and task variants separate yourself.

```text
code.rust	Write a Rust iterator over adjacent pairs without copying elements.
prose	Describe the first snowfall in a small harbor town.
```

Custom labels use lowercase letters, digits, periods, underscores and hyphens.
The prefix `seen.` is reserved for discovery counts.
A category without built-in exercises needs labeled evaluation examples, plus
training examples for autonomous learning. Supplied lesson text is used as written.
Synthetic lessons favor the largest relative shortfall, with periodic practice on
other categories. `--dfusion-discovery suggest` lists recurring fenced programming
languages after five requests by default. It reads only permitted sources. Prompt
inspection uses up to 192 recent tokens and 2,048 bytes. Multiple fenced blocks in
the same language count once per request across the prompt and response. Set
`--dfusion-discovery-min` to change the count. `auto` also uses recurring languages
in built-in coding practice. Discovery is off by default. It keeps the same shared
weights and success criteria.

## Control cost and promotion

The engine keeps the serving head fixed for a whole request. A bounded host worker
updates a separate copy with a clipped, sparse optimizer. The verifier supplies the
confirmed prefix and the correct next token. Guesses after a wrong predecessor
are discarded. A full queue evicts the oldest example. The foreground never
waits for space. A single-lane verifier can drop a group if the queue is busy.
Parallel teachers submit replies after generation. When several finish together,
they take turns copying at most 64 examples at a time. Training and token
classification both run outside the queue lock.

When a K=0 reply arrives all at once, the seed wakes the learner after at
most 4,096 tokens or one queue capacity, whichever is smaller. This keeps a
sleeping learner from competing for the queue midway through most replies.
Check `buffer` for pending examples and `dropped` for lost ones.

The worker sleeps when it has no work. Pausing, disabling, freezing or reaching a
settled or limited state discards the examples still in the queue and releases its
allocation. A resumable checkpoint keeps the optimizer on the host so training can
continue from the same step. A read-only export needs neither the optimizer arrays
nor the queue.

| Setting | Default and effect |
| --- | --- |
| `--dfusion-ram` | 64 MiB for the learner, model copies, codec scratch and ring. The ring is capped at 1,048,576 examples. This budget excludes the engine, base model, tokenizer, ordinary verifier and process overhead. |
| `--dfusion-hbm` | Zero additional training HBM. All current learners are host-side. A higher ceiling reserves no memory. The ordinary speculative verifier still needs its own HBM plan. |
| `--dfusion-overhead` | 1%, configurable up to 4%. Sampled readback time and foreground CPU duty are throttled independently. This is a feedback target. Measure end-to-end latency on your workload. |
| `--dfusion-interval` | 4,096 eligible examples between evaluations, including shortlist misses. |
| `--dfusion-rank`, `--dfusion-max-rank` | Initially 8 or the specified ceiling if lower. The default ceiling is 32 and the absolute maximum is 64. A small RAM budget can further restrict the ceiling. |
| `--dfusion-max-size`, `--dfusion-max-params` | Limit the exported head in bytes (default 16 MiB) and the number of trainable coefficients. The full resumable file includes other copies and optimizer state. A seed or DFlash2 head also includes a fixed 256 KiB predictor. |
| `--dfusion-lr` | 0.003 initially. Once a fixed-rank head is deployed, the learner uses a tenth of this rate. |
| `--dfusion-min-speedup` | Require at least 1.05× aggregate wall speed over K=0 and a faster decode. The minimum configurable ratio is 1. |
| `--dfusion-growth` | Try a higher rank after four stalled trials in `conservative`, three in `auto`, or two in `aggressive`. `fixed` prevents resizing. |
| `--dfusion-shrink` | `on` by default. When unlocked, try a smaller head in the background and retain the larger one on failure. |

The size policy tests a new rank without changing the active head. Additional rank
components start with one nonzero factor and one zero factor. This preserves the
initial scores and lets the added parameters learn. Shrink keeps the strongest
components and their optimizer state. The size limits apply to DFusion's learned
head, not the frozen base checkpoint.

DFusion reduces the default initial rank to fit the smallest of the RAM, rank,
parameter and file-size limits. The status shows the effective ceiling. A requested
initial rank or existing checkpoint that exceeds a limit is rejected without
modifying the weights. Use an integer or a decimal `K`, `M` or `B` suffix for
parameter counts, and bytes or `KiB`, `MiB` or `GiB` for memory and file sizes.

A candidate must protect already-met goals, stay within each category's latency
tolerance, and improve the remaining acceptance shortfall or provide a measured
speed or size benefit. Raising the rank of a deployed head also requires a measured
speed improvement. A slower-than-K=0 category can bypass speculation when the
request's category is known and its width was not pinned. Two consecutive successful
evaluations can put the learner to sleep. If a target stalls at its limits, the
phase becomes `limited`, with the best head still available. A settled learner can
wake after two low windows of at least 512 verified proposals apiece.

A settled Direct seed can also wake if it stops finding matches. With live
response learning enabled, it watches for 1,024 skipped lookups in one
category without a proposal. Each reply contributes at most 512. A
verified proposal in that category resets the count. Cancelled replies,
requests forced to K=0 and paused collection add no skips. This check
keeps the existing head in service while learning resumes.

The default `--dfusion-lock first` fixes the rank on the first promotion. Use
`fixed` to lock the rank immediately, `open` to allow changes again, or `frozen`
to stop all updates. The lock is saved. `--dfusion-promote auto` publishes a passing
candidate between requests. `manual` waits for owner approval. `restart` stages
the candidate until another eligible run with the same suite and restart policy.
One previous head is retained for rollback, including a return to the original
base on the first promotion. When the previous head has a different rank, set
the lock to `open` before rolling back. A blocked rollback keeps the backup.

If the candidate fails in automatic mode, DFusion can restore the previous head
after measuring at least 5% better aggregate speed and faster decode on the same
suite. It must preserve protected goals and category latency limits. Returning a
seed to K=0 requires faster wall time and decode in every category. The
`auto_rollbacks` counter records these changes. Manual and restart policies leave
rollback to the owner.

## Limit overnight use

`--dfusion-window 22-6` covers 22:00 through 05:59 UTC. Omit it for any hour.
`--dfusion-idle-after 30s` sets the minimum quiet period for background generation.
Synthetic lessons also wait for `--dfusion-autonomous-after 2m`. The longer delay wins.
`--dfusion-time 4h` limits accumulated background generation in this run, including
validation and prompt replay. None of these settings starts an external process.

Background generation does not reset the server's idle clock. By default a standalone
server can park after five idle minutes. On a shared card keep the usual queue
configuration. Use `--idle-release` in place of `--idle-park` with `--card-queue`.
Setting `--idle-release 0` keeps a resident model while nobody waits. The normal
yield rules still apply when another job needs the card. The UI shows the configured
release time and warns when it conflicts with the delay before practice.

Supply a read-only integer power sensor with an explicit unit to enable power checks.
For instance, use `--dfusion-sensor "mW:$SENSOR" --dfusion-power 250W --dfusion-energy 400Wh`
when the selected sensor reports milliwatts. Use `uW:` for a microwatt source. Verify
the unit and the device that the sensor measures. Missing, invalid or zero readings
fail closed. Each background job checks the current power before starting. The energy
estimate uses the higher of the two boundary readings and the job duration. It includes
other device work and misses peaks between samples. A running job may cross a limit.
These are scheduling controls. They do not set a hardware power cap or meter host CPU
energy. Active clocks and energy estimates reset at process startup.

## Control a running server

Open **Engine & Model → DFusion** in the Web UI or use the JSON API. Keep the endpoint
private and configure the server's API key on a shared network. The key, if set, is
required for both endpoints. Without a key, control is limited to loopback. Examples
below assume a local server without a key.

```sh
curl -sS http://127.0.0.1:8090/gaudium/dfusion
curl -sS http://127.0.0.1:8090/gaudium/dfusion \
  -H 'Content-Type: application/json' \
  -d '{"action":"modes","value":"idle,autonomous"}'
curl -sS http://127.0.0.1:8090/gaudium/dfusion \
  -H 'Content-Type: application/json' \
  -d '{"action":"threshold","value":"prose=35%"}'
curl -sS http://127.0.0.1:8090/gaudium/dfusion \
  -H 'Content-Type: application/json' \
  -d '{"action":"discovery","value":"suggest"}'
curl -sS http://127.0.0.1:8090/gaudium/dfusion \
  -H 'Content-Type: application/json' -d '{"action":"lock","value":"frozen"}'
```

`modes`, `lock` and `discovery` take their corresponding flag values. Mode and discovery
changes last until restart. A `threshold` edit updates one or more configured goals and
saves them to the checkpoint. Other goals keep their existing percentages. Use a
single percentage for a global goal. Editing cancels a running trial and resets
validation without changing the deployed weights. Resolve a staged promotion
first. Adding categories requires restarting with a matching evaluation suite.
An explicit launch threshold overrides the saved goals. The following actions
take no value.

| Action | Effect |
| --- | --- |
| `save` | Write pending progress now. |
| `promote` | Activate a previously validated candidate. |
| `discard` | Drop a staged candidate and return the learner to the current head or seed. |
| `rollback` | Restore the previous deployed head and reset validation. |
| `resume` | Restart a settled or limited learner, or retry after fixing an error. Unlock frozen weights first. |

The status response includes counters, measured acceptance, trial results, the shape
lock, current and candidate ranks, resource limits, dropped samples, suggestions and
the last power reading. It omits prompt text and the checkpoint path. With no checkpoint
configured the server returns `{"enabled":false}`.

## Keep or share a checkpoint

```sh
gaudium --dfusion-inspect personal.dfusion
gaudium --dfusion-export personal.dfusion released.dfusion-head
```

Inspection reads the last saved state without opening the device. It reports
the working rank, deployed rank (`active_rank`, zero for the original model),
staged rank, progress and each goal's most recent validation and label check.
The phase describes the saved weights. Active modes and remaining run budgets
belong to the running process.

The writer holds an exclusive side-file lock. A save uses a private temporary file,
sync and atomic replacement. Automatic saves run approximately every 30 seconds when
dirty, after completed validations and at normal shutdown. Allow disk space for both
old and new files during replacement. A manual save records completed updates.
On graceful server shutdown, after releasing the device, the learner has 250 ms
to start additional CPU batches from the permitted queue. It stops at the next
validation boundary. Shutdown never starts a replay, lesson or evaluation.
Pause or disable learning first to discard pending examples. Unconsumed
examples and unfinished evaluation cases do not survive a restart.

A checksum protects the checkpoint. The base-model
binding uses configuration and tokenizer data, the shard manifest and sampled weight
ranges. It cannot detect every change inside large weight files.

Export requires a deployed head and a new destination. Supply the resulting file
via `--dfusion-file` with the same base model and backend to use it read-only. The
export excludes optimizer state, historical metrics and the backup. DSpine and
DFlash2 heads still need their original drafters. The file contains no conversation transcripts,
ordered token history or raw hidden-state cache. Learned weights, including the
suffix predictor's successor token IDs, may reveal information about examples. Treat both files
as private and check the base-model license before sharing.

## Connecting another drafter

The engine owns proposal generation and verification. The shared learner owns
the model revisions, optimizer, scheduling, labels, validation and persistence.
Another backend needs to describe its proposals and how to hand them to the
verifier. It does not need its own training loop.

1. Register a distinct checkpoint ID in [Backend](../gaudium/src/dfusion/model.rs).
   In [admission](../gaudium/src/dfusion/runtime.rs) check the model family,
   lane count, width and precision, and bind the checkpoint to the base weights,
   tokenizer and any independent draft readout.
2. Choose an observation method in [Tap](../gaudium/src/dfusion/stream.rs).
   A scored shortlist can use the residual scorer. A block of token IDs can
   use the suffix predictor. A backend with different buffer shapes needs
   its own bounds checks and adapter to the shared examples.
3. Pin one head for the request. Preserve the verified anchor and hand off
   any replacement proposals before their verifier launch. Keep the ordinary
   pipeline when only observing. See the [Direct worker](../gaudium/src/engine/direct_worker/fusion.rs)
   and [Muse Glimmer verifier](../gaudium/src/engine/muse_glimmer/direct/fusion.rs).
4. Report the committed prefix and the first teacher correction once. Discard
   guesses after a wrong predecessor. Check short replies, cancellation, a
   partial final block, sampled generation and device-buffer handoff. Compare
   token IDs with K=0 at the same precision before measuring speed.

Additional model families need explicit admission and a verified proposal path.
Selecting a backend by a new command-line name alone cannot enable training.
