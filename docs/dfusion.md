# DFusion

DFusion learns which tokens to propose while the target model continues to verify every
token. It is opt-in. Supplying `--dfusion-file` creates or resumes one private checkpoint
for one selected text model. All categories share one head.

See the [one-card measurements](measurements/dfusion/README.md) for passive overhead,
how the promotion checks handled DSpine and DFlash2, and a seed trained on a fixed
JSON schema.

## Choose a starting point

| Path | What learns | What the verifier runs |
| --- | --- | --- |
| Existing DSpine | A low-rank score adjustment over the 16 candidates at each position. It learns from the verified prefix and the first correction. | Qwen3.8-27B Direct, BF16 or FP8 with matching DSpine precision, one lane. |
| Existing DFlash2 | A local prediction of recurring corrections to the seven proposed tokens, using the shared suffix predictor and low-rank scoring head. | Dense Qwen3-family Wave, Safetensors, one lane, K=7 without lookup rows. |
| New drafter | A bounded suffix predictor with two frequent successors per bucket and a low-rank head. It starts without a draft checkpoint. | Dense Qwen3-family Wave, one fixed width of 1, 3, 7 or 15. Generation uses K=0 until a head earns promotion. |

The trainable coefficients and optimizer live on the CPU. The DSpine path reads its
existing transition scores, candidate IDs and normalization factors. It leaves the
pretrained transformer, its precision and the target weights unchanged. A candidate
outside the shortlist counts as a miss. The seed path proposes from up to eight recent
token IDs. It can be useful for recurring structure such as records with a common schema.
It uses greedy speculation and falls back to K=0 for sampled or host-constrained
requests. DFusion does not take a NIC engine or open a second device.

A DFusion export contains a compact proposal head. Training or exporting a full
BF16 transformer drafter is a separate workflow. The project also has
[offline draft training measurements](measurements/draft-distill-294/RESULTS.md)
for experiments that save hidden states.

The DFlash2 path reads the original proposal IDs. It gives each original token a
prior and learns alternatives from recurring continuations. A correction must win
the learned score and have at least four counts with no competing successor in
the longest available suffix bucket, covering at least two tokens. The verifier
stays pipelined during passive capture. A deployed head can adjust proposals
between steps, which requires waiting for the previous verification to finish.
The promotion test charges it for that work. The original DFlash2 weights remain fixed.

This release supports a single text lane and stable model weights. Other draft
architectures and the Qwen4 Direct implementation need separate verifier hooks.
Unsupported combinations fail during configuration. Normal generation without
`--dfusion-file` does not start a learner.

## Start and resume

For a new drafter, choose a directory only you can read and write. Set the model and
kernel paths for your installation.

```sh
gaudium --serve --host 127.0.0.1 --model "local=$MODEL" --kernels "$KERNELS" \
  --max-ctx 4096 --parallel 1 --draft-k 3 --idle-park 0 \
  --dfusion-file personal.dfusion --dfusion-modes idle,autonomous \
  --dfusion-source synthetic --dfusion-threshold code=80%,prose=30% \
  --dfusion-autonomous-after 2m --dfusion-window 22-6 --dfusion-time 4h
```

This example trains only on synthetic material between 22:00 and 06:00 UTC, for up to
four hours of background generation in this process. On a dedicated card,
`--idle-park 0` keeps the model resident through the night, even after training
ends. A parked model stays parked. For several served models, select one with
`--dfusion-model local`. To prepare the seed verifier's recipes without a device, use
`gaudium --build-cache --model "$MODEL" --kernels "$KERNELS" --max-ctx 4096 --spec dfusion --draft-k 3`.
Use the same precision and cache options as the live run.

For an existing drafter, keep the normal [Direct configuration](reference.md) including
the stock SRAM configuration and H6 input. For example, on a system configured to run
Direct with a matching FP8 checkpoint and drafter, a single text generation can collect
examples and drain them before exit.

```sh
gaudium --generate --model "$MODEL" --kernels "$KERNELS" --max-ctx 4096 \
  --precision fp8 --q3-direct "$H6" --spec dspine --draft-model "$DRAFT" --draft-k 7 \
  --chat --no-think --prompt 'Write a Rust function that merges two sorted arrays.' \
  --max-new 256 --temperature 0 --compare-k0 \
  --dfusion-file personal.dfusion --dfusion-modes passive,idle \
  --dfusion-source assistant --dfusion-threshold code=80%,prose=30%
```

For a Wave DFlash2 drafter, supply the matching draft checkpoint and keep K=7.
For example, a synthetic-only practice run on a dense FP8 target can use
the following command.

```sh
gaudium --generate --model "$MODEL" --kernels "$KERNELS" --max-ctx 4096 \
  --precision fp8 --spec dflash2 --draft-model "$DRAFT" --draft-k 7 \
  --chat --no-think --prompt 'Return a JSON array of three records with id and name.' \
  --max-new 192 --temperature 0 --compare-k0 \
  --dfusion-file records.dfusion --dfusion-modes autonomous \
  --dfusion-source synthetic --dfusion-threshold json=70% --dfusion-time 10m
```

Use separate files for different backends, target weights, tokenizers or draft
checkpoints. Reuse the same file and model to resume with a different mode. The file
retains the initial rank, shape lock, active and working weights, optimizer, promotion
history, curriculum position, aggregate results and category targets. Pass the same
custom lesson and exam files on subsequent runs. A change of evaluation suite,
thresholds or width invalidates the old validation and staged candidate. Source
permissions, modes and run budgets come from the current launch. An interrupted
validation can be repeated from the last saved learning state.

With `--serve`, pair the target and draft using the same model ID, for example
`--model "local=$MODEL" --draft-model "local=$DRAFT"`. The server recognizes a
DFlash2 checkpoint directory by `dflash` in its name. Omit `--draft-k` for this
configuration. The server supplies K=7.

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
A CLI run drains admitted examples at the end
without waiting for a server idle timer. With autonomous mode it generates one lesson
by default. Use a time budget for a longer CLI session.

**Data permissions are independent of modes.** The default source is `assistant`.
Use `--dfusion-source prompts` for prompt tokens only, `both` for both sides, or
`synthetic` to exclude live text. Live sources require passive or idle mode. Autonomous
lessons have a separate switch. The DSpine prompt path replays short, bounded prompt
slices through the verifier during quiet periods. For the seed and DFlash2, prompt
tokens train the host suffix predictor directly. Mode controls cannot grant additional
source permissions. Assistant responses may quote prior context even with prompt
learning off. Prefer synthetic-only learning on a shared server.

A client can set `"gaudium_dfusion": false` on a chat request to skip collection and
the learned head, or `"gaudium_method": "0"` to request target-only generation.
An explicit `"gaudium_dfusion_category": "code"` must match a configured goal.
The server bypasses DFusion for media input. Explicit requests for DFusion on
images, video or audio fail with an error.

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
  `math_expression`. It uses delimiters and syntax cues. It can misread unmarked
  text, mixed blocks and languages. Ambiguous cases can remain unassigned. Task and
  output counts can overlap, so adding them together is not meaningful. For a
  category list, the live proposal counters `labelled`, `detected` and `unassigned`
  count each proposal once. These measure coverage. They cannot establish accuracy.
* **Validated** acceptance uses explicitly labeled held-out prompts at a fixed width
  (the smallest loaded width for an adaptive drafter). Each case runs greedy K=0,
  the incumbent and the candidate. A cold seed uses K=0 as its incumbent. Automatic
  mode also measures the previous head if rollback is available and the rank lock
  allows it. Prompts are uncached, run order rotates and every continuation must match K=0
  token for token. A mismatch pauses training. Each category needs at least 64 verified
  proposals. Daily chat statistics cannot declare success.

**Check your labels.** After a completed validation, each named category shows how
often the automatic detector agreed with its held-out labels. The detector receives
the K=0 output without the label. In assistant or synthetic mode it uses only that
reply. With `both` it can also use the prompt, and in prompt-only mode it sees
only the prompt. A reply needs a majority of token votes for one primary category.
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
are discarded. A full queue evicts the oldest sample and a busy queue can drop an
incoming sample. The foreground never waits for space.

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
old and new files during replacement. Unconsumed examples and unfinished evaluation
cases do not survive a restart. A checksum protects the checkpoint. The base-model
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
   pipeline when only observing. The [Wave hook](../gaudium/src/engine/spec_dfusion.rs)
   demonstrates the distinction between these two cases.
4. Report the committed prefix and the first teacher correction once. Discard
   guesses after a wrong predecessor. Check short replies, cancellation, a
   partial final block, sampled generation and device-buffer handoff. Compare
   token IDs with K=0 at the same precision before measuring speed.

Additional model families need explicit admission and a verified proposal path.
Selecting a backend by a new command-line name alone cannot enable training.
