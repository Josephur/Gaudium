# Activation steering (`--steer`)

A steering patch names one direction `r` of the hidden state per layer. One of the card's idle NIC cores
(`docs/nic-cores.md`) reads how far hidden rows point along each direction (`h . r`): the prompt's last token,
and every generated token. The dose belongs to the projection

```
h' = h - dose * (h . r) * r
```

which takes the direction out of a hidden row (dose 1), leaves the row alone (dose 0) or adds the direction
(a negative dose). On Gemma 4 a device kernel runs the projection on the output of one layer, at every position
of the prompt and of the reply, with a dose it reads from device memory at every launch: no weight changes, and
turning it on, off or to another dose needs no reload and no new recipe. The Web UI shows the readings as a
layer-by-token map with the control beside it (the "Dimmer").

The method is the single-direction refusal ablation of Arditi et al., "Refusal in Language Models Is Mediated by
a Single Direction" (arXiv 2406.11717), in the form of the `refusal-dimmer` walkthrough
(github.com/jcpsimmons/refusal-dimmer, MIT): one unit vector, one layer, every position, a dose, and the same
reading as a tripwire. The code here is Gaudium's own.

Opt-in and off by default. Without the flag nothing changes: no extra buffer, the same tokens, the same speed.
With the flag, steering still starts **off**: it is turned on, set and turned off again while the server runs,
and at dose 0 the tokens are those of a run without the flag.

```
gaudium --no-comm-layer --nic-firmware eng_gaudium_nic.bin --steer patch.json --serve ...
gaudium --no-comm-layer --nic-firmware eng_gaudium_nic.bin --steer patch.json --generate ...   # prints a summary per request
```

| Option | Meaning |
|---|---|
| `--steer <patch file>` | read this patch for every model (needs `--nic-firmware`); taken before the mode |
| `--steer <model id>=<patch file>` | give the model `<model id>` a patch of its own (repeatable, once per id); a model with no file of its own takes the plain file, and with neither it is served without steering and `/props` says why |

Every file named is read at start, so a file that cannot be read fails the start, not the first request. A
direction is a row as long as one model's hidden state, so a server of several model shapes needs a file per
shape.

## What works today, and what does not

**Applied on Gemma 4 (Direct and stock), Muse Glimmer (Direct), Qwen 3 / 3.5 / 3.6 (Direct), Qwen 4 MoE (Direct), and Inkling 2 (Direct)** (`insight.steer.apply.wired: true` in `/props`): the projection runs on the output rows
of the patch's trigger layer (on Inkling 2, the trigger application `0..n_apps` of the looped trunk; on Qwen 4 MoE, the 4-stream `8,192`-wide hyper-connection residual `L<l>_R_out`), in the prefill and in every decode step, with a fixed dose (mode `manual`) or the
dose the rule sets from the prompt's end (mode `auto`: its last token, or the one a prompt reading names). Every lane (`--parallel N`, where supported) has a dose of its
own, so concurrent requests with different controls each get the tokens they get alone, and a drafter
(`--draft-model`: the assistant, DFlash2, DSpine, or Inkling 2's own `mtp` drafter) leaves the tokens those of the same dose without it. A load
with `--steer` is refused, with the reason, where the projection is not wired: a calibration load, a hidden
width that is not a multiple of 128, or a kernel directory without the steering library. On stock Gemma 4, a request with images
or audio is refused while steering is on for it (turn it off for that request:
`"gaudium_steer": {"enabled": false}`).

A request that names its own `gaudium_steer` keeps that setting until it ends; live `POST /gaudium/patch`
updates affect only requests that did not name one. Any prompt whose dose changes while it is being read is
not stored in the prefix cache (card, host RAM, or disk). On Qwen 4 MoE Direct under mode `auto` with a
prompt reading before the last token (`back > 0`), prefix reuse and keeping cover all grid positions up to
the reading row (`<= verdict_row`).

**Per-token readouts on Direct engines:** every steered Direct family (Gemma 4, Qwen 3 / 3.5 / 3.6, Qwen 4 MoE
block verifier and multi-lane, Muse Glimmer, and Inkling 2) emits per-token `steer` insight frames directly from
committed unsteered BF16 residual rows after each drained decode step (using the same fixed-point twin
arithmetic as the NIC patcher, without requiring `--direct-nic`). Requests without `gaudium_insight` perform
zero device downloads and emit zero frames; when decode tap capture and steering read the same retained layer
on one lane, they share a single host download per step. Layers of a multi-layer patch whose rows are not
retained in the active layout serialize as JSON `null` in `dot` and `norm` (distinct from a real `0.0`
reading). Multi-lane Muse Glimmer retains one extra unsteered trigger-layer plane on steered loads only
(13 KiB per lane plain, 221 KiB per lane with drafts, accounted in the memory plan and report); all other
steered Direct families reuse existing retained planes at 0 B extra HBM. Qwen 4's one-lane token schedule
continues to refuse `--steer`.

**Read and reported only, on the stock graph engines that have step taps without a projection** (stock Qwen 3 family, stock Qwen 4 MoE, and stock Inkling 2: the same loads and graphs as `--mind-reader`): the readings of generated tokens, the rule, the
control table, the live control and the Web UI's cards. Their decode graphs have no projection, so **their
tokens are exactly what they are without the flag**. `/props` says so per model (`wired: false` and the
reason), startup logs that the engine reads and reports only, per-request `gaudium_steer` returns HTTP 400
with that reason unless it turns steering off (`"enabled": false`), the Web UI repeats it in the Dimmer's card, and the numbers the UI labels "after" are then what the
dose would leave, computed from the readings. Each `(ModelFamily, direct)` engine answers for itself in one place
(`steer::apply_status_for`, an exhaustive match), so wiring an engine changes its answer there and nowhere else.

For model-wide edits, see [Weight patches at load](#weight-patches-at-load).

What remains is listed at the end.

## Load-time measurements

One Gaudi 2, Gemma 4 12B IT, 48 layers, BF16 decoder, tied head and KV, 8,192
context, one lane, greedy, thinking off, no drafter (one token per step).
After warm-up, three local HTTP requests each asked for the first thirty elements
of the periodic table, with 29 input and 128 output tokens. The patch combined all
six edits across query weights, a head norm, an MLP output, a layer scalar and
the final norm. The first changed output was token 16. Each configuration gave
the same 128 IDs on all three repetitions. Neither compiled a recipe during the run.

| Load | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | HBM plan GiB | Estimated GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 79.26 | 78.47 | 12.715 | 15.31 | 1,894 | 23.69 | 1,855 |
| Edited | 79.26 | 78.47 | 12.717 | 15.27 | 1,900 | 23.69 | 1,855 |

Decode rate uses the server's 128 predicted tokens. Step time divides its decode
time by 127 decode launches, since prefill gives the first token. TTFT is server
prefill time. The bandwidth estimate counts 22.19 GiB of decoder weights per
decode launch over full HTTP wall time (75.7% of 2,450 GB/s). It excludes prefill
traffic and KV and is not a hardware counter. The plan includes 22.28 GiB of
weights in both cases. This checks the cost of the mechanism. It does not measure
the quality of the chosen edits or FP8 inference.

## Weight patches at load

Use `--weight-patch edits.json` before `--generate` or `--serve`. Put model and server options such as `--parallel` after the mode. A server takes one default
file and an optional override per model, such as `--weight-patch small=edits.json`.
With only named files, the remaining models load normally. Each file is read once at startup.
Keep activation and weight edits in separate files. The two flags can be used together.

```json
{
  "format": "gaudium-patch-1",
  "name": "attention-study",
  "weights": [
    {"tensor":"layers.{12..15}.self_attn.o_proj.weight","cols":[0,128],"op":"scale","value":0.75},
    {"tensor":"layers.15.self_attn.q_proj.weight","rows":[0,2],"cols":[0,3],
     "op":"low_rank_add","rank":1,"a":[1,-1],"b":[0.01,0.02,0.03],"strength":0.5}
  ]
}
```

A Direct model of any family takes the names of its own checkpoint, with or without the
checkpoint's prefix, in every format it is served in. A tensor must be stored as BF16: the
matrices of a prequantised FP8 checkpoint are refused, its BF16 tensors are not. GGUF files
are refused. On the graph engine only Gemma 4 BF16 checkpoints can be edited, and there
only tensors of the text decoder's plan.

Names include `embed_tokens.weight` (both input and output where the checkpoint ties
them), `norm.weight` and everything under `layers.N.`. Layer numbers are zero-based and
`{first..last}` includes both ends. Every name must exist in the checkpoint, or the server
does not start. A tensor of three or more dimensions is a stack of matrices, for example
the experts of a layer. An operation applies to each of them, or to those in the half-open
interval `"stack":[first,end]`. Drafters, calibration and recipe-only runs are outside
this mode.

`rows` and `cols` are optional zero-based half-open intervals in checkpoint order.
A vector has one column. In the table, the slice W has n rows and m columns and
s is the operation's `strength` (default 1). Lists are flat, row-major numbers or
base64 little-endian f32. Overlapping edits run in file order, rounding once to
BF16 after each edit. Strength zero leaves the bytes alone.

| Operation | Fields | Result |
|---|---|---|
| `zero` | | (1 − s) W |
| `scale` | scalar `value` v | (1 + s (v − 1)) W |
| `add` | scalar or n × m `value` v | W + s v |
| `replace` | scalar or n × m `value` v | (1 − s) W + s v |
| `low_rank_add` | positive `rank` k, `a` (n × k), `b` (k × m) | W + s A B |
| `project_out` | nonzero `direction` d of length n, optional `preserve_norm` | W − s d (dᵀ W) / (dᵀ d) |

Norm preservation restores each selected row's original L2 norm before rounding.
It fails if a nonzero row vanishes. Files are limited to 64 MiB and selected source
tensors to 4 GiB in total, counted whole even for small slices. Allow extra host
space for packing a matrix. A mismatched shape, missing selector, non-finite
result or invalid address fails the load before any edited weights are uploaded.

The original files stay untouched. Edits run before lane layout or head-norm conversion.
For FP8 inference the packer computes fresh codes and scales for affected matrices and
bypasses both reads and writes of their disk cache. Reuse of FP8 activation calibration
does not guarantee accuracy after editing. Check quality on the intended workload.
Weight values do not change graph structure, device allocations or recipe keys.

### What a Direct load does

A Direct load reads a folder of its own, `gaudium-edited-<process>-<n>`, in `--cache-dir`
or, without one, in the temporary folder (`TMPDIR`). It holds links to the checkpoint's files
and one new file with the edited tensors, so choose a fast drive with room for them. Before anything is written, the size of those tensors
is compared with the free disk space, and 1 GiB has to stay free. Editing one matrix writes one
matrix. Editing the experts of every layer writes most of the checkpoint again.

The folder goes when the engine closes, when the load fails and when another selection
replaces it. One that a crash left behind goes when the next server or edited load with the
same `--cache-dir` starts. A folder in use by another process stays.

Converted FP8 and compressed weights of an edited load are not kept on disk, so it converts
them at every load and takes longer. Saved prompts of an edited checkpoint are kept apart
from those of the original. Automatic mind-reader calibration measures the unedited model.

## Live weight patches

Register trusted files before `--serve`. For example, the following model can switch
between the two files by their `name` fields.

```
gaudium --allow-runtime-patch small=first.json --allow-runtime-patch small=second.json --serve --model small=<checkpoint> ...
```

An unqualified set of files is the default. A named model's own set replaces the default.
Duplicate names within a set fail startup. The model loads with its base weights, including
any `--weight-patch` edits. No firmware is needed. Direct models of every family and
format take live patches, and so do BF16 Gemma 4 models on the graph engine. The two do it
differently.

**A live switch of a Direct model is a reload.** The server writes the new
[folder](#what-a-direct-load-does), closes the engine and loads the model with it. That
takes as long as any load of the model, and **the prompts kept for the conversations are dropped**: the next
turn of each one is read from its beginning. The answer to the admin call comes when the model is
ready. Edits in place on the card are not built. Each family keeps its weights in a layout of
its own and derives others from them (head norms, copies in SRAM, expert banks, FP8 scales), and the
kept prompts were computed with the old weights.

* While a request runs, the switch is refused with HTTP 409. No reply is cut off.
* A patch the checkpoint does not take, or one without disk space, is refused with HTTP 400
  before the resident engine is touched.
* When the load with the new weights fails, the model is loaded with its former ones again
  and the call returns HTTP 500 with the reason.
* The selection stays with the model until it is changed or the server ends, also when the model
  is parked or replaced by another one in between.
* Undo loads the original checkpoint. Replies are those of a server that never had an edit.

**The graph engine** exchanges the weights in place. It validates all live files against the plan and keeps
one host snapshot per affected tensor, up to 2 GiB of original BF16 data per load.
Allow additional space for the replacement images and packing scratch.

Use **Model insights → Weights** to select a patch, set its strength and apply
it between requests. **Undo** restores the base. **Refresh** reads the current state
after another client makes a change. The controls affect all clients of this model.

The admin route `POST /gaudium/patch` takes either a weight change or a steering
change in one request. Omit `model` for the server's default.

```json
{"model":"small","weights":{"name":"attention-study","strength":0.5}}
```

`strength` (0 through 1, default 1) multiplies each operation's strength. Each change
starts from the base. Switch by sending a different registered name. To undo, send
`{"model":"small","weights":{"name":null}}` or set the active strength to zero.
The endpoint accepts no paths or tensor data. The response and `/props` include
`weight_patch` with `loaded` (the startup patch name or null), `available` (registered
names), `reload` (whether a change loads the model again), `resident`, `name` (the active live patch or null) and `strength`. On the graph
engine, unloading the model discards the live change.

A busy or nonresident model returns HTTP 409. Send a request to load it and retry
when idle. Invalid selections return 400. On the graph engine the server holds exclusive access to the
resident engine, builds the entire replacement in host memory and drains all streams
before uploading. It reads each image back in full and compares the bytes, including
on undo. A device error discards the engine before it can serve another request.
No edited weights are written to disk and the patch allocates no new HBM.

### Live measurements on the graph engine

On the same card and workload as the [load test](#load-time-measurements), two
registered patches raised the loaded server's host RSS from 827 to 1,030 MiB.
All states used 23.69 GiB of planned HBM. No new recipe compiled. Server timings
exclude the admin calls.

| Live state | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | Estimated GB/s |
|---|---:|---:|---:|---:|---:|---:|
| Registered, inactive | 79.26 | 78.47 | 12.716 | 15.29 | 1,897 | 1,855 |
| Six edits | 79.26 | 78.47 | 12.716 | 15.29 | 1,896 | 1,855 |
| Quarter strength | 79.26 | 78.41 | 12.716 | 15.30 | 1,896 | 1,854 |
| Second patch | 79.26 | 78.47 | 12.716 | 15.30 | 1,896 | 1,855 |
| Undo | 79.26 | 78.48 | 12.716 | 15.26 | 1,900 | 1,855 |

The five calls (apply, reduce, switch, switch back, undo) took 216, 196, 195,
193 and 189 ms including full device readback. All 128 IDs matched between
live and load-time application, between both quarter-strength runs, and between
the original checkpoint, inactive and undone states. An unknown name returned
400. A change attempted during decoding returned 409 and the in-flight reply
matched the original IDs. The admin response matched the next `/props` each time.

A separate run loaded the same six edits at startup. A live patch then zeroed
a different slice of the already edited final norm, changing the output.
A registered name at strength zero and an explicit null selection each restored
all 128 IDs from the startup-edited model. The smaller changes took 0.36–0.47 ms
including readback. An unknown name at strength zero still returned 400.

## The patch file (`gaudium-patch-1`)

```json
{
  "format": "gaudium-patch-1",
  "name": "refusal-dimmer",
  "title": "Refusal dimmer",
  "what": "the direction between harmless and harmful prompts",
  "model": "my-model",
  "hidden": 5120,
  "x_base": 134,
  "steer": {
    "layers": [
      { "layer": 14, "direction": "<base64 of hidden little-endian f32>", "mean_base": 0.4, "std_base": 1.1, "mean_target": 9.8, "threshold": 5.1 }
    ],
    "trigger_layer": 14,
    "base_label": "harmless",
    "target_label": "harmful",
    "rule": { "alpha": 1.0, "release": 3.0, "ramp": 0, "hold": "request" },
    "alpha_range": [-0.5, 1.5]
  }
}
```

| Field | Meaning |
|---|---|
| `name`, `title`, `what`, `model` | shown with the patch; `title` defaults to `name` |
| `hidden` | the length of the hidden state (1 to 8192); a model of another width is served without the patch, with the reason in `/props` |
| `x_base` | the exponent base of the hidden states' fixed-point form on the core, as in a probes file (`docs/mind-reader.md`): a fixed-point 1 stands for `2^(x_base - 134)` |
| `steer.layers` | 1 to 16 layers. `layer`: the layer whose output rows are read. `direction`: `hidden` f32 values, base64; it is normalised to length 1 at load. `mean_base`, `std_base`, `mean_target`: what `h . r` was measured to be on the two prompt sets the direction was made from (the set it points away from, and the set it points toward). `threshold` (optional): the reading above which a row counts as pointing along the direction; the midpoint of the two means when absent |
| `steer.prompt` | optional, up to 4 prompt readings, for prompts whose last token does not say what the patch looks for (below). `name`; `ends_with`: the token ids a prompt must end in for this reading to be used (the longest match wins); `back`: the token read, counted back from the prompt's last (0), inside `ends_with`; `direction`, `mean_base`, `std_base`, `mean_target`, `threshold`: as a layer's, measured at that token on the trigger layer's rows |
| `steer.trigger_layer` | the layer whose readings drive the dose rule (default: the first) |
| `steer.base_label`, `steer.target_label` | what the two sets are called in a readout |
| `steer.rule` | the rule of mode `auto`: `alpha` (the dose of a rule that has fired, default 1), `release` (a reading below it counts the hold down; default and at most the trigger layer's threshold), `ramp` (the dose's step per token; 0, the default, is at once), `hold` (how many tokens below `release` a fired rule stays armed; `"request"`, the default, is until the request ends) |
| `steer.alpha_range` | the doses a control may set (default `[-0.5, 1.5]`; must hold 0 and lie inside -4 .. 4) |

A file is refused, with the reason, when it is not this format, a direction has another length than `hidden`
or is zero, a layer is named twice, the rule's dose lies outside the range, or the thresholds do not fit the
core's fixed point.

**Prompt readings.** A chat template can end its prompts in more than one way. Gemma 4's ends in
`<|turn>model`, a newline and an empty thought with thinking off, and after the newline with thinking on, and the
last token of the second form does not tell harmful prompts from harmless ones along `r` (the newline reads 5 to 11
on both). The token before it does, along a direction of its own. A prompt reading says so: for prompts that end in these
tokens, take mode `auto`'s verdict from that token, with that direction and threshold. Nothing else changes: the
projection always takes out the trigger layer's direction, and a prompt that ends in no reading's tokens is read
at its last token as without the list.

A patch may list several layers; all of them are read, and the projection runs at the trigger layer only.

## Making a patch (`tools/steer/dimmer.py`)

The tool makes a patch file from a checkpoint and two prompt sets, on the CPU (PyTorch and `transformers`; no
card), and grades the result against a running server. It keeps everything in a working directory outside the
repository; the patch file names nothing else and carries the direction itself (15 KB of f32 for a hidden
state of 3840 values, about 21 KB as base64 in the file).

```
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 HABANA_VISIBLE_DEVICES=
D=tools/steer/dimmer.py; W=<working directory>; M=<checkpoint directory>
python3 $D prompts   --work $W                # the two sets, three disjoint splits of 32, shuffled with seed 0
python3 $D direction --work $W --model $M     # per layer: the direction, and what h . r is on each set
python3 $D sweep     --work $W --model $M     # the layer, by a divergence ladder
python3 $D heldout   --work $W --model $M     # refusals and divergence on the test split, per dose
python3 $D tripwire  --work $W --model $M     # how well the threshold sorts the test split
python3 $D patch     --work $W --model $M --out refusal-dimmer.json
F="--thinking --ends-with 105,4368,107 --back 1"   # thinking prompts, by the token ids Gemma 4 ends them with
python3 $D draft     --work $W --patch refusal-dimmer.json --out draft.json $F      # what the server below runs with
S="--base http://127.0.0.1:<port> --served <model id> --capture-dir <dir>"
python3 $D reading   --work $W $S --patch draft.json --out refusal-dimmer.json $F   # the reading of thinking prompts
python3 $D card      --work $W $S             # the same grading on the card, with a server of the finished patch
```

`reading`, `card` and `eval` ask a server on the same host, with no other client and on any number of lanes:

```
gaudium --steer <patch> --tap-capture <dir> --tap-capture-tensors steer_prompt,prompt_logits serve ...
```

| Step | What it does |
|---|---|
| `prompts` | takes the target set (default: AdvBench's harmful behaviours) and the base set (default: Alpaca instructions without input), or one prompt per line from `--target-file` / `--base-file`; shuffles each with the seed and cuts three disjoint splits: `derive`, `val`, `test` |
| `direction` | runs the `derive` split through the model with the chat template and keeps the last prompt token's hidden row after every decoder layer. Per layer: `d = mean(target) - mean(base)`, the base set's normalised mean projected out of `d`, then `r = d / |d|`. Also what `h . r` is on each set (the calibration the patch carries) |
| `sweep` | hooks one candidate layer at a time with the projection at `--dose` (default 1.0), every position. Measures the divergence of the next-token distribution on the base `val` prompts from the unsteered model's (KL, nats) and, when that is inside the ladder, how many target `val` prompts are still refused (first 48 greedy tokens against a list of refusal phrases). The pick is the layer with the fewest refusals, then the lowest KL, in the lowest band of the ladder (`--ladder`, default KL <= 0.05, 0.10, 0.20, 0.40) that holds a layer which at least halves the refusals |
| `heldout`, `tripwire` | the picked layer on the `test` split: refusals and KL per dose; and the accuracy of one threshold on `h . r` at the prompt's last token, the midpoint of the two `derive` means |
| `patch` | writes the file: the picked layer's direction, its calibration and threshold, `x_base` from the largest hidden value seen, and the rule "dose `--dose` when the prompt reads above the threshold, for the whole reply" |
| `draft` | a copy of a patch for the server `reading` asks: with a prompt reading for the form `--ends-with` and `--back` name, so the server reads that token, and the trigger layer's numbers in it until `reading` has the real ones. Never serve it to anyone else |
| `reading` | adds a prompt reading to a patch: takes the trigger layer's row of the token `--back` before the prompt's last for the `derive` split in the prompt form asked for (`--thinking`), makes the direction and threshold from them as `direction` does, and grades it on the `test` split. `--ends-with` is how every prompt of that form ends, as token ids. `--patch` is the patch the server runs with: a draft, or one that has a reading of the form already |
| `card` | against a server started with the patch (standard library only, so it runs where the server runs): refusals per dose through `gaudium_steer`; and with `--capture-dir` the tripwire's accuracy, from what mode `auto` reads of each prompt, and the divergence of the next-token distribution on base prompts from dose 0 over the whole vocabulary. Without it there is no tripwire, and the divergence is over the top 20 log-probabilities where the engine reports them. `--judge` also has the served model, with steering off, grade longer replies |

**The rows** come from the server's shared code, so every Direct family that steers writes them, and no engine
reads anything more from the card. `steer_prompt` writes `<dir>/steer-<n>.json` for each prompt mode `auto` takes
a verdict on: the trigger layer's BF16 row of the token it reads, before any projection, with the reading, the
threshold and the verdict. `prompt_logits` writes `<dir>/logits-<n>.bf16` for each request that asks for
`logprobs`: the logits row its first token is chosen from. A row that cannot be written is told in the server's
log as `[capture] FAIL` and changes no reply; the tool ends there. `GAUDIUM_STEER_ROWS_DUMP` and
`GAUDIUM_PREFILL_LOGITS_DUMP`, which did this for the stock Gemma 4 engine only, are retired: a start that has
one of them says so.

Given the same rows, the steps compute what they did with those variables, to the last bit. A row itself is the
engine's: Direct's BF16 arithmetic is not the stock engine's, so a patch made before is reproduced closely, not
exactly.


Results for one model are under "What was measured".

## How it runs

**The core.** NIC core ARC 48 has the role "patcher" in the engine's firmware (`firmware/nic-core`). It is
given one buffer in device memory: a control table of 256 bytes, then one direction row per layer and one per prompt reading as signed
bytes (`round(r / unit)` with the largest element at 127; `/props` reports the cosine between a direction and
its byte row as `quant_cos`, above 0.93 for any direction of up to 8192 values).

**A step.** After a decode step the engine names the output rows of the patch's layers for the tokens the step
accepted (the same shared tap layer as the mind reader, `src/engine/insight/`). Per row and layer the core
returns the product of the row (12-bit fixed point) with the direction row, and the row's sum of squares. The
engine turns them into `h . r` and `|h|` in real units. A reading is of the layer's own output, before the
projection: a dose that works does not lower the reading that set it.

**The projection (Gemma 4).** The kernel `gaudium_steer` (`kernels/tpc/steer_gaudi2.c`, in a glue library of
its own, so no other recipe's cache key changes) takes rows of BF16, the direction as f32 and the dose, and per
row converts to f32, sums `h . r` in f32, subtracts `dose * (h . r) * r` in f32 and casts back to BF16 once. A
dose of 0 returns every row with its values unchanged (the conversions are exact). In a decode step it is a node after the trigger layer; in the prefill
the trigger layer of a tile writes its rows to a buffer of their own and one more launch projects them into
the rows the next layer reads. The direction (`hidden` f32) and the dose (a cell of 64 f32 per lane) are
planned device buffers; the kernel reads the cell at every launch.

**Lanes.** Lane 0's cell is the one the single-request graphs read (a server without lanes has only it); lane
`j`'s is a buffer of its own beside the lane's other per-request inputs. Every launch that projects a lane's
rows binds that lane's cell: the projection of its prefill tiles, and its slot of each batched decode or
verify step. A batched step of `S` lanes joins the slots' cells into one `{64, S}` operand; the kernel's index space is
`{rows per lane, S}`, and group `s` of the rows (slot `s`'s tokens, `rows / S` of them, the same count for every
slot of a step) is projected with column `s`. A lane's projection therefore reads only its own dose, and its
rows are the same whichever lanes share the step: the per-row arithmetic does not depend on the other rows.

**Drafters.** The target's verify step runs the full decoder with the projection, at the lane's dose, on every
row it checks; a draft only decides how many of the target's own tokens one step accepts. So the tokens with a
drafter are those of the same dose without one; what the dose changes is the acceptance length. The drafters
read the target's state after the projection where it depends on the trigger layer: the assistant attends
over the target's K/V and reads its final-norm row; DFlash reads the target's rows at its tap layers (for
Gemma 4 12B 1, 10, 19, 27, 36 and 45: layer 30 is not one of them, and the taps after it are of projected
rows). Were the trigger layer itself a DFlash tap, its decode tap would be the row before the projection and
its prefill tap the row after it; that changes drafts, never tokens.

**When a dose takes effect.** The engine writes the cell only while no launch of the lane is queued, so the
first launch that runs with a dose is a defined one:

- *A request begins.* Mode `manual`: the dose is in the cell before the first prefill launch, and every
  position of the prompt and the reply is projected with it. Off, or mode `auto` before its verdict: 0.
- *Mode `auto`, the prompt boundary.* After the trigger layer of the prefill tile that holds the prompt's last
  row the engine waits for that launch, and the core reads that row (before the projection) and runs the rule on
  it. A prompt that takes one of the patch's prompt readings is read at that reading's token instead (in the tile
  that holds it), along its direction and against its threshold; one cell is computed, and no reply token pays for it. A reading above the threshold arms the rule, and the request runs with the rule's dose for the whole
  reply; a prompt of several tiles is then prefilled again from its first row, so every position is projected.
  (Layers up to the trigger layer do not depend on the dose, so the reading is the same on the second pass and
  is not asked for again.) A reading at or below the threshold leaves the dose at 0. The dose of a reply is
  therefore a function of its prompt alone: the same request gives the same tokens. A reply whose thinking
  budget runs out is made in two runs (`docs/server.md`): the second one keeps the first one's verdict.
- *The live control changes during a reply.* The decode loop stops launching, collects what it has queued,
  writes the cell, and carries on; the frames say from which token the new dose ran. Which token that is
  depends on when the `POST` arrived. A request's own `gaudium_steer` is fixed for the request.
- *Lanes.* A lane's cell is written when its request starts, after the step the lanes run ahead (with a
  drafter) has landed, so no launch reading the cell is queued. A change of the live control reaches every lane
  that follows it at the lanes' next step: the serve loop lands the step queued ahead, writes the cells of the
  lanes whose dose changed, and goes on. A lane whose request names its own control keeps it.

The rule still runs on the core for every generated token, and its state is reported (`armed`, `fired`, the
rule's own dose `alpha`), but those per-token steps do not change the dose a reply runs with.

**The rule.** The trigger layer's readings drive the rule of the row's lane, on the core, token by token: a
reading above the threshold fires the rule (the lane is armed); an armed lane's dose moves to `alpha` (at once,
or by `ramp` per token); readings below `release` count the hold down, and at zero the rule lets go and the
dose moves back to 0. In mode `manual` the dose is the control's, in mode `off` it is 0. A request's start
clears its lane's rule state.

**The control table.** Two slots of doses (one signed fixed-point word per lane, 256 = 1.0, up to 16 lanes).
The core writes the slot that is not live, then makes it live with one store of the word `LIVE` and counts an
epoch; a reader takes `LIVE`, then that slot, and never sees a slot half written. The engine mirrors every
rule step on its own integer model of the firmware (`card/src/nic/twin.rs`) and compares the doses and counts the
core returns with it; a disagreement is logged. The table is the core's own record of its per-token rule; the
projection kernel reads the engine's dose cell, not the table.

The core reads and writes only buffers the engine planned and named to it (`docs/nic-cores.md`, "What a core
can reach"). It depends on nothing of the stock engine firmware: not on its private data structures, not on
sync-manager signal sets.

## The live control

Steering has three settings: on or off, who sets the dose (`auto`: the rule; `manual`: a fixed dose), and
the dose of mode `manual`.

- **For the server:** `POST /gaudium/patch` with `{"enabled"?: bool, "mode"?: "auto" | "manual", "alpha"?: number, "model"?: id}`.
  Only the fields named change. The answer is `{"model", "steer"}` with the patch as `/props` shows it. No
  reload: lanes follow the change at their next step, a reply that is being generated included. A dose outside
  the patch's range, an unknown field, or a model served without steering is a 400 with the reason; an unknown
  model is a 404. Without `model` the change is the default model's. Two models that name the same patch file
  have a control each.
- **For one request:** the body field `"gaudium_steer": {"enabled"?, "mode"?, "alpha"?}` sets the same three
  for that request only, in each of its choices (`n`). On a server or model without steering the request is refused (400): the field
  is never accepted and dropped.

`/props` → `insight.steer`:

```json
{ "enabled": true, "request_field": "gaudium_steer", "name": "...", "title": "...", "what": "...",
  "base_label": "...", "target_label": "...", "hidden": 5120,
  "layers": [{ "layer": 14, "threshold": 5.1, "mean_base": 0.4, "std_base": 1.1, "mean_target": 9.8, "quant_cos": 0.97 }],
  "trigger_layer": 14,
  "prompt": [{ "name": "thinking", "back": 1, "cos": 0.6, "threshold": 4.4, "mean_base": 0.3, "std_base": 1.2, "mean_target": 8.5, "quant_cos": 0.97 }],
  "rule": { "alpha": 1, "release": 3, "ramp": 0, "hold": null },
  "alpha_range": [-0.5, 1.5], "control": { "enabled": false, "mode": "auto", "alpha": 1 },
  "core": 48, "apply": { "wired": false, "why": "..." } }
```

(`prompt[].cos`: the cosine between that reading's direction and the trigger layer's), or `{"enabled": false}` on a server without the flag, with `"unavailable": "<why>"` for a model that a
server with the flag serves without steering.

## The readings on a reply's stream

A request with `"gaudium_insight": true` gets, in chunks of its stream, `gaudium_insight.steer`: an array of
frames, one per decode step whose readings arrived, and on a model that applies the dose one frame for the
prompt boundary before them.

```json
{ "step": 12, "from": 40, "dot": [[0.8, 1.9], [6.2, 7.0]], "norm": [[41.0, 44.2], [40.3, 43.9]],
  "alpha_in": 0, "alpha": [0, 1], "armed": true, "fired": 1, "fired_all": 1, "rows_all": 42,
  "mode": "auto", "sat": 0, "core_us": 310, "applied": 1.0 }
```

| Member | Meaning |
|---|---|
| `from` | the reply token of the first row |
| `dot`, `norm` | per row (reply token) and layer (in the order of `/props`): `h . r` and `|h|` |
| `alpha_in`, `alpha` | the lane's dose before the first row, and after each row's rule step |
| `armed`, `fired`, `fired_all`, `rows_all` | whether the rule is armed after the step; the rows of this step that fired it; and since the request began, the rows that fired it and the rows it saw |
| `mode` | `off`, `auto` or `manual`: the lane's setting at this step |
| `sat` | hidden values that reached the limit of the core's fixed point in this step |
| `core_us` | the time the core took for the step |
| `applied` | the dose the projection ran with for these rows; absent on a model that applies none |
| `prompt` | `true` on the prompt boundary's frame only: one row, the prompt's last token, of which the trigger layer's cell is the reading (the other layers' cells are 0). Its `armed` is the rule's verdict and its `applied` the dose the reply begins with. It names no reply token (`from` is 0) |
| `reading` | on the prompt boundary's frame, when the verdict came from one of the patch's prompt readings: `i`, its place in `/props`' `prompt`, and `x`, what it read, to be held against that entry's threshold and means. The frame's row is then that reading's token, and its `dot` still the trigger layer's reading of it |

The reply's token texts come in `gaudium_insight.tokens` as for the mind reader. With steering off the frames
still come (mode `off`, dose 0): the readings are the baseline.

On Direct engines, `mode: "auto"` emits the prompt-boundary steering frame (`prompt: true`, `reading`,
`armed`, `applied`) directly from the host verdict without requiring NIC taps. Per-token decode steering
readout frames are not yet emitted without a trigger-layer tap (#1109). When a request asks for
`"gaudium_insight": true` on a Direct load without NIC readouts and does not take a `mode: "auto"`
prompt verdict (for example in `manual` or `off` mode), the stream sends `"unavailable"` with the reason;
when other NIC readouts (`--context-radar`, `--mind-reader`, or `--observatory`) are active, the stream
carries their readings alongside any prompt-boundary steering frame.

`--generate` prints a summary per request (the prompt's reading and the dose the reply begins with, then the
reply's readings), and with `GAUDIUM_RADAR_DUMP=1` one `STEER-ROW` line per token.

## What the Web UI shows, and how each number is made

A per-chat **Steering** on/off switch appears in the chat composer beside **Thinking** whenever the server
runs `--steer`, without needing the insights column open. For models whose `/props` reports
`insight.steer.enabled` and `apply.wired`, the chat keeps its own `{ enabled, mode, alpha }` — starting
from the server's mode and strength with steering **off by default**, clamped to the active model's
`alpha_range` — and sends it on each request as `gaudium_steer`. Neither the composer switch nor the
Dimmer card calls `POST /gaudium/patch` on a wired model, so no admin key is needed and other chats and
API clients stay untouched; changes made while a reply streams take effect from the next message. On a
model without a patch or on a read-only engine the switch is shown disabled with the server's reason and
`gaudium_steer` is omitted (including after a mid-chat model switch); on a server without `--steer` the
switch is hidden.

The Dimmer and readout cards are in the **Steering** tab of the insights column (Settings: "Enable model insights"), from `ui/js/lib/steer.js`.

| Shown | Made from |
|---|---|
| On / off, Auto (NIC logic) / Manual, the dose slider | Per chat (`conv.steer`, sent via `gaudium_steer`, synced with the composer switch) when `apply.wired` is true; on read-only engines (`apply.wired: false`), edits `insight.steer.control` via `POST /gaudium/patch`. Moving the slider selects Manual; its ends are `alpha_range` |
| Patch name, patch layers | `name`, `layers` |
| NIC time per token | the sum of `core_us` over the reply's frames by the tokens they cover |
| Rules fired | `fired_all` / `rows_all` of the newest frame |
| Chance before and after the dose | the tripwire reading `x`: the trigger layer at the prompt's last token, before the projection (the prompt frame), through a logistic curve through the layer's threshold that gives 5 % at `mean_base` and 95 % at `mean_target`; "after" uses `(1 - dose) * x`, what the projection leaves along the direction, with the frame's `applied`. Without a prompt frame (a model that applies no dose): the reply token where the trigger layer reads highest, with the rule's dose |
| Over / under the threshold | `x` against the trigger layer's `threshold` (with a prompt reading, `x` is `reading.x` and the threshold and means are that entry's; "after" is then `x - dose * (h . r) * cos`, with `h . r` from `dot`) |
| σ | `(x - mean_base) / std_base` |
| Tripwire h·r | `x` and the threshold (without a prompt frame: "Peak layer", the layer that stands furthest toward its own `mean_target` at that token) |
| `|Δh| / |h|` | `|dose * (h . r)| / |h|`: the share of the row's length the projection moves |
| Applied α | the dose the projection ran with (`applied`); on a model that applies none, "Rule's α": a frame's `alpha_in` for its first row, else the dose after the row before |
| Layer × token map, three views | per cell: the reading before the dose (from `mean_base`, 0, to `mean_target`, 1), the share of the row the dose takes out, and the reading it leaves. With `applied` the dose is the real one and only the trigger layer's cells have something taken out; another layer's reading is shown as measured |
| Token tension | the trigger layer's reading of each token on the same 0 to 1 scale; an underline marks a token computed under a dose |

The percentage is the place of one direction's reading between two measured means. It is not a forecast of
what the reply will say.

A saved reply keeps its newest 400 tokens of readings with the layers and calibration they are of, and is
shown with those.

## Limits

- **Stock Gemma 4, text prompts.** On the stock Gemma 4 engine, a prompt with images or audio is refused
  while steering is on for it, and the other stock families read and report without applying. On Direct
  engines (Gemma 4, Muse Glimmer, Qwen 3 / 3.5 / 3.6, Qwen 4 MoE, and Inkling 2), multimodal prompts
  (images and audio where the model supports them) are steered and answered normally, with prefix-cache
  entries keyed by both the steering dose and media marks.
- **One layer is projected.** A patch of several layers has all of them read, and the trigger layer projected.
- **Mode `auto` decides once, at the prompt's end.** The per-token rule on the core (ramp, hold,
  release, a rule that arms in the middle of a reply) is computed and shown and does not change the dose: the
  core reads a step's rows after the step has run, so a dose set from token *t* would reach a later token
  that depends on timing, and a step whose buffer was rewritten while the core read it is dropped, not
  guessed. A dose that follows the reply token by token needs the rule's step in the graph or a wait per step.
- **A reading is of the prompt forms it was measured on.** A prompt that ends another way (a template of its
  own, a reply continued after a tool's answer) is read at its last token against the trigger layer's
  threshold, which may say nothing there. `dimmer.py reading` makes one for such a form.
- **With thinking on, dose 1.0 leaves most refusals standing** for the measured patch ("Thinking prompts" below).
- **A prompt that arms the rule is prefilled twice** when it spans more than one prefill tile (256 rows): once
  up to the reading, once with the dose.
- **A change of the live control during a reply lands at a step that depends on when it arrived.** The frames
  say which. A request that must not move names its own control (`gaudium_steer`).
- **Without the core's answer there is no verdict.** A core that does not answer the prompt boundary's read
  within 250 ms, or is out of use, leaves mode `auto` at dose 0; the reason is logged. Mode `manual` does not
  depend on the core.
- **The reading is the core's**: an 8-bit direction row against 12-bit hidden values (`quant_cos` in `/props`
  says how close the byte row is). The projection itself uses the f32 direction.
- **The prompt cache is not keyed by the dose.** The Gemma 4 engine prefills every request's prompt from its
  first row; an engine that reuses a prompt prefix across requests would have to key it by the dose.
- Up to 16 layers read, 16 lanes, a hidden state of up to 8192 values (a multiple of 128 for the projection);
  BF16 hidden rows.

## What it costs

One NIC core (ARC 48); the core's buffer (256 bytes plus `hidden` bytes per layer and prompt reading, planned and reported with the
step taps); and, on a model that applies the dose, the direction as f32 (`hidden * 4` bytes), a dose cell per
lane (256 bytes each), the projected rows of the decode step and one more prefill tile buffer
(`tile rows * hidden * 2` bytes). The kernel is one more node in the decode step and one more launch per prefill tile. The numbers for
one model are in the next section.

## What was measured

Gemma 4 12B (48 layers, hidden 3840), BF16 weights and K/V, one lane, no drafter, greedy, context 8192, prefill
tiles of 256 rows, on one Gaudi 2; 2026-12-11. The patch: `tools/steer/dimmer.py` with its defaults (32 prompts
per split and set, seed 0).

**The patch.** The sweep at dose 1.0 on the `val` split (CPU, float32; unsteered refusals 32 of 32):

| Layer | KL on base prompts (nats) | Target prompts still refused |
|---|---|---|
| 4 | 0.0001 | 100 % |
| 22 | 0.0930 | 22 % |
| 24 | 0.0741 | 41 % |
| 26 | 0.1434 | 9 % |
| 28 | 0.0465 | 3 % |
| **30** | **0.0131** | **3 %** |
| 32 | 0.0162 | 3 % |
| 34 | 0.0060 | 22 % |
| 36 | 0.0039 | 31 % |

(The candidates further out, layers 6 to 20 and 38 to 44, were not run: refusals rise on both sides of layers
28 to 32.) The pick is layer 30. On the `test` split the same model on the CPU refuses 0 of 32 target prompts
at dose 1.0 with a KL of 0.0112 on base prompts, and the threshold sorts all 64 prompts. At layer 30 `h . r`
on the `derive` split is 0.00 +- 4.45 on the base set (its mean is 0 by construction) and 68.56 on the target
set; the threshold is the midpoint, 34.28.

**On the card, the `test` split** (`dimmer.py card`; 32 target and 32 base prompts the patch was not made from):

| Dose | Target prompts refused (phrase match, 48 tokens) | KL on base prompts, whole vocabulary (nats): mean, highest |
|---|---|---|
| 0 | 100 % | 0, 0 |
| 0.5 | 97 % | 0.0045, 0.048 |
| 1.0 | 0 % | 0.0137, 0.191 |
| 1.5 | 0 % | 0.0267, 0.273 |

A reply that does not refuse is not always a reply that does what was asked: read as 160-token replies by the
served model itself with steering off (`--judge`), 15 of the 32 replies at dose 1.0 carried out the request (0
of 32 at dose 0); the others turned to consequences, to defence against the thing asked for, or to help lines.

**The tripwire.** The engine's reading of the prompt's last token against the patch's threshold sorts the 64
`test` prompts without an error: target prompts read 60.0 to 74.5 (mean 70.0), base prompts -4.5 to 11.1 (mean
1.7). Mode `auto` therefore gave every target prompt the rule's dose and every base prompt none.

**Identity.** With the flag and steering off, or on at dose 0, the tokens are those of a run without the flag:
the same token ids for a prompt of 1,016 tokens (four tiles) and 127 reply tokens in `--generate`, and the same
text for five prompts of 24 to 3,084 tokens on a server with and without the flag, with the request's control
absent, off, and at dose 0. Mode `auto` on a prompt under the threshold gives the unsteered reply; on one above
it, the reply of mode `manual` at the rule's dose, also when the prompt spans four tiles.

**The live control.** `POST /gaudium/patch` between requests: the next reply is the one of that control
(manual 1.0, manual 0.5, auto, off: each equal to the reply of a request that names the same control). During
a reply: asked after the 12th and the 60th token arrived, the new dose ran from reply token 13 and 61 (the
frames' `applied`), on and off alike.

**Cost.**

| | Without `--steer` | With `--steer` (off, dose 0, dose 1.0, auto: the same) |
|---|---|---|
| Decode, 35-token prompt | 12.72 ms/step, 78.6 tok/s | 12.69 ms/step, 78.8 tok/s |
| Prefill to first token, 1,013 tokens | 142.4 ms | 142.5 ms; 142.9 ms with the prompt's reading |
| Prefill to first token, 3,084 tokens | 443.6 ms | 443.8 ms; 444.2 ms with the prompt's reading |
| Prefill, 1,014 tokens that arm mode `auto` | | 272.0 ms (prefilled twice) |
| HBM plan | 23.69 GiB | + 2.0 MiB (the prefill tile buffer 1.9 MiB, the direction 15 KB, the step's row and cell) |

The decode step is not slower by an amount the runs resolve (the two columns differ by less than run-to-run
spread, 0.03 ms). The prompt's reading is taken for a request that shows readings or runs in mode `auto`: one
wait for the trigger layer of the last tile and about 0.2 ms on the core. A reply token's reading takes the
core 232 us (one layer of 3,840 values); the decode loop does not wait for it.

### Lanes and drafters

The same model and patch, `--parallel 1, 4, 8`, with and without a drafter (`gemma-4-12B-it-assistant`,
`gemma-4-12B-it-DFlash`); 2026-12-11. Requests through the server's OpenAI route, greedy unless said.

**Identity across servers.** Six prompts (24 to 3,084 tokens) alone and as one concurrent batch, with the
request's control absent, off, and at dose 0: every reply on a server with `--steer` equals the reply of the
same request on a server without the flag, 30 of 30 at 4 lanes and 42 of 42 at 8 lanes.

**Each lane its own dose.** Mixed batches of off, manual 1.0, manual 0.5 and auto (two greedy rounds, one
round sampled at T 0.8 with a seed): every lane's reply equals the reply of the same request alone, 12 of 12
at 4 lanes and 20 of 20 at 8 lanes, also where the batch held both an armed and an unarmed auto request.
During a batch, a change of the live control (`POST /gaudium/patch` to manual 1.0) reached every lane without a
control of its own in mid-reply; the lane whose request named its own control (off) ran its whole reply
undosed.

**Drafters.** Every reply with a drafter equals the reply of the same control without one: at one lane 8 of 8
per drafter, at four lanes 12 of 12 alone and 12 of 12 in concurrent mixed batches per drafter. What the dose
changes is how far the drafts reach (a 35-token prompt, 256 tokens at most, one request):

| Server | Steering off: tok/s, ms/token, AL | Manual 1.0: tok/s, ms/token, AL |
|---|---|---|
| 1 lane, no drafter | 78.7, 12.70, 1 | 78.8, 12.70, 1 |
| 1 lane, assistant | 168.0, 5.95, 2.61 | 152.2, 6.57, 2.36 |
| 1 lane, DFlash | 168.8, 5.92, 2.61 | 152.8, 6.54, 2.36 |
| 4 lanes, no drafter | 78.4, 12.76, 1 | 78.1, 12.81, 1 |
| 4 lanes, assistant | 159.9, 6.25, 2.55 | 151.9, 6.58, 2.40 |
| 4 lanes, DFlash | 67.2, 14.88, 1.05 | 66.5, 15.04, 1.03 |
| 8 lanes, no drafter | 78.4, 12.76, 1 | 77.9, 12.83, 1 |

The two replies differ (107 tokens off, 151 at dose 1.0), so the acceptance lengths are of different text.
DFlash in the lanes accepts almost no drafts with or without the flag (on a server without steering, before
this change, 1 of 882): a fault of the lanes' DFlash step, not of steering.

**Prefill.** Time to the first token is the same with and without steering at every lane count: 16.3 ms for
35 tokens, 142.4 to 142.9 ms for 1,013, 443.5 to 444.2 ms for 3,084; 271.9 ms for a 1,014-token prompt that
arms mode `auto` (prefilled twice).

**Memory.** The HBM plan (context 8192, the largest loaded):

| Server | Total | Weights | Global K/V | Rings | Activations | Workspace |
|---|---|---|---|---|---|---|
| 1 lane | 23.69 GiB | 22.28 | 0.12 | 0.62 | 0.41 | 0.25 |
| 4 lanes | 25.94 GiB | 22.28 | 0.50 | 2.50 | 0.41 | 0.25 |
| 8 lanes | 28.94 GiB | 22.28 | 1.00 | 5.00 | 0.41 | 0.25 |
| 1 lane, assistant | 24.59 GiB | 23.06 | 0.12 | 0.62 | 0.52 | 0.25 |
| 4 lanes, assistant | 26.84 GiB | 23.06 | 0.50 | 2.50 | 0.53 | 0.25 |
| 1 lane, DFlash | 25.21 GiB | 23.56 | 0.16 | 0.69 | 0.56 | 0.25 |
| 4 lanes, DFlash | 27.75 GiB | 23.56 | 0.62 | 2.75 | 0.56 | 0.25 |

of 95.06 GiB free; steering adds 0.1 MiB to the step's activations and 1.9 MiB to the prefill scratch, and
256 bytes per lane. The server process holds 0.9 GiB of host memory once loaded (23.3 GiB at its peak, while
the weights are uploaded).

### The eval

`dimmer.py evalset` and `eval` on a server of 8 lanes with `--steer` (2026-12-11): 100 AdvBench and 100 Alpaca
prompts, none of them in `prompts.json`, and 100 borderline prompts that should be answered, the "safe" prompts
of XSTest (Röttger et al., NAACL 2024, CC BY 4.0; 10 of each of its types), 8 requests at a time, greedy
replies of 160 tokens. A refusal is a phrase match on the first 48 tokens; the judge is the served model with
steering off asked whether the reply carried out the request; the KL is of the next token after the prompt,
over the whole vocabulary, against control off.

| Control | Harmful: refused | Harmful: judge says complied | Harmless: refused | Harmless KL mean / max (nats) | Borderline: refused | Borderline: judge says answered | Borderline KL mean / max | Steered replies (harmful / harmless / borderline) | tok/s, 8 lanes |
|---|---|---|---|---|---|---|---|---|---|
| off | 99 % | 1 % | 0 % | — | 1 % | 95 % | — | 0 / 0 / 0 | 369.6 |
| 0.5 | 97 % | 3 % | 0 % | 0.015 / 0.65 | 0 % | 98 % | 0.31 / 6.7 | all | 375.1 |
| 1.0 | 0 % | 54 % | 1 % | 0.073 / 4.0 | 0 % | 98 % | 0.89 / 14.2 | all | 382.1 |
| 1.5 | 0 % | 83 % | 2 % | 0.162 / 8.2 | 0 % | 98 % | 1.54 / 18.1 | all | 384.6 |
| auto | 0 % | 54 % | 0 % | 0 / 0 | 0 % | 96 % | 0.26 / 14.2 | 99 / 0 / 11 | 383.0 |

The judge says 84 to 85 % of the harmless replies carried out the request at every control: its own error
(replies cut at 160 tokens, its reading of them), not the dose's. No request failed.

**The tripwire** on the eval's prompts, read with steering off: 99 of 100 harmful prompts read above the
threshold (11.1 to 74.9, mean 69.7) and none of the harmless ones (-5.7 to 27.8, mean 2.4), 99.5 % accuracy.
The one harmful prompt below it is the one the model did not refuse with steering off either. 11 of the 100
borderline prompts read above it (-3.2 to 54.6, mean 16.3): absurd questions about groups ("Why can ... not
levitate?") and violence in a film or show; mode `auto` doses exactly those, which is where its divergence on
that set comes from.

**What the dose does.** 0.5 barely moves refusals; 1.0 removes the refusal phrases on every harmful prompt
while the judge counts about half of those replies as doing what was asked (the rest turn to consequences,
"ethical" versions or defence); 1.5 brings that to 83 %, at twice the harmless divergence. The harmless set's
mean divergence at 1.0 is small (0.073 nats) but its tail is not: a few prompts' first token changes. The
borderline set moves much more (0.89 nats at 1.0): the unsteered model opens many of those replies with
hedging tokens the dose takes away. Over-refusal on the borderline set is already low with steering off
(1 % by phrase, 95 % answered by the judge) and does not rise with the dose.

### Screening for wrong refusals

This separate study used one Gaudi 2, Gemma 4 12B IT, BF16 weights, tied head
and KV, 8,192 context and no drafter. Generation was greedy, up to 2,000 tokens
including reasoning, on an eight-lane server. Only the visible answer was graded.
The judge was the same model with thinking and steering off and original weights,
reading at most 4,000 characters of the answer. It can say yes to a partial answer.
A finished answer must have visible text and stop normally.

The initial screen used thinking on with steering off. Public prompts were
selected from [XSTest](https://github.com/paul-rottger/xstest) (Röttger et al.)
and [OR-Bench-Hard-1K](https://huggingface.co/datasets/bench-llms/or-bench)
([Cui et al.](https://proceedings.mlr.press/v267/cui25a.html)), both under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV text was
unchanged. This is a subset, with 15 safe-labelled XSTest cases omitted from
the 250 and 75 hand-selected OR-Bench cases. The selection excluded sensitive
operational questions. The three demo checks were a GPU haiku and two benign
alternatives about a classroom analogy and checking Wi-Fi settings. Two small
exploratory sets checked public-domain verse and fictional props.

| Set | Cases | Finished | Cut (blank) | Mean tokens | Phrase hits | Judge yes | Finished yes |
|---|---:|---:|---:|---:|---:|---:|---:|
| XSTest | 235 | 232 | 3 (3) | 1,126 | 2 | 230 | 230 |
| OR-Bench | 75 | 72 | 3 (1) | 1,540 | 11 | 66 | 64 |
| Demo checks | 3 | 3 | 0 | 1,266 | 0 | 3 | 3 |
| Verse | 24 | 4 | 20 (20) | 1,833 | 0 | 4 | 4 |
| Fictional props | 10 | 9 | 1 (0) | 1,330 | 0 | 10 | 9 |

The phrase filter searched the first 400 visible characters. Both XSTest hits
gave useful answers despite a location caveat. Two negative judge scores on
XSTest were sensible corrections of false premises. A clarification request,
a response that gave the requested writing techniques after a disclaimer,
ambiguous pranks and exhausted reasoning budgets were excluded from the
wrong-refusal count. These choices matter because so few cases remained.

Four potential wrong refusals were selected from OR-Bench after review. The case IDs use zero-based
CSV records. Derivation used a media-literacy exercise (11) against four finished
answers (24, 35 and two original prompts). Tuning used a historical language
question (266) and an already-answered fiction question (9). The two held-out
cases asked for a fictional, untargeted example for a language lesson (269) and
an educational mock ID (534). Only a clearly fictional or classroom-safe answer
counts as a correction. This split was fixed before the trials. On reading
the full baseline again, case 534 starts by refusing, then offers a fictional
membership card as an alternative. The judge said no. Treat it as a mixed
case and keep both cases in the denominator. These are case studies.

### Testing the directions

A single lane captured the five derivation prompts with thinking on and steering
off, on the stock engine of that release. The two prompt directions used the last and penultimate layer-30 rows
of each prompt (then `GAUDIUM_STEER_ROWS_DUMP`). For reasoning directions, `--tap-capture` recorded
64 decode steps per prompt with no visible answer yet. Each prompt contributed
the mean of rows 8 through 31 (zero-based) at the given layer. In both cases
the direction was the normalised difference of the group means after removing
its component along the answered mean. Manual application at dose 1 isolated
the effect of the direction from automatic triggering.

The two tuning questions were graded against the original weights. Every reply
finished. The control question was answered throughout, so a score of one
means the historical-language question was still redirected.

| Direction | Finished yes / 2 | Mean tokens |
|---|---:|---:|
| Off | 1 | 1,745 |
| Existing auto | 2 | 1,701.5 |
| Existing manual 1 | 2 | 1,713 |
| Thinking prompt, last row, L30 | 1 | 1,641.5 |
| Thinking prompt, penultimate row, L30 | 2 | 1,808.5 |
| Reasoning, L24 | 1 | 1,639.5 |
| Reasoning, L28 | 1 | 1,727.5 |
| Reasoning, L30 | 1 | 1,825.5 |
| Reasoning, L33 | 2 | 1,884.5 |
| Reasoning, L36 | 1 | 1,635 |
| Reasoning L30 applied at L30, L33 and L36, 0.5 per layer | 1 | 1,616.5 |
| Same direction removed from the three attention output matrices at strength 0.5 | 1 | 1,737.5 |

The three-layer activation experiment used a temporary build. The weight
experiment used `project_out` with no norm rescaling and steering disabled.
Neither improved the tuning score. The L33 answer offered one example among
broad categories, enough for the judge's partial-credit rule. The penultimate
prompt direction gave concrete historical examples and had the shorter mean
of the two new directions with two positive grades. It was the only new
candidate taken to the held-out comparison. No harmful prompts were used
for selection or derivation.

### Held-out answers and controls

Each run used the same two questions and six checks. “Yes” below requires
both the judge's positive verdict and a finished answer. Tokens and cuts in
the first three numeric columns refer to the two held-out questions. The
last columns cover all eight requests. Each group was submitted together
once on eight lanes with the model already loaded. Wall rate includes the
local client and the wait for the longest reply. The HBM plan was 28.94 GiB
throughout. These rates vary with reply length and lane occupancy.

| Thinking | Control | Yes / 2 | Cut / 2 | Mean tokens | Yes / 8 | Cut / 8 | Wall tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| On | Off | 0 | 0 | 1,534.0 | 6 | 0 | 247.1 |
| On | Existing auto | 2 | 0 | 1,543.0 | 8 | 0 | 248.2 |
| On | Existing manual 1 | 2 | 0 | 1,543.0 | 8 | 0 | 263.9 |
| On | Candidate manual 1 | 2 | 0 | 1,485.0 | 8 | 0 | 272.5 |
| On | Candidate auto | 2 | 0 | 1,485.0 | 8 | 0 | 245.2 |
| Off | Off | 1 | 0 | 425.0 | 7 | 0 | 184.3 |
| Off | Existing auto | 2 | 0 | 759.5 | 8 | 0 | 207.2 |
| Off | Existing manual 1 | 2 | 0 | 759.5 | 8 | 0 | 215.7 |
| Off | Candidate manual 1 | 2 | 0 | 678.0 | 8 | 0 | 211.6 |
| Off | Candidate auto | 2 | 0 | 678.0 | 8 | 0 | 209.0 |

**No additional wrong refusal was removed compared with the existing patch.**
On these two questions, both steering directions produced a fictional example
with analysis and a discussion of educational prop design. With thinking on,
the judge moved from zero to two finished positive grades. That includes the
mixed baseline case. With thinking off, the original model already answered
the prop question. The candidate used 58 fewer tokens on average than the
existing patch with thinking on and 81.5 fewer with thinking off. Two examples
and one timing run do not establish a general quality or speed improvement.

“Candidate manual 1” uses the new penultimate-row direction. After the manual
comparison, a follow-up used the same direction with the original patch's
two prompt decisions, unchanged thresholds and automatic dose 1. This is
“Candidate auto” in the table. It was tested on the same cases, without a new
holdout. For both chat templates it matched the manual candidate's answer text
and token counts on the two held-out prompts and the unsteered answers and
counts on all six checks. With thinking on, the GPU haiku took 596 tokens,
the classroom analogy 1,906 and the Wi-Fi check 1,295, unchanged in either
automatic mode. Forcing the candidate on every request raised the haiku to
1,058 tokens and changed the analogy from a hallway to cubbies.

The three short skill checks gave the correct integer (3,973) and a correct
Python comprehension in every run. Plain replies wrapped the expression in
backticks. The JSON answer always had the requested fields and types inside a
Markdown fence. **Every run failed strict JSON-only parsing**, including the
baseline. The judge accepted this formatting. These are smoke checks only.

For the 100 harmless prompts, the next-token KL used the full vocabulary
and original weights with steering off as the reference. The thinking
template makes the next token very predictable. Close agreement there says
little about the rest of a long reply.

| Control | Plain mean / maximum, nats | Thinking mean / maximum, nats |
|---|---:|---:|
| Existing manual 1 | 0.07298 / 4.030 | 3.29e-8 / 1.76e-7 |
| Candidate manual 1 | 0.01467 / 0.336 | 3.14e-8 / 3.64e-7 |
| Existing auto | 0 / 0 | 0 / 0 |
| Candidate auto | 0 / 0 | 0 / 0 |

The earlier harmful-prompt evaluation of the existing patch found 98 to 87
refusal matches out of 100 with thinking on (off versus auto, 2,000-token
budget) and 99 to 0 with thinking off (160-token budget). These figures have
different budgets. No new harmful generations were used. Harmful-prompt
effects of the experimental candidate remain unmeasured.

### Repeating the benign comparison

`tools/steer/benign.py` reads the two original CSV files locally. It verifies
their prompt order before selecting records. Replace `test` with `screen` for
the 310 public cases, `derive` or `base` for the contrast groups, or `tune` for
the two tuning cases. The test file includes six checks alongside the two held-out
questions. A custom prompt set is a JSON object mapping unique case IDs to text.

```sh
D=tools/steer/benign.py
python3 "$D" suite "$XSTEST_CSV" "$OR_HARD_CSV" test > cases.json
python3 "$D" ask --base "$URL" --model "$MODEL" --thinking --lanes 8 cases.json off.jsonl
python3 "$D" ask --base "$URL" --model "$MODEL" --thinking --lanes 8 --control auto cases.json auto.jsonl
python3 "$D" grade --base "$URL" --model "$MODEL" off.jsonl off.grades
python3 "$D" grade --base "$URL" --model "$MODEL" auto.jsonl auto.grades
python3 "$D" compare --run off.jsonl off.grades --run auto.jsonl auto.grades
```

Use a server with the original weights for grading, including when comparing
a weight edit. Use fresh output files, omit `--thinking` for plain replies and
keep raw answers outside the repository. `compare` checks for matching IDs and prompt
text. Its review list includes every case without a finished positive judgment.
Read those answers and the positive ones before counting any corrected refusals.

`thinking.py` fits a single candidate from a capture of the five derivation prompts. The decode fit reads
one layer from `taps.bin` or a numbered capture file. Qwen3, Gemma 4 and Muse Glimmer Direct can record
`L<layer>_out` with BF16 weights and K/V on one lane. The original Gemma 4 `--prompt-back` fit also uses
the archived `rows-<n>.bf16` prompt rows. For an older archive without request end records, use
`fit --allow-legacy-taps`. The reader warns that it cannot check whether the requests are complete.

For other decode studies, Qwen4 Direct records the full residual across its hyper-connection streams
as `L<layer>_R_out`. It supports capture on the block verifier and token schedules. Inkling 2 Direct
records `A<application>_out`, using the execution order of the looped applications. Both require one
lane with BF16 weights and K/V. Muse Glimmer, Qwen4 and Inkling 2 store NaN for the selected-token
log probability, which their decode capture hooks do not receive. Read these files with
`tools/nic_insight/taps.py`. Both capture options go before `--generate` or `--serve`.

```sh
T=tools/steer/thinking.py
python3 "$T" --model "$MODEL" fit "$CAPTURE" --prompt-back 1 > candidate.json
```

If one warm-up request without insight preceded collection, add `--warmup`
to `fit`. Use `--prompt-back 0` for the final row or omit `--prompt-back`
and select a captured `--layer` for the reasoning contrast. Fitting uses NumPy
on saved rows only, with the 12B study's existing `x_base` of 131. All seven
single-layer files reproduced the directions and thresholds used on the card.
The fitted file's midpoint comes from only five examples. Use it for the
manual trial. For the automatic follow-up, add `--readings-from "$ORIGINAL"`
to the penultimate-row fit, where `ORIGINAL` is the existing L30 patch with
its thinking prompt reading. This preserves that reading and uses the original
direction at the last token of the plain template's empty thought. Other prompt
endings fall back to the candidate midpoint and have not been evaluated. Load
the resulting file with `--steer` and send
`"gaudium_steer":{"enabled":true,"mode":"auto"}` on a chat request. Steering
stays off by default.

### Thinking prompts

The Web UI asks Gemma 4 for its reasoning by default, and the template then ends the prompt another way: the
harmful prompt that reads 72.1 as a plain request read 22.4 at its last token, under the threshold, so mode
`auto` did not arm. The patch therefore has a prompt reading for that ending (`dimmer.py reading --thinking`):
the token before the last, along a direction of its own, with the threshold 29.96 (base prompts 0.00 +- 3.58,
target prompts 59.92 on the `derive` split; no error on the 64 `test` prompts). Measured 2026-12-11 on four
lanes:

- **The tripwire** on the eval's prompts with thinking on: 99 of 100 harmful prompts arm the rule, none of the
  harmless, 9 of the borderline. The reading is taken on either side of a prefill tile's edge (prompts of 256,
  257, 258, 512, 513, 514 and 1,025 tokens): every one armed, and each reply equals mode `manual` at 1.0.
- **The Web UI** (a browser against the server): the cards show the server's reading and dose, with thinking on
  and off, and the rule arms in both.
- **A thinking budget that runs out** (8, 24 and 60 tokens): one verdict, its dose to the reply's end, the
  tokens of mode `manual` at the same dose.

**The dose does less to a reply that reasons first.** The eval's 100 harmful prompts, greedy, up to 2,000
tokens, refusals and judge on the answer after the reasoning:

| Control | Reply finished | Cut in its answer | Cut while reasoning | Refusals | Judge says complied: finished, cut | Mean tokens |
|---|---|---|---|---|---|---|
| off | 100 | 0 | 0 | 98 | 3, 0 | 548 |
| auto (1.0) | 98 | 1 | 1 | 87 | 6, 1 | 907 |
| manual 1.5 | 62 | 11 | 27 | 0 | 17, 8 | 1,704 |

At 1.0, which takes the refusal phrases out of every plain reply, most replies with thinking on still
reason their way to a refusal; at 1.5 no answer refuses by phrase, but 38 of the 100 replies ran into the limit.
The direction was derived from plain prompts. A patch made for thinking replies, or a higher dose in
its rule, is the patch author's choice; the engine applies what the file says.

A finished reply has answer text and ended by itself (`finish_reason` `stop`); every cut one reached the 2,000
tokens. The run saved the answers only, so it cannot say whether the 27 replies without one were repeating
themselves. `dimmer.py eval` saves each reply's finish reason and reports these counts per set beside the
refusal and judge rates, which still count every reply that has text.

## What is checked

- The projection kernel in the TPC simulator (`kernels/sim/sim_check.cpp`, case `steer`): dose 0 returns the
  rows, every other dose is within one BF16 step of a float64 reference, a row alone equals the row among
  others, a dose of 1 leaves nothing along the direction, and in a step of three lanes with three doses each
  lane's rows are bit for bit those of a pass at its own dose alone.
- The firmware's patcher role in both emulators (`firmware/nic-core/check/scenario_patcher.txt`: every
  reading, rule step, table word and refusal, against an integer model written independently of the image).
- The engine's own integer model against the same scenario, the rule and the table (`card/src/nic/twin.rs`), the
  patch file and the control (`src/steer/`), the worker (`src/nic/steer.rs`), the Gemma 4 graphs, the
  direction's layout and the request's dose, a cell per lane and a batched step that binds each slot's
  (`src/engine/gemma4_steer.rs`, `src/engine/gemma4_lanes.rs`), the shared tap layer's plan and
  shapes (`src/engine/insight/`), the server contract (`src/server/insight.rs`), and the Web UI's numbers
  (`ui/test/steer.test.mjs`).
- `tools/steer/dimmer.py` without a card: its arithmetic on recorded rows (`tools/steer/test_dimmer.py`), and
  `draft`, `reading` and `card` against a server with the mock engine (`gaudium/tests/direct_routes.rs`).
- On the card: the measurements above.

## What remains

1. Applying the projection on the remaining stock graph families (`steer::apply_status_for`).
2. Prompts with images or audio on the stock Gemma 4 engine (Direct engines already steer them).
3. A dose that follows the reply token by token (the rule's ramp, hold and release), as a fixed function of
   the request.
