# Mind reader (`--mind-reader`)

Per-token readouts of the model's hidden state. While a reply is generated, one of the card's idle NIC cores
(`docs/nic-cores.md`) multiplies the hidden state of every generated token, taken after one layer, with a few
trained weight rows ("linear probes"), and the Web UI shows the results token by token beside the reply:
is this code, is it reasoning, which language, was the model unsure of what came next.

Opt-in and off by default. Without the flag nothing changes: no extra buffer, the same tokens, the same speed.

For Qwen4 Direct-SCAL, follow the [NIC profile and active readout
example](g2cfirm.md#nic-discovery-and-readouts-on-direct-scal). It uses
the Reports token schedule and adds synchronous work. For Wave, use
the process flags below.

```
gaudium --no-comm-layer --nic-firmware eng_gaudium_nic.bin --mind-reader probes.json --serve ...
gaudium --no-comm-layer --nic-firmware eng_gaudium_nic.bin --mind-reader probes.json --generate ...   # prints a summary per request
```

| Option | Meaning |
|---|---|
| `--mind-reader <probes file>` | turn the mind reader on with this file's probes for every model it was made for (needs `--nic-firmware`); taken before the mode |
| `--mind-reader <model id>=<probes file>` | give the model `<model id>` probes of its own (repeatable, once per id); a model with no file of its own takes the plain file, and with neither it has the mind reader off and `/props` says why |
| `--mind-reader` or `--mind-reader auto` | no file: every Direct-SCAL model makes its own probes at its first load and keeps them beside the model ("Automatic probes" below) |
| `--mind-reader <model id>=auto` | the same for one model (repeatable; other models may name files) |

Probes belong to one checkpoint: a file's rows are as long as one model's hidden state, read after one of its
layers. In a server of several models the plain file therefore serves the models it was made for, and the
server decides which those are from each checkpoint before it plans the model's memory:

- the file does not fit (another row length, or a layer the model does not have), or it records that it was
  calibrated for another checkpoint or precision: a one-lane Direct-SCAL model makes its own probes at its first
  load, as with `auto`, and the start log says which model and why. A Wave model runs without the mind reader;
- a file made by hand records no checkpoint and is taken wherever it fits;
- a file named for one model (`<model id>=<file>`) is never replaced. If it does not fit, the mind reader is
  off for that model.

For example
`--mind-reader qwen-27b=probes-27b.json --mind-reader qwen-35b=probes-35b.json`. Every file named is read at
start, so a file that cannot be read fails the start, not the first request.

## What a probe is, and what it is not

A probe is one row of signed bytes as long as the hidden state, a scale and an offset. Its value for a token
is the row times the token's hidden state, scaled, plus the offset; above zero reads as "yes". It is a
**trained guess** about the model's state: a straight line that separated the two classes on the examples it
was trained on. It is not a view into what the model "thinks", it can be right for a reason other than the
one its name suggests, and it says nothing outside the kind of text it was trained on. So every probe carries
what it was measured to be worth on prompts held out of the training, and the panel shows that beside it. A
probe that does not beat the trivial guess (always the commoner class) on the held-out prompts is not written
to the file; the trainer's report lists it as dropped.

## The probes of the 27B

Trained with `tools/nic_insight/train_probes.py` on 49,809 token states of 344 replies (172 prompts: 48 asking
for code in eight languages, 100 asking for prose in five languages, 24 mixed; each answered with and without
reasoning), captured on the card at layers 23, 35, 47 and 59. 29 of the 172 prompts are held out, each with
both of its replies: the split is by prompt, never by token or by reply. The labels need no human; each is
read off the model's own output or off the prompt:

| Probe | Label |
|---|---|
| Uncertain | the token that follows had a top-1 probability below 0.9 (from the engine's own log-probabilities) |
| Code | the token is inside a code fence (of the answer or of the reasoning) |
| Reasoning | the token is inside the model's reasoning block |
| English, German, French, Spanish, Chinese | the token is prose in that language: the language the prompt asked the reply to be in, and for every other stretch of prose (the reasoning, the text around code) what its function words say; a stretch they do not settle has no label, and code is no language |

Every probe is trained on every kind of token a reply has (prose, code, reasoning).

Held-out results at layer 59, the layer the file uses (the best mean AUC of the four), with the weights
rounded to bytes and the inputs in the core's fixed point, so these are the numbers of the arithmetic the card
runs:

| Probe | Held-out tokens | Accuracy | Trivial baseline | AUC |
|---|---|---|---|---|
| Uncertain | 8,398 | 81.4 % | 57.9 % | 0.894 |
| Code | 8,334 | 99.7 % | 91.4 % | 1.000 |
| Reasoning | 8,334 | 99.2 % | 62.6 % | 0.999 |
| English | 8,176 | 99.8 % | 58.8 % | 1.000 |
| German | 8,176 | 99.8 % | 91.3 % | 1.000 |
| French | 8,176 | 99.8 % | 87.0 % | 0.997 |
| Spanish | 8,176 | 99.7 % | 84.7 % | 1.000 |
| Chinese | 8,176 | 100.0 % | 86.9 % | 1.000 |

Mean held-out AUC per layer: 23: 0.962, 35: 0.971, 47: 0.983, 59: 0.986.

What did not work:

- **"Uncertain" as first defined**, a top-1 probability below one half. Such tokens are a tenth of the
  held-out tokens, and the probe was right 89.2 % of the time against 89.1 % for always saying no (AUC 0.857):
  it ranks tokens well and decides no better than the trivial guess. That probe was dropped. With the
  threshold at 0.9 the classes are 42 % to 58 % and the probe is 23 points above the baseline. It remains the
  weakest of the eight: almost one token in five is called wrongly.
- **Probes trained on one kind of token only.** The first set labelled a language only on the prose of
  replies to prompts that ask for one, and code only outside the reasoning. Held out they scored 97 % to
  99.9 %, and on the card the five language probes all said yes on most tokens of a Python reply, and the
  code probe on most of a reasoning block: tokens of a kind a probe had no label for. A held-out score says
  nothing about tokens that are in neither part. The labels above are the fix; what the probes say on text
  unlike the prompt set (other languages, a completion without the chat format) is still not measured, and
  there the first set was also wrong.

The repository holds no probes file: it is made from captures of the model it is for.

## Making a probes file

1. Write the prompts: `tools/nic_insight/make_prompts.py <dir>`.
2. Capture hidden states on the card, once without and once with reasoning (no firmware needed):
   `gaudium --tap-capture <dir> --tap-capture-tensors L23_out,L35_out,L47_out,L59_out --generate --chat --spec dspine ...`
   with every prompt. The capture file (`GDMTAPS1`) holds, per committed decode token, the layers' rows and
   the unmasked selected-token log-probability `ln p(tok_out)` (computed after model soft-cap and model
   suppression, before any request-level bias, penalties, or grammar: whole-row temperature-1 softmax for
   unmasked greedy `temperature <= 0`, and tempered `1 / T` support-truncated softmax for unmasked sampled
   `temperature > 0` — the same unmasked definition NemoChonk Synapse captures use). Rows where no
   probability was recorded (such as NemoChonk Direct today) or where a request mask (penalties,
   `logit_bias`, or grammar) was active store `NaN`, so masked rows are never mixed with unmasked rows
   without a mark and `train_probes.py` skips them (`tools/draft_distill/data.py` keeps the `float32`
   column, including `NaN`, verbatim). By contrast, HTTP/CLI API `logprobs` always reports the post-mask distribution the sampler drew from: it agrees bit-for-bit (`logprob as f32`) with `GDMTAPS1`
   for unmasked greedy and unmasked seeded requests, while masked requests keep their post-mask API values
   and write `NaN` to the capture. The capture slows decode (on Gemma 4 Direct it downloads committed logits
   rows to host and runs a vocabulary-wide log-probability pass, which is logged once at startup); the
   tokens are those of a run without it.
3. Train on the CPU (numpy only, a few minutes):
   `train_probes.py --model <model dir> --prompts <prompt dir> --out probes.json --report report.md --uncertain-below 0.9 <capture dir> ...`

A probe is a logistic regression (mini-batch Adam) on the integers the core computes with: the hidden state
in 12-bit fixed point (one unit is 2^-6, saturating at 32; 0.07 % of the inputs of layer 59 saturate). The
weight decay is chosen on a validation part of the training prompts; the held-out prompts are scored once,
after the weights were rounded to bytes.

## Automatic probes (`--mind-reader auto`)

A Direct-SCAL model needs no probes file. With `--mind-reader` alone, `--mind-reader auto` or
`--mind-reader <model id>=auto`, the server makes the model's probes itself the first time it loads the model
and keeps them in `<model dir>-gaudium-pc/probes.json`, beside the model's other derived files. No tap, layer
or prompt is named per model: the steps below use only what the engine's tap interface says about the model
(`docs/observatory.md`, "The tap interface").

1. **Is there a file for this checkpoint and precision?** The file carries a fingerprint of the checkpoint
   (its `config.json`, its tokenizer, and for every weight file the name, the size and sampled byte ranges
   of its contents), the weight precision, the KV precision and the activation-scale table an FP8 load
   reads, wherever it is found (the setting, `GAUDIUM_FP8_ACT` or the default place beside the model). A file with the same fingerprint is used as it is. A file
   with another one (another checkpoint, BF16 probes beside an FP8 load) is never used: the probes are made
   again, and the old ones are first scored on the new rows (step 4). The old file is not lost: it is
   renamed to `probes.<first 12 digits of its fingerprint>.json` and found again by a load it was made
   for, so one model directory served at two precisions calibrates each once. (A file made by hand that
   was put at the cache path is kept as `probes.previous.json`.)
2. **Capture.** The model is loaded once with the rows of one layer kept: the hidden state after the layer
   at 23/25 of the depth, rounded (`calibration_unit`: unit 59 of 64, 37 of 40, 48 of 52), which is where
   the hand-made probes of the 27B were best. It answers the built-in prompt set through the engine's
   ordinary request path, greedy, 96 new tokens each, in the model's own chat form: 20 rounds of 8 prompts
   (one per language for English, German, French, Spanish and Chinese, one asking for code, two
   explanations with and without code), half of each round with the reasoning on. The shared tap hook
   writes the committed rows of every step to a private file; no NIC core is used and the engine has no
   calibration code of its own.

   "Reasoning off" is the least reasoning the chat form can be asked for, found by rendering the
   template as for any request: the reasoning flag where the template reads it or has an off level,
   otherwise the lowest effort level it accepts. Muse Glimmer 1.5 has no flag and no off level, so
   its off half is asked at `reasoning_effort` "low" and its on half at the template's default.
   A reasoning mark that the prompt begins and the reply finishes (a turn header that the model
   completes) is read across the two.
3. **Labels and training.** As for the hand-made file: the labels are read off the model's own replies
   (code fences, the reasoning marks of its output form, the language a prompt asked for, the top-1
   probability of the next token for "uncertain"), and each probe is a logistic regression on the integers
   the core computes with. The trainer is in the engine (`nic/probe_train.rs`); it runs on the host CPU, one
   thread per probe, in seconds. Every fifth round is held out and another fifth chooses the weight decay;
   the split is by prompt. A probe that does not beat the trivial guess on the held-out prompts is not
   written, and the file says so. The fixed-point shift of the inputs is chosen so that at most 0.1 % of
   them saturate.
4. **Do the old probes still fit?** If a file of another fingerprint and the same layer and width was
   there, its probes are scored on the new held-out rows and the scores are written into the new file
   (`calibration.previous`) and to the log. This is the measured answer to whether probes of one precision
   carry over to another.
5. **Serve.** The capture load is closed, the file is written (mode 0600, by rename), and the model is
   loaded with it as with any probes file.

**When it runs, and when not.** Only at a model's load in `gaudium --serve`, before the load is reported
ready, and only when the flag asks for it and no file of this fingerprint exists. It never runs inside a
request that is already being answered: the request that causes a lazy load waits for the load, as it does
for any load. `gaudium --generate --mind-reader auto` reads a file the server made and makes none: a
one-shot run has no chat layer to pose the prompts in, and a benchmark run must not start with five minutes
of other work. Without a file it runs with the mind reader off and says why.

**Bounds.** At most 160 prompts and 300 s of answering (it ends early at the budget and trains on the whole
rounds it has; under 40 prompts is a failed calibration), one extra load of the model before and one after.
Device memory: the capture load reserves the workspace of a full probe set (16 probes of the model's
width), so it never needs more than the load that follows; nothing is allocated during decode. Progress is
in the log and in the live record of the process that owns the card (`calibrating probes: prompt i of n`).

**When it fails** (an engine that describes no hidden rows, too few prompts answered, no probe that beats
its baseline, a capture load that did not close cleanly) the rule is that of any feature a model cannot
take: a server of several models serves this one with the mind reader off and `/props` says why; a server
of this one model fails its load with the reason, and a request is answered with that error. It is not
tried again in that process. An engine that gives no token probabilities is calibrated without the
"uncertain" probe.

**Limits.** One layer, chosen by rule, not searched. The prompt set is fixed and small (about a third of
the hand-made set's tokens), so the held-out numbers have wider error bars. What the probes say on text
unlike the prompt set is not measured, as for any probes file. With several lanes (`--parallel`) Gemma 4,
Inkling 2, Muse Glimmer 1.5, Qwen3.8, Qwen3-8B and Qwen4 read the tokens of every lane, with the same
probes: they are calibrated on one lane.

Measured on the card: held-out AUC of the fixed-point arithmetic the core runs. Each automatic row is
one calibration at a server load (160 prompts, about 15,100 rows, a fifth held out by prompt). "On the
same rows" scores an older file on the held-out rows of the calibration above it.

| Model, precision, layer | Answering + training | Uncertain | Code | Reasoning | English | German | French | Spanish | Chinese |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B BF16, 59, hand-made file on its own held-out set | off the card | 0.894 | 1.000 | 0.999 | 1.000 | 1.000 | 0.997 | 1.000 | 1.000 |
| Qwen3.8-27B BF16, 59, automatic | 175 s + 7.2 s | 0.922 | 1.000 | 0.999 | 0.995 | 1.000 | 0.992 | 1.000 | 1.000 |
| the hand-made file on the same rows | | 0.913 | 0.996 | 0.991 | 0.976 | 1.000 | 0.990 | 1.000 | 1.000 |
| Qwen3.8-27B FP8, 59, automatic | 119 s + 7.3 s | 0.916 | 0.999 | 0.996 | 0.996 | 0.998 | 0.992 | 1.000 | 1.000 |
| the automatic BF16 file on the same rows | | 0.919 | 1.000 | 0.994 | 0.996 | 0.998 | 0.992 | 1.000 | 1.000 |
| Qwen4-35B-A3B BF16, 37, automatic | 130 s + 10.4 s | 0.870 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Qwen4-35B-A3B FP8, 37, automatic (its lookup table on a busy disk) | 230 s + 11.7 s | 0.847 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Muse Glimmer 1.5 30B BF16, 48, automatic | 287 s + 8.1 s | not made | dropped (0.971) | 0.999 | 0.986 | 0.999 | 0.999 | 0.991 | 1.000 |
| Muse Glimmer 1.5 30B FP8 dense weights, 48, automatic | 204 s + 8.8 s | not made | dropped (0.947) | 1.000 | 0.977 | 0.999 | 0.998 | 0.981 | 1.000 |
| the automatic BF16 file on the same rows | | | | 1.000 | 0.981 | 0.999 | 0.998 | 0.979 | 1.000 |
| Inkling 2 Mini FP8 experts, application 44, automatic | 162 s + 4.1 s | 0.919 | 0.995 | 0.991 | 0.967 | 0.998 | 1.000 | 1.000 | 1.000 |

- **Automatic against hand-made (27B, BF16).** The automatic probes match the hand-made ones on every
  label within 0.008 AUC except "uncertain", where they are better on these rows (0.922 against 0.913).
  By accuracy at the trained threshold the hand-made file is weaker on the calibration's prompts for
  "reasoning" (85.1 % against 98.8 %) and English (85.9 % against 97.1 %): its thresholds were set on
  another prompt set. The numbers of the two files' own held-out sets are not comparable row for row:
  the sets differ.
- **Do BF16 probes carry over to FP8?** On the 27B, yes: the BF16 file scores within 0.003 AUC of probes
  calibrated on the FP8 rows themselves, on every label. The engine still makes the FP8 file, because
  the fingerprint differs and two minutes at one load are cheaper than a rule about which precisions
  are alike.
- **Muse Glimmer 1.5** keeps six of the eight probes. "Uncertain" is not made: its Direct engine
  reports no token probabilities to label rows with. "Code" is trained and dropped: with the least
  reasoning the chat form allows, a 96-token reply is still mostly reasoning, so under 1 % of the
  held-out rows are code and the probe does not beat "never code" by accuracy (99.3 % against 99.1 %),
  whatever its AUC. The BF16 file scores within 0.004 AUC of the FP8 file on the FP8 rows.
- The replies of a load that calibrated first and of one that read the file are the same text as with
  the mind reader off (greedy, 160 tokens; DSpine, DFlash2 and K=0).

## How it works

- **No compiled graph changes.** A layer's output rows (`L<l>_out`) are a tensor every decode step already
  writes into its own buffer. The engine gives that tensor three more buffers and has the steps write the
  four in turn, so a step's rows stay readable while the next steps run. Recipes and their cache entries are
  those of an engine without the flag, except on Qwen4-MoE (below) and in the batched lane steps of Inkling 2
  and Gemma 4, which keep their tapped tensors in buffers of their own (Inkling 2's is a recipe of its own;
  `docs/context-radar.md`, "How it works"). On Inkling 2 the probes read the output rows of an application
  of the looped trunk (`A<a>_out`; the probes file's `layer` is the application's number).
- **Qwen4-MoE.** Its row is a layer's whole hyper-connection residual (`L<l>_R_out`: four streams of the
  hidden size, 8,192 BF16 values on the 35B-A3B, which is the firmware's limit), not one stream or the
  streams' mean: a linear probe over the four streams can weigh them as it likes, so it separates at least as
  well as either. That tensor is a compiler intermediate in the decode graphs; a load with the mind reader
  makes it persistent (`docs/context-radar.md`, "Qwen4-MoE"). Probes for it are trained from a
  `--tap-capture` of the layer's output as for any model, by the model's own name
  (`--tap-capture-tensors L31_R_out`); `tools/nic_insight/train_probes.py` reads the name from the capture.
- **The probes' rows** are written once at load to a small device buffer (one byte per weight; 40 KiB for
  eight probes of the 27B) that is in the memory plan.
- **Per step.** After a step is collected and its tokens are handed over, the engine sends the core the rows
  of the tokens it handed over (a step's accepted rows past the request's token limit, after its end-of-text
  token or where the circuit breaker stopped it give no readout, and so do the rows of one step past the
  firmware's 32, which only a step that accepts more than 32 tokens has: the panel shows "no value yet" for
  those tokens); the core turns each hidden state into fixed point and multiplies it with every probe's row. The engine never waits: the
  report is a channel send, and a step's values are dropped and counted when the launch that writes its
  buffer again had been made before the core finished reading (`docs/context-radar.md`, "Scores").
- **Where it runs.** As the context radar (`docs/context-radar.md`, "Where it runs" and "Lanes"): every
  engine whose step taps are described (the Qwen3, Qwen4-MoE, Gemma 4 and Inkling 2 engines;
  no family is pending today): every decode loop of one stream, drafters, trees and prompt lookup included, and the lanes' batched
  steps (`--parallel` above 1), where each lane's request gets the values of its own rows. A model that
  cannot take it (a pending engine, probes made for another shape, no probes file for it) is handled as for
  the radar: on a server of several models it loads with the mind reader off and `/props` says why
  (`"mind_reader": {"enabled": false, "unavailable": "<why>"}`), while a process that serves that model alone
  refuses the load with the message. A probes file that cannot be read fails the start. The readouts cover
  the generated tokens, not the prompt. Inkling 2 has the automatic probes alone:
  `tools/nic_insight/train_probes.py` reads captures of layer outputs (`L<l>_out`) only.

## On the wire

Nothing changes for a client that does not ask, also on a server with the mind reader on.

- `/props` carries, inside `"insight"`, `"mind_reader": {"enabled": true, "layer": 59, "probes": [{"name":
  "code", "title": "Code", "applies_to": "token", "what": "...", "held_out": {"rows": 5685, "accuracy": 0.9975,
  "baseline": 0.7307, "auc": 1.0}}, ...]}`.
- A streamed chat request with `"gaudium_insight": true` gets, beside `timings`:

  ```json
  "gaudium_insight": {"job": 41,
                      "probes": [{"step": 12, "from": 96, "v": [[-3.1, 4.2, ...], ...], "core_us": 2890}],
                      "tokens": {"from": 96, "t": ["def", " merge", ...]}}
  ```

  `v`: one row per reply token from `from` on, one value per probe in the order of `/props`; `tokens`: the
  texts of the reply's tokens, so that the panel can show values token by token. Every token has one text:
  a character whose bytes are spread over several tokens is the text of the token that ends it, and the
  tokens before it have an empty one. A probe with `applies_to` `"next"` (Uncertain) is about the token after
  the one it was computed on, and the panel shows it there. A reply that was resumed (a thinking budget)
  numbers its tokens through; the values a step computed for tokens the budget cut off are not sent, and the
  closing marker the server puts in has none.

The Web UI asks when `/props` offers the readouts (Settings: "Enable model insights"). The panel lists the probes
with the share of the reply each says yes to and its held-out accuracy against the baseline; choosing a probe
colours the reply's tokens by its value. A saved reply keeps the definitions of the probes its values are
of, and is shown with those: a server started later with another probes file does not rename its columns.

## What it costs

One NIC core (ARC 46). Measured on the card (`gaudium --nic-selftest`): 80 us per token and probe, so 0.64 ms
per token with eight probes and 10 ms for a step that accepts 16 tokens, inside a decode step of 18 ms or
more. More cores are not needed. The file may hold up to 16 probes.

Tokens and speed with the mind reader and the context radar both on (27B, FP8 weights, greedy, 4096 context,
two prompts; decode tok/s, prefill tok/s; `--no-comm-layer` in every run):

| Run | Decode 1 | Decode 2 | Prefill | Tokens |
|---|---|---|---|---|
| DSpine, `main` | 387.69 | 151.32 | 1586.7 / 1245.7 | reference |
| DSpine, `main` again | 387.71 | 151.33 | 1586.6 / 1246.0 | identical |
| DSpine, both features | 387.56 | 151.31 | 1587.7 / 1244.6 | identical |
| DSpine, both features again | 387.64 | 151.31 | 1588.5 / 1242.9 | identical |
| DSpine, both features, `--compare-k0` | | | | identical to the engine's K=0, 200 tokens x 2 |
| no drafter, `main` | 66.30 | 66.46 | 1627.1 / 1278.0 | reference |
| no drafter, both features | 66.30 | 66.47 | 1627.0 / 1276.2 | identical |

Every token got its readouts (no step dropped), 0.74 to 0.77 ms on the core per token.

What the probes said on the card, as the share of a reply's tokens each says yes to (prompts of the prompt
set that the training did not hold out or did, as it fell; replies of 100 to 200 tokens):

| Reply | Code | Reasoning | English | German | French | Spanish | Chinese | Uncertain |
|---|---|---|---|---|---|---|---|---|
| a Python function | 80 % | 0 % | 21 % | 0 % | 0 % | 0 % | 0 % | 4 % |
| German prose | 0 % | 0 % | 0 % | 99 % | 1 % | 0 % | 0 % | 48 % |
| Chinese prose | 0 % | 0 % | 0 % | 0 % | 1 % | 0 % | 100 % | 68 % |
| English prose with code in it | 41 % | 0 % | 59 % | 0 % | 0 % | 0 % | 0 % | 35 % |
| a Python function, reasoning on | 39 % | 69 % | 62 % | 0 % | 0 % | 0 % | 0 % | 12 % |
| German prose, reasoning on (the model reasons in English) | 0 % | 37 % | 36 % | 67 % | 0 % | 0 % | 0 % | 43 % |
| a story continued without the chat format | 1 % | 99 % | 100 % | 1 % | 0 % | 0 % | 1 % | 45 % |

The last row is the kind of text the probes were not trained on: the story is English and is not code, and
"reasoning" is wrong.

## What is verified

`verified/nic_core.bend`: which bytes of the weight buffer a probe's row is and that rows do not overlap
(`nc_row_off`, `nc_rows_bytes`), whether a step's products fit the core's result area (`nc_count_fits`), the
cutting of device memory at address-window ends (`nc_piece_len`), and whether a step's buffer was still that
step's when the core had read it (`nc_fresh`).

The products, the values and the panel are a readout: they decide nothing, and are tested in Rust, in the
firmware's scenario files and on the card (`--nic-selftest` compares every product with the engine's model).
