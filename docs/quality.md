# Quality suite

A precision change (FP8 weights, an FP8 K/V cache) changes tokens, so token identity cannot judge
it: the regression gate ([docs/gate.md](gate.md)) checks that every method equals its own K=0
run, and this suite checks how far a precision's K=0 run moves from the BF16 one.
`tools/quality/quality.py` runs on the card, **by hand**, under the card lock of the site.

## What it measures

Every variant of `tools/quality/variants.json` (Qwen3.8-27B: `bf16`, the reference, and `fp8`;
`--full` adds `bf16-kv8`, `bf16-kv8-auto`, `fp8-kv8`, `fp8-kv8-auto`, `bf16-k8v4`, `fp8-k8v4`, and
the opt-in FP8 readout matrix on FP8 weights under both row-scale rules, `fp8-lm8` (`--lm-head fp8`)
and `fp8-lm8-amax` (`--lm-head fp8-amax`)) runs the same inputs at K = 0, greedy, in three engine processes.
A variant's optional `"gaudium"` key names the binary it runs instead of `--gaudium`, and
`"kernels"` that build's kernels instead of `--kernels`, so a config of its own
(`--config`) can score two builds of the engine against each other with the same arguments:

| Process | Input | Scores |
|---|---|---|
| gen | the agreement prompt, and the needle prompts: a passkey hidden at 10 %, 50 % and 90 % of a seeded synthetic text full of decoy numbers, at about 8K and 28K tokens (`--full`: also 60K) | the greedy stream of the agreement prompt (the reference's is what the others are scored on); whether each answer holds its passkey |
| ppl | `tools/quality/data/prose.txt` (an original text written for this suite) and `code.rs` (a frozen copy of one of this repository's source files), as one document teacher-forced after a 16-token prefix (`--ppl-tokens` per text, default 1024). The document starts with the begin token of a tokenizer that has one (`bos_token`, unless `add_bos_token` is false): Gemma 4 without it only repeats its input. Perplexities of such a model measured before this rule are not comparable | perplexity, and top-1 accuracy on the text |
| agree | the reference's greedy stream of the agreement prompt, teacher-forced | top-1 agreement (the share of positions where the variant's own greedy choice is the reference's token) and the variant's mean NLL of that stream; the reference scores its own stream too, so `nll delta` is how much less likely the variant finds the reference's tokens |

The engine reports these numbers itself (`--force-tokens-file`: the disagreeing positions and
the NLL of the forced tokens, taken from the log-probability readout of each forced position: the
softmax of the whole logits row at temperature 1). These three processes keep no rows, so they give no KL divergence;
`nll delta` is the cross-entropy measure in its place. [`--long-rows`](#where-two-formats-differ) saves whole
rows and gives the KL over the full vocabulary.

Muse-Glimmer-1.5-30B runs on its Direct-SCAL engine: pass
`--config tools/quality/variants.muse-glimmer-direct.json` and a `--gaudium` wrapper that appends
`--mg-direct <H6>` to `--generate` commands. Its `fp8` variant quantises the attention and MLP
projections to FP8-143 with one power-of-two scale per matrix (embeddings, `lm_head`, norms and K/V
stay BF16) and needs the activation table `gaudium --fp8-calibrate --model <dir> --prompt-file <f>
--mg-direct <H6>` writes to `<model>-gaudium-pc/act_scales_lc.txt`. When FP8 weights are asked for and
that table does not exist, `--serve` and `--generate` on any Direct engine make it at their first start
from built-in texts. This holds for published FP8 files too, which bring no scales of this kind: the table
is measured from the file itself, so the BF16 model is not needed. A load that the card does not hold,
or whose BF16 measurement it does not hold, is refused with the sizes before anything is measured. The
measurement runs on the firmware images of the model's own worker (`--direct-nic`, `--q4-direct-nic`, else
those of the program). They are checked first, and a start without the right ones says which option to add.
A one-lane `--generate` opens the card in the program itself, so the images that program was started on are
checked by the checks of its own load as well, before anything is measured.
The table gets its
name only after the measuring process ended well and the table passed the check of the load, and it never
replaces one that another start made meanwhile. A server that gets its card from a
queue (`--card-queue`) does not measure; it prints the command to run once.

Qwen4-35B-A3B runs on its Direct-SCAL block verifier: pass
`--config tools/quality/variants.qwen4-direct.json` and a `--gaudium` wrapper that appends
`--q4-direct-plan token --q4-direct-g2r1 reports --q4-direct <H6>` to `--generate` commands. Its
`fp8` variant converts the routed experts only, as `--precision fp8` does for this model, and `fp8-all`
the dense projections too, which needs the activation table that
`gaudium --fp8-calibrate ... --q4-direct <H6>` writes. K/V, recurrent state, the prediction head and the
drafter stay BF16. Each variant loads once and is scored on the framed texts below too. Both lose
nothing on 1,910 published tasks, and `fp8` stays closer to BF16
([measurements](measurements/qwen4-direct-token/precision.md#fp8-on-1910-published-tasks)).

Qwen3.8-27B on its Direct-SCAL engine: pass `--config tools/quality/variants.qwen3.8-direct.json`
and a wrapper that appends `--spec dfusion --dfusion-file <new file> --q3-direct <H6>` to
`--generate` commands (a DFusion seed without a learned head decodes at K = 0). It scores FP8
against BF16 weights and FP8 against BF16 K/V at a context of 8,192, the smallest FP8 K/V takes
there.

Gemma 4 12B with FP8 matrices on its Direct engine misses the bar on this suite's plain texts: its
perplexity ratio there is 1.099, against at most 1.03. A second test, texts framed as replies in the
chat template, was chosen after that result, because a chat model is used in that form and the plain
texts are far from it. There the ratio is 1.005
([measurements](measurements/gemma4-direct-fp8/README.md)). The tool still reports the plain-text miss as
a failure. **On 12B, BF16 stays the default and is recommended for plain text**, that is, text outside a
conversation in its chat template; an FP8 load says so. For the chat and task use that was tested, FP8 is
an option for speed: a ratio of 1.005 on framed replies, 99.72 % of BF16's score on 1,910
published tasks (95 % range 99.01–100.44), and 12.80 → 8.24 ms a step without drafts, 218.6 → 320.5
tok/s with its assistant ([measurements](measurements/fp8-tasks/README.md)). Neither result covers the
other kind of text. E2B and E4B meet every bar, 1.001 and 1.011 on the plain
texts ([measurements](measurements/gemma4-direct-fp8-e/README.md)).

Gemma 4 31B on its Direct engine was judged with `--long-rows` (below): 3,200 tokens a column behind
eight prompts, in its chat template, against BF16 weights and BF16 K/V. The numbers are perplexity
ratios with the standard error between prompts. Plain texts, and prompts longer than 30,000 tokens,
are not measured on it.

| 31B | Prose, 1,000 | Prose, 30,000 | Code, 1,000 | Code, 30,000 | All |
|---|---:|---:|---:|---:|---:|
| FP8 weights, BF16 K/V | 0.994 ± 0.007 | 1.012 ± 0.010 | 1.004 ± 0.006 | 0.993 ± 0.008 | 1.001 ± 0.004 |
| BF16 weights, FP8 K/V | 0.994 ± 0.005 | 1.003 ± 0.004 | 0.997 ± 0.003 | 1.006 ± 0.005 | 1.000 ± 0.002 |

Gemma 4 on its Direct-SCAL engine: pass `--config tools/quality/variants.gemma4-direct.json` and a
wrapper that appends `--g4-direct <H6>` to `--generate` commands. Its `fp8` variant needs the
activation table `gaudium --fp8-calibrate ... --g4-direct <H6>` writes (`--fp8-act` names it). The
config sets `"one_load"`: each variant loads once and runs all three parts in that process, at the
context the needles need.

FP8 on tasks and in speed, every family against BF16 and against the published FP8 files:
[measurements](measurements/fp8-tasks/README.md), with what they do not decide.
`tools/quality/bar.py` asks 1,910 published questions and sets of its own, grades the replies and compares
two loads question by question.
A comparison that these leave open can ask 1,910 further ones (`--sets gsm8kmore`), a long set can be
split over short card jobs (`--seconds`), and one load with a drafter can be asked for undrafted replies too
(`--fields '{"gaudium_method":"0"}'`). `bar.py same` compares two reply files, by token ids where both have
them (`--fields '{"gaudium_return_tokens":true}'`), and shows the first place that differs.

Its `"framed"` texts run in the same process. Each is teacher-forced as the model's reply to a request
in its chat template, thinking off. They are scored on the pooled perplexity ratio (bar 1.03) and on
how often the variant's own greedy token is the reference's (bar 90 %). The rule that chose them was
written down before any variant was scored on them:

- They are the first tokens of files that already existed, about 4,400 in all, and a file is not
  replaced after a score. The request is `Write the beginning of the file <name>.`
- General prose, 800 tokens each: the first page of `docs/` in byte order, and the first Markdown file
  in the model folders that is neither a README nor a guide to running the model (Muse Glimmer's usage
  policy; read from `--models`, not copied here).
- Code, 700 tokens each: the first script of `tools/` and the first file of `gaudium/src/`, in byte
  order.
- Maths-like text, 700 tokens each: the page of `docs/` with the most mathematical signs per character outside
  tables and code (the repository has no page of mathematics as such), and one file of formal
  proofs from an earlier state of the repository, `framed/maths-a2ui.bend`.

The files of this repository are frozen in `tools/quality/data/framed/` as they were at `11f6c731`
(their first 6,000 characters). The list with every text's SHA-256 is `tools/quality/framed.json`; a
config takes it with `"framed": "framed.json"`.

Qwen3.6-35B-A3B on the same engine: pass `--config tools/quality/variants.qwen3.6-direct.json` and a
wrapper that appends `--q3-direct <H6>` alone. It scores FP8 against BF16 weights, one load each, on
the suite's texts and on the framed ones of the Gemma 4 config. FP8 needs an activation table with the
routed form's sites (`L<l>_ms`): `--fp8-calibrate --q3-direct` writes one, `--fp8-act` names it.

Qwen3-8B on the same engine: pass `--config tools/quality/variants.qwen3-8b-direct.json` and a wrapper
that appends `--q3-direct <H6>` alone. It scores FP8 against BF16 weights.

A layer can have one activation thousands of times as large as the others. The scale that holds it
then turns most of the others into zero. The dense Qwen3 Direct engine keeps the feed-forward block
of such a layer in BF16: the calibration does so where a feed-forward input would lose more than
half of its nonzero values, and writes `bf16` in the place of that site's scale. `--verbose` prints
the lost share of every site.

`gaudium --fp8-keep <what> <table> <new table>` marks more of a table's sites that way, to find or to
spare the matrices a model is sensitive to: `core` for the attention output of every layer,
`h:0-3,h2:0-3,me:0-3` for three kinds in the first four layers. Direct Qwen4 can keep the attention inputs
(`h`), the attention output (`core`), the shared expert (`h2`) and the routed experts (`me`) of any
layer, Direct Gemma 4 `h`, `core` and `h2` (`core` of its global layers together, as they share
programs), the dense Qwen3 Direct engine the feed-forward block (`h2`). Other engines, and these for other
kinds, refuse the table before the card opens.

A calibration reads each `--prompt-file` as a conversation in the model's chat template: its first
third is a user message, its second the model's answer and its last another user message. Where the
model has no template it is read after the begin token. The begin token and the turn markers carry a
model's largest activations, and a table measured without them can clip there. The table's
`# texts:` line says how its texts were framed (`chat template, user and assistant turns`,
`chat template` for a text too short to split, `begin token`, `raw`, `token ids`). A table without
the line still loads, with one notice in the log. Do not calibrate on the suite's own texts.

`--fp8-calibrate --check <table>` writes nothing. It counts, site by site, how many values of the
given texts the table's scales push past the FP8 range, and fails when any do or when a site has no
scale. A calibration does the same with the table it is about to replace.

Muse Glimmer (`--mg-direct`), the Qwen3 models (`--q3-direct`: Qwen3.8-27B, Qwen3.6-35B-A3B and Qwen3-8B),
the Gemma 4 text checkpoints (`--g4-direct`) and Qwen4-35B-A3B (`--q4-direct`) calibrate on their Direct
engines. `engine/direct_calibrate.rs` holds the pass: an engine tells it where a program leaves the inputs
of the quantised products (`Site`) and reads one tile of a prompt.

## NemoChonk Flash

`tools/quality/variants.nemochonk-flash-direct.json` compares each opt-in FP8 part alone (`head`, `dense`,
`recurrent`, `attention`, `latent`, `kv`) and two combinations (`dense-recurrent`, `fp8-all`) with `hybrid`,
which has FP8 experts and everything else in BF16. `hybrid-repeat` is the control. No variant loads a
drafter. Without `--variants` or `--full`, only `hybrid` and `fp8-all` run.

The checkpoint has `tekken.json` and `params.json`, and no `config.json`, `tokenizer_config.json` or chat
template, so `gaudium --apply-template` refuses it. The quality tools build its requests themselves
(`tools/quality/tekken.py`) with the same token ids as `--generate --chat --no-think`: begin token 1, the
tools, the model settings with the lowest reasoning effort, and the message. The context limit and the vocabulary size
come from `params.json`. A scored text that holds a control token such as `[INST]` is refused, because
`--tokenize` would read it as one.

The model reasons even at the lowest effort. Replies therefore get 1,024 tokens (`gen_tokens` of the
config, `--gen-tokens`), and a passkey or a task counts only when it stands behind `[/THINK]`. Long
needles run at the model's default effort, as for the other models.

Start with whole rows: the control, then one candidate.

```bash
tools/quality/quality.py --models <models dir> --kernels <dir> --gaudium <binary> --h6 <H6 file> \
    --config tools/quality/variants.nemochonk-flash-direct.json --variants hybrid,hybrid-repeat,fp8-all \
    --long-rows 8000 --rows-tokens 640 --rows-window 80 --out <new dir> -- --cards <pci,pci,pci,pci>
```

For `--long-rows`, put `hybrid-repeat` directly after `hybrid` at the start of the list. When selected,
the repeat must match every stored BF16 logit. A mismatch stops the run before another variant loads.
The JSON field `repeat_exact` records this check. This size (2,560 tokens, 2.5 GiB for two files of rows) shows that the path works. It qualifies nothing: for
that, use the default `--rows-tokens` and the lengths up to the model's limit.

- **Schedule.** The engine may order a hybrid and an FP8 load differently. That changes time, not
  arithmetic. For matched loads export the same `GAUDIUM_NEMO_*` settings for the whole command.
- **H6 behind a descriptor.** A path such as `/proc/self/fd/3` is closed for the engines the suite starts.
  Give `--gaudium` a small script that opens the file itself and then `exec`s the engine.
- **Framed texts.** One stands in the folder of Muse Glimmer 1.5 30B under `--models` (`framed.json`). The suite
  without `--long-rows` needs it. `--dry-run` with the same `--models` shows whether it is there.

What the suite cannot show for this model:

- **Recurrent state.** The engine gives out no recurrent state. `--tap-capture` holds the output of chosen
  blocks, which is not that state. The KL by prompt length shows only what reaches the logits.
- **Rows below BF16 precision.** The logits are FP32, and `--score-rows` rounds them to BF16. In a simulation this
  raised the KL of two differing loads by about 0.001 nats with top logits from 16 to 32, and by 0.002 to
  0.004 from 32 to 64. So it can fail a format near the bar of 0.01, and equal rows do not prove equal
  FP32 logits.
- **Rows while they are made.** The file appears when the last request is done. Both loads also need the
  same cards, so the reference's rows have to stay on the disk until the last variant is compared.

## Long context

`--long-needles <lengths>` replaces the three processes above with a retrieval check at a model's
real context limit. For each length (tokens, or `max`, `max/2`, `max/4` of the checkpoint's
`max_position_embeddings`; `--max-context` when the engine stops earlier) it builds one fresh
prompt that fills the context up to the reply reserve (`--reply-tokens`, default 8192), with a
labelled passkey at 1, 10, 25, 50, 75, 90 and 99 % of the text (`--depths`), and asks for all of
them at once. So one prefill tests every depth.

The final answer and the reasoning before it are scored apart, label by label: a number that only
turns up in the reasoning is not a found needle, and a reply cut off by its reserve has no final
answer. The config's `final_marker` (default `</think>`) is the printed text that starts the final
answer. The table also holds the actual input tokens, prefill and decode speed, the planned HBM, the
engine's peak host RSS (mapped checkpoint pages included), and marks a needle inside the model's
last sliding window with `*`. Every length is its own engine process, and `long-needles.json` under
`--out` collects the lengths of several calls, so each can be its own card job:

```bash
tools/quality/quality.py --models <models dir> --kernels <dir> --gaudium <binary> --variants fp8 \
    --long-needles max/4 --timeout 3600 --out <dir>
```

### Scores after a long prompt

The suite's perplexity and agreement start from short prompts, so they never run the programs that
read long prompts: a change to those needs `--long-score <tokens,...>` as well. For each length the
prompt is that many tokens of `--long-text <file>` (use real text, not a synthetic one). The
`--long-positions` tokens scored after it (default 1200) are the text that follows, then a third of
them an exact quote from 40 % into the prompt. A model can continue a text from its last page alone,
but it cannot quote what it did not read.

Each variant reads each prompt once. That run gives the perplexity, the greedy choice at every
position (`agreement` is the share where it equals the reference's) and `quote`, the share of quoted
tokens that are the greedy choice. The bars below hold for each length by itself. `long-score.json`
under `--out` keeps every choice. A config with `"one_load"` scores the long prompts in the suite's
one process per variant, beside its other parts, and keeps them in `score.json`.

```bash
tools/quality/quality.py --models <models dir> --kernels <dir> --gaudium <binary> \
    --long-score 30000,128000 --long-text <file> --out <dir>
```

### Gemma 4 12B: facts in long prompts

**Gemma 4 12B can miss facts in prompts above 131,072 tokens.** Up to that length it found every fact
in this test. Longer prompts, up to the full context of 262,144 tokens including the reply, run as
usual, without a refusal or a warning. For exact facts from very long prompts, Gemma 4 31B is the
safer choice: it found all three at 250,000 tokens in prose and code, with BF16 and with FP8 weights.

The test puts three number codes near the start, the middle and the end of one prompt and asks for all
three. One user, context 262,144, BF16 K/V, greedy, one prompt per cell. The newest comparison ran
both weight formats on the same build (`760e4311a`, December 30, 2026) with identical prompts:

| Prompt | BF16 weights | FP8 weights |
|---|---:|---:|
| Prose and code at 8,192, 32,768, 65,536 and 131,072 tokens, together | 24 of 24 | 24 of 24 |
| Prose, 250,000 tokens | 1 of 3 (first) | 1 of 3 (first) |
| Code, 250,000 tokens | 2 of 3 (first and last) | 1 of 3 (first) |

Replies with the BF16 assistant drafter had the same 256 tokens as those without.

An earlier build (December 27, 2026) gave the same counts at 250,000 tokens and also ran other lengths:

| Prompt tokens | FP8, prose | FP8, code | BF16, prose | BF16, code |
|---:|---:|---:|---:|---:|
| 163,840 | 2 of 3 | – | – | – |
| 196,608 | 1 of 3 | – | – | – |
| 229,376 | 1 of 3 | – | – | – |
| 261,760 | 1 of 3 | 3 of 3 | 1 of 3 | 3 of 3 |

"–" was not run. The loss depends on the text, not only on the length: the longest code prompt kept
all three facts, and so did [another prompt of 261,426 tokens](measurements/gemma4-direct-fp8/README.md)
with FP8. A missed code was often replaced by another number from the prompt, so a wrong answer can
look right.

**The original model misses the same fact at 163,840 tokens.** The published checkpoint ran on a CPU
with the published model code and 32-bit weights, one prose prompt per length, 40 greedy reply tokens. The
engine ran the same prompts with FP8 weights and no drafter:

| Prose prompt | Original, 32-bit | Engine, FP8 | Equal first tokens |
|---:|---:|---:|---:|
| 8,192 | 3 of 3 | 3 of 3 | 33 of 40 |
| 163,840 | 2 of 3 | 2 of 3 | 40 of 40 |

So on that prompt the model is the limit, not the engine. The original was not run on longer prompts or on
code. That the model is the cause there too is likely, but not measured.

**No loss from FP8 weights was found with one fact in the prompt.** In 12 prompts of exactly 250,000 tokens,
one code stood at 0.3 to 97 % of the same code passage, and the question asked only for that code. BF16 and FP8
weights both found it 12 of 12 times, with and without drafts, on build `5f89f7927`
([measurement](measurements/gemma4-12b-fact-depths/README.md)). These results give no reason to prefer BF16 to FP8
weights for finding facts in long prompts. BF16 weights miss facts there too, as the tables show.

Asking for one fact is easier than asking for three, and with no miss at all the test cannot show a small
difference. The one extra FP8 miss in the first table stays a single prompt. It appeared on both older builds,
which used another FP8 scale table, and that prompt has not been asked again.

## Where two formats differ

The suite says whether a format passes. Two more tools say what it changed. Both work on one load per
format.

`--score-rows <file>` beside `--force-tokens-file` writes the whole logits row of every forced position,
and `tools/quality/rows.py` compares two such files position by position: the share with the same top
token, how many of the others were near ties in the reference (its own top token led by at most
0.25 logits), KL divergence, and the change in NLL with the perplexity ratio. Use thousands of positions
from many texts, and score replies of the reference apart from texts it did not write. A few hundred
positions of one reply cannot tell formats apart
([Qwen4](measurements/qwen4-direct-token/precision.md#fp8-on-a-larger-sample)).

**Behind long prompts, use `--long-rows`.** The 1,200 tokens of `--long-score` cannot tell a
perplexity ratio of 1.03 from 1.00. This compares whole rows on real prose and code instead, in one
engine process per variant:

```sh
tools/quality/quality.py --models <models dir> --kernels <dir> --gaudium <binary> --config <variants> \
  --variants bf16,kv-fp8 --long-rows 30000,100000 --rows-tokens 6400 -- --verbose
```

- Each prompt asks the model, in the checkpoint's own chat template, to continue a text; the tokens
  that follow in the text are forced and scored. `--rows-frame text` gives the plain text behind the
  begin token instead. `gaudium --tokenize` leaves that token out: a prompt file made with it needs it
  in front.
- The reference is checked first, also behind 1,000 tokens of each text. Its nats per token are printed
  for every prompt. Above 2.5, or 0.3 more than behind the short prompt, it does not follow the text:
  the run says `REFUSED` and scores no variant. `--rows-frame bare` leaves out template and begin
  token, a known bad case to test the check with: Gemma 4 E4B reads the default prose at 2.0 nats a
  token behind a short prompt in its template, and at 3.1 without.
- `--rows-tokens` is per text and length, `--rows-window` (default 800) per prompt, and at least eight
  prompts are needed. Tokens of one prompt err together, so the standard error is that between
  prompts: on Gemma 4 31B it was twice what single tokens suggest. More prompts lower it, longer
  windows hardly.
- Paragraphs that a text repeats are dropped, because a model copies them from its prompt.
- The table has the perplexity ratio and the KL with their standard errors and the equal top tokens, per
  text and length, per text, and in all.
- Rows count only if they are whole and true: as wide as the vocabulary, and with the same NLL for every
  prompt as the engine reports from its own rows, up to what rounding to BF16 explains.
- A ratio over the bar by less than chance explains (95 %) is `unsettled`; the line says how many
  tokens would tell. Only `pass` everywhere gives exit status 0.
- A config with `kl_mean_max` in its `bars` is held to more: the one-sided 95 % bounds of the NLL change and of the KL
  both have to clear their bars. Between pass and failure it is `unsettled`. The prompts are stretches of
  a few texts, so the bounds hold for those texts, not for all text.
- `--rows-pairs a:b` also compares two variants with each other, on the same tokens. A variant may name
  its own `gaudium` and `kernels`, so this compares two builds.
- The rows take tokens x vocabulary x 2 bytes a variant (Gemma 4 and NemoChonk: 0.5 MiB a token). Those
  of a variant are removed once it is compared, and those of the reference and of `--rows-pairs` at the end,
  unless `--keep-rows` is given. So any number of variants needs the room of two. Rows that an earlier run kept in `--out` are never replaced:
  the tool stops and names them.

`tools/quality/tasks.py` makes 120 short tasks with one right answer each (code that has to run, sums,
JSON, tool calls) and grades the replies. For NemoChonk run them with `--max-new 4096`, because only the
answer behind the reasoning is graded. It lists which tasks a format lost and which it gained. It runs
the generated code, so grade where that is acceptable.

## Bars

A variant fails when its perplexity is more than `ppl_ratio_max` times the reference's, its
top-1 agreement is below `agreement_min`, or it misses a needle (`bars` in `variants.json`;
starting values, to tighten as results come in). Qwen4 Direct's `agreement_min` is 0.75, a
guard against a broken format only: its BF16 form agrees with an FP32 reference at just
[84 % of the greedy positions](measurements/qwen4-direct-token/precision.md#against-an-fp32-reference),
and 90 % is asked of the framed texts instead. The reference fails only on a missed needle.

## Running it

```bash
# print the exact Direct commands first, without opening the card
tools/quality/quality.py --models <models dir> --kernels <kernel build dir> --h6 <H6 file> \
    --gaudium <gaudium binary> --dry-run [--full]
# the card run (nothing else may hold the card; GAUDIUM_H6 may replace --h6)
tools/quality/quality.py --models <models dir> --kernels <kernel build dir> --h6 <H6 file> \
    --gaudium <gaudium binary> [--full] [--variants bf16,fp8] [--out <dir>]
```

Direct engines compile no Synapse recipes, so `--build-cache` is retired and refused with an error;
use `gaudium --fp8-pack` offline when pre-packing FP8 matrices.
The needle prompts and token files are made first with the model's own tokenizer
(`gaudium --tokenize`, no card). It prints a Markdown table, writes `score.json` and every
process's log under `--out` (default `quality-out/<UTC time>/`), and exits 1 when a variant is
outside the bars. `--dry-run` prints the commands and writes nothing to `--out`; options after `--` go to every engine
process. An engine that outlives `--timeout`, or is running when the suite is cancelled
(Ctrl-C, SIGTERM), gets SIGTERM and the suite waits for it to exit; it never sends SIGKILL. A
scoring process counts only when it exited 0 and scored every token asked for.

`python3 -m unittest discover -s tools/quality -p 'test_*.py'` tests the suite against a fake
engine; the hosted CI runs it.
