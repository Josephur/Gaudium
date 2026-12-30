# Vision regression suite

Every speculative method must keep working with images: its output must be token-identical to
the engine's own non-speculative K=0 run, greedy and sampled with the same seed, and still
answer the picture correctly. `gaudium --vision-suite` checks exactly that on the card, for every
model and method listed in a suite file. A drafter is served beside a model's vision tower only
once the suite has passed for that pairing (the table `vis_drafter_ok` in
`gaudium/decisions/src/vision_budget.rs`; any other pairing is served text only).

## What one row checks

A row is one model with one method (K=0 or a drafter). The suite runs each row as its own
`gaudium --generate` process, one after another; the suite process itself never opens the card.
One engine load serves, in this order:

1. a text request, on an engine that has not seen an image yet;
2. every image case of the suite file (each request with its own images);
3. the text request again.

Every request runs under every sampler setting of the suite file (greedy, and sampled with a fixed
seed). Drafted rows and backends that accept `--compare-k0` on K=0 run each request right after its
K=0 reference on the same engine (`--compare-k0`). Qwen4 Direct omits `--compare-k0` on its plain
`k0` row (the CLI admits `--compare-k0` only alongside drafting/DFusion) and sends the trailing
text-after-images check as an extra `--also-prompt-file` rather than `--after-prompt-file`,
keeping the same semantic and no-state-left-behind invariants. The row passes when all of these
hold:

- **identity**: every run is token-identical to its K=0 reference. An opt-in method (marked
  `"opt_in_forks"` in the suite file AND selecting an opt-in form in its own options: a draft
  tree, which may differ from K=0 in the last bit of a leaf row, or `--gdn-verify mme`) may fork
  only at ties: the run's whole stream is replayed on the K=0 loop, and at every position where
  K=0 would have chosen otherwise the two tokens' BF16 logits must be at most one unit in the
  last place apart;
- **answers**: every answer, decoded with the model's tokenizer, contains one accepted word of
  every `expect` group of its case;
- **no state left behind**: the text request after the images gives the tokens it gave before
  them, under every sampler setting.

Qwen4-35B-A3B uses a 256-token response budget for every method, including
the K=0 reference. Its greedy shapes answer reached EOS at token 222 on
the BF16 Wave path. The suite's 48-token default cut off the description
before the colors appeared. The shorter run matched the first 48 IDs on
both the deployed and Reports MME images. The prompts, expected words and
identity checks are shared with the other rows.

The verdict itself is verified code (`gaudium/decisions/src/vision_suite.rs`): no fork passes a
default method, an untraced fork or a missing report never passes, a diverged run passes an
opt-in method only when its replay completed, traced the first divergence and found only ties,
a method is opt-in only when the suite file marks it and its options select an opt-in form, no
failed check is outweighed by the others, a row whose process did not exit cleanly fails, and
the suite passes only when every selected row ran and passed.

## Running it

The suite file and its fixed images are in `gaudium/tests/vision_suite/`
(`make_images.py` regenerates the images). Model names in the suite file and `{models}` in its
options resolve in the `--models` directory.

```bash
# run the suite directly on the card (one card job; nothing else may hold the card meanwhile;
# GAUDIUM_H6 may replace --h6)
gaudium --vision-suite gaudium/tests/vision_suite/suite.json --models <models dir> \
        --kernels <kernel build dir> --h6 <H6 file> --out <dir>
```

Direct engines compile no Synapse recipes, so `--build-cache` is retired and refused.

`gaudium/tests/vision_suite/lm_head_fp8.json` is a second suite file with the same cases, for the
opt-in FP8 readout matrix ([lm-head-fp8.md](lm-head-fp8.md)); it is run the same way and is
not part of the gate's vision rows.

Rows whose backend method is not yet ported to Direct carry a `"deferred"` reason in the suite
file (for example Qwen checkpoint MTP pending `#784` and the retired Wave `--mtp-gate` flag). The
runner reports deferred rows visibly in the table and `report.json` instead of spawning
guaranteed-failing child processes; selecting only deferred rows with `--only` exits with an
actionable error before creating `--out`.

It prints one line per row (identity runs passed, answers right, after-request, draft acceptance,
tokens per launch, time) followed by every failure, and writes `report.json` and each row's
command line, prompts and logs under `--out`. The exit status is 0 only when every row passed.
`--only <model>` or `--only <model>/<method>` runs a subset; options after `--` are added to
every row (for example `-- --max-ctx 16384`).

A model served with `--parallel` lanes runs requests only through the server, so the suite's rows
(one `--generate` process each) do not reach its lanes. `tools/lanes_check.py --suite
gaudium/tests/vision_suite/suite.json` sends the same image cases to a running server: their
references come from one request at a time (`--write-ref`, best against a `--parallel 1` K=0
server), then every case runs beside the other prompts at each concurrency (`--check`). A case
fails when its stream differs from its reference or its answer lacks the case's expected words.

## Running with Direct taps

Direct vision rows run on the verified Direct-SCAL deployment selected from each checkpoint's
metadata (`--h6` or `GAUDIUM_H6`) and never stage global Synapse firmware overrides
(`--mme-firmware`, `--mme-buckets-v2`, `--nic-firmware`).

For a Qwen4 DFlash2 row, run the following command under an exclusive
card lease without NIC tap flags. Use a new output directory for each run.

```sh
gaudium --vision-suite gaudium/tests/vision_suite/suite.json \
  --only qwen4-35b-a3b-bf16/dflash2 --models "$MODELS" --kernels "$KERNELS" \
  --h6 "$H6" --out "$RESULTS"
```

Qwen4 Direct vision rows do not accept `--q4-direct-nic`, radar, probes or steering:
`--q4-direct-nic` selects the diagnostic BF16 text-only engine at 4096 context, which is
incompatible with images and with standalone Qwen4 DFlash2 block verification.

On supported Direct vision families (such as Qwen3 and Gemma 4), radar, probes and steering are
forwarded into each live row when configured alongside `-- --direct-nic <dir>` (or
`-- --q3-direct-nic <dir>` for Qwen3). Model-specific probes and steering files use the suite's
model name. Keep all output private.

## Adding a model family or a drafter

A new family is one more entry of `models` in the suite file, a new drafter one more entry of a
model's `methods`, with the options its `gaudium --generate` run takes. Nothing in the runner is
specific to a model family. Once the rows of a pairing pass, its case of `vis_drafter_ok` may
become `True{}`. The suite file holds Gemma 4 rows for all four sizes (E2B, E4B, 12B and 31B
with BF16 weights, 12B and 31B with FP8 weights and the activation tables beside the
checkpoints), each with K=0 and the size's `-assistant` drafter; that drafter's case of
`vis_drafter_ok` is `True{}` on the strength of these rows.

## How the drafters see an image

- **DSpine and DFlash2** never embed prompt tokens: their context is the target's own residual
  stream (the tapped layers), so an image position reaches them as what the target computed from
  the image. Their block rows are generated tokens and masks. Their RoPE rows are addressed and
  rotated by KV slot on both sides of their attention.
- **MTP** (the model's own multi-token-prediction head) embeds the token after each position. For
  a position followed by an image token, the prompt pass reads that image's own embedding row
  instead of the image-pad token's embedding (`engine/mtp.rs`, the image form of the context
  pass).
- Prompt-lookup drafting, when ported, must never match inside an image span
  (`PromptLayout::lookup_history`).
