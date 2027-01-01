# Opt-in FP8 readout matrix (`--lm-head`)

> **What runs it now.** Direct Qwen3-8B, Qwen3.6-35B-A3B and Qwen3.8-27B with FP8 weights, on one lane or several, with
> or without a drafter, accept `--lm-head fp8`. NemoChonk also accepts this option independently of the experts
> and the drafter's output layer. Other Direct families refuse it before opening a card. All refuse `fp8-amax`.
> The tables under [Card measurements](#card-measurements) come from the graph engines, which are removed.

The readout matrix (`lm_head`, `[vocabulary, hidden]`) of an untied model is the largest single
matrix every decode step reads in full. By default it stays BF16. `--lm-head fp8` (generate) or
`--lm-head <id>=fp8` (serve) replaces it on the card by `fp8_143` codes read by the matrix
engine's FP8 GEMM: half the matrix's HBM and half its bytes per step.

BF16 remains the default. The default recipes retain their previous fingerprints. The
[card measurements](#card-measurements) compare the two readouts on the same FP8 trunk.

## What a load runs

| `--lm-head` | Device matrix | Row scales | Readout |
|---|---|---|---|
| `bf16` (default) | `W_lm` BF16 `{H, V}` (or the tied embedding table) | none | BF16 GEMM |
| `fp8` | `W_lm8` `fp8_143` `{H, V}` | `W_lm8_scale` f32 `{V}`: the smallest power of two that puts the row on the grid (the dequantising multiply is exact) | cast of the final-norm rows, then FP8 GEMM |
| `fp8-amax` | the same | the row's `amax / 240` (its largest weight on the grid's top code) | the same |

- **One matrix on the card.** DFlash2 always reads the matrix of the load. DSpine reads it when both run FP8
  (`--draft-fp8`), for its proposals and for the base scores of its serial refinement. It keeps its own
  cast scale and a channel table of 2 bytes a row. A BF16 DSpine beside an FP8 output layer keeps a BF16 copy
  of the matrix, because its format is what the load named. Qwen3-8B takes that mix. Qwen3.8-27B with FP8 weights
  refuses a BF16 DSpine and asks for `--draft-fp8 1`.
- **The grid.** Gaudi 2's `fp8_143` is the 4-bit-exponent, 3-bit-mantissa format with bias 7 and
  largest finite value 240 (the top exponent is reserved). Gaudi Grimoire classifies the vendor
  bridge source as tier B. Its `maxFp8Val` and bias helper agree with Intel's format and scaling
  documentation. [Vendor FP8 helpers](https://github.com/HabanaAI/gaudi-pytorch-bridge/blob/5176b1b2d6865608514e83a2b1fd66459920676e/tests/pytest_working/fp8_utils.py#L77-L89),
  [Intel format notes](https://docs.habana.ai/en/latest/PyTorch/Reference/Debugging_Guide/Model_Troubleshooting.html),
  [Intel FP8 scaling guide](https://docs.habana.ai/en/latest/PyTorch/Inference_on_PyTorch/Quantization/Inference_Using_FP8.html).
- **Activations need no calibration.** The readout's input is the output of the final RMS norm,
  and a normalised row has no element above `sqrt(H)`, so `|h_i| <= sqrt(H) * max |gain|`
  (gain = the norm's weight, or `1 + weight` for the zero-centred norm). The cast scale is the
  largest power of two that keeps this bound on the grid: a function of the checkpoint alone,
  and no input can saturate the cast. On the checkpoints checked this costs nothing against a
  calibrated scale, because the grid is floating-point: typical elements sit several binades
  above its smallest normal value.

  | Checkpoint | `H` | largest gain | bound | cast scale |
  |---|---:|---:|---:|---:|
  | Qwen3.8-27B | 5120 | 2.711 | 194.0 | 1 |
  | Qwen3.6-35B-A3B (FP8 checkpoint) | 2048 | 3.484 | 157.7 | 1 |
  | Qwen3-8B | 4096 | 10.375 | 664.0 | 1/4 |

- **Which rule for the rows.** On the host, both rules were applied to the real matrices. They
  differ little, as expected of a floating-point grid (a row scale only moves the mantissa
  boundaries and the subnormal cut-off):

  | Checkpoint | Rule | Relative RMS weight error | Weights on subnormal codes | Weights rounded to zero |
  |---|---|---:|---:|---:|
  | Qwen3.8-27B | power of two | 2.660 % | 0.040 % | 0.0025 % |
  | Qwen3.8-27B | `amax / 240` | 2.642 % | 0.028 % | 0.0017 % |
  | Qwen3.6-35B-A3B | power of two | 2.662 % | 0.035 % | 0.0022 % |
  | Qwen3.6-35B-A3B | `amax / 240` | 2.636 % | 0.024 % | 0.0015 % |
  | Qwen3-8B | power of two | 2.658 % | 0.028 % | 0.0017 % |
  | Qwen3-8B | `amax / 240` | 2.648 % | 0.021 % | 0.0013 % |

  Weight error is not token quality: the quality suite on the card decides
  ([Card runs](#card-runs)).

## Which loads may ask for it

The decision is the verified `lm_head_plan` (`gaudium/decisions/src/lm_head.rs`); a request that
cannot run is refused at load with the reason, never run with the BF16 matrix in silence.

| Load | Result |
|---|---|
| untied Qwen3-family model (dense or mixture of experts) with FP8 weights | runs the FP8 readout |
| tied embeddings (Gemma 4) | refused: the token lookup reads the same table in BF16 |
| BF16 weights | refused: the FP8 readout goes with FP8 weights (`--precision fp8`, or a block-FP8 checkpoint under `auto`) |
| Qwen4-35B-A3B with FP8 experts (`--precision hybrid-moe-fp8`) | runs the FP8 readout, with a cast scale of its own (its readout input is an average over streams) |
| Gemma 4, Inkling 2 engines | refused: these engines do not build the FP8 readout |

## Exactness

The FP8 readout is a precision of its own: its `K = 0` stream is not the BF16 head's. Within a
load, every recipe reads the one matrix, so its speculative methods are checked against the
`K = 0` run of the same FP8 readout:

- the `K = 0` readout, the verify rows of every speculative step, the lanes' steps and a
  drafter's full-vocabulary readout (DFlash2 and the MTP head without a draft vocabulary) are
  built by one function;
- drafter tables and draft vocabularies are built on the host from the checkpoint's BF16 matrix,
  as before. A draft is a guess, so they cannot change tokens.

## Memory

The plan of a Qwen3.8-27B load with FP8 weights at a 4,096-token context, as recorded from a
historical Wave off-card recipe build (the legacy `--build-cache` command is retired on Direct,
where engines compile no Synapse recipes). These are planned bytes, not a card measurement:

| Load | BF16 head | `--lm-head fp8` | Change |
|---|---:|---:|---:|
| `K = 0`: whole plan | 28.63 GiB | 27.45 GiB | -1.18 GiB |
| `K = 0`: `lm-head` part | 2.37 GiB (1 buffer) | 1.19 GiB (4 buffers) | -1.18 GiB |
| DSpine (`--draft-k 7,15`): whole plan | 37.70 GiB | 38.89 GiB | **+1.19 GiB** |
| DSpine: `drafter` weights | 4.28 GiB | 6.65 GiB | +2.37 GiB |
| MTP chain (`--draft-k 4`): whole plan | not built | 29.62 GiB | |
| DFlash2: whole plan | not built | 34.28 GiB | |

`fp8-amax` plans the same bytes as `fp8`. By the tensors' sizes the saving is 0.47 GiB on
Qwen3.6-35B-A3B and 0.58 GiB on Qwen3-8B (not built off-card).

**DSpine costs memory under the FP8 readout**: the serial tail of its step scores candidates
from BF16 rows of the matrix on the card, so a DSpine load keeps a BF16 copy of its own
(`ds_W_lm`, a drafter weight in the memory report) beside the codes. The readout's own bytes per
step still halve. Direct no longer keeps the copy when DSpine runs in FP8 too (see "One matrix on the card" above).

## Card runs

Run these under the lab's card lock.

| Question | Run |
|---|---|
| Does the precision keep its quality? | `tools/quality/quality.py ... --full --variants bf16,fp8,fp8-lm8,fp8-lm8-amax` ([quality.md](quality.md)): perplexity, top-1 agreement and NLL against the BF16 reference, needles; `fp8` is the FP8-weights run with the BF16 head, the comparison that isolates the readout |
| Is every method identical to the FP8 readout's `K = 0`? | `tools/gate/gate.py --config tools/gate/lm_head_fp8.json --full ...` ([gate.md](gate.md)): DSpine (also across two K/V chunks and with prefix reuse), the MTP chain and DFlash2 on Qwen3.8-27B, both row rules; DFlash2 and the MTP chain on the routed Qwen3.6 MoE; lanes with DSpine |
| Does vision keep working? | `gaudium --vision-suite gaudium/tests/vision_suite/lm_head_fp8.json ...` ([vision-suite.md](vision-suite.md)) |
| Is it faster, and what does the plan say? | `tools/bench/bench.py generate ... -- --precision fp8 --lm-head fp8` against the same run without `--lm-head` ([bench.md](bench.md)): ms per step at `K = 0` and under each drafter; the memory report the engine logs at load gives the `lm-head` and `drafter` parts |
| Are the refusals what the table says? | no card needed, and checked before device open: `gaudium --generate` / `--serve` with `--lm-head fp8` and `--h6` on a BF16 load, a Gemma 4, a Qwen4 or an Inkling 2 model stops before opening the card, naming the reason |

## Card measurements

Release build on one Gaudi 2, greedy, with FP8 trunk weights, BF16 K/V and 4,096 context.
The benchmark uses the `story` and `list` prompts, 128 generated tokens, one warmup request
and three timed repeats per prompt. Medians are shown as BF16 head → power-of-two FP8 head.
The two heads can generate different tokens, so `ms/launch` measures step cost and `tok/launch`
reflects the drafter's acceptance on the resulting streams.

| Model and method | Prefill (ms) | Decode (ms/launch) | Decode (tok/s) | Tokens/launch | Draft acceptance | Total HBM plan (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B, K=0 | 22.20 → 21.70 | 14.78 → 14.23 | 67.66 → 70.29 | 1.00 → 1.00 | — | 28.69 → 27.51 |
| Qwen3.8-27B, DSpine 7,15 | 22.80 → 22.25 | 18.42 → 17.85 | 124.21 → 133.82 | 2.29 → 2.39 | 18.74% → 19.60% | 37.77 → 38.95 |
| Qwen3.8-27B, DFlash2 K=7 | 22.80 → 22.25 | 18.65 → 18.11 | 139.91 → 146.45 | 2.61 → 2.65 | 23.29% → 23.77% | 35.53 → 34.34 |
| Qwen3.8-27B, MTP K=4 | 22.45 → 21.85 | 21.95 → 19.20 | 110.45 → 124.95 | 2.42 → 2.40 | 36.34% → 35.24% | 30.87 → 29.69 |
| Qwen3.6-35B-A3B, routed K=0 | 41.65 → 41.20 | 6.60 → 6.39 | 151.52 → 156.50 | 1.00 → 1.00 | — | 64.06 → 63.59 |
| Qwen3.6-35B-A3B, routed DFlash2 K=7 | 41.70 → 41.50 | 14.19 → 13.98 | 159.88 → 165.59 | 2.27 → 2.32 | 18.25% → 19.19% | 66.43 → 65.95 |
| Qwen3.6-35B-A3B, routed MTP K=3 | 41.40 → 41.35 | 11.76 → 10.90 | 190.26 → 202.20 | 2.24 → 2.21 | 42.20% → 41.68% | 66.10 → 65.63 |

The change halves the readout part of the plan, from 2.37 to 1.19 GiB on the dense model and
from 0.95 to 0.47 GiB on routed MoE. DSpine's extra BF16 matrix raises its whole-model plan by
1.18 GiB. The first `list` request in the MoE K=0 BF16-head run included 140.4 ms of recipe
loading or compilation. The median above is over all six requests.

All nine rows in the release-build exactness gate passed, including four-lane DSpine serving.
The generate rows compare greedy and seeded sampling (`0.7:20:0.95:0:7`) with their own
`K=0` head, including DSpine with prefix reuse and with a 7,854-token prompt spanning two
K/V chunks. The committed FP8-head goldens come from these runs.

The vision suite also passed all ten model/method rows. Each row passed its three image
cases and a text request in both sampler modes, including dense MTP tree verification and
the routed MoE DFlash2 and MTP chain. All 80 requests met their expected-answer checks and
matched the corresponding K=0 streams.

### Quality

Qwen3.8-27B, greedy K=0, BF16 K/V. Perplexity and corpus top-1 use 1,708 teacher-forced
positions from the prose and code fixtures. Agreement and reference NLL use the same 256-token
BF16-generated stream for each variant. The needle suite tests depths of 10%, 50%, and 90%
at about 8K, 28K, and 60K context.

| Trunk and head | Corpus PPL | Corpus top-1 | Agreement with BF16 | Reference NLL | Needles |
|---|---:|---:|---:|---:|---:|
| BF16 trunk, BF16 head | 3.3537 | 70.78% | 100.00% | 0.4289 | 9/9 |
| FP8 trunk, BF16 head | 3.3674 | 70.55% | 96.48% | 0.4208 | 9/9 |
| FP8 trunk, power-of-two FP8 head | 3.3779 | 70.61% | 97.66% | 0.4203 | 9/9 |
| FP8 trunk, `amax / 240` FP8 head | 3.3698 | 70.32% | 97.66% | 0.4212 | 9/9 |

Both FP8 heads passed the suite's existing bounds. Compared with the FP8 trunk and BF16
head, perplexity rose 0.31% with power-of-two scales and 0.07% with `amax / 240`.

A separate K=0 run captured the full 248,320-entry BF16 logits row at each of 128
teacher-forced positions on the BF16 reference continuation of the agreement prompt. The
measurement build copies the raw row at `logprobs::row_logprobs`. On the host, apply a
stable softmax in `f64` and average `Σ p (log p - log q)` across the paired positions.
This capture is separate from the timing and quality-suite runs.

| Trunk and head | Mean KL from BF16 trunk/head (nats) | Mean KL from FP8 trunk, BF16 head (nats) |
|---|---:|---:|
| FP8 trunk, BF16 head | 0.005903 | 0.000000 |
| FP8 trunk, power-of-two FP8 head | 0.006916 | 0.001566 |
| FP8 trunk, `amax / 240` FP8 head | 0.006564 | 0.001490 |

Keep BF16 as the general default. The measured gains are specific to these checkpoints and
workloads, and DSpine needs extra HBM in either FP8-head mode.

## At the model's maximum context

`tools/bench/max_context.py` checks a load at the longest prompt it takes. The engine keeps 128 positions back,
for the rows a drafted step writes ahead of the reply, so a reply of 160 tokens leaves 261,856 of 262,144
positions for the prompt, and 40,672 of 40,960 on Qwen3-8B. That is 128 + 160 = 288 positions behind the prompt:
with 200, as #1412 first proposed, the engine would end the reply after 72 tokens.

`tools/bench/qwen3_head_max.json` names the eight loads: all three models, each with both output layers and its
own drafter. `run` sends one prompt to a loaded server, uncached and greedy, without drafts and with them. The
server must say that it runs the planned load of the given build, and its log must show the same formats and the
output matrix. `judge` reads the saved answers again. The two replies must be equal token for token, made by the
planned decode method, with three codes from 2, 50 and 96 % of the prompt in their order as the whole first line. A load
passes only beside the same load with the other output layer.

All eight passed on a card at 9b32747d4: [results and saved replies](measurements/qwen3-head-max/README.md).

```bash
python3 tools/bench/max_context.py run --plan tools/bench/qwen3_head_max.json --load q38-fp8-dspine-fp8 \
  --server http://127.0.0.1:8090 --build "$(git rev-parse HEAD)" --log server.log --output q38-fp8-dspine-fp8.jsonl
python3 tools/bench/max_context.py judge --plan tools/bench/qwen3_head_max.json --build "$(git rev-parse HEAD)" *.jsonl
```
