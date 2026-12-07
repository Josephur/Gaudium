# Opt-in FP8 readout matrix (`--lm-head`)

The readout matrix (`lm_head`, `[vocabulary, hidden]`) of an untied model is the largest single
matrix every decode step reads in full. By default it stays BF16. `--lm-head fp8` (generate) or
`--lm-head <id>=fp8` (serve) replaces it on the card by `fp8_143` codes read by the matrix
engine's FP8 GEMM: half the matrix's HBM and half its bytes per step.

**No card measurement has been taken yet.** This page describes what the option does, what was
checked without the card (the recipes of the dense model compile, and their memory plan), and
the card runs that decide whether it is worth keeping ([Card runs](#card-runs)). The option is off by default and changes nothing for a load that does
not ask for it: the default recipes have the same fingerprints as before the option existed.

## What a load runs

| `--lm-head` | Device matrix | Row scales | Readout |
|---|---|---|---|
| `bf16` (default) | `W_lm` BF16 `{H, V}` (or the tied embedding table) | none | BF16 GEMM |
| `fp8` | `W_lm8` `fp8_143` `{H, V}` | `W_lm8_scale` f32 `{V}`: the smallest power of two that puts the row on the grid (the dequantising multiply is exact) | cast of the final-norm rows, then FP8 GEMM |
| `fp8-amax` | the same | the row's `amax / 240` (its largest weight on the grid's top code) | the same |

- **The grid.** Gaudi 2's `fp8_143` is the 4-bit-exponent, 3-bit-mantissa format with bias 7 and
  largest value 240 (the top exponent is reserved). Sources: the FP8 helpers and the FP8 GEMM
  operator of the vendor's PyTorch bridge (tier B, source: `maxFp8Val` 240 on Gaudi 2, a scale
  per output channel of the weight operand), and the two published descriptions of FP8 inference
  on this accelerator (arXiv 2503.09975, arXiv 2502.01070).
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

The decision is the verified `lm_head_plan` (`gaudium/verified/lm_head.bend`); a request that
cannot run is refused at load with the reason, never run with the BF16 matrix in silence.

| Load | Result |
|---|---|
| untied Qwen3-family model (dense or mixture of experts) with FP8 weights | runs the FP8 readout |
| tied embeddings (Gemma 4) | refused: the token lookup reads the same table in BF16 |
| BF16 weights | refused: the FP8 readout goes with FP8 weights (`--precision fp8`, or a block-FP8 checkpoint under `auto`) |
| Qwen4, Gemma 4, Inkling 2 engines | refused: these engines do not build the FP8 readout (Qwen4's readout input is not a plain final norm, so the bound above does not hold for it) |

## Exactness

The FP8 readout is a precision of its own: its `K = 0` stream is not the BF16 head's. Within a
load, every recipe reads the one matrix, so its speculative methods are checked against the
`K = 0` run of the same FP8 readout:

- the `K = 0` readout, the verify rows of every speculative step, the lanes' steps and a
  drafter's full-vocabulary readout (DFlash2 and the MTP head without a draft vocabulary) are
  built by one function;
- a load whose recipes do not agree on the matrix is refused before its memory is planned (the
  verified `lm_head_set_ok`);
- drafter tables and draft vocabularies are built on the host from the checkpoint's BF16 matrix,
  as before. A draft is a guess, so they cannot change tokens.

## Memory

The plan of a Qwen3.8-27B load with FP8 weights at a 4,096-token context, as the engine prints
it from an off-card recipe build (`--build-cache`: every recipe compiled by the graph compiler,
no device opened). These are planned bytes, not a card measurement:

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
step still halve. Removing the copy needs the tail to read FP8 rows, which is not built.

## Card runs

All by hand, under the card lock of the site, and none taken yet.

| Question | Run |
|---|---|
| Does the precision keep its quality? | `tools/quality/quality.py ... --full --variants bf16,fp8,fp8-lm8,fp8-lm8-amax` ([quality.md](quality.md)): perplexity, top-1 agreement and NLL against the BF16 reference, needles; `fp8` is the FP8-weights run with the BF16 head, the comparison that isolates the readout |
| Is every method identical to the FP8 readout's `K = 0`? | `tools/gate/gate.py --config tools/gate/lm_head_fp8.json --write-golden ...` ([gate.md](gate.md)): DSpine (also across two K/V chunks and with prefix reuse), the MTP chain and DFlash2 on Qwen3.8-27B, both row rules; DFlash2 and the MTP chain on the routed Qwen3.6 MoE; lanes with DSpine |
| Does vision keep working? | `gaudium --vision-suite gaudium/tests/vision_suite/lm_head_fp8.json ...` ([vision-suite.md](vision-suite.md)) |
| Is it faster, and what does the plan say? | `tools/bench/bench.py generate ... -- --precision fp8 --lm-head fp8` against the same run without `--lm-head` ([bench.md](bench.md)): ms per step at `K = 0` and under each drafter; the memory report the engine logs at load gives the `lm-head` and `drafter` parts |
| Are the refusals what the table says? | no card needed, and done on real checkpoints: `gaudium --build-cache` with `--lm-head fp8` on a BF16 load, a Gemma 4, a Qwen4 and an Inkling 2 model stops before any recipe is compiled, naming the reason |
