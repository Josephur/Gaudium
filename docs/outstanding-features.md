# Features that are still missing on the Direct engines

Gaudium had two kinds of engines: graph engines, which ran through SynapseAI's graph compiler, and the Direct
engines, which send their own programs to the card. The graph engines are removed. This page lists what they could
do and the Direct engines cannot do yet. [Upgrading](upgrading.md) says how to move a start command.

- **The comparison** is between commit `befd9c99a`, the last one before the removal began, and the current
  version. Both programs got the same start commands on a host without a card. A line means that the old program
  accepted the setting and went on to open the card. It is no statement about how well the old feature worked.
- **Nothing on this page is a card result.** "Starts" and "still loads" mean that the start is accepted, up to the
  point where the program opens the card.
- **Every line marked "yes" is refused before the card is opened.** The quoted words are the program's own.
  `gaudium/tests/outstanding_features.rs` gives the program these commands and compares its answer with this
  page, so a feature that arrives, or a text that changes, fails the test until the page is right. It names the
  engine tests of the lines whose answer needs more than a small made-up checkpoint.
- Features the Direct engines gained are not listed here.

## All models

| Missing | Refused before the card | Now | Issue |
|---|---|---|---|
| Models from GGUF files other than dense Qwen3 / Qwen3-VL embeddings (Qwen3 causal LMs, Qwen3.5 / 3.8, Qwen3.6, Inkling 2, plus Qwen3-VL GGUF vision projectors / mmproj) | yes | `Direct GGUF loading is pending (#783)`. Use a checkpoint directory. Dense Qwen3 / Qwen3-VL text embedding GGUFs load on Direct with an explicit card weight format (`--precision bf16`, or `--precision fp8` with an activation-scale table, #1203) and memory-planned `--parallel N` slots (#1213). `--inspect-model` still reads every GGUF file. | [#783](https://github.com/Josephur/Gaudium/issues/783) |
| Weights in 2, 3 or 4 bits (AutoRound, GPTQ) | yes | `Direct does not load … weights yet (#1036)`. Use a BF16 or FP8 checkpoint. | [#1036](https://github.com/Josephur/Gaudium/issues/1036) |
| The circuit breaker (`--circuit-breaker` and its settings) | yes | `--circuit-breaker has been retired`. [What does its work now, and what has no successor](server.md#79-the-repetition-guard---loop-guard) | will not come back ([#1120](https://github.com/Josephur/Gaudium/issues/1120)) |
| The host's flight recorder (`--flight-recorder FILE`): a file of the counters and a coarse timeline | yes | `--flight-recorder is not supported by Direct engines`. Old files can still be read with `tools/flight_recorder.py`. | [#1133](https://github.com/Josephur/Gaudium/issues/1133) |
| The flight recorder of the network core (`--flight-recorder-nic`): a fine timeline of the counters | yes, but the text does not name the option yet | `Direct requires --generate first or --serve first without global runtime options`. No replacement | [#1127](https://github.com/Josephur/Gaudium/issues/1127) |
| New captures for the Qwen4 replay tools (`GAUDIUM_Q4_CAPTURE_HOT`, `GAUDIUM_Q4_CAPTURE_W12`) | no: one line at the start says that the variable has no effect | Existing captures can still be replayed. | [#1074](https://github.com/Josephur/Gaudium/issues/1074) |

## Qwen3, Qwen3.5 and Qwen3.8 (dense)

| Missing | Refused before the card | Now | Issue |
|---|---|---|---|
| Drafts from the model's own MTP head (`--spec mtp`), also as a tree (`--tree`) | yes | `Direct checkpoint MTP for Qwen is pending (#784)`. Use DSpine, DFlash2 or no drafter. | [#784](https://github.com/Josephur/Gaudium/issues/784) |
| Measuring FP8 scales for keys and values (`--kv-calibrate`), and loading such a table | yes | `Direct K/V scale calibration and reload are pending (#785)`. `--kv-scales auto`, the default, needs no table. | [#785](https://github.com/Josephur/Gaudium/issues/785) |
| FP8 keys with INT4 values (`--kv-cache k8v4`) | yes | `Direct Qwen3 does not support --kv-cache k8v4: needs BF16 or FP8 K/V (#447)`. Use `--kv-cache fp8`. | [#447](https://github.com/Josephur/Gaudium/issues/447) |
| An FP8 output layer (`--lm-head fp8`) | yes | `Direct Qwen3 does not support --lm-head fp8: needs a BF16 readout (#721)`. Leave the option out. | [#721](https://github.com/Josephur/Gaudium/issues/721) |
| FP8 calibration of a drafter (`--draft-fp8-calibrate`) and a format of its own for its output layer (`--draft-head`) | yes | `Direct Qwen3 does not support --draft-fp8-calibrate`, `does not support --draft-head`. An existing table still loads with `--draft-fp8-act`. Without one the scales come from the weights. | [#902](https://github.com/Josephur/Gaudium/issues/902) |
| Dense Qwen3 in other sizes than 4,096 channels, such as Qwen3-4B, also as embedding models | yes | `has no kernels for a model of` … channels | [#1034](https://github.com/Josephur/Gaudium/issues/1034) |
| Drafts from the model's own early layers (`--spec layerskip`) or from a file (`--spec oracle`) | yes | `Direct Qwen3 does not support --spec layerskip (requires a DSpine or DFlash2 drafter or a DFusion seed)`. `--spec oracle`, a tool for tests, will not come back. | [#1136](https://github.com/Josephur/Gaudium/issues/1136) |

## Qwen3.6-35B-A3B

| Missing | Refused before the card | Now | Issue |
|---|---|---|---|
| Drafts from the model's own MTP head, on one or more lanes | yes | as above | [#784](https://github.com/Josephur/Gaudium/issues/784) |
| Part of the experts packed or in host memory (`--moe-cache-mb`, `--moe-cache-host-mb`) | yes | `--moe-cache-mb is not honoured for Direct Qwen3: this engine has no routed-expert cache`. All experts must fit on the card. | [#1035](https://github.com/Josephur/Gaudium/issues/1035) |
| An FP8 output layer (`--lm-head fp8`) | yes | as for the dense models. Leave the option out. | [#721](https://github.com/Josephur/Gaudium/issues/721) |
| The dense form of the experts (`--moe-form dense`) | yes | `does not support the dense form of the experts (--moe-form dense) yet`. It will not come back: the routed form gives the same model. | [#1136](https://github.com/Josephur/Gaudium/issues/1136) |
| 9 to 16 lanes, and a DSpine drafter | yes | `Direct Qwen3.6 with routed experts runs 1 to 8 lanes`, `does not support a drafter but DFlash2 yet` | [#1136](https://github.com/Josephur/Gaudium/issues/1136) |

## Qwen4-35B-A3B

| Missing | Refused before the card | Now | Issue |
|---|---|---|---|
| Drafts from the model's own MTP head | yes | as above. Use DFlash2 or no drafter. | [#784](https://github.com/Josephur/Gaudium/issues/784) |
| The MTP head as a gate for DFlash2 drafts (`--mtp-gate`) | yes | `does not support --mtp-gate` | [#784](https://github.com/Josephur/Gaudium/issues/784) |
| An FP8 output layer beside FP8 weights (`--lm-head fp8`) | yes | `does not support --lm-head`. Leave the option out. | [#447](https://github.com/Josephur/Gaudium/issues/447) |

## Gemma 4

| Missing | Refused before the card | Now | Issue |
|---|---|---|---|
| Block drafters (DFlash, DFlash2) on several lanes | yes | `Gemma 4 Direct runs a block drafter (DFlash, DFlash2) on one lane`. Several lanes draft with the size's own `-assistant` checkpoint. | [#654](https://github.com/Josephur/Gaudium/issues/654) |
| A block drafter in FP8 (`--draft-fp8 1` with DFlash or DFlash2) | yes | `Gemma 4 Direct runs a block drafter (DFlash, DFlash2) in BF16`. The `-assistant` checkpoint also runs in FP8. | [#1142](https://github.com/Josephur/Gaudium/issues/1142) |
| A drafter's own FP8 table (`--draft-fp8-calibrate`, `--draft-fp8-act`) and output format (`--draft-head`) | yes | `Gemma 4 Direct does not support --draft-head, --draft-fp8-act or --draft-fp8-calibrate` | [#1142](https://github.com/Josephur/Gaudium/issues/1142) |

Not missing, but often asked for: an FP8 output layer (`--lm-head fp8`). The old version refused it for Gemma 4 too,
because the output layer is also the table of the token embeddings. The answer is now `Gemma 4 Direct keeps the readout in BF16`.

## Inkling 2 Mini

| Missing | Refused before the card | Now | Issue |
|---|---|---|---|
| FP8 in the dense layers (`--precision fp8`) | yes | `Inkling 2 Direct has no FP8 dense weights yet (#447)`. `--precision hybrid-moe-fp8` runs the experts, which are most of the model, in FP8. | [#447](https://github.com/Josephur/Gaudium/issues/447) |
| FP8 keys and values (`--kv-cache fp8`) | yes | `Inkling 2 Direct only implements BF16 and cannot honor compressed KV or KV calibration` | [#447](https://github.com/Josephur/Gaudium/issues/447) |
| Measuring FP8 scales (`--fp8-calibrate`) | yes | `has no FP8 activation scale collector`. The experts need no table. | [#447](https://github.com/Josephur/Gaudium/issues/447) |
| An FP8 drafter (`--draft-fp8`, `--draft-fp8-act`, `--draft-fp8-calibrate`) | yes | `Inkling 2 Direct runs its drafter in BF16` | [#1073](https://github.com/Josephur/Gaudium/issues/1073) |

## Muse Glimmer and NemoChonk

Nothing is missing: both ran on the Direct engines only.

## Running a release on a machine of your own

Stock-firmware models (such as Qwen3, Qwen3.8, Gemma 4 and Muse Glimmer) run from a public archive or package with
`--own-card-lock` and `--h6 auto`; on a machine whose `habanalabs-thunk` package compiled a `libhl-thunk.so` build
not in the built-in list, verify the file and pass `--accept-thunk-sha256 <sha256>` or set
`GAUDIUM_ACCEPT_THUNK_SHA256=<sha256>`. Models with routed experts (Qwen3.6-35B-A3B, Qwen4-35B-A3B, Inkling 2 and
NemoChonk) still need Gaudium's own firmware image from G2CFirm, which is in no public package. See
[what a machine needs](upgrading.md#what-a-machine-needs).
