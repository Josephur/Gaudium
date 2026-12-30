# Upgrading from a version with graph engines

Gaudium no longer has the graph engines, which ran models through SynapseAI's graph compiler. Every model now
runs on its Direct engine. Most start commands go on working as they are. This page is for the others.

- [What a machine needs](#what-a-machine-needs)
- [Try a start command without a card](#try-a-start-command-without-a-card)
- [Options to change](#options-to-change)
- [Files that stay and files that do not](#files-that-stay-and-files-that-do-not)
- [Back to the previous release](#back-to-the-previous-release)
- [Features that are still missing](outstanding-features.md)

## What a machine needs

**Known gap:** a public archive or package of this version cannot open the card on most machines yet
([#1132](https://github.com/Josephur/Gaudium/issues/1132)). The vendor's package compiles the driver library on
each machine, and this version knows only two builds of it. Any other one is refused with a message that names it.
Stay on the previous release until that issue is closed. These are the parts a Direct engine asks for:

| Part | Where it comes from | In the package |
|---|---|---|
| Kernels built for this version | `make -C kernels` or `gaudium-build-kernels`. **Build them again for every version**: each program is compared with the digest the engine was built for. | sources only |
| The coefficient table (H6), named with `--h6 FILE` or `GAUDIUM_H6` | your Intel Gaudi SDK: `--h6 auto` takes it from the installed `libSynapse.so`, which it reads as a file and never loads. The engine checks its digest. | no |
| A grant for the card: the variables `GAUDI_CARD_OWNER` and `GAUDI_CARDLOCK_DIR` | a card queue that hands out the card. On a machine without one, put [`--own-card-lock`](server.md#a-machine-without-a-card-queue) in front of the command. | the service file has the option |
| The scheduler configuration | the program has it. It writes the file itself and names it in `SCAL_CFG_OVERRIDE_PATH`, unless that variable, `HABANA_SCAL_BIN_PATH`, `HABANA_SCAL_DEBUG_BIN_PATH` or `GAUDIUM_DIRECT_STOCK_CONFIG` is set. | in the program |
| The driver library (`libhl-thunk.so`) and `libscal.so` in a build the engine knows | your Intel Gaudi SDK, at the release this version was tested with. `libhl-thunk.so` is compiled on each machine, see above. With `--own-card-lock` an unknown build is refused at the start with its SHA-256. | no |
| Gaudium's own firmware image, for Qwen3.6-35B-A3B, Qwen4-35B-A3B, Inkling 2 and NemoChonk | G2CFirm | no |

## Try a start command without a card

Put `GAUDIUM_CARD_CONTROL=/nonexistent` in front of the command, and leave out options of a card queue:

```bash
GAUDIUM_CARD_CONTROL=/nonexistent gaudium --serve --model <model_dir> --kernels <kernel_dir> --h6 <h6_file> --max-ctx 32768
```

The program reads the options, the model, the drafter, the scale tables and the table of coefficients, but finds
no card. The command is good when it ends with

```
the card's HBM size is unknown: the driver did not answer on /nonexistent
```

Leave out `--own-card-lock` here, because it asks for the card first. Any other message names what to change. A good end here means that **the start is accepted**. It is no result of a
card. What this cannot tell: whether the model fits on the card, whether every
kernel is the right one, and whether the grant and the firmware are in order. A NIC profile has a check of its
own: `gaudium --direct-nic-profile preflight DIR`. `--mock-engine` is no check of a command:
it refuses options it does not know, but it does not look at the engine, the model's formats or the card.

## Options to change

With one model, each option in this table is refused when the program starts, unless its line says something else. A
server with two or more models is less strict: see [below the table](#good-to-know).

| Old | Now |
|---|---|
| no `--h6` | Add `--h6 auto` or `--h6 FILE`, or set `GAUDIUM_H6` to one of them. |
| `--no-comm-layer` before `--serve` or `--generate` | Leave it out. The Direct engines do not start that layer. `--no-comm-layer --doctor` and the card tests (`--nic-selftest`, `--mme-selftest`, `--probe-copy`, `--probe-park-copy`) still take it. |
| `--nic-firmware IMAGE` with `--context-radar`, `--mind-reader` or `--observatory` | Stage a profile once and name it with `--direct-nic DIR`. Qwen4 needs `--q4-direct-nic DIR --q4-direct-plan token --q4-direct-g2r1 reports` instead. See [Direct NIC profiles](g2cfirm.md#nic-discovery-and-readouts-on-direct-scal). |
| `--nic-firmware IMAGE` with `--steer` | Leave out `--nic-firmware`. |
| `--busy-wait N` | Leave it out. |
| `--build-cache`, `--build-cache-chunks`, `--build-cache-only`, `--prepare-recipes` | Leave them out. Nothing is compiled at a start. |
| `--trim-cache`, `--cache-max-gb`, `--cache-keep-days`, `--cache-trim-every` | Leave them out and [delete the old recipes](#files-that-stay-and-files-that-do-not) by hand. |
| `--circuit-breaker` and its settings | Leave them out. A server watches for repeated text by itself: [`--loop-guard`](server.md#79-the-repetition-guard---loop-guard). For `--generate`, limit the reply with `--max-new`. |
| `--check-placement`, `--mme-buckets-v2`, `--q4-step-prefill`, `--prefill-warm`, `--request-reset` | Leave them out. |
| `--prefill` with its tuning words, `--draft-vocab`, `--draft-ring`, `--vision-gelu-bf16` | Leave them out. |
| `--profile-steps` | Qwen4 with `--generate` still takes it. Elsewhere leave it out: [Rapid](rapid.md) measures the steps of a Direct engine. |
| `--flight-recorder`, `--flight-recorder-nic` | Leave them out: [not available yet](outstanding-features.md#all-models). |
| `--prefix-park-gb` before `--serve` with one model | Leave it out for now. With several models it is taken ([#1135](https://github.com/Josephur/Gaudium/issues/1135)). |
| a GGUF file, `--spec mtp` on a Qwen model, `--kv-calibrate`, `--lm-head fp8`, `--kv-cache k8v4` | See [Features that are still missing](outstanding-features.md). |

### Good to know

- Options that chose a Direct engine for a family (`--q3-direct`, `--g4-direct` and the like) are no longer
  needed. They still work.
- **A server with two or more models is less strict:** it takes `--no-comm-layer`, `--busy-wait` and
  `--flight-recorder` without a word, and the last two do nothing
  ([#1135](https://github.com/Josephur/Gaudium/issues/1135)). `--flight-recorder-nic` is refused there too, but the
  message asks for `--nic-firmware`, which does not help.
- These variables have no effect any more, and the program says so in one line at the start:
  `GAUDIUM_Q4_CAPTURE_HOT`, `GAUDIUM_Q4_CAPTURE_W12`, `GAUDIUM_PREFILL_LOGITS_DUMP`,
  `GAUDIUM_STEER_ROWS_DUMP`, `GAUDIUM_REQUEST_RESET`, `GAUDIUM_SPEC_DEFER`, `GAUDIUM_PREFILL`, `GAUDIUM_G4_NORM`,
  `GAUDIUM_IK_STEP_PREFILL`, `GAUDIUM_IK_VERIFY_CHECK`, `GAUDIUM_IK_MTP_DUMP`, `GAUDIUM_IK_AMAX_BF16`,
  `GAUDIUM_IKV_DUMP` and those that start with `GAUDIUM_HALFPROBE_`.
- Unchanged: the HTTP API, the web page, `--tokenize`, `--inspect-model` (GGUF files too), `--make-cert`,
  `--doctor` and `--hpu-smoke`.

## Files that stay and files that do not

| Files | After the upgrade |
|---|---|
| Checkpoints and drafters | Stay as they are, except GGUF files and 2 to 4-bit weights, which [cannot be loaded yet](outstanding-features.md#all-models). |
| The start command, `gaudium.env`, certificates, the web page's settings | Stay, with the changes above. |
| Scale tables for FP8 weights (`<model>-gaudium-pc/`) | Stay, with one exception: a table that an old version measured for **Qwen3.6-35B-A3B** in the dense form stops an FP8 start with `is not this model's activation-scale table: site L0_ms is missing`. Move that file away. The start then measures a new one, or run `--fp8-calibrate`. |
| Scale tables for keys and values (`kv_scales.txt`) | Are not read. The scales come from the weights. A table named with `--kv-scales` is refused ([#785](https://github.com/Josephur/Gaudium/issues/785)). |
| Probes of the mind reader, steering files, weight patches | Stay. |
| Saved prompts (`--prompt-store`) | The file stays, but prompts another build saved are skipped, and the log says so. `--prompt-store-any-build` reads them if everything else matches. Do not use them to judge the quality of a reply. |
| Recipes in the cache folder (`*.recipe`) | Are not read or trimmed. Delete them once you will not go back. The folder is still used for converted drafter tables and edited weights. |
| Built kernels | Build them again. |

## Back to the previous release

**The way back has not been rehearsed with real packages yet.** The steps below come from reading what both versions
write and read.

The new version changes no checkpoint, scale table or start file, so going back needs no conversion.
Before you upgrade, keep the old archive or package file, the old kernel folder, the old start
command and a copy of any scale table you move or measure again.

1. Stop the server and wait until it has ended: `systemctl stop gaudium`, or `SIGTERM`. Never `kill -9`.
2. Bring the old program back: unpack the old archive, or install the old package file
   (`apt install --allow-downgrades ./gaudium_<old>.deb`, `dnf downgrade ./gaudium-<old>.rpm`,
   `pacman -U gaudium-<old>.pkg.tar.zst`).
3. Use the kernels that were built with it, or build them again. Each version needs its own.
4. Restore the old start command. If you moved a scale table away, put it back.
5. Start it. With its recipe cache deleted, the first start compiles the recipes again and takes longer.
   Prompts that the new version saved are skipped.

This is not the change between the native and the Cargo build of one version:
[that one](releasing.md#the-choice-of-the-release-executable) swaps one file and keeps everything else.
