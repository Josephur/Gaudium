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

These are the parts a Direct engine asks for:

| Part | Where it comes from | In the package |
|---|---|---|
| Kernels built for this version | `make -C kernels` or `gaudium-build-kernels`. **Build them again for every version**: each program is compared with the digest the engine was built for. | sources only |
| The coefficient table (H6), named with `--h6 FILE` or `GAUDIUM_H6` | your Intel Gaudi SDK: `--h6 auto` takes it from the installed `libSynapse.so`, which it reads as a file and never loads. The engine checks its digest. | no |
| A grant for the card: the variables `GAUDI_CARD_OWNER` and `GAUDI_CARDLOCK_DIR` | a card queue that hands out the card. On a machine without one, put [`--own-card-lock`](server.md#a-machine-without-a-card-queue) in front of the command. | the service file has the option |
| The scheduler configuration | the program has it. It writes the file itself and names it in `SCAL_CFG_OVERRIDE_PATH`, unless that variable, `HABANA_SCAL_BIN_PATH`, `HABANA_SCAL_DEBUG_BIN_PATH` or `GAUDIUM_DIRECT_STOCK_CONFIG` is set. | in the program |
| The driver library (`libhl-thunk.so`) and `libscal.so` | your Intel Gaudi SDK, at the release this version was tested with. `libscal.so` must match a pinned build. Because the vendor's package compiles `libhl-thunk.so` on each machine, a host-compiled build not in the built-in list is refused with its SHA-256; verify the file comes from your installed `habanalabs-thunk` package (the digest is the trust), then accept it with `--accept-thunk-sha256 <sha256>` or `GAUDIUM_ACCEPT_THUNK_SHA256=<sha256>`. The SDK still checks the version string and exported functions. | no |
| Gaudium's own firmware image, for Qwen3.6-35B-A3B, Qwen4-35B-A3B, Inkling 2 and NemoChonk | G2CFirm (not in the public package; dense/stock models run on the vendor's firmware without it) | no |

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

Each option in this table is refused or replaced as shown when the program starts, whether the server
has one model or several.

| Old | Now |
|---|---|
| no `--h6` | Add `--h6 auto` or `--h6 FILE`, or set `GAUDIUM_H6` to one of them. |
| `--no-comm-layer` before `--serve` or `--generate` | Accepted with a one-line notice: the Direct engines do not start that layer. You can leave it out. `--no-comm-layer --doctor` leaves out the checks of the links between cards. |
| `--nic-firmware IMAGE` with `--context-radar`, `--mind-reader` or `--observatory` | Stage a profile once and name it with `--direct-nic DIR`. Qwen4 needs `--q4-direct-nic DIR --q4-direct-plan token --q4-direct-g2r1 reports` instead. See [Direct NIC profiles](g2cfirm.md#nic-discovery-and-readouts-on-direct-scal). |
| `--nic-firmware IMAGE` with `--steer` | Leave out `--nic-firmware`. |
| `--busy-wait N` | Accepted with a one-line notice: the Direct engines do not wait through the vendor's runtime. You can leave it out. |
| `--build-cache`, `--build-cache-chunks`, `--build-cache-only`, `--prepare-recipes` | Leave them out. Nothing is compiled at a start. |
| `--trim-cache`, `--cache-max-gb`, `--cache-keep-days`, `--cache-trim-every` | Leave them out and [delete the old recipes](#files-that-stay-and-files-that-do-not) by hand. |
| `--circuit-breaker` and its settings | Leave them out. A server watches for repeated text by itself: [`--loop-guard`](server.md#79-the-repetition-guard---loop-guard). For `--generate`, limit the reply with `--max-new`. |
| `--check-placement`, `--mme-buckets-v2`, `--q4-step-prefill`, `--prefill-warm`, `--request-reset` | Leave them out. |
| `--prefill` with its tuning words, `--draft-vocab`, `--draft-ring`, `--vision-gelu-bf16` | Leave them out. |
| `--profile-steps` | Qwen4 with `--generate` still takes it. Elsewhere leave it out: [Rapid](rapid.md) measures the steps of a Direct engine. |
| `--flight-recorder`, `--flight-recorder-nic` | Leave them out: [Rapid](rapid.md) measures the steps of a Direct engine. |
| `--hpu-smoke`, `--mme-selftest` | `--doctor --on-card DIR`, with the folder of the built kernels: the host checks, then a small calculation on the card, without a model. |
| `--probe-copy`, `--probe-park-copy` | Leave them out: they timed copies that no engine makes. |
| `--nic-firmware IMAGE --nic-selftest` | `--nic-selftest IMAGE` |
| `--prefix-park-gb`, `--prefix-park-rows` before `--generate` | Leave them out: prefix parking applies to `--serve` (for one model or several). For `--generate`, use `--prompt-store` or `--prefix-cache`. |
| `--prefix-park-copy <d2d\|edma>` | Leave it out: removed because the Direct engines copy parked prefixes with their own programs. |
| `--precision auto` | Leave `--precision` out for the format the checkpoint is stored in, or write the format. |
| a GGUF file, `--spec mtp` on a Qwen model, `--kv-calibrate`, `--lm-head fp8` outside the Qwen3 family and NemoChonk, `--kv-cache k8v4` | See [Features that are still missing](outstanding-features.md). |

### Name every number format

No part of a load follows another part, the number of slots, the cards or the free memory any more. The weights
have the format the checkpoint is stored in, everything else is BF16, and `--precision`, `--kv-cache`,
`--draft-fp8` and `--draft-head` change exactly the part they name. (`--precision hybrid-moe-fp8` and `fp8` of
NemoChonk name the parts they stand for in the help.) The keys of the NemoChonk index have the format that the
checkpoint's own description names, or the one of `--indexer-cache`. A combination that cannot run is refused at
the start.

These starts had more in FP8 than their options said. Add the option to keep what they ran:

| A start of | ran unasked | Now BF16, or refused. To keep it, add |
|---|---|---|
| Muse Glimmer, Qwen3-8B, Qwen3.8-27B with `--precision fp8` or an FP8 checkpoint | BF16 keys and FP8 values | `--kv-cache bf16-fp8` |
| Muse Glimmer in FP8 with a DFlash2 drafter | the drafter in FP8 | `--draft-fp8 1` |
| Qwen3-8B or Qwen3.8-27B in FP8 with a DSpine drafter | the drafter in FP8 (Qwen3-8B: with its table of scales) | `--draft-fp8 1`. Qwen3.8-27B in FP8 is refused without it. |
| Gemma 4 with `--fp8-act` alone | FP8 weights | `--precision fp8` |
| NemoChonk with no `--precision`, one slot, on one or four cards | FP8 experts, and with drafts an FP8 output layer for the drafter | `--precision hybrid-moe-fp8`, and with drafts one of the next two |
| NemoChonk with FP8 experts and drafts on one card, one slot | the drafter's output layer in FP8 groups, if they fitted | `--draft-head fp8-groups` |
| NemoChonk with FP8 experts and drafts on several cards or with several slots | the drafter's whole output layer in FP8 | `--draft-head fp8` |

`--experts`, `--dense`, `--recurrent`, `--attention`, `--latent` and `--draft-experts` name one part of the layers
each and win over `--precision` for that part.

On a server with several models, put the model's name in front: `--kv-cache <id>=bf16-fp8`. The variable
`GAUDIUM_DIRECT_FP8_VALUES` is gone: `--kv-cache` names the values. A choice saved on the model screen names all
its formats and stays as it is.

`GAUDIUM_DRAFT_FP8` now reaches the DSpine drafters of Qwen3-8B and Qwen3.8-27B on a server too. The server used to
drop it there. It holds for every model with a DFlash2 or DSpine drafter; `--draft-fp8 <id>=0` or `=1` sets one
model apart. A DSpine drafter beside BF16 weights has no FP8 yet, so such a model needs `--draft-fp8 <id>=0` where
the variable says 1.

### Good to know

- Options that chose a Direct engine for a family (`--q3-direct`, `--g4-direct` and the like) are no longer
  needed. They still work.
- These variables have no effect any more, and the program says so in one line at the start:
  `GAUDIUM_Q4_CAPTURE_HOT`, `GAUDIUM_Q4_CAPTURE_W12`, `GAUDIUM_PREFILL_LOGITS_DUMP`,
  `GAUDIUM_STEER_ROWS_DUMP`, `GAUDIUM_REQUEST_RESET`, `GAUDIUM_SPEC_DEFER`, `GAUDIUM_PREFILL`, `GAUDIUM_G4_NORM`,
  `GAUDIUM_IK_STEP_PREFILL`, `GAUDIUM_IK_VERIFY_CHECK`, `GAUDIUM_IK_MTP_DUMP`, `GAUDIUM_IK_AMAX_BF16`,
  `GAUDIUM_IKV_DUMP`, `GAUDIUM_SYNAPSE_LIB`, `GAUDIUM_ACQUIRE_RETRIES`, `GAUDIUM_PIN_STALL_S`, `GAUDIUM_GC_SET`,
  `GAUDIUM_GC_ONLY`, `GAUDIUM_GC_TRACE` and those that start with `GAUDIUM_HALFPROBE_`.
- Unchanged: the HTTP API, the web page, `--tokenize`, `--inspect-model` (GGUF files too), `--make-cert`,
  and `--doctor`.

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
