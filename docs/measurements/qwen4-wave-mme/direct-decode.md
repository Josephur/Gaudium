# Direct-SCAL generation on Qwen4-35B-A3B

Gaudium can run the BF16 checkpoint on one HL-225 using the opt-in
`--generate --q4-direct <H6>` backend. The production server keeps
[Compact Wave MME](compact.md). The measured direct path is slower.
This page records the original one-layer programs. See the
[grouped schedule and current scorecard](direct-groups.md) for the
20-layer implementation. [Component replays](direct-sram.md) cover the
smaller experiments.

## What runs on the card

The Linux x86-64 process owns one SCAL session for the whole model. Both
MME ARCs must present G2M1 ABI 1 with caps `0x1ff`. Direct execution uses
the Compact contract with the image whose SHA-256 is
`ea2502fe92eb28deb6eb275d5452bf463209eed1b05de97644c40f94a73a2269`.
The full graph uses the pinned [public SDK](https://github.com/Josephur/G2CFirm-SDK).
The process checks that `libSynapse.so` is absent from its mappings
after loading the model, at request boundaries and before close.

* The loader streams 894 weights and tables in blocks of at most 16 MiB.
  The 80 expert banks use the checkpoint's 256 experts per layer. Each
  bank has two boundary readbacks. The direct representation preserves
  BF16 weight bits when transposing or packing adjacent output channels.
* The engine authenticates the text and checks the operands, scalars and
  grid of 26 TPC programs. Lookup programs require verified H6 coefficients
  in the same context and the small VLM setting. The coefficient bytes
  come from the operator's authorized SDK installation.
* A routed layer publishes 16 words from the TPC. Two eight-slot MME
  trains use the same expert order with a SwiGLU launch between them.
  Publication waits and per-ARC checks cover both trains. The one-row
  graph requires exactly 640 patches per ARC and zero skips per token.
* Every 4,096 by 2,048 output projection uses a pair of descriptors that
  accumulate the two halves of K before the BF16 store. Splitting the
  output columns instead changed rounding in the full model. The activation
  for the low-rank projections uses BF16 exponential and reciprocal
  operations. Simulation checked the complete 65,536-encoding domain.
* Recurrent state uses 61 ping-pong pairs. Each row reads the previous
  state and writes the other side. KV and indexer caches persist. Fresh
  requests clear mutable HBM, reset the PLE context and keep weights in
  place. The host supplies the PLE embedding, cursor and input token.
  The greedy prediction comes from the on-card argmax. Full logit
  readback is available for scoring and explicit sample checks.

The measured target is text-only, B=1, K=0, BF16 dense and expert weights,
BF16 head and KV, FP32 recurrence, context 4,096 with a 128-token reserve.
There is no drafter. Unsupported models, speculative modes, precision
settings, media and sampling options fail before launching a direct graph.

## Memory

The resident program needs disjoint writes within one publication.
This changes the hot set from the earlier projection planner. Activation
storage can be reused across drained programs.

| Initial full-model allocation | Bytes |
|:--|--:|
| SRAM hot weights | 44,577,792 |
| SRAM activation scratch | 5,023,232 |
| Unused SRAM | 730,624 |
| Total SRAM | 50,331,648 |
| Packed HBM weights and tables including alignment | 70,045,744,256 |
| HBM KV | 96,993,280 |
| HBM recurrent state and checkpoints | 198,475,776 |
| HBM step I/O | 384 |
| Model HBM slab | 70,341,213,696 |

The slab rounds to 70,341,214,208 bytes at allocation. The session also
reported 3,964,928 private bytes, 50,343,936 shared bytes and 8,388,608
staging bytes. The Synapse control planned 66.06 GiB in HBM, including
65.28 GiB of weights.

The resulting Direct-SCAL HBM reservation was 65.561 GiB. Host DMA staging
is separate. The initial load took 43.01 s on Direct-SCAL and 29.0 s with a
warm Synapse recipe cache. Direct-SCAL used 6,367 command pages. Enabling
the separate prefill readout took one more page. The application checks
each part of the HBM report against the slab layout and the SDK reservations.
It requires a contiguous model allocation even if the underlying allocator
can open a segmented pool.

## Generation scorecard

Tier A, December 12, 2026, 10:49–10:58 EST on a single HL-225. One release
binary, [SDK b7bba18](https://github.com/Josephur/G2CFirm-SDK/tree/b7bba184506b1dc1ee097285f1058bb9c1f39050)
and separate exclusive leases. This is the [six-prompt protocol](mme-v2.md#method)
using greedy chat with thinking disabled, host PLE on NVMe and up to 128 new
tokens. The first prompt warms each engine. Medians below use the other five
prompts. No tracing, teacher forcing, or logit readback ran in timed decode.

| BF16 K=0 | Decode tok/s | Wall tok/s | ms/step | AL | TTFT ms | Prefill tok/s | Effective GB/s | Peak share |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Synapse Wave MME, tile 64 | 129.96 | 114.46 | 7.69 | 1.00 | 141.1 | 875.5 | 897 | 36.62% |
| Direct-SCAL, prompt and decode one row at a time | 44.19 | 24.05 | 22.63 | 1.00 | 2,498.7 | 46.4 | 305 | 12.45% |
| Direct-SCAL, restored tiled prompt | 45.10 | 40.76 | 22.17 | 1.00 | 324.7 | reused | 311 | 12.71% |

Wall throughput counts all generated tokens from request start, including
the first prediction, divided by TTFT plus decode time. Load time is
excluded. Synapse prefill rate excludes recipe compilation. The restored
row includes reading and verifying local state, uploading it and computing
the first token. Creating the archive was a separate run and is excluded.
This row isolates decode with a common starting state. It gives no measure
of fresh prompt throughput.

Effective bandwidth uses the same logical traffic estimate for both
backends, 6.904 GB per K=0 step from `readout::step`, times the measured
decode rate. The peak reference is 2,450 GB/s. Logical traffic includes
SRAM hits and excludes command traffic. Physical HBM bytes were not
counted. The one-row Direct-SCAL run was 66% slower in decode, even with
the entire activation workspace in SRAM. The server therefore keeps
the existing speculative backend.

## What matched

* **Same prompt state.** The Synapse process saved the final residual,
  all 61 active FP32 state tensors and the written rows of 40 KV and
  indexer tensors after draining prefill. It also generated a reference
  completion. Direct-SCAL restored the state into its own allocations,
  reconstructed the PLE history from input IDs, ran the final normalization,
  vocabulary projections and argmax, and decoded every subsequent row.
  No prediction, logit, expert choice, or device address passed between
  processes. All **735/735** IDs matched on the six prompts, including
  warm-up. A separate set of seven prompts matched **162/162** IDs.
* **Seven targeted checks.** Math gave the reduced fraction 8/35 with
  additional explanation. The JSON object had the requested keys and
  values. The weather call had the right tool and arguments in a fenced
  block. The Python answer gave the constant-time triangular number
  formula. These are observations of individual examples, not a suite-wide
  accuracy estimate. Three passkeys at 10%, 50% and 90% depth were
  retrieved in prompts of 3,792, 3,805 and 3,780 tokens respectively.
  All 162 direct argmax results agreed with host rescoring.
* **Independent prefill.** Native single-row Direct-SCAL produced 730 IDs
  across the six prompts. Only the JSON prompt agreed throughout with
  the tiled control. The zero-based first differences were 50, none, 66,
  44, 21 and 2. Repeating native Direct-SCAL reproduced all 730 IDs.
  Varying the prefill tiling in Synapse alone also changed four of six
  completions. The saved-state experiment isolates the impact of that
  choice. It does not establish identical fresh-prompt behavior.
* **Native targeted checks.** With independent prefill, six of seven
  targeted completions were identical. Both engines recovered all three
  passkeys. Direct-SCAL wrapped the first correct key in Markdown bold,
  adding two tokens. Two native runs agreed on **164/164** IDs. Host
  rescoring agreed on all 164 predictions in the final run.
* **Isolated row checks.** Two consecutive rows of a diagnostic capture
  agreed across 2,325 tensor samples (181,181,344 bytes). A one-token
  prefix followed by the remaining 35 prompt IDs and 95 forced predictions
  of the warm-up agreed on all 130 full-vocabulary hashes. The first
  free-running difference from tiled prefill also occurred with the
  Synapse control when the prompt IDs were passed through decode.

### Reproduce the paired check

Use the same local checkpoint, tokenizer, release kernels and prompt on
both runs. Build from the locked manifest. The examples assume the normal
SDK 1.24.2-481 library environment and a private firmware directory that
contains the stock images and the pinned Compact MME image.
`MME_SRAM_PATCH` is the [SDK override](https://github.com/Josephur/G2CFirm-SDK/blob/b7bba184506b1dc1ee097285f1058bb9c1f39050/crates/g2cf-exec/mme-sram.json).
`H6` points to the operator-provided 819,200-byte coefficient table with
SHA-256 `d63467032b7bd43b5c344eeaa798da73bd9843cde66a54d4c60c3cae7777c7a5`.
The two processes must each return success, including device teardown.
The directory named by `STATE` must be new for capture.

```bash
set -eu
umask 077
args=(--model "$MODEL" --kernels "$KERNELS" --precision bf16 --max-ctx 4096
      --chat --no-think --prompt-file "$PROMPT" --max-new 128
      --temperature 0 --sample-check --dump-tokens --verbose)
gaudi-card run --owner dev/q4-save --lease 30 --wait 240 -- \
  "$GAUDIUM" --no-comm-layer --busy-wait 50000 --mme-firmware "$IMAGE" \
  --generate "${args[@]}" --prefill tile=64 --ple-tier nvme \
  --q4-save-prefill "$STATE" 2>reference.log
gaudi-card run --owner dev/q4-resume --lease 30 --wait 240 -- \
  env SCAL_CFG_OVERRIDE_PATH="$MME_SRAM_PATCH" HABANA_SCAL_BIN_PATH="$FW_DIR" \
  "$GAUDIUM" --generate --q4-direct "$H6" "${args[@]}" \
  --q4-resume-prefill "$STATE" 2>direct.log
python3 tools/quality/check_direct.py --prompts 1 reference.log direct.log
```

Treat the directory and logs like private prompt data. The file contains
model activations. Its name and header bind the prompt IDs and the local
checkpoint file identities. The reader checks the version, exact extent,
SHA-256 and finite values before transferring state. It derives tensor
extents and addresses locally. It selects ping-pong parity by logical row
count, unpacks V rows in the attention kernel's order and zeros unfilled
slots. The checksum detects corruption. Only use trusted local captures.
A different checkpoint, duplicate export or missing prompt fails the run.

For a standalone prompt, omit `--q4-resume-prefill` and the Synapse process.
For performance runs also omit `--sample-check`. To isolate a trace, add
`--profile-steps 0-15:steps.tsv` to an untimed run with a new output path.
Use separate files per process. Direct profiling executes the selected
rows once so that tracing cannot advance recurrent state twice.

## Full vocabulary comparison

Tier A, 10:59–11:02 EST. A separate teacher-forced comparison used
native prefill on each backend, with no saved state. Tokenize each of
`tools/quality/data/prose.txt` and `tools/quality/data/code.rs` after
appending two newlines, take up to 1,024 tokens from each, and concatenate
in that order. This gives 700 + 1,024 IDs with the released tokenizer.
Take a 16-token prefix and score the other 1,708 positions, with
`--prompt-ids-file`, `--force-tokens-file`, `--max-new 1708`, `--no-eos`,
`--sample-check`, `--verbose`, and `--dump-tokens`. Omit chat formatting.
Compare both completed logs with the following command.

```bash
python3 tools/quality/check_direct.py --rows 1708 reference.log direct.log
```

Both engines produced mean NLL 1.293489, PPL 3.645483, top-1 accuracy
68.85% and the same 532 positions where greedy prediction differed from
the supplied token. The PPL ratio was 1.000000. SHA-256 matched on the
full 248,320-element BF16 row at **every** position, covering 424,130,560
logits. That also gives zero change in KL and NLL on these rows under
identical normalization. All 34,160 top-20 entries and all fork records
matched. The device and host predictions agreed at all 1,708 positions
on Direct-SCAL. With only the first token prefilled by Synapse and the
remaining 15 prefix tokens supplied via decode, the same 1,708 hashes
also matched. The forced token stream itself is insufficient evidence
because the evaluator chooses it in advance.

## Device timing and remaining gap

Tier A, 11:02–11:04 EST. Separate untimed `--profile-steps 0-15` runs
used the 173-token JSON request. Both produced the same 128 tokens as
their timed counterparts. The medians below refer to the 16 decode rows.
The two profilers have different coverage.

| Per row, ms | Synapse | Direct-SCAL |
|:--|--:|--:|
| First to last device marker | 7.467 | 21.681 |
| MME union | 4.389 | unavailable |
| TPC union | 1.913 | unavailable |
| MME and TPC overlap | 0.215 | unavailable |
| MME or TPC active | 6.087 | unavailable |
| All engines idle inside the row | 1.380 | unavailable |
| Gap to next row, 15 boundaries | 0.249 | unavailable |
| Sum of within-program marker intervals | unavailable | 12.718 |
| Sum of gaps between programs in one row | unavailable | 8.959 |

Synapse emitted 149,201 device events. Its all-engine idle time is
the complement of the merged engine intervals within each launch.
Its aggregate profiler window also includes inter-launch gaps.
Direct-SCAL used rank-zero QMAN markers at 50 MHz in 41 programs per
row. Each start follows the previous program's end. The 40 gaps include
host handoff and can include other ranks finishing. They do not measure
zero-engine time. No subtraction between the two idle definitions is
valid. Each reported column uses independent medians.

On the host the Direct-SCAL median sums per row were 4.517 ms of MME
setup (4.251 ms applying tables and 0.182 ms resetting), 13.416 ms
from submit to drain, and 4.075 ms checking completions. The graph used
3,722 completion increments. Each of the 40 layer programs had 16 routed
patches and no empty slots. The final program had no routed work.
The trace executed each selected row once. It excludes event readback
from the device interval. In the untraced matched run, summed doorbells
were about 0.002 ms per row.

Removing Synapse from the process did not establish a reduction in idle
time. Even the 12.718 ms inside program markers exceeds the stock row's
entire span. Reducing table switches and grouping dependent work must
retain producer waits, bounds checks, completion validation and output
agreement. None of the timings above establishes a serving speedup from
Direct-SCAL.

The kernel log contained no new accelerator fault, reset, RAZWI or ECC
error during the final sequence of paired, native and profiling runs.
