# Qwen4 BF16 gate and up projections on Direct-SCAL

**Scope.** One real decode activation, all eight active layer-0 experts, one
Gaudi 2 HL-225. This prototype can replay that projection without loading
`libSynapse.so`. Generation still uses Synapse. There is no Direct-SCAL token
rate, layer-to-layer handoff or measured reduction in full-step bubbles yet.

## Measurements

Tier A, December 12, 2026, Indianapolis (EST). The reference was Qwen4-35B-A3B
at Gaudium `3562dd64`, B=1, K=0, context 4,096, prefill tile 64, NVMe PLE,
BF16 dense weights, routed weights, head and KV, FP32 recurrent state, no
drafter or vision. The Wave reference used the V1 interface of the Stage-5 MME
image with caps `0xff`. Direct execution used stock images and the 48 MiB SRAM
configuration from [G2CFirm at 47989d3](https://github.com/Josephur/G2CFirm/tree/47989d3/crates/g2cf-exec).

A dedicated `--profile-steps 0-15:<file>` run on the 173-token JSON prompt
matched all 128 greedy output IDs from an uninstrumented run and the capture
process. The first decode step supplied the direct inputs. The trace contained
eight layer-0 W12 products per step and four MME events per product. From
first start through last end the group took 15.968 µs at step zero. Its median
over all 16 steps was 15.957 µs (15.361–17.031 µs). The MME union covered
the whole interval on every step. There was no idle gap inside this group to
remove.

| Measurement | Median | Clock and boundary |
|:--|--:|:--|
| Wave, first layer W12 | 15.957 µs | Device events, 16 different steps |
| Direct, serial | 179.474 µs | Host, eight publications and drains |
| Direct, batched | 43.794 µs | Host, one publication and drain |
| Direct repeat, serial | 180.896 µs | Host, eight publications and drains |
| Direct repeat, batched | 43.934 µs | Host, one publication and drain |

Each direct run alternated serial-first and batch-first for 31 paired trials.
Timings include the grant check on each publication, command buffer construction,
submission and observed completion. They exclude device startup, transposition,
weight and activation uploads, program preparation and output verification.
Batching improved this replay by about 4.1× over serial Direct-SCAL. Both direct
arms use the same resident operands. These clocks cannot establish a speedup
over Wave or isolate the gain from SRAM.

Each submission form started once with independently poisoned destinations.
All 8,192 BF16 values matched the captured Wave results bit for bit, with
unchanged guards and unused rows, before timing and after the timing loop.
The second process reproduced the result. The two runs use the same input.
They check neither other layers nor end-to-end direct token identity.

### Full-step reference

| Device span | MME | TPC | Compute union | Neither | All-engine idle | W12 across 40 layers | W3 across 40 layers |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 7.502 ms | 4.411 ms | 1.920 ms | 6.110 ms | 1.395 ms | 1.394 ms | 0.658 ms | 0.492 ms |

The trace medians cover embedding through the last compute event. Idle also
excludes DMA. Timed reference generation on five prompts after warm-up gave
123.25 decode tok/s, 108.84 wall tok/s, 8.11 ms/cycle, 1.00 token per step,
160.7 ms TTFT, 790.4 prefill tok/s and a 66.060 GiB HBM plan. The median
recorder signal gap was 0.565 ms. Estimated graph traffic was 6.904 GB/step,
851 GB/s or 34.73% of 2,450 GB/s. These numbers describe the complete Synapse
path only. The workloads were JSON, table, Rust, Python/math and prose, with
a 128-token cap, `--chat --no-think --temperature 0` and a 36-token warm-up.

## What runs directly

The capture process exposes the first layer's route IDs, gathered input and
gate/up output. After the first K=0 step completes, it checks that all eight
gathered rows match, validates eight distinct IDs and reads their actual
matrices in slot order. A new mode-0600 file contains tensor bytes, format
version and a SHA-256 checksum. It contains model weights and prompt-derived
data. Keep it private, outside the source tree, and delete it after replay.

The replay process checks size, version, checksum and finiteness before
opening the card. No device addresses or commands come from the file.
The process validates the pinned SDK, lease, stock configuration, cluster,
completion queues and allocations. The SRAM arena reserves 32 MiB for
eight K=2,048 by N=1,024 matrices, 2 MiB for input scratch and 8.03125 MiB
for guarded output tiles. Transposition preserves every BF16 bit. Only the
first input and output row of each product is live. Eight 4 KiB HBM pages
hold the programs, contexts and ECBs. Each page must match a fresh readback
before use. Each ordered barrier gets four MME contributions. The batch
waits for eight completion increments before readback or teardown.

## Reproduction

Use the pinned 1.24.2 SDK on Linux x86-64 with an exclusive queue that sets
`GAUDI_CARD_OWNER` and exposes its holder record under `GAUDI_CARDLOCK_DIR`.
Use a new private capture path. Obtain the full SRAM patch from the pinned
crate and leave firmware overrides unset for the second process. Run the
two commands in sequence, allowing the capture context to drain and exit.

```sh
gaudi-card run --owner dev/q4-capture --lease 30 --wait 240 -- \
  env GAUDIUM_Q4_CAPTURE_W12="$CAPTURE" gaudium --no-comm-layer --busy-wait 50000 \
  --mme-firmware "$IMAGE" --generate --model "$MODEL" --kernels "$KERNELS" \
  --precision bf16 --max-ctx 4096 --prefill tile=64 --ple-tier nvme \
  --chat --no-think --temperature 0 --prompt-file "$PROMPT" --max-new 128 --dump-tokens

gaudi-card run --owner dev/q4-replay --lease 30 --wait 240 -- \
  env SCAL_CFG_OVERRIDE_PATH="$FULL_SRAM_PATCH" gaudium --q4-direct-w12 "$CAPTURE"
```

The pinned descriptor constructor supports this contiguous K and N. A BF16
single-row Wave graph census found 1,235 GEMMs plus 20 batch GEMMs and
18 shape combinations. The 320 routed W12 products fit after transposition.
The W3 and shared down projections alone require 360 K=512, N=2,048 products.
A full executor needs additional audited shapes, the real TPC kernels and
their dependencies, cache and recurrent state updates, and an SRAM lifetime
plan across layers. The pinned runtime's standalone examples use fixed work
items. The implementation refuses unsupported capture configurations and
keeps replay separate from generation.
