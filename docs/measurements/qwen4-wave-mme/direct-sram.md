# Qwen4 BF16 gate and up projections on Direct-SCAL

**Scope.** One real decode activation, all eight active layer-0 experts, one
Gaudi 2 HL-225. This prototype can replay that projection without loading
`libSynapse.so`. Generation still uses Synapse. There is no Direct-SCAL token
rate, layer-to-layer handoff or measured reduction in full-step bubbles yet.

## Paired SRAM and HBM comparison

Tier A on the same HL-225, December 12, 2026, Indianapolis (EST).
A fresh BF16 K=0 capture reproduced the original payload digest and all
128 output IDs of the JSON reference below. Two independent Direct-SCAL
processes replayed that capture under separate exclusive card leases.
Each process warmed up once, then rotated the first arm across 31 trials.
All three arms read the same input and used the same guarded SRAM
destinations. Only the placement of the 32 MiB weight bank differs
between the two batched arms. All 16 program pages and weight tiles
passed independent readback. The process poisoned the destinations
before **each** arm and checked all 8,192 BF16 results, unused rows and
guards afterward. Every check passed. The private capture was removed
after the second replay.

| Publication and weight placement | Host µs, run 1 | Host µs, run 2 | Submit to drain µs, run 1 | Submit to drain µs, run 2 |
|:--|--:|--:|--:|--:|
| Eight separate, SRAM | 181.236 | 182.149 | 129.035 | 129.328 |
| One batch, SRAM | 44.805 | 44.536 | 37.231 | 37.051 |
| One batch, HBM | 53.402 | 53.532 | 45.858 | 45.988 |

Medians are over 31 trials in each process. The host clock includes lease
validation, command preparation and completion. The inner clock starts
immediately before submission and ends on observed completion. In the
serial arm the inner clock sums eight such intervals per trial. Both
exclude one-time setup, poisoning and readback. SRAM won all 62 paired
batch submit intervals. It reduced median host time by 16.1% and 16.8%
versus HBM in the two runs. This is a placement benefit for one projection.
The 37 µs submit interval still includes submission and synchronization.
Comparing it directly to the 15.957 µs device interval below would mix clocks.
There is no complete direct device trace or token throughput measurement.

## Original SRAM measurement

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

## Full-step reference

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
completion queues and allocations. The paired test uses the G2CFirm crates at
`44437fa45deaa6ace04d1744fd5d73a56a126265`. The SRAM arena reserves 32 MiB for
eight K=2,048 by N=1,024 matrices, 2 MiB for input scratch and 8.03125 MiB
for guarded output tiles. Transposition preserves every BF16 bit. Only the
first input and output row of each product is live. The paired test allocates a
second 32 MiB bank in global HBM, separate from the sixteen 4 KiB pages
that hold programs, contexts and ECBs in shared HBM. Each page must match a fresh
readback before use. A batch must contain all eight verified jobs from one
placement in order. The two placements share the same input and outputs.
Each ordered barrier gets four MME contributions. The batch waits for eight
completion increments before readback or teardown.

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

## Whole-step plan and remaining work

From the Rust crate, run the following offline with the checkpoint metadata.
The TSV argument is optional. When supplied it needs the matching profiler
log at the same path with a `.log` suffix.

```sh
cargo run --locked --example q4_direct_plan -- "$MODEL/config.json" "$PROFILE_TSV"
cargo test --locked --example q4_direct_plan
```

The planner builds the real B=1, K=0 BF16 Wave graph, indexes data and
explicit dependencies, and assigns 3,466 source nodes to 1,003 dependency
levels, including 1,520 logical views. Contiguous views share storage.
Repeated expansion needs distinct storage. A block lives until the last
reader of any alias finishes. This includes all 40 layers and their
activation handoffs. The planner refuses explicit execution orders that
it cannot preserve.

The following is an offline 48 MiB layout independent of the one-projection
test. Hot weights are selected in a deterministic order. This proves capacity
for this schedule. The selections have yet to be tested for full-step speed.

| Reservation | Tensors | Bytes |
|:--|--:|--:|
| HC injection | 80 | 5,242,880 |
| Padded GDN BA | 30 | 15,728,640 |
| Norms and shared gates | 194 | 1,586,176 |
| Routers, layer order | 22 | 23,068,672 |
| Reused activation scratch | 4,434 | 4,657,792 |
| Unallocated | | 47,488 |
| Total | | 50,331,648 |

Of 1,235 GEMMs and 20 batch GEMMs, 460 source nodes can be represented as
810 checked K=2,048, N=1,024 tiles. Of these tiles, 440 split wide outputs
along N, 50 combine pairs of 512-wide outputs sharing an input and level,
and 320 are routed gate/up products. The packing tests preserve BF16 bits
and column order without splitting a dot product. Host tests construct both
engines' descriptors for each tile. A routed tile needs a validated expert
selection. Partial schedules fail the completeness check before execution.

The same 16-step reference trace shows which missing shapes matter.
Exposed time is the reduction in the measured all-engine union when the
events of that class are removed. This measures overlap in the reference
and cannot predict a new schedule's latency.

| M=1 BF16 matrix | Products per step | Median union, µs | Median exposed, µs |
|:--|--:|--:|--:|
| K=512 N=2,048 | 360 | 568.111 | 500.846 |
| K=8,192 N=256 | 81 | 498.941 | 498.941 |
| K=2,048 N=248,320 | 1 | 433.793 | 433.793 |
| K=4,096 N=2,048 | 40 | 352.522 | 352.522 |

Full direct execution still lacks 795 matrix nodes and 691 other operations.
The pinned MME constructor has fixed K and N. The TPC interface authenticates
one fixed copy program. See [additional geometry](https://github.com/Josephur/G2CFirm/issues/9)
and [dependent TPC execution](https://github.com/Josephur/G2CFirm/issues/10).
After these interfaces are available the engine still needs actual kernel
bindings, route publication, dependencies, cache and recurrent state updates,
sampling and full-step silicon verification. Generation stays on Synapse.
