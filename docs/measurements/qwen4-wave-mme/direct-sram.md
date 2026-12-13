# Qwen4 BF16 component checks on Direct-SCAL

See [full-model decode](direct-decode.md) for the opt-in engine, token checks,
end-to-end timings and deployment decision. The measurements here isolate
smaller operations on the way to that engine.

**Scope.** One real decode activation and all eight active layer-0 experts of
Qwen4-35B-A3B on one HL-225. The direct process runs the gate/up projections
(W12), SwiGLU, down projections (W3) and the weighted expert reduction without
loading `libSynapse.so`. Routing decisions, the shared expert result and
weights come from a separate Synapse capture.
A second replay checks dense projections across all 40 layers and FP32
attention products at each of the ten full-attention layers.
A third replay connects the injection projections and residual stream
across 40 layers. The attention, expert and low-rank branch results still
come from the capture. These replays measure only the named parts of one step.

## Mixed residual graph across 40 layers

Tier A, December 12, 2026, 07:18–07:20 EST. Two independent HL-225
leases used separate BF16 K=0 captures of the same 173-token JSON prompt
and the configuration in the full-step reference. Both Synapse captures
reproduced all 128 greedy reference IDs. The stock-SCAL replay ran with
`libSynapse.so` absent using the [public SDK at 5d93913](https://github.com/Josephur/G2CFirm-SDK/tree/5d9391387c3885bf352f43698f94265d3031d35c).

The session reserved one contiguous 70,340,165,120-byte HBM model range
and checked 1,427 BF16 and 50 FP32 bindings at live addresses. It also
reserved a 2 MiB capture buffer, a private 819,200-byte H6 table, 8 MiB of
command and code space, and 48 MiB SRAM. Only the hot weights were
populated in this replay. The [full-model run](direct-decode.md) streams
all weights into its own layout. Both reject a fragmented pool without
a contiguous model range.

All 45,626,368 bytes of hot parameters remained at their planned SRAM
addresses. Each produced row had separate guarded space within the
4,657,792-byte scratch region so it could be checked after drain.
The 80 injection matrices read the live normalized rows. The 80 fused
residual updates consumed their four-value results and produced both the
residual and normalized rows. Four standalone norms and 81 mixers brought
the total to 245 operations. The replay supplies external branch inputs
from HBM, including the break at the PLE sublayer. This is partial execution.

Each lease ran one warm-up and nine timed trials. Eight prepared graphs
ran in order with explicit dependencies inside each graph and a full drain
at each boundary. Each run matched all 1,509,696 BF16 values in 325
outputs after poisoning them. No host transfers occurred inside timing.
Input, weight, guard, command and completion checks passed. The driver
reported no new faults.

| Metric | First lease | Second lease |
|:--|--:|--:|
| H6 installation and readback, ms | 2.095 | 2.072 |
| Median host elapsed, µs | 2,125.886 | 2,125.165 |
| Median summed submit to drain, µs | 1,883.382 | 1,884.115 |

The independent 16-step Synapse trace measured a median 526.942 µs MME
union, 331.163 µs TPC union and 734.098 µs combined for these 245 nodes.
Removing those nodes shortened the all-engine union by 583.230 µs.
Attention and expert work interleaves with these nodes. Device activity
and direct host times have different boundaries. There is no demonstrated
speedup over Synapse here.

### Normalization regression

With the coefficient table installed but the small VLM mode clear, the
first four-stream norm mismatched all 8,192 BF16 values and produced
128 nonfinite values per stream. The [SDK fix](https://github.com/Josephur/G2CFirm-SDK/commit/554ac5c87d9540c81b5e4d53a5789940d46f97e4)
selects small VLM for authenticated H6 programs. Two isolated TPC replays
at 07:12 EST then matched all 1,509,376 BF16 values from 165 operations
each. The mixed replay above checks the mode during authentication and
again at launch. It adds 320 live MME results.

## Resident graph including the weighted sum

Tier A, December 12, 2026, 06:46–06:51 EST. Three exclusive HL-225 leases
used the same version 2 capture from the 173-token JSON prompt in the
full-step reference. The capture run matched all 128 greedy reference tokens.
The [SDK at b9dc7a7](https://github.com/Josephur/G2CFirm-SDK/tree/b9dc7a7b17ce4c4a47d466ab54a43638dd6e8cd5)
keeps the code, buffers and programs in one session. Eight W12 products
feed a packed SwiGLU. Eight W3 products read slices of its output and
feed one weighted sum with the shared branch. The joined graph has
18 nodes and 24 edges. The split control submits each of the four stages
separately through the same encoder with the same allocations.

The session reserves 48 MiB SRAM, 64 MiB user HBM and 2 MiB command
space. The first bank (32 MiB) moves between SRAM and HBM. W3 (16 MiB)
stays in HBM and intermediates stay in SRAM. After warm-up, each lease
rotated the four variants for 31 trials each. Each cell lists the three
independent medians in chronological order.

| W12 | Submissions | Host elapsed, µs | Summed submit to drain, µs |
|:--|--:|:--|:--|
| SRAM | 4 | 268.804 / 269.866 / 269.546 | 146.730 / 147.402 / 147.162 |
| SRAM | 1 | 145.308 / 146.240 / 145.729 | 113.598 / 114.469 / 114.119 |
| HBM | 4 | 273.714 / 274.775 / 274.916 | 151.649 / 152.363 / 152.321 |
| HBM | 1 | 150.298 / 150.989 / 150.367 | 118.687 / 119.238 / 118.617 |

Every trial matched 30,720 BF16 words across the three intermediates
and the final output. Guards, immutable inputs, command pages and
completion counts passed. There were no transfers in the timed interval.
Joining saved about 46% of host elapsed time with SRAM. The older
three-stage ordered lists below omit the reduction and use a different
encoder. Neither host metric measures the device clock.

For the corresponding Synapse nodes, the 16-step profile gives median
device span 42.208 µs, MME union 28.575 µs, TPC union 8.495 µs and
all-engine idle 4.122 µs. These are independent medians. Measuring the
direct graph on a common device clock remains necessary before claiming
a bubble or throughput improvement over Synapse.

## FP32 attention replay

Tier A, December 12, 2026, 06:03–06:04 EST. The [public SDK at 20b5c53](https://github.com/Josephur/G2CFirm-SDK/tree/20b5c53a1d61f6f79d17c6d501e0028134fa1e04)
incorporates the Rust changes from G2CFirm `8c3b33df`. A new BF16 B=1,
K=0 Synapse capture at context 4,096 reproduced all 128 greedy JSON
reference tokens. Each of two fresh Direct-SCAL leases then compared the
following raw FP32 words with the captured tensors.

| Operation | Nodes | Independent products | Words per replay | Mismatches, first / second |
|:--|--:|--:|--:|--:|
| Indexer scores | 10 | 10 | 40,960 | 0 / 0 |
| Gathered query × key | 10 | 20 | 348,160 | 0 / 0 |
| Probability × value | 10 | 20 | 40,960 | 0 / 0 |
| Total | 30 | 50 | 430,080 | 0 / 0 |

The indexer reads the captured HBM cache. The two gathered heads use
separate batch planes in SRAM. Indexer and key matrices use physical N × K
storage. Values use K × N. Each reduction uses the complete K extent with
one paired MME activation and direct FP32 output. Each command page drains
before reuse. The replay poisons the destination before each batch and
compares the complete scratch slab afterwards. All page, guard, HBM and
SRAM checks passed. The driver logged no new faults.

Each process also reproduced all 14,440 BF16 outputs and 320 router IDs.
The 172 matched placements took 3,154.138 and 3,195.953 µs in HBM versus
3,006.041 and 3,050.245 µs in SRAM using the timing method below. The
attention replays are correctness checks only. They inject captured inputs
to each node independently, including the softmax output and gathered KV.
They cannot establish generated token identity or throughput for direct decode.

## Checkpoint projections across the 40 layers

Tier A, December 12, 2026, Indianapolis (EST). The placement replay uses
the same BF16 K=0 model, JSON prompt, 4,096 context and driver as the
expert experiment. The capture matched all 128 greedy reference tokens.
The original capture saved the input and output rows of the selected products and the
40 sets of eight routed expert IDs. The separate Direct-SCAL process
reconstructs the step graph and reads the weights from the checkpoint.
No device address is deserialized.

The replay loads all 45,626,368 planned parameter bytes into the 48 MiB
SRAM arena, including the TPC parameters. It runs 80 HC injection
projections, 30 padded GDN BA products, 40 shared gates and 22 routers
directly from their reserved SRAM addresses. It runs the other 18 routers
from HBM. Each projection uses the actual planned input and output
addresses in the 4,657,792-byte scratch area. The host supplies the
corresponding captured activation before each independent product.
The TPC parameters are checked for integrity only.

The [Gaudi architecture overview](https://docs.habana.ai/en/latest/Gaudi_Overview/Gaudi_Architecture.html)
and Tier B `specs/gaudi2/mme.h` describe shared memory access and the MME
operand address fields. The binding checks permit exactly the SRAM span
reserved for each matrix. The existing checked HBM bindings provide the
control for the same packed matrix.

Two independent card leases matched all 14,440 BF16 output values and
320 expert IDs per replay. An independent host check selects eight IDs
from each router's 256 direct logits with the same tie order as Wave.
The check does not compute the route weights or publish them on device.
Scratch, guard bytes, command pages and immutable weights passed readback.
The driver recorded no new faults.

| Weight placement | Median sum, run 1 | Median sum, run 2 |
|:--|--:|--:|
| HBM | 3,163.656 µs | 3,142.906 µs |
| SRAM | 3,018.657 µs | 3,002.494 µs |
| Reduction | 4.58% | 4.47% |

The paired rows use one warm-up per placement per matrix. For each of
15 trial indices we sum the host submit-to-drain intervals of 172 separate
submissions, alternating the first placement by trial and matrix. The table
reports the median of those sums. Setup, uploads, poisoning, readback and
reference checks are excluded. Each submission starts with inverted output
bytes. The unpaired 18 routers run once and are excluded from timing.

The same 172 projections span a median 1,333.312 µs of MME activity
in the 16-step Synapse reference trace. Removing them from the recorded
all-engine union reduces that union by 358.454 µs. The other 18 routers
cover 63.447 µs, of which 0.517 µs is exposed. This overlap and the
individual Direct-SCAL drains preclude a throughput extrapolation.

## Eight expert chains versus three stages

Tier A, December 12, 2026, Indianapolis (EST). Same model, prompt, checkpoint
and precision as the original measurement below. The BF16 K=0 capture
reproduced the 128 reference tokens. Two fresh Direct-SCAL processes used
separate exclusive leases and the [public SDK snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/043adcce66e66b1cea8e54d5784e6b68c28dc041)
corresponding to G2CFirm `2594ffd5`. Both used stock images, one 48 MiB SRAM
arena and the same guarded output buffers. The 32 MiB W12 bank was resident
in either SRAM or HBM. W3 occupied 16 MiB in HBM. All intermediate rows
stayed in SRAM.

One schedule issues eight device-ordered MME → TPC → MME chains with a
completion per expert. The other batches all eight W12 products, launches
one eight-slot SwiGLU kernel, then batches all eight W3 products. It drains
between stages. The comparison changes both submission count and TPC work
distribution. Each process prefetched the kernel, warmed each arm once
and rotated the starting arm for 31 scored trials.

| Schedule and W12 placement | Host µs, run 1 | Host µs, run 2 | Submit to drain µs, run 1 | Submit to drain µs, run 2 |
|:--|--:|--:|--:|--:|
| Eight chains, SRAM | 229.179 | 228.356 | 173.590 | 175.166 |
| Eight chains, HBM | 237.233 | 236.292 | 182.229 | 183.501 |
| Three stages, SRAM | 113.497 | 113.027 | 92.126 | 92.335 |
| Three stages, HBM | 123.106 | 122.134 | 101.324 | 101.465 |

With W12 in SRAM, batching by stage reduced median submission-through-drain
time by 46.9% and 47.3% relative to the eight direct chains. Within the three-stage
schedule, SRAM reduced this interval by 9.1% and 9.0% relative to HBM.
All four columns report medians, separately for each process.

The host clock covers preparation, grant checks, submission and completion.
The inner clock sums the intervals from each submission until its observed
completion. Both exclude initial packing, uploads, verification and the
separate reduction check. Every trial began with poisoned destinations.
Each arm checked 8,192 W12, 4,096 SwiGLU and 16,384 W3 BF16 values against
Synapse. A separate fresh three-stage run fed W3 directly to the TPC
reduction with no intermediate readback or upload. The 2,048 combined
BF16 values matched. All guards, inputs, code and command pages passed
readback in both processes.

The corresponding Synapse device interval from the first W12 event to
the last W3 event had a median span of 35.504 µs across 16 steps. The
independent medians were 28.575 µs of expert MME activity, 2.895 µs of
SwiGLU TPC activity and 4.055 µs with no MME, TPC or DMA running.
This uses clipped event unions, including DMA carried in from a previous
step. Host submission times cannot establish a device speedup over this
reference. This experiment predates device timing for direct submissions.

### Prefetch before the eight-box replay

Tier A, December 13, 2026, 3:07–3:08 AM EST. In the original comparison
above, the staged SwiGLU launch relied on the one-box chain warm-up.
That run supplied no proof of instruction residency on the seven additional
workers in the eight-box launch. [Intel's TPC programming model](https://docs.habana.ai/en/latest/TPC/TPC_User_Guide/TPC_Programming_Model.html)
explains the division of an index space among TPCs. The Gaudi 2
`tpc_wd_ctxt_t` and `index_space_tensor_t` fields describe the first
worker and box geometry (Tier B, `gaudi2_arc_eng_packets.h`).

`--q4-direct-experts` now includes a fresh instruction prefetch and fence
in every eight-box program. The fixed one-box chains still warm up once.
A host regression checks the entire staged command page in both weight
placements. Before the fix the static program was 368 bytes. The checked
prefetch program is 512 bytes. The full Direct-SCAL decoder already requests
a prefetch for each TPC and uses a separate execution path.

With [SDK 7819b957](https://github.com/Josephur/G2CFirm-SDK/tree/7819b9578e797f264ce8bee33904e406dbc74a77),
a new BF16 K=0 Wave capture reproduced all 128 IDs of the 173-token
JSON prompt. Two independent stock-SCAL leases replayed the same capture
on one HL-225 with the same memory placements and 31 rotating trials
per arm. Use these medians for the corrected diagnostic.

| Schedule and W12 placement | Host µs, run 1 | Host µs, run 2 | Submit to drain µs, run 1 | Submit to drain µs, run 2 |
|:--|--:|--:|--:|--:|
| Eight chains, SRAM | 227.946 | 228.437 | 173.833 | 174.504 |
| Eight chains, HBM | 236.211 | 236.522 | 182.057 | 182.628 |
| Three stages, SRAM | 116.052 | 116.233 | 94.460 | 94.411 |
| Three stages, HBM | 124.789 | 124.338 | 103.308 | 103.008 |

Both runs matched all 8,192 gate/up, 4,096 SwiGLU and 16,384 down
BF16 values per arm and the 2,048-value reduction. Guards and immutable
inputs passed. We observed no new driver faults. The SDK revision also
changed since the earlier measurements, so the difference between tables
cannot isolate the cost of prefetch. These times cover one expert block.

### Rejected cross-layer experiment

An earlier development build continued after reduction to residual
normalization. The driver reported a TPC read error and PMMU fault at
`0x1000` while waiting for compute completion 1,627. The last completed
credit was 1,626. The driver terminated that process and reported a successful
automatic reset. No timing or correctness evidence from that run is used.

Disassembly showed special-function lookup instructions in both normalization
and the following gate. The runtime used in that experiment had no checked
coefficient table setup. Missing table setup is a hypothesis. The fault address alone cannot
identify the instruction. See [G2CFirm #19](https://github.com/Josephur/G2CFirm/issues/19),
the Tier B Gaudi 2 coefficient-table configuration interface and the
[TPC special functions](https://docs.habana.ai/en/latest/TPC/TPC_C_Language_Spec/Built_in_Special_Functions.html).
The expert replay accepts only the two audited, lookup-free instruction hashes
for SwiGLU and reduction. The separate residual replay requires verified
coefficient setup and authenticated programs with small VLM. The
subsequent capture and both limited replays completed without a new fault.

## Earlier W12-only SRAM and HBM comparison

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
The W12-only replay has no full-step device trace or token throughput measurement.

## Original SRAM measurement

Tier A, December 12, 2026, Indianapolis (EST). The reference was Qwen4-35B-A3B
at Gaudium `3562dd64`, B=1, K=0, context 4,096, prefill tile 64, NVMe PLE,
BF16 dense weights, routed weights, head and KV, FP32 recurrent state, no
drafter or vision. The Wave reference used the V1 interface of the Stage-5 MME
image with caps `0xff`. Direct execution used stock images and the 48 MiB SRAM
configuration from G2CFirm `47989d3`.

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

The capture process exposes the first layer's route IDs, slot positions,
router weights, shared expert result, gathered input and reference outputs.
After the first K=0 step completes, it checks that all eight gathered rows
match, validates eight distinct IDs and reads their actual matrices in
slot order. A new mode-0600 file contains tensor bytes, format
version and a SHA-256 checksum. It contains model weights and prompt-derived
data. Keep it private, outside the source tree, and delete it after replay.

The replay process checks size, version, checksum and finiteness before
opening the card. No device addresses or commands come from the file.
The process validates the pinned SDK, lease, stock configuration, cluster,
completion queues and allocations. Expert replay also verifies the SHA-384
digest of each kernel's instruction bytes before acquiring a context. Its
separate 16 KiB guarded SRAM region holds the slot map, router weights,
shared expert result and combined output. Only the three inputs are uploaded.

The earlier W12-only placement test used the G2CFirm crates at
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
crate, use the pinned Wave kernel objects from the reference build
and leave firmware overrides unset for the second process. Run the commands
in sequence, allowing the capture context to drain and exit.

```sh
gaudi-card run --owner dev/q4-capture --lease 30 --wait 240 -- \
  env GAUDIUM_Q4_CAPTURE_W12="$CAPTURE" gaudium --no-comm-layer --busy-wait 50000 \
  --mme-firmware "$IMAGE" --generate --model "$MODEL" --kernels "$KERNELS" \
  --precision bf16 --max-ctx 4096 --prefill tile=64 --ple-tier nvme \
  --chat --no-think --temperature 0 --prompt-file "$PROMPT" --max-new 128 --dump-tokens

gaudi-card run --owner dev/q4-replay --lease 30 --wait 240 -- \
  env SCAL_CFG_OVERRIDE_PATH="$FULL_SRAM_PATCH" \
  gaudium --q4-direct-experts "$CAPTURE" "$KERNELS"
```

Use `--q4-direct-dag "$CAPTURE" "$KERNELS"` in place of
`--q4-direct-experts "$CAPTURE" "$KERNELS"` to compare the resident
joined and split graphs in one process.

Use `--q4-direct-w12 "$CAPTURE"` instead for the W12-only measurement.
That command also accepts the original version 1 capture. Expert replay
requires a new version 2 capture. Delete the capture after the last replay.

### Reproduce the 40-layer projection check

Use the capture command above with `GAUDIUM_Q4_CAPTURE_HOT="$HOT_CAPTURE"`
in place of `GAUDIUM_Q4_CAPTURE_W12="$CAPTURE"`. Use a fresh private path
and the exact checkpoint used to generate the reference. Once that process
has drained, run the following under a separate lease.

```sh
gaudi-card run --owner dev/q4-hot --lease 30 --wait 240 -- \
  env SCAL_CFG_OVERRIDE_PATH="$FULL_SRAM_PATCH" \
  gaudium --q4-direct-hot "$HOT_CAPTURE" "$MODEL"
```

Version 3 adds the residual and mixer rows, for 54,464,024 private
bytes including KV and prompt-derived data. The MME-only projection
check also accepts version 2 (51,322,392 bytes) and version 1 (original
projection subset only).

To run the mixed residual graph, use version 3 and supply an authorized
private 819,200-byte H6 table from 1.24.2-481. The SDK checks its version,
length and digest before installation. Keep the table and capture private.

```sh
gaudi-card run --owner dev/q4-hc --lease 30 --wait 240 -- \
  env SCAL_CFG_OVERRIDE_PATH="$FULL_SRAM_PATCH" \
  gaudium --q4-direct-hc "$HOT_CAPTURE" "$MODEL" "$KERNELS" "$H6"
```

Delete the capture after the final replay.

## Offline projection and storage plan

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

The 40-layer replay uses this 48 MiB layout. Hot weights are selected in
a deterministic order. Generation uses a separate lifetime plan that keeps all
writes disjoint within each resident program.

| Reservation | Tensors | Bytes |
|:--|--:|--:|
| HC injection | 80 | 5,242,880 |
| Padded GDN BA | 30 | 15,728,640 |
| Norms and shared gates | 194 | 1,586,176 |
| Routers, layer order | 22 | 23,068,672 |
| Reused activation scratch | 4,436 | 4,657,792 |
| Unallocated | | 47,488 |
| Total | | 50,331,648 |

Of 1,235 GEMMs and 20 batch GEMMs, 1,225 source nodes have checked
BF16 tile plans. The 1,427 tiles include 640 routed products and 50 pairs of
512-wide products sharing a level and input. This includes W3, the PLE
projections and the vocabulary head. External PLE inputs have space from the
start of the step and logits live through readback. The layout splits wide
outputs along N and preserves complete K reductions. The tests instantiate
both engines' descriptors for every tile and check bit-preserving packing.
The count measures descriptor coverage only.

The storage planner binds a single checked HBM data allocation, starting
at a cache-line boundary. It expands the relative expert slots into full
banks and coalesces the 50 paired weights. The allocation excludes resident
parameters, the SRAM scratch rows, command rings, firmware controls and
prefill resources. The mixed residual replay reserves this full range.
The other replays allocate only their own subsets.

| HBM reservation | Aligned bytes |
|:--|--:|
| Packed weights and tables | 70,044,695,680 |
| KV caches | 96,993,280 |
| Recurrent state including 61 ping-pong pairs and checkpoints | 198,475,776 |
| Step inputs and outputs | 384 |
| Total | 70,340,165,120 |

Tests exchange every recurrent pair across both parity values, keep
checkpoints and KV fixed, and verify the two expert-bank offsets for all
eight slots in every layer against a single route snapshot.

The remaining 30 source matrix nodes have FP32 output and use 50 checked
products. This covers all 1,255 matrix nodes. The Synapse trace covers ten instances
of each shape per step. Exposed time measures how much the all-engine union
shrinks when that class is removed. It cannot predict a new schedule's latency.

| Batch | M | K | N | B transposed | Median union, µs | Median exposed, µs |
|--:|--:|--:|--:|:--|--:|--:|
| 1 | 4 | 128 | 1,024 | yes | 11.133 | 11.133 |
| 2 | 8 | 256 | 2,176 | yes | 23.242 | 23.242 |
| 2 | 8 | 2,176 | 256 | no | 24.933 | 24.933 |

The offline planner counts 691 other operations. Its projection-only
replays reject incomplete plans. The [generation backend](direct-decode.md)
uses 690 checked TPC launches per token, including one launch that combines
embedding and residual expansion. It also supplies producer-fenced routing,
cache and recurrent state updates, a greedy vocabulary head and a common
clock for publication boundaries.
