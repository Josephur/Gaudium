# G2R1 completion reports and scheduling in Qwen4 Direct-SCAL

On one HL-225, grouping consecutive TPC work and reading guarded
completion reports cut the BF16 K=0 step from **14.992 to 13.086 ms**.
The release build delivered **76.42 decode and 41.14 wall tok/s**.
TPC grouping alone reached **73.25 and 39.38 tok/s** with the original
Compact image. Both remain experimental CLI options.
[Wave MME stayed at 129.95 decode tok/s](direct-wave-control.md)
on this build and remains faster for serving.

## What changed

This comparison uses the public [G2CFirm SDK at 81edf623](https://github.com/Josephur/G2CFirm-SDK/tree/81edf6239e58af82d4c4b1b59ecf1cadd0260c73),
exported from G2CFirm `a52708d8f9833d4db4f4e29203a147c11eeed569`.
Both state parities share the [same model and storage plan](direct-groups.md).
The production Wave MME path and the default standalone CLI policy stay
unchanged. Only `--generate --q4-direct` accepts the new switches.

| Staged `eng_g2cf_mme.bin` | Required caps on both cores | SHA-256 |
|:--|:--|:--|
| Original Compact | `0x1ff` | `ea2502fe92eb28deb6eb275d5452bf463209eed1b05de97644c40f94a73a2269` |
| Sequential G2R1 | `0x3ff` | `645661f15496ea5d652f0845f41354b6336c33255eb4c684fb3a76c38275585c` |
| Paired G2R1 | `0x3ff` | `31d2ed263eed0dcb50c8677b93abf11983bd559a4ffc27a0ddf2a50fdda25a8f` |

The image selects how the MME firmware reads the initial static and
dynamic command lists. The reader selects how Gaudium checks completion.

* Without `--q4-direct-g2r1`, the original Compact opener and its
  [parallel MMIO reader](direct-readback.md) retain the serial startup
  fallback on a healthy owner.
* `--q4-direct-g2r1 parallel` requires a G2R1 image, both live ABI 1 cores,
  both report ports and two available CPUs. It disables reports before
  enabling parallel MMIO.
* `--q4-direct-g2r1 reports` opens the same checked owner, disables the
  helper, and enables reports. The SDK initializes guarded storage and
  cross-checks a probe against MMIO. This costs one TX and two RX
  completions once. Each drained window adds one RX for both 128-byte
  control blocks, including the stock head. Neither explicit mode retries
  a failed check using a different reader.

The two body programs still cover 20 layers each. Both parities retain
the same dependency edges, authenticated kernels, H6 owner, routing
publication fences, cursor reset and final stock head. Every window must
fit below the 128-credit limit. Each ARC must account for 320 routed
patches in each body with no skips, plus 388, 385 and 64 passthrough
descriptors in body 0, body 1 and head respectively. Program readback,
SOB checks, output validation and teardown run with every policy.

## Reader and image comparison

Tier A, December 12, 2026, 10:48–11:07 PM EST. One HL-225, 12 available
CPUs, Qwen4-35B-A3B, B=1, greedy K=0, AL=1, no drafter, context 4,096
with 128 positions reserved. Dense weights, experts, prediction head
and KV use BF16. Recurrent state uses FP32. PLE is host-backed.
Each process used an exclusive card lease, a private firmware directory
and the same `mme-sram.json`. The SDK preflight accepted the expected
image family and rejected the other opener. The decoder reported no
`libSynapse.so` in the process.

Gaudium placed 20,485,632 hot bytes and 29,845,760 scratch bytes in
48 MiB SRAM, leaving 256 bytes. It used 70,365,305,856 bytes of model
and state storage in a 70,365,306,880-byte HBM allocation. The SDK also
reserved 3,964,928 private bytes, 50,343,936 shared bytes and 8 MiB of
staging space.

We held the two `prepare_windowed` bodies and the `prepare_grouped`
head fixed. We ran the five rows below in order, then in reverse,
each in a fresh process. Each process ran the [six prompts](mme-v2.md#method)
twice, with chat formatting, thinking disabled and 128 tokens maximum.
Each request started from a fresh state. All timings here exclude
tracing, forced tokens, host rescoring and restored prefixes.

The tables give medians over the ten non-warm-up requests from the
second passes. Wall rate includes prompt time and the first output
token. Load time, 48.8–72.9 s, is separate. Effective GB/s counts
6.904 logical GB per predicted token, including SRAM hits. Peak share
uses 2,450 GB/s. There is no physical HBM counter in this estimate.

| Image and reader | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | GB/s | Peak |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Original, parallel | 66.63 | 35.79 | 15.008 | 1,669.8 | 69.36 | 460.1 | 18.78% |
| Sequential, parallel | 66.78 | 35.89 | 14.974 | 1,665.3 | 69.66 | 461.1 | 18.82% |
| Paired, parallel | 66.75 | 35.79 | 14.982 | 1,672.2 | 69.45 | 460.9 | 18.81% |
| Paired, reports | 69.81 | 37.46 | 14.324 | 1,593.9 | 72.78 | 482.0 | 19.67% |
| Sequential, reports | 69.70 | 37.44 | 14.348 | 1,596.5 | 72.66 | 481.2 | 19.64% |

To compare rates below, we sum tokens and times before dividing. Wins
count matched prompt pairs in decode and wall order. Each pair uses
the same pass number and input position.

| Change | Warm decode | Warm wall | Wins out of 10 | Both passes decode | Both passes wall | Wins out of 20 |
|:--|--:|--:|:--|--:|--:|:--|
| Paired vs sequential with parallel MMIO | −0.12% | −0.16% | 3, 4 | −0.05% | −0.12% | 10, 9 |
| Paired vs sequential with reports | +0.21% | +0.23% | 9, 9 | +0.15% | +0.15% | 18, 18 |
| Reports vs parallel MMIO on sequential | +4.30% | +4.28% | 10, 10 | +4.42% | +4.39% | 20, 20 |
| Reports vs parallel MMIO on paired | +4.65% | +4.68% | 10, 10 | +4.63% | +4.67% | 20, 20 |
| Paired reports vs original | +4.76% | +4.78% | 10, 10 | +8.55% | +8.16% | 20, 20 |

The first original session varied from 54.66 to 60.01 decode tok/s
during its first five scored prompts, then 66.46 to 66.73 on repeat.
That slow first pass inflates the two-pass gain against the original.
The cleaner comparison is the reader swap on each fixed image. Paired
command reads alone gave little benefit here. All 14,600 generated
IDs matched, including the warm-ups.

## Cumulative scheduling passes

Tier A, December 12, 2026, 11:07–11:25 PM EST. A second series of eight
fresh leases held the paired image, guarded reports, input sequence and
grouped prediction head constant. Only the body preparation changed.
The rows give the first run order, followed by the reverse order.
All 11,680 generated IDs agreed with the reader comparison. Load time
ranged from 49.1 to 61.3 s.

| `--q4-direct-plan` | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | GB/s | Peak |
|:--|--:|--:|--:|--:|--:|--:|--:|
| windowed | 69.85 | 37.52 | 14.317 | 1,593.2 | 72.81 | 482.3 | 19.68% |
| fused | 69.86 | 37.53 | 14.315 | 1,592.7 | 72.83 | 482.3 | 19.69% |
| tpc-trains | 76.43 | 41.12 | 13.084 | 1,450.9 | 79.95 | 527.7 | 21.54% |
| independent | 76.38 | 41.08 | 13.092 | 1,453.0 | 79.83 | 527.4 | 21.53% |

The four selectors call `prepare_windowed`, `prepare_fused`,
`prepare_tpc_trains` and `prepare_independent` respectively. Each of
the last three includes the earlier passes. TPC trains saved 1.23 ms
per step compared with windowed execution. Aggregate warm decode and
wall rates rose 9.42% and 9.63%. Across both passes, the gains were
9.42% and 9.65%, with 20 of 20 matched wins on each metric.
Adding independent pairs changed warm throughput by −0.07% and −0.13%.

Both state parities produced the same schedules. The head always uses
`prepare_grouped`, 75 command pages, one 75-credit window and final
MME/TPC SOB values 6/48. Counts below are for one parity. Totals include
both parities for resident command pages, one parity for execution and
one shared head.

| Body schedule | Group | Nodes | Fused chains | TPC train lengths × count | Independent pairs | Windows | Credits | Pages | MME/TPC SOB |
|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|
| Windowed or fused | 0 | 755 | 0 | None | 0 | 14 | 1,644 | 1,664 | 432/8,328 |
| Windowed or fused | 1 | 745 | 0 | None | 0 | 13 | 1,620 | 1,640 | 430/8,160 |
| TPC trains or independent | 0 | 755 | 0 | 2×51, 3×5, 4×15, 5×1 | 0 | 11 | 1,314 | 1,350 | 432/5,688 |
| TPC trains or independent | 1 | 745 | 0 | 2×50, 3×5, 4×15 | 0 | 11 | 1,305 | 1,340 | 430/5,640 |

The 142 trains grouped 357 TPC nodes. Per-token execution fell from
28 windows and 3,340 increments to 23 and 2,695 including the reset.
Resident command storage fell from 6,683 to 5,455 pages. Restoring a
saved prefix adds a normalization page. The exact window increments
for the two bodies were as follows.

| Schedule | Group | Window increments in order |
|:--|--:|:--|
| Windowed or fused | 0 | 126, 126, 127, 126, 127, 127, 126, 122, 126, 125, 127, 126, 127, 6 |
| Windowed or fused | 1 | 126, 127, 127, 127, 126, 127, 127, 127, 127, 124, 127, 126, 102 |
| TPC trains or independent | 0 | 126, 127, 127, 126, 127, 125, 125, 126, 127, 125, 53 |
| TPC trains or independent | 1 | 127, 126, 127, 127, 125, 126, 127, 125, 125, 126, 44 |

### Why the other passes found no work

An offline inspection of the checked graph on both parities found 80
adjacent ordinary BF16 GEMM → TPC → GEMM triples in each body. In 40,
the single TPC result feeds **two** GEMMs. In the other 40, two adjacent
8,192-byte slices feed one 16,384-byte TPC input. Neither shape has
the single producer and consumer required for a fused triple at this
SDK revision. Reductions and FP32 products also use other contracts.

The current [dependency construction](../../../gaudium/src/engine/qwen4/direct/resident.rs)
groups consecutive ordinary projections and orders each TPC or Compact
operation separately. All 352 and 349 adjacent ordinary matrix/TPC
boundaries in groups 0 and 1 had explicit edges. We retained all of
them. The `fused` and `independent` controls isolate those passes and
make zero hits visible under `--verbose`.

Across both bodies, 563 ordinary single-tile products did have a
common predecessor with adjacent matrix work. Both parities had the
same 100 pairs, one triple, 40 runs of four and 40 runs of five. These
counts exclude reductions, routed trains and the shared head. Twenty
pairs wrote FP32 results. Each read disjoint halves of a TPC output.
Every run of four or five started with a control dependency, followed
by three or four readers of the same complete BF16 output. These are
possible opportunities for batching matrix work under the original
dependencies.

## Release check with both image families

Tier A, December 12, 2026, 11:27–11:44 PM EST. After the first two
series, we moved reader setup into the decoder and bound the graph
before preparing programs. We rebuilt in release mode and repeated the
two useful schedules on both image families. The kernel set, weight
placement, graph dependencies, warm-up and timing procedure were
unchanged. We ran the four rows in order and in reverse, one fresh
lease each. Loading took 43.1–47.3 seconds.

| Image and body schedule | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | GB/s | Peak |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Original, windowed | 66.70 | 35.80 | 14.992 | 1,670.7 | 69.49 | 460.5 | 18.80% |
| Original, TPC trains | 73.25 | 39.38 | 13.652 | 1,515.1 | 76.56 | 505.8 | 20.64% |
| Paired reports, windowed | 69.84 | 37.49 | 14.319 | 1,596.0 | 72.68 | 482.2 | 19.68% |
| Paired reports, TPC trains | 76.42 | 41.14 | 13.086 | 1,449.3 | 80.04 | 527.6 | 21.54% |

TPC grouping alone improved total warm decode and wall throughput on
the original image by **9.80% and 10.06%**. With TPC grouping held
fixed, moving from original parallel MMIO to paired G2R1 reports added
**4.40% and 4.42%**. The combined changes gained **14.62% and 14.92%**
over the original windowed decoder. Including both passes gave 14.63%
and 14.91%. All 20 paired comparisons favored the combined changes on
both metrics.

All eight release runs matched all 1,460 IDs each. The three series
together checked 37,960 IDs across 26 separate processes. These include
the repeated warm-up prompts. The [matched Wave runs](direct-wave-control.md)
compare native tiled prompting and the same one-row input schedule
used by Direct-SCAL.

## Where the time went

The ordinary release logs include a per-request average of the summed
`submit_to_drain` and `doorbell` durations for the three resident
programs. These are medians over the same ten warm requests. The
doorbell column uses microseconds.

| Image and body schedule | Submit to drain, ms/step | Doorbells, µs/step |
|:--|--:|--:|
| Original, windowed | 12.442 | 1.79 |
| Original, TPC trains | 11.418 | 1.36 |
| Paired reports, windowed | 12.411 | 1.44 |
| Paired reports, TPC trains | 11.388 | 1.24 |

TPC trains saved about **1.024 ms** in submission through drain on
either image. By comparison, switching the firmware between sequential
and paired reads saved 0.020 ms with parallel MMIO and 0.025 ms with
reports in the first series. Doorbells cost under 2 µs per step in
every warm comparison. The useful gains came from grouping TPC work
and shortening completion checks.

### Device markers and host phases

Tier A, December 13, 2026, 12:07–12:26 AM EST for the first eight
configurations. We ran the 173-token JSON prompt with
`--profile-steps 0-15` separately from throughput tests. Entries give
the **forward / reverse** lease medians in ms per row. We summed the
three programs in each row before taking a median over 16 rows. The
row-to-row gap uses the 15 adjacent pairs. Each marked row ran once.

The first five rows use windowed bodies. The next three use the same
paired reports reader with different cumulative schedules. The original
image with TPC trains was checked separately in two fresh leases.
Every run generated the same 128 IDs as the unmarked run.

| Configuration | Marker span | Between programs | Between rows | Submit to drain | Checks | MME readback |
|:--|--:|--:|--:|--:|--:|--:|
| Original, parallel | 14.414 / 14.334 | 0.471 / 0.461 | 0.860 / 0.855 | 12.466 / 12.441 | 1.734 / 1.681 | 1.420 / 1.370 |
| Sequential, parallel | 14.436 / 14.333 | 0.470 / 0.462 | 0.851 / 0.841 | 12.443 / 12.444 | 1.785 / 1.682 | 1.474 / 1.369 |
| Paired, parallel | 14.312 / 14.310 | 0.462 / 0.462 | 0.855 / 0.859 | 12.419 / 12.417 | 1.679 / 1.679 | 1.367 / 1.368 |
| Paired, reports | 13.714 / 13.700 | 0.402 / 0.402 | 0.808 / 0.803 | 12.416 / 12.410 | 1.057 / 1.051 | 0.730 / 0.722 |
| Sequential, reports | 13.735 / 13.739 | 0.403 / 0.404 | 0.805 / 0.819 | 12.444 / 12.450 | 1.053 / 1.048 | 0.727 / 0.721 |
| Paired reports, fused | 13.702 / 13.713 | 0.403 / 0.404 | 0.809 / 0.816 | 12.410 / 12.417 | 1.046 / 1.053 | 0.721 / 0.727 |
| Paired reports, TPC trains | 12.484 / 12.478 | 0.391 / 0.390 | 0.770 / 0.772 | 11.391 / 11.383 | 0.864 / 0.867 | 0.590 / 0.592 |
| Paired reports, independent | 12.491 / 12.502 | 0.392 / 0.395 | 0.780 / 0.788 | 11.395 / 11.403 | 0.866 / 0.867 | 0.593 / 0.594 |
| Original, TPC trains | 13.001 / 13.005 | 0.451 / 0.452 | 0.805 / 0.803 | 11.411 / 11.413 | 1.389 / 1.390 | 1.127 / 1.128 |

The first-to-last rank-zero QMAN span includes the two inter-program
gaps, waits and intermediate drains. The gap to the next row also
includes trace handling. The host phases overlap that span. MME readback
is part of checks. With reports the SDK charges concurrent SOB work
separately. Adding these columns would double count work.

On the paired image, reports cut total completion checks by
**0.622 / 0.627 ms** with the same windowed schedule. Trains saved
another **0.193 / 0.185 ms** in checks and **1.025 / 1.027 ms** in
submission through drain. MME setup remained around 0.62 ms including
roughly 0.36 ms applying tables and 0.18 ms resetting the cursor. Each
row included exactly one reset at the start of the first body.

For comparison the [earlier Synapse device trace](direct-decode.md#device-timing-and-remaining-gap)
reported 7.467 ms per row, 4.389 ms MME, 1.913 ms TPC, 6.087 ms with
at least one active engine, 1.380 ms idle and a 0.249 ms gap before the
next row. We cannot infer equivalent engine occupancy or zero-engine
idle time from the Direct-SCAL markers.

### Per-worker intervals

For a separate diagnostic we replaced each selected row's
`run_sequence_traced` call with a single
[`run_sequence_queues`](https://github.com/Josephur/G2CFirm-SDK/blob/81edf6239e58af82d4c4b1b59ecf1cadd0260c73/crates/g2cf-exec/src/runtime/dag/session/sequence/queues.rs)
call. The normal decoder consumed the returned program reports. The
[earlier diagnostic](direct-groups.md#per-worker-diagnostic) describes
the 50 MHz coverage calculation. Each pair below gives the medians in
ms per row for 16 rows in separate forward and reverse leases. The
trace used the same JSON prompt, both state parities and the same
checked kernels. The spans include queue waits and workers without
data. Time outside both groups includes unmarked control work.

| Configuration | Extra pages | Intervals/row | First to last | MME queues | TPC queues | Both | Either | Outside both |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Original, windowed | 2,257 | 18,314 | 15.429 / 15.428 | 6.631 / 6.632 | 9.873 / 9.872 | 4.311 / 4.311 | 12.193 / 12.193 | 3.238 / 3.234 |
| Original, TPC trains | 1,827 | 13,154 | 13.960 / 13.963 | 7.550 / 7.549 | 9.367 / 9.367 | 5.189 / 5.191 | 11.726 / 11.725 | 2.228 / 2.237 |
| Paired reports, windowed | 2,257 | 18,314 | 14.854 / 14.834 | 6.642 / 6.638 | 9.851 / 9.849 | 4.305 / 4.303 | 12.187 / 12.184 | 2.665 / 2.648 |
| Paired reports, TPC trains | 1,827 | 13,154 | 13.473 / 13.464 | 7.558 / 7.558 | 9.343 / 9.344 | 5.189 / 5.190 | 11.711 / 11.712 | 1.762 / 1.746 |

All eight diagnostic runs matched the 128 reference IDs. The apparent
increase in the MME queue union with trains includes time waiting on
other work. A whole TPC train has one interval per rank. Grouping
reduced the interval count by 5,160 per row, so these spans describe
instrumented schedules only. Use the unmarked release comparison
above for throughput.

## Admission and quality

The SDK preflight accepted each privately staged image with its
designated opener and rejected it with the other. We also tried both
wrong combinations in the release CLI. Both stopped on the image
digest before generation. With only one CPU available, explicitly
requesting parallel G2R1 stopped with a two-CPU requirement. Sixteen
offline CLI cases rejected unsupported precision, speculation,
missing Direct-SCAL selection, invalid values or duplicates before
model access.

Under the same one-CPU affinity constraint, the original Compact
opener selected serial MMIO while paired G2R1 reports needed no
helper. Both ran the JSON trace with windowed bodies, 16 rows and
3,340 credits per row. All 128 generated tokens agreed. Median
readback was 2.209 ms with serial MMIO and 0.728 ms with reports.
The rank-zero spans were 15.145 and 13.714 ms respectively.

All nine configurations above matched the same Synapse
[teacher-forced reference](direct-decode.md#full-vocabulary-comparison)
over 1,708 positions. Each run compared SHA-256 for every complete
248,320-entry BF16 logit row, covering **424,130,560 logits**. All
top-20 entries and 532 deviations from the forced text matched the
reference. The device's argmax agreed with all host rescores. Mean NLL
was 1.293489, PPL 3.645483, PPL ratio 1.000000 and top-1 agreement
with the supplied text 68.85%. Identical logits imply zero KL and
zero NLL change for those rows under identical normalization.

### Fresh and restored prompts

We checked the default, original image with TPC trains and paired
reports with TPC trains in separate leases. All three reproduced the
[original precision and prompt-order results](direct-readback.md#why-fresh-prompt-completions-can-differ).

* Each restored the same tiled Wave MME states. All 735 greedy IDs from
  the six timing prompts and 162 IDs from the seven additional prompts
  matched the tiled reference.
* With independent single-row prompt processing, each matched all 730
  timing IDs and 164 additional IDs from the one-row Synapse reference.
  All 164 additional predictions agreed with host rescoring. The checks
  recovered all passkeys at approximately 10%, 50% and 90% depth with
  3,792, 3,805 and 3,780 prompt tokens.
* These seven checks cover a fraction, a JSON object, a tool call,
  a Python function and the three passkeys. All returned the correct
  values. Only the JSON, Python and 90% retrieval answers followed the
  requested formatting exactly on the single-row path. The model
  explained the fraction, fenced the tool call and bolded the first
  two passkeys. These were also present in the single-row reference.

Prefill still matters. Five of six timing continuations and one of
seven additional continuations differ between independent single-row
and tiled prefill. The latter difference is bold around the first
passkey. A change of reader or schedule introduced no new differences.

### Fresh full-vocabulary check

On December 13 we also scored the six timing prompts and seven
additional prompts from scratch with the release library. The two
drivers used the same 12,324 input IDs and 894 continuation IDs.
The Wave driver consumed the first ID as prompt, then the remaining
prompt IDs and the continuation in the K=0 loop. The Direct driver
consumed the entire prompt one row at a time before scoring the same
continuation. We compared only the output positions after aligning the
two streams. These untimed checks used `--sample-check` and the
full-row SHA-256 emitted by verbose teacher forcing.

All 894 full BF16 vocabulary rows matched Wave in each of the four
release configurations, **221,998,080 logits per configuration**.
All top-20 records matched. Neither engine diverged from greedy
generation on a continuation token. Direct had zero host argmax
mismatches. The input positions may disagree with the forced prompt,
as expected.

During the original windowed run the supervising shell exited.
The queue held its lease through device release. We verified the
engine's zero exit status separately, checked firmware admission on both ARCs
and every output row, and confirmed that the process, device context
and temporary staging were gone before resuming. No timed results
come from this run.

### Initializing private Compact routes

Each of the two body programs owns a 5,120-byte allocation for each
state parity. TPC publishers overwrite only two eight-word slices per
layer. The stock words in between must stay zero. The
[SDK checks them when preparing a program](https://github.com/Josephur/G2CFirm-SDK/blob/81edf6239e58af82d4c4b1b59ecf1cadd0260c73/crates/g2cf-exec/src/runtime/dag/session.rs#L1964-L1971).
Gaudium now initializes each allocation at load and checks every byte
by readback, including the unused tail. This costs four uploads and
four downloads at setup, 20,480 bytes in each direction. It adds no
transfer inside generation. The stock prediction head uses no routes.

Tier A, December 13, 2026, 4:40–4:47 AM EST. We tested the original
Compact image with the default windowed schedule and the paired G2R1
image with reports and TPC trains on one HL-225. A diagnostic build
wrote `0xa5` to every byte on even parity and `0x5a` on odd parity,
then verified the pattern on the device. The normal initialization
path cleared all four allocations. An independent download confirmed
every byte was zero before preparation. The fixture never submitted a
graph using the test pattern.

We repeated both configurations with the release build, without the
extra writes or reads. All four runs matched the same one-row Wave
reference on 1,708 full BF16 vocabulary rows per run, all top-20 lists
and all 532 fork checks. Mean NLL was 1.293489 and PPL was 3.645483.
Host argmax disagreed on zero rows. No kernel driver fault was logged.

## Reproduce

Use the [Direct-SCAL prerequisites](direct-decode.md#reproduce-the-paired-check)
and the matching public SDK revision. Keep images, H6 coefficients, logs
and activations private. In each process use a fresh private `FW_DIR`
with the selected file named `eng_g2cf_mme.bin` and links to the other
stock images. Verify the SHA-256 before staging. Do not replace the
system image. The sequential and paired G2R1 builds have identical live
capabilities, so keep the digest with the run record.

Set `PROMPTS` to a Bash array containing the six input paths in the
[measurement order](mme-v2.md#method). The example runs one paired
reports trial with TPC trains. For the original image omit the reader
option. For sequential vs paired keep the reader fixed and change only
the image. Use the same kernels, H6 and `mme-sram.json` in every lease.

```bash
set -euo pipefail
umask 077
args=(--generate --model "$MODEL" --kernels "$KERNELS" --q4-direct "$H6"
      --precision bf16 --max-ctx 4096 --max-new 128 --temperature 0
      --chat --no-think --verbose --dump-tokens)
reader=(--q4-direct-g2r1 reports)
plan=(--q4-direct-plan tpc-trains)
inputs=(--prompt-file "${PROMPTS[0]}")
for p in "${PROMPTS[@]:1}" "${PROMPTS[@]}"; do
    inputs+=(--also-prompt-file "$p")
done
gaudi-card run --owner dev/q4-comparison --lease 30 --wait 2400 -- \
  env SCAL_CFG_OVERRIDE_PATH="$MME_SRAM_PATCH" HABANA_SCAL_BIN_PATH="$FW_DIR" \
  "$GAUDIUM" "${args[@]}" "${reader[@]}" "${plan[@]}" "${inputs[@]}" \
  >"$LOG.stdout" 2>"$LOG.stderr"
grep '^MME 31/32 G2M1 ABI 1 caps=' "$LOG.stdout" >"$LOG"
cat "$LOG.stderr" >>"$LOG"
```

Keep the streams separate during generation. The SDK prints its core
check on stdout alongside generated text. The CLI writes timings and
token IDs on stderr. Merging live streams can insert generated text
into a counter value. The two final commands copy the core check and
the CLI records into a fresh log after the process exits.

Check all four exit statuses, hashes and prompt files independently.
The [offline comparison](../../../tools/bench/q4_direct_pair.py) takes
two fresh runs per configuration in forward then reverse order. It
verifies reader policy, capabilities, both program parities, command
page totals, the shared head, request lengths, output IDs and unit-step
acceptance. Its JSON includes train lengths, fusion and pair counts,
per-window increments, SOB targets, submit-to-drain and doorbell times
and both repeat and two-pass summaries.
For a separate trace, replace the input arguments with
`--prompt-file "${PROMPTS[1]}" --profile-steps "0-15:$TRACE"` and use
a new output path. A profile call executes the row once.

```bash
python3 tools/bench/q4_direct_pair.py A1.log B1.log B2.log A2.log
python3 tools/bench/q4_direct_profile.py --rows 16 "$TRACE"
```
