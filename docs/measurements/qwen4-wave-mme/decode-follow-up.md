# Qwen4 Wave MME decode follow-up

Measurements were taken on December 11, 2026 (Indianapolis time, EST). The controls use the merged #377 tree at `9194e700`. Silicon timings and output IDs are direct measurements (tier A). The experiments ran on one Gaudi 2 with the existing Wave MME firmware (ABI v1, capabilities `0x7f`). Timed runs used greedy `--generate`, one slot, temperature zero, the MTP gate disabled and up to 512 output tokens. BF16 and FP8 used 253,952 context. Hybrid FP8 used the 32,768 context of the earlier FP8-head benchmark. Within a row, the parent and branch used identical settings and prompts. The bare run loaded only the target. Fixed and adaptive runs also loaded the DFlash2 drafter. All targets used BF16 K/V and FP32 GDN recurrent state. The BF16 and FP8 runs kept the default BF16 head. Hybrid used BF16 dense weights, FP8 routed experts and the explicitly selected FP8 head.

## Batched FP8 bindings

The one-slot branch of batched QSA feeds its slot-local activation directly into the shared output projection. With two slots, that projection consumes the concatenated activation. The original FP8 builder derived both the cast output and the calibration parameters from the input tensor name. The one-slot recipe consequently requested scales that the checkpoint never supplied. The builder now uses the layer's calibration name for the scale pair and retains the activation name for the cast output. The regression builds the shared model weight plan and checks that it can bind every calibration tensor requested by one-slot and two-slot graphs, for greedy and sampled steps with Wave MME on and off. The same host test also passed on an uncommitted integration tree with the dense FP8 fusions from #379. The original decode comparisons use the fixed #377 base. The PLE tier measurements at the end include #379 and #380.

## Where BF16 verify waited

The fixed-width trace from the original measurement had 51 same-width gaps over 40 ms, a maximum of 60.36 ms, and a median of 1.18 ms. The fresh #377 control recorded 85 gaps over 40 ms in 998 fixed-width transitions, with p99 56.111 ms and a maximum of 61.645 ms. An instrumented rerun of the original host path on the same six prompts reproduced a smaller tail. All 65 same-width gaps above 10 ms included the decode thread waiting to join PLE readers. In 64 of them a reader was sampled in `pread64` waiting for a file-cache page (`folio_wait_bit_common`). The 66 slow instrumented input batches spent a median 24.78 ms and a maximum 32.24 ms in PLE lookup. Their slowest pinned H2D call took 0.123 ms. The cgroup recorded file refaults during decode and no new memory-high throttle events. These samples establish where the reads waited. The cgroup counters alone cannot identify what evicted an individual page.

Each eight-token verify block requests 128 n-gram rows. The previous cutoff sent that block to the prefill path, creating up to eight readers that each issued readahead for a subset and then waited for its own rows. The short-block path now issues readahead for all rows before consuming the first. The verify inputs, kernel and result copies share one compute stream. The host waits for its results before reading or reusing the staging bytes. Error and panic paths drain pending work before reuse. A failed drain poisons the engine and keeps the mappings alive through device teardown.

Reading 38.15 GiB of PLE checkpoint ranges sequentially after BF16 upload took 34.5 seconds in the fixed-width experiment. On its own, it reduced the worst measured gap from 67.21 to 43.52 ms. Ten fixed-width transitions still exceeded 40 ms, and a separate adaptive run peaked at 79.94 ms. A page-residency check during adaptive decode found about 30% of the table in the file cache.

A second experiment prefaulted 38.15 GiB of file-backed tables at model load in 10.34–29.05 s. The first BF16 fixed-width run had more than 99.99% of pages present at the start of generation. Its median gap was 0.383 ms and p99 was 0.559 ms. The five measured prompts peaked at 0.552, 0.753, 0.626, 0.870 and 0.641 ms. Under renewed memory pressure, decode RSS fell to about 21 GiB. The same implementation then recorded a 1.228 ms median, 56.237 ms p99 and 112.957 ms maximum, with 74 gaps above 40 ms. Prefaulting gave the kernel the same clean pages to reclaim during decode.

The engine now releases the upload mappings and reads the validated PLE shards, in row order, directly into anonymous host memory. It admits the rounded allocation against host and cgroup availability while reserving the default host-cache budget. Each table becomes visible only after its last shard loads. If a budget or read fails, unloaded tables retain positioned reads. BF16 rows are copied verbatim and F32 rows retain the existing round-to-nearest-even conversion. This trades startup time and host RSS for predictable random access on the tested swap-disabled host.

With the resident table on transparent huge pages, the BF16 fixed-width run recorded a 0.292 ms median gap, 0.475 ms p99 and 0.901 ms maximum across all 998 transitions. Every output ID matched the parent. The table took 178.27 s to load. Kernel stack samples from the loader showed page migration and direct compaction while allocating anonymous huge pages. The host compaction-stall counter grew by more than 35,000 during that load. A separate control that read one shard at a time without retaining previous shards took 0.13–0.34 s per cold 320 MB shard across four read methods.

The final PLE mapping requests ordinary pages before the first write. In the BF16 bare run its 38.15 GiB loaded in 25.59 s, and the sampled compaction-stall counter stayed constant throughout. The table remains a single budgeted allocation. Other host buffers retain their existing page policy.

On the final ordinary-page BF16 fixed-width run, loading the table took 25.58 s. The median gap was 0.293 ms, p99 was 0.449 ms and the maximum was 0.793 ms. The maximum for each of the five measured prompts was 0.495, 0.713, 0.774, 0.793 and 0.440 ms.

## Attention HC injection

Both HC injections use the same linear helper, BF16 operands, transposed weight, reduction width 8,192 and four output columns. At fixed K=7 both inputs have eight token rows. Their consumers differ. The attention injection can run alongside the following wide QKV, GDN and BA projections. The MLP injection issues before the routed block. In the original BF16 trace, other MME events covered all but less than 0.001 ms of the attention injection per launch. Its 0.968 ms family union therefore overstates the recoverable step time.

These experiments kept the original kernel set fixed. The device span is the median from the embedding TPC event to the last TPC or MME event in each of 16 verify launches.

| BF16 fixed K=7 graph | Attention injection (ms) | MLP injection (ms) | Device span (ms) |
|---|---:|---:|---:|
| Original | 0.968 | 0.272 | 15.820 |
| Injection required before HC mix | 0.970 | 0.272 | 15.829 |
| Down, injection, up execution order | 0.430 | 0.271 | 15.756 |
| Injection, down, up execution order | 0.237 | 0.272 | 15.956 |
| Down, up, injection execution order | 0.969 | 0.273 | 15.924 |
| Joint GEMM with a compiler-built weight concatenation | 0.243 | 0.273 | 15.803 |
| Joint GEMM over adjacent HBM weights | 0.243 | 0.273 | 15.740 |

The separate injection-first schedule delayed the down projection. A joint GEMM keeps the reduction order within each output column and splits the result into the original two tensors. Building the weight concatenation in the recipe added a per-layer DMA copy. Its median DMA union was 0.236 ms. The adjacent-weight graph measured 0.021 ms. The final graph binds an aligned view over two adjacent checkpoint weights. Upload writes each original weight once, and the arena charges exactly the two original sizes. The small-width attention graph consumes the view directly. Single-row decode keeps its separate projections.

## Small Wave planner

The single-wave path for eight routes per token preserves the order of first use, the independent slots at one token, and both halfwords outside an odd-aligned router slice. It initializes scratch entries only for the experts that occur in the block. It emits packed router words and the position and count vectors directly. A single token gives each route its own slot, including duplicate experts. This case emits both router projections directly from each pair of IDs. The 40-layer BF16 single-token parent recipe had 19 even router starts and 21 odd starts. All 40 had one wave, eight slots and one descriptor per slot for each projection. Larger shapes continue through the tiled planner from #377.

SDK simulator cycles at an odd router offset, measured before and after the decode path on the #377 base, were as follows. The reference checks every position, count, FP8 slot expert and router word at both odd and cache-line-aligned offsets.

| Tokens | BF16 before | BF16 after | FP8 before | FP8 after |
|---:|---:|---:|---:|---:|
| 1 | 2,078 | 297 | 2,094 | 302 |
| 2 | 7,682 | 1,771 | 7,714 | 1,776 |
| 4 | 12,906 | 3,061 | 12,970 | 3,067 |
| 8 | 23,358 | 5,585 | 23,486 | 5,595 |
| 64 | 128,358 | 128,368 | 128,994 | 129,004 |
| 128 | 185,045 | 185,055 | 185,681 | 185,691 |
| 256 | 298,279 | 298,289 | 298,915 | 298,925 |
| 512 | 524,907 | 524,917 | 525,543 | 525,553 |
| 1,024 | 991,925 | 991,934 | 992,688 | 992,697 |
| 2,048 | 1,926,081 | 1,926,088 | 1,927,098 | 1,927,105 |

The generated assembly for the decode branch emits vector tensor stores for the row positions and slot counts, with packed scalar stores for the router words. At one token it writes the positions from the lane IDs. This removes the loops over expert and slot state from that branch. The wide path keeps the tiled scratch and cache-line-aligned stores from #377. At 64–2,048 tokens the added dispatch costs 7–10 simulator cycles. The compiled BF16 and FP8 planner text sections are 47,360 and 47,840 bytes respectively. Both have zero bytes of read-only data. The full simulator suite passed all 26 cases.

## Verification conditions

The timed set contains a warm-up prompt followed by one JSON, table, Rust, Python/math and prose prompt. Decode rate, compile-excluded wall rate, accepted length and prefill metrics use the median of the five measured prompts. Greedy identity checks the lengths and every output ID on all six prompts. The flight recorder sampled with zero sleep. For each width its gap is the interval from a launch's last observed device signal to the next launch's first signal. Only adjacent launches of the same width contribute. The maximum includes the warm-up prompt. The isolated device profiles instead used a 4,096-token context, a prefill tile of 64, and steps 5–20 of a single JSON prompt. Family unions are per launch across all 40 layers. Device span runs from the embedding to the final TPC or MME event. Engine and idle spans are medians over the 16 launches.

The runs used `--busy-wait 50000`, a 256 MiB flight recorder, and `--dump-tokens`. Speculative policies used `--spec dflash2 --draft-k 7` or `--spec dflash2 --draft-k 1,3,7`. Hybrid selected `--precision hybrid-moe-fp8 --lm-head fp8` with the same per-channel pack and activation calibration on both revisions. [Benchmark commands and prompt suite](README.md#method-and-reproduce).

## Greedy output

Differences include missing or extra token IDs. Each comparison uses the indicated precision across all six prompts.

| Target | Output IDs | Branch K=0 vs parent K=0 | K=7 vs branch K=0 | K=1,3,7 vs branch K=0 |
|---|---:|---:|---:|---:|
| BF16 | 2655 | 0 | 0 | 0 |
| Hybrid + FP8 head | 2646 | 0 | 0 | 0 |
| FP8 | 2648 | 0 | 0 | 0 |

The earlier hybrid FP8-head archive differs from the #377 parent at seven IDs, all in the JSON prompt. The comparisons above use a fresh parent run at the same precision and context.

The two-slot FP8 server accepted two solo and two concurrent method-0 requests. Each returned 64 tokens, reported K=0 FP8 greedy, and produced the same response to its prompt alone and in the pair. The paired requests shared 71 decode launches, compared with 63 and 63 launches for the solo requests.

## Timed single-stream decode

Paired cells give the #377 parent → branch. The historical column comes from the older Wave MME study for BF16 and FP8, and the earlier dedicated benchmark for hybrid with the FP8 head. The archived FP8 K=0 log lacks a complete timed set.

| Target | K | Historical decode tok/s | Decode tok/s | Wall tok/s | ms/cycle | Tokens/step | Clean TTFT (ms) | Prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 127.37 | 121.14 → 129.67 | 117.98 → 125.35 | 8.26 → 7.71 | 1.00 → 1.00 | 154.5 → 144.0 | 1008 → 1025 |
| BF16 | 7 | 144.83 | 132.10 → 181.00 | 127.12 → 156.00 | 21.72 → 15.67 | 2.85 → 2.85 | 159.5 → 785.5 | 754 → 130 |
| BF16 | 1,3,7 | 194.18 | 148.68 → 208.28 | 138.16 → 187.28 | 17.68 → 11.91 | 2.49 → 2.48 | 169.3 → 165.8 | 792 → 700 |
| Hybrid + FP8 head | 0 | 131.14 | 110.74 → 134.48 | 104.92 → 129.49 | 9.03 → 7.44 | 1.00 → 1.00 | 174.9 → 154.9 | 908 → 820 |
| Hybrid + FP8 head | 7 | 179.57 | 136.21 → 185.65 | 130.05 → 141.06 | 20.88 → 15.12 | 2.81 → 2.81 | 168.1 → 988.9 | 755 → 126 |
| Hybrid + FP8 head | 1,3,7 | 206.11 | 200.11 → 220.26 | 188.15 → 171.13 | 12.64 → 11.56 | 2.53 → 2.53 | 167.7 → 671.9 | 924 → 180 |
| FP8 | 0 | — | 107.37 → 126.01 | 103.55 → 121.50 | 9.31 → 7.94 | 1.00 → 1.00 | 165.3 → 156.8 | 898 → 929 |
| FP8 | 7 | 162.91 | 140.53 → 167.69 | 133.49 → 158.30 | 19.38 → 15.80 | 2.66 → 2.66 | 176.1 → 168.9 | 867 → 908 |
| FP8 | 1,3,7 | 196.17 | 185.40 → 196.63 | 173.61 → 183.56 | 12.82 → 12.02 | 2.38 → 2.38 | 169.8 → 367.3 | 897 → 264 |

The first hybrid fixed-K=7 run spent 0.89–1.20 s in host prefill launch on the math and prose prompts. PLE lookup took 0.2 ms on both. A repeat with the same settings and warm recipe files measured 185.73 decode tok/s, 175.48 wall tok/s, 15.12 ms/cycle, 166.6 ms clean TTFT and 763 prefill tok/s. Its greedy output matched the parent. The table retains the first run. The launch variation has a much larger effect on wall rate than on decode rate.

Hybrid adaptive K=1,3,7 recorded 220.16 decode tok/s, 205.82 wall tok/s and 166.5 ms clean TTFT on a second run with warm recipe files and identical output IDs.

On the first fixed-K=7 BF16 run, clean TTFT rose from 159.5 to 785.5 ms. The Rust, Python/math and prose prompts spent 819, 686 and 1,145 ms respectively in the prefill launch call, with 0.1–0.2 ms in PLE lookup and zero reported recipe compilation. These prefill delays are included in wall throughput. The breakdown does not identify what blocked those launch calls.

## Host gap between consecutive launches

K=0 and K=7 come from fixed-width runs. K=1 and K=3 come from steady runs inside the adaptive policy. The last column gives signal-to-signal device time for the next launch, in milliseconds.

| Target | K | Adjacent launches | Median gap (ms) | p99 gap (ms) | Max gap (ms) | Median device (ms) |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 2641 → 2641 | 0.555 → 0.324 | 9.305 → 0.472 | 17.366 → 1.163 | 7.523 → 7.414 |
| BF16 | 1 | 327 → 319 | 0.445 → 0.264 | 76.374 → 0.347 | 77.872 → 0.382 | 9.626 → 9.338 |
| BF16 | 3 | 697 → 685 | 0.536 → 0.301 | 74.603 → 0.487 | 76.628 → 0.651 | 11.817 → 11.436 |
| BF16 | 7 | 998 → 993 | 1.052 → 0.293 | 56.111 → 0.449 | 61.645 → 0.793 | 15.909 → 15.356 |
| Hybrid + FP8 head | 0 | 2630 → 2634 | 0.515 → 0.262 | 60.603 → 0.380 | 74.322 → 0.752 | 7.282 → 7.167 |
| Hybrid + FP8 head | 1 | 187 → 187 | 0.364 → 0.314 | 0.786 → 0.388 | 33.676 → 0.394 | 9.358 → 9.094 |
| Hybrid + FP8 head | 3 | 809 → 797 | 0.462 → 0.297 | 10.418 → 0.567 | 60.481 → 0.851 | 11.430 → 11.041 |
| Hybrid + FP8 head | 7 | 987 → 983 | 1.112 → 0.301 | 51.586 → 0.434 | 57.047 → 0.558 | 15.387 → 14.809 |
| FP8 | 0 | 2634 → 2636 | 0.506 → 0.339 | 65.440 → 0.453 | 78.643 → 2.827 | 7.704 → 7.595 |
| FP8 | 1 | 272 → 283 | 0.436 → 0.332 | 0.778 → 0.449 | 36.127 → 0.546 | 9.997 → 9.702 |
| FP8 | 3 | 788 → 791 | 0.526 → 0.344 | 13.006 → 0.489 | 51.432 → 0.888 | 11.895 → 11.597 |
| FP8 | 7 | 1027 → 1027 | 1.138 → 0.378 | 42.113 → 0.471 | 46.821 → 0.603 | 15.975 → 15.397 |

## Untimed device profiles

Values are milliseconds per step. At K=7 the branch attention column includes both the down and injection projections in their joint GEMM.

| Target | K | Attention inj. | MLP inj. | Wave plan | Device span | MME | TPC | Idle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 0.268 → 0.268 | 0.272 → 0.271 | 0.333 → 0.238 | 7.533 → 7.442 | 4.386 → 4.382 | 2.006 → 1.923 | 1.372 → 1.361 |
| BF16 | 7 | 0.969 → 0.242 | 0.272 → 0.273 | 1.018 → 0.539 | 15.998 → 15.363 | 10.310 → 10.022 | 4.163 → 3.616 | 1.842 → 1.886 |
| Hybrid + FP8 head | 0 | 0.264 → 0.264 | 0.269 → 0.268 | 0.344 → 0.235 | 7.318 → 7.214 | 3.955 → 3.958 | 2.280 → 2.174 | 1.355 → 1.336 |
| Hybrid + FP8 head | 7 | 0.969 → 0.241 | 0.272 → 0.273 | 1.032 → 0.577 | 15.513 → 14.908 | 9.266 → 8.965 | 4.643 → 4.121 | 1.955 → 2.004 |
| FP8 | 0 | 0.267 → 0.267 | 0.267 → 0.268 | 0.329 → 0.214 | 7.660 → 7.547 | 3.550 → 3.547 | 2.530 → 2.407 | 1.841 → 1.861 |
| FP8 | 7 | 0.569 → 0.243 | 0.250 → 0.246 | 1.062 → 0.531 | 16.029 → 15.438 | 8.814 → 8.568 | 4.961 → 4.333 | 2.463 → 2.555 |

## HBM traffic and host memory

Traffic is the engine’s analytical active-tensor estimate over decode windows. Rates and bytes per step are medians of the five per-prompt medians. Bandwidth share uses the 2,450 GB/s vendor peak. Decode RSS is sampled during measured prompts and peak RSS is the process high-water mark sampled across loading and generation. [Traffic model and hardware reference](../../profiling.md).

| Target | K | Est. GB/step | Est. GB/s | Peak bandwidth (%) | HBM plan (GiB) | Decode RSS (GiB) | Peak RSS (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 7.06 → 7.06 | 858 → 916 | 35.0 → 37.4 | 74.27 → 74.27 | 0.9 → 39.0 | 65.9 → 66.3 |
| BF16 | 7 | 21.29 → 21.29 | 997 → 1363 | 40.7 → 55.6 | 76.67 → 76.67 | 0.9 → 39.0 | 64.0 → 67.5 |
| BF16 | 1,3,7 | 14.22 → 14.37 | 803 → 1208 | 32.8 → 49.3 | 76.67 → 76.67 | 0.9 → 39.0 | 67.7 → 67.5 |
| Hybrid + FP8 head | 0 | 5.41 → 5.41 | 590 → 728 | 24.1 → 29.7 | 38.29 → 38.29 | 0.8 → 39.1 | 32.8 → 39.1 |
| Hybrid + FP8 head | 7 | 13.44 → 13.44 | 658 → 890 | 26.9 → 36.3 | 40.46 → 40.46 | 0.8 → 39.1 | 36.4 → 39.1 |
| Hybrid + FP8 head | 1,3,7 | 9.90 → 9.89 | 769 → 851 | 31.4 → 34.7 | 40.46 → 40.46 | 0.8 → 39.1 | 36.4 → 39.1 |
| FP8 | 0 | 4.66 → 4.66 | 484 → 587 | 19.8 → 24.0 | 43.08 → 43.08 | 1.0 → 39.1 | 35.1 → 39.1 |
| FP8 | 7 | 12.69 → 12.69 | 656 → 804 | 26.8 → 32.8 | 45.48 → 45.48 | 1.0 → 39.1 | 35.7 → 39.2 |
| FP8 | 1,3,7 | 8.94 → 8.96 | 713 → 739 | 29.1 → 30.2 | 45.48 → 45.48 | 1.0 → 39.1 | 35.6 → 39.1 |

| Target | K | Parent ready (s) | Branch ready (s) | Resident PLE load (s) |
|---|---:|---:|---:|---:|
| BF16 | 0 | 61.4 | 77.6 | 25.59 |
| BF16 | 7 | 58.6 | 81.6 | 25.58 |
| BF16 | 1,3,7 | 50.4 | 84.1 | 25.86 |
| Hybrid + FP8 head | 0 | 28.8 | 49.8 | 22.84 |
| Hybrid + FP8 head | 7 | 15.5 | 54.7 | 21.86 |
| Hybrid + FP8 head | 1,3,7 | 12.9 | 48.2 | 22.02 |
| FP8 | 0 | 17.2 | 48.0 | 21.25 |
| FP8 | 7 | 27.6 | 49.0 | 21.29 |
| FP8 | 1,3,7 | 18.6 | 38.5 | 20.74 |

## Host and kernel checks

The default and RustyBends test-target checks passed. The locked Rust suite passed 1,859 tests with 32 ignored, the UI suite passed 133 tests, and repository hygiene passed. The Gaudi 2 kernel build emitted no warnings or errors. The SDK simulator passed all 26 cases, including the two new Wave planner reference tests. The change uses the existing firmware image and ABI.

## Histogram-guided PLE storage on the rebased runtime

The tiered runtime at `cf7caee0` builds on `4170bfb1`, including the #379 dense FP8 fusions and Wave-0 overlap. A single PLE layer contains 160,003,584 rows of 256 bytes (38.148 GiB). The gather passes the slot as the final tensor coordinate and lets the device generate the address. The SDK simulator compared every BF16 output against a host reference for all-host, all-HBM and mixed gathers at rows immediately below and above the 4 GiB boundary. The Gaudi 2 HAL specifies a 47-bit limit for the extended final TPC dimension. [Gaudi 2 HAL addressing limits](https://github.com/heyuanliu-intel/Intel_Gaudi3_Software/blob/6de1f66a4ab658685f23dbe007bdc9eb8fe8dbdf/synapse/src/hal_reader/include/hal_reader/gaudi2/hal.h#L31-L35).

A preliminary hybrid FP8-head run loaded the full table into HBM in 40.77 s and reached engine-ready in 57.8 s. All 31,824 requested rows came from HBM. PLE retained zero host table bytes. The process used 0.924 GiB RSS in steady generation and peaked at 35.784 GiB during model loading. Across six prompts, all 1,366 generated IDs matched the corresponding prefixes in the earlier hybrid K=0 archive. On the five measured prompts the median decode rate was 134.12 tok/s and the median end-to-end rate was 124.56 tok/s. Across 1,353 same-width transitions, the median inter-step gap was 0.296 ms and p99 was 0.482 ms.

An off-card replay used the six original prompts, their generated IDs, the production tokenizer and the validated 38.148 GiB checkpoint. Each of the four cache configurations reproduced all 8,146,944 reference bytes in 1,384 prefill and decode steps. The largest requested checkpoint row was 159,988,095, at byte offset 40,956,952,320 (38.144 GiB). A 64-slot device cache and a 128-slot RAM cache forced 158 device and 406 RAM evictions. A larger exclusive cache served 3,610 rows from simulated device slots, 2,084 from RAM and 26,130 from the checkpoint, with 23,117 cold skips and 1,750 promotions. These counts come from host replay of the production admission code.
