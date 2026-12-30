# Gaudi 2 (HL-225) Living Hardware Facts

Model-agnostic, evidence-tagged reference of Gaudi 2 hardware, TPC ISA, `tpc-clang` compiler, MME/TPC overlap, and DAG scheduling facts. Nothing here is specific to one model.

**Read before starting a Rapid session** (`tools/rapid facts`). **Extend when you verify something new** (`tools/rapid facts add ...`).

Rules:
- Every entry carries an evidence class (`AGENTS.md` §2): **A** (card measurement), **B** (vendor docs, headers, or compiler source), **C** (disassembly or binary analysis), or **D** (inference or simulator).
- Every entry has a state: **verified**, **suspected**, or **disproved**. Never enter a guess or inference (`D`) as `verified`.
- Keep private paths, hostnames, and model-specific trivia out of this file.

---

### [G2-001] Gaudi 2 engine layout, memory hierarchy, and MME numeric rules
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-11-23
- **Fact:** One HL-225 card has 4 DCOREs, 24 active TPC cores (6 per DCORE, single thread per core, 2048-bit VLIW4 SIMD: 64 fp32/i32, 128 bf16/i16, or 256 i8 ops/cycle), 4 physical MME cores in 2 master/slave pairs, 8 eDMA engines, 96 GiB HBM2e, 48 MiB shared on-die SRAM, and a 128 B device cache line (`DEVICE_CACHE_LINE_SIZE`). MME supports FP16, BF16, FP32, TF32, FP8-143, and FP8-152 (no INT8/INT4), always accumulates in FP32, caps FP8-143 finite values at 240 (exponent 15 is NaN), and requires power-of-two cast scales.
- **What to do:** Design single-row decode for HBM bandwidth and wide prefill for MME/TPC overlap; never target integer MME GEMMs or FP8-143 magnitudes above 240.
- **Numbers:** 2,450 GB/s HBM2e spec (~1.6–2.0 TB/s practical); 48 MiB SRAM; 128 B MME cache line; 256 B TPC vector width; FP8-143 max finite 240.
- **Source:** Intel Gaudi 2 whitepaper; vendor headers `specs/gaudi2/mme.h`, `include/gaudi2/gaudi2.h`, `synapse/src/hal_reader/include/hal_reader/gaudi2/hal.h`; card probes (2026-11).

### [G2-002] Host-to-device PCIe Gen4 x16 transfer rate depends on memory mapping
- **Category:** memory
- **State:** verified
- **Evidence:** A
- **Date:** 2026-11-23
- **Fact:** Over PCIe Gen4 x16, untouched anonymous huge-page memory mapped with `synHostMap` sustains roughly twice the throughput of `synHostMalloc` buffers, independent of transfer size from 256 KiB to 64 MiB. When staging through a pinned ring into ordinary host RAM, the host CPU copy is the bottleneck, and 256 KiB pieces benefit from non-temporal stores.
- **What to do:** Use mapped huge-page buffers for bulk host transfers (weights, prompt cache, border hops) and keep ring copies to ~2 threads with non-temporal stores on 256 KiB chunks.
- **Numbers:** `synHostMap` untouched huge pages: 24.0 GiB/s D2H, 23.2–23.8 GiB/s H2D; `synHostMalloc`: 12.1–12.3 GiB/s D2H, 10.7–10.9 GiB/s H2D; pinned ring copy: 14.9–16.1 GiB/s (2 threads) vs ~10 GiB/s (6 threads), 20.4 vs 11.2 GiB/s with non-temporal stores on 256 KiB pieces; pinning 4 × 64 MiB took 17 ms.
- **Source:** Direct host-link probe (`--probe-copy 4`) on HL-225 PCIe Gen4 x16 (2026-11-23).

### [G2-003] Inspect `tpc-clang -S` assembly before spending a card try
- **Category:** compiler
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Compiling a candidate TPC kernel offline with `tpc-clang -S` (~1 s) immediately exposes VLM register spills (`st_l_v`/`ld_l_v`), `nop` pipeline bubbles, `set_indx` coordinate-rebuild bursts, and `.text` size against the 64 KiB cap before queuing card time.
- **What to do:** Run `tpc-clang -S` on every kernel edit and inspect spill counts, hot-loop bundles, and `.text` bytes before sending a try to a card.
- **Numbers:** Eliminating 89 VLM spills in one streaming score draft shrank the hot loop 37% and raised the confirmed card gain from +0.58% to +2.60% (12–14 ms saved per 1,024-row tile).
- **Source:** HL-225 Rapid card measurements recorded in `#1378` (A) and `tpc-clang` 1.24.2 disassembly (C), 2026-12-30.

### [G2-004] `SW_L0CS` 256-byte cache-line streaming rule
- **Category:** memory
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** The `SW_L0CS` load switch (`0x1 << 5`, emitted as `ld_tnsr l0cs`) bypasses L0 retention. It helps read-once streaming loads touching distinct 256 B cache lines, but hurts sub-line multi-read unpacks (such as `UNPCK_4_TO_8` reading bytes `0..127` then `128..255` of the same 256 B line) by evicting the line before the second half hits.
- **What to do:** Apply `SW_L0CS` only to true read-once streaming loads across distinct 256 B lines; never place `SW_L0CS` on packed sub-line loads whose second half is read later in the loop.
- **Numbers:** Adding `SW_L0CS` to packed 4-to-8-bit dequant loads caused a -1.2% to -2.0% compute regression on card, immediately recovered on removal.
- **Source:** HL-225 Rapid card measurements recorded in `#1378` (A) and `tpc-clang -E` switch definition in `tpc-intrinsics.h` (B), 2026-12-30.

### [G2-005] TPC VRF budget (40 vector registers) vs dual-half VLIW overlap
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Each TPC core exposes 40 VRF, 64 SRF, 32 IRF (`int5`), and 16 VPRF registers. Holding more than ~16–20 live vectors across a hot loop triggers `st_l_v`/`ld_l_v` VLM spill storms; conversely, cutting chunk width too aggressively sacrifices cross-half LD/VPU/ST VLIW overlap.
- **What to do:** Keep live vector state within VRF headroom, but verify the chunk-size sweet spot in `-S` and on card rather than optimizing spill count in isolation.
- **Numbers:** 40 VRF registers per TPC; dual-half 512-key chunking beat 256-key 0-spill chunking by ~1.6 ms/tile (522.2 ms vs 524.0 ms at 250K context) due to LD/VPU/ST overlap across halves.
- **Source:** Vendor Gaudi 2 TPC ISA documentation (B) and HL-225 Rapid card measurements recorded in `#1378` (A), 2026-12-30.

### [G2-006] TPC local memory caps (16 KiB SLM, 80 KiB / 16 KiB VLM) and 64 KiB `.text` limit
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-27
- **Fact:** On Gaudi 2, `tpc-clang -march=gaudi2` defines `MAX_SLM = 16384` (16 KiB scalar local memory, not the 1 KiB Gaudi 1 value) and `MAX_VLM = 81920` (80 KiB vector local memory) when zero SFU lookup tables (`lookup` / `calc_fp_special`) are used. Any SFU LUT reduces usable VLM to 16 KiB (`small_vlm`), and silent compiler VLM spills count toward that limit. Kernel `.text` must stay strictly below 65,536 bytes (64 KiB). Using multiple LUTs (e.g., sigmoid and `rsqrt`) triggers a LUT-cache-capacity warning in `TPCLutCacheCounter.cpp` and costs latency when alternated frequently.
- **What to do:** Read real VLM consumption from the highest constant `ld_l_v`/`st_l_v` address in disassembly, keep `.text < 65,536 B` without duplicating large loops for rare cases, avoid SFU LUTs when relying on >16 KiB VLM, and batch LUT uses rather than alternating tables per short row group.
- **Numbers:** `MAX_SLM = 16,384 B`; `MAX_VLM = 81,920 B` (0 LUTs) or `16,384 B` (with LUTs); `.text < 65,536 B`; alternating sigmoid and `rsqrt` LUTs every 16 rows cost 386.5 us per 256-row wave.
- **Source:** `tpc_llvm` `Targets/TPC.cpp`, `ToolChains/TPC.cpp` (`-slm 16`), `TPCLutCacheCounter.cpp` (B); `tpc-clang` 1.24.2 object disassembly (C), 2026-12-27.

### [G2-007] No VRF-to-SRF move and avoid `bool64`-predicated `st_tnsr`
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** VLM and SLM are separate address spaces with no direct VRF-to-SRF register move, and `bool64`-predicated `st_tnsr` sets `partialStore` in `.tpc_metadata` with a partial-store performance penalty.
- **What to do:** Keep inner vector loops branchless using `v_*_cmp_*_b` (`bool64` predicate) with vector-predicated `_vb` ops (for example `v_i32_or_vb` / `v_i32_xor_vb`, not `_b`, for `bool64` predicates), and avoid `bool64`-predicated `st_tnsr` in hot loops.
- **Numbers:** `TPCProgramHeader::partialStore` at `.tpc_metadata` bytes 42–43.
- **Source:** Vendor `tpc-intrinsics.h` and `tpc_elf_api.hpp` (B); HL-225 Rapid card verification recorded in `#1378` (A), 2026-12-30.

### [G2-008] Hoist `int5` coordinates and use `s_*_ld_g_inc` for sequential global scalar scans
- **Category:** compiler
- **State:** verified
- **Evidence:** C
- **Date:** 2026-12-30
- **Fact:** Rebuilding `(int5){...}` coordinate literals inside inner loops emits `set_indx` bursts (~30 instructions/iter). Repeated scalar global loads via `gen_addr` similarly waste SPU slots compared with incrementing pointer loads.
- **What to do:** Hoist `int5` coordinate initialization outside the loop and step a single dimension per turn (`c[0] += 128`), and use `s_*_ld_g_inc` for sequential scalar global scans.
- **Numbers:** ~30 `set_indx` ops/iter removed when hoisting `int5` coordinates out of inner loops.
- **Source:** Vendor `tpc-intrinsics.h` (B), `tpc-clang` 1.24.2 disassembly (C), and HL-225 card measurements recorded in `#1378` (A), 2026-12-30.

### [G2-009] `tpc-clang` scheduling: 4-bundle scalar latency, cross-space memory order, and `if`-conversion
- **Category:** compiler
- **State:** verified
- **Evidence:** C
- **Date:** 2026-12-27
- **Fact:** In `tpc-clang` 1.24.2 (`-march=gaudi2 -O2`) disassemblies of inner loops, dependent scalar ops are spaced 4 VLIW bundles apart, the scheduler was observed not to hoist loads ahead of earlier stores even across distinct address spaces (limiting overlap rather than guaranteeing ordering), pure `if` bodies compile to predicated straight-line code (both sides execute) while counted loops retain branches, and small local edits can shift an unrelated basic block's cycle count by 5–40%.
- **What to do:** Compute loop bounds early in the outer turn rather than right before the loop, write independent loads before stores in source order (do not rely on the compiler for either hoisting or cross-space ordering guarantees), and inspect `-S` plus benchmark after every edit while keeping prior variants.
- **Numbers:** 4-bundle scalar latency; computing a loop bound immediately before an inner loop cost 22 bundles per turn; local edits observed shifting unrelated blocks 5–40% in `libtpcsim` 1.24.2.
- **Source:** `tpc-clang` 1.24.2 disassembly and `libtpcsim` analysis of recurrence kernels (C/D), 2026-12-27.

### [G2-010] `tpc-clang` miscompiles consecutive adds to two different dimensions of one `int5`
- **Category:** compiler
- **State:** verified
- **Evidence:** C
- **Date:** 2026-12-27
- **Fact:** `tpc-clang` 1.24.2 (`-march=gaudi2 -O2`) folds consecutive adds with different constants on two dimensions of the same `int5` (e.g. `cc[1] -= 16; cc[2] += 1;`) into one wrong `add.i32 b00110 I, 0x1, I`, dropping the first offset and applying the second constant to both dimensions.
- **What to do:** Keep multi-dimension indices in separate scalars and assign each dimension explicitly (`cc[1] = 16 * b; cc[2] = ct;`), or step only one dimension per coordinate. Always check outputs on the simulator after coordinate edits.
- **Numbers:** Millions of differing output bits in `libtpcsim` 1.24.2 when two dimensions were updated consecutively on one `int5`.
- **Source:** `tpc-clang` 1.24.2 disassembly and simulator bit-comparison on `v2_mxfp4_deq_fp8` (C/D), 2026-12-27.

### [G2-011] Never load global memory that the same TPC launch stored (even with semaphore fence)
- **Category:** correctness
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-24
- **Fact:** A TPC kernel that reads back from HBM an address written earlier in the same launch can observe stale bytes even after the documented atomic semaphore fence. The hazard is timing-sensitive and may pass quiet-card checks while failing under concurrent MME traffic. In addition, scalar `st_g` in multi-TPC kernels causes non-coherent 256 B scalar-L1 false sharing.
- **What to do:** Never read back global memory written by the same launch (in-place read-before-write per address is safe); carry intermediates in registers or VLM/SLM, restrict scalar `st_g` to 1-TPC kernels, and test kernels with concurrent MME traffic.
- **Numbers:** Up to 182 of 1,000 launches returned wrong bytes under concurrent MME traffic with intra-launch read-back (0 of 1,000 without read-back).
- **Source:** HL-225 concurrent-MME stress measurement (A), 2026-12-24.

### [G2-012] Never branch on rare events inside a hot inner loop
- **Category:** compiler
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Guarding a rare boundary event inside a hot inner loop slows down every common iteration through extra scalar/predication overhead and lost VLIW packing.
- **What to do:** Peel or handle rare boundary iterations outside the hot inner loop (while respecting the 64 KiB `.text` cap).
- **Numbers:** Checking a 1-in-60 `is_last` condition inside a hot inner loop regressed the other 59 tiles (-0.39% overall compute).
- **Source:** HL-225 Rapid card measurements recorded in `#1378` (A), 2026-12-30.

### [G2-013] Heterogeneous MME/TPC overlap law and runtime branch hotness
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Because MME and TPC execute concurrently on Gaudi 2, shortening a TPC op that is fully overlapped behind a longer concurrent MME window yields 0 ms end-to-end gain, whereas unoverlapped or data-dependent TPC ops on the critical path (for example, a dependent TPC epilogue after an MME op) still save wall time even when aggregate MME time exceeds aggregate TPC time. Likewise, specializing a branch without measuring its runtime hit rate wastes effort on cold paths.
- **What to do:** Profile `mme`, `tpc`, `both`, and `idle` alongside DAG dependencies before editing kernels; optimize TPC work exposed on the critical path (`tpc` overhang, dependent epilogues, or `idle > 0`) rather than work hidden behind concurrent MME, and measure runtime branch frequencies on real inputs before adding fast paths.
- **Numbers:** A positive-only threshold fast path fired on only 2/256 rows (0.8%, +0.58% gain); generalizing to all non-zero thresholds jumped the bit-exact gain to +2.28%–+2.60% (-12 to -14 ms per 1,024-row tile at 250K context).
- **Source:** HL-225 Rapid card measurements recorded in `#1378` (A), 2026-12-30.

### [G2-014] DAG issue order must feed MME early and avoid DFS starvation
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** In heterogeneous MME+TPC DAGs, high DFS `locality`, negative `fanout`, or vector-first priority finishes single narrow chains before launching parallel feeders, starving MME/TPC overlap.
- **What to do:** Prioritize keeping MME saturated and unlocking parallel branches; verify priority weights and custom `.order` schedules against the engine's default schedule before assuming they win.
- **Numbers:** On a 1,773-node decode DAG, listed order regressed -10.83%, DFS locality (`locality=256, fanout=-32`) regressed -7.38%, and vector-first regressed -5.58% relative to the MME-fed schedule.
- **Source:** HL-225 Rapid card measurements recorded in `#1378` (A), 2026-12-30.

### [G2-015] Prompt block size must preserve decode token order and math
- **Category:** correctness
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-23
- **Fact:** Wide prompt tiles that reorder reductions or rounding relative to row-by-row decode can drift to different output tokens for the same weights and K/V format.
- **What to do:** Match decode accumulation order and rounding in wide prompt kernels (group sums by absolute position), or update both prompt and decode kernels together in one change.
- **Numbers:** 0 differing tokens across tile widths once reduction grouping matches absolute positions.
- **Source:** Direct-SCAL multi-width token parity verification (A), 2026-12-23.

### [G2-016] 4-deep hardware `loop` nesting with conditional latch jump triggers `TPC0_ECC_DERR` (#1321)
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** A 4-deep hardware `loop` nest on Gaudi 2 containing a conditional `jmpr` inside an inner loop jumping directly to that loop's closing label deterministically triggers critical uncorrectable `TPC0_ECC_DERR` (`address: 0x0`, `Syndrome: 0x0`, `wrapper id 15`, `block id 0xc00b`) and resets the card, even when `libtpcsim` passes 100% bit-exact with 0 errors and `stale_s0 = none`.
- **What to do:** Avoid 4-deep hardware `loop` nests (`tpc-clang` `loop` depth = 4, the hardware loop-stack depth limit), especially with conditional `jmpr` branches to loop-closing labels or branchy >200-bundle bodies inside nested loops. Always inspect disassembly loop nesting depth (keep `<= 3`, prefer `<= 2`) because `libtpcsim` does not model this silicon fault.
- **Numbers:** Deterministically reproduced across 3 independent HL-225 cards on a 4-deep loop nest (outer 860 bundles, 765, 212, 20 bundles with `jmpr` to loop latch); flattening the path into specialized depth-2 loops (111 bundles, no latch `jmpr`) passed cleanly with 0 ECC faults across cards.
- **Source:** Issue `#1321` multi-card silicon A/B proof (A), disassembly (C), and upstream `habanalabs` `gaudi2_handle_ecc_event` (B), 2026-12-30.


### [G2-017] Any SFU LUT call shrinks usable VLM from 80 KiB to 16 KiB (not 64 KiB)
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** In tpc-clang 1.24.2 (-march=gaudi2), calling any SFU lookup-table intrinsic such as v_rsqrt_f32 or v_reciprocal_f32 activates Detect Small VLM size usage and caps total VLM at 16,384 bytes (16 KiB), not 64 KiB; kernels using table-free approximations keep the full 80 KiB Large VLM.
- **What to do:** Keep __local__ VLM buffers plus compiler spills at or below 16 KiB in kernels that call SFU LUT intrinsics (12 KiB leaves 4 KiB headroom while still cutting redundant HBM reads), or use table-free approximations when caching >16 KiB of weights and intermediates.
- **Numbers:** Small VLM cap 16,384 B with v_rsqrt_f32 (12 KiB buffers fit, cutting HBM reads 2->1 and 3->1) vs 80 KiB Large VLM with table-free rsqrt (64 KiB cached weights + intermediates, Try 33: 513.444 ms compute vs 532.115 ms control, +3.51%, bit-exact).
- **Source:** tpc-clang 1.24.2 Detect Small VLM size usage diagnostic (B/C) and HL-225 card measurement Try 33 recorded in #1378 (A).


### [G2-018] madd.f32 x2 6-cycle latency vs 40-register VRF spills
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** On Gaudi 2, madd.f32 x2 has 6-cycle latency, so 4 independent accumulation chains leave a 2-cycle bubble; however, widening to 6 chains in tpc-clang 1.24.2 overflows the 40-register VRF and triggers VLM spill traffic that costs more than the eliminated NOPs.
- **What to do:** Never widen vector accumulation chains solely to eliminate pipeline NOPs in -S output if doing so introduces st_l_v/ld_l_v VRF spills; keep zero-spill chain counts and verify any widening on card.
- **Numbers:** Widening 4 chains to 6 chains removed 10/10 Horner NOPs per chunk in tpc-clang 1.24.2 -S, but raised spills (st_l_v 12->18, ld_l_v 16->34) and regressed +2.18 ms/tile on HL-225 (Try 32: 522.917 ms vs 520.736 ms prior base, bit-exact).
- **Source:** tpc-clang 1.24.2 disassembly (C) and HL-225 card measurement Try 32 recorded in #1378 (A).


### [G2-019] __local__ VLM arrays in TPC-C++ (-x c++) require primitive vector types
- **Category:** compiler
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** In tpc-clang 1.24.2 (-x c++ -march=gaudi2), declaring __local__ VLM (address space 2) arrays with struct vector wrappers such as float128 fails compilation; VLM arrays must use primitive vector types such as float64 or bfloat128.
- **What to do:** Flatten __local__ float128[N] buffers to __local__ float64[2 * N] (or bfloat128[N]) when caching wide vectors in VLM.
- **Numbers:** Converting float128[N] to float64[2 * N] compiled cleanly in tpc-clang 1.24.2 and enabled 64 KiB VLM caching (-1.73 ms/tile in Try 27).
- **Source:** tpc-clang 1.24.2 (-x c++) compilation check (B/C) and HL-225 Try 27 recorded in #1378 (A).


### [G2-020] Active-row load balancing eliminates gcd(24, H) TPC core skew
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** When a kernel partitions active rows statically across the 24 TPC cores and the active dimension shares a common factor with 24, cores receive uneven work and the slowest core sets launch latency.
- **What to do:** Distribute active rows dynamically across all participating cores, cache converted FP32 rows in VLM when within budget, and pair with x2 dual-issue arithmetic and SW_L0CS on read-once inputs.
- **Numbers:** Active-row load balancing + 16 KiB VLM FP32 cache + x2 dual-issue + SW_L0CS shaved -5.60 ms/tile in one step on HL-225 (Try 31: 515.136 ms wall / 513.673 ms compute vs 533.423 ms / 531.692 ms control, +3.43% / +3.39%, drift 0.060%, bit-exact).
- **Source:** HL-225 card measurement Try 31 recorded in #1378 (A).


### [G2-021] Measured neutral (~0 ms) MME/gather-hidden TPC edits vs linear critical-path stacking
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Eliminating spills, coordinate rebuilds, or loads inside TPC kernels that are hidden behind concurrent MME execution or HBM random-gather latency measures ~0 ms end-to-end, whereas optimizations on exposed critical-path TPC kernels stack linearly.
- **What to do:** Check whether a candidate kernel sits on an exposed TPC overhang before iterating on it; drop ~0 ms hidden edits and stack verified critical-path wins.
- **Numbers:** Hidden/neutral edits: zero-spill dequant (20->0 spills, Try 28: -0.15 ms vs Try 26), residual-write hoist + SW_L0CS (Try 29: +0.11 ms compute vs Try 27), zero-rebuild random gather (350->307 set_indx, Try 30: +0.05 ms compute vs Try 29). Critical-path stack (Try 34-35): -19.89 ms wall / -20.15 ms compute (+3.72% / +3.78%, 514.869 ms vs 534.757 ms control, drift 0.406%, bit-exact).
- **Source:** HL-225 card measurements Tries 28-30 and 34-35 recorded in #1378 (A).


### [G2-022] 4-way zero-spill interleaved vector v_reciprocal_f32 beats unroll(8) and scalar-gather packing
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** In tpc-clang 1.24.2 (-march=gaudi2 -O2 -x c++), 4-way interleaved vector v_reciprocal_f32 keeps zero VLM spills and cuts coordinate rebuilds, outperforming both #pragma unroll(8) (which spills VRF) and 16-head scalar s_f32_ld_g + serial sel_eq packing.
- **What to do:** Prefer 4-way zero-spill interleaved vector reciprocals with v_f32_mul_x2_b and SW_L0CS on read-once rows over aggressive unroll(8) or scalar-gather packing.
- **Numbers:** 4-way vector v_reciprocal_f32 cut st_l_v 8->0, set_indx 167->80, and assembly lines 1,628->857 in tpc-clang 1.24.2, contributing to the confirmed Try 34-35 record (-19.89 ms wall / -20.15 ms compute, bit-exact) whereas the 16-head scalar-gather variant regressed in Try 32.
- **Source:** tpc-clang 1.24.2 disassembly (C) and HL-225 card measurements Tries 32 and 34-35 recorded in #1378 (A).


### [G2-023] Always compile and audit TPC kernels with -x c++
- **Category:** compiler
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** The kernel build rules (kernels.mk) compile .c TPC sources with tpc-clang -x c++. Auditing assembly with -S without -x c++ can diverge in code generation, overload resolution, and VLM diagnostics from the actual card object.
- **What to do:** Always pass -x c++ alongside -O2 -march=gaudi2 (matching kernels.mk) when inspecting -S assembly or VLM usage offline.
- **Numbers:** 100% flag parity with kernels.mk under tpc-clang 1.24.2 (-x c++ -O2 -march=gaudi2).
- **Source:** Repository kernels/tpc/Makefile / kernels.mk build rules and tpc-clang 1.24.2 verification recorded in #1378 (B/C).
