# Gaudi 2 (HL-225) Living Hardware Facts

Model-agnostic, evidence-tagged reference of Intel Gaudi 2 (HL-225) silicon architecture, MME, Media/Rotator engines, memory hierarchy, eDMA/PDMA, TPC ISA, `tpc-clang` codegen, and hardware synchronization for kernel design across text, image, video, and audio inference. Nothing here is specific to one model or build system.

**Read before starting a Rapid session** (`tools/rapid facts`). **Extend when you verify something new** (`tools/rapid facts add ...`).

Rules:
- Every entry carries an evidence class (`AGENTS.md` §2): **A** (card measurement), **B** (vendor docs, headers, or compiler source), **C** (disassembly or binary analysis), or **D** (inference or simulator).
- Every entry has a state: **verified**, **suspected**, or **disproved**. Never enter a guess or inference (`D`) as `verified`.
- Keep private paths, hostnames, repo build rules, trial logs, and model-specific trivia out of this file.

---

### [G2-001] Gaudi 2 engine layout, compute peaks, and memory hierarchy
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** One HL-225 card contains 4 DCOREs, 25 physical TPC cores (7 on DCORE0 including 1 spare/PCIe TPC, 6 each on DCORE1–3) with 24 active TPC cores (`0xffffff` mask, single thread per core, 2048-bit VLIW4 SIMD), 4 physical MME cores (1 per DCORE) organized into 2 logical master/slave pairs, 8 internal eDMA engines (2 per DCORE) plus 2 PCIe PDMA engines, 10 hardware media decoders, 2 hardware image rotators, 6 Scheduler ARCs, 24 × 100 Gbps RoCEv2 NICs, 96 GiB HBM2e (6 × 16 GiB stacks), and 48 MiB shared software-managed on-die SRAM.
- **What to do:** Design bandwidth-bound single-stream paths (e.g., decode or thin audio/vision layers) around HBM2e throughput, compute-bound dense/conv layers around MME/TPC overlap and 48 MiB SRAM reuse, and media pre-processing around the dedicated decoders and rotators.
- **Numbers:** 432 TFLOPS BF16/FP16 MME; 865 TFLOPS FP8 MME; 11 TFLOPS BF16 TPC vector; 96 GiB HBM2e at 2,450 GB/s spec (~1.6–2.2 TB/s practical); 48 MiB SRAM; 128 B MME cache line; 256 B TPC vector width; 600 W OAM TDP.
- **Source:** Intel Gaudi 2 Whitepaper; Intel Gaudi 3 Whitepaper (Gaudi 2 comparison table); `drivers/accel/habanalabs/include/gaudi2/gaudi2.h`; `drivers/accel/habanalabs/gaudi2/gaudi2P.h`; `specs/gaudi2/mme.h` (B).

### [G2-002] Host-to-device PCIe Gen4 x16 transfer rate depends on memory mapping
- **Category:** memory
- **State:** verified
- **Evidence:** A
- **Date:** 2026-11-23
- **Fact:** Over PCIe Gen4 x16, untouched anonymous huge-page memory mapped directly for DMA sustains roughly twice the throughput of standard driver-allocated host buffers across transfer sizes from 256 KiB to 64 MiB. When staging through a pinned ring into ordinary host RAM, the host CPU copy is the bottleneck, and 256 KiB pieces benefit from non-temporal stores.
- **What to do:** Use mapped huge-page buffers for bulk host transfers (weights, KV/prompt caches, image/video frames, audio waveforms) and keep host ring copies to ~2 threads with non-temporal stores on 256 KiB chunks.
- **Numbers:** Untouched mapped huge pages: 24.0 GiB/s D2H, 23.2–23.8 GiB/s H2D; standard host-malloc buffers: 12.1–12.3 GiB/s D2H, 10.7–10.9 GiB/s H2D; pinned ring copy: 14.9–16.1 GiB/s (2 threads) vs ~10 GiB/s (6 threads), 20.4 vs 11.2 GiB/s with non-temporal stores on 256 KiB chunks; pinning 4 × 64 MiB took 17 ms.
- **Source:** Direct host-link probe (`--probe-copy 4`) on HL-225 PCIe Gen4 x16 (A).

### [G2-003] MME systolic tile geometries, 128 B cache-line ports, and aspect-ratio utilization
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** The 4 physical MME cores (2 master/slave pairs: SW+SE and NW+NE) operate as configurable output-stationary systolic arrays with 128 B memory cache lines (`c_cl_size = 128`, 5 SBTE read ports and 2 WB write ports per DCORE, 4 FP32 accumulators). Each input port fetches 128 elements in FP8 or 64 elements in BF16/FP16/FP32, and each output port handles 128 elements. The array reconfigures across `4×H` (128×1024 BF16), `2×H` (256×512 BF16), `2×W` (512×256 BF16), and `4×W` (1024×128 BF16) geometries (and 256×256 / 128×512 / 512×128 in FP8).
- **What to do:** Align matrix/channel FCD (dim 0) to multiples of 128 B (64 BF16 or 128 FP8 elements) and pick MME geometry (`4×H`, `2×H`, `2×W`, `4×W`) to match the output tile aspect ratio so narrow FCDs (small channel counts in audio/vision or small batches) do not drop to 50% port utilization.
- **Numbers:** `c_cl_size = 128 B`; `c_mme_dcore_matrix_width_in_bytes = 512`; `c_mme_dcore_matrix_height_in_bytes = 256`; `c_mme_sb_nr = 5`; `c_mme_wb_nr = 2`; `c_mme_sb_size = 2,768`; narrow FCD (128 BF16 elements under 4×H) drops utilization to 50%.
- **Source:** `specs/gaudi2/mme.h`; `mme/src/gaudi2/gaudi2_geo_attr.cpp`; `mme/tests/unit_tests/mme_brain_test.cpp` (B).

### [G2-004] MME native 1D/2D/3D/4D convolutions, transposed conv, and 5D batched GEMM
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Gaudi 2 MME natively executes up to 4D convolutions (`c_mme_max_conv_dims = 4`) on 5D tensors (`c_mme_max_tensor_dims = 5`), including forward conv (`fwd`), strided and dilated conv, transposed conv (`dedx` / `transposed_dedx`), and 3D/4D/5D batched GEMM (`bgemm`) with broadcast batch dimensions directly through hardware nested loop descriptors (`e_mme_conv_loop_0..3`, `tetris_loop`, `outer_loop`) without materializing an `im2col` buffer in HBM.
- **What to do:** Map 1D audio convolutions (ASR front-ends, neural audio codecs, vocoders), 2D image convolutions (ViT patchify, U-Net/VAE), 3D video convolutions (causal 3D VAEs, spatio-temporal patchify), and multi-head attention `bgemm` directly to MME descriptors with channels/features in dim 0 (FCD).
- **Numbers:** Up to 4 conv spatial dimensions and 5 tensor dimensions (`c_mme_max_conv_dims = 4`, `c_mme_max_tensor_dims = 5`); 7 hardware loop-mask levels (`e_mme_gemm_loop` through `e_mme_outer_loop`).
- **Source:** `specs/gaudi2/mme.h`; `mme/mme_reference/mme_reference.h`; `synapse/doc/training/op_def/02_matrix_operations/batch_gemm_dedx.pbtxt` (B).

### [G2-005] MME numeric rules: matching input dtypes, zero-cost transpose, FP8 biases, and reduction limits
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** MME supports FP16, BF16, FP32, FP32-IEEE, TF32, FP8-143, and FP8-152 (no INT8/INT4), always accumulates in FP32 with fixed Round-to-Nearest-Even (RNE) EU/accumulator rounding, and requires identical input data types (`inputA == inputB`, no mixed FP8×BF16 MME inputs). MME integrates zero-overhead input transpose engines (`transpose_a`/`transpose_b`), on-the-fly output precision cast (with RNE, RZ, RU, RD, stochastic `rs`, `rhaz`, or FP8-only `rsn` using 256 LFSR seeds), and hardware `reduction_add` writes. FP8-143 caps finite values at 240 (exponent 15 is NaN) and restricts input/output exponent bias to `{3, 7, 11, 15}`; FP8-152 requires input bias `15` and output bias `1..30`. Hardware `reduction_add`/`atomicAdd` is unsupported for FP8 outputs.
- **What to do:** Never target integer or mixed-dtype MME GEMMs; use MME's native input transpose instead of separate transpose passes; quantize FP8-143 tensors to power-of-two hardware biases `{3, 7, 11, 15}` with magnitudes <= 240; and emit BF16/FP16/FP32 when using split-K MME reduction-add.
- **Numbers:** FP8-143 max finite 240, legal biases `{3, 7, 11, 15}`; FP8-152 input bias `15`, output bias `1..30`; 256 LFSR seeds (`MME_NUM_OF_LFSR_SEEDS = 256`); 0 extra transpose pass for `transpose_a`/`transpose_b`.
- **Source:** `mme/src/gaudi2/mme_descriptor_generator.cpp` (lines 1050–1120); `mme/mme_reference/chip_fma/gaudi2_fma.cpp`; `specs/gaudi2/mme.h` (B).

### [G2-006] Dedicated on-die media decoders (10 engines: JPEG, H.264, HEVC, VP9 + resize/crop)
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Gaudi 2 integrates 10 independent hardware media decoder engines (`NUM_OF_DEC_PER_DCORE = 2` across 4 DCOREs = 8 DCORE decoders plus `NUM_OF_PCIE_VDEC = 2` PCIe VDECs) based on `VC8000D`/`JPEGD` silicon. They decode JPEG/Progressive JPEG (YUV400/411/420/422/440/444), H.264/AVC (up to H10P), H.265/HEVC, and VP9 in hardware, with an integrated post-processing (`PP`) pipe supporting resize (bilinear, bicubic, Lanczos, box, spline, nearest), crop, and YUV-to-RGB interleaved or planar output directly into HBM concurrently with MME/TPC execution.
- **What to do:** Offload image and video bitstream decoding, color-space conversion, and initial resize/crop onto the dedicated media decoders rather than host CPUs or TPC kernels; keep hardware scale factors <= 9× and crop dimensions >= 48×48 pixels to stay on the fast hardware path.
- **Numbers:** 10 media decoders (8 DCORE + 2 PCIe VDEC); 4 codecs (JPEG, H.264, HEVC, VP9); optimal scale factor <= 9×; crop floor 48×48 px.
- **Source:** `drivers/accel/habanalabs/include/gaudi2/gaudi2.h`; `coral-sim/header/gaudi2/fs_core/fs_decoder.h`; `habana-docs` v1.24.0 `Media_Pipeline/{Decoder,Video_Decoder}.html`; Intel Gaudi 2 Whitepaper (B).

### [G2-007] Dedicated hardware image rotator engines (`ROT0`, `ROT1`)
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Gaudi 2 includes 2 independent hardware rotator engines (`NUM_OF_ROT = 2`: `ROT0`, `ROT1`) that run concurrently with MME, TPC, and eDMA. Each rotator executes hardware 2D rotation, affine transforms (scale, shear, flip/reflection), perspective projection, and dense or sparse mesh/distortion warping with bilinear or nearest-neighbor interpolation and programmable background or boundary-repeat padding in fixed-point or FP32 coordinates.
- **What to do:** Offload 2D geometric image/video warps, affine alignment, and bilinear resampling to `ROT0`/`ROT1` in vision pipelines instead of burning TPC cycles; do not attempt to use ROT engines for general tensor math or LLM compute.
- **Numbers:** 2 rotator engines (`ROT0`, `ROT1`); 4 transform modes (rotation, affine, projection, mesh); 2 interpolation modes (bilinear, nearest); up to 8192×8192 image dimensions in IRT spec.
- **Source:** `drivers/accel/habanalabs/include/gaudi2/gaudi2.h`; `drivers/accel/habanalabs/gaudi2/gaudi2.c`; `func-sim/agents/irt/IRTsim9/src/IRT.h`; `synapse/tests/gc_tests/platform_tests/gaudi_tests/gaudi2_rotate_tests.cpp` (B).

### [G2-008] Integrated 24 × 100 Gbps RoCEv2 RDMA NICs with tensor-semantic HBM/SRAM access
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Each HL-225 integrates 24 × 100 Gbps RoCEv2 RDMA NICs directly on-die (2.4 Tbps unidirectional / 4.8 Tbps bidirectional). In an 8-card HLBA-225/HLS2 baseboard, 21 ports form a non-blocking all-to-all mesh (3 × 100 Gbps = 300 Gbps per peer card) and 3 ports face outward for scale-out. The NICs read and write local and remote HBM/SRAM in tensor semantics and synchronize via hardware Sync Objects without host CPU intervention.
- **What to do:** Overlap multi-card tensor-, expert-, sequence-, or frame-parallel collectives (all-reduce, all-gather, all-to-all) concurrently with MME and TPC slices by issuing tensor-aligned RDMA transfers synchronized through hardware SOBs.
- **Numbers:** 24 × 100 Gbps RoCEv2 ports (2.4 Tbps uni / 4.8 Tbps bi); 21 internal scale-up ports (300 Gbps per peer in 8-card mesh); 3 external scale-out ports.
- **Source:** Intel Gaudi 2 Whitepaper (p. 6, 10); `HLS-Gaudi2-Datasheet-2022.pdf.md` (B).

### [G2-009] 48 MiB software-managed on-die SRAM and non-coherent memory hierarchy
- **Category:** memory
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Gaudi 2 provides 48 MiB of shared on-die SRAM accessible by MME, TPC, eDMA, and NICs, but has no hardware-coherent L1/L2 data cache across engines. Each TPC core has only private local memories (SLM/VLM) and a private non-coherent L0 cache, with 256 B global vector access granularity averaging one 2048-bit vector load or store every 4 cycles per TPC.
- **What to do:** Explicitly stage reused tiles (weights, conv halos, attention blocks, diffusion latents, audio STFT frames) in the 48 MiB SRAM with double-buffered eDMA prefetching to feed MME and TPC at multi-TB/s SRAM bandwidth instead of re-reading HBM.
- **Numbers:** 48 MiB on-die SRAM; `libSynapse` 1.24.1 HAL cost model: 6,554 GB/s SRAM, 1,945 GB/s HBM, 970 GB/s DMA (spec HBM 2,450 GB/s; whitepaper SRAM >10 TB/s); 256 B TPC global access granularity (1 vector / 4 cycles avg).
- **Source:** Intel Gaudi 2 Whitepaper; `habana-docs` v1.24.0 `TPC_User_Guide/Processor_Architectural_Overview.html` (B); `libSynapse` 1.24.1 HAL reader (`getSramBwGBps`, `getHbmBwGBps`, `getDmaBwGBps`) (C).

### [G2-010] eDMA vs PDMA engines: 5D strided copy, hardware transpose, memset, and D2D routing
- **Category:** memory
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Gaudi 2 has 8 internal eDMA engines (2 per DCORE) and 2 PCIe PDMA engines (`PDMA_0`, `PDMA_1`). Internal eDMA engines execute linear 1D copies, non-contiguous 5D strided tensor copies, hardware transpose (`te_numrows`), zero-read hardware `memset`, and hardware write-reduction (`hb_wr_reduction`) between HBM and SRAM concurrently with MME and TPC. Stock runtime `DRAM_TO_DRAM` copies route to a single `PDMA_0` engine rather than the 8 eDMAs.
- **What to do:** Target the internal eDMA engines for high-bandwidth HBM↔SRAM staging, zero-fills, and layout transposes (such as NCHW↔NHWC for vision/video or `[B, T, C]`↔`[B, C, T]` for audio) rather than TPC memcpy kernels or single-engine PDMA D2D copies.
- **Numbers:** 8 eDMA engines (2 per DCORE) + 2 PDMA engines; 5D tensor stride support; hardware transpose, memset, and write-reduction modes; single `PDMA_0` on stock SCAL D2D stream.
- **Source:** `drivers/accel/habanalabs/gaudi2/gaudi2.c`; `synapse/src/platform/gaudi2/graph_compiler/dma_descriptor_generator.cpp`; `Intel-Gaudi2-AI-Accelerators-whitepaper.pdf.md` (B); `libscal` 1.24.1 D2D stream config (C).

### [G2-011] `SW_L0CS` 256-byte cache-line streaming rule
- **Category:** memory
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** The `SW_L0CS` load switch (`0x1 << 5`, emitted as `ld_tnsr l0cs`) bypasses L0 retention. It improves throughput on true read-once streaming loads touching distinct 256 B cache lines, but hurts sub-line multi-read unpacks (such as `UNPCK_4_TO_8` reading bytes `0..127` then `128..255` of the same 256 B line) by evicting the line before the second half hits.
- **What to do:** Apply `SW_L0CS` only to read-once streaming loads across distinct 256 B lines; never place `SW_L0CS` on packed sub-line loads whose second half is read later in the loop.
- **Numbers:** Placing `SW_L0CS` on packed 4-to-8-bit dequant loads caused a -1.2% to -2.0% compute regression on card, immediately recovered on removal.
- **Source:** HL-225 card measurements (A) and `tpc-clang` `tpc-intrinsics.h` `SW_L0CS` definition (B).

### [G2-012] TPC 4-slot VLIW4 bundle architecture, SIMD widths, and 32-bit scalar/pointer ISA
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Each uncompressed Gaudi 2 TPC instruction is a 32-byte (256-bit) 4-slot VLIW bundle (`SPU | VPU | LDU | STU`; optionally 16-byte compressed). VPU executes 2048-bit (256 B) SIMD across FP32, BF16, FP16, FP8 (E4M3/E5M2), INT32, INT16, INT8, and UINT8 (64×32b, 128×16b, or 256×8b ops/cycle) plus dual-issue `x2` vector ops. All scalar registers (`S0..S63`) and C pointers are 32-bit (`__SIZEOF_POINTER__ == 4`, no native 64-bit integer type); 64-bit HBM/SRAM addresses exist only in hardware tensor descriptors (`BASE_ADDR_LOW/HIGH`) and opaque `gen_addr` pointers.
- **What to do:** Pack independent SPU, VPU, LDU, and STU work into every loop bundle, keep dim-0 vector widths aligned to 256 B, and never cast a 64-bit HBM address to a raw C pointer (it silently truncates to a 32-bit local-memory `ld_l`/`st_l` offset).
- **Numbers:** 32 B uncompressed / 16 B compressed VLIW4 bundle; 256 B SIMD width (64×FP32/I32, 128×BF16/FP16/I16, 256×FP8/I8/U8); `__SIZEOF_POINTER__ = 4`.
- **Source:** `tpc_llvm` `TPCDisassembler.cpp`, `TPCInstrLayout.cpp`, `TPCInstrDecomposer.h`; Intel Gaudi 2 Whitepaper (p. 10) (B).

### [G2-013] TPC 5D hardware tensor AGU, OOB padding/culling, RMW atomics, and 16-tensor limit
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Each Gaudi 2 TPC launch exposes up to 16 hardware tensor descriptors (`TPC_NUM_OF_KERNEL_TENSORS = 16`), each supporting 1–5 dimensions (`int5` Cartesian coordinates), 32-bit per-dim sizes/strides, and `last_dim64` for tensors exceeding 4 GiB. Hardware AGUs automatically return `PADDING_VALUE` (or edge-duplicate via `dup_oob`) on out-of-bounds `ld_tnsr` reads and automatically cull out-of-bounds `st_tnsr` writes (including partial culling along dim 0). Descriptors also support hardware atomic read-modify-write stores (`rmw_set`/`rmw_op`).
- **What to do:** Rely on hardware OOB padding and write culling instead of inner-loop boundary branches for ragged sequence tails, 2D image tiles, 3D video blocks, and 1D audio frames; align vector loads/stores along dim 0 (FCD) and keep kernel tensor count <= 16.
- **Numbers:** Max 16 tensors per kernel; 5 dimensions per tensor (`int5`); hardware `PADDING_VALUE`, `dup_oob`, `last_dim64`, and `rmw_op` fields in `reg_tensor_config`.
- **Source:** `specs/gaudi2/asic_reg_structs/tpc_tensor_regs.h`; `specs/gaudi2/gaudi2_tpc_descriptor.h`; `habana-docs` v1.24.0 `TPC_User_Guide/TPC_Programming_Model.html` (B).

### [G2-014] TPC VRF budget (40 vector registers) vs dual-half VLIW overlap
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Each TPC core exposes 40 VRF, 64 SRF, 32 IRF (`int5`), and 16 VPRF registers. Holding more than ~16–20 live vectors across a hot loop triggers `st_l_v`/`ld_l_v` VLM spill storms; conversely, cutting tile width too aggressively sacrifices cross-half LD/VPU/ST VLIW overlap.
- **What to do:** Keep live vector state within VRF headroom, inspect `-S` disassembly for `st_l_v`/`ld_l_v` spills, and verify the tile-width sweet spot on card rather than optimizing spill count in isolation.
- **Numbers:** 40 VRF, 64 SRF, 32 IRF, 16 VPRF per TPC; dual-half chunking beat a 0-spill half-width variant by ~1.6 ms/tile (522.2 ms vs 524.0 ms) due to LD/VPU/ST overlap across halves.
- **Source:** Vendor Gaudi 2 TPC ISA documentation (B) and HL-225 card measurements (A).

### [G2-015] TPC local memory caps (16 KiB SLM, 80 KiB / 16 KiB VLM) and 64 KiB `.text` limit
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** On Gaudi 2 (`-march=gaudi2`), each TPC core has `MAX_SLM = 16,384 B` (16 KiB scalar local memory, not the 1 KiB Gaudi 1 cap) and `MAX_VLM = 81,920 B` (80 KiB Large VLM) when zero SFU lookup tables are used. Calling any SFU LUT intrinsic (such as `v_rsqrt_f32`, `v_reciprocal_f32`, or `lookup_1c`/`lookup_2c`) triggers Small VLM mode and caps total VLM—including silent compiler register spills—at 16,384 B (16 KiB, not 64 KiB). Kernel `.text` must remain strictly below 65,536 B (64 KiB).
- **What to do:** Check true VLM consumption from the highest constant `ld_l_v`/`st_l_v` address in `-S` disassembly, keep `.text < 65,536 B`, stay <= 16 KiB VLM (12 KiB leaves 4 KiB spill headroom) when calling SFU LUTs, or use table-free polynomial/Newton-Raphson approximations to unlock the full 80 KiB VLM for caching weights, conv patches, or FFT/audio buffers.
- **Numbers:** `MAX_SLM = 16,384 B`; `MAX_VLM = 81,920 B` (0 LUTs) vs `16,384 B` (any SFU LUT); `.text < 65,536 B`; replacing LUT `rsqrt` with table-free math unlocked 64 KiB VLM caching (+3.51% compute gain on card: 513.444 ms vs 532.115 ms).
- **Source:** `tpc_llvm` `Targets/TPC.cpp`, `ToolChains/TPC.cpp` (`-slm 16`), `tpc-clang` 1.24.2 Small VLM diagnostic (B/C); HL-225 card measurements (A).

### [G2-016] TPC hardware SFU transcendentals, LUT cache interval groups, and user LUTs
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Gaudi 2 TPC provides hardware LUT instructions (`lookup_1c`, `lookup_2c`, `get_lut_entry_and_interval_start`, `calc_fp_special`) accelerating FP32 `recip` (2 ULP), `sqrt` (2 ULP), `rsqrt` (3 ULP), `exp`/`exp_cephes` (1–2 ULP), `log`/`log2` (3 ULP), `pow2` (2 ULP), `tanh` (3 ULP), `sin`/`cos` (2 ULP), `sigmoid` (16 ULP), plus INT8/INT16 `tanh`/`sigmoid`/`exp`, and custom user-defined LUTs via auxiliary tensors. The hardware LUT cache holds a bounded set of special-function IDs per interval group; exceeding capacity or alternating functions from different interval groups causes costly LUT cache misses (flagged by `TPCLutCacheCounter`).
- **What to do:** Use hardware SFU LUTs for audio FFT `sin`/`cos` twiddles, log-mel `log`/`exp`, diffusion sinusoidal embeddings, RoPE, and activations when VLM <= 16 KiB, but batch calls to one LUT function across a tile rather than alternating different LUTs per short row group.
- **Numbers:** 1–3 ULP for `exp`/`log`/`sin`/`cos`/`recip`/`sqrt`/`rsqrt`/`tanh`, 16 ULP for `sigmoid`; alternating sigmoid and `rsqrt` LUTs every 16 rows cost 386.5 us per 256-row wave on card.
- **Source:** `habana-docs` v1.24.0 `TPC_User_Guide/Built_in_Functions.html`, `TPC_Intrinsics_Guide/{Arithmetic,LUT}.html`; `tpc_llvm` `lut-warn/gaudi2/*.c`, `TPCLutCacheCounter.cpp` (B); HL-225 wave measurement (A).

### [G2-017] TPC vector shuffle, group-move, and pack/unpack primitives
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Gaudi 2 TPC VPU provides single-instruction in-register lane rearrangement for 8-bit, 16-bit, and 32-bit vectors (`v_shuffle`, `v_mov_group` / `mov_g`, `v_pack`, `v_unpack`, `ld_tnsr_low`/`high`/`partial`) operating across the full 2048-bit vector without spilling to VLM.
- **What to do:** Use `v_shuffle`, `v_mov_group`, and `v_pack`/`v_unpack` for audio FFT/IFFT butterflies and complex real/imag interleaving, RoPE even/odd pair rotation, 2D/3D patch-merge or pixel-shuffle in vision/video VAEs, in-register horizontal reductions, and 4-bit/8-bit weight unpacking.
- **Numbers:** 256 B vector width across 8-bit (256 lanes), 16-bit (128 lanes), and 32-bit (64 lanes) shuffle/group-move/pack-unpack ops.
- **Source:** `tpc_llvm` `clang/test/RC99/Intrinsics/gaudi2/mov_group/`; `habana-docs` v1.24.0 `TPC_User_Guide/Built_in_Functions.html` and `TPC_Intrinsics_Guide/index.html` (B).

### [G2-018] `madd.f32 x2` 6-cycle pipeline latency vs 40-register VRF spill limit
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** On Gaudi 2, dual-issue `madd.f32 x2` has 6-cycle latency, so 4 independent accumulation chains leave a 2-cycle bubble; however, widening to 6 chains in `tpc-clang` 1.24.2 overflows the 40-register VRF and triggers VLM spill traffic that costs more than the eliminated NOPs.
- **What to do:** Never widen vector accumulation chains solely to eliminate pipeline NOPs in `-S` output if doing so introduces `st_l_v`/`ld_l_v` VRF spills; keep zero-spill chain counts and verify any widening on card.
- **Numbers:** 6-cycle `madd.f32 x2` latency; widening 4 chains to 6 chains removed 10/10 Horner NOPs per chunk in `-S`, but raised spills (`st_l_v` 12->18, `ld_l_v` 16->34) and regressed +2.18 ms/tile on HL-225 (522.917 ms vs 520.736 ms).
- **Source:** `tpc-clang` 1.24.2 disassembly (C) and HL-225 card measurements (A).

### [G2-019] No VRF-to-SRF register move and `bool64`-predicated `st_tnsr` partial-store penalty
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** VLM and SLM are separate address spaces with no direct VRF-to-SRF register move instruction, and `bool64`-predicated `st_tnsr` sets `partialStore` in `.tpc_metadata` with a hardware partial-store performance penalty.
- **What to do:** Keep inner vector loops branchless using `v_*_cmp_*_b` (`bool64` predicate) with vector-predicated `_vb` ops (for example `v_i32_or_vb` / `v_i32_xor_vb`, not `_b`, for `bool64` predicates), and avoid `bool64`-predicated `st_tnsr` in hot loops (rely on hardware tensor OOB culling instead).
- **Numbers:** `TPCProgramHeader::partialStore` at `.tpc_metadata` bytes 42–43.
- **Source:** Vendor `tpc-intrinsics.h` and `tpc_elf_api.hpp` (B); HL-225 card verification (A).

### [G2-020] 4-deep hardware `loop` nesting with conditional latch jump triggers `TPC0_ECC_DERR` (#1321)
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** A 4-deep hardware `loop` nest on Gaudi 2 containing a conditional `jmpr` inside an inner loop jumping directly to that loop's closing label deterministically triggers critical uncorrectable `TPC0_ECC_DERR` (`address: 0x0`, `Syndrome: 0x0`, `wrapper id 15`, `block id 0xc00b`) and resets the card, even when `libtpcsim` passes 100% bit-exact with 0 errors and `stale_s0 = none`.
- **What to do:** Avoid 4-deep hardware `loop` nests (`tpc-clang` `loop` depth = 4, the hardware loop-stack depth limit), especially with conditional `jmpr` branches to loop-closing labels or branchy >200-bundle bodies inside nested loops. Always inspect disassembly loop nesting depth (keep `<= 3`, prefer `<= 2`) because `libtpcsim` does not model this silicon fault.
- **Numbers:** Deterministically reproduced across 3 independent HL-225 cards on a 4-deep loop nest (outer 860 bundles, 765, 212, 20 bundles with `jmpr` to loop latch); flattening the path into specialized depth-2 loops (111 bundles, no latch `jmpr`) passed cleanly with 0 ECC faults across cards.
- **Source:** Issue `#1321` multi-card silicon A/B proof (A), disassembly (C), and upstream `habanalabs` `gaudi2_handle_ecc_event` (B).

### [G2-021] Never load global memory that the same TPC launch stored (even with semaphore fence)
- **Category:** correctness
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-24
- **Fact:** A TPC kernel that reads back from HBM an address written earlier in the same launch can observe stale bytes even after the documented atomic semaphore fence. The hazard is timing-sensitive and may pass quiet-card checks while failing under concurrent MME traffic. In addition, scalar `st_g` in multi-TPC kernels causes non-coherent 256 B scalar-L1 false sharing.
- **What to do:** Never read back global memory written by the same launch (in-place read-before-write per address is safe); carry intermediates in registers or VLM/SLM, restrict scalar `st_g` to 1-TPC kernels, and stress-test kernels with concurrent MME traffic.
- **Numbers:** Up to 182 of 1,000 launches returned wrong bytes under concurrent MME traffic with intra-launch read-back (0 of 1,000 without read-back); 256 B scalar-L1 line size.
- **Source:** HL-225 concurrent-MME stress measurement (A).

### [G2-022] Hoist `int5` coordinates and use `s_*_ld_g_inc` for sequential global scalar scans
- **Category:** compiler
- **State:** verified
- **Evidence:** C
- **Date:** 2026-12-30
- **Fact:** Rebuilding `(int5){...}` coordinate literals inside inner loops emits `set_indx` bursts (~30 instructions/iter). Repeated scalar global loads via `gen_addr` similarly waste SPU slots compared with incrementing pointer loads.
- **What to do:** Hoist `int5` coordinate initialization outside the loop and step a single dimension per turn (`c[0] += 128`), and use `s_*_ld_g_inc` for sequential scalar global scans.
- **Numbers:** ~30 `set_indx` ops/iter removed when hoisting `int5` coordinates out of inner loops.
- **Source:** Vendor `tpc-intrinsics.h` (B), `tpc-clang` 1.24.2 disassembly (C), and HL-225 card measurements (A).

### [G2-023] `tpc-clang` scheduling: 4-bundle scalar latency, cross-space memory order, and `if`-conversion
- **Category:** compiler
- **State:** verified
- **Evidence:** C
- **Date:** 2026-12-27
- **Fact:** In `tpc-clang` 1.24.2 (`-march=gaudi2 -O2`) disassemblies of inner loops, dependent scalar ops are spaced 4 VLIW bundles apart, the scheduler does not hoist loads ahead of earlier stores even across distinct address spaces (limiting overlap without guaranteeing ordering), pure `if` bodies compile to predicated straight-line code (both sides execute) while counted loops retain branches, and small local edits can shift an unrelated basic block's cycle count by 5–40%.
- **What to do:** Compute loop bounds early in the outer turn rather than right before the loop, write independent loads before stores in source order, and inspect `-S` plus benchmark on card after every edit.
- **Numbers:** 4-bundle scalar latency; computing a loop bound immediately before an inner loop cost 22 bundles per turn; local edits observed shifting unrelated blocks 5–40% in `libtpcsim` 1.24.2.
- **Source:** `tpc-clang` 1.24.2 disassembly and `libtpcsim` analysis (C).

### [G2-024] `tpc-clang` miscompiles consecutive adds to two different dimensions of one `int5`
- **Category:** compiler
- **State:** verified
- **Evidence:** C
- **Date:** 2026-12-27
- **Fact:** `tpc-clang` 1.24.2 (`-march=gaudi2 -O2`) folds consecutive adds with different constants on two dimensions of the same `int5` (e.g. `cc[1] -= 16; cc[2] += 1;`) into one wrong `add.i32 b00110 I, 0x1, I`, dropping the first offset and applying the second constant to both dimensions.
- **What to do:** Keep multi-dimension indices in separate scalars and assign each dimension explicitly (`cc[1] = 16 * b; cc[2] = ct;`), or step only one dimension per coordinate. Always check outputs on the simulator after coordinate edits.
- **Numbers:** Millions of differing output bits in `libtpcsim` 1.24.2 when two dimensions were updated consecutively on one `int5`.
- **Source:** `tpc-clang` 1.24.2 disassembly and `libtpcsim` 1.24.2 bit-comparison (C).

### [G2-025] `__local__` VLM arrays in TPC-C++ require primitive vector types
- **Category:** compiler
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** In `tpc-clang` 1.24.2 (`-x c++ -march=gaudi2`), declaring `__local__` VLM (address space 2) arrays with struct vector wrappers such as `float128` fails compilation; VLM arrays must use primitive vector types such as `float64` or `bfloat128`.
- **What to do:** Flatten `__local__ float128[N]` buffers to `__local__ float64[2 * N]` (or `bfloat128[N]`) when caching wide vectors in VLM.
- **Numbers:** Flattening `float128[N]` to `float64[2 * N]` compiles cleanly in `tpc-clang` 1.24.2 and enables 64 KiB VLM caching.
- **Source:** `tpc-clang` 1.24.2 (`-x c++`) compilation check (B/C).

### [G2-026] Never branch on rare events inside a hot VLIW inner loop
- **Category:** compiler
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Guarding a rare boundary event inside a hot VLIW inner loop slows down every common iteration through extra scalar/predication overhead and lost 4-slot bundle packing.
- **What to do:** Peel or handle rare boundary iterations outside the hot inner loop (while respecting the 64 KiB `.text` cap).
- **Numbers:** Checking a 1-in-60 `is_last` condition inside a hot inner loop regressed the other 59 tiles (-0.39% overall compute on card).
- **Source:** HL-225 card measurements (A).

### [G2-027] Hardware Sync Manager (8,192 SOBs & 2,048 Monitors per DCORE) and ARC orchestration
- **Category:** scheduling
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Each of the 4 DCOREs contains a hardware Sync Manager with 8,192 Sync Objects (`DCORE_NUM_OF_SOB = 8192`) and 2,048 Monitors (`DCORE_NUM_OF_MONITORS = 2048`), directly addressable over the LBU bus by all 6 Scheduler ARCs (4 `ARC_FARM` + 2 MME schedulers) and all engine ARCs (TPC, MME, eDMA, ROT, PDMA, NIC). Engines signal completion by incrementing SOBs and arm Monitors to release dependent engines entirely on-device without host CPU round-trips.
- **What to do:** Pipeline heterogeneous multi-stage inference graphs (e.g., Decoder/ROT → TPC normalize → MME conv/GEMM → TPC activation, or audio STFT → MME → TPC) on-device using SOB/Monitor fences rather than host-synchronized launches.
- **Numbers:** 8,192 SOBs and 2,048 Monitors per DCORE (32,768 SOBs / 8,192 Monitors total across 4 DCOREs); 6 Scheduler ARCs.
- **Source:** `drivers/accel/habanalabs/gaudi2/gaudi2P.h`; `drivers/accel/habanalabs/include/gaudi2/gaudi2.h`; `scal/src/platform/gaudi2/scal_data_gaudi2.h` (B).

### [G2-028] Heterogeneous MME/TPC overlap law and exposed critical-path stacking
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Because MME, TPC, eDMA, ROT, and Media Decoders execute concurrently on Gaudi 2, shortening a TPC kernel that is completely hidden behind a longer concurrent MME window or HBM random-gather latency yields ~0 ms end-to-end wall gain, whereas optimizations on unoverlapped critical-path TPC overhang or dependent post-MME epilogues stack linearly. Likewise, specializing a branch without measuring its runtime hit rate wastes effort on cold paths.
- **What to do:** Profile per-engine active windows (`mme`, `tpc`, `both`, `idle`) and DAG dependencies before editing kernels; optimize exposed critical-path overhang rather than hidden work, and measure runtime branch frequencies on real inputs before adding fast paths.
- **Numbers:** Hidden TPC edits (20->0 spills, 350->307 `set_indx`) measured -0.15 ms to +0.11 ms (~0 ms); critical-path edits stacked linearly to -19.89 ms wall (-20.15 ms compute, +3.72%); generalizing a 0.8%-hit branch (+0.58%) to all non-zero cases jumped gain to +2.28%–+2.60%.
- **Source:** HL-225 card measurements (A).

### [G2-029] DAG issue order must feed MME early and avoid DFS starvation
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** In heterogeneous MME+TPC DAGs, high DFS `locality`, negative `fanout`, or vector-first priority finishes single narrow chains before launching parallel feeders, starving MME/TPC overlap.
- **What to do:** Prioritize keeping MME saturated and unlocking parallel branches; verify priority weights and custom `.order` schedules against the default MME-fed schedule on card before assuming they win.
- **Numbers:** On a 1,773-node DAG, listed order regressed -10.83%, DFS locality (`locality=256, fanout=-32`) regressed -7.38%, and vector-first regressed -5.58% relative to an MME-fed schedule.
- **Source:** HL-225 card measurements (A).

### [G2-030] Dynamic load balancing eliminates `gcd(24, N)` TPC core skew
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** When a TPC kernel partitions work units statically across the 24 active TPC cores and the active dimension shares a common factor with 24 (or leaves a small remainder tail), cores receive uneven work and the slowest core sets launch latency.
- **What to do:** Partition active work units dynamically across all 24 TPC cores (or flatten 2D/3D spatial/batch/channel work items into a balanced grid across 24 cores) so tail waves stay evenly loaded.
- **Numbers:** 24 active TPC cores; dynamic active-row load balancing paired with VLM caching, `x2` dual-issue, and `SW_L0CS` shaved -5.60 ms/tile (+3.43% wall / +3.39% compute) on HL-225.
- **Source:** HL-225 card measurements (A).
