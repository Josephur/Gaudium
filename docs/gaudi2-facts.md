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
- **Fact:** Vendor headers and specifications document 4 DCOREs, 25 TPC slots (7 in DCORE0 where `DCORE0_TPC_6` / ARC ID 30 is documented as an unmapped redundancy slot `/* DCORE0_TPC6 - Never present */`, and 6 each in DCORE1–3; there is no PCIe TPC) with up to 24 active TPC cores (`0xffffff` mask, single thread per core, 2048-bit VLIW4 SIMD), 4 physical MME cores (1 per DCORE) organized into 2 logical master/slave pairs, 8 internal eDMA engines (2 per DCORE) plus 2 PCIe PDMA engines, up to 10 hardware media decoders (8 DCORE + 2 PCIe VDEC; 9 active when 1 spare is binned), 2 hardware image rotators, 68 driver/SCAL-mapped ARC IDs (6 Scheduler ARCs + 62 QMAN engine ARCs, with active enablement set by the live configuration), 24 × 100 Gbps RoCEv2 NICs, 96 GiB HBM2e (6 × 16 GiB stacks), and 48 MiB shared software-managed on-die SRAM (B). A four-card HL-225 PCIe/sysfs probe observes PCI ID `0x1da3:0x1020` (PCIe Gen4 x16), `1,650 MHz` reported maximum SoC clock, and PCIe resource apertures BAR0 (`256 MiB`), BAR2 (`16 KiB`), and BAR4 (`128 GiB`) (A).
- **What to do:** Design bandwidth-bound single-stream paths (e.g., decode or thin audio/vision layers) around HBM2e throughput, compute-bound dense/conv layers around MME/TPC overlap and 48 MiB SRAM reuse, allocate and access HBM through the driver's HBM allocation and DMA paths, and check active firmware capability gates before targeting fixed-function media or rotator engines.
- **Numbers:** Documented peaks (B): 432 TFLOPS BF16/FP16 MME; 865 TFLOPS FP8 MME; 11 TFLOPS BF16 TPC vector; 96 GiB HBM2e at 2,450 GB/s spec; 48 MiB SRAM; 68 mapped ARC IDs (6 sched + 62 engine); 128 B MME cache line; 256 B TPC vector width; 600 W OAM TDP. Observed HL-225 sysfs metadata (A): PCI `0x1da3:0x1020`, `1,650 MHz` max SoC clock, BAR0 `256 MiB`, BAR2 `16 KiB`, BAR4 `128 GiB`.
- **Source:** Intel Gaudi 2 Whitepaper; Intel Gaudi 3 Whitepaper (Gaudi 2 comparison table); `drivers/accel/habanalabs/include/gaudi2/gaudi2.h`; `scal/src/platform/gaudi2/scal_data_gaudi2.h`; `specs/gaudi2/mme.h` (B); four-card HL-225 PCIe/sysfs metadata probe (A).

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
- **Fact:** The Gaudi 2 geometry table lists output tiles in elements (fastest-changing dimension × spatial extent) of 128×1024 (`4×H`), 256×512 (`2×H`), 512×256 (`2×W`) and 1024×128 (`4×W`). The port model counts 128 FP8 or 64 BF16/FP16/FP32 elements per input port and 128 elements per output port. A 64-element FP32 input spans two 128 B cache lines.
- **What to do:** Align contiguous rows to 128 B when possible. Choose the geometry that minimizes unused tile space for the actual output shape and check the last tile separately.
- **Numbers:** 128 B cache line, 512 B × 256 B DCORE matrix dimensions, 5 SB read ports and 2 write ports per DCORE.
- **Source:** `specs/gaudi2/mme.h`, `Gaudi2GeoAttr::getPortSize` in `mme/src/gaudi2/gaudi2_geo_attr.cpp` and `EagerMmeBrain::getSupportedGeometries` in `synapse/src/eager/lib/chip_specification/gaudi2/mme_brain.h` (B).

### [G2-004] MME convolution loops, transposed convolution and batched GEMM
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** The Gaudi 2 MME descriptor has four convolution loop slots and supports tensors of up to five dimensions. The convolution parameters use up to three spatial axes for stride, padding and dilation. Forward and input-gradient operations can express convolution and transposed convolution. Batched GEMM can use the remaining dimensions above the two matrix axes for batches.
- **What to do:** Keep channels/features in dim 0 (FCD) so 1D audio convs, 2D image convs, 3D video convs, and multi-head `bgemm` match MME silicon layout; check which loop-mask modes are wired in `g2cf-arc-mme` before assuming a given conv descriptor mode is live.
- **Numbers:** `c_mme_max_conv_dims = 4` loop slots, up to 3 spatial axes, `c_mme_max_tensor_dims = 5` tensor dimensions.
- **Source:** `specs/gaudi2/mme.h`, `genPCLoops` in `mme/src/gaudi2/mme_agu_simulator.cpp`, `MmeBrain::shiftDimensions` in `mme/src/mme_common/mme_brain.cpp` and `mme/mme_reference/mme_reference.h` (B).

### [G2-005] MME input formats, transpose, FP8 biases and reduction limits
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** MME supports FP16, BF16, FP32, FP32-IEEE, TF32, FP8-143, and FP8-152 (no INT8/INT4), always accumulates in FP32 with fixed Round-to-Nearest-Even (RNE) EU/accumulator rounding, and requires identical input data types (`inputA == inputB`, no mixed FP8×BF16 MME inputs). MME integrates input transpose engines (`transpose_a`/`transpose_b`), on-the-fly output precision cast (with RNE, RZ, RU, RD, stochastic `rs`, `rhaz`, or FP8-only `rsn` using 256 LFSR seeds), and hardware `reduction_add` writes. The FP8-143 maximum finite magnitude depends on the exponent bias. FP8-152 requires input bias `15` and output bias `1..30`. Hardware `reduction_add`/`atomicAdd` is unsupported for FP8 outputs.
- **What to do:** Check the actual exponent bias before scaling FP8-143 values. Use the MME transpose flags where supported and choose a supported non-FP8 output for split-K reduction-add.
- **Numbers:** FP8-143 bias → maximum finite magnitude is 3 → 3840, 7 → 240, 11 → 15, 15 → 0.9375. FP8-152 input bias is 15 and output bias is 1..30. The MME has 256 LFSR seeds.
- **Source:** `expBiasTableFp8143` in `synapse/src/graph_compiler/passes/quantization_utils.cpp`, `mme/src/gaudi2/mme_descriptor_generator.cpp` (lines 1050–1120); `mme/mme_reference/chip_fma/gaudi2_fma.cpp`; `specs/gaudi2/mme.h` (B).

### [G2-006] Dedicated on-die media decoders (up to 10 VC8000D/JPEGD cores, driver-managed)
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Gaudi 2 integrates 10 fixed-function VeriSilicon Hantro `VC8000D`/`JPEGD` media decoder cores (8 DCORE decoders + 2 PCIe VDECs) with VCMD command-buffer frontends and integrated post-processors (`PP0`/`PP1`). Hardware silicon supports JPEG/Progressive JPEG (YUV400/411/420/422/440/444), H.264/AVC (H10P), H.265/HEVC, VP9, and post-decode crop/resize/YUV-to-RGB. Up to 1 core may be factory-binned (`PCIE_DEC1`, leaving 9 enabled cores with mask `0x1ff`). Unlike compute engines, `DEC` has no Stage-5 ARC slot and is mediated directly by the Linux driver via 4 KiB `VSI_CMD` apertures.
- **What to do:** Treat `DEC` as a driver-managed fixed-function block separate from ARC compute queues, query the live enabled decoder mask (9 or 10 cores) rather than assuming 10, and check G2CFirm's `CapabilityLevel` gate before targeting live silicon decode (currently `RegisterProbe` only on HL-225; JPEG/PP run in simulation and live video decode is gated pending Tier-A qualification).
- **Numbers:** 10 physical decoders (8 DCORE + 2 PCIe VDEC), `MAX_FAULTY_DECODERS = 1` (9 active `0x1ff` observed on HL-225); 64 B VCMD buffer alignment; 4 codecs in silicon (JPEG, H.264, HEVC, VP9).
- **Source:** `drivers/accel/habanalabs/include/gaudi2/gaudi2.h`; `coral-sim/header/gaudi2/fs_core/fs_decoder.h` (B); G2CFirm `docs/DEC.md` and `docs/STOCK_PARITY.md` (A/B).

### [G2-007] Dedicated hardware image rotator engines (`ROT0`, `ROT1`)
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Gaudi 2 includes 2 independent hardware rotator engines (`NUM_OF_ROT = 2`: `ROT0`, `ROT1`, ARC CPUs 43 and 44) that run concurrently with MME, TPC, and eDMA. In silicon, each rotator supports 2D rotation, affine transforms (scale, shear, flip/reflection), perspective projection, and dense or sparse mesh/distortion warping with bilinear or nearest-neighbor interpolation and programmable background or boundary-repeat padding.
- **What to do:** Use `ROT0`/`ROT1` for hardware image orientation turns in vision pipelines (G2CFirm `g2cf-arc-rot` qualifies all 8 discrete 90°/180° orientations through 1080p RGB, with one-pass half turns saving 25.3% vs two-pass), but check firmware capability before targeting interpolation, format conversion, or arbitrary affine/mesh warps; never target ROT for general tensor math or LLM compute.
- **Numbers:** 2 rotator engines (`ROT0`, `ROT1`); 4 silicon transform modes (rotation, affine, projection, mesh) up to 8192×8192; 8 discrete orientations qualified in G2CFirm `g2cf-arc-rot` (25.30% faster one-pass half turns on HL-225).
- **Source:** `drivers/accel/habanalabs/include/gaudi2/gaudi2.h`; `func-sim/agents/irt/IRTsim9/src/IRT.h` (B); G2CFirm `docs/STOCK_PARITY.md` and `docs/STAGE5_ROT_QUEUE.md` (A).

### [G2-008] Integrated 24 × 100 Gbps RoCEv2 RDMA NICs with tensor-semantic HBM/SRAM access
- **Category:** hardware
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Each HL-225 integrates 24 × 100 Gbps RoCEv2 RDMA NICs directly on-die (2.4 Tbps unidirectional / 4.8 Tbps bidirectional). In an 8-card HLBA-225/HLS2 baseboard, 21 ports form a non-blocking all-to-all mesh (3 × 100 Gbps = 300 Gbps per peer card) and 3 ports face outward for scale-out. The NICs read and write local and remote HBM/SRAM in tensor semantics and synchronize via hardware Sync Objects without host CPU intervention.
- **What to do:** Overlap multi-card tensor-, expert-, sequence-, or frame-parallel collectives (all-reduce, all-gather, all-to-all) concurrently with MME and TPC slices by issuing tensor-aligned RDMA transfers synchronized through hardware SOBs.
- **Numbers:** 24 × 100 Gbps RoCEv2 ports (2.4 Tbps uni / 4.8 Tbps bi); 21 internal scale-up ports (300 Gbps per peer in 8-card mesh); 3 external scale-out ports.
- **Source:** Intel Gaudi 2 Whitepaper (p. 6, 10); `HLS-Gaudi2-Datasheet-2022.pdf.md` (B).

### [G2-009] 48 MiB software-managed on-die SRAM, non-coherent hierarchy, and reuse break-even
- **Category:** memory
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Gaudi 2 provides 48 MiB (50,331,648 B) of shared software-managed on-die SRAM accessible by MME, TPC, eDMA, and NICs, with no hardware-coherent L1/L2 data cache across engines. Each TPC core has only private local memories (SLM/VLM) and a private non-coherent L0 cache, with 256 B global vector access granularity (~1 vector every 4 cycles avg per TPC). Placing the TPC barrier kernel in HBM (`full-sram.json`) exposes the entire 48 MiB (instead of losing the top 2 KiB reserved by stock SCAL). On HL-225, single-use HBM→SRAM eDMA staging loses to direct HBM reads, while double-buffered SRAM reuse of repeated tiles wins substantially.
- **What to do:** Check the SRAM size reported by the runtime before laying out buffers. Use the returned limit once, since it already accounts for the barrier. Read weights directly from HBM when used once per step; stage weights, conv halos, attention panels, diffusion latents, or audio frames in the 48 MiB SRAM with double-buffered eDMA banks only when each staged tile is reused multiple times across MME/TPC passes.
- **Numbers:** With a 48 MiB physical pool, the runtime reports 50,331,648 B with the barrier in HBM or 50,329,600 B with it in SRAM. 2,450 GB/s HBM2e spec vs >10 TB/s SRAM whitepaper spec; 256 B TPC global access granularity (1 vector / 4 cycles avg); HL-225 card measurements: single-use eDMA staging loses to direct HBM, while 17–19× reused weights in two-bank SRAM save 10.71–11.75% including copy time.
- **Source:** Gaudi 2 SCAL at `6de1f66a`, `scal/include/scal.h` (`SCAL_RESERVED_SRAM_SIZE_H6`) and `scal/src/platform/gaudi2/scal_init_gaudi2.cpp` (`getSRAMSize`, `loadTPCNopKernel`) (B). Intel Gaudi 2 Whitepaper; `habana-docs` v1.24.0 `Processor_Architectural_Overview.html` (B); G2CFirm `docs/DIRECT_SCAL_SRAM_PLACEMENT.md` and `docs/STOCK_PARITY.md` #76 (A).

### [G2-010] eDMA (5 compute + 3 network) vs PDMA (2 PCIe): 5D strided copy, transpose, and memset
- **Category:** memory
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-30
- **Fact:** Gaudi 2 has 8 internal eDMA engines (2 per DCORE) and 2 PCIe PDMA engines (`PDMA_0` RX, `PDMA_1` TX). In G2CFirm's compute profile, 5 eDMA engines are allocated to compute (`g2cf-arc-edma`, supporting SRAM banks, ticketed streams, hardware write completions, and up to 1,024 gated transfers) and 3 eDMA engines serve network/collective traffic (`EDMA_PM`, `EDMA_SM`, `EDMA_SLAVE`). In silicon, eDMA engines execute linear 1D copies, non-contiguous 5D strided tensor copies, hardware transpose (`te_numrows`), zero-read hardware `memset`, and hardware write-reduction (`hb_wr_reduction`) between HBM and SRAM concurrently with MME and TPC.
- **What to do:** Size on-card compute DMA parallelism around the 5 compute eDMA engines for HBM↔SRAM staging, zero-fills, and layout transposes (such as NCHW↔NHWC for vision/video or `[B, T, C]`↔`[B, C, T]` for audio) instead of burning TPC cycles on `memcpy`; reserve `PDMA_0`/`PDMA_1` for host↔device transfers.
- **Numbers:** 8 physical eDMA engines (5 compute + 3 network in G2CFirm compute profile); 2 PCIe PDMA engines (`PDMA_0`, `PDMA_1`); 5D tensor stride support; hardware transpose, memset, and write-reduction modes.
- **Source:** `drivers/accel/habanalabs/gaudi2/gaudi2.c`; `synapse/src/platform/gaudi2/graph_compiler/dma_descriptor_generator.cpp` (B); G2CFirm `docs/STOCK_PARITY.md` and `docs/STAGE5_PDMA.md` (A/B).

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
- **Source:** Vendor Gaudi 2 TPC ISA documentation (B) and HL-225 card measurements (A), [measurement record](https://github.com/Josephur/Gaudium/issues/1378).

### [G2-015] TPC local memory caps (16 KiB SLM, 80 KiB / 16 KiB VLM) and 64 KiB `.text` limit
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** On Gaudi 2 (`-march=gaudi2`), each TPC core has `MAX_SLM = 16,384 B` (16 KiB scalar local memory, not the 1 KiB Gaudi 1 cap) and `MAX_VLM = 81,920 B` (80 KiB Large VLM) when zero SFU lookup tables are used. Calling any SFU LUT intrinsic (such as `v_rsqrt_f32`, `v_reciprocal_f32`, or `lookup_1c`/`lookup_2c`) triggers Small VLM mode and caps total VLM—including silent compiler register spills—at 16,384 B (16 KiB, not 64 KiB). Kernel `.text` must remain strictly below 65,536 B (64 KiB).
- **What to do:** Check true VLM consumption from the highest constant `ld_l_v`/`st_l_v` address in `-S` disassembly, keep `.text < 65,536 B`, stay <= 16 KiB VLM (12 KiB leaves 4 KiB spill headroom) when calling SFU LUTs, or use table-free polynomial/Newton-Raphson approximations to unlock the full 80 KiB VLM for caching weights, conv patches, or FFT/audio buffers.
- **Numbers:** `MAX_SLM = 16,384 B`; `MAX_VLM = 81,920 B` (0 LUTs) vs `16,384 B` (any SFU LUT); `.text < 65,536 B`; replacing LUT `rsqrt` with table-free math unlocked 64 KiB VLM caching (+3.51% compute gain on card: 513.444 ms vs 532.115 ms).
- **Source:** `tpc_llvm` `Targets/TPC.cpp`, `ToolChains/TPC.cpp` (`-slm 16`), `tpc-clang` 1.24.2 Small VLM diagnostic (B/C); HL-225 card measurements (A), [measurement record](https://github.com/Josephur/Gaudium/issues/1378).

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
- **Fact:** The TPC provides shuffle, group move and pack/unpack instructions for rearranging vector elements. Each instruction restricts which source lanes can reach each destination. Partial tensor loads bring selected data into registers from memory.
- **What to do:** Use `v_shuffle`, `v_mov_group`, and `v_pack`/`v_unpack` for audio FFT/IFFT butterflies and complex real/imag interleaving, RoPE even/odd pair rotation, 2D/3D patch-merge or pixel-shuffle in vision/video VAEs, in-register horizontal reductions, and 4-bit/8-bit weight unpacking.
- **Numbers:** A 256 B vector holds 256 8-bit, 128 16-bit or 64 32-bit elements. Check the lane mapping for each instruction.
- **Source:** `tpc_llvm` `clang/test/RC99/Intrinsics/gaudi2/mov_group/`; `habana-docs` v1.24.0 `TPC_User_Guide/Built_in_Functions.html` and `TPC_Intrinsics_Guide/index.html` (B).

### [G2-018] `madd.f32 x2` 6-cycle pipeline latency vs 40-register VRF spill limit
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** On Gaudi 2, dual-issue `madd.f32 x2` has 6-cycle latency, so 4 independent accumulation chains leave a 2-cycle bubble; however, widening to 6 chains in `tpc-clang` 1.24.2 overflows the 40-register VRF and triggers VLM spill traffic that costs more than the eliminated NOPs.
- **What to do:** Never widen vector accumulation chains solely to eliminate pipeline NOPs in `-S` output if doing so introduces `st_l_v`/`ld_l_v` VRF spills; keep zero-spill chain counts and verify any widening on card.
- **Numbers:** 6-cycle `madd.f32 x2` latency; widening 4 chains to 6 chains removed 10/10 Horner NOPs per chunk in `-S`, but raised spills (`st_l_v` 12->18, `ld_l_v` 16->34) and regressed +2.18 ms/tile on HL-225 (522.917 ms vs 520.736 ms).
- **Source:** `tpc-clang` 1.24.2 disassembly (C) and HL-225 card measurements (A), [measurement record](https://github.com/Josephur/Gaudium/issues/1378).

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
- **Source:** Vendor `tpc-intrinsics.h` (B), `tpc-clang` 1.24.2 disassembly (C), and HL-225 card measurements (A), [measurement record](https://github.com/Josephur/Gaudium/issues/1378).

### [G2-023] `tpc-clang` scheduling: 4-bundle scalar latency, cross-space memory order, and `if`-conversion
- **Category:** compiler
- **State:** verified
- **Evidence:** C
- **Date:** 2026-12-27
- **Fact:** In the recurrence loops inspected with `tpc-clang` 1.24.2 (`-march=gaudi2 -O2`), dependent scalar operations were four bundles apart. Loads stayed after earlier stores even across address spaces. This observation gives no ordering guarantee. The compiler predicated pure conditional bodies and kept branches for counted loops.
- **What to do:** Compute loop bounds early in the outer turn rather than right before the loop, write independent loads before stores in source order, and inspect `-S` plus benchmark on card after every edit.
- **Numbers:** 4-bundle scalar latency; computing a loop bound immediately before an inner loop cost 22 bundles per turn; local edits observed shifting unrelated blocks 5–40% in `libtpcsim` 1.24.2.
- **Source:** Disassembly of recurrence loops with `tpc-clang` 1.24.2 (C). The cycle changes come from `libtpcsim` 1.24.2 (D).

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
- **Source:** HL-225 card measurements (A), [measurement record](https://github.com/Josephur/Gaudium/issues/1378).

### [G2-027] Hardware Sync Manager (SOBs/Monitors), ARC compute topology, and DCORE2 LBW poll stall
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Each of the 4 DCOREs contains a hardware Sync Manager with 8,192 Sync Objects (`DCORE_NUM_OF_SOB = 8192`) and 2,048 Monitors (`DCORE_NUM_OF_MONITORS = 2048`), directly addressable over LBU by the 6 Scheduler ARCs and engine ARCs. In G2CFirm's compute profile, 1 scheduler ARC (`ARCFARM_0`) orchestrates 2 MME ARCs, 24 TPC ARCs, and 5 compute eDMA ARCs (32 compute ARCs total; all compute ARCs are dual-issue ARCv2 HS4x with 128 B cache lines and no atomic `llock`/`scond`, 64 KiB DCCM on scheduler/MME and 32 KiB on TPC/eDMA). On HL-225 silicon, polling SM2 SOBs via `ld.di` within ~0.5–0.9 us after `push_mme()` stalls MME Q0 launch by ~2.0 us/wave on the shared DCORE2 LBW path.
- **What to do:** Pipeline heterogeneous multi-stage inference graphs on-device via SOB/Monitor fences rather than host-synchronized launches, check whether short-op workloads are ARC-bound rather than engine-bound, and preserve a ~1.0 us quiet window between `push_mme()` and SM2 SOB polling in scheduler firmware.
- **Numbers:** 8,192 SOBs & 2,048 Monitors per DCORE (32,768 SOBs / 8,192 Monitors total); 32 compute ARCs (1 sched + 2 MME + 24 TPC + 5 eDMA); ~2.0 us/wave DCORE2 LBW stall eliminated by ~1.0 us quiet window (-16.6% Pipeline Mixed on HL-225).
- **Source:** `drivers/accel/habanalabs/gaudi2/gaudi2P.h` (B); G2CFirm `AGENTS.md` and `docs/STOCK_PARITY.md` HL-225 Tier-A measurements (A).

### [G2-028] MME/TPC overlap and exposed work on the critical path
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** In the measured schedules, shortening TPC work hidden by concurrent MME execution or memory latency barely affected wall time. Shortening dependent TPC work on the critical path reduced wall time. Recheck the critical path after each change because a different dependency can become the bottleneck.
- **What to do:** Profile per-engine active windows (`mme`, `tpc`, `both`, `idle`) and DAG dependencies before editing kernels; optimize exposed critical-path overhang rather than hidden work, and measure runtime branch frequencies on real inputs before adding fast paths.
- **Numbers:** Hidden TPC edits (20->0 spills, 350->307 `set_indx`) measured -0.15 ms to +0.11 ms (~0 ms); critical-path edits stacked linearly to -19.89 ms wall (-20.15 ms compute, +3.72%); generalizing a 0.8%-hit branch (+0.58%) to all non-zero cases jumped gain to +2.28%–+2.60%.
- **Source:** HL-225 card measurements (A), [measurement record](https://github.com/Josephur/Gaudium/issues/1378).

### [G2-029] DAG issue order must feed MME early and avoid DFS starvation
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** In heterogeneous MME+TPC DAGs, high DFS `locality`, negative `fanout`, or vector-first priority finishes single narrow chains before launching parallel feeders, starving MME/TPC overlap.
- **What to do:** Prioritize keeping MME saturated and unlocking parallel branches; verify priority weights and custom `.order` schedules against the default MME-fed schedule on card before assuming they win.
- **Numbers:** On a 1,773-node DAG, listed order regressed -10.83%, DFS locality (`locality=256, fanout=-32`) regressed -7.38%, and vector-first regressed -5.58% relative to an MME-fed schedule.
- **Source:** HL-225 card measurements (A), [measurement record](https://github.com/Josephur/Gaudium/issues/1378).

### [G2-030] Balancing active rows across TPC cores
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Static assignment can leave cores idle when a final wave is incomplete or active rows cluster on a subset of cores. The measured kernel combined dynamic row assignment with several other changes. The timing below covers the combination.
- **What to do:** Count active rows per core. When the counts are uneven, compare dynamic assignment with a flattened grid that distributes those rows across cores.
- **Numbers:** 24 active TPC cores; dynamic active-row load balancing paired with VLM caching, `x2` dual-issue, and `SW_L0CS` shaved -5.60 ms/tile (+3.43% wall / +3.39% compute) on HL-225.
- **Source:** HL-225 card measurements (A), [measurement record](https://github.com/Josephur/Gaudium/issues/1378).


### [G2-031] A core without work in one TPC launch starts the next kernel late
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** A TPC core that has no box in a launch starts its box of the next launch late. The delay grows with the size of that kernel's text, and the matrix engines wait for the last core. That the instruction fetch is lost behind an empty launch is an inference, not proved.
- **What to do:** In short launches of a step (fewer rows than cores), give every core a box and let the kernel return at once past its data. Check each kernel's guard on the index space first, and measure the gain in the server: command line runs showed about twice the saving.
- **Numbers:** Start after 16 us instead of 3.8 us (44 KB text), 3.5 instead of 0.25 us (18 KB), 1.5 instead of 0.1 to 0.2 us (2.7 KB). Together with folded channel scales and one drafter program: Qwen3.8-27B with FP8 weights 2.0 to 3.1 % faster decode at 8K to 250K, BF16 weights no change.
- **Source:** HL-225 card measurements, issue #1460, PR #1469


### [G2-032] Strict FP32 batch products are slow for small recurrent state sums
- **Category:** hardware
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** In a decode step of a gated DeltaNet layer (48 value heads), forming the state sums as strict FP32 batch products on the matrix engines takes longer than the vector cores need for the same sums.
- **What to do:** Keep the state sums of short steps on the vector cores. Use the matrix engines for them in prompt tiles only.
- **Numbers:** Two products took about 17 us (FP8 weights) and 35 us (BF16 weights). The whole recurrence kernel takes about 34 us a layer, 45 % of it in the state sums (about 15 us).
- **Source:** HL-225 card measurements, issue #1471


### [G2-033] HL-225 TPC stale scalar address hazard on ld_l_v and st_l_v with auto_inc
- **Category:** correctness
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** On HL-225 silicon, certain back-to-back TPC instruction pairs where a VLM vector access (`ld_l_v`, `st_l_v`, including `low`/`high` forms) with `auto_inc` through scalar register `Sn` immediately follows an instruction that wrote a scalar register from the load slot (`mov`, `ld_l`, `ld_g`) or via `auto_inc` while leaving register number `n` in the memory slot (`0` for empty/NOP, making `S0` the usual victim) silently use the old `Sn` address without faulting. Compressed 16 B + 16 B half-bundles and loop back-edges or single-pass loop exits can form adjacent pairs, though not every syntactic match faults on silicon (for example, an immediate-source `LDU` move followed by a load and loop exits after two or three passes returned the new value). In the tested cases, placing at least one intervening instruction (or omitting `auto_inc`) avoided the hazard.
- **What to do:** Place at least one instruction between a load-slot or `auto_inc` scalar write affecting `Sn` and a following `ld_l_v`/`st_l_v` `auto_inc` through `Sn` (or drop `auto_inc`), and check object code with the SDK's full `Kernel::stale_addresses` / `stale_scalar` scanner rather than relying only on Rapid's `plans.stale_s0` check (which scans linear object order for an `S0` load-unit move pattern only and does not cover other registers such as `S3`/`S17`, other writers, or loop edges).
- **Numbers:** 6,994 directed cases run on one HL-225: 400 cases observed a stale address, and the SDK offline checker caught all 400 while conservatively refusing 26 additional cases (such as multi-pass loop exits whose trip count is not visible in text) that returned the new value on hardware.
- **Source:** [G2CFirm-SDK stale-address notes](https://github.com/Josephur/G2CFirm-SDK/blob/9cf8d465cf27f1960d19a95ca692751601b760bd/crates/g2cf-exec/README.md#kernels-that-lose-a-register-write) (`g2cf-exec` `stale_scalar` HL-225 qualification) (A) and [Vendor TPC load semantics](https://docs.habana.ai/en/latest/TPC/TPC_Intrinsics_Guide/Load.html) (B).


### [G2-034] MME per-port 346 KiB Input Scratch Buffers (MmeSBRepeat) and 0x0a vs strict 0x0e FP32 accumulation
- **Category:** hardware
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Vendor MME headers document a dedicated 2,768 × 128 B (346 KiB) Input Scratch Buffer (SB) per MME input port separate from the 48 MiB shared SRAM, controlled via `MmeSBRepeat` (`repeatAMinus1` / `repeatBMinus1`, hardware reuse cap `c_mme_max_sb_reuse = 240`) (B), with up to 2,560 lines (320 KiB) qualified on HL-225 for the retained-`A` panel path in `g2cf-mme-desc` (A). For native FP32 MME operands, default type `0x0a` uses a faster device-specific accumulation order, whereas strict type `0x0e` (`e_mme_dt_fp32ieee`) executes a sequential ascending-`K` FMA chain that treats subnormal inputs as zero (`0 × Inf -> NaN`), canonicalizes NaN to `0x7fffffff`, and flushes every step result whose 24-bit unlimited-exponent rounded magnitude is `< 2^-126` to `+0` (unlike an ordinary host IEEE `fma`, which rounds `2^-126 × (1 - 2^-24)` up to normal `2^-126` where MME `0x0e` flushes to `+0`) (A).
- **What to do:** Use MME SB repeat descriptors within qualified geometry paths (such as the 2,560-line / 320 KiB retained-`A` panel path, `<= 240` repeats) to reuse port fetches without spending shared 48 MiB SRAM, and keep default FP32 type `0x0a` for speed unless sequential ascending-`K` reproducibility is required—in which case host verification against `0x0e` must match its input and per-step `< 2^-126` flush rules rather than raw host/SIMD IEEE `fma`.
- **Numbers:** Header constants (B): 2,768 × 128 B lines (346 KiB) per MME input port, `c_mme_max_sb_reuse = 240`. HL-225 measurements (A): 2,560 lines (320 KiB) qualified on the retained-`A` panel path; 128-member `128 × 128 × 128` batched FP32 GEMM median `24.59 us` on `0x0a` vs `32.25 us` on `0x0e` (`23.8%` lower latency on `0x0a` for that test; 2,195,324,928 strict `0x0e` words matched the flush-aware host reference).
- **Source:** [Gaudi2 MME header](https://github.com/heyuanliu-intel/Intel_Gaudi3_Software/blob/6de1f66a4ab658685f23dbe007bdc9eb8fe8dbdf/specs/gaudi2/mme.h) and `mme/src/gaudi2/gaudi2_mme_hal_reader.cpp` (B); [G2CFirm-SDK FP32 method and timing](https://github.com/Josephur/G2CFirm-SDK/blob/9cf8d465cf27f1960d19a95ca692751601b760bd/crates/g2cf-exec/README.md#strict-accumulation) and `g2cf-mme-desc` retained-`A` HL-225 qualification (A).


### [G2-035] Per-lane prefill programs can evict each other from the shared command pool
- **Category:** memory
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** Prepared Direct-SCAL `PreparedDag` programs share a bounded per-card command-page pool (SDK profile ceilings of `32,766` 4 KiB pages for `128 MiB` and `57,342` pages for `224 MiB` (B)) across prefill, single-lane decode, packed multi-lane decode, and drafter caches. On the tested four-card HL-225 NemoChonk Flash build (`e7659f5a5bb9`), per-lane prefill entries (`1,250–1,382` pages/lane) competed with `15,000–18,714` resident decode+expert pages: at 8 concurrent slots all 8 per-lane prefill programs stayed resident (`0` misses on prompts reissued after Pass-1 warmup), whereas at 16 concurrent slots the active per-lane prefill working set exceeded remaining pool space (Stage 2 retained only `7,500` prefill pages, `~5.9` lanes) and round-robin tile execution triggered LRU working-set eviction thrashing with `128/128` (`100%`) Stage-0 misses on prompts reissued after Pass-1 warmup, evicting both prefill and packed-decode entries while Stage-0 compile (`prep`) time exceeded Stage-0 device `run` time (A).
- **What to do:** When designing or auditing multi-slot Direct engines on a bounded SCAL command-page pool, verify that active per-lane prefill programs fit alongside resident decode and expert caches at target concurrency; to reduce working-set pressure, share lane-invariant prefill `PreparedDag` subgraphs across lanes where span-disjointness from per-lane state (KV, recurrent/conv, or slot arenas) and matching structural digests are verified, and prefer evicting stale prefill entries before shared weight or packed-decode caches when command pages run low (verify any fix on card).
- **Numbers:** Four HL-225 cards (NemoChonk Flash `e7659f5a5bb9`, 8,192-token prompts reissued after Pass-1 warmup) (A). Stage 0 reported `2,405` occupied and `29,336` free command pages after prewarming at both 8 and 16 slots. At 8 slots, all 8 per-lane prefill programs fit (`min_free = 920..3,574` pages, `0` misses on reissued prompts, `4,451.0 tok/s` warm reading); at 16 slots (`1,250–1,382` prefill pages/lane alongside `15,000–18,714` resident decode+expert pages), Stage 2 retained `7,500` prefill pages (`~5.9` lanes, `min_free = 9` pages), producing `128/128` (`100%`) Stage-0 misses on reissued prompts, Stage-0 `prep` time of `30.54 s` (`K=3` pass) and `34.92 s` (`K=0` pass) vs Stage-0 `run` time of `24.17 s`, `366–378` prefill and `34–67` packed-decode evictions/stage, and `1,962.7 tok/s` warm reading (`-56%` vs 8 slots). Separate SDK-backed wide-command configuration: `57,342` 4 KiB pages (`224 MiB`) (B).
- **Source:** Four-card HL-225 NemoChonk Flash (`e7659f5a5bb9`) Direct-SCAL measurements (A), [issue #1371](https://github.com/Josephur/Gaudium/issues/1371); G2CFirm-SDK command-pool profile sizes (B).


### [G2-036] Staggered multi-stage prefill completions kept sticky packed-decode cohorts at two lanes on the four-card scheduler
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-30
- **Fact:** On the tested four-card (`S = 4`, `max_width = 4`) NemoChonk Flash build (`e7659f5a5bb9`), 16 concurrent 8,192-token requests finished prefill staggered across tiles (`~189 ms` per 1,024-token Stage-0 tile) and executed `1,896` Stage-0 `lanes=2` packed decode launches, `2` `lanes=3` launches, `0` `lanes=4` launches, and `493` Stage-3 `M=2` (`0` `M=4`) batched MTP draft launches across the `K=3` and `K=0` passes, with lower aggregate warm writing throughput and higher median step latency than the 8-slot run (A). Modeling this as the sticky `size >= 2` cohort rule freezing 4 two-lane pairs while `live` passes through `5..8` and queuing 8 two-lane waves across 4 pipeline stages instead of 4 four-lane waves is an inference (D), not yet measured against a matched 4-lane cohort run.
- **What to do:** Audit packed-decode cohort histograms (`lanes=2` vs `lanes=4`) under staggered multi-slot prefill rather than assuming steady-state max width is reached. As a candidate scheduler design (inference (D), not yet measured against a matched 4-lane cohort run), preserve intact cohorts during steady state and retirement (`cohort_count <= S`) to avoid cold recompile churn while coalescing under-sized sticky groups (`width < min(max_width, ceil(live / S))`) when `live` grows and under-sized groups push total cohorts above pipeline depth `S`; verify any throughput or memory-traffic gain with matched card counters.
- **Numbers:** Four HL-225 cards (NemoChonk Flash `e7659f5a5bb9`, `S = 4`, `max_width = 4`, `8,192`-token prompts, `96` generated tokens/slot) (A): at 16 concurrent slots, staggered prefill (`~189 ms` per 1,024-token Stage-0 tile) produced `1,896` Stage-0 `lanes=2` packed decode launches across `K=3` and `K=0` (`1,395` `R=2` + `1` `R=5` + `11` `R=6` + `489` `R=8` = `1,896`), `2` `lanes=3` launches (`1` `R=9` + `1` `R=12`), `0` `lanes=4` launches, and `493` Stage-3 `M=2` (`0` `M=4`) batched MTP launches. Aggregate warm writing throughput at 16 slots was `71.1 tok/s` (median `335.75 ms/step`, `K=3`) vs `117.6 tok/s` (median `106.69 ms/step`, `-39.5%`) at 8 slots, and `99.6 tok/s` (`K=0`) vs `127.4 tok/s` (`-21.8%`) at 8 slots.
- **Source:** Four-card HL-225 NemoChonk Flash (`e7659f5a5bb9`) Direct-SCAL measurements (A), [issue #1507](https://github.com/Josephur/Gaudium/issues/1507).


### [G2-037] BF16 readouts and the last vector of a vocabulary
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-31
- **Fact:** A TPC `bfloat128` holds 128 BF16 elements. A kernel that processes `width / 128` whole vectors skips the final `width % 128` elements unless it handles them separately.
- **What to do:** At bring-up, divide the vocabulary and hidden widths by 128 and check each remainder. Round the output of `Gemm::bf16_long_nk` up with checked arithmetic. Keep the true token count through argmax, sampling, candidate lists and host reads. A zero score in a padded column beats every negative score. Test with the winner in the last valid lane and larger values in the padding. `ga_argmax_gaudi2.c` masks the remainder. Check the whole-vector loops in `samp_gaudi2.c` and `direct_row_list_gaudi2.c` separately.
- **Numbers:** 256 bytes per vector. A row of 129 scores needs two vectors and has 127 padding positions.
- **Source:** Intel [TPC C supported data types](https://docs.habana.ai/en/latest/TPC/TPC_C_Language_Spec/Supported_Data_Types.html), built-in vectors (B). Consumers in `kernels/tpc/` and `packed_columns` in G2CFirm-SDK `0b5d0ef` (`crates/g2cf-mme-desc/src/geometry.rs`).


### [G2-038] Tensor bounds and mask destinations
- **Category:** memory
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-31
- **Fact:** The descriptor determines the bounds of a tensor load (G2-013). Padding inside those bounds is ordinary data. A reader that supports a row pitch can see only the valid prefix of each row without copying the scores. The kernel must honor the logical width and handle the final partial vector.
- **What to do:** For `r > 1` rows of `n` valid elements stored `p >= n` elements apart, use size `[n, r]` and stride `[1, p]` where the launch contract allows it. Use stride zero for a singleton outer dimension. Check the span and reject overflow. Mask invalid lanes before a reduction even if the configured padding is zero. If a separate masking pass is necessary, write to a distinct output. The SDK forbids overwriting data read by that operation. To reuse earlier views, declare the span and fully overwrite each overlapping view. Its producer must be an ancestor in the graph.
- **Numbers:** Two rows of 129 scores at pitch 256 span `(2 - 1) × 256 + 129 = 385` elements. Row two starts at element 256. A dense reshape to width 129 would read the 127 padded elements of row one as data.
- **Source:** Intel [TPC programming model](https://docs.habana.ai/en/latest/TPC/TPC_User_Guide/TPC_Programming_Model.html), tensor access (B). G2CFirm-SDK `0b5d0ef`, `crates/g2cf-exec/src/tpc/launch.rs` (`footprint`) and `crates/g2cf-exec/src/packets/dag/validate.rs` (`check_reuse`). See `kernels/tpc/ga_argmax_gaudi2.c` for a reader using `get_dim_size`. This describes a layout contract. Verify each reader on the card.


### [G2-039] Adding negative zero can change valid BF16 scores
- **Category:** correctness
- **State:** verified
- **Evidence:** A
- **Date:** 2026-12-31
- **Fact:** A Gaudi 2 TPC pass that loaded BF16 values, added negative zero and stored BF16 changed every tested subnormal. For example, `0x0001` became `0x0000`. Normal values, both signed zeros and infinities kept their bits. NaNs stayed NaN. The test did not isolate the load, arithmetic or store, or cover FP32.
- **What to do:** When valid logits must retain their bits, bound each reader to the valid width (G2-037 and G2-038) or test a bit-preserving copy or selection. Check raw bits including subnormals and signed zeros. Measure any extra pass on the actual shape, even when the padding is small.
- **Numbers:** One card, 248,192 BF16 elements per row. With one row, 1,016 of 1,016 subnormals changed and 246,248 normals matched. With 16 rows, 15,494 of 15,494 subnormals changed and 3,939,584 normals matched. The extra pass took 127 µs and 137 µs respectively, measured from the difference between sequences of 40 and 8 passes divided by 32 (best of three for each sequence). These timings include the kernel work.
- **Source:** [Card comparison in #1587](https://github.com/Josephur/Gaudium/issues/1587), `direct_df_add_gaudi2.c` with `0x8000` on valid entries. Test at `430cf6b99`, `gaudium/src/engine/qwen3/direct/tail_card.rs`, timing helper in `gaudium/src/engine/direct_vit/card_tests.rs`.


### [G2-040] Rejected assumption about padding with a finite negative score
- **Category:** correctness
- **State:** disproved
- **Evidence:** D
- **Date:** 2026-12-31
- **Fact:** The assumption that a finite negative score alone excludes a padded token at every accepted temperature fails even with just one real token. At high temperature the scaled scores can be closer than the sampling noise. At low temperature a finite inverse temperature can still overflow an FP32 product.
- **What to do:** Exclude padded indices from the candidate set before normalization, ranking and sampling. Test the largest and smallest accepted temperatures with filters disabled, and verify that token IDs and reported probabilities cover only real tokens.
- **Numbers:** For a real score of zero, BF16 `0xf14a` (about −1.00026 × 10³⁰) divided by 10³⁵ gives about −10⁻⁵. A noise advantage of 0.01 lets the padded position win if both positions remain eligible. Dividing the same BF16 value by 10⁻¹⁰ exceeds the finite FP32 range.
- **Source:** Host arithmetic counterexample for `(logit - max) * invT` in `kernels/tpc/samp_gaudi2.c` and `temperature_taken` in `gaudium/src/server/sampling_fields.rs` (#1569).

### [G2-041] An ARC table must fit its HBM window
- **Category:** memory
- **State:** verified
- **Evidence:** B
- **Date:** 2026-12-31
- **Fact:** An engine descriptor can hold a 64-bit device address. A Gaudi 2 ARC uses a 32-bit address with a four-bit region number. The MME indirection table reader maps one 256 MiB HBM window through region 6 (`0x6000_0000`). A valid allocation in HBM can cross that window and fail validation.
- **What to do:** Check the address prefix, entry count and alignment with the SDK validator. For the window check, compute `offset = address & 0x0fff_ffff` and the byte length of the entire table with checked arithmetic. Require `length <= 0x1000_0000 - offset`. If it crosses the end, move the table to an aligned span that fits. Keep its window mapping stable until the ARC finishes reading it. Apply this limit only to objects read through this window.
- **Numbers:** At offset `0x0fff_ffe0`, a single 32-byte entry ends exactly at the boundary and fits. Two such entries would cross the boundary by 32 bytes.
- **Source:** [Gaudi 2 ARC region definitions](https://codebrowser.dev/linux/linux/drivers/accel/habanalabs/include/gaudi2/arc/gaudi2_arc_common_packets.h.html#139) (`arc_regions_t`, B). G2CFirm-SDK `0b5d0ef`, `crates/g2cf-proto/src/mme_indirect.rs`, `validate_hbm_table_window` and `validate_hbm_table_window_bounds_and_prefix`.


### [G2-042] Reading measured HBM traffic across several cards
- **Category:** memory
- **State:** verified
- **Evidence:** A
- **Date:** 2027-01-02
- **Fact:** The HL-225 has six HBM stacks with two controllers each. In a counted profile Gaudium samples two controllers per card and scales their combined byte count by six. Each card measures its own interval. The displayed aggregate rate adds the card rates. The estimate assumes balanced traffic across controllers.
- **What to do:** Check the profile basis. For counted traffic, divide the reported GB/s by the matching `peak_gbps`. Use `prefill.gbps` for the running prompt average and `prefill.hbm` for the latest prompt window. `hbm` describes the latest reply window while running and the whole reply after completion. Keep these wall-time rates separate from engine-active bandwidth and modeled traffic. Check `card_gbps` for imbalance.
- **Numbers:** The meter samples units 102 and 112 at 1,024 bytes per counted request. Four cards have a combined peak of 4 × 2,450 = 9,800 GB/s. A measured 1,895.1 GB/s prompt average used 19.34% of that peak. The reply measured 177.9 + 163.4 + 177.0 + 322.1 = 840.4 GB/s across the same four cards.
- **Source:** [Four-card measurements](https://github.com/Josephur/Gaudium/issues/1651) (A), [meter](../gaudium/base/src/card_meter.rs) and [profile aggregation](../gaudium/card/src/live_profile/timeline.rs). [Controller numbering](https://github.com/torvalds/linux/blob/master/drivers/accel/habanalabs/include/gaudi2/gaudi2_coresight.h#L938-L949) and [Intel Gaudi 2 architecture, p. 6](https://cdrdv2-public.intel.com/839363/Intel-Gaudi2-AI-Accelerators-whitepaper.pdf#page=6) (B).


### [G2-043] TPC FP8-143 conversions at exponent 15
- **Category:** tpc-isa
- **State:** verified
- **Evidence:** A
- **Date:** 2027-01-02
- **Fact:** At bias 7 the tested TPC scalar FP8-143 load and conversion to FP32 and the vector conversion through BF16 agreed on all 256 byte patterns. Sign aside, exponent 15 with a zero fraction produced infinity. Any other fraction at that exponent produced NaN. A checkpoint using the finite-only E4M3FN convention can give those same bytes different meanings.
- **What to do:** Check the source encoding before binding FP8 storage. A byte copy of a finite E4M3FN value above 240 can produce a nonfinite operand. Test both signs, zeros, subnormals and the full top exponent. These results cover the two observed arithmetic paths with a positive-zero accumulator. They do not establish an intermediate zero sign or NaN payload.
- **Numbers:** `0x77` is 240, `0x78` and `0xf8` yielded the two infinities, and `0x79`–`0x7f` and `0xf9`–`0xff` yielded NaNs. With unit weights and scale, testing the high term and the residual scaled by 1/16 gave 393,216 matching BF16 stores, including the deliberately injected nonfinite cases.
- **Source:** [HL-225 byte sweep and control results](https://github.com/Josephur/Gaudium/issues/1667) (A), `v2_comb_2row_gaudi2.o` with digest prefix `83a4267dd18e`. [Intel Gaudi 2 FP8 encoding notes](https://docs.habana.ai/en/latest/PyTorch/Reference/Debugging_Guide/Model_Troubleshooting.html?highlight=fnuz) (B).


### [G2-044] Checking FP32 corrections behind a BF16 store
- **Category:** correctness
- **State:** verified
- **Evidence:** A
- **Date:** 2027-01-02
- **Fact:** Two TPC computations can store identical BF16 values even when their FP32 results differ. In a controlled weighted sum, two extra terms exposed a low-bit error using the unchanged BF16 store.
- **What to do:** Compute a scalar FP32 reference. Round it to BF16, subtract that part in FP32, then round the residual to BF16. On the card, compare the original sum, the sum minus the first reference part, and the sum minus both parts. Keep subtraction order fixed and compare all three stores with reference stores. Include a changed coefficient and a wrong lane as controls. Check that all residuals are representable for the chosen cases.
- **Numbers:** Across 131,072 finite test values, flipping one low weight bit changed 0 first stores, 0 first residuals and 4 second residuals. Reading the adjacent lane changed 1,727, 2,005 and 2,048 respectively. This test gives no guarantee for arbitrary underflow, nonfinite values or reassociated operations.
- **Source:** [On-card precision challenge and negative controls](https://github.com/Josephur/Gaudium/issues/1667) (A), `v2_comb_2row_gaudi2.o` with digest prefix `83a4267dd18e`.


### [G2-045] Masked rows can still consume expert work
- **Category:** scheduling
- **State:** verified
- **Evidence:** A
- **Date:** 2027-01-02
- **Fact:** A valid-row mask on the output did not prevent padded rows from reaching the router and correction kernel in a measured TPC pipeline. The useful route histogram and the physical slot map therefore predicted different amounts of work.
- **What to do:** Measure useful work from valid rows and executed work from the full route map. Reconcile the difference per expert before attributing a mismatch to the kernel. Verify the mask and the useful outputs independently. See G2-038 for tensor bounds.
- **Numbers:** Of 1,024 physical rows, 1,015 were valid. The valid routes accounted for 17,046 correction-group hits. Each of the nine padded rows selected two affected experts with 12 and 5 groups. The additional 9 × (12 + 5) = 153 hits accounted for all 17,199 physical hits.
- **Source:** [HL-225 masked-tail replay and slot counts](https://github.com/Josephur/Gaudium/issues/1667) (A).
