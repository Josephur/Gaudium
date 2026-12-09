# Mixed-Precision AutoRound Sub-4-Bit (2/3/4-Bit) Routed MoE Evaluation on Intel Gaudi 2 (Issue #295)

Tier-A hardware measurements of mixed-precision sub-4-bit (2/3/4-bit) AutoRound/GPTQ routed MoE experts (`gaudium/verified/moe_autoround.bend`, `gaudium/src/engine/moe_autoround.rs`, `kernels/tpc/moe_ar_expand_gaudi2.c`) on one Intel Gaudi 2 (HL-225, 96 GiB HBM2e, 2.45 TB/s nominal HBM bandwidth, SynapseAI 1.24.2, `--max-ctx 8192`).

---

## 1. Architecture & Verified Core Summary

- **Verified Core (`gaudium/verified/moe_autoround.bend`, 39 sealed laws):** Proves bitwidth admission (`2/3/4-bit`), group-size admission (`32/64/128` dividing the 128-lane BF16 vector width), lossless bitwidth/group promotion across fused/stacked expert tensors, per-layer BF16-vs-packed classification (`ArLayerKind`), 512-weight superblock and 32-aligned GPTQ int32 packing bounds, exact per-matrix/per-layer/total HBM byte conservation, and hot BF16 slot sizing within budget and table limits. Every size-multiplying function is `# rusty-bends: total` (`Option<u64>`, zero overflow panics).
- **Gaudi 2 TPC-C Expand Kernels (`kernels/tpc/moe_ar_expand_gaudi2.c`):** Six compiled VLIW ELFs (`moe_ar{2,3,4}_expand{,d}_gaudi2.o`) dispatched through `libgaudium_st.so` (`gaudium_moe_ar_expand`, `gaudium_moe_ar_expandd`). Every row is stored in 512-weight superblocks (2-bit: 128 B/sb, 3-bit: 128 B low-2-bit + 64 B high-1-bit = 192 B/sb, 4-bit: 256 B/sb) with BF16 group scales (`2 B/group`) and U8 zero points (`1 B/group`). Exact IEEE BF16 unpacking uses `(0x4300 | q) - (0x4300 | z)` (zero rounding error) followed by `v_bf16_mul_b(diff, scale)`. Verified bit-for-bit against host reference in `libtpcsim` across all combinations of `bits ∈ {2, 3, 4}`, `G ∈ {32, 64, 128}`, and `D0 ∈ {512, 2048}`:
  - `moe_ar_expand`: pass (`b2=25340`, `b3=34224`, `b4=28608` simulated cycles)
  - `moe_ar_expandd`: pass (`b2=33632`, `b3=45488`, `b4=38000` simulated cycles)
- **Zero Per-Token Allocations:**
  - **Decode:** `gaudium_moe_pack_ids` + `gaudium_moe_ar_expand` -> `moe_bf16` (scratch expand), or `gaudium_moe_hot` + `gaudium_moe_ar_expandd` -> `moe_bf16` when `--moe-cache-mb` leaves HBM headroom for hot BF16 expert slots.
  - **Prefill:** Whole-layer expansion (`build_expand_all_ar_graph`, one cached recipe per unique `(EW12, EW3)` `(bits, group_size)` pair, 0 MiB workspace) into shared one-layer BF16 staging (`MS_EW12`, `MS_EW3`) once per super-tile, followed by standard `moe_bf16`.
- **Checkpoint Loading:** Parses Hugging Face AutoRound/GPTQ `quantization_config` and `extra_config` overrides, streams per-expert GPTQ safetensors (`qweight`, `scales`, `qzeros`) with `MADV_SEQUENTIAL` / `MADV_DONTNEED` page-cache eviction (plus fast-path fused 3-D TPC tensors), and classifies every buffer in `MemReport` (`AQ12`/`AQ3` under `target-moe`, `AS12`/`AS3`/`AZ12`/`AZ3` under `target-scales`).

---

## 2. Model & Quantization Variants Evaluated

Base model: **`Qwen3.6-35B-A3B-FP8`** (40 layers = 30 Gated DeltaNet + 10 full attention, `H=2048`, `EF=512`, `NE=256`, `K=8`). Non-expert weights (attention, DeltaNet, shared expert, router, embeddings, `lm_head`) remain identical across all variants (`--precision bf16`, dequantized from the base FP8 checkpoint), isolating routed-expert quantization cleanly.

| Variant | Routed-Expert Schedule | Format Exercised | Avg Bits/Wt | Expert HBM | Total HBM (`8K`, no hot) | Weight MSE vs FP8 |
|---|---|---|---:|---:|---:|---:|
| **FP8 Ref** | Uncapped BF16 (dequantized from FP8) | Block-FP8 | 16.00 | 60.00 GiB | 65.45 GiB | 0 |
| **RTN W4** | Uniform 4-bit `g=64` symmetric RTN | Fused TPC | 4.00 | 16.41 GiB (+1.50 stage) | 23.43 GiB | `1.379e-6` |
| **AutoRound W4** | Uniform 4-bit `g=64` asymmetric clipping + BF16 LS scale | Fused TPC | 4.00 | 16.41 GiB (+1.50 stage) | 23.43 GiB | `8.690e-7` (**-37.0%**) |
| **AutoRound W3/W4** | `L0..L3, L36..L39` 4-bit `g=64`; `L4..L35` 3-bit `g=64` | **Standard per-expert GPTQ** (`qweight`/`scales`/`qzeros`) | **3.20** | **13.41 GiB** (+1.50 stage) | **20.43 GiB** | `3.024e-6` |
| **AutoRound W2/W3/W4** | `L0..L3, L36..L39` 4-bit `g=64`; middle attn & middle GDN `down_proj` 3-bit `g=64`; middle GDN `gate+up` (24 layers) 2-bit `g=32` | Fused TPC | **2.80** | **12.47 GiB** (+1.50 stage) | **19.50 GiB** | `6.636e-6` |

*Note on quantization procedure:* The AutoRound variants here use weight-only asymmetric MSE-optimal clipping (`α, β`) with alternating BF16-exact scale and integer zero-point least-squares refinement matching the exact TPC dequant equation `w = (bf16(q) - bf16(z)) * bf16(s)` (no activation-Hessian calibration pass). Activation-calibrated SignSGD AutoRound checkpoints in standard GPTQ format load through the exact same verified loader and kernel path and are expected to further tighten 2-bit/3-bit quality.

---

## 3. Quality Evaluation (`K=0` Greedy, Exact Reference Comparison)

Inputs match `tools/quality/quality.py`:
- **PPL:** 1,008 teacher-forced tokens across `tools/quality/data/prose.txt` + `code.rs` (512 tokens each after a 16-token prefix).
- **Agreement & ΔNLL (KL proxy):** 160-token greedy `K=0` reference stream on the `--chat --no-think` agreement prompt, teacher-forced on each variant (`ΔNLL = NLL_variant - NLL_ref`).
- **Long-context needle:** 5,569-token synthetic haystack with 5-digit passkey (`73914`) at 50% depth.

| Variant | PPL (1,008 tok) | PPL Ratio vs FP8 | PPL Top-1 | Greedy Agreement vs FP8 | Agree NLL | ΔNLL vs FP8 | 5.5K Needle |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **FP8 Ref** | **6.1817** | 1.0000× | 60.52% | 100.00% (160/160) | 0.3915 | 0.0000 | **PASS** |
| **RTN W4 (`g=64`)** | 6.2126 | 1.0050× (+0.50%) | 60.52% | 91.88% (147/160) | 0.4245 | +0.0330 | **PASS** |
| **AutoRound W4 (`g=64`)** | 6.2215 | 1.0064× (+0.64%) | **60.91%** | **96.25%** (154/160) | **0.3897** | **-0.0018** | **PASS** |
| **AutoRound W3/W4 (`g=64`, GPTQ, 3.20 b/w)** | **6.3017** | **1.0194× (+1.94%)** | 59.42% | 86.25% (138/160) | 0.4577 | +0.0662 | **PASS** |
| **AutoRound W2/W3/W4 (`g=32/64`, 2.80 b/w)** | 6.4818 | 1.0486× (+4.86%) | 59.23% | 83.13% (133/160) | 0.5715 | +0.1800 | **PASS** |

**Quality findings:**
1. **AutoRound W4 vs RTN W4:** Learned clipping + BF16 least-squares scaling cuts weight MSE by 37%, lifts greedy agreement vs FP8 from **91.88% to 96.25%**, and eliminates the agreement NLL drift (**-0.0018** vs `+0.0330`).
2. **Mixed W3/W4 (`3.20 b/w`, 18.3% smaller than W4, 77.7% smaller than BF16):** Clears the project's `<= 1.03×` PPL bar cleanly at **`1.0194×` (+1.94% PPL)** with fluent coherence and exact 5.5K needle retrieval.
3. **Aggressive W2/W3/W4 (`2.80 b/w`, 24 layers at 2-bit `g=32`):** Remains coherent and passes the 5.5K needle test, but weight-only 2-bit pushes PPL to **`1.0486×` (+4.86%)** and ΔNLL to `+0.1800` — confirming that 2-bit layers need activation-calibrated AutoRound optimization (rather than weight-only quantization) to stay inside the `1.03×` PPL bar.

---

## 4. Speed & Capacity at Matched 20 GiB MoE Budget (`--moe-cache-mb 20480`)

### 4a. Single-Stream (`--parallel 1`, `K=0` Greedy, 512-Token and 4,096-Token Prompts, 128 Decode Tokens)

Prefill (`TTFT`, `prefill tok/s`) and decode (`decode tok/s`, `ms/step`) are reported separately (second 512-token run after warm-up, followed by the 4,096-token run in the same process).

| Configuration (`--max-ctx 8192`, `K=0`) | MoE HBM | Total HBM | Host Spill | Hot Slots/L | 512 Prefill (TTFT / tok/s) | 512 Decode (tok/s / ms) | 4096 Prefill (TTFT / tok/s) | 4096 Decode (tok/s / ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP8 Ref uncapped** (BF16 experts) | 60.04 GiB | 65.45 GiB | 0 GiB | — | 300.0 ms / 1,706.4 | 137.74 / 7.26 | 2,395.4 ms / 1,709.9 | 131.85 / 7.58 |
| **BF16 spilled** (`20 GiB, slots`) | 19.82 GiB | 25.31 GiB | **60.0 GiB** | 80/256 | 3,677.6 ms / 139.2 | 26.66 / 37.51 | 5,347.3 ms / 766.0 | 26.98 / 37.07 |
| **FP8 spilled** (`20 GiB, packed-slots`) | 20.00 GiB | 25.49 GiB | **30.0 GiB** | 155/256 | 1,241.4 ms / 412.4 | 54.10–88.98\* | 2,506.7 ms / 1,634.0 | 58.69 / 17.04 |
| **AutoRound W4** (no hot) | 17.91 GiB | 23.43 GiB | **0 GiB** | 0 | 829.4 ms / 617.3 | 42.06 / 23.77 | 2,922.9 ms / 1,401.3 | 41.88 / 23.88 |
| **AutoRound W4** (`20 GiB, +hot`) | 19.78 GiB | 25.31 GiB | **0 GiB** | 8 | 829.2 ms / 617.5 | 56.54 / 17.69 | 2,921.4 ms / 1,402.1 | 54.60 / 18.32 |
| **AutoRound W3/W4** (GPTQ, no hot) | 14.91 GiB | 20.43 GiB | **0 GiB** | 0 | 859.7 ms / 595.5 | 40.67 / 24.59 | 2,940.3 ms / 1,393.0 | 40.48 / 24.71 |
| **AutoRound W3/W4** (`20 GiB, +hot`) | 19.83 GiB | 25.36 GiB | **0 GiB** | **21** | 859.6 ms / 595.6 | **59.79 / 16.73** | 2,938.6 ms / 1,393.9 | **62.02 / 16.12** |
| **AutoRound W2/W3/W4** (no hot) | 13.97 GiB | 19.50 GiB | **0 GiB** | 0 | 816.5 ms / 627.1 | 39.08 / 25.59 | 2,882.2 ms / 1,421.1 | 38.91 / 25.70 |
| **AutoRound W2/W3/W4** (`20 GiB, +hot`) | 19.83 GiB | 25.36 GiB | **0 GiB** | **25** | **816.4 ms / 627.2** | 58.99 / 16.95 | 2,880.6 ms / 1,421.9 | 61.21 / 16.34 |

\*`FP8 spilled (packed-slots)` decode throughput depends strongly on cross-request slot-cache reuse: cold 512-tok decode measured `54.10 tok/s` (`18.48 ms/step`), repeated identical 512-tok prompt hit warm slots at `88.98 tok/s` (`11.24 ms/step`), and 4,096-tok decode measured `58.69 tok/s` (`17.04 ms/step`).

**Single-stream hardware insights:**
1. **Vs BF16 host-spilled (`20 GiB`):** AutoRound W3/W4 (`+hot`) is **2.24–2.30× faster in decode** (`59.8–62.0` vs `26.7–27.0 tok/s`), **4.28× faster in 512-tok TTFT** (`860` vs `3,678 ms`), **1.82× faster in 4,096-tok TTFT** (`2,939` vs `5,347 ms`), and uses **0 GiB host RAM** vs `60 GiB`.
2. **Vs FP8 host-spilled (`20 GiB`):** AutoRound W3/W4 (`+hot`) beats FP8 `packed-slots` on **512-tok TTFT (1.44× faster: 860 vs 1,241 ms)** and **4,096-tok decode (62.02 vs 58.69 tok/s)** with zero PCIe traffic and zero host RAM spill (vs `30 GiB` host RAM).
3. **Sub-4-bit frees HBM for hot slots:** Under the identical 20 GiB MoE cap, **AutoRound W3/W4 (`62.02 tok/s`) outperforms Uniform W4 (`54.60 tok/s`) by +13.6%**: shrinking resident experts by 3.0 GiB lets `ar_hot_slots` allocate **21 hot BF16 slots/layer instead of 8**, raising hot-slot hit rate enough to outweigh the slightly higher 3-bit unpack cycle count.

### 4b. Multi-Client Concurrency (`--parallel 4`, Matched 20 GiB MoE Cap, `C=1` and `C=4` Simultaneous 128-Token Requests)

Host-spilled `--moe-cache-tier packed-slots` / `slots` cannot batch across lanes (`mp_cache_batches` clamps `--parallel 4` to **1 active lane** because the slot gate serializes PCIe refills). HBM-resident AutoRound MoE runs all **4 active lanes** concurrently.

| Configuration (`--moe-cache-mb 20480`, `--parallel 4`) | Active Lanes | Host Spill | `C=1` Decode tok/s | `C=4` Wall (512 tok) | `C=4` Mean TTFT | `C=4` Agg E2E tok/s | `C=4` Agg Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FP8 spilled (`packed-slots`)** | **1** (clamped) | 30.0 GiB | 82.60 | 16.10 s | 9,154 ms | 31.81 | 32.06 |
| **AutoRound W3/W4 (`GPTQ`)** | **4** | **0 GiB** | 40.41\* | **11.28 s** | **1,501 ms (6.1× lower)** | **45.39 (+42.7%)** | **47.58 (+48.4%)** |
| **AutoRound W2/W3/W4** | **4** | **0 GiB** | 38.85\* | **11.55 s** | **1,397 ms (6.6× lower)** | **44.35 (+39.4%)** | **46.25 (+44.3%)** |

\*At `--parallel 4`, a 4-lane decode pass needs `4 × 8 = 32` hot slots (`ar_hot_slots_holds_pass`); under the tight 20 GiB cap (room for 21 / 25 slots), the verified planner automatically disables hot slots and uses scratch expand, yet 4-lane batching still beats host-spilled FP8 by **+48.4% aggregate decode throughput** and **6.1× lower mean TTFT**.

---

## 5. Evaluation Verdict (#295 Acceptance Check)

- **Adopted (`AutoRound W3/W4`, `avg 3.20 bits/wt`, and `AutoRound W4`, `4.00 bits/wt`):** Both fit comfortably inside the `1.03×` PPL bar (`1.0064×` W4, `1.0194×` W3/W4), pass long-context needle retrieval, eliminate 30–60 GiB of host-RAM spill, beat BF16 host-spilled by **2.3×** in single-stream decode and **4.3×** in 512-tok TTFT, beat FP8 host-spilled at 4K decode (`62.02` vs `58.69 tok/s`), and unlock **`--parallel 4` multi-lane serving** (**+48.4% aggregate decode throughput** and **6.1× lower mean TTFT** at `C=4` under the same 20 GiB MoE cap).
- **Caveat on 2-bit layers (`AutoRound W2/W3/W4`, `avg 2.80 bits/wt`):** The 2-bit TPC kernel (`moe_ar2_expand_gaudi2.o`), verified math, and mixed-bit planner are functional and fastest in prefill (`1,421.9 tok/s` at 4K, 19.50 GiB total HBM), but weight-only 2-bit quantization loses `+4.86%` PPL. In practice, reserve 2-bit (`g=32`) for activation-calibrated AutoRound checkpoints where sensitivity analysis explicitly assigns 2-bit to low-sensitivity routed experts, and default HBM-bound single-card mixed-bit deployments to **3/4-bit (`g=64`)**.
