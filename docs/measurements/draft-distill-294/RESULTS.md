# On-HPU Soft-KL Draft-Head Self-Distillation Measurements on Intel Gaudi 2 (Issue #294)

Tier-A hardware measurements of `tools/draft_distill/` on one **Intel Gaudi 2 (HL-225, 96 GiB HBM2e, 2.45 TB/s nominal HBM bandwidth, SynapseAI 1.24.2 / PyTorch 2.11 HPU)** using `--tap-capture` hidden states, on-HPU top-64 soft-KL distillation, and direct loading into Gaudium (`--spec dspine`, BF16 and `fp8_143`).

---

## 1. Target Model & Draft-Head Configuration

- **Target model (underserved for DSpine):** `Qwen3.6-35B-A3B-FP8` (`Qwen3_5MoeForConditionalGeneration`, 40 layers = 30 Gated DeltaNet + 10 full attention, 256 routed experts, `H = 2048`, `V = 248,320`, per-channel FP8 weights, BF16 KV cache, BF16 `lm_head`). This checkpoint ships with no DSpine drafter.
- **Captured taps (`--tap-capture`):** `L3_out, L19_out, L38_out` (3-layer EAGLE-3-style `[low, mid, high]` tap fusion) + `L39_out` (final hidden state for exact on-HPU teacher top-64 soft-KL logits).
- **Capture corpus:** 60 diverse training prompts (`tools/draft_distill/prompts.py`, `--chat --no-think --max-ctx 4096 --max-new 256`, `K=0` greedy) captured in one Gaudium process in `366 s` (`240 MiB` `taps.bin`, `55.8 tok/s` during capture). `data.py` filtered and validated all 60 requests into **60 contiguous finite segments (`15,300` clean rows; 0 padded/empty steps, 0 non-finite BF16 rows, 0 out-of-range tokens, 0 discontinuities)**.
- **Draft head (`--arch dspine`):**
  - 1 Qwen3 layer (`nl = 1`, 32 Q heads / 8 KV heads × `head_dim = 128`), `H = 2048`, `intermediate = 4096`, `block_size = 6` (`K = 5` drafts per step), `code_size = 128`, `rank = 128`, `sliding_window = 2048`.
  - **91.1M total parameters** (`198 MiB` BF16 `model.safetensors`, plus optional `fp8_143` cache `<out>-gaudium-pc/` with `8` pre-quantized matrices including `ds_W_lmd_f8` and `5` calibrated activation sites).
  - **Target-aligned initialization:** `fc.weight` starts with identity pass-through on `L38_out` and small Gaussian weights on `L3_out`/`L19_out`; `codebook` starts from a unit-normalized orthonormal projection of the target's frozen `embed_tokens` (kept frozen during short runs via `--freeze-codebook`).
  - **Loss:** Truncated top-64 forward KL against full-vocab student `logsumexp` on the Gaudi 2 MME (`temperature = 1.0`, `ce_weight = 0.1`), blended `0.5 / 0.5` across parallel block readout and exact-sender serial last-write refinement (`gaudium_ds_base` / `gaudium_ds_score`).
  - **HBM footprint in Gaudium (`--draft-fp8 1`):** `0.79 GiB` drafter weights (`ds_W_lmd_f8` `485.0 MiB` + serial tables `181.9 MiB` + codebook `60.6 MiB` + `df_W_fc` `24.0 MiB` + 1-layer FP8 matrices `38.0 MiB`), `10.0 MiB` drafter KV context ring (2,560 rows for window 2,048), `6.4 MiB` drafter activations. On load, Gaudium logged **`8 FP8 matrices (8 from the cache, 0 quantised)`** (100% cache hit on our exported `fp8_143` cache).

---

## 2. Single-Card Driver Requirements (`--no-comm-layer` vs `/dev/infiniband/uverbs*`)

Measured on Gaudi 2 (SynapseAI `1.24.2`, `PT_HPU_LAZY_MODE=1`):

| Mode | Environment | `/dev/infiniband/uverbs*` needed? | Free / Total HBM after acquire |
|---|---|---|---:|
| `--no-comm-layer` | `ENABLE_EXPERIMENTAL_FLAGS=true INIT_HCCL_ON_ACQUIRE=false` | **No** (skips `hcclInitDevice(0)`) | **94.90 / 94.91 GiB** |
| Default | `INIT_HCCL_ON_ACQUIRE` unset (defaults `true` in `libSynapse.so`) | **Yes** (`/dev/infiniband/uverbs0` present) | **94.62 / 94.62 GiB** (`-0.29 GiB`) |

Note: Non-login container shells must also expose standard SynapseAI SDK paths (`GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so`, `HABANA_SCAL_BIN_PATH=/opt/habanalabs/engines_fw`, `HABANA_PLUGINS_LIB_PATH=/opt/habanalabs/habana_plugins`); `distill.py` sets these automatically via `setdefault` when the files exist.

---

## 3. On-HPU Distillation Speed (One Gaudi 2)

| Stage / Run | Precision | Throughput | Time per 100K tokens | Notes |
|---|---|---:|---:|---|
| Teacher top-64 logit precomputation (`L39_out @ W_lm^T`) | BF16 MME | `2,782 tok/s` | **35.9 s / 100K tok** | `15,300` tokens in `5.50 s`; **99.91% top-1 agreement** with `taps.bin` `tout` |
| Training v2 (`I = 4096`, frozen codebook, batch 32 × 5 drafts) | BF16 MME autocast + FP32 AdamW | **`4,349 pred tok/s`** | **23.0 s / 100K pred tok** | `399,360` predicted tokens (6 epochs) in `92.7 s` (`157 s` wall incl. precompute, val, FP8 export) |
| Training v1 (`I = 6144`, trainable codebook, batch 32 × 5 drafts) | BF16 MME autocast + FP32 AdamW | `4,185 pred tok/s` | **23.9 s / 100K pred tok** | `798,720` predicted tokens (12 epochs) in `~191 s` |

Validation trajectory on v2 (`744` held-out anchors from 6 disjoint requests):
- Untrained init: `val_loss = 12.3845`, `pos0_top1 = 0.00%`, `expected tok/launch = 1.000`
- Epoch 1: `train_loss = 4.8036`, `val_loss = 6.6742`, `pos0_top1 = 16.26%`, `top16 = 44.62%`, `expected tok/launch = 1.214`
- Epoch 2 (**selected best checkpoint**): `train_loss = 1.4328`, `val_loss = 6.9946`, `pos0_top1 = 17.34%`, `top16 = 43.28%`, `expected tok/launch = 1.234`
- Epochs 3–6: `train_loss` drops to `0.1510` while `val_loss` rises to `7.2597` (`15.3K` tokens saturate a 91M-param head by epoch 2; `--select-best val_accept` automatically restores epoch 2 before export).

---

## 4. On-Card Gaudium Evaluation (`Qwen3.6-35B-A3B-FP8`, `--max-ctx 4096`)

All evaluations ran on **4 strictly disjoint held-out non-repetitive prompts** (`tools/draft_distill/prompts.py --split eval`, `--chat --no-think --max-new 192`, `191` decoded tokens per prompt):
- **P0:** Rust Robin Hood hash table (`44` prompt tokens)
- **P1:** Irrationality of $\sqrt{2}$ and $\sqrt{p}$ (`43` prompt tokens)
- **P2:** C++20 lock-free SPSC ring buffer (`61` prompt tokens)
- **P3:** Python augmented interval tree (`55` prompt tokens)

### 4a. Prefill vs Decode Summary (4-Prompt Average)

| Configuration | Regime | Target / Drafter Precision | Avg Prefill (ms / tok/s) | Avg Decode `tok/s` | vs `K=0` | vs Untrained | Avg `tok/l` | `ms/l` | `pos0` acc | `--compare-k0` Identity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `K=0` baseline | Greedy | FP8 target / — | 34.1 ms (`1441 tok/s`)* | **57.62** | 1.000× | +9.0% | 1.000 | 17.36 | — | reference |
| Untrained DSpine v2 (`K=5`) | Greedy | FP8 target / BF16 drafter | 34.8 ms (`1453 tok/s`) | **52.88** | 0.918× (-8.2%) | 1.000× | 1.000 | 18.91 | 0.000 | **4/4 identical (768/768)** |
| Distilled DSpine v2 (`K=5`) | Greedy | FP8 target / BF16 drafter | 34.8 ms (`1454 tok/s`) | **65.11** | **1.130× (+13.0%)** | **1.231× (+23.1%)** | **1.231** | 18.91 | 0.175 | **4/4 identical (768/768)** |
| Distilled DSpine v2 (`K=5`) | Greedy | FP8 target / **FP8 + `ds_W_lmd_f8`** | 34.8 ms (`1454 tok/s`) | **66.09** | **1.147× (+14.7%)** | **1.250× (+25.0%)** | **1.236** | **18.70** | **0.178** | **4/4 identical (768/768)** |
| `K=0` reference (sampled) | `T=0.7, k=20, p=0.95, seed=7` | FP8 target / — | 35.2 ms | **56.29** | 1.000× | — | 1.000 | 17.77 | — | reference |
| Distilled DSpine v2 (`K=5`) | `T=0.7, k=20, p=0.95, seed=7` | FP8 target / **FP8 + `ds_W_lmd_f8`** | 35.0 ms (`1446 tok/s`) | **60.11** | **1.068× (+6.8%)** | — | **1.146** | **19.07** | **0.115** | **4/4 identical (768/768)** |

*\*Excludes first-use recipe compile on prompt 3 (`207.5 ms` compile overhead on cold shape).*

### 4b. Per-Prompt Breakdown (Greedy, Distilled DSpine v2 `FP8 + ds_W_lmd_f8`, `K=5`)

| Prompt | `K=0` tok/s | Untrained tok/s | Distilled BF16 tok/s | Distilled FP8 tok/s | FP8 vs `K=0` | `tok/l` (FP8) | `accept/pos` (FP8) |
|---|---:|---:|---:|---:|---:|---:|---|
| P0 (Rust Robin Hood) | 57.56 | 52.88 | 59.76 | **60.44** | **+5.0%** | 1.130 | `0.12 0.01 0.00 0.00 0.00` |
| P1 (Math $\sqrt{p}$) | 57.64 | 52.88 | 66.01 | **66.77** | **+15.8%** | 1.248 | `0.18 0.06 0.01 0.00 0.00` |
| P2 (C++20 SPSC) | 57.64 | 52.88 | 67.78 | **69.02** | **+19.7%** | 1.291 | `0.20 0.07 0.01 0.01 0.00` |
| P3 (Python Interval Tree) | 57.64 | 52.87 | 66.89 | **68.12** | **+18.2%** | 1.273 | `0.21 0.05 0.01 0.00 0.00` |
| **Mean** | **57.62** | **52.88** | **65.11** | **66.09** | **+14.7%** | **1.236** | — |

### 4c. Exactness Summary (`AGENTS.md` §7)

- **16 / 16 `--compare-k0` runs (`3,072 / 3,072` tokens across greedy + sampled `T=0.7, seed=7`, BF16 + `fp8_143`, untrained + distilled): 100% token-identical to `K=0`, 0 divergences.**

---

## 5. Key Takeaways

1. **Low draft overhead unlocks net speedup even on small captures:** A 1-layer FP8 DSpine draft block (`ds_W_lmd_f8` + FP8 layer weights) adds only `+1.34 ms/launch` (`18.70` vs `17.36 ms/launch`, `+7.7%`) over the 35B MoE verify step, so even `1.236 tok/launch` from just `15,300` self-captured tokens yields **`+14.7%` net `tok/s` over `K=0`** and **`+25.0%` over the untrained baseline**, winning on every single held-out prompt.
2. **Gaudi 2 MME makes soft-KL distillation cheap:** Precomputing top-64 teacher distributions over `248,320` vocab logits takes `35.9 s / 100K tokens`, and steady-state BF16 MME training runs at `23.0 s / 100K predicted tokens` on one Gaudi 2 card under `--no-comm-layer`.
3. **Scaling path:** Because `15.3K` tokens saturate by epoch 2 (`train_loss = 0.15`, `val_loss = 6.67`), capturing `100K–500K+` on-policy tokens with the same pipeline is the direct path to `2–4+ tok/launch` on models without a shipped drafter.
