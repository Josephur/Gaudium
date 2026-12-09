# Layer-Skip Self-Drafting Measurements on Intel Gaudi 2 (Issue #293)

Tier-A hardware measurements of training-free layer-skip self-drafting (`--spec layerskip`) on one Intel Gaudi 2 (HL-225, 96 GiB HBM2e, 2.45 TB/s nominal HBM bandwidth, SynapseAI 1.24.2, `--no-comm-layer`, `--max-ctx 4096`).

## Design Summary

- **Zero additional weight HBM, zero additional KV cache HBM:** Draft steps reuse the target model's resident weights (`W_*`) and KV caches directly (`g_ls_d0` / `g_ls_ds` + `g_ls_pack` / `g_ls_pick0`). Pure-attention models add `< 1 MiB` of draft scalars + logits; hybrid GDN models add one 1-slot draft scratch buffer per active GDN layer (registered in `act_specs` and reported under the `"drafter"` HBM ledger part), leaving the verified GDN checkpoint ring untouched (`ls_gdn_never_clobbers_verified`, `ls_gdn_no_alias`, `ls_gdn_step_chains` in `gaudium/verified/layer_skip.bend`).
- **Four per-layer modes (`LayerSkipMode`):** `LsFull`, `LsAttnOnly` (`nomlp`, skipping MLP/MoE FFN while keeping Attention/GDN), `LsMlpOnly` (`noattn`), and `LsSkip` (whole-layer skip).
- **Exactness (`AGENTS.md` §7):** Active full-attention layers write draft K/V strictly at positions `cursor_out .. cursor_out + kd - 1` (never below `cursor_out`), and the full-model verify step (`g_spec_vf*`) overwrites `[cursor_out .. cursor_out + kd + 1)` across all layers. Sampled requests use the same on-card position-seeded sampler at exact index `cursor + d + 1` (coupled sampling).
- **Why static schedules + `WidthPolicy` (not per-step dynamic CLaSp):** On Gaudi 2, SynapseAI executes statically compiled graph recipes (`synGraphCompile` takes seconds per distinct layer subset). Changing the active layer mask every verify round is incompatible with compiled-recipe latency, whereas a small static schedule compiled once at load (with optional `WidthPolicy` width adaptation) compiles in `~1-3 s` and pipelines cleanly with `depth = 2` enqueue-ahead.

---

## Test Prompts (Non-Repetitive, No Prompt-Lookup Advantage)

All throughput tables average three non-repetitive `--chat` prompts (`max_new = 192`, 191 decoded tokens each):
1. **Systems / Rust:** Robin Hood open-addressing hash table explanation and Rust implementation (`31-32` prompt tokens).
2. **Math / Proof:** Irrationality of $\sqrt{2}$ generalized to $\sqrt{p}$ for any prime $p$ (`40-41` prompt tokens).
3. **Concurrency / C++20:** Lock-free SPSC ring buffer with acquire-release memory ordering (`39-40` prompt tokens).

Vision exactness tests ran `gaudium/tests/vision_suite/number.png` (`Qwen3.8-27B-FP8`, 1200 patches -> 300 vision tokens) and `shapes.png` (`Qwen3.6-35B-A3B-FP8`) followed by a post-image text request, under both greedy and sampled (`T=0.7, top_k=20, top_p=0.95, seed=7`).

---

## 1. Exactness Summary (`--compare-k0`)

| Model | Precision / Arch | Regimes Tested | Identity vs `K=0` |
|---|---|---|---:|
| `Qwen3-8B` | BF16, 36L dense pure-attn | Greedy + sampled (`T=0.7, seed=7`), 10 schedules, `K=1..4` | **134 / 134 identical (0 failures)** |
| `Qwen3.8-27B-FP8` | FP8, 64L dense hybrid (48 GDN + 16 attn) | Greedy + sampled + `--lm-head fp8` + **Vision** (`number.png` + post-image text), 9 schedules, `K=1..4` | **139 / 139 identical (0 failures)** |
| `Qwen3.6-35B-A3B-FP8` | FP8, 40L MoE hybrid (256 experts, 30 GDN + 10 attn) | Greedy + sampled + `--lm-head fp8` + **Vision** (`shapes.png` + post-image text), 12 schedules, `K=1..4` | **185 / 185 identical (0 failures)** |
| **Total** | | | **458 / 458 identical (0 failures)** |

---

## 2. Best Measured Speedups vs `K=0` (Non-Repetitive Prompts)

| Model | Regime | Schedule & `K` | `K=0` tok/s | Layer-Skip tok/s | Speedup | `tok/l` | `ms/l` | `pos0` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.6-35B-A3B-FP8` | Greedy (BF16 head) | `keep=0.40,first=2,last=2,nomlp`, `K=2` | 57.00 | **70.64** | **1.239× (+23.9%)** | 2.449 | 34.67 | 0.82 |
| `Qwen3.6-35B-A3B-FP8` | Sampled `T=0.7, seed=7` | `keep=0.40,first=2,last=2,nomlp`, `K=2` | 56.57 | **71.79** | **1.269× (+26.9%)** | 2.523 | 35.14 | 0.85 |
| `Qwen3.6-35B-A3B-FP8` | Greedy (`--lm-head fp8`) | `keep=0.40,first=2,last=2,nomlp`, `K=1` | 57.68 | **70.31** | **1.219× (+21.9%)** | 1.794 | 25.52 | 0.80 |
| `Qwen3.8-27B-FP8` | Greedy (BF16 head) | `keep=0.62,first=4,last=4`, `K=1` | 66.19 | **74.50** | **1.126× (+12.6%)** | 1.827 | 24.52 | 0.83 |
| `Qwen3.8-27B-FP8` | Greedy (`--lm-head fp8`) | `keep=0.67,first=4,last=4`, `K=1` | 68.62 | **75.49** | **1.100× (+10.0%)** | 1.817 | 24.07 | 0.82 |
| `Qwen3.8-27B-FP8` | Sampled `T=0.7, seed=7` | `keep=0.67,first=4,last=4`, `K=1` | 65.62 | **69.79** | **1.064× (+6.4%)** | 1.778 | 25.47 | 0.78 |
| `Qwen3-8B` | Greedy (BF16) | `keep=0.67,first=4,last=4`, `K=1` | 124.09 | **128.09** | **1.032× (+3.2%)** | 1.732 | 13.53 | 0.74 |
| `Qwen3-8B` | Sampled `T=0.7, seed=7` | `keep=0.67,first=4,last=4`, `K=1` | 122.16 | **123.90** | **1.014× (+1.4%)** | 1.707 | 13.78 | 0.71 |

---

## 3. Full Schedule Sweeps (Greedy, 3-Prompt Average)

### 3a. `Qwen3.6-35B-A3B-FP8` (40L MoE Hybrid, `K=0` = `57.00 tok/s`, `17.54 ms/step`)

On this 256-expert MoE model, each layer's MoE FFN accounts for `~771 MiB` (`96.3%`) of weight traffic vs `26-32 MiB` (`3.7%`) for attention/GDN. Skipping 60% of MoE FFNs while keeping all 40 attention/GDN layers (`nomlp`) cuts draft pass latency to `~8.7 ms` (`0.49×` of `K=0`) while preserving `82%` pos-0 acceptance (`2.45 tok/launch` at `K=2`).

| Schedule | Best `K` | tok/s | vs `K=0` | `tok/l` | `ms/l` | `pos0` |
|---|---:|---:|---:|---:|---:|---:|
| `keep=0.25,first=2,last=2` | 1 | 47.65 | 0.836× | 1.057 | 22.20 | 0.06 |
| `keep=0.40,first=2,last=2` | 1 | 63.39 | 1.113× | 1.568 | 24.73 | 0.57 |
| `keep=0.50,first=2,last=2` | 1 | 61.26 | 1.075× | 1.618 | 26.41 | 0.62 |
| `keep=0.65,first=2,last=2` | 1 | 63.45 | 1.114× | 1.839 | 28.99 | 0.85 |
| `fullattn,first=2,last=2` | 1 | 43.47 | 0.763× | 1.019 | 23.46 | 0.02 |
| `keep=0.25,first=2,last=2,nomlp` | 1 | 66.73 | 1.171× | 1.581 | 23.69 | 0.59 |
| `keep=0.30,first=2,last=2,nomlp` | 1 | 65.56 | 1.151× | 1.602 | 24.43 | 0.61 |
| `keep=0.35,first=2,last=2,nomlp` | 1 | 70.47 | 1.237× | 1.775 | 25.19 | 0.78 |
| `keep=0.35,first=3,last=3,nomlp` | 1 | 68.66 | 1.206× | 1.730 | 25.19 | 0.74 |
| **`keep=0.40,first=2,last=2,nomlp`** | **2** | **70.64** | **1.239×** | **2.449** | **34.67** | **0.82** |
| `keep=0.50,first=2,last=2,nomlp` | policy | 67.21 | 1.179× | 2.731 | 40.43 | 0.86 |
| `keep=0.65,first=2,last=2,nomlp` | 2 | 63.25 | 1.110× | 2.667 | 42.17 | 0.90 |

### 3b. `Qwen3.8-27B-FP8` (64L Dense Hybrid, `K=0` = `66.19 tok/s`, `15.11 ms/step`)

| Schedule | Best `K` | tok/s | vs `K=0` | `tok/l` | `ms/l` | `pos0` |
|---|---:|---:|---:|---:|---:|---:|
| `keep=0.33,first=4,last=4` | 1 | 59.27 | 0.896× | 1.207 | 20.36 | 0.21 |
| `keep=0.50,first=4,last=4` | 1 | 66.05 | 0.998× | 1.505 | 22.79 | 0.51 |
| `keep=0.60,first=4,last=4` | 1 | 69.66 | 1.053× | 1.678 | 24.09 | 0.68 |
| **`keep=0.62,first=4,last=4`** | **1** | **74.50** | **1.126×** | **1.827** | **24.52** | **0.83** |
| `keep=0.67,first=4,last=4` | 1 | 72.77 | 1.099× | 1.832 | 25.17 | 0.83 |
| `keep=0.75,first=4,last=4` | 1 | 70.65 | 1.068× | 1.856 | 26.27 | 0.86 |
| `fullattn,first=4,last=4` | 1 | 61.51 | 0.930× | 1.264 | 20.54 | 0.27 |
| `keep=0.25,first=4,last=4,nomlp` | 1 | 60.82 | 0.919× | 1.417 | 23.29 | 0.41 |
| `keep=0.50,first=4,last=4,nomlp` | 1 | 67.36 | 1.017× | 1.717 | 25.49 | 0.72 |

### 3c. `Qwen3-8B` (36L Dense Pure-Attention BF16, `K=0` = `124.09 tok/s`, `8.06 ms/step`)

| Schedule | Best `K` | tok/s | vs `K=0` | `tok/l` | `ms/l` | `pos0` |
|---|---:|---:|---:|---:|---:|---:|
| `keep=0.33,first=3,last=3` | 1 | 103.88 | 0.837× | 1.147 | 11.04 | 0.15 |
| `keep=0.50,first=4,last=4` | 1 | 121.60 | 0.980× | 1.493 | 12.27 | 0.50 |
| `keep=0.62,first=4,last=4` | 1 | 118.08 | 0.952× | 1.546 | 13.10 | 0.55 |
| **`keep=0.67,first=4,last=4`** | **1** | **128.09** | **1.032×** | **1.732** | **13.53** | **0.74** |
| `keep=0.75,first=4,last=4` | 1 | 125.72 | 1.013× | 1.778 | 14.14 | 0.78 |
| `layers=0-11,24-35` | 1 | 125.05 | 1.008× | 1.690 | 13.52 | 0.69 |
| `keep=0.25,first=4,last=4,nomlp` | 1 | 97.78 | 0.788× | 1.194 | 12.21 | 0.20 |
| `keep=0.50,first=4,last=4,nomlp` | 1 | 119.16 | 0.960× | 1.606 | 13.47 | 0.61 |
| `keep=0.50,first=4,last=4,noattn` | 1 | 117.50 | 0.947× | 1.739 | 14.80 | 0.75 |

## Key Hardware Takeaways

1. **MoE-FFN skipping (`nomlp`) is a natural fit for Gaudi 2:** Because dense-masked MoE FFNs dominate per-layer HBM traffic (~96%), keeping every attention/GDN layer while skipping 60% of MoE FFNs delivers **+23.9% greedy / +26.9% sampled** speedup with zero additional weight HBM and zero training.
2. **Depth increases middle-layer redundancy:** Deeper dense models benefit proportionally more (`+3.2%` on 36L `Qwen3-8B` vs `+12.6%` on 64L `Qwen3.8-27B-FP8`).
3. **Optimal `K` stays small (`K=1..2`):** Because each self-draft pass still traverses 40-67% of target weights plus the full `lm_head`, sequential draft passes cost `0.49-0.68×` of a full verify step, making `K=1` (dense) and `K=2` (MoE `nomlp`) the throughput sweet spot.
