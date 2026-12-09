# Calibration-Free FP8 KV and Opt-In Walsh-Hadamard `k8v4` KV Cache

Issue [#292](https://github.com/Josephur/Gaudium/issues/292), building on PR [#336](https://github.com/Josephur/Gaudium/pull/336).

One Intel Gaudi 2 (HL-225, 96 GiB HBM, 95.06 GiB free at device open with 0.50 GiB headroom), SynapseAI SDK 1.24.2, driver `1.24.2.79e284b`. All server and long-context runs use `--no-comm-layer`, `HBM_GLOBAL_MEM_SIZE_MEGAS=16`, and a SCAL firmware-pool override (20 MiB `hbm_binary`). Model: `Qwen3.8-27B` (64 layers: 16 full-attention layers with 4 KV heads × `head_dim=256`, 48 Gated DeltaNet linear layers), in BF16 weights and per-output-channel FP8 weights (`--precision fp8` with cached FP8 matrices and static activation scales).

---

## Summary & Design Conclusion

1. **Calibration-free FP8 KV (`--kv-cache fp8`, `--kv-scales auto` / automatic fallback):**
   - Analytical per-head Cauchy-Schwarz V bounds eliminate the offline `--kv-calibrate` step with essentially identical quality: on BF16 weights, full-vocabulary mean KL vs BF16 KV is **0.001239 nats** (slightly *below* calibrated `kv_scales.txt` at **0.001362 nats**, with **100.00%** greedy top-1 agreement across 128 positions).
   - At ~61.8K isolated deep context (`Qwen3.8-27B-FP8`, `K=0`), `fp8 --kv-scales auto` halves KV HBM and is **4.7%–19.0% faster than BF16 KV across `p=1..4`** (`23.46 ms/step` / `159.4 tok/s` vs `27.08 ms/step` / `134.0 tok/s` at `p=4`).
   - Passes **6/6** multi-depth needles at 120K and 240K (10%, 50%, 90%) and **8/8** verified vision+text `K=0` token-identity checks with `DFlash2` (`5.27 tok/launch`).
   - **Gemma 4 note:** Gemma 4 remains BF16-KV-only today (`check_engine_setting_taken(false, false, ..., "Gemma 4")` refuses `fp8` and `k8v4`) because Gemma 4 attention kernels (`head_dim=512` global, `head_dim=256` sliding rings, `k=v` and shared KV) are BF16-only. Because Gemma 4 applies a unit-scale RMSNorm (`v_norm`) directly to V, its analytical V bound (`|V_i| <= sqrt(head_dim)`) requires no offline calibration once Gemma 4 FP8 attention kernels are implemented.

2. **Opt-in Walsh-Hadamard `k8v4` (`--kv-cache k8v4`, FP8-K + INT4-V):**
   - Calibration-free asymmetric KV layout (`392 B/pos/head` vs `512` FP8 / `1024` BF16: **−23.4% KV bytes vs FP8**, **−61.7% vs BF16**).
   - Retains very low KL divergence: **0.002769 nats** vs BF16 on BF16 weights (less than half the **0.005987 nats** shift of FP8 weights alone), and **0.008636 nats** vs BF16 (**0.007299 nats** vs calibrated `fp8-kv8`) on FP8 weights. Passes **6/6** needles at 120K and 240K (10%, 50%, 90%).
   - Expands single-card 96 GiB multi-lane capacity past FP8 KV:
     - **BF16 weights @ 256K/lane:** `2` (`bf16`) → `4` (`fp8`) → **`5` (`k8v4`, 5/5 live served)** (**2.50× vs BF16, 1.25× vs FP8**).
     - **FP8 weights @ 256K/lane:** `3` (`bf16`) → `6` (`fp8`) → **`8` (`k8v4`, 2.10M total tokens)** (**2.67× vs BF16, 1.33× vs FP8**).
     - **FP8 weights @ 128K/lane:** `7` (`bf16`) → `14` (`fp8`) → **`16` (`k8v4`, 16/16 live served at the `--parallel 16` ceiling, 2.10M total tokens + 2 kept prefix slots/lane)**.
   - Decode latency tradeoff: on-the-fly `attn_v4dq` (`u8 + bf16 -> bf16`) adds a linear **+7.1 ms/step per lane** at ~61.8K context (`+1.0–1.8 ms/step` at short 4K context), while 240K prefill is **6.2% faster** than `fp8` (`1,506` vs `1,418 tok/s`). Keeping `k8v4` strictly **opt-in** as a long-context concurrency lever is the right Gaudi 2 fit.
   - Verified `K=0` token-identical across both **DSpine** (`7,15` adaptive) and **DFlash2** (`K=7`) on text and vision (greedy and seeded sampled `0.7:20:0.95:0:7`) as well as multi-lane `p=2`.

---

## 1. Full-Vocabulary KL Divergence vs BF16 KV and FP8 KV

Exact `f64` KL divergence `Σ p (log p - log q)` over all 248,320 vocabulary entries across 128 teacher-forced positions on the BF16 greedy continuation of the `tools/quality/variants.json` agreement prompt (`Qwen3.8-27B`, `K=0`, `--max-ctx 4096`). A separate measurement-only build dumped the raw BF16 logits row at `logprobs::row_logprobs`; stable `f64` log-softmax and KL were computed on the host.

| Variant | Weight / KV | 128-pos top-1 agree | 128-pos NLL | Mean KL vs `bf16` (nats) | Max KL vs `bf16` (nats) | Mean KL vs `bf16-kv8` (nats) | Mean KL vs `fp8` BF16-KV (nats) | Mean KL vs `fp8-kv8` (nats) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` | BF16 / BF16 | 100.00% | 0.4293 | 0.000000 | 0.000000 | 0.001357 | 0.005904 | 0.006708 |
| `bf16-kv8` | BF16 / FP8 (cal) | 98.44% | 0.4317 | 0.001362 | 0.008245 | 0.000000 | 0.006656 | 0.007268 |
| `bf16-kv8-auto` | BF16 / FP8 (auto) | **100.00%** | 0.4286 | **0.001239** | 0.008229 | 0.001012 | 0.006927 | 0.007638 |
| `bf16-k8v4` | BF16 / k8v4 (auto) | 98.44% | 0.4310 | **0.002769** | 0.029138 | 0.002306 | 0.007891 | 0.008661 |
| `fp8` | FP8 / BF16 | 96.88% | 0.4265 | 0.005987 | 0.055380 | 0.006757 | 0.000000 | 0.005231 |
| `fp8-kv8` | FP8 / FP8 (cal) | 93.75% | 0.4380 | 0.006738 | 0.037443 | 0.007315 | 0.005180 | 0.000000 |
| `fp8-kv8-auto` | FP8 / FP8 (auto) | 96.09% | 0.4363 | 0.008405 | 0.135158 | 0.008438 | 0.006594 | 0.006738 |
| `fp8-k8v4` | FP8 / k8v4 (auto) | 94.53% | 0.4275 | **0.008636** | 0.056473 | 0.008681 | 0.007985 | **0.007299** |

Perplexity, full-corpus top-1 accuracy, 256-token agreement, and 8K/28K/60K needle bars (`tools/quality/quality.py --full`, 7/7 PASS) were recorded on identical kernels in PR [#336](https://github.com/Josephur/Gaudium/pull/336) (`bf16` PPL `3.3537`, `bf16-kv8-auto` `3.3603` / `1.0020×`, `bf16-k8v4` `3.3580` / `1.0013×`, `fp8-kv8-auto` `3.3712` / `1.0052×`, `fp8-k8v4` `3.3783` / `1.0073×`, all 9/9 needles).

---

## 2. 120K and 240K Multi-Depth Needle Retrieval (`Qwen3.8-27B-FP8`, 256K Cap)

Greedy `K=0`, text-only, `--max-ctx 262144`, `cache_prompt: false`, `max_tokens: 32`, distinct 5-digit passkeys in synthetic decoy-number haystacks. Decode `ms/tok` is reported from warm 50% / 90% runs (the first 10% run at each new chunk count includes one-time lazy recipe preparation).

| KV mode | Prompt tokens | Depth | Passkey | Exact match | Prefill (s) | Prefill (tok/s) | Decode warm (ms/tok) |
| --- | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `bf16` (ref) | 120,251 | 50% | `73914` | PASS | 24.47 | 4,913.8 | 21.65 |
| `bf16` (ref) | 240,353 | 50% | `39174` | PASS | 68.18 | 3,525.0 | 24.50 |
| `fp8 --kv-scales auto` | 120,178 | 10% | `48291` | PASS | 50.74 | 2,368.3 | 24.32 *(cold)* |
| `fp8 --kv-scales auto` | 120,251 | 50% | `73914` | PASS | 50.78 | 2,368.1 | 13.95 |
| `fp8 --kv-scales auto` | 120,143 | 90% | `61825` | PASS | 50.65 | 2,372.1 | 13.96 |
| `fp8 --kv-scales auto` | 240,338 | 10% | `84512` | PASS | 169.44 | 1,418.4 | 21.82 *(cold)* |
| `fp8 --kv-scales auto` | 240,353 | 50% | `39174` | PASS | 169.47 | 1,418.3 | 15.56 |
| `fp8 --kv-scales auto` | 240,374 | 90% | `52683` | PASS | 169.49 | 1,418.2 | 15.56 |
| `k8v4` | 120,178 | 10% | `48291` | PASS | 49.69 | 2,418.7 | 31.77 *(cold)* |
| `k8v4` | 120,251 | 50% | `73914` | PASS | 49.70 | 2,419.4 | 21.48 |
| `k8v4` | 120,143 | 90% | `61825` | PASS | 49.59 | 2,422.9 | 21.46 |
| `k8v4` | 240,338 | 10% | `84512` | PASS | 159.63 | 1,505.6 | 46.07 *(cold)* |
| `k8v4` | 240,353 | 50% | `39174` | PASS | 159.61 | 1,505.9 | 29.95 |
| `k8v4` | 240,374 | 90% | `52683` | PASS | 159.62 | 1,505.9 | 29.94 |

**Result:** **14/14 PASS** (6/6 `fp8 --kv-scales auto`, 6/6 `k8v4`, 2/2 `bf16`).

---

## 3. Isolated `ms/step` at `bs=1` and `p=2..4` Lanes (`Qwen3.8-27B-FP8`, 64K Cap)

Greedy `K=0`, text-only (`--model-vision off`), `--max-ctx 65536`.
- **Short context:** median of 3 synchronized concurrent rounds (~25-token prompts, `max_tokens: 128`, `cache_prompt: false`).
- **Deep context (isolated decode):** each of the `p` lanes first fills a distinct ~61,800-token prompt (`max_tokens: 1`, `cache_prompt: true`), then all `p` lanes decode 64 tokens concurrently from a short continuation reusing `61,440` (`bf16`) / `61,696` (`fp8`, `k8v4`) cached KV positions (only 75–432 uncached tail tokens, <110 ms prefill), isolating batched decode `ms/step` (`predicted_ms / predicted_n` median across lanes) from prefill.

| Lanes `p` | KV mode | HBM total / KV (GiB) | Short agg tok/s | 61.8K fill prefill (s/lane) | 61.8K isolated decode (ms/step) | 61.8K isolated agg (tok/s) | `k8v4` delta vs `fp8` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `bf16` | 37.04 / 4.00 | 67.50 | 10.23 | 16.32 | 60.69 | — |
| 1 | `fp8` (`auto`) | 33.46 / 2.00 | 67.77 | 17.53 | **15.59** | **63.56** | — |
| 1 | `k8v4` | 33.37 / 1.53 | 65.13 | 17.94 | 22.86 | 43.48 | +7.27 ms (+46.6%) |
| 2 | `bf16` | 42.81 / 8.00 | 111.13 | 10.23 | 20.23 | 94.32 | — |
| 2 | `fp8` (`auto`) | 37.23 / 4.00 | 119.93 | 17.52 | **18.58** | **103.53** | — |
| 2 | `k8v4` | 36.67 / 3.06 | 106.39 | 17.93 | 32.93 | 59.27 | +14.35 ms (+77.2%) |
| 3 | `bf16` | 48.43 / 12.00 | 163.16 | 10.23 | 23.85 | 116.10 | — |
| 3 | `fp8` (`auto`) | 40.85 / 6.00 | 171.71 | 17.50 | **21.21** | **135.07** | — |
| 3 | `k8v4` | 39.82 / 4.59 | 152.86 | 17.91 | 42.65 | 68.63 | +21.44 ms (+101.1%) |
| 4 | `bf16` | 54.05 / 16.00 | 210.64 | 10.23 | 27.08 | 134.04 | — |
| 4 | `fp8` (`auto`) | 44.46 / 8.00 | 219.74 | 17.50 | **23.46** | **159.41** | — |
| 4 | `k8v4` | 42.96 / 6.12 | 193.11 | 17.91 | 52.00 | 74.22 | +28.54 ms (+121.7%) |

Because `attn_v4dq` runs once per lane per chunk per attention layer, its deep-context decode overhead scales linearly at **~7.1 ms/step per lane** at 61.8K context.

---

## 4. Maximum Concurrent Lanes × Context Length on 96 GiB (`#278`)

Measured directly on Gaudi 2 (`95.06 GiB` free at open, `0.50 GiB` headroom → `94.56 GiB` usable; greedy `K=0`, text-only). Each boundary was probed at both `p_max` (`HbmFits`) and `p_max + 1` (`HbmShort`, refused by the verified HBM planner before allocation), with live concurrent batches verified at the `k8v4` frontier beyond FP8's limit.

| Weights | Context / lane | KV mode | Max lanes `p_max` | Total ctx capacity | `p_max` HBM plan (GiB) | `p_max + 1` verified refusal | Live frontier check |
| --- | ---: | --- | ---: | ---: | --- | --- | --- |
| BF16 (50.37 GiB) | 262,144 (256K) | `bf16` | **2** | 524,288 | 94.38 (KV 32.00, 3 pfx/lane) | `p=3`: 109.96 GiB (−15.41 GiB) | — |
| BF16 (50.37 GiB) | 262,144 (256K) | `fp8` (`auto`) | **4** | 1,048,576 | 94.54 (KV 32.00, 3 pfx/lane) | `p=5`: 101.24 GiB (−6.68 GiB) | — |
| BF16 (50.37 GiB) | 262,144 (256K) | **`k8v4`** | **5** | **1,310,720** | 94.10 (KV 30.62, 1 pfx/lane) | `p=6`: 99.94 GiB (−5.39 GiB) | **5/5 concurrent requests OK** (`0.602 s`) |
| FP8 (27.73 GiB) | 262,144 (256K) | `bf16` | **3** | 786,432 | 91.45 (KV 48.00, 8 pfx/lane) | `p=4`: 99.33 GiB (−4.77 GiB) | — |
| FP8 (27.73 GiB) | 262,144 (256K) | `fp8` (`auto`) | **6** | 1,572,864 | *(p=7 fails by 0.91 GiB)* | `p=7`: 95.47 GiB (−0.91 GiB) | — |
| FP8 (27.73 GiB) | 262,144 (256K) | **`k8v4`** | **8** | **2,097,152** | 93.92 (KV 49.00, 3 pfx/lane) | `p=9`: 96.99 GiB (−2.43 GiB) | Loaded & ready on card |
| FP8 (27.60 GiB) | 131,072 (128K) | `bf16` | **7** | 917,504 | 94.45 (KV 56.00, 2 pfx/lane) | `p=8`: 98.31 GiB (−3.75 GiB) | — |
| FP8 (27.60 GiB) | 131,072 (128K) | `fp8` (`auto`) | **14** | 1,835,008 | 94.37 (KV 56.00, 0 pfx/lane) | `p=15`: 98.82 GiB (−4.26 GiB) | — |
| FP8 (27.60 GiB) | 131,072 (128K) | **`k8v4`** | **16** *(engine max)* | **2,097,152** | 93.70 (KV 49.00, 2 pfx/lane) | Hits `--parallel 16` cap with headroom | **16/16 concurrent requests OK** (`0.807 s`) |

---

## 5. `K=0` Token Identity Across Drafters & Vision (`AGENTS.md` §7)

### Single-stream verified `--vision-suite` (`Qwen3.8-27B-FP8`, 4 cases × 2 samplers = 8 checks/row)

Each row runs text before images, three image cases (`shapes.png`, `number.png`, `two-images`), and text after images, under both greedy (`0`) and seeded sampled (`0.7:20:0.95:0:7`), comparing every run against its own `K=0` reference (`--compare-k0`).

| Configuration | Method | Identity vs `K=0` | Semantic answers | Post-image text | Mean accept | Tok / launch | Result |
| --- | --- | :---: | :---: | :---: | ---: | ---: | :---: |
| `qwen3.8-27b-fp8-k8v4` | `k0` | 8/8 | 8/8 | ok | — | 1.00 | **PASS** |
| `qwen3.8-27b-fp8-k8v4` | `dspine` (`--draft-k 7,15`) | 8/8 | 8/8 | ok | 44.2% | 5.27 | **PASS** |
| `qwen3.8-27b-fp8-k8v4` | `dflash2` (`K=7`) | 8/8 | 8/8 | ok | 58.6% | 5.00 | **PASS** |
| `qwen3.8-27b-fp8-kv8-auto` | `dflash2` (`K=7`) | 8/8 | 8/8 | ok | 66.7% | 5.27 | **PASS** |

### Multi-lane (`--parallel 2`) identity on `k8v4` (`Qwen3.8-27B-FP8`, greedy, 128 gen tokens, 2 concurrent prompts)

- `k0` (`p=2`) vs `k0` (`p=1`): **bit-identical** on both prompts (`565` and `671` chars).
- `dspine` (`--draft-k 7,15`, `p=2`) vs `k0` (`p=1`): **bit-identical** on both prompts.
- `dflash2` (`K=7`, `p=2`) vs `k0` (`p=1`): **bit-identical** on both prompts.

Draft-tree verification (`KdTree`), MTP (`KdOther`), and assistant drafters (`KdOther`) remain intentionally refused cleanly via verified `kv_k8v4_load_check` / `kv8_load_check`.
