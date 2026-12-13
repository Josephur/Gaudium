# Qwen4-35B-A3B post-Wave-MME benchmark and device trace (`a4e4b431`)

Formal baseline of `Qwen4-35B-A3B` on one Intel Gaudi 2 HL-225 (`96 GiB` HBM2e, `2,450 GB/s` peak bandwidth, `48 MiB` SRAM, `4` MMEs, `24` TPCs, `8` eDMAs; vendor architecture specification, tier B) with BF16 and FP8 Wave MME routed-MoE lowering and DFlash2 speculative decoding on Gaudium `a4e4b431`.

FP8 lane bindings, host PLE stalls, HC projection scheduling, and the small-width Wave planner after #377 are covered in the [decode follow-up](decode-follow-up.md).

The later [Compact Wave MME](compact.md) measurements cover variable-height
expert routing on the server. The experimental BF16 CLI uses
[Direct-SCAL](direct-decode.md) with [grouped layers](direct-groups.md)
and [parallel MME readback](direct-readback.md). The
[G2R1 comparison](direct-g2r1.md) isolates command reads, completion
reports and scheduling on the same decoder. The [Wave MME controls](direct-wave-control.md)
compare both builds with the same inputs and isolate the cost of processing
the prompt one row at a time.
Running [one Direct-SCAL program per token](direct-token.md) then passes
the matched Wave control on that decoder.

**Main findings:**

1. **Why smoke checks reach ~251–262 tok/s while broad prompts average ~150–192 tok/s:** Real `T = 8` (`K = 7`) Wave MME cycle time on `a4e4b431` is **15.56–15.84 ms on device + 0.75–1.17 ms steady-state host gap = 16.31–17.01 ms/cycle** in BF16 (**15.68–15.91 ms + 0.94–1.19 ms = 16.62–17.37 ms/cycle** in FP8), not ~12.4 ms. The ~12.4 ms figure matches `K = 3` (`T = 4`: 11.72–11.80 ms device + 0.50–0.92 ms gap = **12.25–12.84 ms/cycle**). At 16.31 ms/cycle, reaching 251–262 tok/s requires `AL ≈ 4.1–4.3` (reproduced on `json_extract`: `AL = 4.11` → **251.0 tok/s** at `B = 1`, `AL = 4.35` → **231.1 tok/s** at `B = 2` including first-use wave-map parse, or 266.9 tok/s steady-state). Across `T = 8`, 2.01 ms (BF16) to 2.70 ms (FP8) per cycle is pure 0-engine intra-step Synapse ECB bubble idle, 0.93–0.97 ms is the `L#_mw_plan` Wave MME TPC planner, and MME‖TPC overlap is only 1.1–2.0%.
2. **Every width switch pays a +0.51 to +0.79 ms `arm_monolithic()` stall, and `--parallel 2` drops `K = 3`:** Switching between `K = 1 ↔ 3 ↔ 7` drains the compute stream and re-arms ARC31/32, adding **+0.51 to +0.59 ms** (BF16) and **+0.54 to +0.79 ms** (FP8) above steady-state gaps (with one-time `get_or_parse_wave_map()` spikes up to 35–47 ms). Even so, adaptive `K = 1,3,7` beats fixed `K = 7` on every prompt in categories 1–3 (**+14% to +41%** in FP8, **+21% to +57%** in BF16) whenever `AL(K=7) < 4.0`, because `K = 3` costs 27% less per cycle than `K = 7`. Because `--parallel 2` omits `K = 3` and only offers `{K=1, K=7}`, single-stream coding and math prompts fall back to `K = 1` and lose 15–18% versus `--parallel 1` (`py_code` 189.7 → 161.2 tok/s, `go_code` 192.2 → 163.5 tok/s).
3. **Why FP8 Wave MME trails BF16 on single-stream decode yet wins on `B = 2` pairs and long context:** Untimed device traces show FP8 saves **−0.838 ms** (`K = 0`) and **−1.424 ms** (`K = 7`) of MME time, but gives all of it back in **+0.479 / +0.720 ms** of extra TPC cast/scale work (+384 to +480 extra TPC signals/launch) and **+0.540 / +0.689 ms** of extra intra-step 0-engine bubbles (+0.13 to +0.16 ms net on-device regression), compounded by lower DFlash2 acceptance on high-AL structured output (`json_extract` `AL` 4.11 → 3.52). At `B = 2` concurrent pairs (`W2_2`), 2-lane routed expert traffic begins amortizing that fixed dense FP8 tax: FP8 beats BF16 on all three pairs (**253.5 vs 240.4 tok/s** wall on `ts_react + math`, +5.5%) while using **31.2 GiB less HBM** (50.67 vs 81.86 GiB).
4. **Why `K = 0` Wave MME regressed +0.95 ms versus pre-Wave-MME BF16, while 64K–128K prefill runs at 5.4K–5.8K tok/s:** At `T = 1` (`K = 0`), Wave MME adds 0.694 ms of TPC routing/gather/combine (`L#_mw_plan` 0.342 ms) plus ~0.36 ms of extra TPC↔MME fences, moving bare decode from 6.79 ms (147.2 tok/s, pre-Wave-MME [host-gap](../host-gap/README.md)) to **7.78–7.86 ms (127.3–128.6 tok/s)**. On cold unseen prefill at 253,952 context, compile-excluded throughput reaches **5,796 / 5,412 tok/s** (BF16) and **5,797 / 5,436 tok/s** (FP8) at 64K / 128K (`~23.9 s` TTFT at 128K), even though `T > 64` tiles still fall back to stock `moe_bf16` / `moe_hf8` (37.4% of `T = 2048` BF16 prefill time and 10–22 min cold FP8 recipe compiles).
5. **Baseline `a4e4b431` bugs caught during measurement:**
   - Under `--parallel 2` FP8 Wave MME, bare `K = 0` (`--method 0`) fails every request with `recipe g_q4_bstep_B1_C1_fp8_mmew: no buffer for tensor 's0_L3_core_cs'` (slot-prefixing the shared `L3_core_cs` FP8 scale tensor).
   - Under `--generate` BF16 fixed `K = 7` (66.88 GiB weights in an 85.9 GiB container cgroup), random host PLE lookups trigger reproducible ~55–61 ms host stalls (+2.7 ms/cycle average, 19.8 ms/cycle across two independent runs versus 16.99 ms steady-state); FP8 (35.69 GiB weights) shows zero such stalls (17.37 ms/cycle).

## Hardware scorecard

All runs are greedy (`temperature = 0`), text-only (`--no-vision`), `253,952` context, `MME_FW = eng_g2cf_mme.bin` (ABI v1, `caps = 0x7f`), `--busy-wait 50000`, `GAUDIUM_MTP_GATE=0`, `--flight-recorder-sleep-us 0`. `Wall E2E` excludes one-time on-demand recipe compilation (raw and clean values are in [decode.csv](decode.csv)). `Est. HBM GB/s` uses Gaudium's analytical active-tensor byte model ([docs/profiling.md](../../profiling.md), decimal GB = `1e9` bytes, upper-bound uniform expert routing `1 - (248/256)^rows`) divided by median cycle time, shown as a share of Gaudi 2's `2,450 GB/s` peak.

| Configuration | Scope | Decode tok/s (med / peak) | Wall E2E tok/s (med) | ms/cycle (med) | AL (med) | Est. HBM GB/s (% of 2,450) | FR dev ms | FR steady gap (share) | FR switch gap | HBM plan (GiB) | Host RSS / peak (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 `B=1` `K=0` (serve) | 15 prompts | 127.26 / 128.15 | 124.67 | 7.86 | 1.00 | 973.2 (39.7%) | 7.538 | 0.339 ms (4.3%) | — | 76.67 | 1.8 / 70.2 |
| BF16 `B=1` `K=1,3,7` (serve) | 15 prompts | 167.79 / 250.98 | 156.56 | 13.19 | 2.24 | 1,077.3 (44.0%) | 11.718 | 0.923 ms (7.3%) | 1.480 ms | 76.67 | 1.8 / 70.2 |
| FP8 `B=1` `K=0` (serve) | 15 prompts | 124.00 / 124.78 | 121.41 | 8.07 | 1.00 | 649.6 (26.5%) | 7.676 | 0.390 ms (4.8%) | — | 45.48 | 1.75 / 35.50 |
| FP8 `B=1` `K=1,3,7` (serve) | 15 prompts | 141.63 / 197.99 | 139.13 | 13.59 | 2.15 | 659.9 (26.9%) | 11.796 | 1.016 ms (7.9%) | 1.616 ms | 45.48 | 1.75 / 35.50 |
| BF16 `B=2` `K=0` (1 stream) | 15 prompts | 128.56 / 129.34 | 126.14 | 7.78 | 1.00 | 877.0 (35.8%) | 7.457 | 0.336 ms (4.3%) | — | 81.86 | 2.59 / 70.22 |
| BF16 `B=2` `K=1,3,7` (1 stream) | 15 prompts | 150.28 / 231.14 | 144.85 | 10.52 | 1.66 | 918.6 (37.5%) | 9.644 | 0.374 ms (3.7%) | 0.983 ms | 81.86 | 2.59 / 70.22 |
| FP8 `B=2` `K=1,3,7` (1 stream) | 15 prompts | 149.62 / 240.83 | 138.58 | 10.78 | 1.63 | 582.7 (23.8%) | 9.938 | 0.446 ms (4.3%) | 1.112 ms | 50.67 | 1.75 / 35.50 |
| FP8 `B=2` `K=0` (serve) | 15+6 reqs | *error* | — | — | — | — | — | — | — | 50.67 | 1.75 / 35.50 |
| BF16 `B=2` `K=0` (2 streams agg) | 3 pairs | 204.33 / 206.98 | 193.65 | 9.74 | 2.00 | 918.0 (37.5%) | 9.397 | 0.341 ms (3.5%) | — | 81.86 | 2.59 / 70.22 |
| BF16 `B=2` `K=1,3,7` (2 streams agg) | 3 pairs | 221.03 / 257.61 | 195.42 | 13.03 | 2.94 | 1,040.1 (42.5%) | 12.503 | 0.524 ms (4.0%) | — | 81.86 | 2.59 / 70.22 |
| FP8 `B=2` `K=1,3,7` (2 streams agg) | 3 pairs | 217.45 / 271.88 | 201.92 | 12.88 | 3.00 | 645.3 (26.3%) | 12.287 | 0.588 ms (4.6%) | — | 50.67 | 1.75 / 35.50 |
| BF16 `--generate` `K=0` | 5 Cat 1–3 | 127.40 / 127.40 | 123.10 | 7.85 | 1.00 | 974.4 (39.8%) | 7.517 | 0.338 ms (4.3%) | — | 76.67 | 1.8 / 70.2 |
| BF16 `--generate` fixed `K=7` | 5 Cat 1–3 | 144.80 / 169.30 | 138.93 | 19.82 | 2.85 | 1,058.3 (43.2%) | 15.821 | 1.169 ms (6.9%) | — | 76.67 | 1.8 / 70.2 |
| BF16 `--generate` `K=1,3,7` | 5 Cat 1–3 | 194.20 / 210.20 | 183.82 | 12.89 | 2.49 | 1,102.4 (45.0%) | 11.757 | 0.495 ms (4.0%) | 1.111 ms | 76.67 | 1.8 / 70.2 |
| FP8 `--generate` fixed `K=7` | 5 Cat 1–3 | 162.90 / 202.00 | 154.58 | 17.37 | 2.82 | 711.1 (29.0%) | 15.891 | 1.188 ms (7.0%) | — | 45.48 | 1.75 / 35.50 |
| FP8 `--generate` `K=1,3,7` | 5 Cat 1–3 | 196.20 / 229.90 | 184.59 | 12.58 | 2.48 | 712.9 (29.1%) | 11.802 | 0.525 ms (4.3%) | 1.122 ms | 45.48 | 1.75 / 35.50 |

- For `B = 1` (`--parallel 1`), the solo engine runs non-bucketed `C = 63` (258,048-position QSA indexer scan on every step, ~0.83 GB extra per step) and checkpointed GDN (`df2`). For `B = 2` (`--parallel 2`), the lane engine runs bucketed `C = 1` (4,096 positions at short context) and GDN replay (`df2r`).
- In the `FR` columns for adaptive rows, `FR dev ms` and `FR steady gap` report the dominant launch shape (`K = 3` on `B = 1` and `--generate`; `K = 1` on `B = 2` single-stream). Full per-width launch timing appears in the flight-recorder section below.
- For `B = 2` concurrent pairs, `Decode tok/s` is the sum of both streams' decode rates and `Wall E2E` is the pair's aggregate `total_completion_tokens / pair_wall_s`.

## Server decode by category (`B = 1` vs `B = 2`, BF16 vs FP8)

The 15-prompt `multi` suite splits into three decode categories:
- **Cat 1 (Structured / schema / repetitive, 4 prompts):** `json_extract`, `md_table`, `repeat`, `ts_react`
- **Cat 2 (Coding + math, 4 prompts):** `py_code`, `go_code`, `code_review`, `math`
- **Cat 3 (Prose / reasoning / translate / summarize, 7 prompts):** `zh_explain`, `zh_essay`, `en_essay`, `en_science`, `translate`, `summarize`, `think_logic`

| Category | BF16 `B=1` `K=0` | BF16 `B=1` `1,3,7` (AL) | FP8 `B=1` `K=0` | FP8 `B=1` `1,3,7` (AL) | BF16 `B=2` `1,3,7` (AL) | FP8 `B=2` `1,3,7` (AL) |
|---|---:|---:|---:|---:|---:|---:|
| **Cat 1 Structured** (med / peak) | 127.2 / 128.2 | **174.9 / 251.0** (2.33 / 4.11) | 124.1 / 124.8 | 161.5 / 194.4 (2.31 / 3.52) | 158.9 / 231.1 (1.69 / 4.35) | 158.4 / 240.8 (1.80 / 4.00) |
| **Cat 2 Coding + Math** (med / peak) | 127.2 / 127.3 | **190.4 / 192.2** (2.52 / 2.84) | 123.9 / 124.0 | 182.0 / 198.0 (2.49 / 2.78) | 162.4 / 163.5 (1.71 / 2.04) | 155.1 / 181.6 (1.88 / 2.32) |
| **Cat 3 Prose / Reason** (med / peak) | 127.3 / 127.6 | 141.0 / 172.6 (1.50 / 2.29) | 124.0 / 124.4 | 132.3 / 153.5 (1.55 / 2.31) | **145.2 / 150.3** (1.47 / 1.69) | 139.8 / 162.2 (1.51 / 1.72) |
| **All 15 prompts** (median / mean) | 127.3 / 127.3 | **167.8 / 164.2** | 124.0 / 124.1 | 141.6 / 150.5 | 150.3 / 154.4 | 149.6 / 153.4 |

### Concurrent `B = 2` pairs (aggregate wall / sum decode tok/s)

| Pair | BF16 `K=0` wall (sum dec) | BF16 DFlash2 wall (sum dec) | FP8 DFlash2 wall (sum dec) | FP8 vs BF16 DFlash2 |
|---|---:|---:|---:|---:|
| `py_code + zh_essay` | **193.65** (200.5) | 181.13 (208.3) | 183.53 (210.4) | **+1.3%** |
| `en_essay + summarize` | 180.45 (207.0) | 195.42 (221.0) | **201.92** (217.5) | **+3.3%** |
| `ts_react + math` | 195.33 (204.3) | 240.37 (257.6) | **253.52** (271.9) | **+5.5%** |

- In `B = 2` pairs, `lanes` runs both streams at `W2_2` (`K = 1` per lane, 4 total rows/step). Because `py_code + zh_essay` pairs a low-acceptance prose prompt (`zh_essay`, `AL = 1.24`) with a coding prompt at `13.03 ms/cycle` vs `9.74 ms/cycle` for `K = 0`, DFlash2 `W2_2` trails `K = 0` on aggregate wall throughput for that pair.
- On `ts_react + math` (`AL = 1.79 + 1.81` in FP8), FP8 Wave MME runs `W2_2` **0.216 ms faster on device** than BF16 (12.287 vs 12.503 ms), lifting aggregate wall throughput to **253.5 tok/s** (271.9 tok/s sum decode).
- Why `--parallel 2` trails `--parallel 1` on single-stream Cat 2 (`162.4` vs `190.4 tok/s` BF16): `--parallel 1` exposes `K = 1, 3, 7`, so `py_code`, `go_code`, `ts_react`, `code_review`, and `md_table` run 93–98% of steps at `K = 3` (12.8–13.3 ms/cycle, `AL = 2.3–2.5`). `--parallel 2` only compiles `{K=1, K=7}` (omitting `K = 3`), so `WidthPolicy` stays on `K = 1` (10.0 ms/cycle, `AL = 1.66–1.72`) unless `AL` justifies the jump to `K = 7` (16.3 ms/cycle).

## Fixed `K = 7` vs adaptive `K = 1,3,7` (`--generate`)

Because `--serve` unconditionally clears `--draft-k` for Qwen4 DFlash2, fixed `K = 7` versus adaptive `K = 1,3,7` was measured via `--generate --spec dflash2` on five 512-token prompts (after a 95-token warm-up) with `--chat --no-think --temperature 0 --max-ctx 253952`.

| Prompt (category) | BF16 `K=0` dec | BF16 fixed `K=7` dec (AL, ms/cyc) | BF16 `1,3,7` dec (AL, ms/cyc) | FP8 fixed `K=7` dec (AL, ms/cyc) | FP8 `1,3,7` dec (AL, ms/cyc) | FP8 `1,3,7` vs `K=7` |
|---|---:|---:|---:|---:|---:|---:|
| `cat1_json` (Cat 1 JSON) | 127.4 | 144.8 (2.85, 19.71) | **194.2** (2.49, 12.84) | 162.9 (2.82, 17.33) | **196.2** (2.48, 12.64) | **+20.4%** |
| `cat1_table` (Cat 1 MD table) | 127.4 | 169.3 (3.25, 19.23) | 205.0 (2.73, 13.33) | 202.0 (3.50, 17.33) | **229.9** (2.94, 12.78) | **+13.8%** |
| `cat2_rust` (Cat 2 Rust LRU) | 127.3 | 141.6 (2.81, 19.82) | **190.5** (2.46, 12.89) | 150.6 (2.63, 17.49) | 184.1 (2.30, 12.50) | **+22.2%** |
| `cat2_pymath` (Cat 2 Python+CG) | 127.4 | 157.4 (3.17, 20.16) | 210.2 (2.75, 13.07) | 179.3 (3.12, 17.37) | **212.6** (2.68, 12.58) | **+18.6%** |
| `cat3_prose` (Cat 3 Essay) | 127.4 | 90.6 (1.82, 20.15) | **142.0** (1.51, 10.64) | 98.9 (1.73, 17.51) | 139.5 (1.61, 11.55) | **+41.0%** |

- **Why adaptive `1,3,7` beats fixed `K = 7` across all five prompts:** At `a4e4b431` step times, `K = 7` costs 17.33–17.51 ms/cycle (clean FP8) vs 12.50–12.78 ms/cycle for `K = 3` (+38%). On these five prompts, draft acceptance decays past draft position 3 (`P(accept | pos 3)` = 0.18–0.27, `pos 4` = 0.11–0.21, `pos 6` = 0.03–0.12), so `K = 7` gains only +14% to +19% more `AL` than `K = 3` at +38% more cycle cost. Fixed `K = 7` only wins when `AL(K=7) >= 4.0–4.5` (such as `json_extract` at `AL = 4.11–4.35`, or once Phase 1–3 cuts `T = 8` cycle time toward ~10–11 ms).
- **Reproducible BF16 `--generate` `K = 7` host stalls:** In BF16 `--generate`, steady-state `K = 7` launches run `15.821 ms` on device + `1.169 ms` gap = `16.99 ms`, matching FP8 (`15.891 + 1.188 = 17.08 ms`). However, two independent BF16 `K = 7` runs (`k7` and `k7_r2`) both hit ~53 periodic 55–61 ms inter-launch gaps (+2.7 ms/cycle average, raising wall cycle time to 19.2–20.2 ms), whereas FP8 `K = 7` (35.7 GiB vs 66.9 GiB weights in the same 85.9 GiB cgroup) had zero 58 ms stalls (`max` gap 15.3 ms). Even without those stalls (at 17.0 ms/cycle), BF16 fixed `K = 7` would still trail adaptive `1,3,7` on all five prompts (`cat1_table` 191 vs 205 tok/s, `cat2_pymath` 186 vs 210 tok/s, `cat3_prose` 107 vs 142 tok/s).

## Flight-recorder device gaps and `arm_monolithic()` switch stalls

Parsed from `.bin` recordings (`--flight-recorder-sleep-us 0`, 0 overwritten records in every run, 36.7–78.6 µs polling cadence) via `tools/flight_recorder.py`. Each transition compares steady-state same-width inter-launch gaps against cross-width switches that invoke `arm_monolithic()` (compute stream drain + synchronous `meta_rows` / `rtr` H2D + ARC31/32 DCCM re-arm).

| Run | Launch shape (~MME, ~TPC, ~EDMA) | Decode width | Device median (ms) | Steady same-width gap (ms) | Switch-in transition | Switch gap median (ms) | `arm_monolithic()` stall delta |
|---|---|---|---:|---:|---|---:|---:|
| BF16 `B=1` (serve) | `(1440, 704, 4)` | `K=0` | 7.538 | 0.339 (4.3%) | — | — | — |
| BF16 `B=1` (serve) | `(2192, 800, 30)` | `K=1` | 9.601 | 0.691 (6.7%) | `K=3 → K=1` | 1.206 | **+0.515 ms** |
| BF16 `B=1` (serve) | `(3472, 800, 29)` | `K=3` | 11.718 | 0.923 (7.3%) | `K=1 → K=3` / `K=7 → K=3` | 1.511 / 1.451 | **+0.588 / +0.528 ms** |
| BF16 `B=1` (serve) | `(6032, 896, 29)` | `K=7` | 15.841 | 1.160 (6.8%) | `K=3 → K=7` | 1.674 | **+0.514 ms** |
| FP8 `B=1` (serve) | `(1440, 1088, 4)` | `K=0` | 7.676 | 0.390 (4.8%) | — | — | — |
| FP8 `B=1` (serve) | `(2192, 1184, 80)` | `K=1` | 9.933 | 0.779 (7.3%) | `K=3 → K=1` | 1.364 | **+0.585 ms** |
| FP8 `B=1` (serve) | `(3472, 1248, 29)` | `K=3` | 11.796 | 1.016 (7.9%) | `K=1 → K=3` / `K=7 → K=3` | 1.621 / 1.591 | **+0.605 / +0.575 ms** |
| FP8 `B=1` (serve) | `(6032, 1376, 64)` | `K=7` | 15.911 | 1.276 (7.4%) | `K=3 → K=7` / `K=1 → K=7` | 1.816 / 2.068 | **+0.540 / +0.792 ms** |
| BF16 `B=2` (serve) | `(1424, 704, 4)` | `B=1 K=0` | 7.457 | 0.336 (4.3%) | `B=2 → B=1` | 1.116 | **+0.780 ms** |
| BF16 `B=2` (serve) | `(2096, 864, 7)` | `B=2 K=0` | 9.397 | 0.341 (3.5%) | — | — | — |
| BF16 `B=2` (serve) | `(2176, 800, 30)` | `B=1 K=1` | 9.644 | 0.374 (3.7%) | `K=7 → K=1` | 0.983 | **+0.609 ms** |
| BF16 `B=2` (serve) | `(3552, 992, 32)` | `B=2 K=1+1` | 12.503 | 0.524 (4.0%) | — | — | — |
| BF16 `B=2` (serve) | `(6016, 896, 29)` | `B=1 K=7` | 15.564 | 0.745 (4.6%) | `K=1 → K=7` | 1.614 *(mean 9.79)* | **+0.869 ms** *(+first parse)* |
| FP8 `B=2` (serve) | `(2176, 1184, 80)` | `B=1 K=1` | 9.938 | 0.446 (4.3%) | `K=7 → K=1` | 1.112 | **+0.666 ms** |
| FP8 `B=2` (serve) | `(3552, 1440, 32)` | `B=2 K=1+1` | 12.287 | 0.588 (4.6%) | — | — | — |
| FP8 `B=2` (serve) | `(6016, 1376, 64)` | `B=1 K=7` | 15.677 | 0.942 (5.7%) | `K=1 → K=7` | 1.718 | **+0.776 ms** |
| BF16 `--generate` `1,3,7` | `(3472, 800, 29)` | `K=3` | 11.757 | 0.495 (4.0%) | `K=1 → K=3` / `K=7 → K=3` | 1.151 / 1.099 | **+0.656 / +0.604 ms** |
| FP8 `--generate` `1,3,7` | `(3472, 1248, 29)` | `K=3` | 11.802 | 0.525 (4.3%) | `K=1 → K=3` / `K=7 → K=3` | 1.294 / 1.107 | **+0.769 / +0.582 ms** |

Notice two distinct gap components:
- **Width-switch penalty (`arm_monolithic()`):** Consistently **+0.51 to +0.79 ms** on every `K` transition across all runs, plus first-use `.recipe` binary parsing (`get_or_parse_wave_map()`, 16–47 ms one-time spike per recipe).
- **Row-scaling steady-state gap:** Even without switches, speculative gaps grow with verify rows (`K=0` 0.34 ms → `K=1` 0.37–0.69 ms → `K=3` 0.50–0.92 ms → `K=7` 0.75–1.19 ms), because speculative decode runs synchronous host PLE H2D (`copy_h2d_pinned_batch_sync`) and larger recipe submission before each launch, whereas `K = 0` enqueues H2D on the compute stream.

## Untimed device profiler breakdown (`--profile-steps`)

Separate untimed `--generate --profile-steps` runs (`--max-ctx 4096`, fresh recipe compilation per Synapse profiler requirement; never used for throughput claims). Full subsystem columns are in [profile.csv](profile.csv).

| Trace (launches) | Window (ms/launch) | Active % (ms) | Total 0-eng idle (ms) | Intra-step bubbles (ms) | Inter-launch PDMA gap (ms) | On-device `act+bub` (ms) | MME union (ms / %) | TPC union (ms / %) | DMA union (ms / %) | MME‖TPC overlap (ms / %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 decode `K=0`** (`10-25`, 16) | 8.236 | 77.9% (6.418) | 1.818 | **1.526** | 0.291 | **7.944** | 4.388 (53.3%) | 2.202 (26.7%) | 0.070 (0.8%) | 0.241 (2.9%) |
| **FP8 decode `K=0`** (`10-25`, 16) | 8.160 | 74.0% (6.036) | 2.124 | **2.066** | 0.058 | **8.102** | 3.550 (43.5%) | 2.681 (32.9%) | 0.074 (0.9%) | 0.269 (3.3%) |
| **BF16 decode `K=7`** (`5-20`, 16) | 17.076 | 82.7% (14.114) | 2.962 | **2.009** | 0.953 | **16.123** | 10.251 (60.0%) | 4.088 (23.9%) | 0.116 (0.7%) | 0.341 (2.0%) |
| **FP8 decode `K=7`** (`5-20`, 16) | 21.784* | 62.2% (13.553) | 8.231* | **2.698** | 5.533* | **16.251** | 8.827 (40.5%) | 4.808 (22.1%) | 0.151 (0.7%) | 0.233 (1.1%) |
| **BF16 prefill `T=2048`** (`p1-40`, 40) | 5.283 | 94.7% (5.001) | 0.281 | **0.281** | 0.000 | **5.283** | 2.804 (53.1%) | 2.454 (46.5%) | 0.466 (8.8%) | 0.723 (13.7%) |
| **FP8 prefill `T=64`** (`p1-40`, 40) | 1.139 | 90.6% (1.031) | 0.108 | **0.108** | 0.000 | **1.139** | 0.681 (59.8%) | 0.349 (30.6%) | 0.034 (3.0%) | 0.032 (2.8%) |

*\*FP8 `decode K=7` profiler window included one 73.1 ms host profiler-dump pause between two launches (`4.57 ms/launch` averaged over 16 launches; the other 15 PDMA gaps averaged `1.03 ms`). On-device time (`active + intra-step bubbles`) is unaffected at `16.251 ms/launch`.*
*Note on FP8 prefill: fresh-compiling stock `moe_hf8` `T = 2048` under `--profile-steps` exceeded 20 min, so FP8 prefill was profiled with `--prefill tile=64` (Wave MME FP8 `T = 64`, fresh compile + trace completed in 1m31s).*

### Subsystem time breakdown (union ms/launch, decode `K=0` and `K=7`)

| Subsystem | BF16 `K=0` | FP8 `K=0` | Δ (FP8 − BF16) | BF16 `K=7` | FP8 `K=7` | Δ (FP8 − BF16) |
|---|---:|---:|---:|---:|---:|---:|
| Wave MME `w12` + `w3` (MME) | 1.133 | 0.885 | **−0.248** | 6.298 | 5.502 | **−0.796** |
| Wave MME TPC (`plan/gather/sw/comb`) | 0.694 | 0.825 | **+0.131** | 1.428 | 1.848 | **+0.420** |
| Hyper-Connections (`HC`) | 1.349 | 1.399 | +0.050 | 2.214 | 1.998 | −0.216 |
| GDN linear-attention (`30L`) | 1.139 | 0.834 | **−0.305** | 1.949 | 1.655 | **−0.294** |
| QSA sparse-attention (`10L`) | 1.062 | 0.823 | **−0.239** | 1.455 | 1.180 | **−0.275** |
| Shared MLP (`40L`) | 0.333 | 0.265 | −0.068 | 0.452 | 0.560 | +0.108 |
| MoE Router (`40L`) | 0.367 | 0.329 | −0.038 | 0.364 | 0.485 | +0.121 |
| LM Head (`vocab = 248,320`, BF16) | 0.432 | 0.431 | −0.001 | 0.435 | 0.436 | +0.001 |
| DFlash2 5-layer drafter | — | — | — | 0.453 | 0.460 | +0.007 |
| Other (`fusedTPCNode` cast/scale, embed) | 0.075 | 0.270 | **+0.195** | 0.167 | 0.371 | **+0.204** |
| **Intra-step 0-engine ECB bubbles** | **1.526** | **2.066** | **+0.540** | **2.009** | **2.698** | **+0.689** |

Key top-node findings from the profiler summaries:
- **Dense FP8 tax cancels FP8 MME savings:** In `K = 0`, FP8 MME saves 0.838 ms (`qkvz` 0.690 → 0.377 ms, `ba` 0.657 → 0.346 ms, `attn_gemm` 0.353 → 0.202 ms, Wave `w12+w3` 1.133 → 0.885 ms), but trailing per-channel TPC cast/scale kernels (`fusedTPCNode`, `mw_sw` 0.111 → 0.214 ms, `mw_comb` 0.151 → 0.182 ms) add +0.479 ms TPC and +0.540 ms extra TPC↔MME bubbles. The exact same cancellation happens at `K = 7` (−1.424 ms MME vs +0.720 ms TPC + 0.689 ms bubbles).
- **Single largest non-MoE decode bottlenecks at `K = 7`:** `L#_mw_plan` (Wave MME TPC planner, **0.929 ms BF16 / 0.966 ms FP8** across 40 layers), `L#_ahc_inj_gemm` (anomalously jumps from 0.267 ms at `K = 0` to **0.968 ms BF16 / 0.570 ms FP8** at `K = 7`, vs `L#_mhc_inj_gemm` at 0.272 / 0.251 ms), `L#_gdn` (**0.778 / 0.786 ms**), and 40-layer TPC↔MME fence transitions (`125–131 µs` per transition family).
- **Prefill `T = 2048` vs `T = 64`:** In BF16 `T = 2048` prefill (`p1-40`), stock `MOE` (`moe_bf16`, because `WAVE_BF16_MAX_T = 64`) accounts for **1.976 ms/launch (37.4%)** (`MOE` 1.712 ms + `L_moe` 0.206 ms + `L_moe_act` 0.060 ms), followed by GDN (1.096 ms, 20.8%), HC (0.826 ms, 15.6%), and QSA (0.514 ms, 9.7%). In FP8 `T = 64` Wave MME prefill, `Wave MME w12+w3` is 0.587 ms (51.6%) and `Wave MME TPC` is 0.232 ms (20.4%).

## Cold unseen prefill ladder (`4K` to `128K`)

Measured on `B = 1` (`--model-ctx 253952`, greedy `K = 0`, `256` output tokens, unique request nonce, `cache_prompt = false`). Cold unseen prefill times exclude measured on-demand compilation (`compile_s`); raw TTFT and full timing breakdowns are in [prefill.csv](prefill.csv).

| Target ctx | Rendered prompt | BF16 clean TTFT (s) | BF16 prefill tok/s | BF16 compile (s) | BF16 decode tok/s | FP8 clean TTFT (s) | FP8 prefill tok/s | FP8 compile (s) | FP8 decode tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 4,113 | 0.544 | **7,562.3** | 0.23 | 117.38 | 0.635 | 6,472.7 | 0.28 | 109.40 |
| 16,384 | 16,272 | 2.269 | **7,172.4** | 63.54 | 116.53 | 2.324 | 7,003.2 | 1,322.15 | **117.32** |
| 32,768 | 32,465 | 5.173 | **6,276.4** | 63.59 | 116.51 | 5.285 | 6,142.5 | 730.83 | 110.01 |
| 65,536 | 64,954 | 11.207 | 5,796.1 | 35.54 | 109.22 | **11.205** | **5,797.1** | 631.96 | **110.84** |
| 131,072 | 129,837 | 23.993 | 5,411.5 | 12.04 | 101.97 | **23.884** | **5,436.2** | 209.41 | **103.11** |

- At `253,952` configured context (`C = 63`), both precisions sustain **5.4K–5.8K tok/s** at 64K–128K (3.7× faster in BF16 and 5.5× faster in FP8 than the 1M-context `C = 256` run in [qwen4-needle-317](../qwen4-needle-317/README.md)), and FP8 slightly beats BF16 at both 64K and 128K in prefill and decode.
- However, cold FP8 compilation of non-Wave-MME tail tiles (`T = 128..1024`, stock `moe_hf8`) took **2,894 s (~48 min)** across the five lengths versus **175 s** in BF16—reinforcing the value of lifting `WAVE_*_MAX_T` past 64.

## HBM memory plan, host RSS, and token identity

All four server configurations opened the card with `95.06 GiB` free HBM (out of `96 GiB`, `HBM_GLOBAL_MEM_SIZE_MEGAS=16` and 20 MiB SCAL `hbm_binary` override).

| Configuration | Lanes | Max ctx | Weights (GiB) | KV (GiB) | State (GiB) | Activations (GiB) | Workspace (GiB) | Wave ctrl (MiB) | Total plan (GiB) | Free HBM (GiB) | Host RSS / peak (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 `B=1` (df2+ckpt) | 1 | 253,952 | 66.88 | 5.71 | 1.05 | 0.12 | 2.91 | 1.52 | **76.67** | 18.39 | 1.8 / 70.2 |
| BF16 `B=2` (df2+replay) | 2 | 253,952 | 66.88 | 11.42 | 0.53 | 0.12 | 2.91 | 1.52 | **81.86** | 13.20 | 2.59 / 70.22 |
| FP8 `B=1` (df2+ckpt) | 1 | 253,952 | 35.69 | 5.71 | 1.05 | 0.12 | 2.91 | 1.52 | **45.48** | 49.58 | 1.75 / 35.50 |
| FP8 `B=2` (df2+replay) | 2 | 253,952 | 35.69 | 11.42 | 0.53 | 0.12 | 2.91 | 1.52 | **50.67** | 44.39 | 1.75 / 35.50 |

Weight breakdown in HBM: routed experts (`EW12` + `EW3`) drop from **60.00 GiB → 30.00 GiB** (`-30.00 GiB`), dense projections (`W_qkvz`, `W_o`, `W_qg/k/v`, shared MLP) drop from **2.63 GiB → 1.33 GiB** (`-1.30 GiB`, +0.12 GiB scale tables), while `drafter` (1.36 GiB), `embedding` (0.95 GiB), `lm-head` (0.95 GiB), `target-hc` (0.64 GiB), `rope` (0.25 GiB), `target-ple` (0.04 GiB), and `target-qsa` indexer (0.02 GiB) remain BF16 in both precisions.

**Token-identity exactness (greedy DFlash2 vs greedy `K = 0`):**
- Server BF16 `B = 1`: **15/15** prompts exact text match (`0` diffs)
- Server BF16 `B = 2`: **21/21** streams exact text match (15 single + 6 concurrent pair streams, `0` diffs)
- Server FP8 `B = 1`: **15/15** prompts exact text match (`0` diffs)
- `--generate` BF16: **6/6** prompts exact text match (`K = 0` vs fixed `K = 7` vs adaptive `K = 1,3,7`)
- `--generate` FP8: **6/6** prompts exact text match (fixed `K = 7` vs adaptive `K = 1,3,7`)

## Method and reproduce

Tier A live-silicon measurements on one Intel Gaudi 2 HL-225, driver `1.24.2-52a555d`, firmware OS `Zephyr 3.7.1-hl-gaudi2-1.24.0-fw-62.6.2-sec-11`, Gaudium commit `a4e4b431` (binary SHA-256 `050ea4d0678e5fd5d59c91341e15a35646c0dc6245eec8057ffcd23278ab396d`), custom Stage-5 MME Engine ARC firmware `eng_g2cf_mme.bin` (SHA-256 `e02903252606892df3274dcfda6d469e1d94c795468d40134a7d916414ec7df3`, ABI v1, `caps = 0x7f`), and FP8 static activation scale table SHA-256 `f255d25cbbb035d5168ff4bd9399f77f83d41c47a6729a9553d8886a13ae99cc`.

Required environment (single-card configuration):

```sh
export ENABLE_EXPERIMENTAL_FLAGS=true INIT_HCCL_ON_ACQUIRE=false \
  HBM_GLOBAL_MEM_SIZE_MEGAS=16 SCAL_CFG_OVERRIDE_PATH="$SCAL_CFG" \
  GAUDIUM_MTP_GATE=0 LOG_LEVEL_SYN_API=5 LOG_LEVEL_SYN_STREAM=5
```

Timed server runs (`--parallel 1` and `--parallel 2`; add `--precision q4=fp8 --fp8-act "q4=$FP8_SCALE_TABLE" --fp8-cache "q4=$FP8_PACK_CACHE"` for FP8):

```sh
gaudium --no-comm-layer --busy-wait 50000 \
  --mme-firmware "$MME_FW" \
  --flight-recorder "$RUN/fr.bin" --flight-recorder-sleep-us 0 --flight-recorder-mib 512 \
  --serve --host 127.0.0.1 --port 18291 \
  --kernels "$KERNEL_DIR" --cache-dir "$RECIPE_CACHE" \
  --prepare-recipes on-demand --cache-ram 0 --no-vision --verbose \
  --model "q4=$MODEL_DIR" --precision q4=bf16 \
  --draft-model "q4=$DRAFT_DIR" \
  --model-ctx q4=253952 --max-ctx 253952 --parallel 1
```

Fixed `K = 7` vs adaptive `K = 1,3,7` comparison (`--generate`, repeatable across BF16 and FP8; swap `--draft-k 7` for `--draft-k 1,3,7`):

```sh
gaudium --no-comm-layer --busy-wait 50000 \
  --mme-firmware "$MME_FW" \
  --flight-recorder "$RUN/fr_k7.bin" --flight-recorder-sleep-us 0 \
  --generate --model "$MODEL_DIR" --precision bf16 \
  --draft-model "$DRAFT_DIR" --spec dflash2 --draft-k 7 \
  --kernels "$KERNEL_DIR" --cache-dir "$RECIPE_CACHE" \
  --max-ctx 253952 --max-new 512 --chat --no-think --temperature 0 --verbose \
  --prompt-file "$RUN/p0_warm.txt" \
  --also-prompt-file "$RUN/p1_cat1_json.txt" \
  --also-prompt-file "$RUN/p5_cat1_table.txt" \
  --also-prompt-file "$RUN/p2_cat2_rust.txt" \
  --also-prompt-file "$RUN/p3_cat2_pymath.txt" \
  --also-prompt-file "$RUN/p4_cat3_prose.txt"
```

Separate untimed device profiler traces (fresh compile; never mixed with timing runs):

```sh
# Prefill (p1-40) + decode K=0 (10-25); pass --prefill tile=64 for FP8 Wave MME prefill
gaudium --no-comm-layer --busy-wait 50000 --mme-firmware "$MME_FW" \
  --generate --model "$MODEL_DIR" --precision bf16 \
  --kernels "$KERNEL_DIR" --max-ctx 4096 \
  --prompt-ids-file "$RUN/p_prof_2048.ids" --max-new 40 --no-eos --temperature 0 --verbose \
  --profile-steps "p1-40:$RUN/pf.tsv" --profile-steps "10-25:$RUN/dec_k0.tsv"

# Decode fixed K=7 (5-20)
gaudium --no-comm-layer --busy-wait 50000 --mme-firmware "$MME_FW" \
  --generate --model "$MODEL_DIR" --precision bf16 \
  --draft-model "$DRAFT_DIR" --spec dflash2 --draft-k 7 \
  --kernels "$KERNEL_DIR" --max-ctx 4096 \
  --prompt-file "$RUN/p1_cat1_json.txt" --chat --no-think --max-new 256 --no-eos --temperature 0 --verbose \
  --profile-steps "5-20:$RUN/dec_k7.tsv"

python3 tools/flight_recorder.py "$RUN/fr.bin" --profile
```

[Summary scorecard](summary.csv) · [Per-prompt decode](decode.csv) · [Cold prefill ladder](prefill.csv) · [Device profiler traces](profile.csv)
