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
