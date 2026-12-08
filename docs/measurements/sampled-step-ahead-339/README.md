# Sampled Gemma 4 & Inkling 2 enqueue-ahead and device-side EOS early-exit investigation

Closes #339. Follow-up to #289 (Qwen sampled/MoE #333, Gemma 4 greedy #337, Inkling 2 greedy #338).

## 1. Sampled Gemma 4: on-card sampler + enqueue-ahead

Gemma 4 serial sampled decode previously copied the BF16 logits row back to the host on every token
(512 KiB D2H for vocab 262,144) and ran the CPU sampler, costing ~0.81 ms/step on E4B (7.49 vs
6.68 ms/step) and ~0.30 ms/step on 31B (31.30 vs 31.00 ms/step) compared to on-card sampling.

This change adds the on-card Gumbel-max sampler graphs to `engine/gemma4.rs`:

- `g_g4_shead_T1` (`build_head_samp_graph`): prefill readout sampling at `samp_pos0[0]`;
- `g_g4_sstep_C{nch}` (`build_step_samp_graph`): monolithic decode step sampling at `cursor[0]`,
  with parity-0 / parity-1 enqueue-ahead bindings (`ids`/`tokens` swapped, `cursor` -> `cursor_b`)
  so the next sampled step reads its predecessor's sampled token on the card and draws noise at its
  own `cursor_b` sequence index.
- Reuses the sealed `verified/step_ahead.bend` laws (`step_card_feeds`, `step_host_turn`,
  `step_ahead_allowed`, `step_ahead_may_launch`) unchanged, and respects `--k0-hold` (default 64)
  for sampled requests so short answers end without draining a queued step.
- `--sample-check` re-samples every row on the host from the card's soft-capped logits and counts
  mismatches (`sample_check_rows` / `sample_check_mismatches`).

## 2. Sampled Inkling 2: enqueue-ahead + seed-identity A/B

Inkling 2 already had `g_ik_shead_T1` and `g_ik_sstep_T1_C{nch}`. This change adds parity-0 /
parity-1 enqueue-ahead bindings (`step_samp_fb`) for the one-row sampled step, routes sampled
requests through `verified/step_ahead.bend` (`step_card_feeds(true, self.samp_ready)`), and applies
`--k0-hold` (default 64) for sampled requests.

## 3. Card measurements

One Intel Gaudi 2 (HL-225), driver 1.24.2, `--generate` (one process per arm), context 16,384, BF16
weights and KV, sampling `--temperature 0.8 --top-k 40 --top-p 0.95 --seed 2026`. Two timed rounds
per cell for the 255-token decode cases (rounds within a cell agree to 0.03 %).

### Gemma 4 E4B (255 decode tokens, 38-token prompt; bucket-cross: 3,935-token prompt, `--no-eos`)

| Case | Host baseline (`main`) | On-card plain (`--k0-pipeline 0`) | Ahead hold 64 (default) | Ahead hold 0 | Gain (default vs host / card plain) |
|---|---:|---:|---:|---:|---:|
| 255 tok, 38-tok prompt | 133.44 tok/s (7.49 ms/step) | 149.78 tok/s (6.68 ms/step) | **154.32 tok/s (6.48 ms/step)** | 155.88 tok/s (6.41 ms/step) | **+15.6 % / +3.0 %** |
| 255 tok across 4,096-row bucket | — | 149.39 tok/s (6.69 ms/step) | **154.52 tok/s (6.47 ms/step)** | 156.04 tok/s (6.41 ms/step) | **— / +3.4 %** |
| 19-tok short EOS answer | — | 128.5 ms (6.76 ms/step) | **128.4 ms (6.76 ms/step)** | 130.2 ms (6.85 ms/step) | **0.0 ms drain** |
| Vision (63 decode tok, `number.png`) | — | 149.77 tok/s (6.68 ms/step) | — | 155.90 tok/s (6.41 ms/step) | **+4.1 %** |

### Gemma 4 31B (255 decode tokens, 38-token prompt)

| Case | Host baseline (`main`) | On-card plain (`--k0-pipeline 0`) | Ahead hold 64 (default) | Ahead hold 0 | Gain (default vs host / card plain) |
|---|---:|---:|---:|---:|---:|
| 255 tok, 38-tok prompt | 31.95 tok/s (31.30 ms/step) | 32.26 tok/s (31.00 ms/step) | **32.50 tok/s (30.77 ms/step)** | 32.59 tok/s (30.69 ms/step) | **+1.7 % / +0.7 %** |
| 63 tok (inside hold) | — | 1,955.4 ms (31.04 ms/step) | **1,955.2 ms (31.04 ms/step)** | 1,935.6 ms (30.72 ms/step) | **0.0 ms drain** |

### Inkling 2 Mini (255 decode tokens, 54-token chat prompt; bucket-cross: 3,931-token prompt, `--no-eos`)

| Case | On-card plain (`--k0-pipeline 0`) | Ahead hold 64 (default) | Ahead hold 0 | Gain (default / hold 0) |
|---|---:|---:|---:|---:|
| 255 tok, 54-tok prompt | 86.81 tok/s (11.52 ms/step) | **89.04 tok/s (11.23 ms/step)** | 89.82 tok/s (11.13 ms/step) | **+2.6 % / +3.5 %** |
| 255 tok across 4,096-row bucket | 86.32 tok/s (11.59 ms/step) | **88.89 tok/s (11.25 ms/step)** | 89.67 tok/s (11.15 ms/step) | **+3.0 % / +3.9 %** |
| 63 tok (inside hold) | 729.6 ms (11.58 ms/step) | **729.7 ms (11.58 ms/step)** | 705.4 ms (11.20 ms/step) | **0.0 ms drain** |
| 127 tok, seed 42, T=1.0, k=50, p=0.9 | 86.61 tok/s (11.55 ms/step) | — | 89.60 tok/s (11.16 ms/step) | **+3.5 %** |

### Seed identity (AGENTS.md §7)

Exact `--dump-tokens` array equality held across every tested pair (46 runs across 12 groups):

- Gemma 4 E4B: 256 tokens — host baseline (`main`), `--sample-check` (`256 rows sampled again on
  the host, 0 mismatches`), on-card plain, ahead hold=64, and ahead hold=0 all identical; 20-token
  short EOS answer identical; 256-token bucket-crossing (`--no-eos`, two buckets in flight)
  identical; 64-token vision prompt (`number.png`) identical.
- Gemma 4 31B: 256 tokens — host baseline (`main`), on-card plain, ahead hold=64, and ahead hold=0
  all identical; 128-token and 64-token prompts identical.
- Inkling 2 Mini: 256 tokens — plain, ahead hold=64, and ahead hold=0 identical; 256-token
  bucket-crossing (`--no-eos`, two buckets in flight) identical; 128-token and 64-token prompts
  identical; second seed (`--seed 42 --temperature 1.0 --top-k 50 --top-p 0.9`, 128 tokens)
  identical.

Prefill/TTFT is unchanged (Gemma 4 E4B 38-tok prompt: ~12.2 ms on-card vs 12.9 ms host; 3,935-tok
prompt: 293 ms both arms; Inkling 2 Mini 54-tok prompt: 525 ms both arms).

## 4. Device-side EOS early-exit investigation

Investigation requested by `docs/measurements/arc-recorder/README.md` and #339 item 3: can an
already-enqueued step behind an EOS-producing step be cancelled or short-circuited on Gaudi 2 so
it finishes in microseconds instead of running a full step?

**Conclusion: not supported by Gaudi 2 SynapseAI 1.24.2 or the documented compute ARC/QMAN
interfaces. Keep `--k0-hold` (default 64) as the documented mitigation.**

### Evidence (Tier B primary sources + SDK 1.24.2 headers)

1. **No stream cancel or launch abort API.** Both the shipped SDK 1.24.2 headers
   (`synapse_api.h`, `synapse_api_types.h`) and the SCAL runtime source
   (`synapse/src/runtime/scal/common/stream_compute_scal.cpp`, `scal/include/scal.h`,
   `Intel_Gaudi3_Software` `6de1f66a`, tier B) expose no call to cancel, dequeue, or abort an
   accepted launch. `QueueComputeScal::launch` submits commands to the SCAL compute stream and
   `QueueComputeScal::synchronize` waits on the completion group's long-SO target until the recipe
   finishes.
2. **No conditional branch/early-exit opcode in compute ARC ECB streams.**
   - Compute Scheduler ARC (`gaudi2_arc_sched_packets.h`, `sched_compute_arc_cmd_opcode_t`, tier B)
     implements 12–13 linear opcodes (`FENCE_WAIT`, `LBW_WRITE`, `LBW_BURST_WRITE`,
     `DISPATCH_BARRIER`, `FENCE_INC_IMMEDIATE`, `NOP`, `ALLOC_BARRIER_V2`,
     `DISPATCH_COMPUTE_ECB_LIST_V3`, `PDMA_BATCH_TRANSFER`, `UPDATE_RECIPE_BASE_V2`,
     `WAIT_FOR_EXT_SIGNAL`, debug `LBW_READ`/`MEM_FENCE`) — no conditional skip or abort command.
   - Compute Engine ARC (`gaudi2_arc_eng_packets.h`, `eng_arc_cmd_t`, tier B) processes linear ECB
     lists (`LIST_SIZE`, `NOP`, `WD_FENCE_AND_EXE`, `SCHED_DMA`, `STATIC_DESC_V2`, `SFG`,
     `RESET_SOSET`). A 1-bit `conditional_activation` field appears in HCL's newer
     `eng_arc_cmd_wd_fence_and_exec_t` beside `expert_mapping_idx` (6 bits, internal MoE routing),
     is absent from public Gaudi 2 `synapse` compiler headers (`reserved: 19`), and is not exposed
     through any `synGraph` / `synNodeCreate` API.
3. **QMAN `CP_PRED` / `DynamicExecute` is host-patched at launch time, not device-conditional.**
   While Gaudi 2 QMAN hardware provides 32-bit predicate registers (`CP_PRED`, `packet_load_and_exe`
   in `qman_regs.h` / `gaudi2_packets.h`, tier B) and the graph compiler implements
   `DynamicExecute` (`queue_command.cpp`, `FIELD_DYNAMIC_EXECUTE_*`, tier B) to bypass zero-ROI
   activations, shape patching (`smf_utils.cpp:getIntersectionTypeFromProjection`) runs on the
   **host CPU during `synLaunch`** from host-supplied `actualSizes` before commands enter SCAL. It
   cannot observe a token produced on the device by a still-running predecessor launch.
   `DEVICE_SHAPE_TENSOR` is rejected by `synNodeCreate` for standard ops (`synNodeCreate -> 1`,
   `g2-opt-manual` §9.4, tier D).
4. **TPC-only early return cannot skip MME work.** Even if custom TPC kernels returned immediately
   when `prev_tok == eos`, single-row decode latency (6.4–30.8 ms) is dominated by fixed-function
   MME GEMMs streaming weights from HBM; MME executes every descriptor in the compiled ECB list
   unconditionally.
5. **Custom compute-ARC firmware is out of scope.** Replacing Intel's closed-source compute
   scheduler/engine ARC binaries (`scheduler.bin`/`engine.bin`, loaded unconditionally on every
   `scal_init`) to sniff HBM token slots and synthesize all MME/TPC/EDMA SOB sync signals carries
   severe device-hang / MMU-fault risk across SDK versions and has no public firmware source.

### Practical mitigation (verified and measured)

- **Host-side deferral loses overall** (`docs/measurements/eos-queue/README.md`): deferring every
  step eliminates the 18.7 ms post-EOS drain but adds 97.0 ms across a 384-token answer.
- **`--k0-hold` (default 64, enforced by `step_ahead_hold_single` in `verified/step_ahead.bend`)**
  keeps short answers (≤ 64 tokens) single-flight with **0.0 ms extra drain** (confirmed above on
  Gemma 4 E4B 19-token EOS, Gemma 4 31B 63-token, Inkling 2 Mini 63-token, and previously on Qwen
  #333), while giving full enqueue-ahead overlap on longer generations (+2.6 % to +3.4 % over
  on-card plain, +15.6 % over host-sampled Gemma 4 E4B).

## Reproduce

```sh
# Gemma 4 E4B / 31B sampled
gaudium --generate --model <models>/gemma-4-E4B-it \
  --kernels <kernels> --cache-dir <recipe-cache> --max-ctx 16384 \
  --temperature 0.8 --top-k 40 --top-p 0.95 --seed 2026 \
  --k0-pipeline <0|1> --k0-hold <64|0> \
  --prompt-file gemma_prompt.txt --max-new 256 --dump-tokens

# Inkling 2 Mini sampled
gaudium --generate --chat --model <models>/Inkling-2-Mini \
  --kernels <kernels> --cache-dir <recipe-cache> --max-ctx 16384 \
  --temperature 0.8 --top-k 40 --top-p 0.95 --seed 2026 \
  --k0-pipeline <0|1> --k0-hold <64|0> \
  --prompt-file prompt.txt --max-new 256 --dump-tokens
```
