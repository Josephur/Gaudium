# AGENTS.md — Gaudium (Intel Gaudi 2 High-Velocity Performance Sprint)

Gaudium is a from-scratch inference engine for the **Intel Gaudi 2 (HL-225 HPU)**, written in Rust with clean-room TPC-C kernels and custom unsigned Stage-5 ARC firmware (developed in sibling project **G2CFirm**).

> **ACTIVE SPRINT MODE — RustyBends Temporarily Paused:**
> Formal Bend 2 / Lean 4 verification (`rusty-bends-build`) is **temporarily turned OFF by default** (`default = []` in `gaudium/Cargo.toml`) to maximize iteration speed during the Gaudi 2 performance breakthrough sprint. A dedicated verification overhaul pass will re-verify and add laws later. Do **not** write `.bend` code, Lean proofs, or lock updates unless explicitly asked — write clean, fast Rust directly (see [Section 3](#3-architecture--rustybends-pause-protocol)).

If a gitignored `AGENTS.local.md` exists in the repository root, read it too: it holds the site's dev/HPU host topology, local model paths, sibling `G2CFirm` paths, the active performance battle plan, and lab operating rules. Never copy site-local hostnames, paths, or private operational details into tracked files.

---

## 1. First Principle: Built for Gaudi 2 Silicon, Not Ported from a GPU Engine

- **Design from the real hardware.** Start every design from Gaudi 2's actual physical resources: `2.45 TB/s` HBM2e bandwidth, `48 MiB` on-chip SRAM, `4` MME matrix engines (`2` master/slave pairs), `24` TPC VLIW/SIMD cores (`80 KiB` Large VLM when zero SFU LUTs are emitted, `64 KiB` I-cache), `8` eDMA engines, `6` QMAN Scheduler ARCs, `63` unsigned Engine ARCs, and `21 × 100 Gbps` internal RoCEv2 NICs. Base decisions on hardware measurements and documented evidence (cite source and tier, or report what you measured).
- **Reference stacks are a yardstick, never a blueprint.** Never copy code, kernels, firmware, scheduling, or graph structure from other inference engines or SDK samples, and respect all third-party licenses. When another engine is faster, measure *why* Gaudium is slower and design past it cleanly in Gaudium's own idiom.
- **No third-party comparator names in public text:** not in source code, comments, or public docs, outside explicitly published benchmark tables.
- **Originality earns its place by measured card results.** Keep a mechanism only when it proves a real win on Gaudi 2 (speed, fidelity, concurrency, or memory). If a clever idea loses on silicon, drop it and document why.
- **One card first, without closing the door on multi-card.** Single-card performance and concurrency (`B=1..16`) are the primary targets, while keeping device state cleanly encapsulated for multi-card scale-up.

---

## 1a. Performance Breakthrough Mandate (Anti-Penny-Pinching Rule)

Every agent working on Gaudium performance MUST follow this discipline:

1. **Amdahl first — stop pinching pennies.** Before proposing or starting any optimization, cite or capture the actual millisecond breakdown of the target step (`ms/step`, MME/TPC active union, 0-engine bubble time, host launch gap, active HBM bytes, and achieved `GB/s` vs `2,450 GB/s`). **Do NOT spend a PR chasing a `< 5%` end-to-end tweak** (micro host-gap shaves, minor thread shuffles, trivial flag plumbing) unless the user specifically asks for that targeted fix or it unblocks a larger architectural leap.
2. **No sacred cows.** Nothing in the current runtime is off-limits if silicon measurements show it is holding back throughput or HBM utilization:
   - **SynapseAI (`libSynapse.so`) is NOT sacred.** If `synGraphCompile`, `synLaunch`, intra-step ECB/SOB bubbles, disabled SRAM slicing, or static recipe explosion are the bottleneck, bypass them with a clean-room Direct-SCAL / QMAN ECB emitter.
   - **Stock `engines_fw/*.bin` ARC firmware is NOT sacred.** All Stage-5 Scheduler, MME, TPC, eDMA, Rotator, and NIC Engine ARC images are unsigned on production silicon; extend or replace them cleanly via sibling **G2CFirm** (`--mme-firmware`, `--nic-firmware`, and future Scheduler/TPC/eDMA firmware hooks).
   - **Legacy caps are NOT sacred.** `BLOCK=8`, `WAVE_*_MAX_T=64`, BF16-only `lm_head`, BF16-only Qwen4 KV, greedy-only Qwen4 speculation, and `--parallel 2` are historical constraints, not hardware laws.
3. **Attack the biggest millisecond buckets first:**
   - Routed MoE traffic & deduplicated multi-row Wave MME (`FP8` and sub-8-bit `W4A8`/`AutoRound` unpacked into 48 MiB SRAM);
   - Wide speculative decoding & trees (`K=8 / 12 / 16`, prompt-lookup tails, adaptive hysteresis without stream-drain stalls);
   - High-concurrency serving (`B=8..16` with compressed KV + on-card sampling + on-card penalties);
   - Wide prefill (`T=512..2048` Wave MME + multi-layer fusion + tiled SRAM FlashAttention);
   - Eliminating the Synapse launch/bubble/SRAM wall (`Direct-SCAL` + custom ARC firmware + 48 MiB SRAM hot-weight & activation residency).
4. **Always report the full hardware scorecard:** `tok/s` (decode AND wall-clock E2E), `ms/cycle` (or `ms/step`), `AL` (mean accepted tokens/step), achieved end-to-end HBM `GB/s` (`%` of `2,450 GB/s`), prefill `TTFT` / `tok/s`, and memory footprint.

---

## 2. Gaudi 2 Hardware Research Mandate

**Whenever you need information about Gaudi 2 hardware, use the Gaudi Grimoire MCP AND a web search together, and synthesize both before concluding.**

Never rely on memory or GPU analogies for MME geometry, descriptor registers, TPC VLIW/SIMD instructions, FP8/BF16 numerics, HBM/SRAM/VLM limits, DMA engines, QMAN/Sync Manager packets, or ARC engine internals. Cite sources and evidence tiers (`A` card measurement, `B` vendor source/headers/docs, `C` binary analysis, `D` inferred) and measure on silicon before claiming wins.

---

## 3. Architecture & RustyBends Pause Protocol

### Current Runtime Layout

| Part | Where | What |
|---|---|---|
| Frozen core snapshot | `gaudium/src/verified_snapshot.rs` | Pure-Rust snapshot of all previously verified `verified::*` types and functions, copied into `OUT_DIR/verified.rs` when feature `rusty-bends` is off (current default). Zero Bend/Lean/lock build overhead. |
| Preserved Bend core | `gaudium/verified/*.bend`, `gaudium/rusty-bends.lock`, `rusty-bends-build/` | Kept intact for the future verification overhaul. Re-check anytime via `cargo check --features rusty-bends`. |
| Rust engine & runtime | `gaudium/src/` | Hardware FFI (SynapseAI / SCAL / direct QMAN), tensor & SRAM planning, Safetensors/GGUF loading, model runners, custom ARC firmware clients, sampling, HTTP/SSE server, CLI. |
| Device kernels | `kernels/` | Clean-room Gaudi 2 TPC-C VLIW kernels (`tpc-clang`, zero SFU LUTs where VLM matters, `.text < 64 KiB`) and optional Synapse GC glue plugins. |
| Custom ARC firmware | Sibling `G2CFirm` repo | Clean-room unsigned Stage-5 ARC firmware (`eng_g2cf_mme.bin`, future TPC/eDMA/Scheduler/NIC ARC images) and shared ABI crate (`g2cf-proto`). |
| Web UI | `ui/` | Self-contained browser UI served by `gaudium --serve`. |

### Rules While RustyBends Is Paused

1. **Write all new logic in plain Rust (`gaudium/src/`).** Do NOT add or edit `.bend` files, do NOT run Lean `--verdict` or mutation tests, and do NOT modify `gaudium/rusty-bends.lock` or `rusty-bends-build/` during this sprint.
2. **Relaxing old verified caps is allowed and encouraged when unblocking performance.** If a function in `gaudium/src/verified_snapshot.rs` (such as `q4_spec_width_ok` or Wave MME bounds) blocks a needed breakthrough, either edit it directly in `gaudium/src/verified_snapshot.rs` or replace the call site with a clean Rust helper.
3. **Leave breadcrumbs for the future verification overhaul.** On every edited snapshot function or newly added safety-critical decision (HBM/SRAM accounting, bounds/alignment, slot/cache conservation, hardware address validation), add a short comment:
   ```rust
   // TODO(rusty-bends-overhaul): <one-line invariant to prove when re-enabling Bend>
   ```
   and cover the invariant with fast Rust unit tests (`cargo test`).
4. **Never break the opt-in toggle.** Keep `cargo check --locked` and `cargo test --locked` green in default (snapshot) mode, and avoid deleting `gaudium/verified/` or `rusty-bends-build/` so `cargo check --features rusty-bends` remains intact for the overhaul pass.

---

## 3b. Features Work Across All Models

- **Build features for every model, present and future, whenever they can be.** Precision modes, speculation, sampling, KV formats, serving, telemetry and insight tools (context radar, observatory, mind reader) belong in shared code. A model describes itself once through a shared interface (hidden size, layer kinds, KV geometry, step buffers), and the shared code does the rest. Adding a model should not mean wiring each existing feature again.
- **Model-only code needs an architectural reason.** Write a path for one model only when its architecture truly requires it (a new attention, recurrence, routing or tensor layout). Keep that path small, put it behind the shared interface so existing features still work, and state the reason in the PR. "It was quicker" is not a reason.
- **Reuse before writing.** Search for an existing implementation in another family first. If one exists, extract it into shared code and move both families onto it. Do not copy it.
- **Automate per-model data.** Scales, probes and calibration tables that must differ per model are produced by one generic procedure and cached against the checkpoint and precision. They must not need hand-made files or model-specific scripts.
- **Compute limits; do not list models.** Decide support from the model's description and the measured hardware limit, not from a list of model names or a fixed set of shapes. Refuse an unsupported combination with a clear message and never silently drop a flag.
- **Prove on one model, then finish the job.** A risky hardware mechanism may be proven on one target model first, so a failed idea costs little. Design its interface for all models from the start. Once it wins on silicon, moving it to shared code and the other active Direct-SCAL families is part of the work: do it in the same PR or in a named follow-up PR.

---

## 3c. Model completion and reuse checks

A request to add a model includes the applicable existing features unless the maintainer explicitly limits scope. A first successful generation is a milestone. Keep working through the matrix below. Mark missing implementations **incomplete**, including combinations that return a clear error. A refusal test proves error handling only.

1. **Map reuse before editing.** Find the nearest existing architecture and trace its loader, precision resolver, graph or Direct worker, scheduler, sampling, and telemetry. Extend those shared components. Do not fork a worker, protocol, lane loop, packer, or calibration script for a new model. Keep unique tensor layouts, attention, recurrence, routing and measured fast paths behind small adapters. Document the architectural requirement or matched silicon result for each specialization.
2. **Resolve one plan per served alias.** Derive capabilities from the checkpoint, backend, lane count, context, drafter and requested formats. Use the same decision for admission, memory planning, child startup, execution and advertised capabilities. Validate before device acquisition. Never silently downgrade precision, change backends, lose a request field, or advertise an unsupported feature. Check worker round trips with nondefault values and two aliases of one checkpoint.
3. **Prove precision support.** Exercise BF16 and FP8 conversion on one and multiple lanes on each applicable backend. Cover native FP8 input where available, dense/expert hybrid for MoE, supported low-bit weights, KV, recurrent state, readout and drafter formats separately. Generate and reload scales using the shared checkpoint-aware procedure. Confirm actual loaded formats and memory accounting. A BF16 source checkpoint does not imply a BF16 execution request.
4. **Verify feature parity.** Cover CLI and HTTP, K=0 and compatible drafters, greedy and seeded sampling, bias, penalties, constrained output, logprobs, streaming, cancellation and recovery, prefix reuse, applicable media, telemetry and insight tools. Check effects on tokens and returned data. Include single-lane long-context routes that reuse batch workers.
5. **Make gaps visible.** Include a per-backend matrix with implemented, host-tested, card-qualified, missing and inapplicable cells in the PR. Give evidence for every inapplicable cell. Follow sections 1a and 5 for matched pre/post measurements, fidelity and context qualification. Do not claim parity from compilation, mock output, or skipped tests. Report partial work and blockers explicitly.
6. **Review duplication and performance.** Compare the changed paths against existing families, including renamed copies. Run the reuse regression test with the host suite. Preserve graph ordering, validated kernel contracts, launch ownership and teardown. Check the ordinary path for extra copies, allocations, dispatch and device transfers. Require matched measurements before accepting a performance tradeoff or claiming a speedup.

---

## 4. Build & Test Commands (Fast Sprint Loop)

- **Toolchain:** Rust stable (`~/.cargo/bin` first on `PATH`); `tpc-clang` and Intel Gaudi SDK headers on the card host/container for kernel builds.
- **Fast host check & test (default, RustyBends OFF):**
  ```bash
  cd gaudium
  cargo check --locked
  cargo test --locked
  cd ../ui && node --test test/
  ```
- **Re-checking the preserved Bend core (only when explicitly needed):**
  ```bash
  cd gaudium && BEND_VERDICT=require cargo check --locked --features rusty-bends
  ```
- Keep `cargo check --locked`, `cargo test --locked`, `tools/hygiene.sh`, and `ui` tests green before opening a PR.

---

## 5. Exactness, Fidelity & Measurement Discipline

1. **Lossless speculative identity:** For any given weight/KV precision, a default speculative decoding mode (`DFlash2`, `DSpine`, `MTP`, prompt lookup) MUST remain **token-identical** to non-speculative `K=0` running at that **same** weight/KV precision (same seed for sampled requests).
2. **Precision & numeric breakthroughs are NOT blocked on BF16 bit-identity.** New arithmetic / quantization / direct-execution paths (Hybrid BF16-dense + FP8-MoE, FP8 `lm_head`, hardware scalar `MME_REG_FP8_BIAS`, W4/AutoRound experts, FP8/`k8v4`/INT4 KV, Direct-SCAL MME accumulation order) naturally differ in rounding from BF16 Synapse recipes. Validate them with **honest end-to-end fidelity checks**, not BF16 bit-identity:
   - Perplexity ratio & KL / ΔNLL (`tools/quality/quality.py`);
   - Coding, math, JSON schema, and tool-call accuracy;
   - Multi-depth Needle-in-a-Haystack retrieval (4K through max context);
   - Vision regression checks (`--vision-suite`) when vision is enabled;
   - Zero NaNs, zero ECC errors, zero MMU/RAZWI faults.
3. **Measure before claiming:** Always report exact model, precision (dense weights, MoE weights, `lm_head`, KV, recurrent state, drafter), concurrency (`B`), context length, prefill (`TTFT` / `tok/s`), decode (`tok/s` decode + wall E2E, `ms/cycle`, `AL`), achieved HBM `GB/s`, and full error output on failures.
4. **Test the full context range.** Screen performance changes at shorter lengths first. End a clearly losing experiment early, drain the card and record the partial result. For qualification of a winning candidate, run separate fresh requests at 8,192, 32,768, 131,072 and 262,144 tokens (8K, 32K, 128K and 256K). Where the model limit or reply reserve prevents a target length, test the closest supported length and report the actual input count, output reserve and limiting factor. Check retrieval near the start, middle and end. Match inputs and settings across comparisons. Keep cached replays and progress samples separate from uncached prefill measurements.

---

## 6. Gaudi 2 Hardware Runtime & Memory Safety Discipline

- **One card, one process.** Only one process may own `/dev/accel/accel0` at a time; a second opener crashes both. Wait until the previous process has fully released the device and driver teardown is complete before opening a new context.
- **Report from the process that opens the card.** After the grant is verified, start `LiveReporter::for_active_device` in the opener before SCAL initialization. Keep it alive through teardown. Report real upload, prefill and decode progress, including from child workers and experimental harnesses. For a new launch path, check that the dashboard sees a fresh `source=engine` record for the opener's PID during load and generation. Investigate `LIVE_MISSING` before repeating the run.
- **Never exit with launches queued.** That can fault the device MMU against torn-down host DMA mappings and reset the card. Always drain compute, H2D, and D2H streams (and stop/reset custom ARC queues cleanly) before teardown or fatal exit.
- **Fail-closed firmware authentication.** Before emitting any custom ARC opcode or writing custom DCCM control blocks, verify the loaded ARC image magic, ABI version, capability bits, and/or code-cave readback so custom commands can never be sent to stock firmware.
- **Checked memory & address bounds.** Validate all HBM/SRAM/VLM buffers, 256 MiB `ARC_REGION6_HBM2` windows, persistent section exclusivity, and alignment up front before launching on silicon. Never allocate untracked HBM mid-decode.
- **Destroy Synapse graphs immediately after compiling** (while Synapse paths remain): call `synGraphDestroy` as soon as the recipe is compiled and tensor IDs are extracted so compiler IR does not leak tens of GB of host RAM.
- **Recipe cache & placement discipline** (while Synapse paths remain): fingerprint everything affecting compilation, strip build-dir paths from kernel ELF hashes, and suspect stale cached recipes first on unexplained numeric/perf anomalies.
- **Host RAM & CPU-tool hygiene:** Budget pinned host memory (`synHostMap` / hugepages) and mmap'd weights against host/cgroup limits. For CPU-only Python/HF scripts on Gaudi hosts, set `TORCH_DEVICE_BACKEND_AUTOLOAD=0` and `HABANA_VISIBLE_DEVICES=`. Keep C/C++ FFI symbols namespaced against `libSynapse` / `libscal`.

---

## 7. Public-Repo Hygiene (Enforced From Day 1)

- **Zero site-specific data in tracked files.** No private LAN hostnames, private IPv4 addresses, local mount paths, container IDs, usernames, SSH/sudo posture, or local ops scripts in tracked source, comments, tests, or docs. Site configuration belongs in gitignored `AGENTS.local.md`, `.agents/`, and `config.env`.
- **Never commit with a machine-made identity.** Set `git config user.name` and `git config user.email` to the committer's real identity (from `AGENTS.local.md` on maintainer hosts) before the first commit in any clone/worktree. Verify with `git log -1 --format='%an <%ae> | %cn <%ce>'`.
- **Zero secrets & zero large binaries.** Never commit API keys, tokens, private keys, `target/`, `build/`, `*.o`, `*.so`, `*.elf`, `*.recipe`, `*.safetensors`, `*.gguf`, `*.bin`, logs, or files over `2048 KiB`.
- **Run `tools/hygiene.sh`** on staged/modified files before pushing.
- **Keep flags & env vars documented:** `gaudium/tests/reference_docs.rs` verifies that every CLI flag and `GAUDIUM_*`/`GAUDI_*` env var in `src/` / `build.rs` / `kernels/` is in `gaudium --help` and `docs/reference.md`. Refresh with `GAUDIUM_UPDATE_REFERENCE=1 cargo test --test reference_docs`.
- **Third-party code and licenses:** Any vendored permissive dependency lives under `third_party/` with its license and a `THIRD_PARTY_NOTICES.md` entry. Never incorporate copyleft/AGPL code.

---

## 8. Leave the Card Serving When Testing Is Done

When card testing is complete, leave the live server running in the active configuration documented in `AGENTS.local.md` (currently `Qwen4-35B-A3B` with Wave MME + DFlash2, plus secondary models, MCP proxy, and A2UI), confirm it answers a live request, and report any intentional config delta in your hand-off.

---

## 9. Pull Request & Branch Workflow

`main` moves only through pull requests.

- **One breakthrough slice, one branch, one PR.** Work in a git worktree under `.worktrees/` (`git worktree add .worktrees/<name> -b <type>/<name> origin/main`). Never edit or commit directly on `main` unless the maintainer explicitly asks for a local working-tree edit.
- **Green before review:** `cargo check --locked`, `cargo test --locked`, `tools/hygiene.sh`, and `ui` tests (`node --test test/`) pass.
- **PR hand-off summary:**
  - Exact silicon benchmark scorecard (before vs after: `tok/s` decode + wall, `ms/cycle`, `AL`, HBM `GB/s`, fidelity/exactness check, HBM plan);
  - Which model families / backends are covered, what cleanly refuses, and the architectural reason for any model-only code (Section 3b);
  - Any `TODO(rusty-bends-overhaul)` invariants added or modified in `verified_snapshot.rs` or `src/`;
  - Any sibling `G2CFirm` firmware image / ABI version required.
- **Squash merge and clean up** after maintainer approval, using an explicit subject/body (no machine-generated trailers), then remove the worktree and delete the branch.
