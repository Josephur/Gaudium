# Gaudium contributor instructions

Gaudium is a clean-room inference engine for Intel Gaudi 2 (HL-225). The release is built with **OpenRattle**. Write host code for it, prove what must not go wrong, and use **assembly where measurements show it is faster** (§3). G2CFirm remains an independent project and owns custom Stage-5 ARC firmware and its shared ABI.

**Before editing**, read the gitignored `AGENTS.local.md` if present. Check the main checkout if your worktree lacks it. Use it for site operations, current serving configuration, model paths and sprint priorities. Keep site details out of tracked files.

**Work on a branch.** Use `git worktree add .worktrees/<name> -b <type>/<name> origin/main` for each independent change. Only edit the main checkout directly when the maintainer explicitly asks for a local edit. All changes to `main` go through PRs.

**Track all work in GitHub issues and PRs, nowhere else.** This covers faults, features, ideas, performance gains and parked research. Private notes, long-lived branches and combined integration branches are not trackers.

- Search the open issues first. Open one for every fault in the same turn you find it, and one for every feature or idea worth keeping. Give the measured numbers with model, format, cards and context, the expected gain, and the commit if code exists.
- One issue, one branch, one PR. The PR names its issue (`Fixes #N`). Open it as a draft early and merge a measured gain as soon as it passes §4 and §5.
- Close a losing experiment with its result in the issue or PR, so nobody repeats it.
- Do not leave a gain only on a branch, in a report or behind a switch that is off. Merge it or open an issue that names it.

- To find code, start with the [project layout](#project-layout).
- For model or feature work, follow §3b–3c. A working demo does not complete model support.
- For performance work, start with §1a. For hardware questions, follow §2.
- Before opening a card, follow §6 and the local queue rules. After testing, follow §8.
- Verify critical invariants with OpenRattle (§3). Only RustyBends verification is paused. Run the host checks in §4.

## Project layout

To find a part, search the [code map](docs/code-map.md): it has one line for every source file, and a list of where to start for frequent work. For example `grep -i 'prompt lookup' docs/code-map.md`. The line is the first sentence of the `//!` text each file opens with, so keep that true when you change a file. After you add, move or remove a file, run `tools/code-map` and commit the result. When a folder named below changes, update this section in the same PR. `tools/hygiene.sh` checks all of it.

**Direct is the only engine.** It builds its own command lists and launches them through the G2CFirm SDK. The older engine that used the vendor's graph compiler is gone. `gaudium_base::graph` remains as the neutral description that Direct code lowers into programs. Remaining uses of "Wave" or "recipe" are leftovers or helpers, not a second path to extend.

| Work on | Where |
|---|---|
| Command line, help, options | `gaudium/src/cli/`, entry point `gaudium/src/main.rs` |
| HTTP server, model loading and switching, tools, chat formats | `gaudium/src/server/` (`routes.rs`, `admission.rs`, `lifecycle.rs`, `ctx_budget.rs` for the context split, `lanes.rs`), chat text in `gaudium/src/model_text/` |
| Reading a checkpoint's configuration | `gaudium/src/model_spec/`, GGUF in `gaudium/src/gguf/`, edited weights in `gaudium/src/weight_patch/` |
| Parts all models share: loading, prompts, lanes, scheduling, sampling, workers | `gaudium/src/engine/direct_*`, `gaudium/src/engine/shared/` and the single files `gaudium/src/engine/*.rs` |
| Drafting | `gaudium/src/engine/shared/drafts/`, `gaudium/src/engine/shared/spec/`, `gaudium/src/engine/spec*`, `gaudium/src/engine/draft_*` |
| Which formats and options each family supports | `gaudium/src/engine/load_formats.rs`, `gaudium/src/engine/option_support.rs` |
| Several cards | `gaudium/src/engine/multi_card/` |
| One model family | `gaudium/src/engine/{gemma4,inkling2,muse_glimmer,qwen3,qwen4}/direct/`, the family's other files `gaudium/src/engine/{gemma4,inkling2,muse_glimmer,qwen3,qwen4}*`, `gaudium/src/engine/qwen_image/` |
| NemoChonk (Nano, Flash) | `gaudium/src/engine/nemochonk/`: `runtime/` scheduler and drafter, `cards/` placement and prefill and decode programs, `experts/` routed experts, `recurrent/`, `sparse/` attention and index |
| Weight formats | `gaudium/src/engine/fp8_*`, `gaudium/src/engine/w4/`, `gaudium/src/engine/lbf16/` |
| Radar, mind reader, observatory, steering | `gaudium/src/engine/insight/`, `gaudium/src/observatory/`, `gaudium/src/steer/`, tools in `tools/nic_insight/` and `tools/steer/` |
| Learned drafts, prompt cache, prompts on disk | `gaudium/src/dfusion/`, `gaudium/src/cache_ram/`, `gaudium/src/prompt_store/`, drafter training in `tools/draft_distill/` |
| Images and video for models | `gaudium/src/vision/`, `gaudium/src/engine/direct_vit/` |
| Other single parts of the engine crate | `gaudium/build.rs`, `gaudium/src/*.rs`, `gaudium/src/{core,nic,sampler,tokenizer}/` |
| Programs that run on the card | `kernels/tpc/` (C and assembly), pins in `kernels/tpc/direct_sources.txt`, simulator in `kernels/sim/` |
| Our firmware for the NIC cores | `firmware/nic-core/` |
| Browser code | `ui/`, scripts in `ui/js/`, tests in `ui/test/` |
| Terminal client | `cli/` |
| Tuning, quality and measurement tools | `tools/rapid` with `tools/rapid_lib/` and `gaudium/src/engine/rapid*`, `tools/quality/`, `tools/bench/`, `tools/gate/`, `tools/api_check/`, single scripts `tools/*.py` and `tools/pdf/` |
| Host programs beside the engine | `gaudium/src/bin/` (the Rapid runners), `gaudium/examples/`, `gaudium/checkpoint/` |
| Tests of the whole engine | `gaudium/tests/` |
| OpenRattle parts, builds and proofs | `gaudium/rattle/`, `tools/rattle/`, `tools/check-native`, [guide](docs/rattle.md) |
| Repository checks | `tools/hygiene.sh`, `tools/code-map`, `tools/githooks/`, `tools/tests/`, `.github/workflows/` |
| Releases and packages | `packaging/`, [guide](docs/releasing.md) |
| Guides and recorded measurements | `docs/`, `docs/measurements/` |

The crates below the engine, lowest first. A crate uses only those above it in this table.

| Crate | Holds |
|---|---|
| `gaudium/both/` | Processes, signals, panics, and the choice between Rust and OpenRattle parts |
| `gaudium/snapshot/` | Decision functions copied from the paused Bend proofs |
| `gaudium/files/` | JSON, base64, safetensors headers |
| `gaudium/text/` | Tokenizers and grammars |
| `gaudium/base/` | States and memory plans, host memory, neutral graph, TLS |
| `gaudium/pictures/`, `gaudium/video/` | Media readers and the video decoder |
| `gaudium/card/` | Device access, firmware start, transfers, live telemetry |

`gaudium/rattle/` stands beside them: `rt/src/` holds the OpenRattle modules, `rt/proofs/` their proofs, `src/` the safe Rust border and `planner/` the native schedule planner. Import rules between families and crates are in [module ownership](docs/module-ownership.md). `gaudium/verified/` and `rusty-bends-build/` belong to the paused RustyBends work (§3).

## 1. Design for Gaudi 2

Design from measured hardware behavior. Prioritize one card at B=1–16 and encapsulate device state for multi-card use. Account for HBM2e bandwidth (2,450 GB/s), 48 MiB SRAM, four MME engines in two pairs, 24 TPC cores, eight eDMA engines, six scheduler ARCs, 63 unsigned engine ARCs and 21 internal 100 Gbps RoCEv2 links. For TPC kernels, keep text below 64 KiB and check SFU LUT use when relying on 80 KiB Large VLM.

Use other stacks only for measurement. Never copy code, kernels, scheduling, firmware or graph structure from other engines or SDK samples. Keep third-party comparator names out of tracked source, comments and public docs except published benchmark tables.

## 1a. Performance work

**Profile the exact target before assigning or implementing an optimization or starting a rapid sweep.** The orchestrator and implementer must both check the baseline. If it is missing, stale or too incomplete to rank costs, assign profiling and instrumentation first. Record the following in the task handoff and PR.

1. Cite a reproducible full-model card run. Identify the checkpoint and size, build, backend, card count and layout, actual precision and execution paths, lanes, prompt length, cache state and drafting settings. A sibling model, a different card layout, a microbenchmark or an estimate can suggest a hypothesis but cannot supply the baseline. Refresh it when the workload or path changes.
2. Separate uncached prefill, ordinary decode, drafting and verification as applicable. Reconcile wall time with ms/step or cycle, MME/TPC active union, zero-engine time, host launch gaps, transfers, active HBM bytes and achieved GB/s. Account for overlap. Record missing counters, estimates and unexplained time explicitly. Report tokens per cycle and end-to-end rates under §5.
3. Rank costs by time on the critical path. Name the bottleneck, recoverable milliseconds, expected end-to-end effect and a test that would disprove the idea. Start with the largest measured opportunity. Compare incremental changes with designs that eliminate work, traffic or synchronization. Check which code actually ran. Repeat promising results in reversed order against an unchanged control and validate held-out whole-model outputs under §5 before promotion.

Before optimizing one model, list the speed techniques the other families already use (attention, prefill overlap, chaining, drafting, caching) and mark which this model lacks. Reuse and share those first (§3b), add new techniques only for gaps no family covers, and put the list in the PR. Avoid a PR targeting less than 5% end-to-end improvement unless explicitly requested or needed for a larger change.

Investigate routed MoE traffic, wide speculation, concurrent serving, prefill and launch or SRAM bottlenecks where the data warrants it. Stock firmware and historical shape or precision caps can be replaced when justified. Preserve authentication and bounds checks. Keep optimizations only after a measured speed, fidelity, concurrency or memory win. Remove losing experiments and record the result in the issue or PR. Use §5 for the scorecard.

### Rapid for prefill and decode

1. After profiling, use [Rapid](docs/rapid.md) first for compatible Direct work. For Muse, Gemma, Inkling or Qwen, [select the checkpoint](docs/rapid.md#pick-the-model-first) and use `tools/rapid plan both --model gemma4 --count 2` with your model, then replace `plan` with `run` and add `--prepare-only`. These experimental paths support one card, BF16, priority and captured orders. Check final logits and elapsed time. Qualify generation separately. For NemoChonk, start with `tools/rapid plan prefill --model flash --count 6`. Flash defaults to four cards, Nano to one. Check the engine, precision, placement, rows and prefix. Keep `--reserve-mib auto` when HBM allows.
2. Prepare ideas together. Use `init` for editable JSON, `order` for a custom scheduler and, on NemoChonk only, `kernel` for edited TPC source or `changes --active` with a control capture for a kernel commit. Review code and pins. Check the actual workload off card with `tools/rapid run both --model flash --prepare-only`.
3. Follow local queue rules. Only an authorized owner runs `tools/rapid run both --model flash` for 20 prefill and 20 decode candidates on one load. Add `--wait 120` for more batches and use `next ID decode --count 6`, `status ID --until-ready` and `finish ID`. A further `run` with the same settings joins your queued or running session and needs no second load. If the terminal of `run` is lost, use `attach ID`, or `collect ID` once the card job has ended. Others send manifests to the owner. Never borrow an identity.
4. Check `report ID` and the release evidence. Link the full local review, including rejected trials. Count distinct exact programs. Check that the report names the control as the served program. Otherwise set `--baseline`, or treat the saving as one against the engine default only. A `PARTIAL SESSION` and a `compute lead` are reasons to repeat, never results. Recheck contenders in reverse order on held-out input, then qualify end to end under §5. A stage result alone cannot establish a serving gain.
5. Before the long §5 runs, screen a changed program over a long context with `tools/rapid run prefill --model nano --replay max`, or `decode` for a changed step. The replay fills the context in blocks of 4,096: it reads a real text wide and generates the last tokens of every block. On the NemoChonk and Qwen models a candidate replays only windows around the ladder depths. Add `--full` to check every block. On the other models every candidate fills the whole context. Book the `--minutes` that `--prepare-only` prints, never the maximum as a margin. **Reading is not generating.** Report the read and generated counts and the mode the tool prints. `REPLAY EXACT` is a passed screen and never a result: generate from scratch under §5, without drafts and with them, at the ladder lengths before you claim a context, a reply or a speed.
6. **Know what Rapid cannot show.** Read `tools/rapid scope` before you plan and before you report. It lists what Rapid is good at, what works only with limits and what it cannot do. Work that Rapid cannot express is measured directly under §5. That work is not second-class, and it needs no Rapid result.

### Finish promising optimizations before rotating

The agent who finds a promising gain owns it through integration and validation. The orchestrator must keep the work open until it reaches a documented decision. A simulator win, isolated patch or passing host test is an intermediate result. If responsibility changes, name the next owner and confirm they accepted the remaining work before rotating.

- Wire the candidate into the real execution path. Test selection, correctness and fallback on unsupported shapes and formats. Run §4 and verify the intended code actually runs on the card.
- Compare against the baseline under matched conditions per §5. Report end-to-end results separately from kernel timings. For a confirmed gain, finish the shared implementation and submit it for review with evidence under §9. For a loss or failed correctness check, fix and retest or remove the candidate and record why it was rejected.
- If blocked, record the exact blocker, reproducible artifacts, remaining tests, owner and next action. Resume when unblocked. Report the work as incomplete until resolved, unless the maintainer explicitly closes it.

Before changing a shared path, search the open issues and PRs for other work on it. Record in your issue the shared component, family-specific exceptions, affected consumers, owner, branch, dependencies, baselines and qualification gaps. Resolve overlapping work before editing.

## 2. Hardware evidence

For Gaudi 2 hardware questions, consult **both Gaudi Grimoire MCP and web search** before concluding. Cite sources and label evidence A (card measurement), B (vendor source, headers or docs), C (binary analysis) or D (inference). Verify geometry, registers, numeric behavior, memory limits, DMA, synchronization and ARC details against evidence. Only card measurements establish performance gains.

## 3. Runtime and verification

### Host code: one source, two compilers

OpenRattle builds the release (`tools/rattle/native`) from the same `.rs` files that Cargo builds for development and tests. Every change to the engine must work in both.

- **Ordinary engine and server code** goes into the `.rs` files of its crate. Use only the standard library and the workspace crates. Start processes through `gaudium_both::process`. `tools/check-native --source-only` finds the calls that OpenRattle cannot build.
- **Parsers of outside input, and decisions about memory, addresses, bounds or state** also get an OpenRattle module (`.rt`) with a stated contract and proof in `gaudium/rattle/rt/`, reached through `gaudium/rattle/src/`. Extend the module of that topic before adding one. The release compiles the `.rs` version, and the `.rt` version runs in the mixed build (feature `rattle`). Keep both and compare them with `GAUDIUM_RATTLE=both`. A proof of the `.rt` module does not cover the `.rs` version.
- **Assembly** is for a hot path where a measurement shows a gain. See below.
- Use `cfg(feature = "openrattle-native")` only where the two compilers need different code, and keep that part small.

### Toolchain

Set `RATTLE_HOME` explicitly to the pinned OpenRattle source checkout with its built compiler and standard library. Never substitute legacy Rattle or rely on a `rattle` found on `PATH`. The pin is `tools/rattle/openrattle.pin`. Check against it before building with `python3 -B tools/rattle/identity.py --mode build` and stop if the check fails. For Cargo, use stable Rust with `~/.cargo/bin` first on `PATH`. Build TPC C and assembly with the device toolchain (`tpc-clang` and Gaudi SDK headers on the SDK host or container).

### Assembly

- **Host:** put the routine in a `.S` file beside the module that calls it, as in `gaudium/src/prompt_store/crc_x86_64.S`. Keep a plain reference version, choose the fast one only after a processor check, state the bytes it reads and writes, and add it to `tools/rattle/native`. The Cargo build uses intrinsics for the same operation.
- **Card:** put a `.s` kernel beside the C kernels in `kernels/tpc/`. Read the compiler's output for the C version first. It shows whether hand scheduling can win anything.
- For both, test equivalence with the reference, including edge sizes and alignment, and confirm which instructions ran. Apply §1a and §5 to the exact workload before promoting the faster path. Remove assembly that does not win.

### Proofs

Prioritize OpenRattle proofs of bounds, address arithmetic, resource accounting, command validation and state transitions. Record the exact properties checked, assumptions and uncovered boundaries. A whole-binary proof is optional. An unproved link or a passing test supplies no proof. Retain runtime checks at FFI, device and input boundaries.

The default build copies `gaudium/snapshot/src/verified_snapshot.rs` into `OUT_DIR/verified.rs`. Keep the opt-in `rusty-bends` feature intact. Unless explicitly asked to resume RustyBends verification, leave `.bend` files, Lean proofs, `gaudium/rusty-bends.lock` and `rusty-bends-build/` untouched. Skip RustyBends Lean verdicts and RustyBends mutation tests.

You may relax a historical cap in the snapshot or replace its caller with a shared helper. For every edited snapshot function and new safety-critical decision, add a fast Rust test and a one-line invariant. This includes memory accounting, bounds, alignment, slot or cache conservation and device addresses.

```rust
// TODO(rusty-bends-overhaul): <invariant to prove>
```

## 3b. Share implementations across models

Start with the closest existing family. Trace its loader, precision resolution, execution, scheduling, sampling and telemetry. Build toward one shared Direct runtime on `GenEngine`, `LaneEngine` and the shared Direct modules. Compose a model description from geometry, ordered layer kinds, state, buffers, tensor mappings and model-specific math. Derive limits from that description and measured constraints. Avoid model-name lists and fixed shape lists. The number of parallel slots is a setting (`--parallel N`): no limit, table or code path may depend on a particular count. Whatever fits the memory plan runs, and the total context is split evenly between the slots.

At load time, resolve that description and the served alias settings below into an optimized execution plan. Share loading, memory planning, scheduling, prefill and decode orchestration, caching, batching, sampling, speculation, workers and telemetry wherever behavior matches. Adding a family using existing operations should normally require only its description, weight mapping, small adapters and tests. Explain any additional runtime code in review.

Migrate in small, reversible PRs with real consumers and tests for plan equivalence. Preserve distinct layouts, fused kernels, measured fast paths and supported backends. Introduce no extra per-token dispatch, allocations, copies, synchronization or transfers.

Extend shared components. When two families need the same behavior, extract it and migrate both. Keep architectural differences such as attention, recurrence, routing and tensor layout in small adapters. Require matched card measurements for a performance specialization. Do not copy workers, protocols, packers, lane loops or calibration scripts. Review renamed copies as well as exact matches.

Generate scales, probes and calibration tables with shared procedures. Key caches by checkpoint, precision, layout and version. Test generation and reload.

Resolve each served alias from its checkpoint, backend, lanes, context, drafter and requested formats. Use that decision for admission, memory planning, worker startup, execution and advertised capabilities. Reject unsupported combinations before acquiring the card. Never silently downgrade, switch backends or drop request fields.

**Number formats are the user's choice.** The user names the format of each part of a model: weights, experts, keys, values, output head, drafter, encoders. The engine loads exactly that or refuses with the reason. It never picks, changes or implies a format, and the number of slots or cards, the context and free memory never alter one. A part nobody named has one fixed, documented default: the format stored in the checkpoint, and BF16 for the K/V cache. The engine may still choose what leaves the arithmetic alone, such as order, tile width and chaining. The state per family is in `gaudium/src/engine/load_formats.rs`, remaining violations in #1203.

**The user can set what the engine decides.** A feature with a choice that matters to the user, such as the number of draft tokens, is finished only when all three places offer it: a start option for the default, a request field, and a control on the web page. This holds for every drafter (DFlash2, DSpine, MTP, prompt lookup) and every family through one shared path. "Automatic" is one of the choices, never the only one. A value the model cannot do is refused with the allowed range. State an exception and its reason in the PR.

## 3c. When model support is complete

Unless the maintainer explicitly narrows scope, include every applicable existing feature. One model may serve as a prototype. After a win, extend the shared implementation to the other applicable families and backends. Implement and test each identified gain before moving on, or record the evidence for rejecting it. For blocked work, record the blocker, owner and next check in its issue and link the follow-up PR. Review the coverage matrix for every affected consumer before declaring a migration complete. **A clear refusal proves error handling only. Missing implementations remain incomplete.** A family with an applicable feature or format still missing may be merged, but its PR, the README and the docs call it **incomplete** and name the open issues.

For each family and backend, record implementation status and test evidence separately. Use **implemented**, **missing** or **inapplicable** with a reason. For implemented cells show **untested**, **host-tested** or **card-qualified** and the exact configurations exercised. Skips and mock output cannot qualify a card path.

| Area | Required coverage where applicable |
|---|---|
| Precision | BF16, FP8 conversion, native FP8 checkpoints, hybrid dense/expert MoE, low-bit weights, KV, recurrent state, readout and drafter formats. Check loaded formats and memory accounting. |
| Routing | CLI and HTTP, one and multiple lanes, long-context single-lane batch routes, two aliases of one checkpoint, worker round trips with nondefault settings. |
| Generation | K=0 and compatible drafters, greedy and seeded sampling, bias, penalties, constrained output, logprobs, streaming, cancellation and recovery. Verify tokens and returned data. |
| Control | Draft length, sampling, formats, context, slots and every other user choice: start option, request field and web page. Check the reported range, the refusal and that the default is unchanged. |
| Integration | Prefix reuse, media, telemetry, context radar, observatory and mind reader. Verify visibility and isolation across requests. |

Check ordinary requests for added allocations, copies, dispatch and transfers. Apply §5 before accepting a performance tradeoff.

## 4. Host checks

Host tests require OpenSSL 3 (`libssl.so.3`, `libcrypto.so.3` and the `openssl` command on `PATH`). Run from the repository root before opening a PR.

```bash
(cd gaudium && cargo check --locked && cargo test --locked)
(cd ui && node --test test/)
tools/hygiene.sh
```

The compiler must print no warning. CI checks every target with `RUSTFLAGS=-Dwarnings`, by default and with the features `release` (the list a release is built with), `rapid-family` and `rapid-stage`. When changing code in the mixed build, run `tools/rattle/cargo check --locked --all-targets --features rattle-trial` and the affected tests with the same wrapper and feature. For changes to proved code or contracts under `gaudium/rattle/rt/`, also set `RATTLE_PROOFS` to a writable Bazel output directory and run `tools/rattle/prove`. Delete code that nothing uses, and mark a helper only tests use `#[cfg(test)]`.

Hosted CI gives a draft only the short checks (`quick.yml`). The full set (`ci.yml`) runs once the PR is ready for review and on every push after that, except for a PR that changes only documents. A skipped or missing full set is not a pass. The short checks include `tools/check-native --source-only`. When you change code that the native build uses, run the [native host check](docs/rattle.md#native-host-check) with the pinned compiler and SDK before opening a PR. The private CI launcher uses the same command.

Rapid's NemoChonk runner is engine code behind the feature `rapid-stage`. Keep each of its entry points in the engine under that feature and beside the served code, never in place of it, so that a build without the feature stays the same. CI runs Rapid's tests. Run `python3 -B -m unittest tools/tests/test_rapid.py` when you change the tool.

The Rust suite includes the engine duplication check. It detects large exact cross-file copies. Smaller or renamed copies still need review.

### Host tests with built kernels or a checkpoint

Run each group in `gaudium/` when its files are available. Use only the named ignored tests here. Other ignored tests can open a card.

With `GAUDIUM_KERNELS` set to the directory of rebuilt objects, check source digests and pins, then bind the single, mixed and multi-lane Gemma 4 programs and the Inkling 2 Mini step. Without objects, the ordinary suite still checks tensor views, launch contracts and dataflow using empty kernel text. It cannot check instructions or code size.

```bash
cargo test --locked --test direct_kernel_sources -- --ignored --exact built_direct_objects_match_sources_and_pins
cargo test --locked --lib -- --ignored --exact engine::muse_glimmer::direct::catalog::tests::every_kernel_of_a_load_has_its_pinned_text
cargo test --locked --lib -- --exact \
  engine::gemma4::direct::runtime::tests::every_program_of_a_load_binds_and_passes_the_dataflow_check \
  engine::gemma4::direct::runtime::tests::every_program_of_a_mixed_load_binds_and_passes_the_dataflow_check \
  engine::gemma4::direct::batch::tests::every_program_of_the_lanes_binds_and_passes_the_dataflow_check \
  engine::inkling2::direct::tests::the_mini_step_programs_pass_the_dag_checks
```

With `GAUDIUM_INKLING2_DIR` set to an Inkling 2 Mini checkpoint containing `config.json` and `mtp.safetensors`, check the packed weight sizes and row order.

```bash
cargo test --locked --lib -- --ignored --exact engine::inkling2::mtp::tests::every_planned_weight_packs_to_its_size
```

Expect 1, 1, 4 and 1 passing tests respectively. A filter matching zero tests gives no evidence.

## 5. Correctness and measurement

- For the same weight and KV formats, default speculation (DFlash2, DSpine, MTP, prompt lookup) must match K=0 token for token. Use the same seed for sampling.
- For a new numerical path, assess fidelity with perplexity ratio, KL and ΔNLL (`tools/quality/quality.py`), coding, math, JSON schema, tool calls, multi-depth retrieval and `--vision-suite` when applicable. BF16 bit identity is unnecessary across different arithmetic. Require zero NaNs, ECC errors, MMU faults and RAZWI faults.
- Screen at short contexts first. Stop and drain a clear loser. To qualify a winner, use fresh requests at 8,192, 32,768, 65,536, 131,072 and 250,000 tokens and at the longest context the model supports. Never publish a speed measured only at short prompts. Test retrieval near the start, middle and end. If the model limit or reply reserve intervenes, use the closest supported length and report actual input, reserve and limiting factor. Keep cached replays and progress samples separate from uncached prefill.
- Match inputs and settings before and after. Report model revision, backend, dense/expert/head/KV/recurrent/drafter formats, concurrency and context. Include TTFT, prefill tok/s, decode and wall-clock tok/s, ms/step or cycle, mean accepted tokens/step, HBM GB/s and percentage of 2,450 GB/s, memory plan and footprint. Identify missing counters, partial results and full failure output. Host checks alone establish no hardware result.

For execution changes, require matched before/after card results for each affected family, backend and relevant configuration before promotion. Compare single-request latency, prefill and decode rates, concurrent throughput, memory, fidelity and feature parity separately. Include card counts and repeat noisy measurements. Never average away a regression on another model. Hold or revert regressions, retain justified specializations and keep the proven path available until the replacement qualifies. Mark every untested configuration explicitly.

## 6. Card safety

1. **One card, one opener.** Verify the grant and wait for the previous process to release the device and finish driver teardown. A second opener can crash both processes.
2. Start `LiveReporter::for_active_device` in the opener before SCAL initialization. Report real upload, prefill and decode progress through teardown, including child workers and experiments. For new launch paths verify fresh dashboard `source=engine` records for that PID during load and generation. Investigate `LIVE_MISSING` before repeating.
3. Authenticate loaded firmware before any custom ARC opcode or DCCM write. Verify the required magic, ABI version, capability bits or code-cave readback. Fail closed on missing or mismatched evidence. Never send custom commands to stock firmware.
4. Validate HBM, SRAM, VLM, 256 MiB `ARC_REGION6_HBM2` windows, persistent section exclusivity and alignment before launch. Never allocate untracked HBM during decode. Budget pinned memory, hugepages and mapped weights against host and cgroup limits.
5. Fingerprint all inputs of a prepared program and exclude build paths from kernel ELF hashes. On an unexplained regression, check for stale kernels and cached programs first. Namespace C/C++ FFI symbols against `libSynapse` and `libscal`.
6. **Drain compute, H2D and D2H on every exit**, including failures. Stop or reset custom ARC queues before teardown. Releasing DMA mappings with work queued can reset the device.

For CPU-only Python or HF scripts on Gaudi hosts, set `TORCH_DEVICE_BACKEND_AUTOLOAD=0` and `HABANA_VISIBLE_DEVICES=`.

## 7. Repository hygiene

Keep private hosts, addresses, mount paths, container IDs, usernames, access details and operations scripts in ignored `AGENTS.local.md`, `.agents/` or `config.env`. Never commit secrets, logs, build trees, binaries, recipes, weights or files over 2,048 KiB.

Before the first commit verify the real committer's Git name and email against local instructions. Check the result with `git log -1 --format='%an <%ae> | %cn <%ce>'`. Run `tools/hygiene.sh --staged` on staged changes before pushing.

Document CLI flags and `GAUDIUM_*` / `GAUDI_*` variables in help and `docs/reference.md`. Refresh with `(cd gaudium && GAUDIUM_UPDATE_REFERENCE=1 cargo test --locked --test reference_docs)`.

Respect licenses. Vendor permissive dependencies under `third_party/` with their license and a `THIRD_PARTY_NOTICES.md` entry. Never incorporate copyleft or AGPL code.

### Build and scratch cleanup

Check free space on the filesystems you will use for local and remote builds and scratch. Reuse managed warm caches and keep large build outputs and scratch off the root filesystem. Follow the site instructions in `AGENTS.local.md`.

Check space again and clean up after each task, including after integration and when aborting or handing off. Remove only stale build outputs and large scratch that you can confirm belong to your task and are idle. Use the scheduler's cleanup for managed targets. Leave other contributors' work and all active or shared files and caches alone.

Before removing a worktree, inspect ignored files and archive all evidence that must be retained in an approved location outside the worktree, even after checks and review are complete. Defer removal if an ignored path’s ownership or retention is unclear. At handoff, say what you kept, who will release it and when.

## 8. Restore serving

After card tests leave the live server running in the configuration specified by `AGENTS.local.md`. Confirm a live request succeeds and report any intentional configuration change.

## 9. PR handoff

For performance changes, reviewers must check the §1a profile against the actual target and return unmatched claims for measurement. Include §4 results, applicable §3c coverage, reasons for specializations, §5 measurements and gaps, new or changed verification invariants and any required G2CFirm image or ABI version. For OpenRattle changes, report the compiler revision, proof scope and any unproved links. For assembly, include selection and equivalence evidence. After maintainer approval, squash merge with an explicit subject and body without machine-generated trailers. Then open issues for what is left. When the §7 cleanup rules permit it, remove the worktree and delete the branch.
