# AGENTS.md — Gaudium (Rust + RustyBends v1 for Intel Gaudi 2)

Gaudium is a from-scratch inference engine for the **Intel Gaudi 2 (HL-225 HPU)**, written in Rust with **RustyBends v1 ("Verified Core, Rust Shell")**.

If a gitignored `AGENTS.local.md` exists in the repository root, read it too: it holds the site's dev/HPU host topology, local model paths and lab operating rules. Never copy site-local hostnames, paths or private operational details into tracked files.

---

## 1. First Principle: Built for Gaudi 2, Not Ported from a GPU Engine

- **Design from the real hardware.** Start every design from Gaudi 2's actual resources and costs: MME geometry, TPC VLIW/SIMD cores, HBM bandwidth, DMA engines, SRAM/VLM capacity, and SynapseAI's compiled-recipe launch model. Base decisions on hardware measurements and documented evidence (cite source and tier, or report what you measured).
- **Reference stacks are a yardstick, never a blueprint.** Never copy code, kernels, scheduling, graph structure or architecture word for word from other inference engines or SDK samples, and respect all third-party licenses. "How a GPU engine does it" is never the answer to a design question. When another stack is faster, measure *why* Gaudium is slower and design past it in Gaudium's own idiom.
- **No third-party comparator names in public text:** not in source code, comments or public docs, outside explicitly published benchmark tables.
- **Originality earns its place by measured card results.** Keep a novel mechanism only when it proves a real win on Gaudi 2 (speed, exactness or memory). If a plain technique is the fastest fit, use it; if a clever idea loses on the card, drop it and document why.
- **One card first, without closing the door on multi-card.** Single-card performance is the primary target. Keep per-device state encapsulated and avoid mandatory defaults that depend on inter-card NIC engines.

---

## 2. Gaudi 2 Hardware Research Mandate

**Whenever you need information about Gaudi 2 hardware, use the Gaudi Grimoire MCP AND a web search together, and synthesize both before concluding.**

Never rely on memory or GPU analogies for MME geometry, TPC VLIW/SIMD instructions, FP8/BF16 numerics, HBM/SRAM/VLM limits, DMA engines or SynapseAI API behavior. Cite sources and evidence tiers for hardware and model facts, and measure before claiming performance or runtime behavior.

---

## 3. Architecture: "Verified Core, Rust Shell" (RustyBends v1)

- **Verified Core (`gaudium/verified/*.bend`)** holds all pure domain logic and safety-critical invariants, in real **Bend 2 (2.0.40+)**, proved with checked `law` + proof `def` pairs. Section 3a says what belongs there. Today it covers:
  - the HPU / SynapseAI device, `AllocGuard` and recipe lifecycles, and the request / batch / lane / multi-model router lifecycles (idempotent cancellation, exclusive vision isolation, single-resident card exclusivity);
  - KV-cache and host-RAM pool accounting (`allocated + free == capacity`, no double-free or underflow, slab and extent bounds, prefix tile-boundary rules), HBM pre-allocation planning with its 5-category ledger, and the MoE expert slot cache with its epoch-quiescence rules;
  - tensor shape, stride, padding, alignment, permutation, lane relocation and draft-tree bounds, and token / context budget arithmetic (`served_ctx`, prompt admission, KV high-water mark, sampler family lattice).
- **Rust Shell (`gaudium/src/*.rs`)** holds everything else: SynapseAI / HCL FFI, raw DMA/HBM pointers, BF16/FP16/FP8 tensor buffers, Safetensors/GGUF I/O, host CPU reference twins, tokenizers, Jinja2 templates, HTTP/SSE/Unix-socket serving, threads and CLI glue. It imports the verified functions and ADTs with:
  ```rust
  include!(concat!(env!("OUT_DIR"), "/verified.rs"));
  ```
- **Device kernels (`tpc-clang` / Synapse GC plugin).** The TPC-C kernels (`*.c`, compiled into VLIW ELFs) and the Graph Compiler glue plugin are device-side artifacts built with the Intel Gaudi SDK. The Rust engine binds and fingerprints them, and validates their shapes through the Verified Core. Respect deinterleaved lane-order conventions on the hot path.
- **Shared code first.** A feature is written once, outside the engines, and each engine family describes what it has; per-model code needs an architectural or measured reason. Section 3b says how.
- **Zero Bend runtime in the final binary.** `rusty-bends-build` appears ONLY under `[build-dependencies]`, NEVER under `[dependencies]`. Proofs and `q=0` terms are verified at `cargo build` time and erased before Rust emission.

---

## 3a. Verified-First Rule (applies to every change)

- **Start in `gaudium/verified/`.** Before writing Rust for a feature or fix, list the decisions it makes. Each decision of the kinds below is a Bend function with `law`s stating what must always hold, and the Rust shell calls that function. A Rust condition that duplicates a verified rule is a defect.
- **Must be verified:**
  - memory and HBM plans;
  - cache, slot and pool accounting;
  - admission and lifecycle state machines (requests, batches, lanes, models, devices, recipes);
  - alignment, index and bounds arithmetic (shapes, strides, offsets, tiles, permutations);
  - any other policy, permission check or selection rule whose wrong answer can break token identity (section 7) or memory safety.
- **May stay in Rust with Rust tests.** Reviewers, human or automated, do not ask for these to move into Bend:
  - counters, timings and telemetry that are only reported (logged, shown, or returned by a status or metrics endpoint) and decide nothing;
  - parsing of command-line flags, environment variables, config files and request fields, including refusing an out-of-range input before it reaches the engine;
  - formats defined by an outside reference (tokenizers, chat templates, file and wire formats), with differential tests against that reference where one exists;
  - I/O, FFI, threads, and byte and text handling.
- **Where the line falls.** A value leaves the second list as soon as it decides something on the first: a count that admits or refuses work is accounting, and a limit that a memory plan relies on is a bound. The decision is verified where it is made (in the planner, or in the admission check); the parser that feeds it stays in Rust.
- **Laws land with the logic.** A change that adds or alters such logic adds or extends laws in the same change. New laws are allowed by section 5, and they are not optional: a slice without laws is unfinished.
- **A law states what must hold for every future version of the function, never what it happens to return today.** A sealed law can never be weakened, so it must not fix a default, a tuning constant, a threshold or an exact formula that a later measurement may change. Seal bounds and safety properties (a result stays inside its range, a count is conserved, a state is never left, an unsafe combination is refused). Keep the chosen default, constant and formula in the function body and pin today's values with Rust tests, which may change with the code. Before sealing, ask what legitimate future change the law would forbid; if there is one, weaken the law to the bound behind it.
- **A law constrains the function the Rust shell calls.**
  - It names that function, or a function proved in Bend to equal it (an equivalence lemma). A law stated only through a proof helper, a restatement written for the law, or a value the shell computes but never reads does not count.
  - Where a size or a count has two sides, bound both: it covers what it must, and it stays inside what it may.
  - Where the exact result is fixed by something outside the engine's tuning (a kernel's byte order, a file format), the law may compare the function with a small reference function written plainly in Bend. Anything a later measurement may change stays a bound.
- **Every new law names the wrong body it rules out.**
  - A `# catches:` line in the comment block above the law, beside `# promise:`, names one plausible wrong version of the code that the law refuses (`# catches: sum replaced by max`, `# catches: alignment of the part offset ignored`).
  - The author changes the code to that body in a scratch copy and shows `cargo check` failing with `E_LAW_FALSE` and a concrete input. A failed proof with "no counterexample" does not count: the law may still hold for that body.
  - RustyBends ignores the line and keeps it out of the lock, so adding one, also to a sealed law, never changes `rusty-bends.lock`. `gaudium/tests/law_comments.rs` fails `cargo test` when a law lands without one.
- **The skill.** `.claude/skills/verified-first/SKILL.md` walks through this section and section 5 in the order a change applies them, and holds the procedure for reviewing and sealing new laws. Load it (or read it as a file) before changing a decision of the kinds above, and before reviewing or sealing laws.
- **Report it.** Every hand-off lists:
  - the laws added, each with its `# catches:` body and the Rust call sites of the function it constrains;
  - what was left in the shell, and why;
  - **law findings:** the proof failures that forced a code fix (the law, what was wrong in the code, the commit), and the weak laws found in review (the law, the wrong body that still passed, the fix). Write "none" when there were none. These lines are how the project measures what its laws catch.

---

## 3b. Shared-First Rule (applies to every change)

- **Write a feature once.** Logic that does not depend on a model's architecture lives in shared code, outside every engine. An engine family supplies a small description of what it has (tensor names, buffer addresses, layouts, limits) and calls the shared code's hooks. Before writing a feature, check whether another engine already has it: if so, extract the common part and move both onto it; never copy it into a second engine.
- **Per-model code is allowed where the model or a measurement requires it.** An engine keeps its own version of something when:
  - the architecture makes it different (graphs and kernels, cache and state layout, how many launches a step is, what a drafter needs); or
  - the shared version is measurably slower on the card for that model.

  The reason is written in a comment at the per-model code: the architectural fact, or the measurement with its configuration. "It was quicker to write" is not a reason.
- **Share the part that is the same.** When only part of a feature differs per model, the shared code owns the common part and the engine supplies the rest through a hook. A hot loop may stay in the engine while its bookkeeping, its statistics and its verified rules are shared.
- **Every family answers for every feature.** A capability is a method of the engine trait or an exhaustive match on the family, never a list with a default, so a new family cannot compile without stating its answer. A feature has a `cargo test` that fails when a family has neither a description nor a stated reason it cannot take the feature (`gaudium/tests/mem_report.rs` is the model).
- **A new flag works on every engine family.** A command-line flag, environment variable, config field or request field is added for all families in the same change. It may be limited to some families only when:
  - it names something only those models have (a drafter kind, an audio input, a recurrent-state option); or
  - the other families need new graph or kernel work to honour it, in which case the pull request says so and opens an issue for each family left out.

  A limited flag says which families take it in its `--help` line, and the engines outside that list refuse it with a message (the next rule). A flag is never added for one engine "for now" without that issue.
- **Nothing is silently ignored.** An engine that cannot honour a flag, a config field or a request field refuses it with a message, or reports it as off for that model where a server serves several. It never accepts the option and drops it.
- **One rule, one place.** A decision of the kinds in section 3a is verified once and called by every engine. The same rule written again under another name is a defect.
- **Report it.** Every hand-off says which families the change works on, what was left per-model and why, and what was found duplicated but left alone (with an issue number).

---

## 4. Bend 2.0.40 + RustyBends Emitter Conventions

Read `BEND_GUIDE.md` before writing `.bend` code. It is the full reference: syntax, the emitter's exact Rust semantics, the supported `Base` calls, the lemma library, the mutation checker and the build's error codes. The rules that trip most often:

1. **`import Base`** at the top of every `.bend` file.
2. **ADTs use `is Data:` and `{}` constructors** (`DevUninit{}`).
3. **No `if/else`.** Match on `Bool`'s `True{}` / `False{}`, or use `Bool.pick(T, cond, then_val, else_val)`.
4. **Match only on parameters or bound variables**, never on a computed expression (`match f(x):`): bind the value, or pass it to a helper `def`.
5. **Use `Nat` for all conservation, budget, alignment and bounds math**, and type-annotate every infix operator (`(a + b : Nat)`, `(a + b : U32)`).
   - `Nat` emits `u64`: growth (`Nat.add`, `Nat.mul`, `Nat.succ`) panics with `rusty-bends: Nat overflow`, subtraction saturates and division is total, so the emitted Rust agrees with the proofs wherever it returns.
   - A growth op on a value that a client or a file controls can therefore panic. Write limit checks that cannot overflow: compare `h` with `Nat.div(max, w)`, not `w * h` with `max`. `RUSTY_BENDS_LIST_PANICS=1 cargo check` lists every such op, and `# rusty-bends: total` in the comment block above a `def` makes it return `Option<T>` (`None` instead of a panic).
   - `Nat.is_zero` is not in Bend 2.0.40 `Base`: use `Nat.is_eq(x, 0n)`.
6. **Laws and proofs.** A theorem is `law <name>: for x: T {lhs == rhs : T}`; its proof is `def <name>(x): ... {==}` with the same name. Both are erased before Rust codegen, as are helper lemmas that return an equality type.
   - A new law has a one-sentence `# promise:` comment directly above it (`# harm:` optional), or the build fails with `E_LAW_NO_PROMISE`. It also has a `# catches:` line (section 3a).
   - A new law must be false for at least one small mutant of the code it depends on, or the build fails with `E_LAW_VACUOUS`. That check stops at the first mutant it catches, so passing it does not show that the law rules out the wrong bodies that matter. `RUSTY_BENDS_MUTATE=report cargo check` lists every mutant of every law as `caught` or `survived` (also in `OUT_DIR/rusty-bends-mutants.txt`); a survivor is a wrong body the law still allows.
   - When a proof fails, `E_LAW_FALSE` with a concrete input means the code breaks the law; "no counterexample" means only the proof is incomplete. Each law also runs as a generated Rust test on the emitted code under `cargo test`.
   - **Shared lemmas.** Never edit `gaudium/verified/nat_lemmas.bend`: RustyBends ships it and `build.rs` rewrites it on every build. Prove a bound or an injectivity over `Nat.div` / `Nat.mod` with its lemmas, not by evaluating every value (the `--verdict` kernel runs out of fuel). A lemma that a second file needs and the library lacks goes in `gaudium/verified/lemmas.bend`, never in a file-local copy under a new prefix.
7. **One namespace.** All `.bend` files emit into one `OUT_DIR/verified.rs`: keep top-level type, constructor, function and law names unique across `gaudium/verified/`.

---

## 5. Build, Proof Gate & Anti-Cheat Law Lock Rules

- **Toolchain.** `rusty-bends-build` finds `~/.bend/bin/bend` and `~/.elan/bin` by itself (`BEND_BIN` overrides), and `gaudium/bend.pin` pins the Bend 2 release. `cargo check` and `cargo test` run everything; keep both green after every vertical slice.
- **`BEND_VERDICT` modes:**
  - `auto` (default): always enforces `bend <file> --check-only`, plus Lean `bend <file> --verdict` whenever a compatible Lean is installed.
  - `require`: fails the build if `--verdict` is unavailable. Use it in CI and wherever Lean matches Bend's expected kernel version.
  - `off`: `--check-only` only, for a host without Lean.
- **The build cache.** RustyBends skips every check when `OUT_DIR/rusty-bends.cache` matches the build. The cache records the `.bend` contents, a hash of the `rusty-bends-build/` sources, whether the verdict ran (`ran`, `skipped` or `off`), the Bend binary and version, and the check and verdict flags. So `BEND_VERDICT=require cargo check` after an `off` or skipped build runs `--verdict` again, a pass under `require` means the verdict ran on these sources, and the first build after updating `rusty-bends-build/` runs every check and writes a new `verified.rs`. `RUSTY_BENDS_NO_CACHE=1` forces a full build and mutation run.

**Locked laws (`gaudium/rusty-bends.lock`)**

- Once a `law` is locked, **NEVER weaken, edit, comment out or delete it** to make `cargo check` pass. If `E_BEND_CHECK_FAILED` or `E_LAW_LOCK_TAMPERED` fires, fix the implementation or the proof, NOT the law.
- If a locked law itself contradicts the real hardware or protocol specification, **STOP and ask the user** before touching it.
- Adding new laws for new slices is allowed. Always run `cargo check` *without* `RUSTY_BENDS_UPDATE_LAWS` first to confirm that no locked law changed.
- **The update flag.** `RUSTY_BENDS_UPDATE_LAWS` writes the lock only after the proofs and the mutation checks pass, and the build prints a `RustyBends lock:` line for every law it sealed, re-accepted, removed or whose comments it rewrote. Read those lines and the lock's diff before committing.
  - `RUSTY_BENDS_UPDATE_LAWS=<law>[,<law>...]` seals the named new laws and keeps every other check: other new laws stay unsealed, and a changed or deleted locked law that is not named still fails with `E_LAW_LOCK_TAMPERED`. This is the form used to seal reviewed laws. Naming a locked law re-accepts its changed statement, or removes it from the lock if it was deleted, so never name one without the user's OK.
  - `RUSTY_BENDS_UPDATE_LAWS=comments` rewrites the `# promise:` / `# harm:` / `# unchecked:` lines of locked laws whose statement is unchanged, and seals nothing.
  - `RUSTY_BENDS_UPDATE_LAWS=1` turns every lock check off and rewrites the whole lock: it seals every new law and re-accepts every changed locked law (printed as `RE-ACCEPTED changed law`). Do not seal with it.
- **The comments of a sealed law.** Its `# promise:` and `# harm:` lines are stored in the lock, outside the law's hash. Rewording them is a change to a locked law: ask the user first. A reviewer then confirms that only the comment changed: `cargo check` without the update flag passes and prints `promise wording changed (lock hash unchanged)`, and the lock's diff changes only that law's `# promise` / `# harm` lines (as in #77). Refresh the lock with `RUSTY_BENDS_UPDATE_LAWS=comments`, which seals no other law. `# catches:` lines are not in the lock, so they may be added to a sealed law without asking.

**New laws are sealed after one independent review, not by asking the user**

The procedure is in `.claude/skills/verified-first/SKILL.md`, steps 9 to 11: the author's own check, what the reviewer checks law by law, and how the laws are sealed. The author and the reviewer both follow it. These rules bind it:

- **Who reviews.** A second agent, never the session that wrote the laws, on the most capable model available to it at high reasoning effort or above. It works from the `.bend` sources and the Rust call sites, not from the author's summary.
- **When.** After the author's own check, on the first push, and before anyone asks an automated reviewer (such as Codex) to look at the pull request. Laws added or changed after that review get a re-review of those laws only, before they are sealed. Sealing waits for the final code.
- **What is sealed.** Only the laws the reviewer passed, each with its verdict written in the pull request, sealed on that pull request's branch with `RUSTY_BENDS_UPDATE_LAWS=<law>,<law>...`, naming exactly those laws. A law the reviewer doubts and that is not corrected stays unsealed, with the reason stated; it is never sealed to get the change merged.
- The user is still asked before any law that is already locked is touched, and still approves the merge (section 11).

---

## 6. RustyBends Issues — Do Not Patch Locally, File via `gh`

- **NEVER silently modify `rusty-bends-build/`.** Ask the user before any local change to it.
- **RustyBends is a general tool, and Gaudium is one of its users.** Ask it only for what any project could use; it declines requests that only one project needs. Before filing, ask: "Would a project that has never heard of Gaudium want this?" If not, or if the request only makes sense under Gaudium's own conventions (this file, its review process, its lock workflow), solve it in Gaudium: in this file, in `gaudium/verified/`, or in Rust tests. The `# catches:` rule, for example, is enforced by a Gaudium test.
- **For a bug, a missing Bend 2 primitive, an emitter limitation or a CLI mismatch:** write a minimal standalone `.bend` reproducer with neutral names (`fits_area_limit`, `Ledger`; never Gaudium code or vocabulary), state the need in general Bend/Rust terms with the exact error output, and file it:
  ```bash
  gh issue create -R Josephur/RustyBends --title "<concise title>" --body "<minimal reproducer + expected vs actual>"
  ```

---

## 7. Standing Orders: Exactness, Vision & Measurement

- **Token-identity exactness:**
  1. Every default execution mode MUST be token-identical to the engine's own non-speculative `K=0` run (same RNG seed for sampled requests), across any `K`, batch width, draft tree, lane count, text or vision prompt.
  2. An opt-in speed mode may fork from `K=0` only at traced numerical near-ties, with each fork logged and margin-traced.
  3. Any mode that is exact only in distribution requires explicit user approval and never becomes a default.
- **Vision must keep working for every speculative method:**
  - Every speculative/prediction method passes the vision regression tests: semantic correctness and token identity to greedy `K=0`.
  - Keep RoPE positions separate from KV slot indices (they diverge after an image), feed vision embeddings (not image-pad embeddings) to drafters at image positions, and never let prompt-lookup match inside image-pad spans.
- **Measure before claiming:**
  - Report numbers with the exact configuration and method, and failures with full output.
  - Keep prefill (TTFT / tok/s) and decode (tok/s, tok/launch, ms/launch, acceptance) separate in benchmark records. Always note the precision (weights, KV, recurrent state, verify, drafter) and the exactness reference.

---

## 8. Gaudi 2 / SynapseAI Runtime & Memory Safety Discipline

- **One card, one process.** Only one process may own `/dev/accel/accel0` at a time; a second opener crashes both. Wait until the previous process has fully released the device and driver teardown is complete before opening a new context.
- **Never exit with launches queued.** That can fault the device MMU against torn-down host DMA mappings and reset the card. Always drain the compute, H2D and D2H streams before a fatal exit or teardown.
- **Checked launches and persistent section exclusivity.** Refuse unbound tensors, duplicate tensor addresses in one launch, and missing workspaces. Never bind one HBM buffer to two persistent sections (`synLaunch` status 30).
- **Destroy graphs right after compiling.** Call `synGraphDestroy` as soon as the recipe is compiled and the tensor IDs are extracted; a retained `synGraphHandle` leaks tens of GB of compiler IR in host RAM.
- **Device memory is planned, never discovered.** Sum every device allocation up front (`hbm_plan`), refuse configurations that do not fit with exact capacity and shortfall figures, allocate exactly the plan, and seal the allocations (`AllocGuard`). Never allocate device memory after sealing; lazy recipes share the pre-planned workspace.
- **Every model family reports its HBM plan through `engine/mem_report.rs`.** An engine for any model family, existing or new, builds a `MemReport` covering every planned buffer: trunk weights, KV caches, bounded rings/states, activations, shared workspace, and any drafter, MTP head, vision tower or audio encoder. It assigns every buffer to a named part, checks conservation (`matches_plan`) against the verified plan total, logs the itemised breakdown (`log_plan`) at load, and publishes it to `LiveReporter` (`publish_live`). `gaudium/tests/mem_report.rs` fails `cargo test` when an engine family has no itemised report or a planned buffer falls outside every named part.
- **Compiled-recipe cache and placement guard:**
  - Route all graph construction (tensors, nodes, compiler attributes) through centralized builder entrypoints, so recipe fingerprints cover 100% of what Synapse compiles.
  - Hash kernel ELFs without their build-directory metadata, so identical sources share cached recipes across worktrees.
  - Scan compiled recipes to ensure Synapse never places compiler intermediates inside persistent rings, KV caches or recurrent state buffers. Fix violations with `set_noreuse`, never by silencing the check.
  - On an unexplained runtime failure, garbage output or unexpected perf change, suspect stale cached recipes first and verify with the cache disabled.
- **Host RAM and CPU-tool hygiene:**
  - Budget pinned host memory (`synHostMap`), anonymous buffers and mmap'd weights against host/cgroup limits before running large config sweeps.
  - For CPU-only PyTorch/HuggingFace scripts on Gaudi hosts, set `TORCH_DEVICE_BACKEND_AUTOLOAD=0` and an empty `HABANA_VISIBLE_DEVICES=`, so Python never grabs the card by accident.
  - Keep C/C++ probe and FFI glue symbols namespaced, so they cannot collide with the unscoped symbols `libSynapse` exports (e.g. `Graph`).

---

## 9. Public-Repo Hygiene (Enforced From Day 1)

- **Zero site-specific data in tracked files.** No private LAN hostnames, private IPv4 addresses, local mount paths, container IDs, usernames, SSH/sudo posture or operations tooling in tracked source, comments, tests or docs. Site configuration belongs in the gitignored `AGENTS.local.md` and `config.env` (read through `GAUDIUM_*` environment variables).
- **Never commit with a machine-made identity.** With no identity configured, git invents one from the login and the machine (`user@host.domain`). That publishes a private host name in the history, where it cannot be taken back without rewriting it.
  - **Before the first commit** on any machine, clone or worktree, read `git config user.name` and `git config user.email`. If either is empty, or the address is one git made up, set both to the committer's real identity before committing. On the maintainer's machines that identity is given in `AGENTS.local.md`; a contributor uses their own.
  - **After committing**, `git log -1 --format='%an <%ae> | %cn <%ce>'` shows the intended name and address twice, and no machine name.
  - **The same holds for everything else that is published:** no host name and no local address in a commit message, a `Co-authored-by` trailer, a pull request, an issue or a comment. A squash merge is given its subject and body explicitly, so that no trailer is generated from the branch's commits.
  - An agent's own attribution trailer with its vendor's `noreply` address is not affected.
- **Zero secrets, anywhere.** No API keys, bearer tokens, private keys, passwords or local MCP/agent configs (`.agents/`, `.env*`, `config.env`) in any tracked file or test log.
- **Zero build outputs or large binaries.** Never commit `target/`, `build/`, `*.o`, `*.so`, `*.elf`, `*.recipe`, model weights (`*.safetensors`, `*.gguf`, `*.bin`, `*.pt`), pixel dumps, or runtime logs and locks. Keep every tracked file small and auditable.
- **The check.** `tools/hygiene.sh` checks the tracked files for all of the above; the hosted CI runs it on every pull request and push. `tools/githooks/` holds an optional pre-commit and commit-msg hook that runs it on what a commit adds and on its message (`git config core.hooksPath tools/githooks`; it chains to a hook in `.git/hooks`). The site's own names go in `GAUDIUM_HYGIENE_SITE_RE` in the gitignored `config.env`. An exception goes in `tools/hygiene.allow` with its reason, never as a weakened pattern.
- **Third-party code and licenses.** A vendored dependency goes under `third_party/` with its license file and an entry in `THIRD_PARTY_NOTICES.md`.
- **Every flag and environment variable is documented, in the same change.**
  - A command-line flag the binary accepts has its line in `gaudium --help` (`print_usage` in `gaudium/src/main.rs`). An environment variable the engine reads (Rust or kernel glue) is named in `--help` too; one that only tests read is listed in `docs/reference.md`. Renaming or removing a flag or variable updates the same places.
  - `docs/reference.md` holds a copy of the help text: refresh it with `GAUDIUM_UPDATE_REFERENCE=1 cargo test --test reference_docs` and commit it.
  - `gaudium/tests/reference_docs.rs` reads the sources and fails `cargo test` on a flag or variable that is missing, stale or not in the copy. Never get past it by building a name at run time, by moving a read into test code, or by adding to the test's exception lists (those are for other programs' flags and for the general process environment such as `HOME`).
- **Keep the other docs in sync with code.** A change that alters what a document describes updates that document in the same commit.

---

## 10. Leave the Card Serving When Testing Is Done

When card testing is complete, leave the server running for the user with this configuration (site-specific service names, model paths and run helpers are in `AGENTS.local.md`):

- **Model:** Qwen4-35B-A3B (BF16 weights), listed first so that it is the resident default.
- **Speculative decoding:** DFlash2 (`--draft-model <id=dir>` with a DFlash2 drafter), with the MTP gate off (no `--mtp-gate`; `GAUDIUM_MTP_GATE=0` for the server).
- **Lanes:** 2 (`--parallel 2`).
- **Vision:** on, with the vision tower on the host (`--model-vision <id>=host:4096`), so that it takes no HBM.
- **Context:** 253,952 for each lane (`--model-ctx <id>=253952`).
- **Also listed:** Qwen 3.8 27B (FP8 weights, DSpine drafter with the adaptive `--draft-k` default), the earlier default, stays selectable.
- **MCP proxy:** on (`--mcp-proxy`).
- **A2UI:** on (`--a2ui`).

Before ending the session, confirm that the server is up and answers a request from the Web UI. If one of these features cannot be turned on yet, say which one in the hand-off rather than leaving a different configuration silently.

---

## 11. Every Change Lands Through a Pull Request

`main` moves only by merging pull requests. This holds for every change by every author, including one-line fixes and documentation.

- **One task, one branch, one PR.** Start each task on a new branch from the latest `main`, in a git worktree of its own under `.worktrees/` (`git worktree add .worktrees/<name> -b <type>/<name> origin/main`). Never edit files in the main checkout, never commit on `main`, and never put two unrelated tasks on one branch.
- **Name the issue.** The PR description says which issue the change belongs to: `Closes #N` when it meets everything the issue asks for, `Refs #N` when it is a part. Work without an issue gets one first, or one line in the PR on why none is needed.
- **Green before it is opened for review.** `BEND_VERDICT=require cargo check`, `cargo test` and the Web UI tests (`node --test test/` in `ui/`) pass on the branch. The description carries:
  - the hand-off of section 3a (laws added with their `# catches:` bodies, the Rust call sites that use them, what stayed in the shell and why, and the law findings);
  - the hand-off of section 3b (which families the change works on, what stayed per-model and why, what was found duplicated and left alone);
  - whether `rusty-bends.lock` changed, with the review verdict for every law it seals (section 5);
  - card measurements with their configuration, when the change claims any (section 7).
- **Squash merge, then clean up.** A PR merges as one commit once its checks pass and the user has approved it; the merge is given its message explicitly (section 9, commit identity). At merge its branch is deleted and its worktree removed (`git worktree remove`).
- **Nothing is left uncommitted.** At the end of a session everything it wrote is committed and pushed on its branch; unfinished work is a draft PR that says what is missing. A task that is given up has its PR closed with a note and its worktree removed.
- **Two tasks, one file.** The task that merges second rebases onto `main` and runs the checks again before it merges.
