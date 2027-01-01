# OpenRattle Host Builds, Link Modes, and Proof Boundaries

Gaudium releases build by default with the native OpenRattle toolchain (`packaging/engine.py`, `tools/rattle/native`); developer builds and `--builder cargo` releases continue to use ordinary Cargo and Rust. Optional host components written in OpenRattle (`gaudium/rattle/rt`) are enabled in Cargo builds via `tools/rattle/cargo` and proved separately via `tools/rattle/prove`.

This document specifies:

1. How Gaudium pins and verifies the **OpenRattle** fork (no fallback to legacy/upstream Rattle, previous packages, or implicit `PATH` installs).
2. What each build, link, and proof mode establishes — and why they must never be conflated.
3. What executes for an `asm fn` in the mixed-host link path versus a proved standalone verdict binary.

### Checking a proof claim

Gaudium removed the RustyBends build scripts and law lock in [#1227](https://github.com/Josephur/Gaudium/pull/1227).
Plain `cargo check` type-checks Rust. To check a safety claim, locate the corresponding
`ensures` clause under `gaudium/rattle/rt/src/`, run [the prover](#running-proofs-toolsrattleprove)
and compare the Rust and OpenRattle implementations on boundary inputs. For example,
`grammar/schema.rt` models trie charges and `tries_are_the_same_in_both_languages`
compares the resulting ledgers. The theorem covers the OpenRattle function only.
[Issue #1217](https://github.com/Josephur/Gaudium/issues/1217) tracks remaining gaps.

If a diagnostic mentions the old builder, run these from the affected checkout:

```sh
git rev-parse --show-toplevel HEAD
cargo tree --manifest-path gaudium/Cargo.toml --locked --workspace --all-features -e normal,build,dev
cargo check --manifest-path gaudium/Cargo.toml --locked --message-format=short
```

Check the emitting package and the first warning line. Old worktrees can still
have the optional builder. A kernel comment or a quotation in a calibration input
does not enable a Cargo dependency. Keep those inputs byte-for-byte stable.

## 1. Required Fork and Toolchain Identity

Gaudium requires the **OpenRattle** community fork (`https://github.com/openrattleorg/rattle`). `tools/rattle/cargo`, `tools/rattle/native` and `tools/rattle/prove` fail closed if:

- `RATTLE_HOME` is unset or empty (no fallback to `rattle` on `PATH` or `/usr/local/lib/rattle`),
- `RATTLE_HOME` does not point to the `rattle/` directory of an OpenRattle checkout (checked via `../NOTICE`, `../FORK-CHANGES.yaml`, `README.md`, and `MODULE.bazel`),
- the checkout is legacy commit `3237c1496` (rejected even if passed via override),
- the git commit does not match `source_commit` in [`tools/rattle/openrattle.pin`](../tools/rattle/openrattle.pin) (or an explicit `GAUDIUM_OPENRATTLE_COMMIT` override),
- tracked files in the OpenRattle checkout are modified (unless `GAUDIUM_OPENRATTLE_ALLOW_DIRTY=1`),
- `$RATTLE_HOME/build/rattle` is missing, fails `--print target-list`, or does not match `compiler_sha256` (or `GAUDIUM_OPENRATTLE_COMPILER_SHA256`), or
- (for `tools/rattle/cargo`, `tools/rattle/native` and `--mode build`) any built standard library artifact (`core`, `os`, `access`, `heap`, `global`, `alloc`, `std`; `.rti`, `.rtc`, `.rtg`, `.rtb`, `.rto`) under `$RATTLE_HOME/bazel-bin/library/` is missing, empty, older than `build/rattle`, or its aggregate SHA-256 does not match `stdlib_sha256` (or the explicit candidate digest in `GAUDIUM_OPENRATTLE_STDLIB_SHA256`).

### Pinned Identity and Portable Overrides

[`tools/rattle/openrattle.pin`](../tools/rattle/openrattle.pin) is the single source of truth for `source_commit`, `compiler_sha256`, `compiler_stamp`, `stdlib_sha256` and `default_processor`. `compiler_stamp` is what the pinned compiler writes into the header of every file it makes (`rattle <stamp> <kind>`). Proof artifacts with another stamp are refused.

Follow the pinned checkout's `rattle/README.md` to prepare `build/rattle` and the standard library artifacts.

To inspect a checkout and emit a path-free JSON identity manifest:

```bash
RATTLE_HOME=/path/to/openrattle/rattle tools/rattle/identity.py --mode prove
RATTLE_HOME=/path/to/openrattle/rattle tools/rattle/identity.py --mode build
```

To intentionally test a candidate OpenRattle build before updating the pin:

```bash
export RATTLE_HOME=/path/to/openrattle/rattle
export GAUDIUM_OPENRATTLE_COMMIT=<40-hex-commit>
export GAUDIUM_OPENRATTLE_COMPILER_SHA256=<64-hex-sha256>
export GAUDIUM_OPENRATTLE_COMPILER_STAMP=<16-hex-stamp>
export GAUDIUM_OPENRATTLE_STDLIB_SHA256=<64-hex-sha256>
```

The stamp override takes exactly one value. Without it a candidate compiler's proof artifacts are held to the pinned stamp and fail. The other overrides accept comma-separated exact hex digests and still require valid OpenRattle fork markers, clean git state (unless `GAUDIUM_OPENRATTLE_ALLOW_DIRTY=1`), and non-stale standard library artifacts.

## 2. Cargo and Native OpenRattle Builds

- **Cargo build** is the one for development and tests, and the way back from the release. It uses the Rust build's CPU baseline and runtime dispatch, with no OpenRattle installation required. Run `cargo check --locked`, `cargo test --locked`, or `cargo build --release --locked` inside `gaudium/`.
- **Mixed-host OpenRattle build:** Run `tools/rattle/cargo` with `RATTLE_HOME` set:

  ```bash
  RATTLE_HOME=/path/to/openrattle/rattle tools/rattle/cargo check --locked --all-targets --features rattle-trial
  RATTLE_HOME=/path/to/openrattle/rattle tools/rattle/cargo test --locked -p gaudium-base --features rattle-trial --test panic_guard
  ```

  Cargo still compiles the Rust host and keeps its runtime dispatch. The resulting binary also contains OpenRattle-generated code. The reference body used for an `asm fn` can still contain instructions emitted by the pinned OpenRattle compiler.
- **Native OpenRattle build** uses `tools/rattle/native` and compiles the host program with OpenRattle. **The release is this build**, and its link is unproved ([releasing](releasing.md)). See the [native build and runtime prerequisites](reference.md#native-openrattle-prerequisites).

### Native host check

Run the same command locally and on a private CI runner with the [native build prerequisites](reference.md#native-openrattle-prerequisites).

```sh
RATTLE_HOME=/path/to/openrattle/rattle \
  tools/check-native --sdk-source /path/to/G2CFirm-SDK --target-dir /path/to/host-check-output
```

Provision the pinned checkout with its prebuilt compiler at `build/rattle` and standard library under `bazel-bin/library`. The check verifies the checkout, compiler and standard library against [the OpenRattle pin](../tools/rattle/openrattle.pin). A missing or mismatched toolchain stops the check. It ignores the OpenRattle pin overrides used for toolchain development.

With `--sdk-source`, the command builds the SDK libraries from the Git commit in `gaudium/Cargo.toml`. If those libraries are already built, pass `--sdk DIRECTORY` instead. The driver verifies the SDK objects before linking. The native executables and build records go below `--target-dir` in `openrattle/`. The target directory defaults to `CARGO_TARGET_DIR` or `gaudium/target`. Give concurrent runs separate target directories.

The default builds without a crate cache. On a trusted runner, add `--cache DIRECTORY` to keep crate objects between runs and compare the engine byte for byte with a separate `--no-cache` build. Use a cache writable only by trusted builds. A cache miss recompiles the affected crates. Budget roughly five minutes for each clean engine build on a development machine, plus SDK and contract time. The command prints wall time for each phase and the driver reports crate cache hits.

The gate builds the native engine, runs its version and linked decoder checks, and runs the allocator and signals, startup environment, subprocess, panic-guard, checkpoint, and decoder contracts on the CPU. Exit status 0 means all requested checks passed, 1 identifies the failed phase, and 2 means the command-line arguments were invalid. Hosted CI runs `tools/check-native --source-only`, which catches Rust-only Unix process launch extensions outside the shared process boundary and test-only code.

### Unit tests with OpenRattle

`tools/rattle/native test` compiles the inner crates with their `#[cfg(test)]` code and runs their `#[test]` functions. It uses the pinned compiler and the test harness of the same checkout. Cargo and rustc take no part.

```sh
export RATTLE_HOME=/path/to/openrattle/rattle
tools/rattle/native test --sdk /path/to/built/sdk    # all inner crates
tools/rattle/native test files text                  # these need no SDK
```

The crates are `decisions`, `files`, `text`, `both`, `base`, `pictures`, `video` and `card`. The engine crate and the tests in the `tests/` folders are not covered. Before any test starts, the compiler's test list is compared with the `#[test]` functions that the runner finds in the sources by itself: the same qualified names, and for each the same `#[ignore]` and `#[should_panic]`. If they differ, no test of that crate starts. Ignored tests never run here, because some open a card. A `#[should_panic]` test passes when it panics; if it names an expected message, the panic message on standard error must contain those bytes. Each test runs in a process of its own with the crate's folder as its working directory and a limit of 120 seconds. It gets none of the caller's `GAUDIUM_`, `GAUDI_`, `HABANA_` and `HLS_` variables, so `GAUDIUM_TEST_CARDS` cannot reach it. Every crate is compiled from its sources, without the crate cache. The link is unproved, so a pass is a test result and no proof.

[`native_units.json`](../tools/rattle/native_units.json) states what is expected, each entry with its reason:

- `known_failures`: a test that fails, and a text that it prints. It must panic and print that text.
- `left_out`: a `#[test]` in the sources that this build does not contain, for example behind the feature `rattle`.
- `does_not_build`: a crate whose tests the compiler refuses, with the step and a part of the message. The run names it as not covered.

Every difference fails the run: a new failure, a known failure that passes or fails in another way, a disagreement between the compiler's list and the sources, a crate that builds again, and an entry that matches nothing. So does a crate that builds and has no passing test, and a run in which no test passed. Remove an entry in the change that repairs its test.

`tools/check-native --unit-tests` runs the same command after the host contracts. Without that option neither the host check nor hosted CI runs these tests.

### Linting with OpenRattle

`tools/rattle/native lint` runs `rattle lint` across the inner crates (`decisions`, `files`, `text`, `both`, `base`, `pictures`, `video`, `card`), the `engine` crate across all three program feature sets (`release`, `rapid-stage`, `rapid-family`), the three executables (`bins`), and the standalone host contracts (`contracts`). Each crate and binary is checked both without `--tests` and with `--tests` (unless `--no-tests` is passed), and any warning or parse error fails the command.

```sh
export RATTLE_HOME=/path/to/openrattle/rattle
tools/rattle/native lint                  # all 38 passes across crates, binaries and contracts
tools/rattle/native lint engine video     # selected targets only
```

Because `rattle lint` parses staged sources without reading standard-library interfaces or linking foreign objects, `tools/rattle/native lint` verifies the OpenRattle checkout and compiler in `prove` mode and requires neither built Bazel stdlib artifacts nor `--sdk`. `tools/check-native --lint` runs the same command after the host contracts. `rattle lint` is syntax-only and does not replace `RUSTFLAGS=-Dwarnings cargo check --locked --all-targets` for type-checked dead-code warnings.

### How `tools/rattle/cargo` and `tools/rattle/join-cc` Work

1. `tools/rattle/cargo` validates the OpenRattle checkout via `tools/rattle/identity.py --mode build` and builds a content-based cache key covering `gaudium/rattle/rt/{src,proofs,BUILD.bazel,MODULE.bazel}`, `gaudium/rattle/{Cargo.toml,build.rs,src}`, `tools/rattle/*`, the OpenRattle commit, compiler SHA-256, aggregate stdlib SHA-256, Cargo feature (`rattle` vs. `rattle-trial`), and `RATTLE_TABLE_SPACE`.
2. On a cache hit, `tools/rattle/cargo` verifies that stored digests in `state.json` still match the actual on-disk SHA-256s of `gaudium_rt.rto` and `imports.o`. On a miss or mismatch, it recompiles `gaudium/rattle/rt` at `-O3`, writes a newline-delimited `objects.manifest` (whitespace-safe), re-joins each existing binary from its `.unjoined` host image with `tools/rattle/join-cc --again`, and writes `state.json` only after all steps succeed. `--again` reuses a host image only when the binary, its `.unjoined` sibling and the `<binary>.rattle-link.json` of the previous join are all present and the record's `unjoined_sha256` and `output_sha256` match the files. Otherwise it changes nothing and exits with status 3. A new join would write a new record for whatever bytes the host image holds now, so a host image changed after its join must not be joined again. For a refused binary `tools/rattle/cargo` removes the binary, its `.unjoined` sibling and its record, and touches `imports.o`, so that Cargo links it again from its objects. Any other failure of a join stops the build.
3. For each Cargo link step, `tools/rattle/join-cc` runs `cc`, expands `@response_file` arguments in any position to find `-o <output>`, checks whether `<output>` is an ELF file, captures complete `readelf -W -S` output (failing closed on unreadable ELF files, avoiding `pipefail`/SIGPIPE truncation), and if `.rattle.imports` is present moves `<output>` to `<output>.unjoined`, joins via:

   ```text
   rattle link --unproved --table-space <bytes> --crate-name <crate> --image <output>.unjoined --output <output> <objects...>
   ```

   and writes per-executable provenance beside the final binary at `<output>.rattle-link.json` binding `output_sha256`, `unjoined_sha256`, `compiler_sha256`, `table_space_bytes`, object digests, `link_mode`, and `proof_status`.

## 3. Proof Categories and ELF Provenance Must Remain Distinct

**A skipped proof, a library theorem, an unproved mixed-host binary, and a proved standalone verdict binary are distinct artifacts and must never be reported as equivalent.**

| Category | Produced by | Linker / Proof Command | Produces Executable? | Formal Verdict? | `asm fn` Execution |
| --- | --- | --- | --- | --- | --- |
| Plain Rust build | `cargo build` / `cargo test` | System `cc` / `ld` | Yes | No (no OpenRattle) | N/A |
| Mixed-host OpenRattle binary | `tools/rattle/cargo` + `tools/rattle/join-cc` | `rattle link --unproved --image` | Yes | **No** (`unproved_mixed_host_link`) | **Reference body** |
| Skipped-proof standalone binary | `rattle_binary(proved = False)` | `rattle build --unproved` / `link --unproved` | Yes | **No** (`skipped_proof_binary`) | **Reference body** |
| Library theorem | `tools/rattle/prove` (`--mode library`, `rattle_library`) | `rattle contracts` + `theorem` + `typing` | **No** | Library theorem only (`library_theorem_only`) | Proves `Implements` contract; emits no binary |
| Proved standalone verdict binary | `tools/rattle/prove --mode program` or `rattle_binary(proved = True)` | `rattle verdict` | Yes | **Yes** (`proved_verdict_binary`, 0 axioms) | **Verified `x86-64-v3` machine code** (when `processor = "x86-64-v3"`) |
| Proved test target | `tools/rattle/prove --mode test` (`rattle_test`) | `bazel test` on proved `rattle verdict` harness | No (test harness run only) | **Yes** (`proved_test_verdict`, 0 axioms, real test count) | Proved harness + tested crate linked theorem; executes `#[test]` functions |

Note that ELF section headers alone cannot establish linker mode: standalone `rattle verdict` binaries use ordinary `.text` (no `.rattle.*` sections), and `rattle verdict --image` produces joined `.rattle.*` sections just like `rattle link --unproved --image`. `tools/rattle/verify --inspect-binary` therefore reports observed ELF sections separately from per-executable provenance. With `--provenance <binary>.rattle-link.json` it requires a matching `output_sha256`, a known `(link_mode, proof_status)` pair, and an ELF layout and `asm_selection` that the pair allows. It then holds the claim to the files that the build leaves beside the executable:

| Claim | Required beside the executable | Contradicts the claim |
| --- | --- | --- |
| `rattle verdict`, `proved_verdict_binary` | `<binary>.verdict`, byte-identical | `<binary>.unproved`, `<binary>.unjoined`, a `<binary>.verdict.axioms` that lists axioms |
| `rattle build --unproved`, `skipped_proof_binary` | `<binary>.unproved`, byte-identical | `<binary>.verdict`, `<binary>.verdict.axioms`, `<binary>.unjoined` |
| `rattle link --unproved --image`, `unproved_mixed_host_link` | `unjoined_sha256` and `table_space_bytes` in the record; a `<binary>.unjoined`, if present, must match | `<binary>.verdict`, `<binary>.verdict.axioms`, `<binary>.unproved` |

A record alone is never evidence: a proved claim without its `.verdict`, with a `.unproved` copy beside the binary, or with any other pair of mode and status fails closed. The result lists what was checked. It is a consistency check of files on disk, and does not show that the compiler ran or that a proof was checked. Only a build through `tools/rattle/verify` or `tools/rattle/prove` does that.

### Running Proofs (`tools/rattle/prove`)

`tools/rattle/prove` supports three strictly separated modes selected via `--mode library|program|test` or `RATTLE_PROVE_MODE` (default: `library`):

```bash
# Library theorem (`library_theorem_only`, default)
RATTLE_HOME=/path/to/openrattle/rattle \
RATTLE_PROOFS=/path/to/bazel-output-root \
RATTLE_REPO_CACHE=/path/to/bazel-repo-cache \
JOBS=3 \
tools/rattle/prove

# Proved standalone program (`proved_verdict_binary`)
RATTLE_HOME=/path/to/openrattle/rattle \
RATTLE_PROOFS=/path/to/bazel-output-root \
RATTLE_PROVE_DIR=/path/to/workspace \
RATTLE_PROVE_TARGET=//:my_program \
tools/rattle/prove --mode program

# Proved test target (`proved_test_verdict`)
RATTLE_HOME=/path/to/openrattle/rattle \
RATTLE_PROOFS=/path/to/bazel-output-root \
RATTLE_PROVE_DIR=/path/to/workspace \
RATTLE_PROVE_TARGET=//:my_test \
tools/rattle/prove --mode test
```

All three modes pin `--@rattle//bazel:rattle=@rattle//:bootstrapped`, reject `--output_groups=code` and compiler substitution, verify the Bazel build event file, and validate every proof artifact through [`tools/rattle/theorem.py`](../tools/rattle/theorem.py) and [`tools/rattle/verdict.py`](../tools/rattle/verdict.py):

- **Integrity.** Each proof file has the stamp of the accepted compiler (`compiler_stamp` of the pin), the link versions with their own eight-byte checksum, the tail-length footer, the eight-byte checksum over the head's payload (`compiler/encoding/src/file.rt` of the pinned revision), the 16 bytes that tie the head to the interface behind it, and the interface's own SHA-256 over its table and body. A changed, missing or spliced byte in any of these fails closed.
- **Logic list.** No checksum of the file covers the list of the logic's libraries in its head. Its lines are read, an `axiom: NAME` line counts as an axiom, and its SHA-256 is reported. In `library` mode the theorem and typing artifacts must agree (and match Bazel's generated `@rattle//bazel:logic.hashes` when present). In `program` and `test` modes every standalone `.theorem` must match the axiom-free `@rattle//bazel:logic.hashes` under the Bazel `bin` root.
- **Mode separation (fail closed).**
  - `library` (`library_theorem_only`, `bazel build`): requires `<target>.typing` and sibling `<target>.theorem` as two distinct artifacts of one proof (`Rattle-<crate>-crate-link` + `-link-claims` in `.theorem`; `Rattle-<crate>-crate-typing` reading that interface in `.typing`), a sealed link theorem with at least one link claim, zero holes, and zero axioms. Emits no executable and refuses binary or test targets.
  - `program` (`proved_verdict_binary`, `bazel build`): requires the exact published executable in BEP, a byte-identical `<target>.verdict` sibling, no `<target>.unproved` or `<target>.unjoined`, an empty or missing `<target>.verdict.axioms`, and a checked `<target>.theorem` (sealed link theorem for `<crate>`, accepted compiler stamp, matching logic list, zero holes, zero axioms). Reports the executable's SHA-256. Refuses library, test, skipped-proof, and conditional/axiom binaries.
  - `test` (`proved_test_verdict`, `bazel test --nocache_test_results --test_output=all`): requires the generated `rattle_test` runner script (`<target>.sh` invoking `bazel/run_tests.sh`), checks the proved primary harness (`<id>_harness`) and optional IO harness (`<id>_io_harness`, either all-empty when there are no `io` tests or a full proved verdict binary), checks the tested crate's `<crate>.tests.linked-theorem`, rejects both `cachedLocally` and `executionInfo.cachedRemotely`, and binds the BEP `test.log` body to the invocation-private Bazel log output and `.tests.test-list` with at least one passed test and zero failures. Refuses unproved test harnesses, cached runs, post-exit `test.log` mutations, zero-test runs, and non-`rattle_test` scripts.

Reports contain SHA-256 digests computed from the same single read used to parse each artifact, require BEP `digest` and `length` for the primary target output (`typing`, `binary`, or `test_script`) and for any BEP-recorded `.verdict.axioms`, reject forbidden siblings (`.unproved`, `.unjoined`, `.verdict`) whether present on disk or recorded in BEP, bind sibling artifacts via BEP digests, cryptographic proof links, byte identity, or invocation-private test output, and check pre/post stability of workspace sources and Bazel build definitions (`.rt`, `.rs`, `.antt`, `.bzl`, `.bazel`, `BUILD*`, `MODULE.bazel*`, `WORKSPACE*`, `.bazelrc`, `.bazelversion`, skipping only `.git` and workspace-root Bazel convenience symlinks) under `RATTLE_PROVE_DIR`. In `library` mode, all reported claims come from the BEP-digested `.typing` interface and any payload-injected link claims in `.theorem` fail closed. A run emits `status: "passed"` with `proof_kind` and `verified_proof_kind` equal to the requested proof kind only when every essential artifact is invocation-bound (all `library` artifacts are invocation-bound on Bazel 9.4). Bazel writes digests to its build events only for outputs that were asked for. In `program` and `test` mode `prove` therefore adds the aspect in [`tools/rattle/proof_files/`](../tools/rattle/proof_files/), which names the harnesses, verdicts, theorems, test list and logic list behind the target as outputs of the same build. It adds no action to the build and changes none. A file restored from the proof-action cache gets its digest too. When all executed checks pass and the primary target output is BEP-digest-bound, but the build events still lack a digest for a secondary `program` or `test` sibling, `prove` exits `0` with `status: "partial"`, `proof_kind: "partial_<kind>"`, `verified_proof_kind: null`, `produces_executable: false`, a `PARTIAL:` stderr warning, and separate `invocation_bound_artifacts` / `unbound_essential_artifacts` lists; `verify` uses the same partial labeling and stderr warning for `asm_probe_proved` when its `.theorem` lacks a BEP digest. Any check failure or missing primary BEP digest exits non-zero with `status: "failed"`, `proof_kind: null`, and `verified_proof_kind: null`. Callers requiring full invocation binding of every sibling must inspect `status == "passed"` and `verified_proof_kind` rather than exit status alone. Reports always set `certifies_unproved_mixed_host_binary: false` and separate artifact validation from fresh prover execution (`evidence_scope`). These checks guard against accidental drift and concurrent edits, not adversarial local processes with write access to the workspace or outputs. Optional log copies and stdout are flushed before publishing JSON reports so a failed output never leaves a passing report behind. The `proved_claims` count describes link declarations, which can include compiler-generated obligations; it does not count manually authored invariants. The payload's encoded proof layers are not decoded: the compiler checked them when it wrote the file, and this tool checks that the bytes are the ones it wrote.

### Reusing proof actions across checkouts

Use the same private, writable `RATTLE_PROOFS` directory outside the checkout for each worktree on a host. Relative paths resolve from the directory where you invoke `prove`. Bazel keeps a separate output base per workspace and shares successful build and proof actions in `$RATTLE_PROOFS/proof-actions` by the content of their inputs, tools and commands across `library`, `program` and `test` modes (while `test` mode keeps `--nocache_test_results` so tests always execute fresh). This includes unchanged standard library proofs. Only share the directory with trusted builds. `RATTLE_REPO_CACHE` is separate and holds downloaded dependencies.

Every run still checks the OpenRattle identity and reads its own build events and proof files. On a fresh checkout the build events include the theorem action as well as the target outputs. Bazel restores intermediate files so the wrapper can check every required artifact. To check reuse, run the same target in two fresh checkouts with distinct `RATTLE_PROVE_REPORT` paths. Look for `disk cache hit` in the second log and compare the reports' artifact digests (`typing_sha256`/`theorem_sha256`, `binary_sha256`/`verdict_sha256`, or `harness.binary_sha256`/`tested_crate_theorem_sha256`).

`prove` prints the path of its private log under `$RATTLE_PROOFS/logs/`. Only that log supplies the open-goal count. The wrapper removes its temporary build event file on exit. An optional `prove LOG` destination receives a copy after verification, including on failure. If concurrent runs name the same regular file, the last copy wins and both private logs remain. `verify --prove-gaudium-rt` reports the private log path on stderr.

The [Bazel cache settings](../tools/rattle/proof-cache.bazelrc) target 12 GiB per action cache. Bazel starts garbage collection after 30 seconds of server idle time. The cache can temporarily exceed that target. The threshold excludes workspace output bases, downloaded dependencies and retained logs. Use a new root for a cold run. `verify` uses the same settings under `<bazel-root>/asm-fixture/proof-actions` and, with `--prove-gaudium-rt`, a separate cache under `<bazel-root>/gaudium-rt/proof-actions`.

## 4. Isolated Assembly vs. Reference Qualification (`tools/rattle/verify`)

[`tools/rattle/asm_fixture/`](../tools/rattle/asm_fixture/) is a tiny, independent, test-only fixture (`sum_bias_u32(lhs: u32, rhs: u32) -> u32`) that is never built into production Gaudium. Run [`tools/rattle/verify`](../tools/rattle/verify) offline on CPU:

```bash
RATTLE_HOME=/path/to/openrattle/rattle \
tools/rattle/verify \
  --bazel-root /path/to/separate-bazel-root \
  --repo-cache /path/to/bazel-repo-cache \
  --jobs 3
```

`tools/rattle/verify` checks six distinct items using Bazel BEP evidence, run-time evidence of the executed body, and mutation diagnosis.

**Which body runs is measured, not read off a disassembly.** A disassembly can show that the assembly body exists and is reachable, but a wrapper may reach it only for inputs that the fixture never passes. So for each of the three executables the tool requires that the fixture's constant `0x1357_2468` is in the file exactly once, in one instruction of one straight-line body. That body must be exactly the spec's nine instructions (`verified_x86_64_v3_asm`) or a scalar `add`/`lea` body with none of the spec's vector instructions (`reference`). It then replaces the constant in a private copy and runs the copy on the same four fixture vectors. The body counts as executed only if all four output lines move to the replaced constant. A body that no vector enters (`unknown_body_not_executed`), that only some enter (`unknown_ambiguous_dispatch`), a second place that holds the constant (`unknown_ambiguous_bias_sites`) and a body of any other shape all fail closed, with the observed outputs in the message. The evidence covers these four vectors and this fixture only.

1. **`library_theorem_only` (`//:asm_probe_lib`)** checks the exact typing artifact and sealed crate link theorem. The assembly-only fixture has zero separate link-claim declarations. The compiler must still check the assembly proof, with zero open goals and zero axioms.
2. **`proved_verdict_binary` (`//:asm_probe_proved`)**: requires a `.verdict` byte-identical to the published binary and no `.unproved` beside it, zero axioms in `.theorem` and `.verdict.axioms`, a `.theorem` with the accepted compiler's stamp and the same logic list as the checked library of item 1, matching runtime outputs, and run-time evidence that every fixture vector executes the exact `x86-64-v3` AVX2 body (`mov $0x13572468, %ecx` -> `vmovd` x3 -> `vpaddd %ymm` x2 -> `vmovd` -> `vzeroupper` -> `ret`).
3. **`skipped_proof_binary` (`//:asm_probe_unproved`)**: requires a `.unproved` byte-identical to the published binary and no `.verdict` beside it, matching runtime outputs, and run-time evidence that every fixture vector executes the scalar reference body.
4. **`unproved_mixed_host_link` (`mixed/host.c` + `tools/rattle/join-cc`)**: builds in a unique subdirectory under `--work-dir` (never overwriting caller directories), passes objects via whitespace-safe `RATTLE_OBJECTS_FILE`, checks per-executable provenance (`<bin>.rattle-link.json`), confirms matching runtime output, and requires the same run-time evidence that every fixture vector executes the scalar reference body.
5. **`negative_proof_control` (`//negative/control:neg_control`)**: positive control must pass cleanly.
6. **`negative_proof_mutation` (`//negative/mismatch:neg_mismatch`)**: identical crate with a 1-bit constant mutation (`0x1357_2468` -> `0x1357_2469`); must fail specifically on a `RattleTheorem` action with proof-obligation diagnostics (syntax errors, missing imports, `RattleContracts` errors, and OOM/signals are rejected).

To inspect any existing ELF binary with matching per-executable provenance:

```bash
tools/rattle/verify --inspect-binary /path/to/binary --provenance /path/to/binary.rattle-link.json
```

## 5. Preserved Boundaries

- **Panic guards and `rattle-trial`**: Unchanged; `gaudium/both/src/panic_guard.rs` and `rattle-trial` remain intact.
- **No device or serving semantic changes**: These wrappers and fixtures operate offline on CPU and do not alter model math, kernel execution, or default serving builds.
