# OpenRattle Host Builds, Link Modes, and Proof Boundaries

Gaudium builds and runs by default with ordinary Cargo and Rust. Optional host components written in OpenRattle (`gaudium/rattle/rt`) are enabled via `tools/rattle/cargo` and proved separately via `tools/rattle/prove`.

This document specifies:

1. How Gaudium pins and verifies the **OpenRattle** fork (no fallback to legacy/upstream Rattle, previous packages, or implicit `PATH` installs).
2. What each build, link, and proof mode establishes — and why they must never be conflated.
3. What executes for an `asm fn` in the mixed-host link path versus a proved standalone verdict binary.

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

[`tools/rattle/openrattle.pin`](../tools/rattle/openrattle.pin) is the single source of truth for `source_commit`, `compiler_sha256`, `stdlib_sha256` and `default_processor`.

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
export GAUDIUM_OPENRATTLE_STDLIB_SHA256=<64-hex-sha256>
```

Overrides accept comma-separated exact hex digests and still require valid OpenRattle fork markers, clean git state (unless `GAUDIUM_OPENRATTLE_ALLOW_DIRTY=1`), and non-stale standard library artifacts.

## 2. Cargo and Native OpenRattle Builds

- **Ordinary Cargo build (default)** uses the Rust build's CPU baseline and runtime dispatch, with no OpenRattle installation required. Run `cargo check --locked`, `cargo test --locked`, or `cargo build --release --locked` inside `gaudium/`.
- **Mixed-host OpenRattle build:** Run `tools/rattle/cargo` with `RATTLE_HOME` set:

  ```bash
  RATTLE_HOME=/path/to/openrattle/rattle tools/rattle/cargo check --locked --all-targets --features rattle-trial
  RATTLE_HOME=/path/to/openrattle/rattle tools/rattle/cargo test --locked -p gaudium-base --features rattle-trial --test panic_guard
  ```

  Cargo still compiles the Rust host and keeps its runtime dispatch. The resulting binary also contains OpenRattle-generated code. The reference body used for an `asm fn` can still contain instructions emitted by the pinned OpenRattle compiler.
- **Native OpenRattle build** uses `tools/rattle/native` and compiles the host program with OpenRattle. See the [native build and runtime prerequisites](reference.md#native-openrattle-prerequisites).

### How `tools/rattle/cargo` and `tools/rattle/join-cc` Work

1. `tools/rattle/cargo` validates the OpenRattle checkout via `tools/rattle/identity.py --mode build` and builds a content-based cache key covering `gaudium/rattle/rt/{src,proofs,BUILD.bazel,MODULE.bazel}`, `gaudium/rattle/{Cargo.toml,build.rs,src}`, `tools/rattle/*`, the OpenRattle commit, compiler SHA-256, aggregate stdlib SHA-256, Cargo feature (`rattle` vs. `rattle-trial`), and `RATTLE_TABLE_SPACE`.
2. On a cache hit, `tools/rattle/cargo` verifies that stored digests in `state.json` still match the actual on-disk SHA-256s of `gaudium_rt.rto` and `imports.o`. On a miss or mismatch, it recompiles `gaudium/rattle/rt` at `-O3`, writes a newline-delimited `objects.manifest` (whitespace-safe), re-joins existing binaries that still have `.unjoined` siblings, removes any stale binary whose `.unjoined` sibling is missing (and touches `imports.o` to force Cargo to relink it), and writes `state.json` only after all steps succeed.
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
| Library theorem | `tools/rattle/prove` (`rattle_library`) | `rattle contracts` + `theorem` + `typing` | **No** | Library theorem only (`library_theorem_only`) | Proves `Implements` contract; emits no binary |
| Proved standalone verdict binary | `rattle_binary(proved = True)` | `rattle verdict --processor x86-64-v3` | Yes | **Yes** (`proved_verdict_binary`, 0 axioms) | **Verified `x86-64-v3` machine code** |

Note that ELF section headers alone cannot establish linker mode: standalone `rattle verdict` binaries use ordinary `.text` (no `.rattle.*` sections), and `rattle verdict --image` produces joined `.rattle.*` sections just like `rattle link --unproved --image`. `tools/rattle/verify --inspect-binary` therefore reports observed ELF sections separately from per-executable provenance and requires a matching `output_sha256` in `--provenance <binary>.rattle-link.json` before reporting a definitive link mode.

### Running Library Proofs (`tools/rattle/prove`)

```bash
RATTLE_HOME=/path/to/openrattle/rattle \
RATTLE_PROOFS=/path/to/bazel-output-root \
RATTLE_REPO_CACHE=/path/to/bazel-repo-cache \
JOBS=3 \
tools/rattle/prove
```

`tools/rattle/prove` pins `--@rattle//bazel:rattle=@rattle//:bootstrapped` and uses the Bazel build event file to find the requested target’s `<crate>.typing` and sibling `<crate>.theorem`. It checks the sealed link theorem and counts declarations in `Rattle-<crate>-crate-link-claims`, including numbered pieces. It rejects holes, axioms and missing target evidence. Reports contain SHA-256 digests of the inputs and artifacts. The count describes link declarations, which can include compiler-generated obligations. It does not count manually authored invariants.

## 4. Isolated Assembly vs. Reference Qualification (`tools/rattle/verify`)

[`tools/rattle/asm_fixture/`](../tools/rattle/asm_fixture/) is a tiny, independent, test-only fixture (`sum_bias_u32(lhs: u32, rhs: u32) -> u32`) that is never built into production Gaudium. Run [`tools/rattle/verify`](../tools/rattle/verify) offline on CPU:

```bash
RATTLE_HOME=/path/to/openrattle/rattle \
tools/rattle/verify \
  --bazel-root /path/to/separate-bazel-root \
  --repo-cache /path/to/bazel-repo-cache \
  --jobs 3
```

`tools/rattle/verify` checks six distinct items using Bazel BEP evidence, reachability-checked disassembly, and mutation diagnosis:

1. **`library_theorem_only` (`//:asm_probe_lib`)** checks the exact typing artifact and sealed crate link theorem. The assembly-only fixture has zero separate link-claim declarations. The compiler must still check the assembly proof, with zero open goals and zero axioms.
2. **`proved_verdict_binary` (`//:asm_probe_proved`)**: verifies `.verdict` SHA-256 matches the published binary, `.theorem` and `.verdict.axioms` have zero axioms, disassembly reachable from `main` executes the exact ordered `x86-64-v3` AVX2 sequence (`mov $0x13572468, %ecx` -> `vmovd` x3 -> `vpaddd %ymm` x2 -> `vmovd` -> `vzeroupper` -> `ret`) inside a single reachable function, and runtime outputs match.
3. **`skipped_proof_binary` (`//:asm_probe_unproved`)**: verifies `.unproved` matches the published binary (no `.verdict`), reachable disassembly has positive scalar reference evidence (no AVX2 spec instructions), and runtime outputs match.
4. **`unproved_mixed_host_link` (`mixed/host.c` + `tools/rattle/join-cc`)**: builds in a unique subdirectory under `--work-dir` (never overwriting caller directories), passes objects via whitespace-safe `RATTLE_OBJECTS_FILE`, checks per-executable provenance (`<bin>.rattle-link.json`), confirms reachable disassembly executes the scalar reference body, and confirms matching runtime output.
5. **`negative_proof_control` (`//negative/control:neg_control`)**: positive control must pass cleanly.
6. **`negative_proof_mutation` (`//negative/mismatch:neg_mismatch`)**: identical crate with a 1-bit constant mutation (`0x1357_2468` -> `0x1357_2469`); must fail specifically on a `RattleTheorem` action with proof-obligation diagnostics (syntax errors, missing imports, `RattleContracts` errors, and OOM/signals are rejected).

To inspect any existing ELF binary with matching per-executable provenance:

```bash
tools/rattle/verify --inspect-binary /path/to/binary --provenance /path/to/binary.rattle-link.json
```

## 5. Preserved Boundaries

- **Panic guards and `rattle-trial`**: Unchanged; `gaudium/both/src/panic_guard.rs` and `rattle-trial` remain intact.
- **RustyBends**: Paused and untouched; OpenRattle host checks do not alter `.bend` files, Lean proofs, or `gaudium/rusty-bends.lock`.
- **No device or serving semantic changes**: These wrappers and fixtures operate offline on CPU and do not alter model math, kernel execution, or default serving builds.
