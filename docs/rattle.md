# OpenRattle Host Builds, Link Modes, and Proof Boundaries

Gaudium builds and runs by default with ordinary Cargo and Rust. Optional host components written in OpenRattle (`gaudium/rattle/rt`) are enabled via `tools/rattle/cargo` and proved separately via `tools/rattle/prove`.

This document specifies:

1. How Gaudium pins and verifies the **OpenRattle** fork (no fallback to upstream/old Rattle or implicit `PATH` installs).
2. What each build, link, and proof mode actually establishes — and why they must never be conflated.
3. What executes for an `asm fn` in the currently shipped mixed-host link path versus a proved standalone verdict binary.

## 1. Required Fork and Toolchain Identity

Gaudium requires the **OpenRattle** community fork (`https://github.com/openrattleorg/rattle`). Both `tools/rattle/cargo` and `tools/rattle/prove` fail closed if:

- `RATTLE_HOME` is unset or empty (there is no fallback to `rattle` on `PATH` or `/usr/local/lib/rattle`),
- `RATTLE_HOME` does not point to the `rattle/` directory of an OpenRattle checkout (checked via OpenRattle's fork markers in `../NOTICE`, `../FORK-CHANGES.yaml`, `README.md`, and `MODULE.bazel`),
- the checkout git commit does not match the pinned commit in [`tools/rattle/openrattle.pin`](../tools/rattle/openrattle.pin) (or an explicit override),
- tracked files in the OpenRattle checkout are modified (unless explicitly acknowledged with `GAUDIUM_OPENRATTLE_ALLOW_DIRTY=1`),
- `$RATTLE_HOME/build/rattle` is missing, fails `--print target-list`, or does not match the pinned SHA-256 (or an explicit override), or
- (for `tools/rattle/cargo`) any built standard library artifact (`core`, `os`, `access`, `heap`, `global`, `alloc`, `std`; `.rti`, `.rtc`, `.rtg`, `.rtb`, `.rto`) under `$RATTLE_HOME/bazel-bin/library/` is missing, empty, or older than `build/rattle`.

### Pinned Identity and Portable Overrides

The pinned fork commit and compiler SHA-256 live in [`tools/rattle/openrattle.pin`](../tools/rattle/openrattle.pin).

To inspect your checkout and emit a reproducible JSON identity manifest (compiler SHA-256, source commit, standard library digests, Gaudium Rattle source digests, wrapper digests, and host CPU feature readiness):

```bash
RATTLE_HOME=/path/to/openrattle/rattle tools/rattle/identity.py --mode build
```

When intentionally testing a newer OpenRattle commit or a locally rebuilt compiler binary from the OpenRattle fork, pass explicit overrides rather than disabling verification:

```bash
export RATTLE_HOME=/path/to/openrattle/rattle
export GAUDIUM_OPENRATTLE_COMMIT=<40-hex-commit>
export GAUDIUM_OPENRATTLE_COMPILER_SHA256=<64-hex-sha256>
```

Both overrides accept a comma-separated allowlist of exact hex digests and still require valid OpenRattle fork markers, clean git state (unless `GAUDIUM_OPENRATTLE_ALLOW_DIRTY=1`), and fresh standard library artifacts.

## 2. Normal Cargo vs. Mixed-Host OpenRattle Builds

- **Ordinary Cargo build (default):** Run `cargo check --locked`, `cargo test --locked`, or `cargo build --release --locked` inside `gaudium/` with no OpenRattle installation required.
- **Mixed-host OpenRattle build:** Run `tools/rattle/cargo` with `RATTLE_HOME` set:

  ```bash
  RATTLE_HOME=/path/to/openrattle/rattle tools/rattle/cargo check --locked --all-targets --features rattle-trial
  RATTLE_HOME=/path/to/openrattle/rattle tools/rattle/cargo test --locked -p gaudium-base --features rattle-trial --test panic_guard
  ```

### How `tools/rattle/cargo` and `tools/rattle/join-cc` Work

1. `tools/rattle/cargo` verifies the OpenRattle checkout via `tools/rattle/identity.py --mode build` and computes a content-based cache key over `gaudium/rattle/rt/src`, `gaudium/rattle/rt/BUILD.bazel`, `tools/rattle/*`, the OpenRattle commit, compiler SHA-256, all standard library `.rti`/`.rtc`/`.rtg`/`.rtb`/`.rto` digests, and the active Cargo feature (`rattle` vs. `rattle-trial`).
2. When inputs change or outputs are missing, it compiles `gaudium/rattle/rt` at `-O3` (`rattle bodies` -> `rattle object -O3` -> `rattle imports`), writes `build-identity.json` alongside the artifacts, and re-joins any previously built binaries whose Rust side Cargo considers up to date. The cache marker (`state`) is written only after compilation and re-joining succeed.
3. For each Cargo link step, `tools/rattle/join-cc` runs `cc`, inspects `-o <output>` (including `@response_file` arguments in any position), checks whether the linked ELF binary contains a `.rattle.imports` section, and if so moves it to `<output>.unjoined` and joins the compiled Rattle objects via:

   ```text
   rattle link --unproved --table-space 4194304 --crate-name gaudium_rt --image <output>.unjoined --output <output> <objects...>
   ```

4. Plain host binaries, build scripts, and proc-macros without `.rattle.imports` pass through untouched. On a join failure, `join-cc` fails closed and never leaves a silently unjoined executable at `<output>`.

## 3. Proof Categories Must Remain Distinct

**A skipped proof, a library theorem, an unproved mixed-host binary, and a proved standalone verdict binary are four different artifacts and must never be reported as equivalent.**

| Category | Produced by | Linker / Proof Command | Produces Executable? | Formal Verdict? | `asm fn` Execution |
| --- | --- | --- | --- | --- | --- |
| Plain Rust build | `cargo build` / `cargo test` | System `cc` / `ld` | Yes | No (no OpenRattle) | N/A |
| Mixed-host OpenRattle binary | `tools/rattle/cargo` + `tools/rattle/join-cc` | `rattle link --unproved --image` | Yes | **No** (`unproved_mixed_host_link`) | **Reference body** |
| Skipped-proof standalone binary | `rattle_binary(proved = False)` | `rattle build --unproved` / `link --unproved` | Yes | **No** (`skipped_proof_binary`) | **Reference body** |
| Library theorem | `tools/rattle/prove` (`rattle_library`) | `rattle contracts` + `theorem` + `typing` | **No** | Library theorem only (`library_theorem_only`) | Proves `Implements` contract; emits no binary |
| Proved standalone verdict binary | `rattle_binary(proved = True)` | `rattle verdict --processor x86-64-v3` | Yes | **Yes** (`proved_verdict_binary`, 0 axioms) | **Verified `x86-64-v3` machine code** |

### Running Library Proofs (`tools/rattle/prove`)

```bash
RATTLE_HOME=/path/to/openrattle/rattle \
RATTLE_PROOFS=/path/to/bazel-output-root \
RATTLE_REPO_CACHE=/path/to/bazel-repo-cache \
JOBS=3 \
tools/rattle/prove
```

`tools/rattle/prove` verifies the OpenRattle checkout first, runs Bazel against `gaudium/rattle/rt` (`//:gaudium_rt`), and fails closed if Bazel exits non-zero, reports open goals, fails to emit non-empty `.typing` and `.theorem` files, has zero proved claims, or introduces unexpected axioms. Its output explicitly labels the result `proof_kind=library_theorem_only`.

## 4. Isolated Assembly vs. Reference Qualification (`tools/rattle/verify`)

Because the currently shipped mixed-host link uses `rattle link --unproved --image`, any `asm fn` in a mixed-host binary executes its **Rattle reference body**, not its verified `for "x86-64-v3"` assembly body. Only a proved `rattle verdict` binary emits and executes the verified `x86-64-v3` assembly code.

[`tools/rattle/asm_fixture/`](../tools/rattle/asm_fixture/) is a tiny, isolated, test-only fixture (`add_delta_u32(dst: &mut [u32], delta: u32)`) that is never built into production Gaudium. Run [`tools/rattle/verify`](../tools/rattle/verify) to check all five distinct cases offline on CPU:

```bash
RATTLE_HOME=/path/to/openrattle/rattle \
tools/rattle/verify \
  --bazel-root /path/to/separate-bazel-root \
  --repo-cache /path/to/bazel-repo-cache \
  --jobs 3
```

`tools/rattle/verify` proves and checks:

1. **`library_theorem_only` (`//:asm_probe_lib`)**: checks the AnTT proof of both the reference loop and the AVX2 `Implements` obligation (`0 open goals`, `0 axioms`), producing no executable.
2. **`proved_verdict_binary` (`//:asm_probe_proved`)**: builds via `rattle verdict` (`processor = "x86-64-v3"`), inspects `objdump -d` to confirm `add_delta_u32` contains the verified AVX2 sequence (`vpbroadcastd`, `vpaddd` on `%ymm`, `vzeroupper`), and runs it on 0-, 3-, 8-, and 19-element wraparound test vectors.
3. **`skipped_proof_binary` (`//:asm_probe_unproved`)**: builds with `proved = False`, inspects `objdump -d` to confirm the AVX2 sequence is absent (reference body compiled), and confirms identical runtime output.
4. **`unproved_mixed_host_link` (`mixed/host.c` + `tools/rattle/join-cc`)**: compiles the exact same `asm_probe_lib` through `rattle bodies` -> `object -O3` -> `imports` and joins it to `host.c` via `tools/rattle/join-cc` (`rattle link --unproved --image`), confirms `.unjoined` carries `.rattle.imports`, confirms the joined binary executes the reference body (AVX2 sequence absent), and confirms identical runtime output.
5. **`negative_proof_fixture` (`//negative:bad_asm_probe`)**: builds an isolated `asm fn` whose assembly intentionally disagrees with its contract and verifies that proof checking fails closed.

You can also inspect any existing linked Gaudium binary's link mode directly:

```bash
tools/rattle/verify --inspect-binary /path/to/binary --build-identity /path/to/build-identity.json
```

## 5. Preserved Boundaries

- **Panic guards and `rattle-trial`**: Unchanged; `gaudium/both/src/panic_guard.rs` and `rattle-trial` remain intact.
- **RustyBends**: Paused and untouched; OpenRattle host checks do not alter `.bend` files, Lean proofs, or `gaudium/rusty-bends.lock`.
- **No device or serving semantic changes**: These wrappers and fixtures operate entirely offline on CPU and do not change model math, kernel execution, or default serving builds.
