# Gaudium reference: command line and environment

Use `gaudium --help` for the command overview and `gaudium <command> --help` for the
options and defaults for one task.

```sh
gaudium run --model "$CHECKPOINT" --kernels "$KERNELS" --prompt "Write a short greeting."
gaudium serve --model "local=$CHECKPOINT" --kernels "$KERNELS" --host 127.0.0.1
gaudium embed --model "$EMBEDDING_CHECKPOINT" --kernels "$KERNELS" --prompt "First text" --prompt "Second text"
gaudium inspect "$CHECKPOINT"
```

Place global options before the command. Task options accept `--option value` or
`--option=value`. Use the second form for an option-shaped path, such as
`--model=--checkpoint`. Text passed through `--prompt` or `--system` may spell a
command or flag. Task commands reject missing values and repeated single-value
options. Where an option accepts `id=value`, set it once per alias.

The legacy entry points `--generate`, `--serve`, `--embed` and `--inspect-model`
remain available for scripts. Direct loads use the existing family-specific
coefficient selectors, such as `--q3-direct <H6>` or `--g4-direct <H6>`. The common
`--h6` selector for these task commands is part of the checkpoint-based Direct
selection change. [Direct selection tracking issue](https://github.com/Josephur/Gaudium/issues/787)

The full reference below is the text `gaudium --help-all` prints. The reference
test in `gaudium/tests/reference_docs.rs` checks the following.

- The reference covers the flags and environment variables read by the engine.
- The test-only variables appear in the last section of this page.
- The full reference matches the output of the binary.

When adding a flag or variable, update the help in `gaudium/src/cli/usage.rs` or
`usage_generate.rs`. From `gaudium/`, run
`GAUDIUM_UPDATE_REFERENCE=1 cargo test --locked --test reference_docs` to refresh this page.

## Native OpenRattle prerequisites

Every `tools/rattle/native` target requires Linux **x86-64-v3** to build and run. The processor
and OS must provide the full feature level, including AVX2, BMI1, BMI2 and FMA with OS support
for AVX/YMM state. The pinned compiler can use these instructions in ordinary code and in the
standard library, before any assembly dispatch checks. Those checks still select the
implementations of individual operations. A native executable can fault with `SIGILL` at
startup on an incompatible host.

Set `RATTLE_HOME` to the verified checkout's `rattle/` directory with its built compiler and
standard library. Install Python 3, a system C compiler and linker (`CC` defaults to `cc`),
and the host libc development files. The `gaudium`, `host-check`, `process-check` and
`decoder-check` targets also check the Linux process ABI against the build host's headers and
need Linux 5.4 or later at runtime. The `gaudium` target also needs Python 3.11 or newer and the
SDK inputs described below.
[OpenRattle installation and identity](rattle.md#1-required-fork-and-toolchain-identity)

The driver's help and build output show the CPU requirement. When taking a binary to another
host, check `processor` in its adjacent JSON build record and use a Linux host with that feature
level and compatible dynamic loader and libraries for the linked executable. On glibc hosts
where `ld.so --help` lists hardware capability directories, look for `x86-64-v3 (supported,
searched)`. Check each destination host independently, including for cached builds.

### Native build cache

The native driver keeps the outputs of each crate in `$CARGO_TARGET_DIR/openrattle/crates-v1` (by default `gaudium/target/openrattle/crates-v1`). To reuse them across checkouts, give each checkout its own target directory and the same private folder with `--cache DIR`. The executable then stays with its checkout. Do not share one target directory, because the last build replaces the executable of the others.

A crate is reused only when the processor target, the compiler, the standard library, the SDK, the driver, the options and the sources of this crate and of every crate before it are the same. The compiler reads a private copy of the hashed sources without the caller's environment, so an input missing from the digest stops the build. Each hit is checked after it is copied, and a missing or damaged set is rebuilt. New sets are stored only after the link and a second check of all inputs. A change to the CLI alone reuses the engine library.

The cache holds at most four sets per crate and 2 GiB in total. Each successful build removes the sets used longest ago and what a killed build left. Running builds keep their own copies. Use a folder that only you can write. Checksums detect damage but cannot authenticate a cache from an untrusted builder.

The driver always rechecks the toolchain, runs the applicable host ABI and SDK checks, assembles the host inputs and links the executable. Add `--no-cache` to any `tools/rattle/native` command to bypass both cache reads and writes. Compare the executable and its JSON record with a cached build before using a new recipe.

## Native engine and CLI

Build the three host libraries with the [G2CFirm SDK](https://github.com/Josephur/G2CFirm-SDK) and the same pinned OpenRattle checkout as the engine.

From the project root, set `RATTLE_HOME` to the pinned compiler checkout and `SDK_SOURCE` to the matching SDK checkout. The SDK output directory must be new.

```sh
work=$(mktemp -d)
python3 -B "$SDK_SOURCE/scripts/openrattle_sdk.py" "$work/sdk"
engine=$(tools/rattle/native gaudium --sdk "$work/sdk")
"$engine" --help
"$engine"
checkpoint=$(tools/rattle/native checkpoint)
tools/rattle/check-checkpoint "$checkpoint" "$engine"
decoder=$(tools/rattle/native decoder-check)
"$decoder" --engine "$engine"
```

This command builds the engine library and CLI from the production modules. It links the SDK host adapter and the assembly for process launch, streaming uploads, incremental CRC32C, W4 packing, CPU feature checks, image resizing and vision matrix products. The build rejects an SDK with a different source digest, compiler, standard library or library object set. Its private copy includes only the required objects and interfaces. The JSON record beside the executable identifies the toolchain, inputs, build recipe, executable and decoder table budget. A change to the CLI alone reuses the cached engine library.

The decoder check runs the engine's own child entry point under its normal limits and compares decoded H.264 and HEVC pixels. These commands need no accelerator. The executable uses an unproved native link. Proofs for selected decisions do not cover assembly, the complete host image, device execution or firmware. Keep the ordinary release for serving until matched device qualification is complete.

## Native checkpoint tool

With `RATTLE_HOME` pointing to the pinned OpenRattle source checkout, run `tools/rattle/native checkpoint` at the repository root. The last line names the binary. The driver compiles the shared files, text, token-ID parsing and frozen decision sources directly with OpenRattle. It uses the system C linker for the host image and writes a JSON build record beside the executable. Cargo and a device installation are unnecessary for this tool.

```sh
checkpoint=$(tools/rattle/native checkpoint)
"$checkpoint" inspect /path/to/checkpoint
"$checkpoint" inspect /path/to/shard.safetensors
"$checkpoint" tokenize /path/to/checkpoint 'A short prompt'
"$checkpoint" detokenize /path/to/checkpoint '42, 93'
```

`inspect` lists SafeTensors names, types, shapes and byte counts in name order. It reads headers and checks file identity. Payload contents, architecture support, memory admission and generation are outside its scope. `tokenize` and `detokenize` accept directory tokenizers and also accept the spellings `--tokenize` and `--detokenize`. Use the main engine for GGUF metadata and full model inspection.

This host image is linked with `--unproved`. To compare tokenization with a Cargo-built engine and check indexed, malformed and truncated SafeTensors files, run `tools/rattle/check-checkpoint "$checkpoint" /path/to/gaudium`. The comparison creates synthetic files locally and needs no checkpoint or accelerator.

## Host allocator and signal checks

Use `cargo test --locked -p gaudium-pictures --test host_contract` in `gaudium/` for the Rust build. For the native OpenRattle build, run these commands from the project root.

```sh
host_check=$(tools/rattle/native host-check)
"$host_check"
```

Both programs check heap ownership and reallocation across nested scopes, independent per-thread counts, PDF extraction and memory limits, and shutdown signals. Run the signal checks in their own process. The native build uses OpenRattle’s heap for allocation and for the meter’s private table. It compiles the media modules without the accelerator SDK. This is an unproved host test. It does not exercise panic recovery, device shutdown or firmware.

## Host subprocess checks

At the project root, set `RATTLE_HOME` and follow the [native build prerequisites](#native-openrattle-prerequisites).

```sh
process_check=$(tools/rattle/native process-check)
"$process_check"
```

Run the same child socket, environment, two-pipe capture, error and reaping tests in
`gaudium/` with `cargo test --locked -p gaudium-both --test process_contract`. Cargo uses
the Rust process library. The native build checks the Linux ABI against the build host's
headers and uses a small x86-64 assembly routine for launch. The tests run offline without
opening a queue or a device.

The native launcher requires Linux 5.4 or later. It uses `clone3` and falls back to `clone`
when the kernel returns `EINVAL`, `ENOSYS` or `EPERM`. The fallback resets caught signal
handlers before running the program. Both paths obtain the child PID and its process
descriptor together. In addition to pipes and redirection copies the parent needs one free
descriptor. The launch fails with `EMFILE` if that descriptor is unavailable. An executable
lookup uses the child's `PATH`. A failed attempt releases its process descriptor. Redirecting
a stream does not leave its owned source open at the original descriptor after exec unless
the caller grants it with `inherit_fd`. The parent keeps its own descriptor flags.

Signals and waits use the process descriptor so reuse of a numeric PID cannot redirect them.
`Child::kill` sends SIGKILL and succeeds if the child is already reaped.
`Child::terminate` sends SIGTERM regardless of the child's handlers and returns `ESRCH`
after reaping. A wait returns `ECHILD` once another owner has reaped the child.
The launching thread waits for a queue waiter to arm its parent-death signal and complete
the exec handoff. The native fixtures exercise a full descriptor table, automatic reaping,
closed streams, inherited signals, both launch paths and repeated failed lookups.

A child inherits the launching thread's signal mask and starts with the default action for SIGPIPE.
For a queue waiter both launchers also unblock SIGTERM and restore its default action, so that its
owner's stop and the parent-death signal always end it. Both builds check that a child is asked to
stop only once it handles SIGTERM and then ends by its own handler, and that direct termination stops
reaching it once reaped. Whether a child is still there is asked of the kernel through its handle,
which takes no descriptor and no procfs. A child counts as there until its last thread has ended.

Captured helper output is limited to 16 MiB per stream in the native backend. A read failure or overflow stops and reaps the child. Worker sockets and redirected files do not use these capture buffers. The host link and process operations are outside the proof scope.

## Host transfer checks

Run `cargo test --locked -p gaudium-card --test stream_contract` in `gaudium/` to check the Rust intrinsics. For the native OpenRattle build, follow the [native build prerequisites](#native-openrattle-prerequisites) and run the following at the project root.

```sh
stream_check=$(tools/rattle/native stream-check)
"$stream_check"
```

Both builds exercise the same copy routine on disjoint buffers around the 16 KiB cutoff, on all 4,096 source and destination alignments modulo 64, and on large transfers. The native build uses an assembly loop for whole lines. The guard bytes check for writes outside the destination. These are unproved host checks and do not measure DMA or device throughput.

## Isolated video decoder checks

Run `cargo test --locked -p gaudium-video --features test-support --test decoder_process` from `gaudium/`. To run the same checks with native OpenRattle, use the repository root.

```sh
decoder_check=$(tools/rattle/native decoder-check)
"$decoder_check"
```

The decoder runs in a child with a fixed data limit plus its frame budget. OpenRattle counts its generic code tables against this limit at startup. The decoder check reserves 16 MiB for those tables and leaves the sandbox limits intact. It exercises valid and damaged video, cancellation, descriptor isolation and termination on excess memory use. The test-only child commands are confined to this contract. The native link is unproved.

## Rapid experiment commands

See [Rapid](rapid.md) for examples, safety checks and results. Use `tools/rapid COMMAND --help` for details. `plan` is offline. Only `run` without `--prepare-only` requests a grant.

| Command | Arguments and options |
|---|---|
| `scope` | Prints what Rapid is good at, what works only with limits, what it is not good at and what it cannot show. The same text opens [the guide](rapid.md#what-rapid-can-and-cannot-do). |
| `plan`, `run` | Choose `prefill`, `decode` or `both`. Set `--model nano\|flash`, `--cards 1..8`, `--kv bf16\|fp8`, `--context 1024..1048576` by 1,024, `--samples 2..20`, `--repeat 1..8`, `--wait 0..120` seconds and `--reserve-mib auto\|N`. Defaults are Nano on one card or Flash on four, BF16 KV, 8,192 context, three samples per arm in prefill and seven in decode, one pass, no idle wait and automatic scratch. |
| Additional Direct models | `plan`, `init` and `run` accept `--model muse\|gemma4\|gemma4-e4b\|gemma4-12b\|gemma4-31b\|inkling2\|qwen3\|qwen3.6\|qwen3.8\|qwen4`. Use single-card BF16, priority or graph orders, zero extra reserve, prefill from zero or one decode row after a positive prefix. See [model limits](rapid.md#pick-the-model-first) for context and default rows. |
| Candidate lists | `--count 1..64` defaults to 20 per phase. Instead supply `--variants FILE` for one phase or `--prefill FILE --decode FILE` for `both`. Repeat file options to combine lists. Only single phases accept `--prefix 0..8192` by 32 and `--rows N`. Prefill uses 32..1,024 by 32, then 2,048..8,192 by 1,024. Decode accepts 1..16. |
| Control | `plan`, `init` and `run` accept `--baseline JSON\|FILE\|none` on Nano and Flash: an explicit override of the control, per phase, for example `{"prefill":{"chain":false}}`. Prefill takes `tile`, `pipeline`, `chain` and `time`, decode takes `time`. Without the option, or with `none`, the control is the program the engine resolves by itself, and the report prints its settings. Candidates inherit what they do not set. |
| Long-context replay | `plan`, `run` and `next` accept `--replay TOKENS\|max`, `--generate N` and `--full`. The control fills `TOKENS` positions of the context in blocks of 4,096, or with `max` the model's rated context. Most of a block is read wide from a long real text, and the decode step generates its last `N` tokens one step at a time (default 32, at most 512, at least 1 for `decode`). On the models with quick mode (`nano`, `flash`, `qwen3`, `qwen3.6`, `qwen3.8` and `qwen4`) each candidate replays only windows at both ends and around the ladder depths (quick mode, `--count` defaults to 6). With `--full`, and on the other models, every candidate fills the whole context (`--count` defaults to 2). `--prompt` defaults to `stream`, and `--minutes` may go up to 90. `--rows`, `--prefix`, `--samples` and `--baseline` do not apply. The result is a screen and never a generation result. See [the replay section](rapid.md#check-a-long-context-quickly). |
| `plan` | `--out DIR` saves the checked bundle in a new directory. |
| `init` | `prefill` or `decode` with optional `--model`, `--count`, `--rows`, `--cards` and `--replay`. Writes editable JSON to stdout. With `--replay` it writes the built-in list of a replay, which holds orders only and suits a timed screen too. |
| `run` | `--engine COMMIT`, `--prompt a\|b\|ab\|stream`, `--minutes 12..25` (up to 90 with `--replay`; book what the off-card check prints, never the maximum as a margin) and `--prepare-only`. Use `--out DIR` only with preparation. `--allow-unbound` queues kernel replacements whose target the latest matching control never bound. A site adapter may add the run to the owner's queued or running session with the same settings. `--new-session` always loads the model again. |
| `status`, `finish` | Pass the session ID. `status --until-ready` waits for another input window or shutdown. `finish` closes after submitted work. |
| `attach`, `collect`, `cancel` | Pass the session ID. `attach` follows a session again after its terminal is gone. `collect` fetches and checks what the queue host has for a session nothing follows any more. `cancel` leaves the queue, or stops a running session after its current measurement. These need a site adapter that detaches sessions. |
| `next` | `ID prefill\|decode` with `--count` or `--variants`, optional `--rows`, `--prefix`, `--samples` and `--allow-unbound`. Uses the session's model, prompt, placement, formats, context, scratch and control. Can be sent at any time after the session joined the queue and runs when the rounds before it are done. A batch that arrives after the runner stopped reading rounds is refused and named as not run. |
| `doctor`, `build`, `kernels` | `--engine COMMIT` selects the committed engine. Defaults to the site pin or HEAD. `build` and `kernels` also accept `--cache DIR`. |
| `kernel`, `changes` | Both accept `--engine COMMIT` and require `--out DIR`. `kernel TARGET.o SOURCE.c ...` accepts `--sweep NAME=1,2,4` for a single file. `changes COMMIT` accepts `--active kernels-NNN.tsv` to select actual control binds. |
| `order` | `GRAPHS PLANNER.py ... --out DIR` runs trusted local scheduling scripts and saves checked orders. |
| `report` | `ID\|DIRECTORY\|LOG [--plan DIR] [--json]` verifies the log and adjacent evidence when present. A session that stopped early shows the rounds that ended with an exact control and exits 1. |

The separate `rapid-family` binary uses `--rapid-direct-worker` internally to identify the child process to the queue monitor. The separate `rapid-stage` binary is the NemoChonk runner. Start sessions with `tools/rapid run`.

## Continuing past end tokens

Set `"ignore_eos": true` in a Chat Completions, Completions, native
`/completion`, Messages or Responses request to continue past model and
chat end tokens. Omitting the field or sending null means false. Values
other than a boolean or null return HTTP 400. JSON output grammars and enabled
tools require a turn boundary, so combining either with `true` returns
HTTP 400. Tools disabled with `tool_choice: "none"` do not impose this
restriction. The mock engine also refuses true because it has only a fixed reply.
With `ignore_eos` enabled, DFusion can still use its current drafter but
excludes the entire request and reply from training.

End tokens count toward usage and appear in `gaudium.tokens` when
`gaudium_return_tokens` is true. Special tokens can be invisible in the
rendered text. Stop strings, cancellation, context and output limits,
thinking budgets and the repetition guard still apply. A reply that
reaches its output limit reports `length` in Chat Completions, including
when streamed. For a fixed-length benchmark, request a token limit that
fits the remaining context and set `"gaudium_loop_guard": false`.

## Qwen4 per-layer embedding storage

`--ple-tier` applies to generation and serving. A server can override it for a registered model with `--model-ple-tier id=SPEC`. The table size comes from the validated checkpoint shards. Qwen4-35B-A3B has 160,003,584 padded rows of 128 BF16 values each, or 38.148 GiB. Placement changes where the engine reads a row. All paths return the same BF16 bytes. The model's FP8 release stores these rows in FP8 with one scale. A Direct engine keeps them so in host RAM, in 19.074 GiB, and turns a row into BF16 when it looks it up.

| Spec | Placement |
|---|---|
| `auto` (default) | Assign HBM first, then RAM, with NVMe serving the remainder and cold misses. |
| `hbm` | Load the complete table into HBM once. Only row indices cross from the host at inference. Insufficient HBM produces a load error with the required and available GiB. |
| `ram` | Read all shards into ordinary anonymous host pages if the complete rounded allocation fits. Otherwise use positioned reads. |
| `nvme` | Read checkpoint rows on demand using the existing batched readahead path. |
| `hbm:20%,ram:50%,nvme:30%` | Cap each fast tier at its share of the BF16 table size. NVMe keeps the authoritative backing for every row. |
| `hbm:8g,ram:16g,nvme` or `ram:12g,nvme` | Set byte budgets. Units are binary. For example, `2048m` and `2GiB` specify the same size. |
| `hbm:auto,ram:80%,nvme:20%` | Fill HBM with as much as fits first, then place 80% of what remains in RAM and the final 20% on NVMe. |
| `hbm:auto,ram:8g,nvme` | Fill HBM with as much as fits first, then cap RAM for the remainder at 8 GiB with NVMe serving the rest. |
| `hbm:50%,ram:50%` | Split the fast-tier budgets equally. Cold rows still come from their checkpoint shards. |

List tiers in HBM, RAM, NVMe order. Names and units accept either case. An unsized trailing tier takes the remainder. Percentages accept two fractional digits and must sum to at most 100%; percentages before any `auto` tier apply to the full table size, and percentages after an `auto` tier split whatever remains after that tier auto-fits.

The waterfall measures free HBM after graph compilation. It deducts the model's weights, KV, state, batched lane buffers, activations and actual shared workspace, and the configured prefix-park allowance. Nothing else is kept free: the runtime allocates no HBM after a load (measured, issue #322). Gather buffers count toward a partial HBM budget. On the host, the engine uses the smaller of available system memory and cgroup headroom, then subtracts 2 GiB and the unused host prefix-cache reservation. Without an explicit reservation it sets aside one quarter of available host RAM for prefix caching. Unknown host limits disable PLE host allocations.

While requests look rows up in the checkpoint files, a thread also reads one 4 KiB page of those files every 3 ms, past the page cache, and stops 250 ms after the last lookup. Some drives answer the first read after a few idle milliseconds tens of milliseconds late, and a decode step waits for its rows. A table held in RAM or HBM has no such thread. Neither has one on a filesystem without direct reads.

Partial tiers cache rows on demand. HBM and RAM hold disjoint rows. RAM capacity pays for the row directory, Clock slots, a 2 MiB four-row Count-Min Sketch and a 1 MiB table of tagged repeat observations per PLE layer. A partial HBM cache with zero RAM row slots still needs that host metadata. The three full-tier layouts allocate no hot-cache metadata. Host RSS also includes the model runtime, pinned buffers and transient checkpoint mappings.

The first observation reads the checkpoint. A second verified observation can admit a row to RAM, and a third can promote it to HBM. A tagged repeat check prevents sketch collisions from admitting a first-time row. A full cache accepts a candidate only if its estimate exceeds the Clock victim's estimate. Slots used by the current batch stay pinned through gather. At most 64 promoted rows (16 KiB) upload per step. Warm HBM victims can return to RAM from their original checkpoint bytes. The four-bit counters saturate at 15 and halve after every `8 × max(65536, HBM slots + RAM slots)` observations. Verbose output gives planned bytes, hit counts by source, admission decisions, evictions, promotions and sketch halvings.

## `gaudium --help-all`

<!-- help:begin (written by the reference_docs test; do not edit by hand) -->
```text
Gaudium — Intel Gaudi 2 inference

Usage: gaudium [global options] <command> [options]
  run      Generate text from a local checkpoint
  serve    Start the HTTP API and Web UI
  embed    Compute embeddings and print JSON
  inspect  Inspect a checkpoint on the host

Run gaudium <command> --help for options and defaults.
Use --help-all for all flags, environment variables and operator tools.
Use --version to print the version. With no arguments, run the core self-check.

Usage: gaudium run --model <checkpoint> [options]

  --model <path>      Checkpoint directory (GAUDIUM_MODEL)
  --kernels <dir>     Built kernels (GAUDIUM_KERNELS)
  --h6 <file>         Direct coefficient file (GAUDIUM_H6)
  --prompt <text>     Text input (default: "The capital of France is")
  --prompt-file <file>  Read prompt text from a file
  --chat              Apply the checkpoint's chat format
  --system <text>     System message with --chat
  --max-new <N>       Reply limit (default: 64 tokens)
  --max-ctx <N>       Context capacity (default: 4096 tokens)
  --temperature <F>   Sampling temperature (default: 0, greedy)
  --precision <p>     Model-specific weight format (default: auto)

The checkpoint selects its Direct engine.
Legacy spelling: --generate. See gaudium --help-all for backend and model options.

Usage: gaudium serve --model <id>=<checkpoint> [options]

  --model <path|id=path>  Checkpoint, optionally named (repeat for more aliases)
  --kernels <dir>         Built kernels (GAUDIUM_KERNELS)
  --h6 <file>             Direct coefficient file for every alias (GAUDIUM_H6)
  --host <addr>           Bind address (GAUDIUM_SERVE_HOST, default 0.0.0.0)
  --port <N>              HTTP port (GAUDIUM_SERVE_PORT, default 8090)
  --max-ctx <N>           Default context capacity (4096 tokens)
  --model-ctx <id>=<N>    Override context for one alias
  --parallel <N|id=N>     Lanes globally or per alias (default: 1)
  --precision <id>=<p>    Weight format for one alias (default: auto)
  --ui-dir <dir>          Web UI directory (GAUDIUM_UI_DIR, default ./ui if present)

Each checkpoint selects its Direct engine.
Legacy spelling: --serve. See gaudium --help-all for backend and operator options.

Usage: gaudium embed --model <checkpoint> --prompt <text> [options]

  --model <path>      Embedding checkpoint (GAUDIUM_MODEL)
  --kernels <dir>     Built kernels (GAUDIUM_KERNELS)
  --h6 <file>         Direct coefficient file (GAUDIUM_H6)
  --prompt <text>     Input text (repeat to batch several inputs)
  --max-ctx <N>       Context capacity (default: 4096 tokens)
  --embed-batch <N>   Packed token budget (default: 512)
  --pooling <p>       last, mean or cls (default: checkpoint setting)

Legacy spelling: --embed [<text>]. See gaudium --help-all for backend options.

Usage: gaudium inspect <checkpoint>

Print checkpoint metadata and tensor details on the host. Accepts a Safetensors
checkpoint directory, a GGUF file or a shard of a split GGUF checkpoint.

Legacy spelling: --inspect-model <checkpoint>.

Gaudium — Intel Gaudi 2 Inference Engine (RustyBends v1)

Usage:
  gaudium                                   Run verified-core self-check
  gaudium --inspect-model <dir|file.gguf>   Validate config.json & Safetensors, or a GGUF
                                            model (a .gguf file, any shard of a split one,
                                            or a directory of them without config.json):
                                            metadata, tensors and weights per type
  gaudium --compare-weights <A> <B> [<part>...]
                                            Compare two weight sources of one model tensor by
                                            tensor (a checkpoint directory; a GGUF file, under
                                            the checkpoint's names for Qwen3.5 / 3.8): values
                                            that differ, max and relative RMS difference (B
                                            the reference), and tensors one side lacks.
                                            <part>: compare only the tensors whose names
                                            contain it. Exit 0 identical, 2 different. Host only
  gaudium --tokenize <model_dir> <text>     Encode & round-trip decode via tokenizer.json
                                            (or a GGUF model's tokenizer metadata)
  gaudium --detokenize <model_dir> <ids>   Text of comma-separated token ids
  gaudium --hpu-smoke                       Run live Gaudi 2 BF16 add smoke test
  gaudium --doctor                          Check Gaudi 2 host readiness without opening the
                                            card (kernel >= 6.8 iommu=pt, wedged D-state
                                            /dev/accel/accel* holders, /dev/infiniband/uverbs*
                                            accessibility, NIC pcs_link_toggles, and host
                                            sysctl/THP summary; respects --no-comm-layer).
                                            Exit 0 clean, 2 warnings, 1 blocked
  gaudium --no-comm-layer --nic-firmware <image> --nic-selftest
                                            Check the engine's firmware on the card's NIC
                                            cores against the engine's own model of it, at
                                            the shapes of a real model (opens the card; no
                                            model is loaded; docs/nic-cores.md)
  gaudium --mme-firmware <image> --mme-selftest
                                            Check external MME Engine ARC firmware
                                            (G2CF_MME_INDIRECT_V1) on ARC31 and ARC32:
                                            MODE_PASSTHROUGH, MODE_INDEXED weight address
                                            patching, MODE_ROUTED + 0xFFFF NULL_DESC skip,
                                            and clean restore (opens the card; no model is
                                            loaded)
  gaudium --q4-direct-w12 <capture>       Replay a Qwen4 BF16 layer-0 projection on
                                            stock SCAL with SRAM and HBM weights.
                                            Requires Linux x86-64, an exclusive lease,
                                            GAUDI_CARD_OWNER, GAUDI_CARDLOCK_DIR and the
                                            pinned full-sram.json SCAL_CFG_OVERRIDE_PATH.
  gaudium --q4-direct-experts <capture> <kernels>
                                            Replay BF16 experts through the layer 0 sum.
                                            Requires a new capture, pinned kernels
                                            and the same lease and SCAL setup as above.
  gaudium --q4-direct-dag <capture> <kernels>
                                            Compare one resident expert graph with four
                                            stages using the same BF16 expert capture.
  gaudium --q4-nic-profile stage <mme-image> <nic-image> <new-dir>
                          preflight <dir> | preflight-lanes | probe <dir> <H6>
                        Stage a private stock-scheduler profile or verify its
                        process-local SCAL settings offline. preflight-lanes
                        checks the firmware several Qwen4 lanes would open with
                        when no --q4-direct-nic is given. Only probe opens
                        the leased card for NIC discovery and segmented HBM.
  gaudium --q4-v5-experts <hbm|sram> <capture> <kernels>
                                            Check one BF16 expert layer and its sum on
                                            the separate V5 scheduler. Requires a lease,
                                            combined.json and the matching four-image
                                            V5 Compact or V5 SRAM B set. Never uses G2R1.
  gaudium --q4-v5-readout <capture> <model> <kernels>
                                            Verify full BF16 output rows and greedy IDs
                                            with a separate V5 Compact lease and the
                                            same checkpoint as --q4-save-readout.
  gaudium --q4-direct-hot <capture> <model>
                                            Check Qwen4 projections and attention from
                                            a capture with the same checkpoint and lease.
  gaudium --q4-direct-hc <capture> <model> <kernels> <H6>
                                            Replay BF16 hyper-connections with a private
                                            H6 table under a separate stock SCAL lease.
  GAUDIUM_Q4_CAPTURE_HOT                   Private BF16 rows, KV and FP32 attention data
                                            for --q4-direct-hot or --q4-direct-hc.
  GAUDIUM_Q4_CAPTURE_W12                   New private file for a Qwen4-35B-A3B BF16
                                            --generate run with Wave MME and no draft.
                                            Contains weights and prompt-derived data.
  gaudium --probe-copy [GiB]                Measure copies between the card and host memory
                                            (both directions, through the pinned transfer ring
                                            the host-RAM prefix cache uses; opens the card;
                                            default: 2 GiB of device memory)
  gaudium --probe-park-copy [GiB]           Check and measure copies inside device memory
                                            (ordinary device-to-device copies and, with
                                            --no-comm-layer first, the idle network DMA
                                            engines that --prefix-park-copy edma uses; every
                                            copy is read back and compared; opens the card;
                                            default: 4 GiB of device memory)
  gaudium --apply-template <model_dir> <request.json|->
                                            Print the prompt a chat request renders to with
                                            the model's own chat template (host only; a GGUF
                                            model: its tokenizer.chat_template)
  gaudium --generate-image --model <pipeline> --prompt <text> --output <new.png>
                        Experimental Qwen-Image 2.1 / Turbo on stock Direct-SCAL.
                        --precision auto|bf16|fp8, --size WIDTHxHEIGHT (1024x1024),
                        --steps N (base 40, Turbo 8), --seed N (0), --rgba for alpha.
                        FP8 saves memory. In a 512x512 Turbo test it was slower
                        than BF16 and less faithful to the reference image.
                        Repeat --image <file> to edit PNG, JPEG or WebP references.
                        CLI and HTTP edits scale each input to the output area,
                        keeping its aspect ratio on a 32-pixel grid. The reference
                        area stays within 65,536 to 1,048,576 pixels per input.
                        --kernels <dir> runs flow on card. Omit for host reference.
                        One lane uses matrix attention for BF16 and FP8 where grids fit.
                        GAUDIUM_IMAGE_F32_ATTENTION=1 keeps F32 attention instead.
                        GAUDIUM_IMAGE_REPLAY=0 disables single-lane program reuse
                        and packs FP8 scales in separate allocations.
                        --image-latents <new.f32> saves final HWC (64 channels),
                        little-endian, before VAE scaling. Single renders only.
                        --rapid-image flow|vae|both screens a candidate against the
                        control on one load with fresh conditioning. Requires --kernels.
                        Edits require --kernels <dir> and GAUDIUM_H6 (coefficients).
                        --serve --model <id>=<pipeline> --precision <id>=bf16|fp8
                        serves image aliases with --parallel 1 to 16 (kernels above 1).
                        GAUDIUM_IMAGE_PAIR_QKV=1 batches query, key and value
                        projections across two image lanes (default off).
                        GAUDIUM_IMAGE_PAIR_MLP=1 pairs compatible transformer
                        MLPs on multiple lanes (default off). See docs/qwen-image.md.
  Direct execution (Linux x86-64)
    Generation, serving, embeddings and FP8 calibration select the Direct owner
    from checkpoint metadata. Name the kernel objects with --kernels DIR or
    GAUDIUM_KERNELS. Pass --h6 FILE or set GAUDIUM_H6 for the coefficient file.
    A family selector such as --g4-direct FILE remains a compatible override.
    The server assigns each text alias separately. An explicit family must match.
    Use checkpoint directories for inference. GGUF remains available to inspect
    and tokenize. Direct GGUF loading and Qwen checkpoint MTP are pending.

  gaudium --generate [options]              Run live Gaudi 2 LLM generation
  gaudium --build-cache [generate options]  Compile every recipe of that configuration into
                                            the recipe cache and print its exact HBM plan,
                                            without opening the card (every engine with an
                                            off-card build; others say so)
  gaudium --serve [options]                 Start OpenAI HTTP/SSE + Gaudium Web UI server
  gaudium --embed [options]                 Compute embeddings on Gaudi 2 (JSON output)
  gaudium --fp8-calibrate [options]         Measure a model's FP8 activation scales (BF16 graphs)
  gaudium --fp8-keep <what> <table> <new>   Copy an activation table so that an FP8 load keeps
                        some matrices in BF16 (host only). <what> is a list like
                        core,me:0-3: kinds of matrices, each with an optional range of
                        layers. h: attention inputs, core: attention output, h2: the
                        feed-forward block or shared expert, me: routed experts. Direct
                        Qwen4 takes them all, Direct Gemma 4 h, core and h2 (core in
                        its global layers together), dense Direct Qwen3 h2. A load
                        refuses a table with a kind it cannot keep
  gaudium --kv-calibrate                    Pending on Direct. No scale table is written.
  gaudium --vision-suite <suite.json> [options] [-- <generate options>]
                                            Vision regression suite: every model and
                                            speculative method of the suite file with its
                                            fixed images (gaudium/tests/vision_suite), one
                                            --generate process per row, one after another
                                            (this process never opens the card). Each row
                                            restages the selected MME and NIC firmware
                                            and rechecks it on live runs. Pass Qwen4-only
                                            options only to a Qwen4 subset (--only).
  gaudium --trim-cache --cache-max-gb <N> [options]
                                            Remove the least recently used recipes of the
                                            recipe cache until it fits N GiB (host only;
                                            safe beside a server using the directory)
  gaudium --make-cert <dir> [options]       Make the server's HTTPS certificate (host only): a
                                            local certificate authority, made once and trusted
                                            once on each device, and a server certificate
                                            signed by it, for --tls-cert and --tls-key
  gaudium --fp8-pack --model <dir> --fp8-cache <dir>
                                            Quantise a Gemma 4 or Qwen4-MoE BF16 checkpoint's
                                            matrices into an FP8 cache directory (host only, no card)
  gaudium --help | -h                       Print the command overview
  gaudium --help-all                        Print this full reference
  gaudium --version | -V                    Print the version (and the commit of a release build)

Options for every mode (first, before the mode, in any order:
gaudium --no-comm-layer --flight-recorder fr.bin --serve ...):
  --no-comm-layer       Start the SynapseAI runtime without its collective-communication
                        (multi-card) layer, which Gaudium does not use, so the device
                        memory that layer holds is free for the model. Sets
                        ENABLE_EXPERIMENTAL_FLAGS=true and INIT_HCCL_ON_ACQUIRE=false in
                        the process environment before the runtime is loaded and says so
                        in the start log; values already there are replaced and the log
                        names them. Opt-in (default: the layer starts and the environment
                        is left as it is). Processes the engine starts (--vision-suite
                        rows) inherit the setting
  --load-threads <n>    Threads that read and convert the weights of a Direct model
                        while they are uploaded, 1 to 256 (default: the cores this
                        process may use less one, at most 32). Each takes up to 16 MiB of
                        host memory. Overrides GAUDIUM_LOAD_THREADS for the command
                        and its Direct load workers
  --busy-wait <us>      Opt-in (default: 0, off). The stream and event waits of a step
                        first poll the runtime's query call, which reads the counter
                        the driver maps into the process and never sleeps, for up to
                        <us> microseconds (at most 250000), then calls the blocking wait
                        as without the option. The blocking wait returns at once when
                        the work has finished and alone reports a stalled, failed or
                        reset device; tokens stay as they are. The waiting thread keeps
                        one host core busy while it polls, and a budget shorter than a
                        decode step gains nothing. The runtime writes two error lines
                        to its own log for every poll that finds the work unfinished:
                        start the engine with LOG_LEVEL_SYN_API=5 and
                        LOG_LEVEL_SYN_STREAM=5 in its environment (the runtime then
                        logs only critical lines of these two components), or the
                        option makes decode slower. Measured with that: 0.4 to 1.3 %
                        more tokens per second on Qwen4-35B-A3B, 0.3 % on the plain
                        K = 0 loop of Qwen3.8-27B, nothing on its enqueue-ahead and
                        speculative loops (docs/measurements/busy-wait/). Teardown
                        drains, transfer-ring drops and MoE expert-slot waits always
                        block
  --flight-recorder <file>
                        Diagnostic, opt-in (default: off). While the card is open, one
                        engine thread maps the compute sync manager's objects read-only
                        and writes every change of the runtime's launch counters (the
                        per-engine signals of each launch, completion slots, launch
                        counters) to a ring in <file>, a file-backed mapping that
                        survives a kill, a crash or a hang. It never writes to the
                        device and makes no runtime call; tokens and speed stay as they
                        are. The header says whether it stopped in order. A later
                        device open in the same process (a server loading again)
                        continues the same file and ring. With --vision-suite each
                        row's process records to flight-recorder.bin in its row
                        directory instead.
                        Read the file with tools/flight_recorder.py (see
                        docs/flight-recorder.md)
  --flight-recorder-sleep-us <N>
                        Microseconds the recorder sleeps between polling passes
                        (default: 200; 0 polls without a pause and keeps one host core
                        busy; at most 1000000)
  --flight-recorder-mib <N>
                        Size of the record ring in MiB, 16 bytes per record (default:
                        256; from 1 to 16384); the oldest records are overwritten. The
                        file's whole size is reserved on disk at the start; without the
                        room the recorder stays off and the engine runs on
  --flight-recorder-nic Opt-in (default: off; needs --nic-firmware). NIC core ARC 47
                        follows the counters of the compute sync manager's 16 signal
                        sets about every 3 us (it only reads them) and keeps one record
                        per launch: start, last progress, reset, the highest MME / TPC /
                        EDMA counts and a time every 64 MME signals. The engine reads the
                        records every 5 ms into the launch waterfall, which the Web UI
                        draws and GET /gaudium/waterfall serves. Without it,
                        --flight-recorder <file> feeds the same waterfall from the host's
                        own reads (coarser). Tokens and speed stay as they are
                        (docs/flight-recorder.md)
  --check-placement <dir>
                        Diagnostic, opt-in (default: off). Has the graph compiler write
                        its record of every graph it compiles into <dir> (sets
                        DUMP_POST_GRAPHS=<dir> in the process environment), compiles
                        every recipe (the recipe cache is not read; it is still
                        written) and refuses a recipe whose compiler workspace tensors
                        share a byte with a kept tensor (a K/V cache, a ring). The
                        record of a recipe that passes is deleted, a refused one's
                        stays. Works with --build-cache (no card); the records are
                        large (megabytes per recipe)
  --nic-firmware <image>
                        Opt-in (default: the card's stock NIC firmware). Loads the
                        engine's own firmware (firmware/nic-core, built separately) on
                        the card's NIC cores for this process, for the features that
                        compute on those idle cores. Needs --no-comm-layer (the
                        communication layer waits for the stock NIC firmware). The image
                        is checked (size, container, the engine's tag and interface
                        version) and refused otherwise. Nothing installed is written:
                        the engine links the stock images and copies <image> into a
                        private directory, puts it first in HABANA_SCAL_BIN_PATH, and
                        appends the NIC cluster's image name to the runtime
                        configuration patch SCAL_CFG_OVERRIDE_PATH names (keeping the
                        operations already in it; a patch that already changes that
                        cluster is refused). The stock images are taken from
                        ENGINES_FW_RELEASE_BUILD, else /opt/habanalabs/engines_fw. The
                        next process without the flag gets the stock firmware again.
                        Tokens and speed stay as they are (docs/nic-cores.md)
  --mme-firmware <image>
                        Opt-in (default: the card's stock eng_mme_cmpt firmware). Loads
                        external MME Engine ARC firmware implementing G2CF_MME_INDIRECT_V1
                        on ARC31 (DCORE0_MME_0) and ARC32 (DCORE2_MME_0) for this process.
                        The image is checked (294,956-byte engine container, all-zero
                        DCCM, valid HBM reset vector, G2M1 magic) and refused otherwise.
                        Nothing installed is written: <image> is copied as eng_g2cf_mme.bin
                        beside links to stock images in a private directory prepended to
                        HABANA_SCAL_BIN_PATH, and three RFC 6902 operations for
                        /gaudi2/cores/engine_clusters/1 are appended to
                        SCAL_CFG_OVERRIDE_PATH (composes cleanly with --nic-firmware and
                        existing pool patches; conflicting edits on that cluster are
                        refused). Both live cores must verify before any model loads.
                        Starts in MODE_PASSTHROUGH and restores MODE_PASSTHROUGH
                        on device teardown. On eligible BF16 and FP8 Qwen4-MoE models
                        (when libgaudium_mme.so is present and max decode batch <= 64),
                        requires CAP_WAIT_VIRT_TPC_SOB (refusing older images lacking
                        it) and enables Wave MME routed-MoE scheduling for decode (K=0,
                        batched, and speculative steps) and prefill tiles (BF16 T <= 64,
                        FP8 / hybrid-moe-fp8 T <= 2048); wider BF16 prefill stays on moe_bf16
  --mme-buckets-v2      Experimental Qwen4-35B-A3B variable-height Wave MME decode for
                        2 through 16 rows. Requires --mme-firmware. The authenticated
                        V2 image and both live cores must support CAP_INDIRECT_V2.
                        Compact runs accept pinned Compact and Reports images with
                        matching live capabilities on both cores. Wave uses MMIO on
                        both images. V1 images and prefill keep V1 routing.
                        With --serve, applies only to Qwen4-35B-A3B models. At least
                        one must be configured. Other families keep their usual path.
                        Models on Direct run in workers of their own and ignore it.
  --observatory         Before --serve, publish a bounded Direct step stream to the
                        status API at /gaudium/observatory and /ui/observatory.html.
                        Use one NIC ARC for all layers. Requires the observer image in each
                        Direct profile. See docs/observatory.md. Off by default.
  --observatory-report <file|-> [layer]
                        Summarize a Direct trace, JSON export or stream page as JSON.
                        Accepts stdin (-) and an optional zero-based layer. No device.
  --observatory-trace <file>
                        Before --generate, write the same Direct records as JSON Lines to
                        a new private file. Includes routes or sampled activation peaks.
                        Requires --direct-nic or the Qwen4 token plan with --q4-direct-nic.
  --context-radar       Off by default. On Wave, use --nic-firmware. On Direct, use
                        --direct-nic or --q4-direct-nic. One NIC core keeps
                        a summary of every chunk of the context (the summed keys of one
                        attention layer) and, for each decode step, scores the step's
                        queries against every summary. A request that asks
                        ("gaudium_insight": true, as the Web UI does) gets the scores on
                        its stream; the Web UI draws them as a minimap of the context.
                        The scores are a similarity of the queries to each chunk as a
                        whole, not the model's attention. Engines whose step taps are
                        described (Qwen3 and Qwen3.5 dense and MoE, Qwen4-MoE, Gemma 4,
                        Inkling 2): every decode loop of one
                        stream (greedy, sampled, on-card sampler, pipelined, every
                        drafter's verify, trees, prompt lookup) and, with --parallel
                        above 1, the lanes' batched steps (K=0, every drafter, the
                        single-row steps near a lane's end), each lane with its own
                        share of the summaries and its own readouts. BF16 and FP8
                        K/V. A model that cannot take it is refused, or, on a server of
                        several models, loaded with the radar off (/props and the Web
                        UI say why). The attention layer's query block gets three more
                        buffers that the steps write in turn; tokens and speed stay as
                        they are. Qwen4-MoE's steps and the batched lane steps of Gemma
                        4 and Inkling 2 keep a tapped tensor in a buffer of its own
                        (other recipes, same tokens); the other single-stream graphs do
                        not change (docs/context-radar.md)
  --context-radar-layer <l>
                        The full-attention layer whose keys and queries the radar reads
                        (on Inkling 2: a global application of the looped trunk;
                        default: the one nearest to four fifths of the depth)
  --mind-reader [auto | <probes file> | <model id>=auto | <model id>=<probes file>]
                        Off by default. On Wave, use --nic-firmware. On Direct, use
                        --direct-nic or --q4-direct-nic. One NIC core runs
                        the file's linear probes on the hidden state of every generated
                        token (the output rows of the layer the file names). A request
                        that asks ("gaudium_insight": true) gets the values on its
                        stream; the Web UI shows them token by token beside the reply.
                        The file comes from tools/nic_insight/train_probes.py and carries
                        each probe's held-out accuracy: a probe is a trained guess about
                        the model's state, not a view into it. Same loads as
                        --context-radar (a model that cannot take it, or one the probes
                        are not for, is handled the same way; graphs as for
                        --context-radar), tokens and speed stay as they are. A plain file is
                        for every model it was made for; <model id>=<file>
                        (repeatable, one per id) gives a model probes of its own, and a
                        model with neither has the mind reader off (/props says why).
                        A one-lane Direct model that the plain file does not fit, or
                        that it was not calibrated for, runs as with auto. With no file, or with
                        auto, a Direct model makes its own probes the first time
                        gaudium --serve loads it (at most 160 built-in prompts and
                        300 s, before the load is ready; never inside a request) and
                        keeps them in <model dir>-gaudium-pc/probes.json, keyed on the
                        checkpoint and precision. --generate reads that file and makes
                        none (docs/mind-reader.md)
  --allow-runtime-patch <file> | <model id>=<file>
                        Register a named live weight patch for --serve (repeatable;
                        Direct models and Gemma 4 BF16). POST /gaudium/patch while
                        idle and resident to select, adjust or undo. A Direct model is
                        loaded again for each change and loses its kept prompts.
                        See docs/steering.md.
  --weight-patch <file> | <model id>=<file>
                        Apply gaudium-patch-1 weights before packing or FP8 conversion.
                        BF16 Safetensors tensors of Direct models and of Gemma 4. A
                        Direct load writes the edited tensors to the --cache-dir, or
                        the temporary folder, while it runs. One default file, optional
                        per-model overrides with --serve. See docs/steering.md.
  --steer <patch file> | <model id>=<patch file>
                        Opt-in (default: off; needs --nic-firmware). Activation steering
                        from a patch file (format gaudium-patch-1): per layer one
                        direction of the hidden state. NIC core ARC 48 reads how far
                        every generated token's hidden rows point along each direction
                        (the output rows of up to 16 layers), runs the file's dose rule
                        on the trigger layer's readings (fire above a threshold, ramp,
                        hold, release) and keeps each lane's dose in a small control
                        table in device memory, for the projection
                        h' = h - dose * (h . r) * r. Steering starts off: it is turned
                        on, set to the rule ("auto") or to a fixed dose ("manual"),
                        and turned off again without a reload, for the server by
                        POST /gaudium/patch {"enabled", "mode", "alpha", "model"?} and
                        for one request by its "gaudium_steer" field (refused on a
                        model without steering; a request with its own "gaudium_steer"
                        keeps that setting until it ends, and live POST /gaudium/patch
                        updates affect only requests that did not name one). A request
                        that asks ("gaudium_insight": true) gets the readings and doses
                        on its stream; the Web UI shows them as a layer-by-token map
                        with the control beside it. Gemma 4 and Muse Glimmer Direct
                        apply the dose (text prompts; same tokens with a drafter): a
                        kernel projects the trigger layer's output rows, prompt and
                        reply, with the lane's dose read from device memory at every
                        launch; mode auto decides at the
                        prompt's last token. At dose 0 the tokens are those of a run
                        without the flag. The other families read and report only
                        (same loads and graphs as --mind-reader) and their tokens stay
                        as they are; /props says which per model
                        (insight.steer.apply). A plain file is for
                        every model; <model id>=<file> (repeatable, one per id) gives a
                        model a patch of its own, and a model with neither is served
                        without steering (docs/steering.md)
  --tap-capture <dir>   A tool for choosing layers and training probes (default: off;
                        needs no firmware): the host reads the tensors named by
                        --tap-capture-tensors back after every decode step and writes
                        the accepted rows to <dir>/taps.bin, with each request's prompt
                        and, for a captured query block, its layer's keys
                        (tools/nic_insight/taps.py reads the file). A process that
                        loads an engine again (a server after an idle release or with
                        another model) writes taps-2.bin, taps-3.bin, ... and leaves
                        the earlier files as they are. One lane (--parallel 1). Slows
                        decode
  --tap-capture-tensors <a,b,..>
                        The step tensors to capture, each by the model's own name:
                        L<l>_out (the output rows of layer l; on Qwen4-MoE L<l>_R_out,
                        the layer's residual) and L<l>_qb (the query block of attention
                        layer l); on Inkling 2, A<a>_out and A<a>_qb (application a of
                        the looped trunk)
  --circuit-breaker     Opt-in watchdog (default: off). Ends a request whose logits hold a
                        NaN or an infinity, or whose reply has fallen into a repetition
                        loop, with an error ("circuit breaker: ..."). Without nudges it
                        only watches: tokens and every decode loop stay as they are. The
                        loop detector runs on the host on every reply token; the logits
                        the host reads (sampled on the host, penalised) are checked
                        before their token is taken. Qwen3, Qwen4-MoE, Gemma 4 and
                        Inkling 2 engines, one request at a time and in lanes; other
                        engines say at load that they are not watched
                        (docs/circuit-breaker.md)
  --circuit-breaker-nic Also scan the hidden state the head reads (the last layer's
                        output) of every decode step for NaNs and infinities on NIC core
                        ARC 68 (needs --nic-firmware; same loads as --mind-reader). The
                        decode loop never waits for the core: a trip ends the request at
                        the next token
  --circuit-breaker-repeat <N>
                        Periods a repetition loop repeats before it trips (default: 8;
                        0 turns loop detection off; at most 1024)
  --circuit-breaker-span <N>
                        Tokens a repetition loop spans at least before it trips
                        (default: 128; at most 1048576)
  --circuit-breaker-nudges <N>
                        Nudges a loop gets before the request ends (default: 0). A nudge
                        samples the following steps hotter (temperature +0.25 per nudge,
                        at most 2; a penalised request also gets +0.15 repetition
                        penalty). Changes tokens. With nudges, requests decode in the
                        plain loop (no pipelined greedy loop, no speculative decoding),
                        which the start log says; with the on-card sampler, and in a
                        lane (--parallel above 1), a nudge cannot change the sampling
                        and only delays the end
  --circuit-breaker-snapshot <file>
                        Append one JSON line per trip or nudge to <file>
  --prefix-park-gb <GiB|id=GiB>
                        Prefix parking, opt-in (default: off). An engine with one lane,
                        and several lanes of a Direct engine, keep up to <GiB> of
                        device memory for prompts another
                        conversation pushed off a lane: before a request overwrites
                        the rows of the prompt the card holds, they are copied into a
                        parking slot on the card, with the recurrent state and the
                        drafter's context, and a later request of that conversation gets
                        them copied back, not restored from host memory (--cache-ram) or
                        prefilled again. The answer is the one a full prefill gives.
                        id=GiB sets it for one model (given again for another); a plain
                        value is for every model without its own. The value is a
                        ceiling: parking is planned after the context and everything
                        else and takes what is left (the start log says how many slots
                        a load got). When not even one slot fits, nothing is parked and
                        the log says why with the numbers: a context is never refused
                        for parking. More than 0, at most 64. Needs prefix reuse
                        (--prefix-cache); off for an engine with several lanes. Parks on
                        the Qwen3 / Qwen3.5 / Qwen3.8 graph engine, Muse Glimmer Direct,
                        Gemma 4 Direct and Qwen4 Direct (whole 4,096-row chunks) and
                        Qwen3 / Qwen3.8 Direct above 4,096 positions (16,384-row
                        chunks); the Direct engines copy by eDMA programs prepared
                        at load (see docs/prefix-park.md). Direct NemoChonk does not
                        park yet and refuses the option when served alone
  --prefix-park-rows <N|id=N>
                        Rows of a prompt one parking slot holds (default: 4096; from 1
                        to 1048576); id=N for one model, as --prefix-park-gb. A longer
                        prompt is parked up to its last kept position inside that; needs
  --prefix-park-gb for the same model
  --prefix-park-copy <d2d|edma>
                        How parked rows are copied on the card (default: d2d, the
                        runtime's device-to-device copies). edma: the card's idle
                        network DMA engines, several times faster; experimental, used
                        only with --no-comm-layer and after trial copies at load were
                        read back right, else the load says why and copies by d2d;
                        the Direct engines always copy by their own eDMA programs;
                        needs --prefix-park-gb
  --prompt-store <dir>  For tests of long contexts, opt-in (default: off): a request
                        whose prompt starts like one saved in <dir> (absolute; made
                        for its user only) copies that part from disk and reads only
                        the rest, in any later process. Direct Qwen3/3.6/3.8 with a
                        context above 4,096, Direct Muse Glimmer, Direct Gemma 4,
                        Direct Inkling 2, block-verifier Direct Qwen4 and Direct
                        NemoChonk support one or several lanes. NemoChonk saves
                        whole text tiles and stages the full snapshot in host
                        memory. It requires the same context, stage partition,
                        layout and indexer format. With --cache-ram off the
                        staging memory is released after each copy.
                        A file requires the same build, checkpoint, drafter,
                        kernels, weight and K/V formats, positions and prompt
                        tiles. If any checksum fails, the file is skipped and the
                        prompt is read. A restored prompt skips the code that reads
                        prompts: never use one to qualify a change of that code (see
                        docs/prompt-store.md)
  --prompt-save <last|N>
                        Also save prompts there: at the last position before the end
                        the engine can resume from, or at the last one up to row N.
                        Direct Qwen3.8: 32 KiB a row with FP8 K/V, 64 with BF16
                        (Qwen3-8B: 144).
                        Muse Glimmer: 13 KiB. Direct Qwen4: 23 KiB. Direct Gemma 4
                        12B, BF16 K/V: 16 KiB, and 640 MiB for its sliding windows.
                        Direct Inkling 2: 32 KiB, and 1.5 GiB for the same.
                        A prompt is written after its reply, from host memory
                        (--cache-ram) or while the card is idle; without room, or
                        when the next request comes first, it is not saved and
                        /props counts it as skipped. The files hold the prompt and
                        are readable by their user only; needs --prompt-store
  --prompt-store-gb <N>  Size limit of that directory (default: 64): the oldest files
                        make room for a new one. A save also leaves 5 GiB of the disk
                        free; needs --prompt-store
  --prompt-store-any-build
                        Also take files another build of this program wrote, for tests
                        of what comes after the prompt (default: they are skipped). A
                        fault in how that build read prompts stays in them; needs
                        --prompt-store

Serve options:
  --host <addr>         Bind address (or GAUDIUM_SERVE_HOST; default: 0.0.0.0)
  --port <N>            Bind port (or GAUDIUM_SERVE_PORT; default: 8090)
  --model <dir|id=dir>  Model directory (repeatable for multi-model hot-swap); a GGUF
                        file (or a directory of one GGUF model) serves its own tokenizer,
                        chat template, context limit and sampling defaults from its metadata
  --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)
  --ui-dir <dir>        Gaudium Web UI bundle directory (or GAUDIUM_UI_DIR)
  --max-ctx <N>         Context capacity, multiple of 4096 (default: 4096): the total
                        of a model's --parallel slots, each of which gets an equal
                        share in whole chunks of 4096 (--max-ctx 1048576 --parallel 4:
                        262144 per slot); an embedding model's input limit is not split
  --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)
  --no-cache            Disable on-disk compiled recipe cache
  --cache-max-gb <N>    Trim the recipe cache to N GiB (decimals allowed) in the
                        background: once the first model load is done (at start with
                        --lazy), then every --cache-trim-every minutes, least recently
                        used recipes first (see --trim-cache; default: never trimmed).
                        Recipes this server has loaded or compiled are never removed
  --cache-keep-days <D> With --cache-max-gb: recipes used within D days are kept even
                        over the budget (default: 1; decimals allowed)
  --cache-trim-every <M> With --cache-max-gb: minutes between trims (default: 60)
  --profile-steps <A-B[:file]>  Device trace of the batched launches A..B (0-based,
                        counted from the load) of a model served with --parallel
                        lanes: prints each launch's split by node family (a slot's
                        nodes fold together as s#_) and engine; :file also writes the
                        raw events. Repeatable. The batched recipes compile fresh
                        (the others load from the recipe cache); a profiled run is
                        not a timing result
  --lazy                Start without holding Gaudi 2; load on first chat/start
  --mock-engine         Test tool, never for serving: every model is served by a
                        card-free stand-in engine (the card is never opened, nothing
                        is compiled, no card-lock record is written; no --kernels).
                        A model needs only its config.json and tokenizer.json (and
                        its image settings for image input); every request gets a fixed
                        Markdown reply, after a closing reasoning block when the
                        prompt opened one, streamed through the real server. A request
                        that offers tools (Qwen form) gets a call of the first tool, and
                        the turn after a tool result an answer quoting it.
                        Sampling settings are accepted, not applied
  --mock-speed <tok/s>  Tokens a second of --mock-engine replies (default: 60; 1 to
                        100000); the prefill takes 20 ms + 4000 prompt tokens a second
  --build-cache         With --serve: prepare recipes for the configured models and
                        exit, without opening the card or listening. Use the same
                        model, kernels, context and drafter options as the server.
  --build-cache-only <id>  The same for one served model id (repeatable)
  --prepare-recipes <on-demand|eager|idle>
                        Deferred decode recipes: compile on first use (default),
                        before the model is marked ready (eager), or one recipe
                        at a time after three quiet seconds (idle). Eager and idle
                        require a recipe cache. Work yields at recipe boundaries.
                        If eager preparation stops early, missing recipes remain
                        on demand. See docs/reference.md.
  --idle-park <secs>    Auto-release Gaudi 2 after N seconds idle (0=off, default: 300)
  --exit-on-card-fault <dir>
                        When a fault closes the card for good, answer the waiting
                        requests with the reason, shut down (at most 60 s) and exit
                        with code 75, so that a service manager starts the server
                        again. It leaves only once the model's worker has left
                        the card. <dir> (existing, absolute) keeps the times of these
                        exits, and of each time a Direct model is loaded again
                        behind a request that failed on the card. Both count
                        together: behind two within 30 minutes there is no other,
                        the server then stays, closed, with its message. An ordinary
                        stop is unchanged. Off by default: the card stays closed
                        until the server is restarted, and two loads within 30
                        minutes count for this process only
  --stop-limit <secs>   How long the server, asked to stop, waits at most for its
                        model's worker process to close the card (default: 320; 5 to
                        86400). GET /health says meanwhile what it waits for. The
                        stop limit of your service manager must be at least 30 s
                        longer: many kill the worker once the server has ended, and
                        a kill with work under way can reset the card. A second stop
                        signal does not shorten the wait
  --switch-hold <secs|id=secs>
                        Minimum seconds a loaded model stays resident before a request for
                        another model may swap it out (default: 0, off; up to 86400; or
                        <id>=<secs> for one model). Incoming requests for the resident model
                        keep running during the hold, waiting streamed requests receive
                        keep-alives and honor cancellation, and explicit /models/load or
                        /gaudium/engine actions bypass the hold
  --prefix-cache <N>    Prefix reuse across requests: a request whose prompt starts like
                        the one before it prefills only the rest, with the same output
                        as a whole prefill. N = positions of the previous prompt whose
                        recurrent state is kept on the card to resume from (default: 8;
                        0 = off; at most 4096; 0.15 GiB each for a 48-layer DeltaNet
                        model). The
                        context is planned first: a load keeps as many as fit beside
                        it and says so. A request with cache_prompt: false prefills
                        its whole prompt. Qwen3.5 / Qwen3.8 models (a mixture of
                        experts with --moe-cache-mb too) without a drafter,
                        with DSpine, with DFlash2 or with an MTP chain (N positions;
                        with MTP they stay on the card: no --cache-ram, no
                        --prefix-park-gb), and Inkling 2 (any N > 0: the rows on the
                        card
                        are resumed while the bounded rings still hold what the rest
                        of the prompt reads, and a copy of the rings taken when each
                        prompt is in, 0.6 GiB, covers a long generation after it).
                        Qwen4 Direct aliases keep at most 16: 881 MiB each, or
                        913 MiB with DFlash2, at 4,096 positions (the recurrent
                        state with its replay copies and the drafter's context; the
                        attention rows stay in place). On Qwen4,
                        Qwen3.8 and Muse Glimmer Direct the context comes first: the
                        count, given or default, shrinks to what fits beside the
                        context, down to 0 (logged with the numbers). Direct NemoChonk
                        (any N > 0) keeps two positions per lane in host memory: the
                        ends of the first and of the latest prompt it read
  --cards <PCI,..|id=PCI,..>  The cards of a Direct model by PCI address, 1 to 8. Each
                        holds the whole model and serves --parallel requests of its
                        own at the context of one card: more cards take more users,
                        not a longer context. A request goes to the card with the
                        fewest, or to the one that holds its chat. On Qwen4, Muse
                        Glimmer and the Qwen3 family Direct (there in prompt tiles
                        of 512 rows) with --parallel 1 all cards read a
                        prompt of 8,192 tokens or more together while no other
                        request runs, and one of them reads on alone when another
                        comes. Not yet with more requests a card, images, audio,
                        steering or readouts, which one card reads as before.
                        NemoChonk is split over its cards instead. A table in
                        host memory (--ple-tier) is there once for all cards.
                        Needs GAUDIUM_CARD_LAUNCH, and does not go with the card
                        queue, embeddings or DFusion
  --parallel <N|id=N>   Requests a model runs at once (default: 1; at most 16 for
                        generation, up to 64 for embedding models and on the Direct
                        engine; pass <id>=<N> for a
                        single model on mixed servers): each in a
                        lane of its own (its own K/V rows, recurrent state and prefix
                        reuse), the decoding lanes in each compatible group
                        (speculative verify or K = 0) stepped together in one launch
                        that reads the weights once. Every stream is token-identical
                        to the same request run alone. Further requests wait in
                        arrival order; a request with images runs alone; one with
                        sampling penalties, logit_bias, structured output or logprobs
                        decodes in its lane at K = 0 alongside other K = 0 lanes.
                        The lanes share the
                        context (--max-ctx / --model-ctx is their total; each lane gets
                        an equal share in whole chunks of 4096, and a total below 4096
                        per lane is refused): a load that cannot plan N lanes of their
                        share is refused with the numbers. A request goes to the
                        free lane where it takes over the most of its prompt for the
                        least of another conversation's rows. Dense Qwen3 /
                        Qwen3.5 / Qwen3.8 models and Qwen3.5-MoE (dense or routed,
                        uncached or on-card Packed/Hot cache; text or vision) without
                        a drafter (K = 0), with a DFlash2 drafter or their own MTP
                        head (plus DSpine on dense models), with verify rows that are
                        replayed or checkpointed:
                        lanes take the replay form (no per-row state copies, about
                        2 GiB less per lane on the 27B) unless GAUDIUM_GDN_VERIFY
                        names a form. With replay each lane verifies at a width of
                        its own, the narrowest or the widest --draft-k, chosen every
                        step from its own acceptance and the measured step times;
                        with checkpoint every lane steps at the narrowest. Inkling 2
                        models (dense or routed, text or vision) run parallel lanes at
                        K = 0 or with batched MTP (--draft-model <id>=mtp). Direct
                        NemoChonk admits 1 to 16 lanes when memory fits. Other models
                        are served with one lane (the log says why). /props total_slots
                        and /slots show the lanes. With --cache-ram, models with a
                        host-RAM tier (Qwen3/3.5/3.8, and Direct Muse Glimmer,
                        Gemma 4 and Qwen4) share one host-RAM store across lanes,
                        while Inkling 2 reuses its on-card prefix rings and
                        NemoChonk its own two kept positions per lane
  --max-choices <N>     Choices a chat completion may ask for with n (default: 8; at
                        most 64); a larger n is refused with a 400. A greedy request
                        runs once and returns that stream as every choice; sampled
                        choice i runs with seed + i (mod 2^64) and is token-identical
                        to the request sent alone with that seed and n = 1. With
                        --parallel the choices run in lanes beside each other, each
                        later one copying the prompt's rows up to the last whole
                        prefill tile from the lane that prefilled it; with one lane
                        they run one after another, each later one resuming from
                        the position the lane kept. usage counts the prompt once.
                        n > 1 with thinking_budget_tokens is refused (400), and the
                        completion endpoints take n = 1 only
  --turn-prefill        After a reply, read the opening of the conversation's next
                        turn ahead (the conversation with the reply, up to where the
                        next message starts), so the next request resumes after the
                        previous reply instead of prefilling it again. It starts once
                        no request has come for half a second, in the lane that holds
                        the conversation, and a request that arrives stops it behind
                        the prompt block at work (512 tokens at most on Direct
                        engines, 1,024 on Gemma 4 and Muse Glimmer). It takes no
                        memory and no other conversation's rows, and the next
                        request's output is that of a whole prefill, also in a
                        conversation with images, videos or audio, which are not
                        encoded again. It expects a reply back with its
                        reasoning unless the client sent the earlier ones
                        without. Not read ahead:
                        requests with "cache_prompt": false, chats whose last
                        request was steered. A change of the steering throws away
                        what was read. The turn_prefill object of /props counts the tokens
                        read, used and thrown away. Engines with prefix reuse;
                        default: off
  --cache-ram <GB>      Host memory for prefix reuse when the card no longer holds a
                        conversation: after another conversation, another model, or
                        the idle release (--idle-park). What a request could resume
                        from (K/V rows of the prompt, the state at its kept positions)
                        is copied to host memory after the response, and copied back
                        instead of prefilled when that is faster by the engine's own
                        measured rates; the output is that of a whole prefill. GB may
                        be a decimal; 0 = off. Default: a quarter of the host memory
                        available at start (the smallest of what the host and the
                        control groups above the process have left; version 1 and 2
                        memory controllers are read). No default is taken, and the
                        cache is off, when a memory limit of the process cannot be
                        read: name a budget to turn it on there. Memory is taken as
                        prefixes are saved and given back when they leave. A full
                        cache first gives up kept positions, of the conversation
                        used least recently first, but never its newest one and the
                        one behind the turn before; then that whole conversation.
                        /props counts both. A budget that does
                        not fit in what is available is refused at start with the
                        numbers. While a model is loaded, 256 MiB of pinned transfer
                        buffers come on top, and 128 MiB for a moment at each load;
                        all of it is asked for against what the host has left at that
                        moment, and an engine that cannot have it serves without the
                        cache. Direct NemoChonk uses the server store across
                        loads and streams one stage at a time through existing
                        transfer buffers. Other Direct models keep their cache
                        in their worker until unload. Needs
                        --prefix-cache > 0; about 64 KiB per token and 0.15 GiB per
                        kept position for a 16-attention-layer, 48-DeltaNet-layer model
  --response-store <N>  Responses POST /v1/responses keeps in host memory for GET
                        /v1/responses/{id}, its input_items and previous_response_id
                        (default 1024; 0 = off: a request with
                        previous_response_id is refused). A request with store: false
                        is never kept, nor one deleted while it is generated (the
                        DELETE cancels it). When the store is full the oldest responses
                        leave first; a response larger than the whole store is not kept.
                        Response ids carry 128 random bits
  --response-store-mb <MiB>
                        Bytes the response store may hold, in MiB (default
                        256). Each response is held as serialised JSON (its
                        response object and its conversation's input items) and
                        counts those bytes, its id three times and 256 bytes of
                        overhead. The request contexts of the responses being
                        generated are counted apart and bounded to this size plus the
                        256 MiB request limit; a request past that bound gets a 503
  --queue-config <file> Card-queue settings, re-read on every turn (or GAUDIUM_QUEUE_CONFIG;
                        default: queue.conf in the parent of GAUDI_LIVE_DIR, the card-lock
                        state dir). Keys: group_max_wait_min (default 45), group_max_skips
                        (default 3): a request for the loaded model may run ahead of older
                        requests until one of them has waited that long or been passed over
                        that many times (a request a --parallel lane session admits
                        counts too: the session then lets its lanes drain and hands
                        the card on)
  --card-queue <tool>   Join the card queue like any job (docs/card-sharing.md): the
                        server opens the card only after the queue's tool <tool>
                        ('<tool> lock' exits 0) granted it, never writes the queue's
                        holder record itself, gives the card back by the verified
                        idle rules below, and gives the lock back only once the
                        card's control node shows no compute context. A request while
                        the card is elsewhere waits in the queue; /gaudium/engine and
                        the Web UI show 'waiting for the card, position N, about T s'.
                        Replaces --idle-park (refused together). Off by default
  --card-queue-dir <dir> The queue's state directory (default: GAUDI_CARDLOCK_DIR, else
                        the parent of the directory <tool> lives in)
  --card-owner <name>   The server's owner name in the queue (default: GAUDI_CARD_OWNER,
                        else server/gaudium)
  --card-lease <min>    Minutes each renewal asks for (default 10, at most 10 in the user
                        and express lanes); renewals, each also a
                        heartbeat, run every 30 s while the server holds the card
  --card-lane <lane>    user (default; the queue's priority lane: first in line, never
                        interrupting the holder), express or normal. user needs a queue
                        tool whose 'version' is 2 or later; with an older one chats go
                        in the normal lane
  --idle-yield <secs>   With --card-queue: give the card to a waiting job after this
                        many seconds without a request (default 60)
  --card-fair-wait <secs> Once the oldest waiting job has waited this long, a pause of
                        --card-fair-pause seconds is enough to yield (default 600; 0 =
                        off)
  --card-fair-pause <secs> See --card-fair-wait (default 10)
  --card-fair-max-wait <secs> Once the oldest waiting job has waited this long, no
                        request starts until the card has gone back: it goes as soon
                        as the running ones end, whatever the pause, and the chats
                        that wait queue again behind that job (default 0 = off)
  --card-telemetry <src> Card power, temperature and utilization in the readout,
                        sampled every 2 s off the request path (default off). src:
                        hlml or hlml:<library> (the vendor management library,
                        loaded at run time; its utilization is derived from power
                        and can exceed 100%), or mW:<path> / uW:<path> (a power
                        sensor file, power only). A failing source shows why in
                        the readout and is tried again
  --card-telemetry-device <n> The management library's device index (default 0)
  --idle-release <secs> With --card-queue: give the card back after this many idle
                        seconds when nobody waits (default 1800; 0 = keep it). hold
                        (POST /gaudium/engine) beats every idle rule
  --draft-model <id=dir> Drafter checkpoint for model <id>: speculative decoding, output
                        token-identical to K=0 (repeatable, one per model). The kind
                        follows the directory name: a block drafter when it contains
                        dflash or is a DFlash2 drafter's GGUF file (7 drafts per
                        launch; Gemma 4: its whole block or half of it), a model's
                        own drafter when it ends in -assistant
                        (4 drafts; alone on one lane of Direct Gemma 4 it
                        makes 6 or 3), otherwise DSpine. <id>=mtp
                        drafts with the model's own MTP head (no checkpoint; 4 drafts,
                        3 in the routed mixture-of-experts form; an Inkling 2 model:
                        its block drafter, 1 draft in its routed form, 7 dense, as
                        --spec mtp finds it). Direct NemoChonk uses MTP-3 when the
                        checkpoint includes it. <id>=off disables drafting for that
                        alias. Requests may select K=0 with gaudium_method "0".
                        A request with presence / frequency / repetition penalties
                        or logit_bias, or with structured output, has its tokens
                        picked on the host from the logits, over every generated
                        token, reasoning included. It keeps the drafter with
                        DSpine and DFlash2 chain drafters on Qwen3 / Qwen3.5 /
                        Qwen3.8 and with Muse Glimmer Direct on its lanes, and
                        decodes at K=0 elsewhere; the tokens are the same
                        (docs/server.md). Structured output is chat
                        response_format json_object / json_schema, function tools
                        with "strict": true, Messages output_config.format and strict
                        tools, and Responses text.format and strict function tools:
                        each answer token is masked to what the schema admits; the
                        reasoning stays free
  --moe-form <id=f>     Mixture-of-experts model <id>: auto (default: routed for
                        Inkling 2 and Qwen4-MoE when supported, dense otherwise),
                        dense or routed (faster decode, its own token stream)
  --moe-cache-mb <id=MB>  Routed experts of model <id> (with --moe-form <id>=routed): at
                        most MB MiB of HBM, the prefill's staging included (0 = off);
                        --moe-cache-tier says where the rest is kept
  --moe-cache-host-mb <id=MB>  Host memory model <id>'s spilled experts may take
                        (default: no cap; fewer layers spill when it is lower)
  --moe-cache-tier <id=t>  Where model <id>'s experts past --moe-cache-mb are kept: auto
                        (default), hot, packed, packed-slots or slots (see
                        run --moe-cache-tier)
  --moe-lanes <id=off|on> Serve mixture-of-experts model <id> with --parallel lanes
                        (default: on for Qwen3.5-MoE with K=0, its MTP head, or a
                        DFlash2 drafter, dense or routed, text or vision, and
                        uncached or on-card Packed/Hot --moe-cache-mb; pass <id>=off
                        to force one lane).
                        Host-spilled expert slots stay at one lane. Its batched
                        steps take minutes each to compile and a load or a
                        request waits for them: run --serve --build-cache
                        with the same options first. Several streams gain with K=0
                        or MTP; with a DFlash2 drafter one lane serves as many tokens
  --model-ctx <id=N>    Context size for model <id> instead of --max-ctx: the total of
                        its --parallel slots, as for --max-ctx. A model
                        whose context no load can run is refused at the start, with
                        the numbers: the server serves its other models and answers
                        requests for this one with the reason, and does not start if
                        no model is left (a Qwen4-MoE model: one past what its block selection
                        ranks, or whose memory plan for the served lanes, counted with
                        the workspace of its recipes already in the recipe cache, is
                        larger than the card's HBM); the exact plan is checked at load
  --embeddings          Force embedding mode for checkpoints without auto-detected
                        embedding metadata (POST /v1/embeddings and /embeddings).
                        A model with a vision tower on a Direct engine also takes
                        objects in "input" ({"text", "image", "video",
                        "instruction"}), or one chat conversation in "messages"
                        instead of "input"
  --embed-batch <N|id=N> Packed token batch budget for embedding models (default: 512;
                        64 to 4096, aligned up to 64; zero persistent KV cache when
                        --max-ctx <= --embed-batch; supports <id>=<N>)
  --pooling <p|id=p>    Pooling strategy override for embedding models: last, mean, or
                        cls (default: checkpoint metadata; supports <id>=<p>)
  --effort-levels <id=l,..>  Reasoning-effort levels of model <id> instead of the ones
                        read from its chat template (each one the template renders
                        without raising): levels of minimal, low, medium, high,
                        xhigh, max, or none for no effort setting. /props advertises
                        them; a request's reasoning_effort goes to the nearest one
  --precision <id=p>    Weight precision of model <id>: auto (default), bf16, fp8 (a
                        BF16 checkpoint is quantised at load per output channel; give
                        its activation-scale table with --fp8-act). fp8 covers every
                        matrix of the layers; of Qwen4 it covers the routed experts
                        only, the rest stays BF16 and no table is needed (also
                        called hybrid-moe-fp8 or moe-fp8, which Inkling 2 takes
                        too), and fp8-all covers every matrix of its layers. Of
                        Direct NemoChonk, hybrid-moe-fp8 covers the routed experts
                        and the drafter's head, and fp8 also the dense blocks, the
                        shared experts and the recurrent mixers' two wide products;
                        its attention stays BF16 (see --nemochonk-direct). The
                        embedding, the output layer and the norms stay BF16. Or
                        lbf16 (opt-in lossless BF16 compression, 1-lane Direct
                        Muse Glimmer only: ~10.9 GiB less card memory, bit-exact
                        tokens, 0.73-0.77x decode and 0.71-0.83x prefill speed of
                        raw BF16; refused on other routes)
  --lm-head <id=p>      Readout-matrix (lm_head) precision of model <id>: bf16 (default),
                        fp8 or fp8-amax (opt-in FP8 codes for an untied Qwen3-family or
                        Qwen4-MoE model with FP8 weights or hybrid-moe-fp8: half the
                        matrix's bytes; its K=0 stream is its own and the reference of
                        its drafter; see --lm-head under generate)
  --draft-k <N[,N..]>   DSpine drafts verified per launch (default: 7,15 adaptive)
                        Requires a served DSpine model. MTP, DFlash2 and assistant
                        models keep their engine defaults on mixed servers.
                        A request turns drafting off for itself with
                        "gaudium_method":"0".
  --draft-gate <p> / --draft-gate-cut <p> / --draft-block <N> / --draft-lookup <L> /
  --draft-lookup-match <N> / --draft-lookup-branch <off|cut|root> /
  --draft-lookup-branch-min <N> / --draft-lookup-branch-low <N> /
  --draft-full-rows <R> / --draft-share-scratch <0|1>
                        Experiments, as under --generate, for every model with a
                        DSpine drafter. A model takes the options it can: the gate
                        and the lookup branch need a hybrid model, the row limit and
                        the shared scratch one stream (no --parallel); the others are
                        dropped for that model. --draft-lookup and
                        --draft-lookup-match also apply to DFlash2 drafters and
                        Qwen MTP heads (one stream, when a step of 32 rows has room
                        for the block and the rows): they get one more step width
                        that verifies the lookup rows. The output is unchanged.
                        --draft-lookup <id=L> sets it for one model (0: none, so
                        that model plans no memory for the wider step)
  --no-vision           Load no vision tower: every model is served text only. By default
                        a model whose checkpoint has a vision tower takes images (JPEG,
                        PNG, GIF, WebP, BMP as data: URLs) and videos (an animated GIF /
                        WebP, or a list of frames with their rate) in chat requests.
                        A GGUF model's tower is a projector file (mmproj*.gguf) beside
                        it (it takes images, no video); with none there it is served
                        text only.
                        Drafters that run with image input: DSpine, a Qwen model's
                        DFlash2 drafter and MTP head (dense or mixture-of-experts),
                        Inkling 2's own drafter and Gemma 4's -assistant drafter; a
                        model with another drafter is served text only (Gemma 4 takes
                        video on Direct-SCAL only)
  --vision-max-patches <N>  Largest image the vision tower is planned for, in the
                        model's patches (default: 4096; 16x16 pixels for Qwen3.5 / 3.8:
                        1024x1024 pixels, larger images are resized down to it; 20x20
                        for Inkling 2: an image of more than N/4 tiles of 40x40
                        pixels is scaled down to fit them; Gemma 4: an image is resized
                        to whole 48x48-pixel soft tokens of 9 patches, at most N/9 and
                        at most the checkpoint's own budget). The tower's device memory
                        grows with N^2 (about 160 bytes x N^2: 2.5 GiB at 4096).
                        It bounds the images of every model and asks for none: only
                        --model-vision keeps them where they do not fit
  --vision-max-tokens <N>  Image tokens one request may hold, all images and video
                        frames together (default: 16384; 10 KiB of device memory each).
                        The oldest images beyond it are left out with a note in the
                        prompt
  --audio-max-tokens <N>  Audio soft tokens one request may hold on a model with audio
                        input (Gemma 4 E2B / E4B / 12B; default 750: one 30 s clip,
                        the longest the E sizes take; 0: no audio input). The E
                        sizes' encoder (about 0.6 GB of weights) and its buffers are
                        planned for the longest clip this allows; it needs the model's
                        image path
  --ple-tier <SPEC>       Qwen4 PLE storage across HBM, RAM and NVMe (default auto).
                        On Direct Qwen4 (one lane or batched), loads into host RAM in
                        the background after ready (respecting cgroup/host memory and
                        --cache-ram), with parallel disk reads for uncached rows; HBM
                        tiers are refused before opening the card.
  --model-ple-tier <id=SPEC>  PLE storage override for one served model (Wave or Direct Qwen4).
  --model-vision <id=N|off|host[:N]>  The vision tower of model <id> instead of the
                        options above: its largest image in patches on the card, off for
                        text only, or host (optional :N patch cap) to run the image path
                        on the host CPU from system RAM with zero HBM planned for vision
                        (Qwen4-MoE, Qwen3.5 / 3.8 and Muse Glimmer; dynamic host working memory per
                        image, bounded by --vision-host-mb and available host RAM).
                        A Direct model whose images are only the default is served
                        without them (and without audio) where they do not fit, or where
                        several lanes would give up their last kept prompt position or a
                        wide prompt tile for them; a line at the start says so. With
                        <N> or host here they stay, or the start is refused
  --vision-host         Run supported vision towers (Qwen4-MoE, Qwen3.5 / 3.8, Muse Glimmer) on the
                        host CPU by default with zero HBM reserved (overridden per model
                        by --model-vision, which also asks for images: this says only
                        where they run)
  --vision-host-mb <N>  Host RAM budget in MiB for one host-vision image encode (default:
                        0 = automatic against available host/cgroup memory minus reserve;
                        images exceeding the budget are refused with HTTP 400)
  --vdec <mode>         Who decodes media: cpu (default: the processor, which takes H.264 of
                        the video files), auto (HEVC, VP9 and H.264 without CABAC on the
                        card, other H.264 on the processor) or gaudi2 (as auto, and
                        baseline JPEGs on the card). Neither auto nor
                        gaudi2 is proven safe for damaged files: headers and references
                        are checked first, but not the data inside a picture, and a
                        damaged video can make the card reset. Use them only for files
                        from people you trust. Direct models drive the decoder cores
                        themselves, others need libhvldec.so (GAUDIUM_VDEC_LIB)
  --vdec-cpu-hevc       Let the processor decode HEVC as well (off by default): in cpu mode
                        all of it, otherwise what no card can take
  --vdec-pool <SIZE>    Total split VDEC surface buffer pool across HBM and host RAM
                        (e.g. 512M, 2G, 16G; default: 512M)
  --vdec-split <h,r>    HBM vs host-RAM weight split for the VDEC pool (e.g. 0,1 for
                        0% HBM / 100% HMMU host RAM, 0.5,0.5 for 50/50, 1,0 for 100%
                        HBM within remaining margin; default: 0,1)
  --draft-beside <id=dir>
                        A second drafter for a Direct Gemma 4 model on one lane: a block
                        drafter beside the -assistant checkpoint of --draft-model, or the
                        other way round. Each step takes the one that brings more tokens a
                        millisecond on the text at hand. It is ahead where a text is
                        partly easy to guess. Against always having the better of the
                        two, 14 other texts took 3% more time on average, at worst 11%
                        (12B in FP8)
  --draft-fp8 <id=0|1>  Model <id>'s drafter layers in FP8 (1) or BF16 (0): DSpine of a
                        graph model, the Inkling 2 MTP head, Muse Glimmer Direct
                        (default: its target's format), DFlash2 of a Direct Qwen3 model
                        and the assistant of a Direct Gemma 4 one (default BF16). The
                        output is unchanged. A Direct
                        DSpine drafter takes its format from the model: the option is
                        refused there. GAUDIUM_DRAFT_FP8 sets it for every model of the
                        server but the Direct Qwen3 ones, which ignore the variable
  --fp8-act <id=file>   FP8 activation-scale table for FP8 model <id> (repeatable)
  --fp8-cache <id=dir>  Cache directory for model <id>'s quantised FP8 matrices
                        Direct Muse Glimmer and Gemma 4 keep those of each
                        checkpoint in a folder of its own there
  --kv-cache <id=d>     K/V cache of model <id>: bf16 (default), fp8 (half the bytes per
                        position), or k8v4 (opt-in calibration-free FP8-K + Walsh-Hadamard
                        INT4-V, 392 B/pos/head vs 512 fp8 / 1024 bf16). Dense Qwen3.5 / 3.8
                        hybrids, K=0, DSpine or DFlash2; its K=0 stream is the reference of its
                        drafter. fp8 uses <model_dir>-gaudium-pc/kv_scales.txt when present
                        or falls back to analytical Cauchy-Schwarz bounds. A Direct
                        Qwen3 or Qwen3.8 owner takes fp8 from 8192 positions a lane,
                        on one lane or several, and no table. With FP8 weights its
                        default is bf16-fp8: BF16 keys and FP8 values, which take a
                        quarter less memory and read long prompts faster than
                        bf16, which is closer to the BF16 model. With
                        --embeddings the default stays bf16, and on Qwen3.6 with
                        experts: it takes bf16-fp8 (long prompts and chats are
                        faster, the steps of short chats slower), but no fp8
                        Qwen4 Direct takes bf16-fp8 on one lane or several with
                        every weight format (default bf16), but no fp8
                        Muse Glimmer Direct keeps BF16 keys and takes bf16 or, with
                        FP8 weights, bf16-fp8, its default there
                        Gemma 4 Direct takes fp8 for its global layers, and no table
  --indexer-cache <id=d>
                        Sparse-attention indexer key cache of model <id> (NemoChonk Direct):
                        fp8 (default, group-128) or bf16
  --kv-scales <id=file> K/V calibration of model <id>: path or 'auto' for calibration-free
                        analytical bounds (default: <model_dir>-gaudium-pc/kv_scales.txt
                        if present, else analytical)
  --rope-scaling <id=s>  Positions of model <id> past the context it was trained on:
                        auto (default), off, yarn or yarn:FACTOR, as for --generate
  --api-key <key>       Optional Bearer / X-Api-Key auth token (or GAUDIUM_API_KEY)
                        Only the Web UI's files, GET /health and OPTIONS go without it.
                        GET /health answers 503 with "reason":"card_closed" once
                        the card stays closed after a fault, otherwise 200
  --a2ui                Offer A2UI 1.0 interfaces (or GAUDIUM_A2UI=1): a chat request that
                        declares its renderer in the field gaudium_a2ui (true, or an
                        object with supportedCatalogIds) gets the instructions that teach
                        the model to write <a2ui-json> interface blocks in its reply;
                        the Web UI then offers interactive interfaces in its settings.
                        GET /gaudium/a2ui shows what is offered and the instructions.
                        Requests that declare nothing are unchanged
  --a2ui-prompt <file>  Read the A2UI instructions from <file> instead of the built-in
                        text (or GAUDIUM_A2UI_PROMPT), and re-read it whenever it
                        changes: edits apply to the next request, no restart. A file
                        that is missing, empty, over 256 KiB, not UTF-8 text, or that
                        never names the <a2ui-json> tags is not used: the last good
                        version (or the built-in text) stays, the reason is logged and
                        shown under instructions_source in GET /gaudium/a2ui
  --ghost-drafts        Offer ghost drafts: a streamed chat request of one choice that
                        asks with the field gaudium_ghost: true is shown the drafts each
                        speculative step verifies while the step runs (a gaudium_ghost
                        member on its chunks: the step's drafts as text, then how many
                        became text and how many faded). Read-only: the tokens are the
                        same with it on or off. /props says ghost_drafts when it is on;
                        the Web UI then offers it in its settings. Requests that do not
                        ask are unchanged. On Direct every model that drafts shows them,
                        also with --parallel, except NemoChonk, which refuses the option
                        when served alone. Of the graph engines only the Qwen one
                        does, for chain DSpine / MTP steps without --parallel
  --xray                Offer the Web UI's X-ray mode (default: off): the page then shows
                        a toggle that asks for logprobs with each reply and shades every
                        token by the model's confidence, with the alternatives on hover
                        and a fork from any of them. Without it the page shows no toggle
                        and never asks for logprobs; API requests are not affected
  --tls-cert <file>     Serve HTTPS as well: the PEM certificate (with its chain) for
  --tls-key <file>      the server, and its unencrypted PEM private key. HTTP and HTTPS
                        then share the port, and a plain-HTTP request is answered with a
                        redirect to https on the same host and port (see --tls-http).
                        Opened over https the Web UI may use the microphone and the
                        clipboard from other machines. TLS comes from the system's
                        OpenSSL 3 (libssl.so.3), loaded when asked for: without it the
                        server starts, says that HTTPS is not offered, and serves plain
                        HTTP. Behind a front end that ends TLS itself give neither option
  --tls-http <mode>     What plain-HTTP requests get while HTTPS is served: redirect
                        (default) sends clients on other machines to https with a 308
                        (method and body kept; a missing or malformed Host header is a
                        400) and answers clients on this machine's loopback interface
                        (local tools; their traffic never leaves the machine); strict
                        redirects every client, loopback included; allow answers plain
                        HTTP from every client as well (tools elsewhere that cannot
                        speak HTTPS)
  --hsts-max-age <secs>  max-age of the Strict-Transport-Security header every response
                        over HTTPS carries (default: 86400, one day; at most 63072000).
                        A browser that saw it uses https for this host name, on every
                        port, until it expires; 0 tells browsers to forget it. No
                        includeSubDomains, no preload. On --port 80 the default is 0
                        and a nonzero value is refused (browsers would send http://
                        links to port 443)
  --http-max-header-kb <KiB>  Bytes the request line and headers of one request may
                        take (default: 64). A request past it is answered 431
                        before the API key is checked; also bounds a chunk-size line
  --http-max-headers <N>  Header lines one request may carry (default: 100); past
                        it the answer is 431. A folded header line (one starting
                        with a space or tab) is always a 400
  --mcp-proxy           Offer the MCP proxy (/cors-proxy) to the Web UI: the server
                        makes the requests to an MCP server instead of the browser (for
                        servers without CORS headers, servers only this machine
                        reaches, and plain-http servers used from an https page). Off
                        by default. It needs the targets it may reach (the two options
                        below); requests need the API key when one is set; a page of
                        another site cannot drive it, and a request must name this
                        server (see --server-name). GET /gaudium/proxy shows its
                        settings and last decisions. The Messages API's mcp_servers
                        (the MCP connector: the server runs those tools itself) go
                        through it too, under the same site rule, lists and limits;
                        without --mcp-proxy a request with mcp_servers is refused
  --mcp-proxy-allow <list>  Targets the proxy may reach, comma separated (repeatable):
                        host, host:port, *.domain, an address, an address range
                        (192.0.2.0/24), or * for any target (* needs --api-key). Each
                        address a target resolves to must be public, and the
                        connection goes to the address that was checked
  --mcp-proxy-allow-private <list>  Targets that may be reached although their address
                        is loopback, private or link-local: the same forms without *
                        (localhost:8931, 127.0.0.1, 192.168.0.0/16). An entry here
                        also allows the target, so an MCP server on this machine
                        needs this option only
  --server-name <list>  Names this server is opened by, comma separated (repeatable),
                        for the MCP proxy: its requests must name the server (Host and
                        any X-Forwarded-Host or Forwarded host) by an address,
                        localhost, a name given here, or a DNS name of the HTTPS
                        certificate; any other name is refused, so a page of another
                        site cannot point its own name at this server (DNS rebinding).
                        Give the name the Web UI is opened by, and a front end's
                        public name
  --mcp-proxy-max-mb <N>  Largest response the proxy passes on, in MiB (default: 64)
  --mcp-proxy-timeout <secs>  Longest silence of a target, or wait on a page that
                        stopped reading, before the proxy gives up (default: 600).
                        An idle event stream gets a comment line every 20 s so
                        that a front end does not cut it
  --mcp-proxy-ca <file>  PEM certificate authorities the proxy trusts for https targets
                        besides the system's (an MCP server with a private certificate)
  --pdf-max-mb <N>      Largest PDF read from a request, in MiB (default: 32). PDFs
                        arrive as Messages document blocks (base64, or a url fetched
                        through the MCP proxy's rules when --mcp-proxy is on), as
                        chat file parts (file_data) and as Responses input_file parts
                        (file_data, or a file_url fetched as a document url is), each
                        also as an uploaded file (file_id); the model reads their text
                        layer, page by page. On a model that takes images, a page
                        without text (a scan) is read as the images it draws, within
                        the model's media limits. A PDF that gives neither text nor
                        an image, an encrypted one, or one over a limit is refused
                        with a 400 that says why
  --pdf-max-pages <N>   Most pages read from one PDF (default: 500)
  --pdf-max-inflate-mb <N>  Most bytes one PDF's streams may decode to, in MiB, every
                        read of a stream counted, filtered or not (default: 256).
                        Also, each on its own: the most bytes its object parses may
                        read and their objects take, and the most text it may yield;
                        the text all the documents of one request keep together is
                        capped at the same number
  --pdf-max-forms <N>   Most form XObjects one PDF may draw, all pages together, a
                        form drawn again counted again (default: 100000)
  --pdf-max-work <N>    Most steps of work the reader may take over one PDF's
                        structure, whatever the kind (default: 20000000): each
                        page-tree node visited, object resolved, stream read, filter
                        stage, array element, width or CMap entry and content-stream
                        operator is a step, counted again each time it is reached
  --pdf-max-heap-mb <N>  Most heap the reader may hold while it reads one PDF, in
                        MiB, as the allocator counts it on the reading thread
                        (default: 1024): checked at every charge of the budgets above,
                        so memory no budget covers is still refused. The documents of
                        one request hold at most this much together, each read
                        counted with what the request held before it
  --pdf-max-docs <N>    Most documents (PDFs and text files, Messages document blocks,
                        chat file parts and Responses input_file parts) one request may
                        carry (default: 100)
  --loop-guard <off|R,T>  The repetition guard (default: 4,2048). A reply that repeats a
                        passage over and over is cut: once its last tokens have
                        repeated the same passage (up to 2048 tokens long) R whole
                        times and for at least T tokens. The cut reply ends as one
                        that ran out of tokens (finish_reason "length"; with tool
                        calls already in it, "tool_calls"), and its
                        details say so (gaudium.loop_guard). A reply that is not cut
                        is not changed, and every decode method and lane is cut at
                        the same token. off: no reply is watched. A request sets its
                        own with gaudium_loop_guard (false, true, or
                        {"repeats": R, "tokens": T}); docs/server.md 7.9
  --verbose             Print server, HBM, and recipe diagnostics
  --debug-endpoints     Serve the debug endpoints: GET /gaudium/requests lists the
                        last 64 chat requests (job, reply id, endpoint, model,
                        streamed or not, still running or not, and the newest request
                        event: phase, timings, token counts; never prompt or reply
                        text). Off by default: the path answers 404. Needs the API key
                        when one is set
  --files-dir <dir>     Serve the Files API (/v1/files: upload, list, get, content,
                        delete) with its files kept in <dir>, also across restarts, and
                        take file_id sources in chat, Messages and Responses
                        (input_file, input_image) requests. A request with an
                        anthropic-version or anthropic-beta header gets the Messages-API
                        shape, any other the OpenAI shape. With --api-key a file belongs
                        to the key that uploaded it. Off by default: the paths answer 404
  --files-quota-gb <N>  With --files-dir: GiB all files may hold together (decimals
                        allowed; default: 16), uploads in progress included. An upload
                        that does not fit is refused; a start whose files already hold
                        more is refused (docs/files-api.md)
  --files-max-mb <N>    With --files-dir: largest single file in MiB (default: 512)
  --files-max-count <N> With --files-dir: most files the store holds, whatever their
                        size (default: 10000), uploads in progress included. An upload
                        past it is refused; a start with more files is refused
  --files-max-uploads <N>  With --files-dir: most uploads in progress at once
                        (default: 16); one past it is answered 429
  --files-min-rate-kb <KiB/s>  With --files-dir: slowest an upload may arrive, averaged
                        from 30 s after it began (default: 32; 0 = no minimum). A
                        slower upload is cut off, so slow clients cannot hold the
                        quota or the file count. An upload of unknown size (chunked)
                        reserves 4 MiB and grows its reservation as its bytes arrive
  --batch-dir <dir>     Serve request batches (/v1/messages/batches and /v1/batches, the
                        latter reading its input from and writing its results to the
                        Files API) with every batch kept in <dir>, also across restarts.
                        A batch's requests run one at a time behind interactive ones, only
                        on a resident model, and never keep the card from the idle rules
                        (docs/batches.md). Off by default: the paths answer 400
  --batch-quota-gb <N>  With --batch-dir: GiB all batches may hold together, requests
                        and results (decimals allowed; default: 8)
  --batch-max-requests <N>  With --batch-dir: most requests in one batch (default: 10000)
  --batch-max-mb <N>    With --batch-dir: most MiB of requests in one batch (default: 256)
  --batch-keep-days <N> With --batch-dir: days an ended batch is kept (default: 29)

  GAUDIUM_MODEL_REGISTRY Private model management directory for supervised servers.
Live status environment variables:
  GAUDI_LIVE_DIR        Job JSON directory (GAUDI_LIVE=0 disables this copy).
                        Device engines also report to an installed /etc/gaudium-live link.
                        Neither setting disables the card-lock check (GAUDI_CARDLOCK_DIR).
  GAUDIUM_LIVE_ROOT     Used when GAUDI_LIVE_DIR is unset: the records go to
                        <root>/.cardlock/live
  GAUDI_LIVE_TAG        First part of the record's file name, <tag>.<pid>.json (default:
                        the host name)
  GAUDI_CARD_OWNER      Owner name written in the record (default: server/<engine>). The
                        engine opens the card only while there is no card-lock holder
                        record, or the record names this owner and is not STUCK; it
                        notes its phase only in such a record of its own (never creates
                        one); without this variable no record is the engine's own
  GAUDIUM_CARD_CONTROL  The control node of this process's card (/dev/accel/accel_controlD<N>),
                        asked for its memory and, with --card-queue, whether a compute
                        context exists. Default: the machine's only card. With several
                        cards a load is refused until one is named here, or when the
                        driver opens another one. scan:<file> with --card-queue: look for
                        processes holding <file> (tests)
  GAUDI_CARD_BEAT, GAUDI_CARD_YIELDS  Set by the server for the queue tool it runs
                        (--card-queue): the renewals are heartbeats, and the holder
                        gives the card back by itself when a job waits
  GAUDIUM_MOCK_DEVICE   With --mock-engine: <file>[,<seconds>]: hold <file> open as a fake
                        device while the mock engine is loaded, and take that many
                        seconds to load (card-sharing tests)
  GAUDI_CARDLOCK_DIR    Card-lock directory whose holder record the engine reads before
                        it opens the card and notes its phase in (never creates or
                        removes; default: the parent of a records directory named `live`,
                        even when the records are off or that directory does not exist)
  GAUDI_CARD_NO_HBM_REPORT  1 = do not publish the device memory in use to
                        /dev/shm/mem_usage_accel<N>
  GAUDI_CARD_ACCEL_INDEX  The <N> of that file (default: the number of the card in use).
                        It names the card as well where GAUDIUM_CARD_CONTROL does not

Engine environment variables:
  GAUDIUM_SPEC_DEFER    1: collect each dense Qwen speculative step before submitting the next
  GAUDIUM_REQUEST_RESET Device state zeroed before each request: auto (default), dirty
                        or full (see --request-reset under Generate options)
  GAUDIUM_UPLOAD_DIRECT 0 = never read weight files with direct I/O at load (default:
                        weight bytes that are not in the page cache are read directly)
  GAUDIUM_LOAD_THREADS  Direct load thread count when --load-threads is absent
  GAUDIUM_RATTLE        Only in a build with the feature rattle (tools/rattle/cargo): the
                        language of the parts that exist in two. rattle (default), rust,
                        or both = run each call in both, compare the answers, use Rust's
  GAUDIUM_ACQUIRE_RETRIES  Attempts to acquire the card at start, 2 s apart (default: 10)
  GAUDIUM_PIN_STALL_S   Seconds per started GiB a pin of host memory for the device may
                        take before the log says [pin] STALL with the host's memory
                        figures, again at every further deadline (default: 60). Report
                        only: the engine goes on waiting. A pinned region of 1 GiB or
                        more, or with a slow piece, gets one [pin] line with its times
  GAUDIUM_CIRCUIT_BREAKER_TEST_NAN  Test hook: <n> plants a NaN in decode step n of
                        every request (0 = the first) where --circuit-breaker reads it
                        (the host-read logits row; with --circuit-breaker-nic the row
                        the NIC core scans, which nothing reads after its step)
  GAUDIUM_PREFILL_LOGITS_DUMP  A grading tool (Gemma 4): <dir> writes every request's
                        logits row for the token after the prompt (BF16, one value per
                        vocabulary entry) to <dir>/logits-<n>.bf16, n counting the
                        process's requests from 0 (tools/steer/dimmer.py card reads
                        them for the divergence a steering dose causes)
  GAUDIUM_RADAR_DUMP    1 = --generate prints every readout of the NIC-core features of a
                        request (default: a summary)
  GAUDIUM_CARD_LAUNCH   The command that starts a program with one card in its sight, for
                        --cards: {pci} and {module} in it stand for the card's address
                        and module number, and the program follows it (no default)
  GAUDIUM_CARD_BOARD    A file in host memory, new for every start, over which 2 to 8
                        processes on a card each read the prompt of --generate
                        --q4-direct together, block by block in turn. All get the same
                        request, and GAUDI_CARD_STAGE_RANK (0 writes the reply) and
                        GAUDI_CARD_WORLD_SIZE. Without pictures, kept prompts,
                        readouts and steering (default: one card)
  GAUDIUM_STEER_ROWS_DUMP  A calibration tool (Gemma 4 with --steer): <dir> writes the
                        steered layer's rows of the last 16 tokens of every prompt
                        whose reading is taken (BF16, before the projection) to
                        <dir>/rows-<n>.bf16, n counting from 0 (tools/steer/dimmer.py
                        reading makes a prompt reading from them)
  GAUDIUM_STEER_VERIFY  1 = Direct steering diagnostic: read back the unsteered and
                        steered residual rows at the steering layer after each decode
                        step and verify every BF16 element against host arithmetic
  GAUDIUM_DIRECT_STOCK_CONFIG  Absolute stock-sram.json path for stock Qwen3.8
                        and Muse Glimmer server workers alongside Qwen4.
                        Overrides the inherited SCAL patch and clears the private
                        image path in those children only.
  GAUDIUM_DIRECT_ROUTED_PROFILE  Absolute directory with the config.json and
                        images/ of the G2R1 Reports MME image, alone or beside
                        the NIC image (a --q4-direct-nic profile), for the server
                        workers of Direct models that route experts. Unset:
                        they inherit SCAL_CFG_OVERRIDE_PATH and
                        HABANA_SCAL_BIN_PATH. Needed beside --mme-buckets-v2.
                        An --ik2-direct model or Qwen3.6-35B-A3B on several
                        lanes has 224 MiB for commands instead of 128: the
                        server makes it a private
                        copy of a profile with the NIC image. One without that
                        image needs a config-wide.json.
  GAUDIUM_LANE_STORES   0 = several lanes of a Direct engine
                        keep their prompts in the lanes alone, not on the
                        card beside them (--prefix-park-gb), in host memory
                        (--cache-ram) or on disk (--prompt-store). Default: they do.
  GAUDIUM_SHARED_TABLES  Where a worker of --cards finds the lookup tables its server
                        keeps in host memory once for all cards, with commas between
                        them. The server sets it for each worker it starts.
  GAUDIUM_DIRECT_CACHE_RAM  Bytes of host memory a Direct worker may keep
                        prompts in. The server sets it for each worker it starts:
                        what its other models have left of --cache-ram.
  GAUDIUM_MG_KERNELS    Directory of the Muse Glimmer Direct-SCAL TPC kernels
                        (mg_*_gaudi2.o). Without it they come from --kernels
                        where it holds them, else from mg-kernels beside the
                        binary or build/mg-kernels.
  GAUDIUM_MG_DRAFT_DEBUG Set (any value) = log per-cycle Muse Glimmer DFlash2
                        draft/target token comparisons to stderr.
  GAUDIUM_MG_PF_PROF   Tile starts, e.g. 7680,32256 = after a Muse Glimmer load, print the
                        host and device time split of single and paired prefill tiles there,
                        and of a one-row step and a drafted block.
  GAUDIUM_MG_PF_PAIR   0 = disable two-tile staggered MME/TPC paired prefill on Muse Glimmer
                        Direct and run single 512-row prompt tiles.
  GAUDIUM_MG_LANE_PAGES  1 or 0 = batched Muse Glimmer Direct lanes of 8192 tokens
                        or fewer use, or do not use, the paged layout, which reads
                        prompts in 512-row tiles between the other lanes' steps
                        (default: up to 16 lanes use it; more keep the single-shot
                        layout, which reads a prompt one row per step).
  GAUDIUM_DIRECT_SKIP  mme or tpc = timing run: build the prompt programs of Muse
                        Glimmer and every program of Qwen3.8 Direct without the
                        matrix-engine operations or without the kernel launches. The
                        output is meaningless; a Muse Glimmer load uploads no weights
                        and ends after GAUDIUM_MG_PF_PROF.
  GAUDIUM_DIRECT_OP_PROF  1 = at the load of a Muse Glimmer Direct model print what
                        each operation of its prompt, step and drafter programs costs
                        run alone, a launch and the first one, beside the time the
                        program order counts for it and the operations it waits for,
                        and what some of them cost together.
  GAUDIUM_DIRECT_PROMPT_ROWS  <rows>[@<position>] = test run: at most this many prompt
                        rows in one program of Muse Glimmer Direct from the position
                        on (1, 16, 512, 1024). The reply must not depend on it.
  GAUDIUM_DIRECT_STEP_ORDER  listed or critical = the launch order of the operations of
                        Inkling 2 Direct decode steps. listed keeps the order the step was
                        lowered in. critical: between two routed expert products, which keep
                        their places, the ready operation with the longest way to the end of
                        the step goes first, and matrix products and kernels take turns.
                        Default: critical on one card without a display, steering or a dump,
                        up to these loaded contexts per lane: BF16 weights and K/V with 1 lane
                        528,384 positions, with 2 lanes 135,168 and with 4 lanes 69,632; FP8
                        experts (BF16 otherwise) with 1 lane 262,144. All other loads: listed.
                        Only the launch order changes (token-identical). It holds
                        for one-row steps, drafter blocks, the rows that check drafts and the
                        steps several lanes share, not for prompt programs.
  GAUDIUM_DIRECT_STEP_PROF  first,count = print the device and host time of Muse
                        Glimmer Direct decode submissions first..first+count (one-row
                        steps, block passes and drafter programs, counted together)
                        and the host time of a draft cycle's parts between them. On
                        a one-lane --q3-direct model: the matrix-engine, kernel, joint
                        and idle time of those steps by kind of program (a prompt tile
                        that runs alone, its readout or a decode step; pairs of tiles
                        are not counted). On a --q4-direct-model: the same of the
                        steps that write, with the time of each kind of operation.
                        On exact NemoChonk, count cached decode and MTP submissions
                        together. Report MME and TPC queue coverage and time outside
                        both queues. Marked calls include trace costs. Set
                        GAUDIUM_NEMO_PROFILE=1 for stage and draft times, host gaps
                        between calls on a rank and mean accepted drafts in --generate.
                        Several windows: first,count;first,count.
                        Set at all (0,0), an --ik2-direct model also prints each
                        program it prepares and, at its end, its steps by shape
                        with their mean time.
  GAUDIUM_DIRECT_ENGINE_TRACE  <file> = of the steps GAUDIUM_DIRECT_STEP_PROF marks
                        on a Direct model, every other one runs unchanged while the
                        card notes when each vector core starts and stops, and the
                        others give the times of their queues. Every process writes
                        <file>.<process id>, a line of JSON a program. Marked steps
                        take longer, their tokens are the same, and the load does not
                        count its memory traffic. The matrix engines give no signals:
                        their work shows as time between kernels.
  GAUDIUM_PAGES_BENCH  Parts mme,tpc,unit,shapes,rows,dense,trace,overlap,numbers = before a Muse Glimmer Direct
                        load, time the building blocks of paged prompt attention on
                        scratch memory, print them and stop without loading a model.
                        numbers = compare each stage with the CPU instead.
  GAUDIUM_PAGES_BENCH_DENSE  KxN pairs, e.g. 6656x4096,6656x19968 = the projections
                        of the dense part (default: those of a 6,656-wide model).
  GAUDIUM_MG_TIMING    Set (any value) to log timing for the first four Muse Glimmer
                        DFlash2 cycles.
  GAUDIUM_MG_FP8_TRACE Set (any value) to log each layer's FP8 weight exponents and
                        scale table while a Muse Glimmer --precision fp8 load uploads.
  GAUDIUM_SYNAPSE_LIB   The SynapseAI library to load, tried before
                        /usr/lib/habanalabs/libSynapse.so and the loader's search path
  GAUDIUM_<KERNEL>_ELF  One TPC kernel's ELF file, read by the graph-compiler glue. When
                        unset, the engine sets it to that kernel's file in the kernels
                        directory
  GAUDIUM_W4_GLUE_DEBUG Set (any value) = the graph-compiler glue of the MoE W4 kernels
                        prints the tensor shapes of a node it refuses
Read when the engine is built, not when it runs:
  GAUDIUM_BUILD_COMMIT  The commit `gaudium --version` and the web page show after the
                        version (release builds set it; unset = the version alone)
SDK environment variables the engine reads and completes:
  GC_KERNEL_PATH        The engine puts its glue libraries first, keeps the entries
                        already there and adds the SDK's TPC kernel library
  HABANA_SCAL_BIN_PATH / HABANA_PLUGINS_LIB_PATH
                        Left as set; when unset, set to the SDK's usual directories if
                        those exist
  HABANA_SCAL_DEBUG_BIN_PATH
                        Must be unset for --mme-firmware and Direct-SCAL image checks
  HABANA_PROFILE        The SDK profiler's settings. --profile-steps sets its own when
                        this is unset
SDK environment variables the engine sets only with --no-comm-layer (left as they are
without it):
  ENABLE_EXPERIMENTAL_FLAGS  Set to true (the runtime takes INIT_HCCL_ON_ACQUIRE only with it)
  INIT_HCCL_ON_ACQUIRE  Set to false: the runtime skips its communication layer at the
                        device acquire
SDK environment variable the engine sets only with --check-placement:
  DUMP_POST_GRAPHS      Set to the flag's directory: the graph compiler writes its
                        record of each compiled graph there
Measurement switches of the graph compiler (not for serving; each is part of the recipe
fingerprints it touches):
  GAUDIUM_GC_SET        `NAME=value[,NAME=value..]`: graph-compiler settings applied to
                        the graphs this process compiles (set for the compile, then
                        restored); GAUDIUM_GC_ONLY limits them to recipes whose name
                        starts with one of its `|`-separated prefixes; GAUDIUM_GC_TRACE
                        prints each setting's previous value
  GAUDIUM_HALFPROBE_GC  Sets of such settings (sets separated by `;`) that --prefill
                        halfprobe=N times on the tile layers, each against the default
  GAUDIUM_HALFPROBE_SEQS_LIN / GAUDIUM_HALFPROBE_SEQS_ATTN
                        `name=order[;name=order..]`: node orders of the two-body
                        (DeltaNet / attention first half + second half) recipes for
                        halfprobe to time. An order is `B:node` runs (body F or G up to
                        and including the node, `*` = the rest) and `B=node` single
                        nodes, `,`-separated; a leading `~` orders only the named nodes
  GAUDIUM_HALFPROBE_NCH KV chunks the probe's attention recipes read (default 1; the
                        prompt must have filled them)
  GAUDIUM_HALFPROBE_CHUNK  1 = halfprobe also times the DeltaNet chunk GEMMs alone with
                        f32 and with BF16 operands
Qwen prefill environment variables:
  GAUDIUM_PREFILL       Prefill levers `k=v,..` when --prefill is not given (see --prefill
                        under Generate options). Changes the compiled tile recipes; with
                        BF16 weights streams may differ between settings at exact BF16
                        logit ties, s16 > 0 is not token-identical to s16=0.
  GAUDIUM_VERIFY_S16    Opt-in half-width (BF16 scores, 128-lane EXP16) decode/verify
                        attention core (1 = enable on BF16 KV layers; default off).
  GAUDIUM_DIRECT_ROW_SPLIT  0 = issue every row-wise step of a 512-row Qwen3.8 Direct
                        FP8 prompt tile whole. Default on: projections, recurrence
                        output norm and gate, SwiGLU and residual norms run as two
                        256-row halves so TPC and MME work overlap (token-identical).
  GAUDIUM_DIRECT_EARLY_TILES  0 = run the first 4,096 rows of a Qwen3.8 Direct FP8
                        prompt as 256-row pairs (256-row tiles where images are). Default:
                        aligned 512-row tiles from row 0, whose paged attention runs only
                        the KV pages they reach. Rounding differs between the two, so
                        long FP8 replies can be worded differently (not token-identical).
                        In tests both were equally close to BF16. 0 adds up to 0.2 s per
                        prompt and is only needed to reproduce older FP8 replies.
  GAUDIUM_DIRECT_LIST_ORDER  0 = issue the calls of each 512-row Qwen3.8 Direct FP8
                        DeltaNet layer in their fixed order. Default on: the order a list
                        schedule of estimated durations expects to finish first
                        (token-identical).
  GAUDIUM_DIRECT_PAIR512  0 = run one 512-row Qwen3.8 Direct FP8 prompt tile at a time.
                        Default on: two tiles run one layer apart, each pair of layers as
                        one program (token-identical).
  GAUDIUM_DIRECT_PAIR512_ORDER  list = list schedule both paired layers' calls together.
                        Default: each layer keeps its own order and the two engine queues
                        are merged (token-identical either way).
  GAUDIUM_DIRECT_PAIR512_SCORE  0 = merge the two tiles' engine queues by the earliest
                        finish without dispatch barriers. Default on: more merges are
                        scored with the barrier after every 64 matrix descriptors (only
                        the issue order changes; token-identical).
  GAUDIUM_DIRECT_DRAFT_SKIP  0 = compute the drafter context of every paired
                        512-row prompt tile. Default on: a tile whose drafter ring rows
                        a later tile of the same prompt overwrites skips that pass
                        (token-identical).
  GAUDIUM_DIRECT_SOB_AUDIT  N = after each Direct program read only the sync
                        counters it signals, and all eight every N programs and
                        before any result is read back. Default 64; 0 = read all
                        eight after every program (token-identical).
  GAUDIUM_DIRECT_MME_REPORTS  0 = the host reads the matrix engines' counters after
                        each Direct program of Qwen3.6 and Inkling 2 itself.
                        Otherwise their firmware sends them (token-identical).
  GAUDIUM_DIRECT_PROMPT_LOOKUP  0 = disable lossless host suffix prompt lookup
                        in Direct speculative decoding. Default 5 (minimum suffix
                        match length; 4..=32 = custom minimum; token-identical).
  GAUDIUM_DIRECT_FP8_VALUES  0 = Muse Glimmer with FP8 weights keeps BF16 attention
                        probabilities and V caches. Default on: both are FP8 for prompt
                        tiles, single tokens, drafted blocks and long-context lanes.
                        --kv-cache bf16 or bf16-fp8 wins over it.
  GAUDIUM_DIRECT_CSTAT  0 = store one maximum and one sum vector per row in the
                        softmax statistics of 512-row prompt attention. Default on:
                        three vectors per 64-row block, which the folds read instead
                        (bit-identical unless a score is NaN).
  GAUDIUM_DIRECT_DEVICE_CURSORS  0 = upload the page cursors of paired 512-row
                        prompt tiles from the host before each tile's attention
                        pages. Default on (with TALL_GLUE): each tile's query work
                        writes them on the card (token-identical).
  GAUDIUM_DIRECT_DIAGONAL  0 = run the whole last page of every paired 512-row
                        prompt tile. Default on (with TALL_GLUE and CSTAT): a tile
                        that starts fewer than 2048 keys into its last page copies
                        that page's visible keys and values aside and attends to
                        those only (token-identical).
  GAUDIUM_DIRECT_TALL_GLUE  0 = run the query copy, fold and output copy of each
                        attention layer of paired 512-row prompt tiles as programs
                        of their own. Default on: the sections around the layer's
                        pages carry them (token-identical).
  GAUDIUM_DIRECT_BF16_TAILS  0 = keep four pages in the last attention group of
                        Qwen3 Direct 512-row prompt tiles over BF16 keys and values.
                        By default spare command pages let the tile skip unseen pages.
  GAUDIUM_DIRECT_QK_AHEAD  0 = start every 4-page attention program of a 512-row
                        prompt tile with its own first score product. Default on:
                        the previous program of the tile computes it while its last
                        softmax runs (token-identical).
  GAUDIUM_Q4_DIRECT_PREFILL_COMMIT  1 (default) or 0, for Qwen4 Direct only. 1 =
                        one program per prompt width instead of two, and long
                        prompts read in tiles of 512 rows (256 or 128 where 512
                        do not fit). 0 is for comparisons: the same replies, but
                        the first 32,768 positions are read in steps of 8 rows,
                        which is slower. Setting 1 without --q4-direct is an
                        error.
                        On a routed server it applies to every Qwen4 Direct alias
                        and no other, with or without a drafter, at any context.
                        The lanes of --parallel always read prompts this way.
  GAUDIUM_Q4_DIRECT_PROMPT_BLOCK  Rows of a prompt that one-lane Qwen4 Direct reads
                        in one pass: several 512-row tiles whose routed experts
                        see the rows of all of them at once. 1024 or 2048
                        (default), 0 = single tiles. Same tokens either way. It
                        is off with GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=0. A load without
                        room for it reads single tiles and says so.
  GAUDIUM_Q4_DIRECT_BLOCK_READOUT  Finish a one-lane FP8-all text block
                        of four 512-row tiles with BF16 KV and converted
                        weights using one final row (default 1, 0 disables).
                        Keep narrow tiles for cache stops, images and steering.

Gemma 4 environment variables:
  GAUDIUM_G4_NORM       Layer RMS-norm node: row | tile | vendor (default: row; FP8 and
                        --parallel > 1 require row). Changes compiled graphs; streams may
                        differ between settings at exact BF16 logit ties.

Inkling 2 environment variables (debugging; none changes a served stream unless noted):
  GAUDIUM_IK_AMAX_BF16  1: decode the 4-bit expert matrices with their per-expert scale terms
                        rounded to BF16 first, as the publisher's reference loader ends up
                        doing (for comparisons with it; changes the weights slightly)
  GAUDIUM_IK_APPS       Load and run only the first N layer applications (kernel checks)
  GAUDIUM_IK_STEP_PREFILL  1: prefill the prompt one row at a time with the decode step
  GAUDIUM_IK_DUMP       Directory: after the prompt, every tensor of the one-row decode step and
                        the head of every K / V state is written there as <name>.bin
  GAUDIUM_IK_VERIFY_CHECK  N (2..64): after a greedy request its tokens are run again in passes
                        of N rows and every row's logits are compared with the one-row step's
  GAUDIUM_IKV_DUMP      Directory: the vision tower writes, per image k of the first image
                        request, img<k>_emb / _pre / _l00 / _l11 / _l22 (sequence rows x 1024)
                        and img<k>_feat (tokens x 2304) as raw BF16 (it syncs after each one)
  GAUDIUM_IK_MTP_DUMP   Directory: after the first block of the drafter (--spec mtp), every
                        drafter activation and the head of its context state as <name>.bin

Generate options:
  --model <dir>         Model directory (or GAUDIUM_MODEL); or a GGUF file (Inkling 2,
                        Qwen3.5 / 3.8: the MTP head from the file, else from an
                        mtp*.gguf file beside it of the same model)
  --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)
  --prompt <text>       Input prompt text
  --prompt-ids <csv>    Raw comma-separated prompt token IDs (skips tokenizer)
  --prompt-file <path>  Read the prompt text from a file (long-context prompts)
  --prompt-ids-file <p> Read comma/whitespace-separated prompt token IDs from a file
                        (repeatable: each file is one request on the same loaded engine)
  --also-prompt-ids-file <p>  Same as a further --prompt-ids-file
  --also-prompt-file <p>  One more text request on the same loaded engine (repeatable;
                        formatted like --prompt, after the token-ID requests)
  --chat                Wrap --prompt in the model's chat template (Qwen3 ChatML / Gemma 4 turns;
                        other families: the model's own template, reasoning off with --no-think)
  --no-think            Disable thinking block (with --chat)
  --system <text>       System prompt (with --chat)
  --q3-direct <H6>      Direct-SCAL for Qwen3.8-27B, Qwen3.6-35B-A3B and Qwen3-8B on
                        Linux x86-64.
                        Qwen3-8B runs in BF16 or, with --precision fp8 and a
                        table from --fp8-calibrate, with FP8 weights. Those
                        of Qwen3-8B and Qwen3.8-27B go with BF16 keys and FP8 values;
                        --kv-cache bf16 or fp8 asks for another K/V.
                        --parallel lanes run either format, up to 8 of them
                        with a drafter, and take the context one lane takes. With lanes, either
                        model reads a prompt in the tiles of one lane, with a decode
                        step of the other lanes after each, on caches of their own
                        beside the lanes'. A lane keeps the rows of its last prompt
                        (--prefix-cache 0: not): a follow-up goes to the lane of its
                        conversation, or takes the rows from there if that lane is
                        busy, and reads only what is new. Qwen3.8-27B keeps up to
                        three positions a lane for that, 0.15 GiB each, as many as
                        fit. A context that does not fit is refused with
                        the largest one that does. With --serve or --embed it
                        also embeds texts, on one lane with BF16 or FP8 weights: an
                        embedding checkpoint of this size, or --embeddings. Texts
                        are packed into tiles of up to 512 tokens and a longer text
                        is read alone, at every --embed-batch; NIC taps do not apply.
                        Images and videos are embedded too where the checkpoint has
                        a vision tower (--no-vision: text only).
                        Qwen3.6-35B-A3B answers text and images on 1 to 8 lanes
                        (--parallel), without a drafter or with its DFlash2
                        drafter in BF16 (--spec dflash2 --draft-model DIR, seven
                        drafts a step). On several lanes a lone user waits
                        up to 12 % longer for a token. It runs in BF16 or,
                        with --precision fp8 and such a table, with FP8 weights over
                        BF16 KV: any context that is a multiple of 4096 up to 262144.
                        For Qwen3.8-27B:
                        Use BF16 or FP8 weights with a BF16 head. A single lane
                        supports any context that is a multiple of 4096 up to
                        262144; above 4096 it runs the 262144-position programs,
                        with K/V caches sized to the context in 16384-row groups.
                        Images are encoded on
                        the card, or on the host with --vision-host. Lanes take
                        them too, each encoded between the other lanes' steps.
                        Supply a matching DSpine --draft-model, or a DFlash2 one
                        with --spec dflash2, or omit it to run the target alone
                        (K=0), or with
                        --dfusion-file to learn a seed (K=7 or 15).
                        In --serve, a positive --prefix-cache keeps one complete
                        text prompt in HBM. Use --prefix-cache 0 to disable reuse.
  --q3-direct-model <id> With --serve, select a Direct Qwen3, 3.6 or 3.8 alias by
                        ID. Repeat for BF16 and FP8. Use --draft-model id=path
                        for DSpine or DFlash2, known by its config.json
                        (none: K=0; up to 8 lanes draft together, 7 tokens each
                        a step), and --model-vision id=<N>, host or off. A staged
                        --direct-nic profile is needed for NIC taps only.
  --direct-nic-profile stage <nic> <dir>  Stage a guarded NIC with stock compute.
  --direct-nic-profile preflight <dir>    Verify a staged profile offline.
                        (--q3-nic-profile is the older spelling.)
                        --q3-direct-worker is an internal socket entry point.
  --direct-nic <dir>    Staged Direct NIC profile for radar, mind reader or
                        observatory on every Direct backend that runs the stock
                        compute firmware (--q3-direct, --mg-direct, --g4-direct).
                        Several lanes have all three with --q3-direct-model,
                        --mg-direct-model and --g4-direct-model.
                        Qwen3.6-35B-A3B and Inkling 2 (--ik2-direct), one lane
                        each, take the image from
                        GAUDIUM_DIRECT_ROUTED_PROFILE instead.
                        With no taps,
                        just verify the profile. Without a profile, use stock NICs.
                        Qwen4 Direct has its own profile (--q4-direct-nic): it
                        carries another MME image.
  --q3-direct-nic <dir> The older spelling of --direct-nic, for --q3-direct only.
  --q4-direct <H6>      Direct-SCAL for Qwen4-35B-A3B on Linux x86-64.
                        One lane takes any multiple of 4096 tokens through
                        1048576, subject to HBM, with DFlash2, a DFusion seed or
                        no drafter (K=0). One lane and several take text, images
                        and videos (encoded on the card, or on the host with
                        --model-vision id=host).
                        With --dfusion-file, omit --draft-model to learn a seed.
                        It runs with --q4-direct-g2r1 reports and
                        --q4-direct-plan token, which are the defaults.
                        Use --spec dflash2 --draft-model DIR to run the external
                        drafter. It adapts K=1, 3 or 7. Pin one with --draft-k
                        under --generate. Check token IDs with --compare-k0.
                        Greedy uses the card argmax. Positive temperatures use
                        the host sampler with --seed, --top-k, --top-p and --min-p.
                        Requires a card grant, verified H6 and staged MME images.
                        Another plan or reader, --q4-save-readout,
                        --q4-save-prefill, --q4-resume-prefill, --profile-steps and
                        --q4-direct-nic under --generate are diagnostics. They run
                        an engine that reads one row a step: text at context 4096,
                        no drafter.
                        --generate without a drafter keeps no prompt positions
                        unless --prefix-cache 1..16 is given (881 MiB each).
                        Use cache_prompt=false for a fresh prefill. Run archive
                        and readout capture jobs separately from prefix reuse.
                        For --generate, --profile-steps records rows. Its TSV gives
                        QMAN program boundaries. Supply a new path for each trace.
  --q4-direct-g2r1 <parallel|reports>  With --q4-direct, require a pinned G2R1 MME
                        image on both cores. Use parallel MMIO (needs two CPUs) or
                        guarded reports. The default is reports with the token
                        plan. With another plan or a diagnostic option it is the
                        original Compact image.
  --q4-direct-model <id> With --serve, select a Direct alias (BF16, or
                        converted to fp8 or fp8-all). Repeatable. BF16 is the
                        default. fp8 converts the routed experts only, fp8-all
                        every matrix of the layers. Neither lost anything on
                        1,910 published tasks. The model's own FP8 release
                        runs its routed experts in FP8 by default, and in BF16
                        with --precision id=bf16.
                        Use reports and token. Supply a staged --q4-direct-nic
                        profile for NIC taps. --draft-model id=dir selects
                        adaptive DFlash2. With --dfusion-file, one lane and no
                        external drafter the seed uses K=7 by default.
                        Without either every request runs at K=0.
                        Logprobs use K=0 on one lane. --parallel runs 2 to 64
                        lanes of up to the native context. Without a drafter they
                        share a step of one row each. With one, each has its own
                        drafts: the lanes share a step of up to four rows each, and
                        one that writes alone takes its own of up to eight. The
                        log names the steps loaded. Where drafts give fewer
                        tokens a second than steps without them, as measured, the
                        lanes stop drafting and try again now and then. They read
                        a prompt in the tiles of one lane, with a decode step of the
                        other lanes after each, and keep up to three prompt
                        positions a lane (--prefix-cache),
                        as the lanes of --q3-direct-model do. A context that does not
                        fit is refused with the largest one that does.
                        --q4-direct-worker is an internal socket entry point.
                        --mg-direct-worker is an internal socket entry point.
                        --video-decoder is the internal entry point of the process that decodes a video.
  --q4-direct-nic <dir> With --q4-direct, verify the staged scale-up NICs at boot.
                        Discovery only unless a tap is requested. Requires a staged
                        --q4-nic-profile directory and its process-local SCAL paths.
                        For active readouts use --q4-direct-plan token and put
                        the requested Direct taps before --generate or --serve.
                        Radar and mind reader add synchronous work. The observatory
                        reads asynchronously. No --nic-firmware or --no-comm-layer
                        on a standalone Direct owner.
  --q4-direct-plan <name>  With --q4-direct, choose the body schedule from windowed
                        (the default of the diagnostic options), fused, tpc-trains,
                        independent or token (the default otherwise). The
                        shared prediction head uses the grouped schedule, except
                        that token runs both bodies and the head as one program
                        per predicted token. It needs --q4-direct-g2r1 reports.
                        With a saved prompt, the first prediction uses only the head.
                        With reports, windowed and tpc-trains stream within credits.
                        Rows selected by --profile-steps use the traced submission.
  --mg-direct <H6>      Direct-SCAL for Muse-Glimmer-1.5-30B on Linux x86-64.
                        BF16 or FP8 dense weights (--precision fp8) on 1 to 64 lanes,
                        or lossless compressed BF16 (--precision lbf16, 1 lane only:
                        ~10.9 GiB less card memory, bit-exact BF16 tokens, 0.73-0.77x
                        decode and 0.71-0.83x prefill speed of raw BF16, cached under
                        <model>-gaudium-pc/lbf16).
                        One lane holds up to 1048576 tokens of text or images, two or
                        more lanes a multiple of 512 tokens each. Up to
                        16 lanes, and any lane above 8192 tokens, read keys in 16384-key
                        chunks, at most 64 chunks over all lanes (4 x 32768 or
                        2 x 131072), and read prompts in 512-row tiles between the
                        other lanes' steps. Images are encoded on
                        the card (up to 8192 patches each), or on the host with
                        --vision-host or --model-vision id=host. More than 16 lanes of
                        up to 8192 tokens hold text, unless --model-vision names their
                        alias: they then read in tiles too. FP8 needs the table that
                        --fp8-calibrate --mg-direct <H6> writes; embeddings,
                        lm_head and K/V stay BF16. Kernels come from
                        GAUDIUM_MG_KERNELS, else --kernels, else mg-kernels beside
                        the binary.
                        In --serve, one lane keeps the last prompt in HBM: --prefix-cache
                        positions (at most 16, about 0.15 GiB each with a drafter,
                        less without) of its sliding-window K/V are copied. A follow-up
                        turn resumes at the last kept multiple of 1024 tokens.
                        Lanes that read prompts in tiles do so too, each with positions
                        of its own (0.1 GiB each, multiples of 512 tokens), as the
                        lanes of --q3-direct-model do.
  --g4-direct <H6>      Direct-SCAL for Gemma 4 text checkpoints on Linux x86-64
                        (--generate first). BF16 readout, BF16 weights or,
                        with --precision fp8, FP8 projections and MLP (needs a table
                        by --fp8-calibrate --g4-direct), BF16 K/V or, with --kv-cache
                        fp8, FP8 K/V in the global layers (the sliding windows stay
                        BF16; it needs no table),
                        greedy or sampled. With --serve, --parallel 2 to 64 runs
                        requests beside each other, with their images, videos and
                        audio clips, each with its share of --max-ctx and its own
                        kept prompts. With a drafter the
                        lanes draft for as long as that is faster than one step
                        for all of them. It runs alone or with the size's own -assistant
                        drafter (--spec assistant --draft-model <dir>, --draft-k; in
                        --serve --draft-model <id=dir>). --max-ctx is a multiple of 4096 up to
                        the model's max_position_embeddings; a context the card does
                        not hold is refused with the plan's byte counts. Block drafters
                        are refused for now on every size. E2B, E4B and
                        31B take images through their vision tower (0.6 GiB of HBM on
                        E2B and E4B, 1.6 GiB on 31B; --no-vision leaves it out), E2B
                        and E4B audio clips through their audio encoder (0.75 GiB;
                        --audio-max-tokens 0 leaves it out); 12B, which has no towers,
                        takes images and audio clips. All of them take videos as images
                        (32 frames of at most 70 tokens, without the sound). In
                        --serve, a follow-up turn resumes at the
                        last kept multiple of 1024 tokens (--prefix-cache positions,
                        at most 16, as many as fit behind the context; each holds the
                        sliding-window K/V, 0.63 GiB on 12B, 1.56 GiB on 31B).
                        With a staged --direct-nic profile it runs the NIC taps
                        (the radar where a global layer has at most 1,024 key
                        elements a position: 12B, not 31B).
                        Kernels come from --kernels.
                        With --serve, --g4-direct-model <id> selects a Gemma 4
                        alias it serves (repeatable). --g4-direct-worker is an
                        internal socket entry point.
  --g4-direct-check     With --g4-direct: run a sliding and a global layer, and on E2B
                        and E4B one of each without keys of its own, on the prompt's
                        embedding (up to 40 rows, then 4 steps) against a host
                        reference from the checkpoint and print the error of each. On
                        E2B and E4B compare the logits that prompts of several lengths
                        end with to those of tiles that leave no layer out. Then
                        generate --max-new tokens greedily.
  --mg-dflash2 <dir>    With --mg-direct --generate, use the matching assistant
                        at K=15. With --dfusion-file, --draft-model is also
                        accepted. Omit both to learn a seed with DFusion.
  --mg-direct-model <id> With --serve, select a Direct Muse Glimmer alias.
                        Repeat for more IDs. Use --draft-model id=dir for its
                        assistant, on one lane or up to 16.
  --mg-direct-verify <model> <ref> <kernels> <H6>  Verify Muse Glimmer Direct-SCAL
                        kernels, layers and full-model logits against CPU references
                        (opens the leased card; no server).
  --nc-direct-check <mode> <kernels> <model> <H6>  Verify and time NemoChonk Direct-SCAL
                        MXFP4/expert/residual kernels on one leased card (mode: kernels).
                        wide-v2-compare:<flash_dir>:<ref_root> compares packed and
                        expanded FP8 expert blocks and reloads using <model> for Nano.
  --q3-direct-batch     Run standalone Qwen3 / Qwen3.8 Direct-SCAL batched generation.
  --q4-direct-batch     Run standalone Qwen4 Direct-SCAL batched generation.
                        Both require --model <dir>, --kernels <dir> and --h6 <file>.
                        Use --lanes <n> for concurrency, --prompts <file> for JSONL
                        requests and --out <file> for JSONL results. Qwen3 needs at
                        least 2 lanes (one runs with --q3-direct), and takes
                        --precision, --fp8-act and --fp8-cache.
                        It takes --kv-cache bf16, bf16-fp8 or fp8. Qwen4 also
                        accepts --input and --output as aliases. With --lanes 1, Qwen4
                        processes up to 64 prompt tokens per step, then one token
                        per decode step. More lanes run as with --q4-direct-model.
                        On Qwen4 with --lanes 1, add --q4-prompt-128 to process
                        128 real prompt rows at a time, or --q4-prompt-256 for
                        256 real prompt rows at a time (up to 49,152 context).
                        Requires the pinned direct_rows_place_gaudi2.o kernel and a
                        larger workspace.
                        Short tails use the regular panels. Off by default.
                        Qwen4 weights: --precision bf16 (default), fp8 (the experts)
                        or fp8-all, with --fp8-act <file> and --fp8-cache <dir>.
                        For paired Qwen4 greedy DFlash2, add --draft-model <dir>
                        --draft-k 3 --lanes 2 --max-ctx 4096 --temperature 0.
                        Supply an even request count. Each pair finishes before
                        either lane is reused. Sampling, --seed, --q4-prompt-128,
                        --q4-prompt-256 and DFusion options are refused here.
  --mg-direct-batch     Run standalone Muse Glimmer Direct-SCAL batched generation
                        with --model <dir> and --h6 <file>. Supply --prompts-jsonl
                        <file> or --prompt-ids-file <file>. With a token ID file,
                        --repeat-prompts <n> sets the request count (default: --lanes).
                        Use --out-jsonl <file> to save results. For FP8 supply
                        --precision fp8 and --fp8-act <file> from one-lane calibration.
                        Its values are then FP8 too; --kv-cache bf16 keeps them in BF16.
                        --max-ctx is per lane, as for --mg-direct with --parallel.
  --ik2-direct <H6>     Direct-SCAL for Inkling 2 on Linux x86-64 (--generate first).
                        One lane, BF16 weights or, with --precision
                        hybrid-moe-fp8, experts converted to FP8 at load (about
                        half the memory, no calibration), BF16 K/V and readout,
                        greedy or sampled. --spec mtp (--draft-k 1 to 7, default 7)
                        drafts with the checkpoint's own block drafter; the reply is
                        the same with and without it. --max-ctx is a multiple of
                        4096 up to the model's limit; a context the card does not
                        hold is refused with its bytes. A follow-up turn resumes at
                        the last kept multiple of the prompt tile, 1024 tokens where
                        it fits (--prefix-cache positions, as many as fit behind the
                        context). FP8 dense weights are refused so far.
                        With --direct-nic it has the NIC taps, on one lane and on
                        several. The MME image is the one that routes
                        experts (docs/g2cfirm.md, GAUDIUM_DIRECT_ROUTED_PROFILE).
                        With --serve, --ik2-direct-model <id> selects an Inkling 2
                        alias it serves (repeatable); with --draft-model
                        <id>=mtp it drafts with the checkpoint's own drafter, and
                        with --parallel its lanes share steps where that makes
                        more tokens a second than steps of their own. The server
                        takes images on every lane, with and without the drafter,
                        encoded on the card (--vision-max-patches up to 8188, or
                        --model-vision <id>=card:<patches>), and no video.
  --nemochonk-direct <H6> Direct-SCAL for NemoChonk (Mistral 5) on 1..=N cards.
                        Select cards strictly by PCI address with --cards <pci0,...>
                        (or GAUDIUM_CARDS / IG_PCI). Default multi-card transport uses
                        host memory (--nemochonk-transport host); direct card-to-card
                        RDMA (nic-rawdb, nic-wtd) is off by default and requires
                        --nemochonk-net-fw. --nemochonk-verify-transport enables
                        per-transfer 64-bit checksums. --precision chooses the weight
                        formats of the load: bf16 (default; routed experts as in the
                        file), hybrid-moe-fp8 (GAUDIUM_NEMO_FP8=1: FP8 experts and FP8
                        draft head) or fp8 (also GAUDIUM_NEMO_DENSE=fp8 and
                        GAUDIUM_NEMO_MIXERS=fp8); attention and the experts' latent
                        projections are BF16 without GAUDIUM_NEMO_FULL_FP8=1, the target's
                        head without GAUDIUM_NEMO_TARGET_HEAD=fp8 and the drafter's layers
                        without GAUDIUM_NEMO_DRAFTER_LAYERS=fp8. A GAUDIUM_NEMO_* setting
                        that contradicts the word refuses the load before a card is
                        opened; auto leaves the formats to those settings. With --serve,
                        pass --nemochonk-direct-model <id> (repeatable) and
                        --precision <id>=<p>.
                        Host transport supports Context Radar, Mind Reader and
                        Observatory with matching --direct-nic and routed NIC
                        images. For SSE, request gaudium_insight=true to include
                        a stream. Network transport reserves the scale-up image.
  --nemochonk-load-check
                        Qualify 1..=N-card NemoChonk placement, parallel weight upload,
                        HBM readback spot-checks and border transport hops (--model <dir>,
                        optional --cards, --max-ctx, --lanes, --no-mtp, --verify-transport).
  --nemochonk-ref-check Run 1..=N-card NemoChonk Direct-SCAL inference and verify logits,
                        greedy tokens, per-block streams (--dump-blocks) and 3-deep MTP
                        (--test-mtp) against CPU reference dumps (--model, --kernels, --h6,
                        --ref <dir>, optional --cards, --max-ctx, --lanes, --gen <n>,
                        --tile-rows <n>, --bench-prefill <csv>, --bf16-kv, --fp8-kv).
  --nemochonk-pipeline-check
                        Qualify 1..=N-card NemoChonk multi-user pipelining (4 concurrent
                        users with cancellation and streaming; --skip-multi to omit),
                        built-in 3-deep MTP + prompt lookup token-for-token equality
                        against K=0 (greedy and seeded sampling; --skip-mtp to omit),
                        optional GDMTAPS1 capture (--tap-out <dir>, --tap-blocks <csv>),
                        and per-stage step breakdowns (GAUDIUM_NEMO_PROFILE=1; set
                        GAUDIUM_NEMO_NO_DECODE_CACHE=1 to bypass cached joined decode DAGs,
                        GAUDIUM_NEMO_PREWARM=0 to skip load-time hot decode pre-warming,
                        GAUDIUM_NEMO_FP8=0|1 for V2 FP8-143 SRAM-B experts and the
                        full FP8 draft head. Per-part settings take precedence.
                        With --precision auto and no weight settings, one lane on
                        one or four cards uses V2 routed experts when geometry and
                        reports firmware allow it. Dense and shared weights, mixers
                        and the target head stay BF16. With MTP, one-lane hybrid
                        loads try grouped FP8 on one card only. On four cards, or
                        if groups do not fit, they try full FP8. Both fall back
                        to shared BF16 to preserve the requested context.
                        With two to four lanes on one card, Nano with MTP tries
                        V2 experts and the full FP8 draft head together when the
                        wide command area fits. Explicit formats take precedence.
                        GAUDIUM_DRAFT_SHORTLIST=full-fp8 selects the full FP8 head,
                        and 0 keeps the shared head. Grouped tables are cached in
                        <checkpoint>-gaudium-pc/draft-groups. The loaded formats
                        line reports experts=fp8-v2 or experts=file. V2 can change
                        target tokens. Use --precision bf16 or
                        GAUDIUM_NEMO_MOE_V2=0 for file experts.
                        GAUDIUM_NEMO_LBF16_TRUNK=0|1|speed (default off) streams
                        lossless BF16 trunk weights. Mode 1 keeps expanding FFNs
                        raw. Experimental speed also keeps matrices raw when
                        modeled unpack and synchronization costs outweigh saved
                        reads. Both modes require cached BF16 execution.
                        GAUDIUM_NEMO_LBF16_HEAD=0|1 packs the shared output matrix,
                        GAUDIUM_NEMO_LBF16_DRAFTER=0|1 packs MTP projections (both
                        default off, lossless 4E v7, BF16 execution only),
                        GAUDIUM_NEMO_MOE_V2=0|1 for the V2 FP8-143 SRAM-B experts alone (a
                        stage that cannot run them refuses the load before it opens its card),
                        GAUDIUM_NEMO_DENSE=bf16|fp8 for the dense FFN blocks and the shared
                        experts, default bf16 in every mode,
                        GAUDIUM_NEMO_MIXERS=bf16|fp8 for the wide products of each
                        recurrent mixer (wqkv, wo_gate, wo), default bf16 in every mode,
                        GAUDIUM_NEMO_FULL_FP8=0|1 for every large product of the blocks in
                        FP8 (default 0): the FP8 mode, GAUDIUM_NEMO_DENSE=fp8 and
                        GAUDIUM_NEMO_MIXERS=fp8, and also the attention products (wq, wk,
                        wv, wo) and the experts' latent projections (down_proj, up_proj);
                        routers, decay, beta and index projections, norms, embeddings, the
                        drafter's layers and the target's head stay BF16 or FP32 (the last
                        two have variables of their own), and a part's own variable wins,
                        GAUDIUM_NEMO_MIXERS_BF16=<block,...> for blocks whose mixer stays
                        BF16 in a load that has it in FP8,
                        GAUDIUM_NEMO_DRAFTER_LAYERS=bf16|fp8 for the products of the
                        built-in drafter's own layers (its input projection, attention
                        wq, wk, wv, wo, latent projections and shared expert), default
                        bf16 in every mode, also with GAUDIUM_NEMO_FULL_FP8=1; the target
                        still checks every draft, so tokens stay those of K=0,
                        GAUDIUM_NEMO_TARGET_HEAD=bf16|fp8 for the target's head
                        (output.weight), default bf16 in every mode, also with
                        GAUDIUM_NEMO_FULL_FP8=1; with GAUDIUM_DRAFT_SHORTLIST=0 the
                        drafter scores with the same FP8 head,
                        GAUDIUM_NEMO_PREFILL_ROWS as another name of GAUDIUM_NEMO_PREFILL_TILE.
                        In BF16 or LBF16 tiles above 1024 rows need reports firmware.
                        Multi-card prompts up to 16384 tokens use tiles of at most
                        1024 rows even when a larger border is allocated.
                        GAUDIUM_NEMO_STAGE_BALANCE=reads balances one target step and
                        one draft by fixed reads on four cards in those same formats.
                        Use blocks|decode|decode-k0|fullfp8 to choose what the cut
                        of a model into its cards' stages evens out: the blocks (default),
                        or the time each card is busy in a decode cycle with the drafter's
                        drafts (decode) or without drafts (decode-k0), or the bytes each card
                        reads in a cycle of a Full-FP8 load (fullfp8); the last card then
                        holds fewer blocks and prompt tiles take longer on the others,
                        GAUDIUM_NEMO_PREFILL_CHAIN=0|1 to run wide prompt chunks of
                        one V2 expert block as one program. Explicit 1 reserves the
                        additional scratch and excludes GAUDIUM_NEMO_V2_OVERLAP=1.
                        Automatic chaining tries the larger workspace first and
                        keeps separate chunks if it would reduce the context.
                        GAUDIUM_NEMO_STAGE_ORDER=listed|time|large-gemm-first|lbf16-pipe|bf16-burst for
                        writing steps with V2 experts or with the joined BF16
                        experts of GAUDIUM_NEMO_BF16_JOIN=1. Also orders checked
                        exact prefill compute. Set listed for the original issue
                        order. Use lbf16-pipe only with joined
                        BF16 and GAUDIUM_NEMO_LBF16_TRUNK=1 or speed to issue
                        independent SRAM weight fills ahead of their products.
                        Use bf16-burst with joined pure BF16 or all three LBF16
                        groups to issue ready matrix siblings together while
                        preserving SRAM fill order, also in the MTP programs,
                        GAUDIUM_NEMO_DAG_SCHED=default|large-gemm-first|chain-time|chained-priority
                                               |polish-burst|chain-polish-burst|feed-polish-burst|polish-short-cover
                                               |polish-v2-gentle|chain-polish-v2|feed-polish-v2
                                               |chain-ticket-local|feed-ticket-local|chain-v2-burst|chain-siblings
                        Explicit default preserves the settings above. With neither
                        order set, cached hybrid V2 writing with BF16 KV on one
                        or four cards and one lane uses chain-polish-burst for
                        tiles up to 1024 rows, or polish-burst if chaining is
                        off or cannot fit. Set GAUDIUM_NEMO_DAG_SCHED=default
                        to disable both automatic choices.
                        Other modes need V2 and the decode cache. Joined pure BF16
                        on one card with neither order set uses bf16-burst for
                        writing and MTP.
                        large-gemm-first prioritizes large writing-step products after the
                        selected stage order. polish-burst replaces the writing and cached MTP
                        orders with a schedule that groups ready work with shared inputs.
                        polish-short-cover favors work that fits while the other engine is busy
                        in wide prefill, writing and cached MTP.
                        chain-time, chained-priority, chain-polish-burst and feed-polish-burst
                        require GAUDIUM_NEMO_PREFILL_CHAIN=1 and use time order for wide prefill.
                        chain-time also uses time order for writing. chained-priority then favors
                        ready matrix work in prefill and large products in writing.
                        chain-polish-burst and feed-polish-burst use polish-burst for writing
                        and cached MTP. feed-polish-burst also favors ready matrix work in prefill.
                        polish-v2-gentle favors nearby ready work in wide prefill, writing
                        and cached MTP. It tries moving critical operations ahead by one
                        or two queue positions for up to three passes. Both cost estimates
                        must hold steady or improve, and at least one must improve.
                        chain-polish-v2 and feed-polish-v2 require GAUDIUM_NEMO_PREFILL_CHAIN=1.
                        They apply the same passes after native time ordering in wide prefill.
                        feed-polish-v2 also prioritizes ready matrix work before those passes.
                        Both use polish-v2-gentle for writing and cached MTP.
                        chain-ticket-local and chain-v2-burst use chain-polish-v2 wide prefill.
                        feed-ticket-local uses feed-polish-v2 wide prefill. All three require
                        GAUDIUM_NEMO_PREFILL_CHAIN=1 and apply the same three-pass optimization
                        to writing and cached MTP. The ticket-local modes favor engine locality,
                        matrix size and long remaining paths. chain-v2-burst groups ready work
                        with shared inputs on the same engine.
                        chain-siblings also requires GAUDIUM_NEMO_PREFILL_CHAIN=1. It uses
                        chain-polish-v2 wide prefill. In writing and cached MTP it groups siblings
                        even across unequal start estimates before applying the same passes,
                        GAUDIUM_NEMO_PREPARE_AHEAD=1 to let a card prepare the programs of its
                        next tile or step while the card before it still works on the input,
                        GAUDIUM_NEMO_FINE_SCAN=1 for context buckets at 192K, 384K and 768K and
                        evenly filled cores in the attention index of decode steps,
                        GAUDIUM_NEMO_V2_COMPACT_HBM=0|1|speed|decode-speed (default 0).
                        All opt-ins reserve packed V2 bytes and check session memory.
                        1 balances weight bytes. speed balances decode and draft reads
                        with prefill work. decode-speed balances one-row targets
                        or four-row verification plus three drafts with MTP loaded.
                        The parent builds a missing scan in <model>-gaudium-pc/nemo-v2.
                        Workers require a valid scan. Refused with GAUDIUM_NEMO_MOE_V2=0,
                        another GAUDIUM_NEMO_STAGE_BALANCE than blocks, or lbf16 weights,
                        GAUDIUM_NEMO_MOE_SRAM=0|1 for dense and shared ReLU² in SRAM
                        on 256/512/1024-row cached tiles and routed activations where
                        they fit in 1-8 row joined V2 steps, default 0,
                        GAUDIUM_NEMO_ASYNC_BORDERS=1 for two buffers per card border, so that a
                        transfer overlaps the work on the next tile or step (default 0: one),
                        GAUDIUM_NEMO_BF16_JOIN=0|1 to put the BF16 experts of writing
                        steps of up to eight rows into one stage program, with
                        the same BF16 arithmetic. Automatic on compatible pure BF16
                        loads with reports firmware, one lane on one card, with or
                        without a drafter, cached decode, no order override and tiles
                        up to 1024 rows. Set 0 for separate programs. V2 excludes
                        join=1, and with a drafter it needs one card and one lane.
                        GAUDIUM_NEMO_V2_OVERLAP=0|1 to run part of the activation of the
                        V2 experts of prompt pieces of more than 64 rows next to their
                        products, in fewer programs (default 0; same tokens; needs V2
                        experts: GAUDIUM_NEMO_FP8=1 or GAUDIUM_NEMO_MOE_V2=1; about
                        80 MiB more scratch where the experts are 4096 wide),
                        GAUDIUM_NEMO_PREFILL_SCAN_SPLIT=0|1 to leave the unused top of
                        a context bucket of 128K keys or more out of the key scan of
                        prompt pieces (default 0; same tokens, more command pages),
                        GAUDIUM_NEMO_PREFILL_DSA_ORDER=listed|time for the order in which
                        the sparse attention of prompt pieces is issued, default listed,
                        GAUDIUM_NEMO_PREFILL_DAG_ORDER=listed|time for every program of
                        cached prompt pieces, default listed; time issues independent
                        matrix and vector work together and joins the first panel of
                        the key scan to its preparation (same tokens),
                        GAUDIUM_NEMO_IDX_FASTPATH=0|1 to opt into the long-context decode
                        HBM index fast path (24-TPC-balanced batches and pack slices, two
                        raw banks in turn, QKV/indexer overlap, one pass over 64K keys for
                        prompt pieces; the score rounding stays the same), default 0,
                        GAUDIUM_NEMO_PREFILL_MASK_TAIL=0|1 to run a partial prompt in one
                        padded wide tile with masked state and cache writes (default on
                        for one card, one lane and V2 FP8 experts outside the exact tile
                        path, with 1,024-row tiles or with wider tiles of the engine's own
                        choice that keep 1,024 rows resident for the rest, otherwise off. When
                        enabled it overrides PREFILL_BUCKETS and reads up to 16 rows as steps),
                        GAUDIUM_NEMO_PREFILL_BUCKETS=0|1 to split non-1,024 prompt tails into
                        canonical cached tile widths (512..=1) and prewarm them under
                        GAUDIUM_NEMO_PREWARM=1, default 0,
                        GAUDIUM_NEMO_DSA_DENSE_SHORT=0|1 to bypass dsa_gather (and the redundant
                        indexer scan while keeping idx_k_cache populated) when ctx <= topk and
                        run batched dense MME QK/PV over contiguous KV, default 0,
                        GAUDIUM_NEMO_DSA_FP8_MME=0|1 to keep gathered FP8 KV in FP8 and run
                        Fp32Gemm::fp8_143 MME attention on FP8-KV prefill tiles (T >= 16),
                        default 0,
                        GAUDIUM_NEMO_DSA_FP8_MME_DECODE=0|1 to keep gathered FP8 KV in FP8 and
                        run Fp32Gemm::fp8_143 MME attention on FP8-KV decode/verify (T = 1..=16)
                        and MTP-3 drafter sparse attention, default 0,
                        GAUDIUM_NEMO_DSA_CONTIG_KV=0|1 to keep the exact top-2,048 indexer mask
                        while bypassing dsa_gather when 2,048 < kv_len <= 8,192 on prefill
                        tiles (T >= 16) via contiguous batched MME QK/PV and
                        dsa_softmax_masked_{bf16,fp8} (BF16 or FP8 KV), default 0,
                        GAUDIUM_NEMO_PREFILL_TILE=1024|2048|4096|8192|auto for opt-in large-tile
                        or adaptive MoE prefill (default 1024; 8192 requires SLOT_H=64 +
                        SPLIT_MIXER=1 + POOL_PIN=1 and runs 8K in one single V2 MoE pass;
                        auto picks 1024..8192 within zero-eviction command-page and HBM
                        headroom, selecting 8192 only when SLOT_H=64 + SPLIT_MIXER=1 +
                        POOL_PIN=1 are active and admitted),
                        where the process runs on a config-wide.json beside its own Reports
                        images (224 MiB for commands, 96 MiB of memory on each card) a stage
                        keeps tiles of 1,024 rows beside a wider width, and each of these that
                        is unset is the engine's choice: GAUDIUM_NEMO_PREFILL_TILE=auto (4096 or
                        2048 rows if the command pages and the memory hold both widths for every
                        user, else 1024 with a line in the log), slots of 64 rows for tiles wider
                        than 1,024, GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1 and
                        GAUDIUM_NEMO_PREFILL_POOL_PIN=1; a name that is set keeps its value,
                        GAUDIUM_NEMO_WIDE_COMMANDS=0 keeps the engine from choosing that wide command
                        area itself: unset, a load of one lane on one card without a reader, with V2
                        FP8 experts beside BF16 mixers and BF16 K/V, a total context of at most 262,144 and
                        no prompt store or GAUDIUM_NEMO_PREFIX_CHECKPOINTS=1, starts its stage workers
                        on a private copy of their staged Reports profile with the SDK's wide patch if
                        the plan with 96 MiB more on the card fits, and in the common area with a line
                        in the log if not. On the same conditions, Nano with MTP and an FP8 index
                        can also use the wide area for two to four lanes with 1,024-row tiles, no
                        mixer split, slot height 32 and pool pinning off. Conflicting overrides
                        keep the common area. Set GAUDIUM_NEMO_WIDE_COMMANDS=0 to opt out,
                        GAUDIUM_NEMO_PREFILL_SLOT_H=32|64 for opt-in 64-token stacked-row V2 FP8
                        prefill slots (default 32; 64 uses 2x64 bit-exact MME tiles with fewer
                        expert unpacks while writing/decode steps always stay <=32),
                        GAUDIUM_NEMO_GDP_HEAD_PINGPONG=0|1 for opt-in 2-group head ping-pong
                        GDP prefill overlap (default 0; splits the H heads into two halves so
                        MME and TPC gdp_rows/gdp_next overlap with 0 extra state HBM, bit-exact),
                        GAUDIUM_NEMO_PREFILL_POOL_PIN=0|1 for opt-in pool-aware prefill cache
                        eviction (default 0; drops stale prefill context buckets before compiling
                        the next bucket so wide_moe_cache and decode_cache suffer zero evictions,
                        trims startup decode prewarm to T=1,4 across 512/2048/8192 and lets
                        canonical T=1024 wide_moe co-reside alongside warm T=4096 when headroom
                        allows, throttles prepare_ahead before wide_moe eviction, and lets
                        GAUDIUM_NEMO_PREFILL_TILE=auto size against single-active-bucket fit),
                        GAUDIUM_NEMO_PREFILL_ADAPTIVE_TILE=0|1 for opt-in multi-card per-prompt
                        tile width selection (default 0; when world_size>1 and tile_rows>512,
                        picks the largest power-of-2 tile in 2048..=tile_rows supplying at least
                        2*world_size tiles, 512 for short prompts <=world_size*1024, and 1024 in
                        between so 4-card Flash T=4096 runs <=4K at 512, 4K..16K at 1024,
                        16K..32K at 2048, and >=32K at 4096 while single-card stays on full
                        tile_rows; bit-exact),
                        GAUDIUM_NEMO_PREFILL_SHORT_TILE=512|1024 for opt-in multi-card short-prompt
                        adaptive tile width (default 1024; 512 requires GAUDIUM_NEMO_PREFILL_ADAPTIVE_TILE=1
                        and enforces a strict two-width (512 / tile_rows) policy: <=2*world_size*1024
                        (<=8K on 4-card Flash) runs prewarmed T=512 (16x512 = 84.2% pipeline fill)
                        while >8K stays on prewarmed full tile_rows with zero intermediate T=1024/2048
                        cold-compile cliffs and zero pool thrash, bit-exact),
                        GAUDIUM_NEMO_CROSS_LANE_CACHE=0|1 for opt-in cross-lane fixed-prefill DAG
                        sharing and canonical wide_moe_cache protection across B=8/B=16 lanes
                        (default 0; shares provably lane-invariant fixed prefill Arc<PreparedDag>
                        entries via 128-bit digest + explicit arena.state/bound_lane disjointness
                        proof, scales prefill_cache capacity to max(8, lanes), reclaims stale
                        prefill_cache before wide_moe_cache, and runs one-off non-canonical short
                        prompt widths transiently so warm canonical wide_moe_cache never thrashes),
                        GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=0|1 for opt-in split-width MoE prefill
                        (default 0; on T=2048/4096 keeps WideMoeSchedule(V2) at full wide T while
                        executing GDP, Sparse MQA, and Dense FFN as T/1024 sequential 1024-row
                        sub-tiles reusing one compiled 1024-row program via eDMA slice staging,
                        cutting prefill command pages ~2x-4x with bit-exact outputs so T=4096
                        fits cleanly through 1M alongside GAUDIUM_NEMO_PREFILL_POOL_PIN=1),
                        GAUDIUM_NEMO_PREFILL_HOIST_MIXER_GEMMS=0|1 for opt-in full-T hoisting of
                        row-independent BF16 GEMMs out of the 1024-row split-mixer loop (default
                        0; requires GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1; executes Dense FFN directly
                        at full T with zero SplitLoop eDMA copies, hoists GDP in_proj/gdp_gate and
                        wo/wres_write around the 1024-row recurrence loop, and hoists Sparse MQA
                        qkv/indexer projs/idx_prep and wo/wres_write around the 1024-row DSA/KV
                        loop, reusing idle block_work with 0 extra stage HBM and bit-exact outputs),
                        GAUDIUM_NEMO_PREFILL_ZERO_EDMA=0|1|gdp|auto for opt-in budget-gated
                        direct-offset 1024-row hoisted mixer chunks (default 0; requires both
                        GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1 and GAUDIUM_NEMO_PREFILL_HOIST_MIXER_GEMMS=1;
                        1 = full budget-gated GDP+Sparse across 8K..1M, gdp = GDP-only keeping
                        Sparse in compact SplitLoop, auto = full GDP+Sparse at <=8K and page-delta
                        capped <=3,500 pages at >8K so Nano 32K..1M has zero page bloat while
                        preserving the 8K win and Flash GDP_PP=1 keeps GDP zero-eDMA across 8K..1M),
                        GAUDIUM_LANE_SPREAD=1 for several users on several cards: the last
                        card drafts for one user while another user's step is still on its
                        way, drafted steps of different users enter one last-card cycle
                        apart, and a prompt that waits on a card busy with steps gets its
                        turn after four of them (same tokens; default 0, anything but 0
                        and 1 is refused),
                        --parallel accepts 1..=16 lanes subject to per-card memory.
                        GAUDIUM_NEMO_PREFIX_CHECKPOINTS=0|1 adds a shared tile boundary
                        halfway to the last reusable tile (default 0). Other values
                        are refused. Requires --cache-ram or --prompt-store with saves.
                        GAUDIUM_NEMO_PREFILL_INTERLEAVE=0|1 (default 0) rotates
                        prompt tiles and keeps at most one tile ahead of active
                        decode waves. Packed steps reuse complete groups of four
                        lane slots. Other values are refused before opening.
                        GAUDIUM_NEMO_PREFILL_CHUNK_FAIR=0|1 (default 0) rotates whole
                        tiles when multiple prompts need prefill. Other values are refused.
                        GAUDIUM_NEMO_LOOKUP_MAX=0..=15 sets the host suffix draft
                        limit before built-in MTP. Default 0, or 4 with an explicit
                        GAUDIUM_DIRECT_PROMPT_LOOKUP minimum. Its value 0 disables
                        lookup. Each hit skips neural drafting. The anchor and drafts
                        must fit the admitted verify rows on every stage.
                        GAUDIUM_NEMO_WAVE_PACK=0|1 (default 0) groups five or more
                        decoding lanes into stable batches of up to four. Smaller
                        multi-card sets use stage balancing and measured pacing.
                        Other values are refused before opening.
                        GAUDIUM_NEMO_PACKED_STEP=0 disables automatic packed trunk steps
                        (2..=4 ready lanes, <=16 rows). GAUDIUM_NEMO_BATCHED_DRAFT=0
                        disables grouping compatible MTP depths. Both accept 1
                        to enable. With GAUDIUM_NEMO_TARGET_HEAD=fp8 packed steps run only
                        when asked for. GAUDIUM_NEMO_LBF16_TRUNK or _HEAD keeps them off,
                        and =1 is then refused. Neither setting selects weights here.
                        GAUDIUM_NEMO_MTP_MOE_V2=0|1 for the experts of the built-in drafter
                        as V2 FP8 rows, default 0 in every mode, also with
                        GAUDIUM_NEMO_FP8=1 and GAUDIUM_NEMO_FULL_FP8=1; the target still
                        checks every draft, so tokens stay those of K=0,
                        GAUDIUM_DRAFT_SHORTLIST=0|full-fp8|groups|65536..=131072 for the
                        generic draft-only FP8 LM head (groups: score only the best groups
                        of similar output rows and the text's recent rare tokens), default the
                        full BF16 head,
                        GAUDIUM_DRAFT_SHORTLIST_MAX_OOV=0.0..=1.0|off for host-side OOV
                        full-head fallback, GAUDIUM_DRAFT_SHORTLIST_FULL_FP8=0|1 for full-vocab
                        FP8 fallback backing).
  --nemochonk-transport-bench
                        Measure multi-card host-memory transport hop latency across
                        PCI-selected cards (--cards <pci0,...>, --iters <n>; shared flag
                        --multi-card-transport-bench).
  --roce-border-qual    Qualify single-process live Gaudi 2 scale-up RoCEv2 border
                        transfers (10 KiB to 16 MiB, send_recv and simultaneous
                        send_recv_matrix, ComputeEdma(0), 24-slot resident directory,
                        50 MHz PSOC timestamps) over 2..=8 HLS2 cards; requires
                        --nemochonk-net-fw and SCAL_CFG_OVERRIDE_PATH (optional
                        --cards <m0,m1,...|pci0,...>, --iters <n>, --verify-transport).
  --nemochonk-card-worker <sock>
                        Internal per-card Direct-SCAL subprocess spawned by the
                        coordinator (shared flags --multi-card-worker and
                        --multi-card-transport-worker; also --nemochonk-load-worker,
                        --nemochonk-ref-worker, --nemochonk-transport-worker); scoped via
                        GAUDI_CARD_PCI, GAUDI_CARD_STAGE_RANK, GAUDI_CARD_WORLD_SIZE,
                        and IG_ROOT.
  --g4-direct-batch     Run standalone Gemma 4 Direct-SCAL generation.
  --ik2-direct-batch    Run standalone Inkling 2 Direct-SCAL generation.
                        Both require --model <dir>, --kernels <dir>, --h6 <file>
                        and --prompts <file>. Each JSONL row takes prompt_ids (a
                        token array) or prompt (text), optional string id and
                        optional max_new. --out <file> records id, prompt_tokens,
                        generated_ids and stopped_by_eos in completion order.
                        --lanes <n> or --parallel <n> (default 1) refills free
                        lanes. --max-ctx <n> (4096 per lane) must hold each prompt
                        and its reply. --max-new <n> defaults to 64.
                        Use --temperature (0), --top-k (0), --top-p (1), --seed
                        (42), --no-eos. Request i (from 0) uses seed XOR (i << 16).
                        Gemma accepts --precision bf16 or fp8, --fp8-act <file>,
                        --fp8-cache <dir> and --draft-model <assistant directory>
                        with --draft-k <list> (4). Inkling accepts --draft with
                        --draft-k <list> and --precision bf16 or hybrid-moe-fp8.
                        Inkling needs --max-ctx in multiples of 4096. Its diagnostics
                        use one greedy lane. --verbose prints token IDs and text.
                        --hbm-gib <n> limits the load to n GiB (default is the
                        card's HBM less SCAL's pools). If a context does not fit,
                        the error includes the bytes it needs. --step-prompt
                        runs it through the decode step one token at a time
                        instead. --dump <dir> (or GAUDIUM_IK_DUMP) writes every step
                        tensor after each prompt; GAUDIUM_IK_APPS cuts the layers.
                        --profile <dir> writes every dispatch of the last step and
                        prompt tile with its engine and times, and prints the time of
                        that step; --profile-at <pos> takes the step at another
                        position (its result is meaningless, its work is not).
                        --score-last <n> scores the last n tokens of every prompt as
                        its forced continuation and prints their mean NLL.
                        --draft writes with the checkpoint's block drafter
                        (mtp.safetensors), --draft-check every request without it
                        and then with it, and fails unless both write the same
                        tokens. --draft-k <list> names the draft counts a step
                        chooses between by acceptance and time (1 to 7, default
                        7,3,1; one count is fixed).
                        --precision hybrid-moe-fp8 runs the experts in FP8 (default
                        BF16).
                        --plan-only prints the memory plan and packs every weight
                        against it without opening the card.
  --q3-direct-batch-worker, --q4-direct-batch-worker and --ik2-direct-worker are
                        internal socket entry points.
  --q4-save-readout <new-file>  With --q4-direct-plan token, save private hidden
                        rows, full logit digests and argmax IDs for --q4-v5-readout.
                        One greedy request with --max-new 1..128. Exclude capture
                        runs from timings. Never publish or commit these files.
  --q4-save-prefill <new-dir>  Save private BF16 Qwen4-35B-A3B Direct prompt state.
                        Greedy K=0, context 4096. Use distinct prompts and exclude
                        captures from timing runs.
  --q4-resume-prefill <dir>  Restore matching Direct BF16 text state, K=0, context 4096.
                        Use trusted local files only. Exclude restores from prefill rates.
  --q4-step-prefill     Retired. Direct uses tiled prefill.
  --max-new <N>         Maximum tokens to generate (default: 64)
  --max-ctx <N>         Context capacity, multiple of 4096 (default: 4096)
  --temperature <F>     Sampling temperature; 0 = greedy (default: 0.0)
  --top-p <F>           Nucleus sampling p (default: 1.0)
  --top-k <N>           Top-k sampling cap (default: 0 = off)
  --min-p <F>           Min-p sampling threshold (default: 0.0)
  --seed <N>            Sampling RNG seed (default: 0)
                        Sampled requests sample on the card (the sampler is part of the
                        recipes; the token at a position is a function of the prefix,
                        the seed and the position, so speculative runs equal K=0)
  --sampling <T[:top_k[:top_p[:min_p[:seed[:coupled[:check]]]]]]>  One more sampler
                        setting (repeatable; T = 0 is greedy): every request runs once
                        per listed setting, in place of --temperature / --top-k / --top-p /
                        --min-p / --seed / --coupled / --sample-check
  --coupled <0|1>       Sampled speculative requests: DSpine drafts, and the DFlash2
                        drafts of Direct Muse Glimmer, are drawn with the verify's
                        position noise on the drafter's own candidate scores
                        (default 1). Tokens never change, only draft acceptance
  --draft-trunc <0|1>   Coupled drafts also apply top-k / top-p / min-p to the drafter's
                        candidates (default 1; 0 = temperature and noise only)
  --sample-check        Debug: sample every row again on the host from the card's own
                        logits (bit-exact CPU twin; also the coupled walk) and report
                        rows / mismatches. One launch at a time: not a timing run
  --compare-k0          Run every request first on the plain non-speculative K=0 loop
                        of the same engine (same seed and sampler settings), then as
                        configured (speculatively with --spec, enqueue-ahead K=0
                        without), and report identity or the first divergence (greedy:
                        with both tokens' logits at every position of the run's stream
                        where K=0 would have chosen otherwise, from a teacher-forced replay)
  --profile-steps <[p]A-B[@R][:file]>  Device trace of decode launches A..B (0-based; with
                        a leading p: of prefill launches A..B, counted over the tile
                        loop's embed and layer launches) of
                        request R (default 0; with --compare-k0 the K=0 reference of a
                        prompt is the request before its speculative run): prints the
                        launch split by node family and engine, and the idle time by
                        node transition; :file also writes the raw events (tab-separated).
                        Repeatable. Recipes compile fresh (recipe cache off); a profiled
                        run is not a timing result. Inkling 2 traces its single-lane
                        prefill launches only (pA-B; one launch per application)
  --prefill-warm <N>    Load the prefill recipes of prompt-tail lengths 1..N with the
                        engine (compiling them on a recipe-cache miss) instead of inside
                        the first request of each prompt length (default: 0 = first use)
  --no-eos              Do not stop early on EOS token
  --image <file>        Image input: JPEG, PNG, GIF (first frame), WebP, BMP or binary
                        PPM, decoded as the server decodes a request's image;
                        repeatable, in prompt order. An image belongs to the first
                        request, or to the further request (--also-prompt-file,
                        --also-prompt-ids-file, a repeated --prompt-ids-file) it follows
  --image-raw <WxH:f>   Image input, raw RGB8 file with explicit size; repeatable
  --vision-max-patches <N>  Largest image the vision tower is planned for, in the
                        model's patches (default: the largest --image; Qwen3.5 / 3.8
                        resize larger images down to fit, Inkling 2 refuses them)
  --vision-gelu-bf16    Evaluate the vision tower's GELU in BF16 (default: F32);
                        slightly faster, slightly less accurate image embeddings
  --vision-host         Run the vision tower on the host CPU from system RAM (Qwen4-MoE
                        and Qwen3.5 / 3.8): zero HBM planned for vision, host working
                        memory allocated per image and freed afterwards
  --vision-host-mb <N>  Host RAM budget in MiB for one host-vision image encode (default:
                        0 = automatic against available host/cgroup memory minus reserve)
  --dump-vision-emb <p> Write the image embeddings (tokens x hidden, raw BF16) to a file
  --audio <wav>         Audio input (Gemma 4 E2B / E4B: up to 30 s; the 12B: up to
                        --audio-max-tokens; a longer clip is refused),
                        repeatable, in prompt order, for the first request; a text
                        prompt gets one placeholder run per clip (where it writes
                        <|audio|>, else in front). The clips' soft tokens land in the
                        image path's feature buffer, so the image path is planned too
                        (--vision-max-patches, default 4096)
  --audio-max-tokens <N>  Audio soft tokens one request may hold (default with --audio:
                        750, one 30 s clip; 0: no audio input); the encoder's buffers
                        are planned for the longest clip it allows
  --dump-audio-emb <p>  Write the audio clips' soft tokens (tokens x hidden, raw BF16)
  --dump-prompt-ids     Print each expanded prompt's IDs to stderr in request order,
                        once per input before repeats and sampler sweeps. The final
                        text-only follow-up has its own AFTER_PROMPT_IDS line.
  --repeat <N>          Run the first prompt and sampler N times in one process.
                        Qwen4 accepts repeats for ordinary Direct generation, without
                        a draft, diagnostics, forced tokens, scores or sample checks.
  --after-ids-file <p>  Then run a text-only request with these prompt token IDs, once
                        per sampler setting (checks that an image request leaves no
                        state behind: its AFTER TOKENS lines must equal the tokens of
                        the same request on an engine that never saw an image)
  --after-prompt-file <p>  The same with a text prompt, formatted like --prompt
 DFusion (optional for --generate, --serve and standalone Direct batches)
  --dfusion-file <path>    Create or resume a private proposal head. Direct supports
                          Qwen3.8-27B with DSpine, Qwen4-35B-A3B with DFlash2
                          and Muse Glimmer with its DFlash2 assistant. Omit
                          --draft-model to learn a seed from the target alone.
                          One lane can verify and deploy proposals. Parallel
                          Direct BF16 K=0 lanes can teach a seed from text.
                          The three standalone Direct batch commands also teach
                          at K=0. Each CLI drains examples and eligible lessons
                          before close. Only input jobs go to the batch output.
                          Resume with --parallel 1 for validation and use.
                          For media requests, only verified replies can train.
                          Use one file per target, precision and draft backend.
                          A single served model needs only its Direct H6 flag.
                          --build-cache --spec dfusion prepares a dense Qwen3
                          recipe verifier offline without a checkpoint.
  --dfusion-model <id>     Select the served model (required for multiple models).
  --dfusion-modes <list>   passive,idle,autonomous in any combination, paused to
                          infer only or disabled to bypass. Default idle.
  --dfusion-threshold <p>  Accepted drafts / verified drafts at fixed K. Use one
                          percentage (50% default) or code=90%,prose=25%.
  --dfusion-source <name>  assistant (default), prompts, both or synthetic only.
  --dfusion-ram <size>     Host training limit (default 64MiB). B, KiB, MiB, GiB.
  --dfusion-hbm <size>     Extra training HBM ceiling (host learner uses zero).
  --dfusion-max-size <n>   Learned inference head limit (default 16MiB).
  --dfusion-max-params <n> Maximum trainable coefficients (integer or K/M/B).
  --dfusion-min-speedup <x>  Minimum wall speedup over K=0 (default 1.05).
  --dfusion-overhead <p>   Capture and CPU duty target (default 1%, maximum 4%).
  --dfusion-idle-after <t> Wait before idle work (30s). Times take s, m or h.
  --dfusion-autonomous-after <t>  Quiet time before synthetic lessons (2m).
  --dfusion-time <t>       Background generation budget (CLI default one lesson).
  --dfusion-power <W>      Defer background calls at this measured device power.
  --dfusion-energy <Wh>    Estimated device energy for background calls per run.
  --dfusion-sensor <path>  Read integer mW:PATH or uW:PATH for either power limit.
  --dfusion-window <h-h>   UTC hours for background generation, e.g. 22-6.
  --dfusion-interval <n>   Verified training examples per validation (4096).
  --dfusion-rank <n>       Initial adapter rank (8).
  --dfusion-max-rank <n>   Rank ceiling (32, maximum 64).
  --dfusion-lr <x>         Initial learning rate (0.003).
  --dfusion-lock <policy>  first locks rank on first promotion (default), fixed
                          locks now, open permits resizing, frozen stops learning.
  --dfusion-growth <mode>  fixed, conservative, auto (default) or aggressive.
  --dfusion-shrink <mode>  on (default) or off. Respects the rank lock.
  --dfusion-promote <how>  auto (default), manual or restart after validation.
  --dfusion-discovery <m>  off (default), suggest or auto for recurring code.
  --dfusion-discovery-min <n>  Requests before a suggestion (default 5).
  --dfusion-prompts <tsv>  Training cases as category TAB prompt, one per line.
  --dfusion-eval <tsv>     Disjoint held-out cases, at least three per category.
  --dfusion-inspect <path> Print checkpoint metadata offline.
  --dfusion-export <path> <output>  Export the active head for inference only.
  --spec <method>       Speculative decoding: dspine or dflash2 (on-card block drafters),
                        mtp (the target's own MTP head, hybrid Qwen3.5/3.8, dense or
                        mixture-of-experts, either --moe-form), assistant (a Gemma 4
                        size's own drafter checkpoint) or oracle (test: drafts from
                        --oracle-file); absent = non-speculative K=0.
                        A Gemma 4 model reads the drafter kind from the checkpoint:
                        --spec dflash2 --draft-model <dir> runs a DFlashDraftModel
                        block drafter (one --draft-k width, default 7).
                        A Qwen4-MoE model: --spec dflash2 --draft-model <dir> runs a
                        DFlash2DraftModel block drafter on greedy requests, each step
                        verifying the --draft-k width (default 1,3,7) that acceptance
                        and the widths' measured step times favour; sampled, logprob
                        and teacher-forced requests decode at K=0.
                        An Inkling 2 model: mtp drafts with the checkpoint's block
                        drafter (mtp.safetensors beside the model; up to 7 drafts per
                        block, pass --draft-k 7 for all of them). A GGUF model reads
                        it from a drafter GGUF beside the model file or in a dspark/
                        directory there (BF16 before Q8_0 when several match).
                        Chain modes are token-identical to K=0 (sampled: same seed).
                        layerskip: training-free layer-skip self-drafting (Qwen3 /
                        Qwen3.5 / Qwen3.8 dense and MoE; zero extra weight HBM)
  --layer-skip <sched>  Active-layer schedule for --spec layerskip (default: MoE
                        keep=0.40,first=2,last=2,nomlp; deep dense >=48L
                        keep=0.62,first=4,last=4; dense <48L keep=0.67,first=4,last=4;
                        also supports stride=<n>, fullattn, nomlp, noattn,
                        layers=<list>, or attn=<list>;mlp=<list>)
  --draft-model <dir>   Drafter checkpoint directory (with --spec dspine / dflash2;
                        assistant: default <model_dir>-assistant); dflash2 also takes
                        the drafter's GGUF file (architecture dflash, any type)
  --draft-k <N[,N..]>   Drafts verified per launch, 1..31 (default: 15; dflash2: 1..7,
                        default 7, on a Qwen4-MoE model 1,3,7; mtp: at most 15,
                        default 4; assistant: default 4; layerskip: 2 on MoE, 1 dense);
                        several values let the engine pick a width per step from
                        acceptance (mtp: every step then drafts the widest listed block;
                        --parallel lanes: each lane at the narrowest or the widest
                        listed in the replay form, else at the narrowest)
  --sweep-draft-k       Measurement: with several --draft-k widths, run every request once
                        per listed width as a fixed-width run, then once with the width
                        policy (one engine load for a whole width sweep)
  --tree <shape>        Verify a draft tree per launch (with --spec mtp or oracle):
                        D = spine depth, D:j1-j2@r1-r2,.. adds the rank r1..r2
                        candidates (2 = runner-up) at depths j1..j2, e.g. 4:1-2@2.
                        Opt-in: a leaf row may differ from K=0 in the last bit, so the
                        stream can fork at an exact BF16 tie; with --spec mtp an
                        --oracle-file is a reference stream whose first fork is reported
  --k0-first            Same as --compare-k0
  --draft-vocab <N>     Draft readouts over N token ids only: the lowest ids plus the
                        control-token block at the lowest EOS id (multiple of 128; 0 =
                        the full vocabulary; or GAUDIUM_DRAFT_VOCAB). Default: the full
                        vocabulary for dspine (as an FP8 copy of the readout when the
                        drafter's FP8 table has its site) and for non-Qwen4 mtp, 98304
                        for dflash2 and Qwen4-MoE mtp. A token outside the subset is never drafted (a large
                        share of the tokens outside English text and code); the subset
                        reads fewer bytes per block. Drafts are guesses: the output is
                        unchanged, only acceptance and the step time can move
  --draft-fp8 <0|1>     Drafter layers as FP8 weight GEMMs (or GAUDIUM_DRAFT_FP8). DSpine /
                        Inkling 2 MTP: on by default when the drafter's activation-scale
                        table exists. --mg-direct DFlash2: the target's format by default.
                        --q3-direct DSpine: BF16 beside a BF16 model. Beside an FP8 one
                        Qwen3.8-27B takes FP8 only, the other sizes take either.
                        --q3-direct DFlash2 and the --g4-direct assistant: BF16 by
                        default, FP8 beside either format.
                        The verify stays as it is: the output is unchanged
  --draft-head <m>      Inkling 2 MTP drafter vocabulary head precision under --draft-fp8:
                        bf16 (16-bit W_head, default) or fp8 (8-bit mtw_W_head; or
                        GAUDIUM_DRAFT_HEAD_FP8)
  --draft-fp8-act <f>   The drafter's activation-scale table (or GAUDIUM_DRAFT_FP8_ACT;
                        default <draft dir>-gaudium-pc/act_scales_ds.txt)
  --draft-fp8-calibrate <f>  Calibration run for that table: the drafter runs BF16, one
                        launch at a time, its GEMM input sites are read back after every
                        launch and the table is written to <f> after each request
  --draft-ring <0|1>    DSpine / DFlash2 context caches as rings of the checkpoint's sliding window
                        instead of one row per context position: the drafter's share of
                        a step then does not grow with --max-ctx (default, or
                        GAUDIUM_DRAFT_RING: on when the ring kernels and their glue
                        libraries are in the kernels directory). Drafts only: the output
                        is unchanged
  --draft-gate <p>      Experiment: the DSpine walk marks how many of its drafts are
                        worth computing: those whose chain it believes right with
                        probability above p (0 < p < 1; from its own candidate scores).
                        The next step skips the recurrent rows past them and accepts
                        no draft from a skipped row. A skipped row saves only the
                        recurrent layers' share of its cost, so p is meant to be low.
                        Greedy requests of a hybrid model with checkpointed verify
                        rows. The output is unchanged
  --draft-gate-min <N>  Drafts --draft-gate always keeps (default 1)
  --draft-gate-cut <p>  With --draft-gate: the chain probability above which the walk
                        trusts a draft (0 < p < 1, default 0.5, never below
                        --draft-gate). The rows it trusts decide where lookup rows
                        start (--draft-lookup-branch) and what the width policy learns
                        from; every row above --draft-gate is still computed
  --draft-gate-width <0|1>  With --draft-gate and several --draft-k widths: the
                        width policy keeps its acceptance per kind of report the card
                        last gave (how far the walk trusts its block, whether lookup
                        rows were laid out) and chooses each step's width from the
                        kind's record and the measured step times (default 1); 0 =
                        one record for the whole request
  --draft-share-scratch <0|1>  Experiment: the attention scores and probabilities of
                        the verify rows live in the prefill scratch region instead of
                        buffers of their own (default 0). A step and a prefill tile
                        never run at the same time on one stream and keep nothing
                        there between launches, so the plan holds the larger of the
                        two needs, not their sum. DSpine chains, one stream
  --draft-full-rows <R> Rows of the widest verify step that runs at every context
                        length (default: the widest --draft-k step). A wider listed
                        step runs while its rows x 4096-token chunks of context stay
                        within R x the chunks of --max-ctx, so the plan holds the
                        verify rows' attention buffers for R rows at the full context
                        and the wide steps serve the shorter prompts. DSpine chains
  --draft-block <N>     Experiment: run the DSpine block with N rows (the anchor and
                        N - 1 drafts, 2..32) instead of the checkpoint's block_size, so
                        --draft-k may list widths up to N - 1. Rows past the trained
                        length are extrapolation. Drafts only: the output is unchanged
  --draft-lookup <L>    Experiment: L prompt-lookup drafts after each block of a chain
                        drafter (DSpine, DFlash2, an MTP head without --tree; block
                        rows + L <= 32). An MTP head then drafts the widest
                        --draft-k minus L tokens in every step. The card finds the most recent earlier
                        place where the block's last tokens (up to 4) occurred in the
                        prompt or the output so far and proposes the L tokens that
                        followed; --draft-k may then list widths up to block - 1 + L.
                        With --draft-gate the lookup rows run only when the walk
                        trusts its whole block and a match of two or more tokens
                        exists.
                        Image positions are never matched or proposed. One stream
                        (refused with several lanes). Drafts only: the output is
                        unchanged
  --draft-lookup-match <N>  Experiment, with --draft-lookup: the search counts a
                        match of up to N tokens (2..16) instead of 4, so the longest
                        earlier occurrence wins over a more recent short one
                        (DFlash2 and MTP always count up to 16 unless told otherwise)
  --draft-lookup-branch <off|cut|root>  Experiment, with --draft-lookup and
                        --draft-gate: when the walk does not trust its whole block,
                        the lookup rows take the rows after the drafts it trusts (cut) or after the
                        verified token (root) instead of being left out, when a
                        match of --draft-lookup-branch-min tokens exists there
                        (default off: lookup rows only after a whole block). Without
                        --draft-lookup-match the search then counts up to 16 tokens,
                        so it can reach the branch's threshold; a match length below
                        --draft-lookup-branch-min is refused
  --draft-lookup-branch-min <N>  Match tokens --draft-lookup-branch needs (1..16,
                        default 16): what a request starts with
  --draft-lookup-branch-low <N>  Match tokens --draft-lookup-branch needs while the
                        rows it lays out are being accepted (1..16, default 8, never
                        above --draft-lookup-branch-min). A request whose output
                        copies its prompt moves to this threshold; one whose lookup
                        rows fail goes back to the strict one
  --draft-lookup-branch-rows <L>  Most lookup rows --draft-lookup-branch lays out at
                        a cut chain (default 0: as many as the step has rows)
  --draft-gate-fresh <0|1>  Experiment, with --draft-gate-width: launch a step only
                        after the step before it completed, so its width follows
                        that step's own report (default 0: two launches in flight,
                        the width follows the report one step older)
  --draft-lookup-check  Debug, with --draft-lookup-match or --draft-lookup-branch:
                        after every step the host recomputes the lookup rows and
                        the valid rows from the request's tokens and fails the
                        request when the card's differ (one launch in flight)
  --width-sweep         Measurement: every request runs once per fixed verify width of
                        --draft-k, then once with the width policy (compare the
                        policy against the best fixed width per prompt)
  --gdn-fast-rows <0|1> Checkpoint form of --gdn-verify: run the rows with the kernel
                        build that takes its per-row gate scalars as vector loads
                        (bit-identical; default, or GAUDIUM_GDN_FAST_ROWS: on when that
                        kernel and the step glue library are in the kernels directory)
  --mtp-gate            Opt-in Qwen4-MoE DFlash2 gate (or GAUDIUM_MTP_GATE=1): run a
                        1-row native MTP head alongside DFlash2 and verify wide when MTP
                        agrees with DFlash2's first draft, narrow when it disagrees
  --k0-pipeline <0|1>   K=0 requests whose tokens the card picks (greedy, or sampled
                        with the on-card sampler) decode enqueue-ahead: the next step
                        is queued while the current one runs, its token fed back on
                        the card (default 1, or GAUDIUM_K0_PIPELINE; same recipes and
                        tokens as 0, without the host round trip per token)
  --k0-hold <n>         Tokens a sampled or MoE request of that loop produces before a
                        step is queued behind another (default 64, or GAUDIUM_K0_HOLD):
                        a shorter answer ends with no queued step to wait for. Greedy
                        requests of the dense models queue ahead from their first step
  --gdn-verify <m>      Gated DeltaNet state across the verify rows of a speculative
                        step (dspine / dflash2 / mtp chains; or GAUDIUM_GDN_VERIFY):
                        checkpoint (default: one state checkpoint per row) or replay
                        (no checkpoints: the next step re-applies the accepted rows'
                        updates); both are token-identical to K=0. mme: the rows read
                        the state through MME GEMMs and commit in one closed form:
                        faster per row, NOT token-identical (another fp32 summation
                        order: a stream may fork at a near-tie; check with --compare-k0)
  --oracle-file <p>     Known continuation token IDs (with --spec oracle; repeatable,
                        one per request in order)
  --oracle-corrupt <csv> Generated-token indices whose oracle draft is made wrong
                        (applies to the --oracle-file options that follow it; with
                        --tree the leaf of that depth carries the true token)
  --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)
  --no-cache            Disable on-disk compiled recipe cache
  --build-cache         Compile every recipe an engine load with these options uses
                        into the recipe cache, print the exact HBM plan and exit,
                        WITHOUT opening the card (runs beside a process that owns it).
                        A prompt's last prefill tile is padded to a ladder width (8,
                        16, 32, 64, 128, 192, 256, 384, 512 ... rows; near the context's
                        end it splits into such pieces), and the build compiles every
                        width at every chunk count, so a text prompt of any length
                        compiles nothing on first use (Qwen3, dense Qwen3.5 / 3.8
                        hybrids, Qwen3.5 / 3.6 mixture-of-experts, Inkling 2, Gemma 4;
                        calibration loads run unpadded tails). Gemma 4: also the decode
                        steps of every context bucket and what the given images launch
                        (image tiles and image sizes); it plans the widest prefill tile
  --build-cache-chunks <csv>  With --build-cache on a single-stream mixture-of-experts
                        --generate load with --spec: compile the speculative step
                        recipes of exactly these KV chunk counts (ceil(position /
                        4096)) instead of all of them (use --serve --build-cache to
                        precompile --parallel lane recipes); routed-form steps take
                        tens of seconds each
  --precision <p>       Weight precision: auto (default: FP8 for a checkpoint of FP8 codes,
                        else BF16), bf16 (an FP8 checkpoint is dequantised at load), fp8
                        (a BF16 checkpoint, Gemma 4 and Qwen4-MoE included, is quantised
                        at load per output channel, and so is a GGUF model of any tensor
                        type, decoded first. Needs the model's activation scales: a
                        Direct engine whose model has none yet measures them at its
                        first start, one extra BF16 load that is made only once and
                        kept beside the model, or name a table with --fp8-act.
                        FP8 is a precision of its own: its K=0 stream is not the BF16 one).
                        fp8 covers every matrix of the layers; of Qwen4 it covers the
                        routed experts only, the rest stays BF16 and the table is
                        optional (also called hybrid-moe-fp8 or moe-fp8, which Inkling 2
                        takes too; not with --fp8-calibrate), and fp8-all covers every
                        matrix of its layers. The embedding, the output layer and the
                        norms stay BF16. Or
                        lbf16 (opt-in lossless BF16 weight compression, 1-lane Direct
                        Muse Glimmer only: ~10.9 GiB less card memory, bit-exact BF16
                        tokens, 0.73-0.77x decode and 0.71-0.83x prefill speed of raw
                        BF16, cached under <model>-gaudium-pc/lbf16; refused elsewhere).
                        A Gemma 4 model given --fp8-act runs FP8 under auto
  --ple-tier <SPEC>       Qwen4 PLE storage: auto, hbm, ram, nvme or a comma-separated
                        split such as hbm:20%,ram:50%,nvme or ram:16g,nvme. On Direct
                        Qwen4, auto/ram/nvme load in the background after ready with
                        parallel disk reads for uncached rows; HBM tiers are refused.
  --lm-head <p>         Readout-matrix (lm_head) precision: bf16 (default), fp8 (opt-in:
                        fp8_143 codes with one power-of-two scale per vocabulary row, read
                        by an FP8 GEMM: half the matrix's HBM and bytes read per step) or
                        fp8-amax (the same, each row scaled by its own amax / 240). For an
                        untied dense or mixture-of-experts Qwen3-family or Qwen4-MoE model
                        running FP8 weights or hybrid-moe-fp8; any other load is refused
                        with the reason. The cast scale of the final-norm rows is derived
                        from the norm's weight (no calibration). A precision of its own:
                        its K=0 stream is not the BF16 head's, and it is the reference of
                        its speculation. A DSpine drafter keeps a BF16 copy of the matrix
                        for its base scores
  --fp8-act <file>      FP8 activation-scale table (or GAUDIUM_FP8_ACT; default:
                        <model_dir>-gaudium-pc/act_scales_lc.txt)
  --fp8-cache <dir>     Cache directory for the quantised FP8 matrices (or GAUDIUM_FP8_CACHE)
                        Direct Muse Glimmer and Gemma 4 keep those of each
                        checkpoint in a folder of its own there
  --kv-cache <d>        K/V cache: bf16 (default), fp8 (FP8 q / K / V / P, half the K/V
                        bytes), or k8v4 (opt-in calibration-free FP8-K + Walsh-Hadamard
                        packed INT4-V with per-64-group BF16 scales, 392 B/pos/head). Dense
                        Qwen3.5 / 3.8 hybrids, K=0, DSpine or DFlash2; its K=0 stream is the
                        reference of its speculation; prefill runs 256-row tiles.
                        A Direct Qwen3 or Qwen3.8 owner takes fp8 from 8192 positions,
                        without a table, and keeps its 512-row prompt tiles. With
                        FP8 weights its default is bf16-fp8: BF16 keys and FP8 values.
                        Qwen3.6 with experts and Qwen4 Direct take bf16-fp8 where it
                        is given, and no fp8
                        Gemma 4 Direct takes fp8 for its global layers, without a table;
                        its sliding rings stay BF16
                        Muse Glimmer Direct keeps BF16 keys and takes bf16 or, with
                        FP8 weights, bf16-fp8, its default there
  --indexer-cache <d>   Sparse-attention indexer key cache (NemoChonk Direct): fp8
                        (default, group-128) or bf16
  --kv-scales <file>    K/V calibration table path for --kv-cache fp8, or 'auto' to force
                        calibration-free analytical Cauchy-Schwarz V bounds (default:
                        <model_dir>-gaudium-pc/kv_scales.txt if present, else analytical)
  --rope-scaling <s>    Positions past the context the model was trained on: auto
                        (default) runs a request that fits that context with the model's
                        own positions and a longer one with the YaRN extension its model
                        card gives (Qwen3: 4 x 32,768; Qwen3.5 / 3.6 / 3.8: 4 x 262,144),
                        when --max-ctx allows more than the model's own context; off
                        keeps the model's own positions and its own context; yarn runs
                        every request extended, yarn:FACTOR with a factor of your own
                        (yarn:2 suits texts of about twice the trained context). Qwen3,
                        Qwen3.5, Qwen3.6 and Qwen3.8 models
  --moe-form <f>        MoE expert execution: auto (default: routed on Inkling 2 and
                        Qwen4-MoE when the geometry fits, else dense), dense (one
                        masked wide MLP per layer) or routed (only the selected experts
                        are read; its own token stream)
  --moe-cache-mb <MB>   Routed experts (with --moe-form routed): at most MB MiB of HBM,
                        the prefill's staging included (0 = off, the default)
  --moe-cache-host-mb <MB>  Host memory the spilled experts may take (default: no cap;
                        fewer layers spill when it is lower)
  --moe-cache-tier <t>  Where the experts past --moe-cache-mb are kept: packed = on the
                        card as the FP8 checkpoint's own codes, expanded as a pass
                        routes to them (about half the HBM per layer); hot = packed,
                        and what the cap leaves keeps experts expanded between passes
                        (packed, where that is too little for a pass); packed-slots =
                        every layer packed, the codes in host memory and the ones in
                        use in HBM slots; slots = BF16 experts in host memory, copied
                        into HBM slots when a step routes to them; auto (default) =
                        the first of hot, packed-slots and slots that the cap and
                        the checkpoint allow
  --request-reset <m>   Device state zeroed before each request: auto (default: the
                        DeltaNet start state; KV rows past the cursor are masked),
                        dirty (also the KV rows earlier requests wrote) or full
                        (or GAUDIUM_REQUEST_RESET; same output in every mode)
  --prefix-cache <N>    Prefix reuse between the requests of one run (default: 0 = off,
                        every request prefills its whole prompt): keep the recurrent
                        state at N positions of the previous prompt (see --prefix-cache
                        under Server options)
  --prefill <k=v,..>    Prefill levers of the Qwen engines (default: all on): tile=N rows
                        per tile (multiple of 64 up to 512; 0 = the widest that fits),
                        mme=0|1 DeltaNet recurrence as chunked MME GEMMs, rows=0|1|2 its
                        prep / norm kernels, fastexp=0|1 fast-exp tile softmax, groups=N
                        attention chunk groups, s16=0|1|2 half-width attention core (BF16
                        scores; 2: + FP8 P; default 2 with dense FP8 weights, else 0: it
                        changes the prefill numerics), wave=0|1 full tiles two in flight
                        (the halves of two tiles' layers share a launch so the MME and
                        the TPCs overlap; same nodes, same output; needs the mme and
                        fastexp forms), plain = every lever off, stats /
                        profile = print the tile loop's host split / per-recipe times,
                        halfprobe=N = measurement: after the last request, time whole
                        tile layers, their halves and two halves in one recipe over N
                        launches each (with --build-cache: compile them without the
                        card and the recipe cache, for the compiler's own dumps)
  --dump-tokens         Print generated token IDs to stderr
  --force-tokens-file <p> Teacher-force this reference stream (comma/whitespace token IDs)
                        and report every position where greedy K=0 disagrees, with logits,
                        and, greedy, the forced tokens' NLL / perplexity (full-row softmax).
                        It belongs to the first prompt and runs past EOS; the prompts
                        after it, its repeats (--repeat) and the text requests of
                        --after-ids-file and --after-prompt-file generate freely.
                        --max-new counts its tokens: a larger one generates on freely
                        past its end, a smaller one cuts it short.
                        Given several times: the n-th belongs to the n-th request, which
                        runs for its length; '-' leaves a request free, '@<n>' forces the
                        reply request n (from 0) got earlier in the run. Requests count
                        from the first prompt, then the token-ID ones, then the text ones
  --score-rows <file>   Write the full logits row of every position a --force-tokens-file
                        forces to a new file, one after another as little-endian BF16:
                        tools/quality/rows.py compares two such files (KL divergence,
                        top token, margins). About 0.5 MB a position at 248,320 tokens.
                        Tokens generated past the reference have no row. A --max-new that
                        ends inside a single reference is refused before the model loads.
                        A run that ends inside one later, or fails, writes no file
  --dump-logprobs <n>   With --force-tokens-file: print each forced token's log-probability
                        and the <n> likeliest tokens of its row (0 to 20) to stderr, to
                        compare two runs along one stream row by row. Requests that
                        generate freely print none and keep their speed
  --verbose             Print HBM, recipe compile, and timing diagnostics

FP8 calibration options (prefill only, BF16 graphs; writes `<site> <k> <amax> <rms>` lines
and a `# texts:` line that says how the prompts were framed; without any prompt it reads
nine built-in texts: prose, code and short requests in five languages):
  --model <dir>         Model directory (or GAUDIUM_MODEL)
  --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)
  --prompt-ids-file <p> Calibration prompt as token IDs (repeatable)
  --prompt-file <path>  Calibration prompt as text (repeatable), read as a
                        conversation in the model's chat template: a user message,
                        the model's answer and another user message (an embedding
                        model: as an embedding request carries it)
  --out <file>          Table to write (default: <model_dir>-gaudium-pc/act_scales_lc.txt)
  --max-ctx <N>         Context capacity, multiple of 4096 (default and least: what the
                        longest prompt needs, with the engine's reserve)
  --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)
  --no-cache            Disable on-disk compiled recipe cache
  --mg-direct <H6>      Calibrate Muse-Glimmer-1.5-30B on its Direct-SCAL engine: BF16
                        16-row passes, every layer's operands read back (no recipes)
  --g4-direct <H6>      Calibrate a Gemma 4 text checkpoint on its Direct-SCAL engine
                        (no recipes; the table serves both engines)
  --q3-direct <H6>      Calibrate Qwen3.8-27B, Qwen3.6-35B-A3B or Qwen3-8B on its
                        Direct-SCAL engine: the ordinary BF16 prompt programs, the
                        same operands read back
  --q4-direct <H6>      Calibrate Qwen4-35B-A3B on its Direct-SCAL engine in the same
                        way. The table has no sites of the routed experts (`me`),
                        which scale their rows as they run there
  --check <table>       Measure only: how many values of the prompts each scale of this
                        table would clip. Fails when one clips or a site has no scale.
                        (Without it the table at --out, where there is one, is held
                        against the prompts before it is replaced.)
  --verbose             Print HBM, recipe compile, and per-site diagnostics

K/V calibration options (prefill only, BF16 caches; writes `layer <l> k <amax..> v <amax..>`
lines, the largest |K| and |V| per kv head; FP8 K/V takes its V multipliers from them):
  --model <dir>         Model directory (or GAUDIUM_MODEL)
  --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)
  --prompt-ids-file <p> Calibration prompt as token IDs (repeatable)
  --prompt-file <path>  Calibration prompt as text (repeatable), read as a
                        conversation in the model's chat template: a user message,
                        the model's answer and another user message
  --out <file>          Table to write (default: <model_dir>-gaudium-pc/kv_scales.txt)
  --max-ctx <N>         Context capacity, multiple of 4096 (default and least: what the
                        longest prompt needs, with the engine's reserve)
  --precision <p>       Weight precision of the measuring load, as the served one: auto
                        (default), bf16, fp8 or fp8-all (every matrix of Qwen4)
  --fp8-act <file>      FP8 activation-scale table of an fp8 load
  --fp8-cache <dir>     Cache directory for the quantised FP8 matrices
  --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)
  --no-cache            Disable on-disk compiled recipe cache
  --verbose             Print HBM, recipe compile, and per-layer diagnostics

Cache trim options (--trim-cache; an entry is a <name>-<hash>.recipe file and its .sha256
sidecar, removed together; every other file in the directory is left alone and not counted;
each cache hit sets the sidecar's modification time, so recency needs no access times):
  --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)
  --cache-max-gb <N>    Budget: GiB of cache entries left afterwards (decimals allowed;
                        0 = every entry outside the keep window)
  --cache-keep-days <D> Entries used within D days stay even over the budget (default: 1;
                        an entry dated ahead of the clock counts as just used)
  --dry-run             Print what would be freed, remove nothing

Certificate options (--make-cert <dir>: writes ca.crt and ca.key, the authority, when the
directory has neither of them, and server.crt (the chain) and server.key, signed by it; the
keys get mode 0600 and no file is replaced without --cert-overwrite; prints the SHA-256
fingerprints and how to trust ca.crt on each kind of device; docs/mcp-proxy-https.md):
  --cert-names <list>   Names and addresses the Web UI is opened by, comma separated
                        (repeatable): host names (gaudium.lan) and IPv4 or IPv6 addresses.
                        localhost, 127.0.0.1 and ::1 are always added. Default: this
                        machine's host name and the address of its default route. A new
                        authority may sign only for these names (and names under them),
                        loopback and local-network addresses
  --cert-days <N>       Days the server certificate is valid (default and most: 825, the
                        longest Apple's systems accept; never past the end of the
                        authority, which is valid for 10 years)
  --cert-overwrite      Replace the server certificate and key that are there (a new name
                        or address, or a renewal). The authority is never replaced: for a
                        name it does not cover, move ca.crt and ca.key away to make a new
                        one, and trust it again on each device

Vision suite options (a row = one model and one method of the suite file; per row the
text request, every image case and the text request again, greedy and seeded sampled,
each checked for token identity to its K=0 reference, a right answer, and the text
request after the images giving the fresh engine's tokens; exit status 0 = all passed):
  --models <dir>        Directory of the suite's relative model names and of {models}
  --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)
  --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)
  --out <dir>           Prompts, each row's command line and logs, report.json
                        (default: a new directory under the system temp directory)
  --only <row>          Run only this model, or model/method (repeatable)
  --build-cache         Compile every selected row's recipes into the recipe cache
                        without the card (--build-cache rows) instead of running them
  -- <options>          Further --generate options for every row

Embed options (gaudium --embed ...; standalone single-batch embeddings to stdout):
  --model <dir|gguf>    Model directory or GGUF file (or GAUDIUM_MODEL)
  --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)
  --embed [<text>]      Select standalone embedding mode; optional inline text input
                        (repeatable to batch multiple inputs in one invocation)
  --max-ctx <N>         Maximum sequence context capacity (default: 4096)
  --embed-batch <N>     Packed sequence batch budget in tokens (default: 512; 64..=4096)
                        With --q3-direct texts are packed into tiles of up to 512
                        tokens, and a longer text is read alone.
  --q3-direct <H6>      Embed on Direct-SCAL: a Qwen3-8B embedding checkpoint (or a
                        Qwen3-8B one, used for its last hidden state), with
                        --max-ctx a multiple of 4096 up to 262144.
  --precision <p>       Weights with --q3-direct: bf16, or fp8 with the activation
                        table that --fp8-calibrate --q3-direct writes
  --fp8-act <file>      That table (or GAUDIUM_FP8_ACT; default:
                        <model_dir>-gaudium-pc/act_scales_lc.txt)
  --fp8-cache <dir>     Cache directory for the quantised FP8 matrices (or GAUDIUM_FP8_CACHE)
  --pooling <p>         Pooling override: last, mean, or cls (default: checkpoint)
  --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)
  --no-cache            Disable on-disk compiled recipe cache
  --build-cache         Compile embedding recipes into cache without opening the card
  --mock-engine         Run without Gaudi 2 hardware (host test engine)
  --verbose             Print HBM, recipe compile, and batch timing diagnostics
```
<!-- help:end -->

## Preparing server decode recipes

Pass `--prepare-recipes eager` after `--serve` to prepare the loaded model's deferred
decode steps before it reports ready. This runs at each model load, including the first
request with `--lazy`. It skips files with valid checksums and recipes whose cache writer
lock is busy. A failed recipe is logged and left for first use while later recipes are
still attempted. Request cancellation, an
explicit park, or another card-queue member can also end the pass at the next recipe boundary.
The loaded model can serve any remaining recipes on demand. On server shutdown, the engine
finishes the current compiler call and releases the card.

`--prepare-recipes idle` starts preparing recipes for the resident model after three quiet
seconds. Requests, card operations, other card-queue members, host-cache saves, and pending
turn prefill have priority. Preparation pauses at a recipe boundary and resumes when the
model is idle again. An arriving request can wait for the current recipe to finish. Once
admitted, it can compile its own missing recipe even when another process holds the cache
writer lock. In that case it uses the recipe in memory and leaves cache publication to the
writer. Idle mode backs off before retrying a busy cache entry. `--prepare-recipes on-demand`
is the default.

The preparation pass covers plain, sampled, speculative and batched decode recipes as
supported by the loaded model, including its configured context and draft widths. Prepared
entries can be evicted by the cache trim. Request-shaped prefill and media graphs can still
compile on first use, as can batched recipes under `--profile-steps`, which requires fresh
compilation. Eager and idle require an enabled recipe cache and cannot be combined with
`--check-placement`.

To prepare recipes without using the card, run `--serve --build-cache` with the same
model, drafter, context, kernel and cache options. The off-card pass supports Qwen and
Gemma 4. It cannot see free device memory when choosing a prefill tile or enumerate the
shapes of future requests. Use `--build-cache-only <id>` to prepare particular models.
The off-card builder waits up to two seconds for a busy cache writer. If the lock is
still busy, rerun the command after it is released. Completed recipes stay in the cache.

## Variables read only by the tests

These are not settings of the engine. A test that needs one is marked `#[ignore]` and says so,
or reads it to rewrite a file.

<!-- test-variables:begin -->

| Variable | Read by | Meaning |
|---|---|---|
| `GAUDIUM_INKLING2_DIR` | `tokenizer::tests::inkling2_ids_match_the_reference`, `server::chat::tests::inkling2_template_renders_like_jinja2`, `server::chat::tests::inkling2_requests_render_through_the_model_template`, `engine::inkling2::vision::tests::pos_rows_match_the_reference` (`--ignored`) | An Inkling 2 model directory: its `tokenizer.json` must encode and decode the cases of `gaudium/tests/data/tokenizer/inkling2_cases.json` exactly, its `chat_template.jinja` must render the contexts of `gaudium/tests/data/chat/inkling2_renders.json` as Jinja2 does, and the vision tower's position rows and class row resampled from its checkpoint must match `gaudium/tests/data/vision/inkling2/fixture.json` bit for bit (all written by the generator scripts next to them). |
| `GAUDIUM_GLIMMER_DIR` | `server::structured::tests::glimmer_template_calls_are_replies_the_grammar_and_parser_take` (`--ignored`) | A Muse Glimmer model directory: the tool calls its `chat_template.jinja` renders must be replies the strict-tools grammar accepts, and the model's reply parser must read back the arguments the conversation held. |
| `GAUDIUM_IMAGE_REF_DIR` | the decoder tests in `src/vision/decode/` (`--ignored`) | A directory of image files with the raw RGB dump the reference image library wrote for each; every file must decode to the same bytes. |
| `GAUDIUM_IMAGE_PIPELINE_REF_DIR` | `vision::media::tests::reference_pipeline_records_match_bit_for_bit` (`--ignored`) | A directory written by `gaudium/tests/data/vision/make_pipeline_refs.py`: image files with the patch rows of the checkpoint's own image processor, which must match bit for bit. |
| `GAUDIUM_G4V_MODEL` | `engine::gemma4::vision::tests::reference_pixel_rows_match_bit_for_bit` (`--ignored`) | The Gemma 4 model directory whose processor settings the check uses (with `GAUDIUM_G4V_REF_DIR`). |
| `GAUDIUM_G4V_REF_DIR` | `engine::gemma4::vision::tests::reference_pixel_rows_match_bit_for_bit` (`--ignored`) | A directory of Gemma 4 image records (`tests/data/vision/gemma4/make_gemma4_refs.py`): the processor's pixel rows must match them bit for bit. |
| `GAUDIUM_G4A_MODEL`, `GAUDIUM_G4A_CLIP`, `GAUDIUM_G4A_ROWS` | `engine::gemma4::direct::image::tests::a_clips_soft_tokens_match_a_reference` (`--ignored`) | A Gemma 4 12B model directory, a WAV clip of at most 30 s, and the clip's soft tokens written by `gaudium/tests/data/audio/make_raw_refs.py`: the host's part of the Direct audio input with the checkpoint's projection must reproduce them. |
| `GAUDIUM_G4A_MODEL`, `GAUDIUM_G4A_REFS` | `engine::gemma4::direct::audio::tests::card_audio_matches_a_reference` (`--ignored`, needs the card) | A Gemma 4 E2B or E4B model directory, a directory of WAV clips `<name>.wav` with the soft tokens `gaudium/tests/data/audio/make_encoder_refs.py` wrote for them in `<name>.bf16`, the kernel directory and the H6 tables: the Direct audio encoder must reproduce the rows (mean cosine above 0.99), the same bits every time. It writes its own rows to `<name>.got`. |
| `GAUDIUM_MARKER_MODELS` | `server::http_tests::typed_marker_tests::typed_markers_on_real_checkpoints` (`--ignored`) | Colon-separated model directories: with each one's own tokenizer and chat template, a control marker typed in message data must encode as its plain text, and a prompt without markers as before. |
| `GAUDIUM_TEST_CARDS` | `media::probe::tests::every_open_card_answers_for_itself` (`--ignored`, opens the cards) | The compute nodes of the cards to open, separated by commas (`/dev/accel/accel2,/dev/accel/accel5`): each one's own control node must answer for it, and with several open a question that names none must be refused. Only inside a job that holds these cards. |
| `GAUDIUM_TEST_TABLE_DIR` | `engine::qwen4_ple::tests::a_card_that_reads_the_one_table` (`--ignored`) | Folder of the small checkpoint whose lookup table is read. Set by the test that starts this one as a process of its own |
| `GAUDIUM_TEST_PANIC_SERVER` | the tests in `src/server/panic_tests.rs` (feature `rattle-trial`) | Set by the tests themselves for the processes they start: the case, its limits and its folder. |
| `GAUDIUM_TEST_DIRECT_PREFIX_CLOSE_CASE` | `engine::direct_prefix::tests::direct_prefix_card_open_guard_child` (feature `rattle`) | Set by the test `direct_prefix_executes_openrattle_before_card_open_and_falls_back_after` for the processes it starts: which implementation plans the transfers (`rattle`, `both` or `rust`). |
| `GAUDIUM_TEST_RAPID_SIGCHLD` | `a_clean_worker_exit_remains_waitable` in `tests/rapid_child_exits.rs` | The parent test sets this to `default` or `ignored` so the child can check its inherited SIGCHLD disposition before restoring it. |
| `GAUDIUM_TEST_UP_TO_THE_GRANT` | the tests `a_load_reads_every_header_ahead_of_the_grant` | Set by the test itself for the process it starts: the folder with the damaged weight files. |
| `GAUDIUM_CALIBRATION_PROGRESS_TEST` | `cli::commands::tests::fp8_calibration_progress_survives_broken_stderr` | Set by the test for its subprocesses to select a working or broken stderr stream. |
| `GAUDIUM_FIRST_SCALES_BROKEN_STDERR_TEST` | `engine::first_scales::tests::calibration_diagnostics_are_best_effort_when_stderr_breaks` | Set by the test for its subprocess with broken stderr. |
| `GAUDIUM_FIRST_SCALES_OUTPUT_TEST` | `engine::first_scales::tests::a_measured_table_gets_its_name_only_after_a_run_that_ended_well` | Set by the test for the processes that stand for a calibration: how each ends, and the table's place. |
| `GAUDIUM_VISION_REF_DIR` | `vision::tests::reference_prompt_records_match_bit_for_bit` (`--ignored`) | A directory of reference prompt records (token ids, image grids, positions, patch rows) that the prompt layout and the image preprocessing must reproduce. |
| `GAUDIUM_GGUF_REF_DIR` | `gguf::tests::reference_gguf_files_open_and_decode` (`--ignored`) | A directory of published GGUF files (and its `dspark/` subdirectory): every file must open, the Inkling 2 Mini model must have its 744 tensors with architecture `inkling2_loop` and NVFP4 weights, every NVFP4 tensor its per-expert `.scale`, and one row of every type must decode to finite numbers. |
| `GAUDIUM_INKLING2_GGUF` | `engine::inkling2::gguf_source::tests::gguf_and_checkpoint_pack_the_same_device_tensors`, `tokenizer::gguf::tests::inkling2_gguf_tokenizer_matches_the_checkpoint`, `server::chat::tests::inkling2_gguf_renders_like_the_checkpoint`, `engine::inkling2::vision::gguf_tower::tests::projector_and_checkpoint_pack_the_same_tower` (`--ignored`, with `GAUDIUM_INKLING2_DIR`) | A GGUF file of the same Inkling 2 model as the checkpoint directory `GAUDIUM_INKLING2_DIR`: both must pack byte-identical device tensors, the tokenizer built from the file's metadata must equal the one of `tokenizer.json` (every token, every merge, the fixture cases), and the file's chat template must render the Jinja2 fixture contexts and a set of chat requests to the same prompts and ids as the checkpoint's. The projector file beside it must give the checkpoint's tower geometry, image spec and every tower device tensor byte for byte. |
| `GAUDIUM_DFLASH2_DIR` | `gguf::tests::dflash2_gguf_matches_the_checkpoint` (`--ignored`, with `GAUDIUM_DFLASH2_GGUF`); `engine::qwen4::direct::multi::live::setup_tests::dflash2_verifiers_take_the_widest_prompt_tiles_that_fit` (`--ignored`, with `GAUDIUM_QWEN4_DIR` and the release kernels); `engine::qwen4::direct::decode::speculative::verifier_plans_every_target_format_on_the_release_objects` (`--ignored`, with `GAUDIUM_QWEN4_DIR` and the release kernels) | The safetensors checkpoint directory of the DFlash2 drafter in `GAUDIUM_DFLASH2_GGUF`, or of the Qwen4 drafter whose Direct verifier plans are checked: at every context the verify widths load and the widest prompt tile that fits the HBM budget joins them. |
| `GAUDIUM_DFLASH2_GGUF` | `gguf::tests::dflash2_gguf_matches_the_checkpoint` (`--ignored`, with `GAUDIUM_DFLASH2_DIR`) | A BF16 GGUF file of a DFlash2 drafter (architecture `dflash`): the drafter configuration read from its metadata must equal the checkpoint's, and every checkpoint tensor must come out of the GGUF store under its name, shape and dtype, byte for byte, with nothing left over. |
| `GAUDIUM_QWEN_DIR` | `gguf::tests::qwen35_gguf_and_projector_match_the_checkpoint` (`--ignored`, with `GAUDIUM_QWEN_GGUF`) | The checkpoint directory of the Qwen3.5 / 3.8 model in `GAUDIUM_QWEN_GGUF`. |
| `GAUDIUM_QWEN_GGUF` | `gguf::tests::qwen35_gguf_and_projector_match_the_checkpoint` (`--ignored`, with `GAUDIUM_QWEN_DIR`) | A BF16 GGUF file of a Qwen3.5 / 3.8 model with a BF16 or F32 projector file (`mmproj*.gguf`) beside it: the model description, the image spec and every vision-tower tensor read from the files must equal the checkpoint's. |
| `GAUDIUM_QWEN_MOE_DIR` | `gguf::tests::qwen35_moe_gguf_matches_the_checkpoint` (`--ignored`, with `GAUDIUM_QWEN_MOE_GGUF`) | A checkpoint directory (BF16, or block-FP8) of the Qwen3.5 / 3.6 mixture-of-experts model in `GAUDIUM_QWEN_MOE_GGUF`. |
| `GAUDIUM_QWEN_MOE_GGUF` | `gguf::tests::qwen35_moe_gguf_matches_the_checkpoint` (`--ignored`, with `GAUDIUM_QWEN_MOE_DIR`) | A BF16 GGUF file of a Qwen3.5 / 3.6 mixture-of-experts model: its model description must equal the checkpoint's, and every text tensor of the checkpoint must be in the GGUF store under its name and shape, equal (BF16) or within block-FP8 rounding (an FP8 checkpoint); routed experts are compared for the first, second and last expert of every layer. |
| `GAUDIUM_QWEN4_DIR` | `model_text::qwen4_chat::tests::the_documented_example_encodes_to_the_reference_ids` (`--ignored`); `engine::qwen4::direct::multi::live::setup_tests::dflash2_verifiers_take_the_widest_prompt_tiles_that_fit` (`--ignored`, with `GAUDIUM_DFLASH2_DIR`); `engine::qwen4::direct::decode::speculative::verifier_plans_every_target_format_on_the_release_objects` (`--ignored`, with `GAUDIUM_DFLASH2_DIR` and the release kernels) | A Qwen4 model directory (its `tiktoken.model` and `tokenizer_config.json`): the documented chat example of the model's tokenizer notes must encode to the ids they list, a `<think>` in user text staying ordinary text. Also the Qwen4-35B-A3B checkpoint whose Direct verifier plans that test builds. |
| `GAUDIUM_MG_MODEL` | `engine::muse_glimmer::vision::tests::{encoder_matches_hf_reference,encoder_stages_match_hf}` (`--ignored`) | A Muse Glimmer checkpoint directory used by the ignored vision encoder reference tests. |
| `GAUDIUM_MG_STAGE_PREFIX` | `engine::muse_glimmer::vision::tests::encoder_stages_match_hf` (`--ignored`) | Path prefix of stage-by-stage `.npy` reference dumps for the Muse Glimmer vision tower check. |
| `GAUDIUM_MG_TEST_IMAGE` | `engine::muse_glimmer::vision::tests::{encoder_matches_hf_reference,encoder_stages_match_hf}` (`--ignored`) | Input test image path fed to the Muse Glimmer vision encoder reference tests. |
| `GAUDIUM_MG_VISION_REF` | `engine::muse_glimmer::vision::tests::encoder_matches_hf_reference` (`--ignored`) | Path to the `.f32` reference output tensor from Hugging Face for the Muse Glimmer vision encoder. |
| `GAUDIUM_VIT_MODEL` | the `card_encoder_matches_the_host` tests of `engine::direct_vit::qwen_vl` and `engine::muse_glimmer::vision`, `card_tower_matches_a_reference` of `engine::gemma4::direct::image::tests` and `engine::inkling2::direct::image::tests`, `engine::direct_vit::card_tests::card_times_of_the_parts_of_a_layer` (`--ignored`) | A checkpoint directory with a Qwen-VL or the Muse Glimmer vision tower, whose encoder on the card must match the one on the host, or of the Gemma 4 31B or Inkling 2, whose soft tokens must match the reference rows of `GAUDIUM_VIT_REFS`. Needs the card, the kernels directory and the H6 coefficient file. |
| `GAUDIUM_VIT_OUT` | `engine::direct_vit::qwen_vl::tests::card_encoder_matches_the_reference` (`--ignored`) | A directory that gets the card's rows of every picture, as `f32`; optional |
| `GAUDIUM_VIT_PATCHES` | `engine::direct_vit::qwen_vl::tests::card_times_of_a_picture` (`--ignored`) | The largest picture, in patches, the timed encoder has programs for; 8,192 without it |
| `GAUDIUM_VIT_REFS` | `card_tower_matches_a_reference` of `engine::gemma4::direct::image::tests` and `engine::inkling2::direct::image::tests` (`--ignored`) | Gemma 4: the output directory of `tests/data/vision/gemma4/make_gemma4_refs.py` for that checkpoint. The test leaves its own soft tokens beside them (`<stem>.got.bf16`, for `cmp_soft.py`). Inkling 2: a directory of pictures `<stem>.png`, each with `<stem>.tower.f32`, the rows a 32-bit run of the original vision tower makes of it. |
| `GAUDIUM_VIT_IMAGE` | the `card_encoder_matches_the_host` tests of `engine::direct_vit::qwen_vl` and `engine::muse_glimmer::vision` (`--ignored`) | The PPM image those checks shrink to two sizes and encode. |
| `GAUDIUM_NEMOCHONK_DIR` | `model_spec::nemochonk::tests::checkpoint_dir_from_env_validates_every_tensor_and_byte` (`--ignored`) | A NemoChonk checkpoint directory (`params.json` and `consolidated.safetensors.index.json`) verified against the tensor and byte catalog of `model_spec/nemochonk/`. |
| `GAUDIUM_NEMO_REF` | `engine::nemochonk::sparse::card_tests::card_dsa_real_nano_block3_against_n1_ref` (`--ignored`, needs the card) | Directory containing per-block 32-bit reference `.npy` dumps for a prompt (`prefill_block_*`, `decode_00_block_*`) compared against real on-card Sparse MQA execution. |
| `GAUDIUM_PCI` | `engine::nemochonk::cards::prefill_cache::tests` (`--ignored`, needs the card) | Target card PCI address (`domain:bus:device.function`) for ignored cached-prefill single-card tests. |
| `GAUDIUM_TEKKEN_JSON` | `tokenizer::tekken::tests::real_tekken_json_loads_and_roundtrips`, `server::chat::tests::real_tekken_matches_reference_corpus_token_for_token` (`--ignored`) | Path to a real Tekken v15 `tekken.json` tokenizer file verified for exact roundtrip and cross-checked token for token against a reference corpus. |
| `GAUDIUM_TEKKEN_CROSSCHECK_JSON` | `tokenizer::tekken::tests::real_tekken_matches_mistral_common_crosscheck`, `server::chat::tests::real_tekken_matches_reference_corpus_token_for_token` (`--ignored`) | Path to a JSON corpus of plain-text and chat/tool/reasoning-effort cases with reference Tekken v15 token IDs. |
| `GAUDIUM_NEMO_MODEL` | `engine::nemochonk::vision::tests::card_vision_matches_32bit_reference` (`--ignored`, needs the card) | A NemoChonk checkpoint directory (Nano or Flash) whose Direct vision tower and projector are qualified against the 32-bit processor reference dumps. |
| `GAUDIUM_NEMO_REF_DIR` | `engine::nemochonk::vision::tests::card_vision_matches_32bit_reference` (`--ignored`, needs the card) | Directory holding 32-bit processor reference vision dumps (`vision/<name>_emb.npy`) for the checkpoint named by `GAUDIUM_NEMO_MODEL`. |
| `GAUDIUM_NEMO_INPUTS_DIR` | `engine::nemochonk::vision::tests::card_vision_matches_32bit_reference` (`--ignored`, needs the card) | Directory holding input `.npy` (CHW f32) and `.png` pictures corresponding to the dumps under `GAUDIUM_NEMO_REF_DIR`. |
| `GAUDIUM_NEMO_MAX_PATCHES` | `engine::nemochonk::vision::tests::card_vision_matches_32bit_reference` (`--ignored`, needs the card) | Optional patch-count override for the NemoChonk Direct vision card test (`0` or unset defaults to `(max_image_size / patch_size)^2`, 12,100 patches). |
| `GAUDIUM_DIRECT_PLANNER` | `tests/direct_planner.rs` (`the_native_planner_answers_as_rust_does`, `--ignored`) | A program that speaks the words of the [Direct planner](direct-planner.md): the test gives it its requests within 384 MiB of address space and takes no answer but the one this build gives. `tools/rattle/planner check` builds the program from the engine's planner files with OpenRattle and runs the test. The [Rapid client](rapid.md) also accepts this path for offline custom order validation. |
| `GAUDIUM_UPDATE_KERNEL_SOURCES` | `tests/direct_kernel_sources.rs` | `1` = record the current sources of the pinned Direct kernels in `kernels/tpc/direct_sources.txt`. It takes the rebuilt kernel directory and refuses objects without a pin. |
| `GAUDIUM_UPDATE_REFERENCE` | `tests/reference_docs.rs` | `1` = rewrite the copy of the help text on this page from the binary instead of failing when it differs. |

<!-- test-variables:end -->

## Variables read by the tools

These are read by the scripts under `tools/`, not by the engine or its tests.

| Variable | Read by | Meaning |
|---|---|---|
| `GAUDIUM_HYGIENE_SITE_RE` | `tools/hygiene.sh` (and the hooks in `tools/githooks/`) | An extended regular expression of the site's own names (host names, domains, user names, mount points) that no tracked file, file name or commit message may contain. Read from the environment, else from the gitignored `config.env` of the checkout or of the repository's main checkout. Unset: only the generic checks run. |
| `HYGIENE_MAX_KB` | `tools/hygiene.sh` | The largest tracked file allowed, in KB (default 2048); larger files must be listed in `tools/hygiene.allow`. |
