# Gaudium

Gaudium is an inference engine for the **Intel Gaudi 2** (HL-225 HPU), built from scratch
for that chip: its MME matrix engines, TPC vector cores, HBM, DMA engines and SynapseAI's
compiled-recipe launch model. It has its own speculative decoding, whose output is
token-identical to plain one-token-at-a-time decoding, and an OpenAI-compatible HTTP/SSE
server with a bundled Web UI. The [terminal harness](cli/README.md) supports inline vision input,
streaming ghost drafts, skills, MCP tools and reviewed workspace edits.

## Status

> **Gaudium is under active development**, written in **Rust with a formally verified Bend 2
> core** (see [Architecture](#architecture)). Each part is designed for the card and has to
> earn its place by measured speed, memory or exactness there. Interfaces and flags still
> change, and nothing here is a stable release.

What the engine does today:

- Runs the Qwen3, Qwen3.5 / 3.8, Qwen3.6 MoE and Qwen4 MoE models, Muse Glimmer, Gemma 4 and Inkling 2
  ([Supported models](#supported-models)), from Safetensors checkpoints in BF16 or FP8, and
  from GGUF files for Qwen3.5 / 3.8 and Inkling 2.
- Speculative decoding with several drafter kinds (DSpine, a DFlash2 block drafter, a model's
  own MTP head or assistant drafter), always token-identical to the non-speculative run.
- [DFusion](docs/dfusion.md) learns a small proposal head from verified tokens on one
  selected model. Direct Qwen3.8, Qwen4 and Muse Glimmer can start from the target
  alone or use a matching drafter. Training supports local checkpoints, passive and
  idle updates, and opt-in synthetic lessons. The target weights stay frozen.
- Image input for vision-language checkpoints, also under the speculative methods that
  passed the vision regression suite ([`docs/vision-suite.md`](docs/vision-suite.md)).
- Long contexts with up to 1,048,576 positions on single-lane Direct Qwen4 and
  Muse Glimmer. The engine checks the device memory plan before loading.
- An FP8 K/V cache for the Qwen3.5 / 3.8 hybrids (`--kv-cache fp8`, scale tables from
  `--kv-calibrate`): half the K/V bytes per position, so a longer context fits.
- An opt-in FP8 readout matrix for the untied Qwen3-family models running FP8 weights
  (`--lm-head fp8`, off by default and not yet measured on the card:
  [`docs/lm-head-fp8.md`](docs/lm-head-fp8.md)).
- Prefix reuse between consecutive Qwen requests, and from host memory when the card no longer
  holds a conversation (another conversation or model in between, the idle release of the
  card): `--cache-ram`.
- Several requests at once (`--parallel N`): each in a lane of its own (its own K/V rows,
  recurrent state, and prefix reuse on Qwen / Inkling 2 models), the decoding lanes in each
  compatible group (speculative verify or K = 0) stepped together in one launch that reads the
  weights once, every stream token-identical to the same request run alone. Dense Qwen3 /
  Qwen3.5 / Qwen3.8 models (including concurrent text and image requests when the engine gives
  each lane private decode RoPE; without a drafter or with DSpine, DFlash2 or their own MTP
  head), Qwen3.6 mixture-of-experts models (text and images, without a drafter or with their
  MTP head or DFlash2), Qwen4 mixture-of-experts models (text and images, without a drafter or
  with their MTP head or DFlash2), Gemma 4 models (K = 0, `-assistant`, or text-only DFlash;
  media requests run exclusively, without cross-request prefix reuse), and Inkling 2 models
  (text and images, without a drafter or with `--draft-model <id>=mtp`), for now. Qwen lanes
  also serve per-request sampling penalties, `logit_bias`, structured output / grammars,
  and per-token `logprobs` alongside speculative lanes on plain requests.
  On Qwen4 models a long prompt is prefilled tile by tile beside the other lanes: a lane that
  decodes keeps stepping (every busy lane gets the same share of the card). Of two prompts
  that prefill together, the one with less left goes first, so a short prompt does not wait
  for a long one; a prompt that is passed over still gets a tile every few of the other's.
- Several choices per chat completion (`n`, up to `--max-choices`): a greedy request runs once
  and returns that stream as every choice; sampled choice `i` runs with seed + i and equals the
  request sent alone with that seed. With lanes the choices run beside each other and the
  prompt is prefilled once (the other lanes copy its rows on the card).
- An OpenAI-compatible (and Anthropic-style) chat API with streaming, tool calls, PDF input
  (its text layer, read by the server's own PDF reader), an optional MCP proxy for the Web UI,
  optional HTTPS on the same port, and A2UI interfaces. See the [structured reply example](docs/schema-constraints.md)
  for numeric ranges, string lengths, calendar formats and positional arrays.

## Supported models

The engine reads a checkpoint's `config.json` (or a GGUF file's metadata) and picks the model
family from it. The Checkpoints column names the ones the engine is developed and measured with.

For Direct, see the [DFusion compatibility table](docs/dfusion.md#choose-a-starting-point)
for the supported target weights, drafters, context sizes and seed options.
Some combinations in the engine-wide list below require another backend.

| Family | Checkpoints | Weights | Speculative decoding | Images | Several requests at once (`--parallel`) |
|---|---|---|---|---|---|
| Qwen3.5 / Qwen3.8 (hybrid DeltaNet + attention, dense) | Qwen3.8-27B | BF16, FP8 (also an FP8 K/V cache), GGUF | DSpine, DFlash2, own MTP head | yes, and video | yes: text, images and video (on Direct at K = 0) |
| Qwen3.6 MoE | Qwen3.6-35B-A3B | BF16, FP8, GGUF | own MTP head, DFlash2 | yes | yes: dense or routed form, text and images, K = 0, MTP head or DFlash2 (`--moe-lanes <id>=off` for one lane; a host-spilled expert cache stays at one lane). Direct: text and images on 1, 2, 3 (BF16 weights only), 4 or 8 lanes at K = 0, on 1, 2, 4 or 8 with DFlash2 |
| Qwen4 MoE | Qwen4-35B-A3B | BF16, FP8 (on Direct also the model's own FP8 release) | DFlash2 (optionally gated by the MTP head: `--mtp-gate`, or `GAUDIUM_MTP_GATE=1` for the server), own MTP head. Direct supports greedy and sampled DFlash2 on one or more lanes, with BF16 or FP8 weights. | yes | yes: text and images, K = 0, MTP head, or DFlash2 (uncached experts only; BF16 card-verified, FP8 unit-tested) |
| Muse Glimmer | Muse-Glimmer-1.5-30B | BF16 or FP8 dense weights (`--precision fp8`, batched FP8 experimental) | Direct DFlash2 assistant or DFusion seed on one lane | on the card or the host | text and images at K = 0, including DFusion teacher mode |
| Qwen3 (dense) | Qwen3-8B | BF16, FP8 | DSpine | no | yes |
| Gemma 4 | E2B, E4B, 12B, 31B | BF16, FP8 | matching `-assistant` drafter or `DFlashDraftModel` via `--spec dflash2` | yes, and video on Direct, and audio on E2B / E4B / 12B | yes: K = 0, `-assistant`, or text-only DFlash (image and audio requests run exclusively; no cross-request prefix reuse). Direct: text, images, video and audio at K = 0 or `-assistant`, with prefix reuse in every lane |
| Inkling 2 | Inkling-2-Mini | BF16, FP8, GGUF | own block drafter (`--draft-model <id>=mtp`) | yes | yes: text and images, K = 0 or own MTP drafter (`--draft-model <id>=mtp`). Direct: the same on one or more lanes, with prefix reuse in every lane |

Notes:

- **Holo4.** The BF16 releases of [Holo4-27B](https://huggingface.co/Hcompany/Holo4-27B)
  and [Holo4-35B-A3B](https://huggingface.co/Hcompany/Holo4-35B-A3B) use the dense and MoE
  Qwen3 paths above, respectively. Both have 262,144 native positions. Start without a drafter.
  Both omit the MTP weights. Use `--chat` for the checkpoint's prompt. A client supplies screenshots
  and tool definitions and handles the returned actions. Host tests cover both models. Card checks
  are pending.
- **Context.** Up to 256K positions on the Qwen3-family models that support it. A Qwen4 MoE
  model serves any context up to its native 1,048,576 tokens that the card's memory holds, with
  or without a drafter (`--model-ctx <id>=<N>`): the block selection ranks up to 2,490,368
  positions. A context the card cannot hold is refused when the server starts, with the memory
  figures.
- **Images with a drafter.** DSpine, the Qwen models' DFlash2 drafters and MTP heads,
  Inkling 2's own drafter and Gemma 4's `-assistant` drafter all run with image input. A model
  with any other drafter is served text only.
- **Sampled requests on Qwen4 MoE.** Direct can verify proposals
  with the seeded host sampler. Other backends use K = 0 for sampled requests.
- **More detail.** `gaudium --help-all` ([`docs/reference.md`](docs/reference.md)) has every option
  per family. `gaudium --inspect-model <dir|file.gguf>` checks a checkpoint without opening the
  card.

## Architecture

Gaudium follows **"Verified Core, Rust Shell"**, built with
[RustyBends](https://github.com/Josephur/RustyBends):

| Part | Where | What |
|---|---|---|
| Verified core | `gaudium/verified/*.bend` | Decision logic written in [Bend 2](https://github.com/bendlang/bend) with proved `law`s: device and recipe lifecycles, KV-cache and HBM accounting, token / context budgets, tensor bounds, request routing. Proofs are checked at `cargo build` time and erased; the functions are emitted as plain Rust. |
| Rust shell | `gaudium/src/` | SynapseAI FFI, tensor buffers, Safetensors and GGUF loading (host dequantisation of the GGUF block types), tokenizer, chat templates, sampling, the HTTP server and CLI. No crates beyond the Rust standard library at run time. |
| Device kernels | `kernels/` | TPC-C kernels (compiled with `tpc-clang`) and the Synapse Graph Compiler glue plugins. |
| Web UI | `ui/` | A self-contained browser UI served by `gaudium --serve`. |

`rusty-bends-build/` is a copy of the RustyBends build crate (a build dependency only, so
nothing of Bend reaches the binary). Proved laws are locked in `gaudium/rusty-bends.lock`
so that a later change cannot quietly weaken one.

## Releases

The [Releases](https://github.com/Josephur/Gaudium/releases) page has archives with the
`gaudium` binary, the Web UI and the kernel sources. They hold no Intel Gaudi software and no
compiled kernel: install the Intel Gaudi driver and SDK from Intel, then build the kernels with
`make -C kernels` in the unpacked archive. `INSTALL.md` in the archive has the steps, and
`gaudium --version` prints the version. The same files also come as `.deb`, `.rpm` and Arch
packages with a systemd unit (not enabled); after installing one, `sudo gaudium-build-kernels`
builds the kernels. The release is built with OpenRattle for x86-64-v3 processors, and the link of
its executable is unproved. The files with `cargo` in their names are the same version built with
Cargo, for any x86-64 processor. [`docs/releasing.md`](docs/releasing.md) describes how a release is cut.

## Building

You need:

- A Linux host with an Intel Gaudi 2 card and the
  [Intel Gaudi SDK](https://docs.habana.ai/en/latest/Installation_Guide/index.html) (SynapseAI,
  `tpc-clang`, headers under `/usr/include/habanalabs`) to build the kernels and run on the card.
  Install it from [Intel's package repository](https://vault.habana.ai/) (`habanalabs-dkms`,
  `habanalabs-firmware`, `habanalabs-graph`, `habanalabs-tools`; tested with 1.24). Its license
  does not allow redistribution, so Gaudium does not include any of it.
- Rust (stable) and [Bend 2](https://github.com/bendlang/bend) at the version in
  `gaudium/bend.pin` (looked up at `~/.bend/bin/bend`, or set `BEND_BIN`).
- Lean (via `~/.elan/bin` or `PATH`), so the build also kernel-checks every proof. The
  commands below use `BEND_VERDICT=require`, which fails without Lean; on a host without
  it, leave `BEND_VERDICT` unset (proofs are then only type-checked, with a warning) or set
  it to `off`.

```bash
# Kernels and glue plugins (on the Gaudi host, needs the Intel Gaudi SDK)
make -C kernels -j"$(nproc)"

# Engine: checks every Bend law (needs Lean with BEND_VERDICT=require), then builds
cd gaudium
BEND_VERDICT=require cargo build --release --features release
cargo test

# Web UI tests
cd ../ui && node --test test/
```

The verified core and the Rust tests build and run without a Gaudi card; only running a
model needs one.

This is the build for development. A release is built with OpenRattle by `packaging/engine.py build`, and
`--builder cargo` gives the build above ([`docs/releasing.md`](docs/releasing.md)). For the compiler and the
processor it needs, see the [native OpenRattle build and host prerequisites](docs/reference.md#native-openrattle-prerequisites).

## Running

```bash
gaudium --help-all                  # every flag and environment variable
gaudium --version                   # the version
gaudium                             # verified-core self-check
gaudium --hpu-smoke                 # small live test on the card
gaudium --serve --model <model_dir> --kernels <kernel_build_dir> --ui-dir ui \
        --max-ctx 32768             # API + Web UI on port 8090
gaudium --make-cert <dir> --cert-names <host>,<address>   # a certificate for HTTPS (below)
```

[`docs/reference.md`](docs/reference.md) has the full `--help` text and every environment
variable; [`docs/mcp-proxy-https.md`](docs/mcp-proxy-https.md) covers the MCP proxy and HTTPS
(with the certificate `--make-cert` makes and how to trust it on each device);
[`docs/vision-suite.md`](docs/vision-suite.md) the vision regression suite
(`gaudium --vision-suite`).

Only one process may open the card at a time. The
[G2CFirm guide](docs/g2cfirm.md) covers image selection, Direct-SCAL
generation and serving, saved prompts and separate V5 qualification.
The [inference observatory](docs/observatory.md) exposes Direct steps to agents
and replays the same captures in a WebGL 2 viewer.

## Contributing

Read [`AGENTS.md`](AGENTS.md) (the project rules: verified-first logic, exactness, memory
planning, repo hygiene) and [`BEND_GUIDE.md`](BEND_GUIDE.md) before changing code. Every
change lands through a pull request.

## License

Gaudium is released under the [MIT License](LICENSE). The copy of `rusty-bends-build` is
Apache-2.0, like RustyBends. Third-party libraries bundled with the Web UI are listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
