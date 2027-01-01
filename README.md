# Gaudium

Gaudium is an inference engine for the **Intel Gaudi 2** (HL-225 HPU), built from scratch
for that chip: its MME matrix engines, TPC vector cores, HBM and DMA engines. Its own programs
run there directly, without a graph compiler. It has its own speculative decoding, whose output is
token-identical to plain one-token-at-a-time decoding, and an OpenAI-compatible HTTP/SSE
server with a bundled Web UI. The [terminal harness](cli/README.md) supports inline vision input,
streaming ghost drafts, skills, MCP tools and reviewed workspace edits.

## Status

> **Gaudium is under active development**, written in **Rust, with proved parts in
> OpenRattle**, and released as an OpenRattle build (see [Architecture](#architecture)). Each part is designed for the card and has to
> earn its place by measured speed, memory or exactness there. Interfaces and flags still
> change, and nothing here is a stable release.

What the engine does today:

- Runs the Qwen3, Qwen3.5 / 3.8, Qwen3.6 MoE and Qwen4 MoE models, Muse Glimmer, Gemma 4 and Inkling 2
  ([Supported models](#supported-models)), from Safetensors checkpoints in BF16 or FP8, plus
  Qwen3 / Qwen3-VL text embedding GGUF files (explicit `--precision bf16` or `--precision fp8`
  when quantised on disk; GGUF support is **incomplete**, see #783 and #1203).
- Speculative decoding with several drafter kinds (DSpine, a DFlash2 block drafter, an
  assistant drafter, Inkling 2's own drafter), always token-identical to the non-speculative run.
- [DFusion](docs/dfusion.md) learns a small proposal head from verified tokens on one
  selected model. Direct Qwen3.8, Qwen4 and Muse Glimmer can start from the target
  alone or use a matching drafter. Training supports local checkpoints, passive and
  idle updates, and opt-in synthetic lessons. The target weights stay frozen.
- Image input for vision-language checkpoints, also under the speculative methods that
  passed the vision regression suite ([`docs/vision-suite.md`](docs/vision-suite.md)).
- Long contexts with up to 1,048,576 positions on single-lane Direct Qwen4 and
  Muse Glimmer. The engine checks the device memory plan before loading.
- An FP8 K/V cache for Qwen3, Qwen3.5 / 3.8 and the global layers of Gemma 4 (`--kv-cache fp8`,
  without a table of scales): half the K/V bytes per position, so a longer context fits.
- Prefix reuse between consecutive Qwen requests, and from host memory when the card no longer
  holds a conversation (another conversation or model in between, the idle release of the
  card): `--cache-ram`.
- Several requests at once (`--parallel N`): each in a lane of its own (its own K/V rows,
  recurrent state, and prefix reuse on Qwen / Inkling 2 models), the decoding lanes in each
  compatible group (speculative verify or K = 0) stepped together in one launch that reads the
  weights once, every stream token-identical to the same request run alone. Dense Qwen3 /
  Qwen3.5 / Qwen3.8 models (including concurrent text and image requests when the engine gives
  each lane private decode RoPE; without a drafter or with DSpine or DFlash2), Qwen3.6 and
  Qwen4 mixture-of-experts models (text and images, without a drafter or with DFlash2),
  Gemma 4 models (without a drafter or with their `-assistant`), and Inkling 2 models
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

The engine reads a checkpoint's `config.json` and picks the model family from it. The Checkpoints column names the ones the engine is developed and measured with.

For Direct, see the [DFusion compatibility table](docs/dfusion.md#choose-a-starting-point)
for the supported target weights, drafters, context sizes and seed options.
The engines of older versions could do some things these cannot do yet, GGUF files among them:
see [Features that are still missing](docs/outstanding-features.md) and [Upgrading](docs/upgrading.md).

| Family | Checkpoints | Weights | Speculative decoding | Images | Several requests at once (`--parallel`) |
|---|---|---|---|---|---|
| Qwen3.5 / Qwen3.8 (hybrid DeltaNet + attention, dense) | Qwen3.8-27B | BF16, FP8 (also an FP8 K/V cache) | DSpine, DFlash2 | yes, and video | yes: text, images and video |
| Qwen3.6 MoE | Qwen3.6-35B-A3B | BF16, FP8 | DFlash2 | yes | yes: text and images on up to 8 lanes, without a drafter or with DFlash2 |
| Qwen4 MoE | Qwen4-35B-A3B | BF16, FP8 (also the model's own FP8 release) | DFlash2, for greedy and sampled requests | yes | yes: text and images, without a drafter or with DFlash2 |
| Muse Glimmer | Muse-Glimmer-1.5-30B | BF16 or FP8 dense weights (`--precision fp8`, batched FP8 experimental) | DFlash2 assistant or DFusion seed on one lane | on the card or the host | text and images at K = 0, including DFusion teacher mode |
| Qwen3 (dense) | Qwen3-8B, Qwen3-VL-Embedding-8B (text embeddings, Safetensors or GGUF) | BF16, FP8 (explicit `--precision` required for quantised GGUF; GGUF vision projector and other GGUF targets **incomplete**, #783) | DSpine (chat) | Safetensors embeddings only (GGUF vision projector **incomplete**, #783) | yes (chat lanes; embedding `--parallel N` splits context across slots) |
| Gemma 4 | E2B, E4B, 12B (can miss facts in prompts above 131,072 tokens, [details](docs/quality.md#gemma-4-12b-facts-in-long-prompts)), 31B | BF16, FP8 | matching `-assistant` drafter or `DFlashDraftModel` via `--spec dflash2` (one lane) | yes, and video, and audio on E2B / E4B / 12B | yes: text, images, video and audio, without a drafter or with `-assistant`, with prefix reuse in every lane |
| Inkling 2 | Inkling-2-Mini | BF16, or FP8 experts (`--precision hybrid-moe-fp8`) | own block drafter (`--draft-model <id>=mtp`) | yes | yes: text and images, without a drafter or with its own, with prefix reuse in every lane |
| MiniCPM-o (**incomplete**, [state and issues](docs/minicpm-o.md)) | MiniCPM-o-5_5: its text decoder only, host-tested, not yet run on a card | BF16, FP8 | none yet (#1559) | not yet (#1560; video #1562, audio #1561, speech #1563, duplex #1564) | no: one slot (#1559) |

Notes:

- **Holo4.** The BF16 releases of [Holo4-27B](https://huggingface.co/Hcompany/Holo4-27B)
  and [Holo4-35B-A3B](https://huggingface.co/Hcompany/Holo4-35B-A3B) use the dense and MoE
  Qwen3 paths above, respectively. Both have 262,144 native positions. Start without a drafter.
  Both omit the MTP weights. Use `--chat` for the checkpoint's prompt. A client supplies screenshots
  and tool definitions and handles the returned actions. Host tests cover both models. Card checks
  are pending.
- **MiniCPM-o 5.5.** Support is **incomplete**: the text decoder of
  [MiniCPM-o-5_5](https://huggingface.co/openbmb/MiniCPM-o-5_5) loads on the Qwen3.6 path and is
  served as text on one slot. Pictures (#1560), audio (#1561), video (#1562), speech (#1563), the
  duplex mode (#1564), several slots and drafters (#1559) are missing and refused with their
  issue. Host tests cover it. Card checks are pending. [What works and what does not](docs/minicpm-o.md).
- **Context.** Up to 256K positions on the Qwen3-family models that support it. A Qwen4 MoE
  model serves any context up to its native 1,048,576 tokens that the card's memory holds, with
  or without a drafter (`--model-ctx <id>=<N>`): the block selection ranks up to 2,490,368
  positions. A context the card cannot hold is refused when the server starts, with the memory
  figures.
- **Gemma 4 12B with long prompts.** It accepts prompts up to its full context of 262,144 tokens,
  including the reply. In our retrieval test it found every fact in prompts of up to 131,072 tokens.
  In longer ones it can miss facts. At 163,840 tokens the original model, run on a CPU, missed the
  same one. [What was measured](docs/quality.md#gemma-4-12b-facts-in-long-prompts).
- **Images with a drafter.** DSpine, the Qwen models' DFlash2 drafters,
  Inkling 2's own drafter and Gemma 4's `-assistant` drafter all run with image input. A model
  with any other drafter is served text only.
- **Sampled requests on Qwen4 MoE.** Proposals are verified with the seeded host sampler.
- **More detail.** `gaudium --help-all` ([`docs/reference.md`](docs/reference.md)) has every option
  per family. `gaudium --inspect-model <dir|file.gguf>` checks a checkpoint without opening the
  card.

## Architecture

OpenRattle compiles the release from the same Rust sources that Cargo builds for development.
The engine builds its own command lists for the card and launches them through the
[G2CFirm SDK](https://github.com/Josephur/G2CFirm-SDK), without a graph compiler.

| Part | Where | What |
|---|---|---|
| Engine, server and command line | `gaudium/src/` | Model families, scheduling, sampling, speculative decoding, the HTTP server and the CLI |
| Shared crates | `gaudium/{both,decisions,files,text,base,pictures,video,card}/` | Processes, file formats, tokenizers and grammars, memory plans, media, card access. No crates from outside the project at run time except the SDK |
| OpenRattle parts | `gaudium/rattle/` | Parsers and safety decisions with proofs. The proofs cover these modules, not the linked program ([details](docs/rattle.md)) |
| Card programs | `kernels/` | TPC kernels in C and assembly, compiled with `tpc-clang` |
| Web UI | `ui/` | A self-contained browser UI served by `gaudium --serve` |

Assembly is used where a measurement showed that it is faster. The
[project layout](AGENTS.md#project-layout) in the contributor guide says where each kind of work belongs.

## Releases

The [Releases](https://github.com/Josephur/Gaudium/releases) page has archives with the
`gaudium` binary, the Web UI and the kernel sources. They hold no Intel Gaudi software and no
compiled kernel: install the Intel Gaudi driver and SDK from Intel, then build the kernels with
`make -C kernels` in the unpacked archive. `INSTALL.md` in the archive has the steps, and
`gaudium --version` prints the version. The same files also come as `.deb`, `.rpm` and Arch
packages with a systemd unit (not enabled); after installing one, `sudo gaudium-build-kernels`
builds the kernels. The release is built with OpenRattle for x86-64-v3 processors, and the link of
its executable is unproved. The files with `cargo` in their names are the same version built with
Cargo, for any x86-64 processor. [Upgrading](docs/upgrading.md#what-a-machine-needs) lists what a
machine needs to run a model (including accepting a host-compiled `libhl-thunk.so` build by its
SHA-256). [`docs/releasing.md`](docs/releasing.md) describes how a release is cut.

## Building

You need:

- A Linux host with an Intel Gaudi 2 card and the
  [Intel Gaudi SDK](https://docs.habana.ai/en/latest/Installation_Guide/index.html) (SynapseAI,
  `tpc-clang`, headers under `/usr/include/habanalabs`) to build the kernels and run on the card.
  Install it from [Intel's package repository](https://vault.habana.ai/) (`habanalabs-dkms`,
  `habanalabs-firmware`, `habanalabs-graph`, `habanalabs-tools`; tested with 1.24). Its license
  does not allow redistribution, so Gaudium does not include any of it.
- Rust (stable).

```bash
# Kernels (on the Gaudi host, needs the Intel Gaudi SDK)
make -C kernels -j"$(nproc)"

# Engine
cd gaudium
cargo build --release --features release
cargo test

# Web UI tests
cd ../ui && node --test test/
```

The engine and its tests build and run without a Gaudi card. Only running a model needs one.

This is the build for development. A release is built with OpenRattle by `packaging/engine.py build`, and
`--builder cargo` gives the build above ([`docs/releasing.md`](docs/releasing.md)). For the compiler and the
processor it needs, see the [native OpenRattle build and host prerequisites](docs/reference.md#native-openrattle-prerequisites).

## Running

```bash
gaudium --help-all                  # every flag and environment variable
gaudium --version                   # the version
gaudium                             # self-check of the decision functions
gaudium --own-card-lock --doctor --on-card <kernel_build_dir>   # host checks and a small calculation on the card
gaudium --serve --model <model_dir> --kernels <kernel_build_dir> --ui-dir ui \
        --h6 <h6_file> --max-ctx 32768   # API + Web UI on port 8090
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

Read [`AGENTS.md`](AGENTS.md) (the project rules: proofs, exactness, memory planning, repo
hygiene) before changing code. Every change lands through a pull request.

## License

Gaudium is released under the [MIT License](LICENSE). Third-party libraries bundled with the Web UI are listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
