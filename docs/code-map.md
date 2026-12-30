# Code map

One line for every source file, grouped like the table in "Project layout" of [AGENTS.md](../AGENTS.md). Search it before you search the tree:

```bash
grep -i 'prompt lookup' docs/code-map.md          # which file does it
grep -A40 'engine/direct_lanes/' docs/code-map.md # what else is in that folder
```

The lines are the first sentence each file says of itself. Never edit them here: change the text at the top of the file, then run `tools/code-map` and commit both. The same command settles a merge conflict in this file. Unit tests stand beside the code they test (`x_tests.rs`, `x/tests.rs`) and are not listed. Vendored code and recorded data are not listed either.

## I want to change X, where do I start

| Change | Start here | Then |
|---|---|---|
| Add a model family | `gaudium/src/model_spec/families.rs` recognises the checkpoint, `gaudium/src/engine/direct_target.rs` names its engine | Follow `gaudium/src/engine/gemma4/direct/`, the family with the most shared parts: `plan.rs` memory, `program.rs` steps, `batch.rs` lanes, `reuse.rs` kept prompts, `worker.rs`. Chat text in `gaudium/src/server/chat/` and `gaudium/src/server/outparse/`. The compiler then asks for answers in `gaudium/src/engine/load_formats.rs` and `gaudium/src/engine/option_support.rs` |
| Add or change a number format | `gaudium/src/engine/load_formats.rs` says which family runs what | Packing in `gaudium/src/engine/fp8_pack.rs`, `gaudium/src/engine/w4/` or `gaudium/src/engine/lbf16/`, products in `gaudium/src/engine/direct_dense.rs` and `gaudium/src/engine/direct_fp8.rs`, K/V cache in `gaudium/src/engine/kv8.rs`, the model screen in `gaudium/src/server/formats.rs` |
| Add a start option | `gaudium/src/cli/serve.rs` and `gaudium/src/cli/generate.rs`, or `gaudium/src/cli/options.rs` for one that stands before the command | Help in `gaudium/src/cli/usage.rs` and `gaudium/src/cli/usage_generate.rs`, which family honours it in `gaudium/src/engine/option_support.rs`, then refresh `docs/reference.md` (AGENTS.md section 7) |
| Schedule several slots | `gaudium/src/engine/direct_lanes/` decides whose turn it is, for every family but NemoChonk | `gaudium/src/engine/nemochonk/runtime/scheduler.rs` for NemoChonk, the server's queue in `gaudium/src/server/lanes.rs`, the context split in `gaudium/base/src/ctx_budget.rs` |
| Draft tokens | `gaudium/src/engine/shared/spec/` chooses the drafter and the width | Drafter graphs in `gaudium/src/engine/shared/drafts/`, several lanes in `gaudium/src/engine/direct_lane_drafts.rs`, NemoChonk in `gaudium/src/engine/nemochonk/runtime/drafter.rs`, learned drafts in `gaudium/src/dfusion/` |
| Reuse prompts | `gaudium/src/engine/direct_state.rs` describes what a prompt leaves on the card | Copies in `gaudium/src/engine/direct_prefix.rs`, host memory in `gaudium/src/cache_ram/`, disk in `gaudium/src/prompt_store.rs` |
| Change a card kernel | `kernels/tpc/`, build rules in `kernels/tpc/kernels.mk` | Simulator cases in `kernels/sim/` ([guide](kernel-sim.md)), then the pin in `kernels/tpc/direct_sources.txt` and in the family's `kernels.rs`, `catalog.rs` or `abi.rs`. `gaudium/tests/direct_kernel_sources.rs` checks them |
| Add a server route | `gaudium/src/server/routes.rs` lists every route with its access rule | The handler in `gaudium/src/server/handlers/`, a test in `gaudium/src/server/http_tests/`, the text in `docs/server.md` |
| Change the page | `ui/js/ui/` draws, `ui/js/lib/` holds the logic without a page | Tests in `ui/test/`, guide in `docs/ui.md` |
| Change what the live page of the card shows | `gaudium/card/src/live_report/` writes the record | Launch timeline in `gaudium/card/src/live_profile/`, format in `docs/profiling.md` |

<!-- map:begin (written by tools/code-map; do not edit by hand) -->

## Command line, help, options

### `gaudium/src/`

- `main.rs`: Gaudium command-line entry point

### `gaudium/src/cli/`

- `arguments.rs`: Token and occurrence handling shared by the task parsers
- `commands.rs`: Standalone CLI utility commands (inspect, compare, tokenize, calibrate, pack, smoke, embed, self-check)
- `direct.rs`: The options that choose and set a Direct engine (`--<family>-direct`, coefficients)
- `generate.rs`: `--generate` CLI command implementation
- `mod.rs`: CLI subcommand dispatch and modules
- `options.rs`: Global front-option parsing, runtime configuration, and shared CLI option helpers
- `processor_x86_64.c`: Ends a native build with a message on a processor it cannot run on
- `retired_env.rs`: Environment variables that no longer do anything
- `serve.rs`: `--serve` CLI argument parser and server configuration builder
- `tokens.rs`: Reads lists of token ids
- `turn.rs`: The one contract of the commands that read options: which command a line names, and when it asks for help
- `usage.rs`: CLI task help and the full operator reference
- `usage_generate.rs`: CLI help text (environment variables, `--generate`, and `--embed` options)
- `workers.rs`: Early worker, Direct-SCAL replay/batch, NIC profile, DFusion, and observatory dispatches

## HTTP server, model loading and switching, tools, chat formats

### `gaudium/src/model_text/`

- `mistral_chat.rs`: Mistral v15 / Tekken chat protocol (NemoChonk): OpenAI-style messages, tools, model settings (`reasoning_effort`, `json_schema`), thinking blocks and image …
- `qwen4_chat.rs`: The Qwen4 chat protocol: OpenAI-style messages (and tools) to an ordered list of segments, each a piece of text tagged with whether special-token strings in it …
- `rattle_chat.rs`: Shared Rattle bridge for `mistral_chat` and `qwen4_chat` (flat JSON tape encoding and dual-mode comparison wrapper)
- `shared_tokenizers.rs`: One tokenizer for the models of a list that have the same tokenizer files

### `gaudium/src/server/`

- `a2ui.rs`: A2UI (agent-to-user-interface, protocol version 1.0) as a per-request option of the chat endpoints
- `admission.rs`: Model admission, lane/context/vision/drafter planning and engine configuration
- `audio_in.rs`: Audio clips for Gemma 4 E2B, E4B and 12B
- `callback_clock.rs`: How long a request's output handlers took, for the `--verbose` log
- `chat_fields.rs`: The top-level request fields of `POST /v1/chat/completions`, each in one class
- `choices.rs`: `n` choices of one chat completion (`n` on `POST /v1/chat/completions`)
- `completion.rs`: Plain text completion requests: `POST /completion` (the native shape) and `POST /completions`, `POST /v1/completions` (the OpenAI text-completion shape)
- `conn.rs`: One accepted client connection: plain HTTP or TLS on the same port
- `context.rs`: The context a registered model runs at, changed from the model screen
- `ctx_budget.rs`: The context a server is configured with (`--max-ctx`, or a model's `--model-ctx`) is the total budget of that model
- `direct.rs`: Matched externally leased Direct owners behind the ordinary HTTP server
- `draft_tokens.rs`: The number of draft tokens as the server offers it: the start option `--draft-tokens`, the request field `gaudium_draft_tokens` and the range a client may …
- `embeddings.rs`: OpenAI-compatible embeddings endpoint (`POST /v1/embeddings`, `POST /embeddings`) and cross-request dynamic batch coalescing queue (`EmbedHub`)
- `fault_exit.rs`: `--exit-on-card-fault <dir>`: a server whose card is closed for good ends its process, so that a service manager starts a new one
- `first_load.rs`: The model that a start loads by itself
- `formats.rs`: What a Direct model is loaded in, as the model screen offers it and changes it: the formats of its weights and of its cache, its drafter and that one's format
- `fusion.rs`: DFusion uses the normal server owner, queue and shutdown sequence
- `ghost.rs`: Ghost drafts on the wire (`--ghost-drafts`, `crate::ghost`)
- `http_head.rs`: Bounds on the head of a request (request line plus header lines) and the errors reading a request answers with
- `http_io.rs`: HTTP/1.1 request parsing, response/SSE writers, API key auth, and TLS redirect handling
- `images.rs`: Image aliases on a resident stock Direct lease
- `insight.rs`: The readouts of the features on the NIC cores (`--context-radar`) on the wire
- `jinja.rs`: A compact Jinja2 interpreter for model chat templates
- `lane_launches.rs`: The launch feed of a generation served in a lane
- `lanes.rs`: The server side of `--parallel N`: chat requests for a model served with lanes wait in that model's queue, in arrival order, and one lane session per model (a …
- `lifecycle.rs`: `AppState` card lifecycle: loading, parking, switching, idle work, and teardown
- `load_origin.rs`: Which model load runs, since when, and who asked for it
- `loop_guard.rs`: The repetition guard: the server's default-on stop for a reply that repeats itself
- `mcp_client.rs`: An MCP client for the tools the server runs itself (the Messages MCP connector, `mcp_servers`): initialize, `tools/list` and `tools/call` over Streamable HTTP …
- `media_lease.rs`: Borrow the decoder cores of the resident model's card for a hardware media decode
- `mod.rs`: Zero-dependency OpenAI-compatible HTTP/SSE + Gaudium Web UI server
- `multipart.rs`: Request bodies read as a stream, and `multipart/form-data` (RFC 7578) parts read from one
- `outparse.rs`: Streaming output parser: generated text -> reasoning, content and tool calls
- `penalty_fields.rs`: Request fields of the sampler penalties: `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias`, parsed and range-checked into …
- `prompt_fmt.rs`: Assistant message formatting, logprobs, built-in chat prompt templates, and model arg parsing
- `prompt_prep.rs`: Request cancellation, API error/stream shaping, prompt rendering/tokenization, and `run_chat`
- `prompt_run.rs`: Core request execution pipeline (`PreparedPrompt` and `run_prompt`)
- `readout.rs`: Builders of what a readout client (the Gaudium Web UI) reads from this server: the model description, the method names, a request's timings, its accept …
- `refused_prompts.rs`: The last requests whose scores were not finite (`direct_close::tells_broken_scores`): the card refused a step of them, or the engine saw the scores
- `registry.rs`: Optional private registry
- `requests.rs`: Recent chat requests, as the server reports them
- `response_store.rs`: The in-memory store of past responses (`POST /v1/responses` with `store`): what `GET /v1/responses/{id}`, `GET /v1/responses/{id}/input_items` and …
- `routes.rs`: The route table: every route the router in `handle_request` serves, with its kind, and the API key gate that answers or refuses a request by that kind
- `sampling_fields.rs`: The sampler fields of a request, for every route and model: read and held to their ranges once, before the request takes a lane or wakes an engine. (Penalties …
- `setup.rs`: The model screen's requests: what can be loaded, and the start of a load
- `shutdown.rs`: Server startup, TLS setup, connection accept loop, and ordered graceful/panic shutdown
- `state.rs`: Server configuration, model registry entries, lifecycle state, event hub, and `AppState`
- `status.rs`: `AppState` query, status, telemetry snapshot, model entry, and `/props` JSON builders
- `structured.rs`: Request fields of structured output, parsed into the reply grammar (`crate::grammar`)
- `telemetry.rs`: Card power, temperature and utilization for the readout (`--card-telemetry`), from an optional source, sampled on a thread of its own every `EVERY` and never …
- `tool_loop.rs`: The server-side tool loop: a Messages request whose tools the server runs itself (the MCP connector, `mcp_servers`) is answered over several generation rounds
- `turn_prefill.rs`: Turn prefill (`--turn-prefill`): after a reply, the server reads the opening of the conversation's next turn ahead while the card is idle
- `turn_queue.rs`: Fair card-turn queue, switch-hold scheduling, wait tickets, and parallel lane driver
- `typed_markers.rs`: Control markers inside message data stay text
- `ui_page.rs`: The identity of the chat page: a digest of the files it consists of
- `wait_stages.rs`: Where a request's time went before the engine took it, and where it went after that beside reading and writing: one log line each when that was long
- `weight_control.rs`: Turns the edited weights of a model on and off (`POST /gaudium/patch`)

### `gaudium/src/server/anthropic/`

- `content.rs`: Messages API content block conversion: system prompts, documents, images/audio, tool results, MCP tool results, and user/assistant message turns
- `mod.rs`: Messages API (`POST /v1/messages`, `/v1/messages/count_tokens`) as a translation layer onto the chat pipeline
- `output.rs`: Messages API output `Builder`: accumulates parser deltas into content blocks and emits matching SSE events and non-streaming message JSON
- `translate.rs`: Messages API request translation: `mcp_servers`, `mcp_toolset`, client tools, `tool_choice`, `thinking`, `output_config`, and chat-completions body assembly

### `gaudium/src/server/batches/`

- `http.rs`: HTTP endpoints for `/v1/messages/batches` and `/v1/batches` plus startup summary
- `mod.rs`: Request batches: `/v1/messages/batches` (the Messages-API shape) and `/v1/batches` (the OpenAI shape, its input and output in the Files API) over one queue …
- `record.rs`: Batch record types, JSON/JSONL formatting, and atomic filesystem helpers
- `runner.rs`: Background batch runner thread, per-thread cancellation hook, and in-memory handler dispatch
- `store.rs`: Persistent on-disk batch queue (`BatchStore`), scheduling, expiry sweep, and finalization

### `gaudium/src/server/card_queue/`

- `client.rs`: Device open-stats check, queue tool invocation, waiter subprocess lifecycle, and background tick loop for `CardQueue`
- `mod.rs`: The server as an ordinary member of the card queue (`--card-queue`, `docs/card-sharing.md`)
- `policy.rs`: Read-only queue state parsing (`QueueView`, `History`), wait-time estimation (`Eta`), idle-yield policy evaluation, and engine-endpoint status formatting for …

### `gaudium/src/server/chat/`

- `media.rs`: Message, tool-call, and multimodal media-part conversion for chat templates
- `mod.rs`: Chat request -> prompt: the request's messages and tools become the context of the model's own chat template (what the reference tokenizer library's …
- `protocols.rs`: Native Qwen4 and Mistral/Tekken chat protocol renderers and tool-call JSON shaping
- `render.rs`: Jinja chat template rendering, tool-choice policy resolution, and date injection

### `gaudium/src/server/direct/`

- `aliases.rs`: Select owners by the exact served ID

### `gaudium/src/server/documents/`

- `expand.rs`: Turns the document parts of a request into text and page images, for each of the three APIs
- `mod.rs`: Documents in requests: Messages `document` blocks with a PDF or text source (`base64` or `url`), chat-completions `file` parts and Responses `input_file` parts …

### `gaudium/src/server/file_store/`

- `meta.rs`: File id parsing, filename sanitization, MIME sniffing, and atomic metadata serialization
- `mod.rs`: The server's file store: the files of the Files API (`/v1/files`, `files.rs`), kept in one directory with a total quota and a per-file cap (`--files-dir` …
- `store.rs`: `FileStore` operations: open/restore, staged uploads, verified ledger commit, read, list, and delete
- `types.rs`: File store ownership, metadata, errors, staging/upload guards, and ledger state types

### `gaudium/src/server/files/`

- `mod.rs`: The Files API over the file store (`file_store.rs`), in the OpenAI shape and the Messages-API shape, and `file_id` sources in chat and Messages requests
- `resolve.rs`: Puts the content of an uploaded file where a request names its `file_id`
- `routes.rs`: The routes of the Files API that list, read and delete files

### `gaudium/src/server/handlers/`

- `control.rs`: Handlers of everything that generates no text: model loads, engine controls, tokenizing and counting
- `inference.rs`: Handlers of the generating routes: chat, Messages, Responses and their stored results
- `mod.rs`: HTTP endpoint handlers (SSE streams, models, control, tokenize, chat, messages, responses, completions, static UI)

### `gaudium/src/server/images/`

- `lanes.rs`: The progress of the images that one group of requests makes

### `gaudium/src/server/jinja/`

- `eval.rs`: Runs a parsed chat template
- `filters.rs`: The filters, methods and functions a chat template can call
- `lex.rs`: Splits a chat template into text and tags, and a tag into tokens
- `ops.rs`: The operators and tests of the template language on its values
- `parse.rs`: Parses the tokens of a chat template into its tree
- `rattle.rs`: The parts that the parser in Rattle gives, as the interpreter's own tree
- `value.rs`: The values of a template, and how Python compares and prints them

### `gaudium/src/server/outparse/`

- `blocks.rs`: The message-block form: a reply written as typed blocks the model opens itself, `<|message_model|>[NAME]<|content_TYPE|>...<|end_message|>`, ended by …
- `calls.rs`: Reads the tool calls inside a reply, in each family's form
- `format.rs`: How each model family writes its reasoning and its tool calls, found from the chat template
- `muse_glimmer.rs`: Muse Glimmer channel-scoped reasoning and ATEM XML-style tool-call parser
- `parser.rs`: The reader's main loop: which part of a reply the text belongs to
- `rattle.rs`: What the library in Rattle says about a reply, as the parser's own types
- `scan.rs`: Finds tags and stop strings in a reply that arrives in pieces: the first of several words, or how much of the text can not become one of them any more
- `steps.rs`: The next step of a reader of tool calls: what the text of a block says from here on

### `gaudium/src/server/proxy/`

- `exchange.rs`: HTTP/1.1 upstream request/response-head exchange, redirect following (`open_exchange`), and `/cors-proxy` route handler (`handle`) for `McpProxy`
- `headers.rs`: Proxy request/response header filtering, same-origin / DNS-rebinding caller checks (`Caller`), and `--server-name` parsing
- `mod.rs`: The MCP proxy: `GET | POST | DELETE /cors-proxy?url=<target>`
- `relay.rs`: Server-initiated proxy fetches (`fetch`, `fetch_document`) and streaming response relay (`relay`, `write_page`) for `McpProxy`
- `target.rs`: Proxy CLI configuration (`ProxyOptions`), allow-list pattern parsing/matching, and target URL parsing, redirect resolution, and credential-redacted display …
- `wire.rs`: Upstream socket/TLS stream wrapper, HTTP/1.1 response head parser, chunked/length body framing decoder, and proxy error/chunk writers

### `gaudium/src/server/responses/`

- `messages.rs`: Responses API conversation-item conversion (`message`, `reasoning`, `function_call`, `function_call_output`) into chat messages
- `mod.rs`: The OpenAI Responses API (`POST /v1/responses` and the stored-response endpoints) as a translation layer onto the chat pipeline
- `output.rs`: Responses API output builder, SSE event emission, usage/error formatting, and `GET /v1/responses/{id}/input_items` pagination
- `translate.rs`: Responses API request translation: top-level field validation, input item normalization, `text.format`, function tools, and `tool_choice` conversion onto the …

### `gaudium/src/server/stream_out/`

- `emit.rs`: Launch-aligned chunk emission, thinking cut/resume, prefill progress, and delta JSON helpers
- `mod.rs`: Writer of one streamed chat completion: the text of a decode launch goes out as ONE server-sent chunk when that launch is complete, with the request's …
- `sink.rs`: Shared SSE connection sink, cancellation trait, and keep-alive heartbeat loop
- `writer.rs`: `StreamOut` state, constructors, timings, insight/logprob staging, and UTF-8 char draining

## Reading a checkpoint's configuration

### `gaudium/src/gguf/`

- `adapter.rs`: GGUF tensors presented through the weight store the engines read (`SafetensorsStore`), so a packer keeps asking for tensors by their checkpoint names
- `cursor.rs`: Bounds-checked binary cursor and header / KV / tensor-index parser for GGUF v2/v3 files
- `dequant.rs`: Host decoders of the ggml tensor types, to `f32` and to BF16
- `dflash2.rs`: A DFlash2 drafter given as a GGUF file (`general.architecture` `dflash`), presented as its safetensors checkpoint: the drafter's `config.json` from the file's …
- `file.rs`: Mapped single-file (`GgufFile`) and multi-shard (`Gguf`) checkpoint containers plus tensor metadata (`TensorInfo`) and directory/split discovery helpers
- `inspect.rs`: `gaudium --inspect-model <file.gguf | dir>`: what a GGUF model holds, checked
- `mod.rs`: GGUF checkpoint reader (versions 2 and 3) over a read-only memory map
- `qwen3.rs`: GGUF metadata, synthetic config JSON, and lazy tensor store for Qwen3 and Qwen3-VL (`arch = "qwen3" | "qwen3vl" | "qwen3_vl"`), including causal LMs and …
- `qwen35.rs`: A GGUF of the Qwen3.5 / 3.8 family (`general.architecture` `qwen35` or `qwen35moe`) under the checkpoint names the Qwen packers read …
- `qwen35_vision.rs`: The vision tower of a Qwen3.5 / 3.8 model given as a GGUF file: a projector file beside the model (`mmproj*.gguf`, `clip.projector_type` `qwen3vl_merger`) …
- `rattle.rs`: `super::parse`, read by the library in Rattle
- `types.rs`: GGUF metadata value types and ggml tensor types: format facts of the GGUF specification (ids, element sizes, block geometry), kept as tables and pinned by tests
- `values.rs`: GGUF metadata value representations (`Value`, `ArrayView`, `StrIter`, `ByteStrIter`) and scalar decoders over borrowed memory-mapped slices

### `gaudium/src/model_spec/`

- `declared.rs`: The weight format a checkpoint declares in the `quantization_config` of its `config.json`
- `families.rs`: Per-family checkpoint spec detection and sub-spec parsers (Inkling 2, Qwen4, Muse Glimmer, Gemma 4, and NemoChonk `params.json`)
- `helpers.rs`: Shared JSON field readers, layer-count bounds, YaRN scaling parser, and error helpers for `model_spec`
- `mod.rs`: Unified model checkpoint spec parser & validator
- `parse.rs`: Pure-Rust `config.json` parser (`ModelSpec::from_config_json_in_rust`)
- `types.rs`: Model specification data types (`ModelFamily`, `ModelSpec`, per-family sub-specs, `SamplerDefaults`, `PoolingType`, `MoeSlots`, and `SpecError`)
- `validate.rs`: Kernel-baked geometry validation for `ModelSpec` across all supported families

### `gaudium/src/model_spec/nemochonk/`

- `block.rs`: One decoder block: its kind, its tensors, and what it reads and writes
- `build.rs`: Puts the description together from `params.json` and the index
- `build_tensors.rs`: The tensors of the indexer and of the experts of one block
- `config.rs`: The parts of `params.json` as they are read: recurrence, attention, experts, residuals, formats, vision and drafter
- `drafter_vision.rs`: The tensors of the MTP drafter and of the vision tower
- `fields.rs`: Reads one field of a JSON object, or says what is wrong with it
- `index.rs`: The safetensors index: which tensors a checkpoint has, which of them have scales, and whether they are the expected ones
- `mod.rs`: Unified model description for the NemoChonk (Mistral 5) hybrid architecture
- `params.rs`: Reads the whole of `params.json`, with the pattern of its blocks
- `partition.rs`: Opt-in Full-FP8 decode-balanced stage partitioning (`GAUDIUM_NEMO_STAGE_BALANCE`)
- `rattle.rs`: Rattle bridge for NemoChonk `params.json` parsing & validation (`gaudium_rattle::nemochonk_spec`)
- `residual.rs`: What each sublayer reads from the wide-residual stream and writes to it
- `sections.rs`: Reads and checks each section of `params.json`
- `state.rs`: Formats and bytes of what a lane keeps from step to step: recurrent state and caches
- `tensor.rs`: Element types, and the names, shapes and bytes of a tensor, a linear weight and the packed experts of a block
- `totals.rs`: Counts of blocks, bytes of weights, and the list of all tensors

### `gaudium/src/weight_patch/`

- `mod.rs`: Declarative checkpoint edits
- `view.rs`: A checkpoint's folder with edited weights in it

## Parts all models share: loading, prompts, lanes, scheduling, sampling, workers

### `gaudium/src/engine/`

- `checkpoint_fixtures.rs`: Small made-up checkpoints for the host tests of the loaders
- `direct_abi.rs`: Shared Direct-SCAL TPC ABI validation, tensor building, and kernel staging
- `direct_audio.rs`: Audio clips of a Direct request, for every family: what a load admits, the frame that carries them to the worker that owns the card, and how the table of kept …
- `direct_batch_pick.rs`: The server's side of a pick in a batch, for requests with a grammar, penalties or logprobs
- `direct_beside.rs`: What several lanes have room for beside their context, and what images would take of it
- `direct_calibrate.rs`: The FP8 calibration pass of the Direct engines: a prompt runs on the ordinary BF16 programs, and the inputs of every layer's products are read back for the …
- `direct_close.rs`: How a Direct model closes behind a request that failed: one rule for every family, with one lane or several
- `direct_dense.rs`: Dense projections of the Direct engines, shared by the model families, in BF16 or with FP8-143 operands (exponent bias 7, the scales left to the kernels before …
- `direct_dflash2.rs`: The Direct launches of a block drafter's own kernels (`gaudium_df_*`, and the ring forms `gaudium_ds_ctxr` and `gaudium_ds_softr`) at the sizes of its graph's …
- `direct_doctor.rs`: `--doctor --on-card <kernel_dir>`: one small calculation on the card, without a model, checked bit for bit
- `direct_experts.rs`: The routed experts of a Direct program, shared by the Direct model families: the size of a pass, the node of the step graph that stands for it, and the …
- `direct_f32_rows.rs`: The greedy tokens of FP32 readout rows, and the rows in BF16, without reading the rows
- `direct_feed.rs`: What a Direct worker tells its parent of a request as it runs: the prompt rows read, the first token, each decode step and the drafts a step verifies
- `direct_files.rs`: Prompts of a Direct engine on disk (`--prompt-store`, `crate::prompt_store`): what a file holds of one, and how it gets there and back
- `direct_fp8.rs`: FP8-143 pieces shared by the Direct engines: matrix views, the static activation cast and the tables that feed the cast and the per-channel scale after an FP8 …
- `direct_gdn.rs`: The gated DeltaNet recurrence of a prompt tile, shared by the Direct model families, with its products by the matrix engines
- `direct_graph.rs`: What the on-card encoders share: a program's operations with the edges their data needs, the launches of a kernel table, and copies
- `direct_h6.rs`: `--h6 auto`: the coefficient table (H6) out of the vendor's own graph library on this machine
- `direct_handover.rs`: Which of a load's drafters makes the next drafts (`--draft-beside`)
- `direct_hbm.rs`: The HBM one Direct-SCAL session may plan, from the card itself
- `direct_host.rs`: Host memory behind the kept prompts of a Direct engine: conversations the card has lost come back from the worker's own memory instead of being read again
- `direct_image.rs`: Images of a Direct request, for every family: the sizes a load admits, the frame that carries them to the worker that owns the card, and the rows they take in …
- `direct_lane_drafts.rs`: The host's side of the steps that verify the drafts of several lanes: how each lane drafts, the words the card reads before such a step, and what each lane …
- `direct_left.rs`: How the server sees a worker of a Direct model leave, and what it does with one that stays
- `direct_list.rs`: List schedule of one Direct program, shared by the Direct model families
- `direct_load.rs`: Loading helpers every Direct family uses: the verified H6 tables, the weights (`packing`: read, packed and uploaded at the same time) and zeroing device state …
- `direct_open.rs`: Shared standalone Direct-SCAL opening primitive used by both `super::load_engine` and the standalone CLI modes (`--generate`, `--embed`, `--fp8-calibrate`)
- `direct_order.rs`: DAG edges of a Direct program lowered from a graph in program order
- `direct_owner.rs`: Grant and progress for the process executing a Direct batch
- `direct_plans.rs`: Load plans a process remembers
- `direct_prefix.rs`: Prompt reuse of the Direct engines: device copies of the state later rows overwrite (attention rings, recurrent state), the shared table of which prompt …
- `direct_prompt.rs`: Prompt submissions for Direct loads with one or two tile buffers
- `direct_refusal.rs`: A load that is refused, and not broken: this card has no room for it
- `direct_restarts.rs`: How often a server puts a model back on the card behind a failure: it loads the model again (`direct_close.rs`), or its process ends to be started again …
- `direct_row_list.rs`: Tokens from the best scores of a logits row, without reading the row
- `direct_sampling.rs`: Temperature draws for continuous Direct batches
- `direct_schedule.rs`: The order in which a Direct program issues its operations
- `direct_select.rs`: On-card DFlash2 candidate selection for Direct-SCAL engines, shared by the model families
- `direct_spare.rs`: Programs a load has in several sizes: what serves each need, and what found no room
- `direct_state.rs`: The state a prompt leaves on the card, described once for a model family (`PromptState`)
- `direct_steer.rs`: Shared activation steering (`--steer`) for Direct-SCAL engines
- `direct_target.rs`: Checkpoint-level Direct routing
- `direct_trace.rs`: Opt-in time breakdown of Direct-SCAL programs, shared by the Direct model families
- `direct_wait.rs`: Waiting for the other side of a Direct worker's link without falling asleep
- `direct_windows.rs`: Kernels that run one behind the other share an instruction window, so a core fetches the code of all of them once (about a microsecond each time)
- `direct_wire.rs`: Shared transport for Direct workers
- `direct_worker.rs`: One fresh SCAL process for the lifetime of a selected resident alias
- `embed.rs`: Batch planning, host postprocessing and the JSON answer of Direct embeddings (Qwen3 / Qwen3-VL)
- `file_awake.rs`: Keeps the drive of a table awake while requests look rows up in its files
- `first_scales.rs`: The activation scales of a model that starts with FP8 weights and has no table yet: measured once by the shared calibration (`gaudium --fp8-calibrate`) over …
- `graph_shared.rs`: Small helpers the model families share: the step-bucket ladder, the soft cap of a logits row and the `/slots` view of the lanes
- `host_pick.rs`: A request's host sampler
- `host_table.rs`: One table in host memory for all cards of a server
- `host_tier.rs`: Host-RAM tier of prefix reuse, engine side: what is copied between the device and the store (`cache_ram.rs`), and when
- `kv8.rs`: [kv8] FP8 K/V caches of the trunk's attention (`--kv-cache fp8`)
- `lane_media.rs`: The images or audio clips of the requests of one lane, for every family whose lanes read them
- `lane_reuse.rs`: Which rows of earlier prompts the lanes of a Direct engine still hold, and what a request goes on from
- `lane_slices.rs`: The prefill/decode slice driver every lane engine shares
- `listed_pick.rs`: The token of a request with penalties, `logit_bias` or a grammar, from a part of its logits row
- `lm_head.rs`: The readout matrix (`lm_head`) of the Qwen3-family engines: BF16 by default, or, as an opt-in (`--lm-head fp8`), `fp8_143` codes read by the matrix engine's …
- `mem_report.rs`: Itemised device-memory report of a loaded engine: every planned buffer under one of the five ledger categories and a named part of it, for the live record's …
- `mme_moe.rs`: Graph form of a routed mixture of experts whose matrices one MME wave shares (BF16 and FP8)
- `mock.rs`: A card-free stand-in engine for testing the server and the Web UI (`gaudium --serve mock-engine`)
- `mod.rs`: Model weight packers and Intel Gaudi 2 execution engines
- `moe.rs`: Mixture-of-experts MLP block of the Qwen3.5 MoE family on Gaudi 2, in its dense-masked form
- `moe_autoround.rs`: Mixed-precision AutoRound sub-4-bit (2/3/4-bit) routed MoE expert support (`#295`)
- `moe_pack.rs`: The packed expert tier of a routed MoE trunk (`--moe-cache-mb`): under a cap on the HBM of the routed expert tensors, some layers keep their experts as the FP8 …
- `moe_slots.rs`: The plan of a routed-expert slot cache (`--moe-cache-mb`): the routed form with fewer experts on the card than the model has, and the rest in host memory
- `mtp.rs`: MTP (multi-token prediction) drafter on the card: the target checkpoint's own MTP head drafts the next tokens from the hidden rows a step has just verified
- `neutral_graph_fixtures.rs`: Host parity for actual model graph producers and Direct lowering
- `packer.rs`: Model weight packer & RoPE table generator
- `park_tier.rs`: Prefix parking, engine side (`--prefix-park-gb`, off by default): a few prompts' prefill rows kept in device memory beside the one served lane
- `restore_or_read.rs`: A prompt on disk comes back only while that is faster than reading it again
- `rope.rs`: Rotary positions of the slot-indexed decoder tables, shared by every engine that reads them
- `sampler.rs`: On-card sampler subgraph: replaces the readout argmax of a step graph for sampled requests
- `save_behind.rs`: The save a request does not wait for: with several lanes, the prompt a lane held goes to host memory behind the first token of the request that writes over it
- `step_opts.rs`: Options of the decode step graphs that are not part of a model's or a drafter's contract: how the verify rows of the Gated DeltaNet layers keep their state …
- `teacher_force.rs`: Teacher forcing (`GenParams::force_tokens`), written once for the engine families: the forced token of a position
- `test_dir.rs`: Scope synthetic checkpoints to the test that owns them, including during unwinding
- `tree_step.rs`: Tree verify: a speculative step whose rows are the nodes of a draft *tree* (a spine plus alternative leaves) instead of one chain

### `gaudium/src/engine/direct_batch_worker/`

- `client.rs`: The parent's side: the proxy that starts a worker, hands it requests and the steps of the lanes, and is the engine of the server
- `mod.rs`: Shared subprocess proxy and worker loop for Direct-SCAL multi-lane batch servers
- `protocol.rs`: The protocol between a parent and its batch worker: the tags of the link, the messages of a lane, and how requests and readouts cross it
- `worker.rs`: The worker's side: it opens the card behind the grant of its parent, serves requests and lane sessions on the link, and closes

### `gaudium/src/engine/direct_experts/`

- `group.rs`: The grouping of a prompt tile's expert rows into slots, on the card
- `pieces.rs`: The routed experts of a model whose expert matrices are wider than one matrix-engine tile: every product is stored and run in equal pieces of its columns, and …
- `reports.rs`: The counters of the matrix engines, sent by their firmware behind every program of a session that routes experts
- `routes.rs`: The route words of a session's programs, shared by the families that route experts
- `rows.rs`: The expert pass of a step of up to eight rows: one list, whose slots are as high as the step has rows

### `gaudium/src/engine/direct_gdn/`

- `graph.rs`: The graph nodes of the recurrence, for the families whose Direct graphs keep a chunk state

### `gaudium/src/engine/direct_lanes/`

- `fairness.rs`: Fairness between the lanes: the tiles a prompt is read in and their pace, and the way the decoding lanes step so that each pays least
- `mod.rs`: Lanes that read their prompts with the one-lane prompt programs of their family
- `retention.rs`: Load-time sizing for lanes that keep a contiguous copy of their overwritten state at every position
- `scheduling.rs`: Scheduling: the card side of the slice driver, and the loop that gives the card to one prompt tile or one step of the decoding lanes at a time
- `staging.rs`: The staging: the one set of caches a family's prompt programs read into, and what moves between it and a lane
- `teardown.rs`: How a request ends and what it leaves: the refusal that ends it alone, the stop of a lane, and the rows that are dropped or cleared behind it

### `gaudium/src/engine/direct_lanes/retention/`

- `rattle.rs`: The sizes of a load, asked of the library in Rattle: the only file that names `gaudium_rattle::retention`

### `gaudium/src/engine/direct_load/`

- `host.rs`: Shared pre-card host and cgroup memory admission for all Direct-SCAL families
- `kn.rs`: Stream transposed weight banks to their device destinations
- `packing.rs`: The weights of a Direct load on their way to the card
- `weight_files.rs`: The weight files of a load

### `gaudium/src/engine/direct_owner/`

- `command.rs`: Standalone Direct batch input and output

### `gaudium/src/engine/direct_owner/command/`

- `batch.rs`: Standalone lane commands

### `gaudium/src/engine/direct_owner/command/batch/`

- `records.rs`: Standalone batch records
- `serial.rs`: A single owner answers whole JSONL requests directly

### `gaudium/src/engine/direct_pages/`

- `bench.rs`: Card microbenchmark of paged-attention building blocks (`GAUDIUM_PAGES_BENCH`)
- `grid.rs`: Shared paging grid, cursor packing, span partitioning and retained-value range tracking for Direct-SCAL paged attention across model families (Qwen3.8, Muse …
- `joint.rs`: Attention over K/V caches whose rows hold every head of a position, for the Direct engines
- `kernels.rs`: The TPC kernels of paged prompt attention: pinned texts, their contracts and launches
- `mod.rs`: Paged prompt attention for the Direct-SCAL engines, shared by the model families
- `program.rs`: Program nodes of paged prompt attention with the keys as rows
- `row_pipe.rs`: Shared queries-as-rows paged attention (`Q K^T -> softmax16 -> P V -> combine`) for Direct-SCAL engines with 128-channel heads (paired-KV `V [256, keys]` …

### `gaudium/src/engine/direct_pages/bench/`

- `flat.rs`: Attention over K/V pages whose rows hold all heads side by side (`GAUDIUM_PAGES_BENCH=flat`): the products of a head read their columns out of wider rows, and …
- `heads.rs`: Attention of a step of few rows over one page of keys (`GAUDIUM_PAGES_BENCH=heads`): a product of its own for every K/V head, against one value product of the …

### `gaudium/src/engine/direct_prefix/`

- `rattle.rs`: The checked two-sided Direct prefix transfer planner, asked of the library in OpenRattle: the only module in the engine crate that names …

### `gaudium/src/engine/direct_schedule/`

- `priority.rs`: A list schedule of one program by the priorities of its operations

### `gaudium/src/engine/direct_state/`

- `replay.rs`: What a Rapid token replay needs of every Direct family, written once: the order of the rows it reads, and the positions it returns to (`Mark`)

### `gaudium/src/engine/direct_worker/`

- `delivery.rs`: Runs the next block while the results of the last one are delivered
- `dspine.rs`: One socket exchange per committed DSpine or DFlash2 block
- `embed.rs`: The exchange of an embedding worker: whole texts one way and their vectors back
- `fusion.rs`: Qwen4 Direct block transport
- `link.rs`: The rows of best scores a worker sends in place of a whole row: the part of the private socket protocol (`engine::shared::worker_link`) that reads and writes …
- `owner.rs`: The worker's side of the link: it opens the card and serves the requests of its parent

### `gaudium/src/engine/shared/`

- `config.rs`: What a load is asked for: the one configuration every family reads (its name is older than the families)
- `direct_context.rs`: The contexts a Direct layout of K/V pages can be planned for
- `fork_record.rs`: A token of a teacher-forced run where the engine would have gone another way
- `gen_params.rs`: What one request asks of generation: sampling, stops, drafting, reuse and the host-side readers of its tokens
- `gen_report.rs`: What one request reports when it ends
- `image_rows.rs`: Per-request image rows, shared by plain decode and speculative prefill
- `kv.rs`: The lengths that every family counts its K/V caches and its prompt tiles in
- `lease.rs`: The grant a process holds while it has a card open: taken before the open, checked between programs, and the one place that closes the trial parts
- `mod.rs`: What the model families share and none of them owns: the types and helpers that a family used to reach into a sibling for
- `moe_cache_tier.rs`: Where a load keeps the routed experts that do not fit on the card expanded
- `nic_profile.rs`: A private folder of firmware images with the engine's own NIC image in it, checked before use
- `park.rs`: What a load plans for parking held prompts and what parking did for one request
- `ple_tier.rs`: Placement limits for Qwen4 per-layer embedding rows
- `prefix_cache.rs`: Prefix reuse across requests of the Qwen3.5 / Qwen3.8 engine, dense or mixture-of-experts: a request whose prompt starts with rows the engine still holds state …
- `private_dir.rs`: A directory of this process alone in the place for temporary files, which goes with it
- `sampling.rs`: The sampler settings of a request: refused before a load when unusable, and in the form the card reads
- `session_size.rs`: What a Direct session takes of its card beside the data it is opened for
- `tier_report.rs`: Where the rows of a prompt came from and what a host tier measured: what a request reports about its reuse
- `wave_graph.rs`: Dense products in the step graphs of more than one family
- `wave_names.rs`: Tensor names that the step graphs of more than one family agree on: the slots of a batched step, and weights
- `weight_pack.rs`: Host packing of contiguous checkpoint matrices for K-by-N weight banks
- `worker_link.rs`: Private, same-build Unix socket protocol
- `worker_remote.rs`: The parent of a worker process as the worker's engine sees it: the private socket and what the parent asked for

## Drafting

### `gaudium/src/engine/`

- `draft_rows.rs`: Which drafts fill the rows of a verified block
- `draft_scales.rs`: FP8 input scales of a block drafter's layers, from its weights alone
- `draft_shortlist.rs`: Shared family-agnostic draft-only FP8 shortlist LM head, host-side adaptive OOV gate, and 24-core on-card coupled Gumbel-max / greedy sampler
- `spec.rs`: Speculative decoding of the dense Qwen3 / Qwen3.5 / Qwen3.8 family: the graph of a verify step of several rows with a gated DeltaNet checkpoint per row and …
- `spec_dflash2_step.rs`: The Qwen3 verify step with the DFlash2 block drafter appended (`engine::shared::drafts::dflash2` holds the drafter sections; the trunk step is this family's)
- `spec_replay.rs`: Checkpoint-free verify rows of the Gated DeltaNet layers (`--gdn-verify replay`)
- `spec_vmme.rs`: DeltaNet verify rows through the MME (`--gdn-verify mme`): an opt-in speed mode that is NOT token-identical to `K = 0`

### `gaudium/src/engine/draft_shortlist/`

- `groups.rs`: The grouped draft head: a draft step scores only the output rows that can win

### `gaudium/src/engine/draft_shortlist/groups/`

- `cache.rs`: A reusable grouped draft head

### `gaudium/src/engine/shared/drafts/`

- `dflash2.rs`: DFlash2 block drafter on the card (checkpoints of the `DFlash2DraftModel` family: a small non-causal transformer with two-tap dynamic convolutions and a …
- `draft_context.rs`: Shared context cache writes and graph inputs for block drafters
- `draft_vocab.rs`: The token ids a drafter with a reduced vocabulary can propose
- `dspine.rs`: DSpine block drafter on the card (checkpoints of the `DFlashDraftModel` family with a selected-prefix code bridge and a serial exact-sender refinement)
- `mod.rs`: The block drafters a verify step carries on the card, as graph sections every family's step can append
- `packer_dflash2.rs`: Host-side tables and layouts of the DFlash2 drafter: its 1-D RoPE tables, the per-channel parameters of the block kernels, and the base kernels of the two-tap …
- `packer_dspine.rs`: Host-side tables of the DSpine drafter: its 1-D RoPE tables and the serial-refinement tables

### `gaudium/src/engine/shared/spec/`

- `budget.rs`: How many drafts the next step checks, with a plain step as one of the choices and a limit on the time that drafts may lose against plain steps
- `info.rs`: The speculative runtime of a loaded engine as a readout names it
- `length.rs`: How many draft tokens a request lets a step use: the user's word on it, and what a step makes of it
- `lookup.rs`: Prompt lookup for every chain drafter: the lookup rows a step appends to the next block's ids (`dspine::append_lookup_tail`), and the host's own search of the …
- `method.rs`: Which drafter a load runs and how wide it drafts: the choice every family reads from its configuration
- `mod.rs`: Speculative decoding as every family configures and counts it
- `share.rs`: The one width the lanes of a block share: what each lane would choose, and what the block pays for it
- `stats.rs`: What speculation did over a request: steps, drafts offered and drafts accepted
- `width.rs`: How many drafts the next step verifies: the measured cost of each width against what it has been accepting

### `gaudium/src/engine/spec/`

- `verification.rs`: Verification: the graphs of a verify step and their preparation when the engine loads

## Which formats and options each family supports

### `gaudium/src/engine/`

- `load_formats.rs`: Which formats each model family loads on the Direct engine, in one place: what the model screen offers, and what it greys out with a reason
- `option_support.rs`: Which load options and request pins each Direct engine honours, in one place

## Several cards

### `gaudium/src/engine/multi_card/`

- `ahead.rs`: Which waiting command a card prepares while the card before it still works on the input
- `describe.rs`: Family-agnostic multi-card model description, layout selection, and tensor-split validation
- `lane_spread.rs`: Several users in one pipeline of cards: what a card runs while its first waiting command still waits for the card before it, and how far apart the drafted …
- `live_bench.rs`: Live Direct-SCAL multi-card host-memory transport adapter and 4-card hop benchmark
- `mod.rs`: Shared model-agnostic multi-card execution layer (1..=8 Gaudi 2 cards, all Direct families)
- `nic_policy.rs`: Pre-open NIC-core and network-eDMA exclusivity policy for multi-card models (Rule 8)
- `pci.rs`: PCI-address card selection and read-only sysfs discovery
- `placement.rs`: Model-agnostic N-card contiguous block placement planner (all Direct families, 1..=8 cards)
- `program_cache.rs`: Shared model-agnostic prepared-program LRU cache and context-length bucketing
- `relay.rs`: One prompt read by several cards in rotation (`super::rotation`), for any model family
- `rotation.rs`: Prompt blocks in rotation: every card holds the whole model and reads whole blocks of the prompt, card after card, all at the same time
- `seat.rs`: Which card an engine of one card runs on, and one such engine per card of an alias
- `sram_guard.rs`: Shared model-agnostic on-die SRAM flight-overlap guard (`1..=8` cards, all Direct families)
- `telemetry.rs`: The live numbers of a model on several cards
- `users.rs`: Users spread over the cards of one alias
- `worker_sockets.rs`: Short, private Unix listener paths for the workers that connect by name

### `gaudium/src/engine/multi_card/transport/`

- `async_border.rs`: Double-buffered (`border_buffers = 2`) asynchronous border bank tracking and bounded background staging helpers for multi-card pipeline overlap
- `collective_arena.rs`: The shared memory of an exchange between several cards at once, and the tags of its steps
- `collective_host.rs`: Exchanges between several cards through host memory (`super::collective_arena`)
- `mod.rs`: Inter-card span transport interface and implementations
- `shm_ring.rs`: The ring in shared memory that carries spans from one card's process to the next

### `gaudium/src/engine/multi_card/transport/roce/`

- `live.rs`: Live opt-in Gaudi 2 scale-up RoCEv2 (`ExchangeSession`) backend on `G2CFirm-SDK`
- `mock.rs`: Deterministic in-process HLS2 scale-up RoCEv2 fabric simulator for host unit and 4-stage differential parity tests (encodes/decodes real …
- `mod.rs`: Opt-in clean-room Gaudi 2 scale-up RoCEv2 (`NicRawDb` / `NicWtd`) transport
- `qual.rs`: Standalone single-process live Gaudi 2 scale-up RoCEv2 border qualification CLI (`--roce-border-qual`)
- `topology.rs`: Gaudi 2 HLS2 8-module scale-up RoCEv2 topology, Stage-5 firmware authentication, pre-open admission policy, and 3-port striped `g2cf_proto::network::wqe` …

### `gaudium/src/engine/multi_card/transport/shm_ring/`

- `async_ops.rs`: Asynchronous double-buffered (`border_buffers = 2`) staging pumps for `super::HostMemoryTransport`

### `gaudium/src/engine/multi_card/worker/`

- `cluster.rs`: The coordinator of a model on several cards: it owns their workers and sends each its commands
- `launch.rs`: Starts the card workers, connects them and pumps commands and answers
- `mod.rs`: Multi-card worker cluster coordinator and per-card worker loop (all Direct families)
- `prefix_bytes.rs`: The bytes of one frame of a kept prompt on their way to a card worker
- `serve.rs`: The loop of one card worker, and what a family must provide for its stage (`CardStageBackend`)
- `wire_cmd.rs`: The commands and answers between the coordinator and a card worker, as bytes
- `wire_io.rs`: The plain fields those commands are written and read with

### `gaudium/src/engine/multi_card/worker/serve/`

- `async_borders.rs`: Asynchronous double-buffered (`border_buffers = 2`) border overlap state machine for `super::serve_card_worker`

## One model family

### `gaudium/src/engine/`

- `gemma4.rs`: The Gemma 4 text decoders (E2B, E4B, 12B, 31B): what their configuration means for a load (`G4Dims`), their packers' names, drafters (`spec`), image input …
- `gemma4_audio.rs`: Audio input of the Gemma 4 engine: the geometry of the E sizes' audio encoder, the raw form of the 12B, a request's admission against the plan, and the runs of …
- `gemma4_audio_run.rs`: The weights of the Gemma 4 audio encoder in the form the card reads them
- `gemma4_dflash.rs`: A published block drafter behind a Gemma 4 target: its configuration
- `gemma4_fp8.rs`: FP8 device weights for the Gemma 4 engine, quantised from the BF16 checkpoint at load
- `gemma4_insight.rs`: The Gemma 4 engine's side of the shared step taps (`engine/insight/`): the description of its step tensors
- `gemma4_packer.rs`: Gemma 4 weight packer and RoPE table generator
- `gemma4_spec.rs`: The drafters of a Gemma 4 load: the size's own drafter checkpoint, or a published block drafter (`dflash`)
- `gemma4_vision.rs`: Image input of the Gemma 4 engine: the checkpoint's image path and its host preprocessing
- `gemma4_vision_run.rs`: The image path of a Gemma 4 load: what it is planned for, and its weights as the checkpoint has them
- `inkling2.rs`: The Inkling 2 decoders (`inkling2`, `inkling2_loop`): the model's shapes, the graphs of its steps and prompt tiles, its weight packers and its drafter
- `inkling2_fp8.rs`: The scales of the FP8 key and value cache of Inkling 2 (`engine::inkling2`)
- `inkling2_gguf.rs`: Inkling 2 from a GGUF file: the model's geometry from the file's metadata and its tensors presented to the weight packer under the publisher's names, shapes …
- `inkling2_insight.rs`: The Inkling 2 side of the shared step taps (`engine/insight/`): the description of its step tensors
- `inkling2_mtp.rs`: The Inkling 2 block drafter (the checkpoint's `mtp.safetensors`): its shapes, its graphs and its weights
- `inkling2_mtp_gguf.rs`: The block drafter of an Inkling 2 model given as a GGUF file: the drafter's own GGUF file beside the model, its contract from that file's metadata, and its …
- `inkling2_packer.rs`: Inkling 2 weight packer: the exact HBM byte image of every device tensor the graphs of `engine::inkling2` declare, from the publisher's checkpoint
- `inkling2_vision.rs`: Image input of Inkling 2: the checkpoint's vision tower as a description, its host preprocessing and its weights from either kind of file
- `inkling2_vision_gguf.rs`: The vision tower of an Inkling 2 model given as a GGUF file: the projector file beside the model (`mmproj*.gguf`), its geometry from the file's `clip.vision.*` …
- `muse_glimmer.rs`: Muse Glimmer 1.5 (30B dense hybrid-SWA/NoPE multimodal transformer) Direct-SCAL planning, checkpoint inventory, and step-tap metadata
- `qwen3.rs`: The Qwen3, Qwen3.5 and Qwen3.8 family: the step graphs its Direct engine (`qwen3/direct`) lowers, their tensors and shapes, and the packing of its checkpoints
- `qwen3_insight.rs`: The step tensors of a Qwen3-family model as the shared step taps (`engine/insight/`) describe them: a layer's output rows (`L<l>_out`, BF16 `[hidden, rows]`) …
- `qwen3_traffic.rs`: The precisions a described Qwen3 / Qwen3.5 / Qwen3.8 model runs with, read off its step graph (no compile, no device)
- `qwen4_ple.rs`: Host-side n-gram tables of the Qwen4 per-layer embedding (PLE), read row by row from the checkpoint files
- `qwen4_ple_ram.rs`: Chunked background host-RAM table, 128-bit integrity checksums, checkpoint sharing, persistent parallel disk I/O pool, and lookup telemetry for Qwen4 PLE tables

### `gaudium/src/engine/gemma4/direct/`

- `audio.rs`: The audio encoder of Gemma 4 E2B and E4B on the card: from a clip's log-mel frames to its soft tokens, in three kinds of program
- `batch.rs`: Several lanes of a Gemma 4 load, behind the shared lane driver (`crate::engine::direct_lanes`)
- `block.rs`: Drafting on Gemma 4 Direct with a published block drafter (DFlash, DFlash2)
- `calibrate.rs`: `--fp8-calibrate --g4-direct`: the activation scales of an FP8 load, measured over prompts read with the BF16 matrices (`crate::engine::direct_calibrate`)
- `check.rs`: `--g4-direct-check`: the smallest card check of a Gemma 4 Direct load
- `codes.rs`: The FP8 matrices of a Gemma 4 Direct load: one power-of-two scale per matrix (`fp8_onescale`), quantised from the rows the packer puts in lane order
- `draft.rs`: Drafting on Gemma 4 Direct with the size's own `-assistant` checkpoint
- `engine.rs`: What a Gemma 4 Direct load runs, decided from the checkpoint, the settings and the card before the card is asked for
- `image.rs`: Image and audio input of Gemma 4 Direct: the embedders that turn an image or a clip into soft tokens, and where the prompt's tiles are cut so that they hold …
- `kernels.rs`: The TPC kernels of Gemma 4 on Direct-SCAL: the family's attention, norm and readout kernels and the shared Direct gather, scale and add kernels
- `media.rs`: The images and audio clips of the requests of a Gemma 4 load's lanes (`super::batch`)
- `mod.rs`: Gemma 4 on Direct-SCAL: the family's decode and prompt passes as prepared Direct programs, with no Synapse graph
- `plan.rs`: Geometry and HBM layout of a Gemma 4 Direct load, derived from the checkpoint's description (`G4Dims`) and the requested context
- `program.rs`: The operations of Gemma 4 passes, as Direct programs
- `reuse.rs`: Prompt reuse of Gemma 4 Direct on the code every Direct family shares: this file describes the family's state (`engine/direct_state.rs`)
- `runtime.rs`: A Gemma 4 load on Direct-SCAL: the session, the weights in their padded layout, the prepared programs, and the passes a request runs (prompt tiles, decode …
- `taps.rs`: What Gemma 4 Direct tells the shared taps (`engine/insight/direct`): the family's description at this layout's strides, and where a step's rows are
- `worker.rs`: Gemma 4 Direct behind the shared Direct worker link (`direct_batch_worker`)

### `gaudium/src/engine/gemma4/direct/runtime/`

- `rapid.rs`: Rebind the plain single-lane programs on a drained, resident Gemma load

### `gaudium/src/engine/inkling2/direct/`

- `banks.rs`: The expert matrices as the routed pass reads them, made on the card at load: a layer's packed codes and scales go to the prompt scratch, two launches expand …
- `bind.rs`: Device addresses for a lowered graph: the persistent buffers by name, the graph's own intermediates packed into one scratch area by lifetime, and from those …
- `cli.rs`: `--ik2-direct-batch`: standalone Direct Inkling 2 generation from JSONL requests
- `draft.rs`: The checkpoint's block drafter (`mtp.safetensors`) on Direct: its graphs, as `mtp` builds them, and where their tensors live
- `fuse.rs`: Kernel launches of a decode step or a prompt tile that one launch can do
- `image.rs`: Images of Inkling 2 Direct: the checkpoint's vision tower on the shared on-card encoder (`crate::engine::direct_vit`), and the images of the lanes' requests
- `kernels.rs`: The TPC kernels of the Inkling 2 graphs, launched directly: pinned texts, and for every graph node the corresponding launch
- `lanes.rs`: Several lanes of an Inkling 2 load, behind the shared lane driver (`crate::engine::direct_lanes`)
- `lower.rs`: An Inkling 2 graph lowered to Direct operations
- `mod.rs`: Direct-SCAL engine for the Inkling 2 decoders (#425)
- `pace.rs`: What the steps of a load take, and how many drafts a step checks by that
- `plan.rs`: The device memory of a Direct Inkling 2 load, from the graphs it runs, before any allocation
- `program.rs`: The Direct programs of a bound graph: its operations cut, in order, into programs the DAG constructor takes, and the nodes of each with their waits
- `prompt.rs`: Prompt tiles on Direct: the family's tile graphs (embedding, one graph per application kind, final mix, one-row head), each bound per use
- `reuse.rs`: Prompt reuse of Inkling 2 Direct on the code every Direct family shares: this file describes the family's state (`engine/direct_state.rs`)
- `runtime.rs`: The device side of a Direct Inkling 2 load: one SCAL session that routes experts and owns the card, every buffer of the plan in one arena, the decode step's …
- `taps.rs`: What Inkling 2 Direct tells the shared taps (`engine/insight/direct`): the family's description at the chunk of this load's caches, and where a step's rows are
- `worker.rs`: The served Direct Inkling 2 owner: a worker process that holds the card and serves one lane through the shared Direct batch link (`direct_batch_worker`)

### `gaudium/src/engine/inkling2/direct/runtime/`

- `rapid.rs`: Drop the two lazy program caches while keeping the native load and its staged kernels

### `gaudium/src/engine/muse_glimmer/`

- `vision.rs`: Host-CPU Muse Glimmer vision tower (ViT-G/14, 50 layers) and perception adapter

### `gaudium/src/engine/muse_glimmer/direct/`

- `abi.rs`: Static ABI signatures and SHA-384 authentication for Muse Glimmer Direct-SCAL TPC kernels
- `batch.rs`: Generalized continuous-batching Direct-SCAL engine for Muse Glimmer 1.5 30B (BF16 or FP8 dense weights)
- `catalog.rs`: SHA-384-pinned TPC-C kernel catalog for Muse Glimmer 1.5 30B Direct-SCAL
- `engine.rs`: `GenEngine` implementation for Muse Glimmer 1.5 30B Direct-SCAL (BF16 or FP8 dense weights, 1 lane, up to 1,048,576 ctx, greedy or sampled)
- `fusion.rs`: DFusion on the 16-row Direct block verifier of Muse Glimmer 1.5
- `joint.rs`: One step that verifies the drafts of several lanes, and one pass that drafts for them: where their rows lie, the kernels over all of them, and the programs
- `layout.rs`: Deterministic HBM layout for Muse Glimmer 1.5 30B Direct-SCAL (BF16 or FP8 dense weights, 1 lane, up to 1,048,576 context)
- `mod.rs`: Direct-SCAL engine for Meta Muse Glimmer 1.5 30B (BF16, 1 lane, up to 1,048,576 context, greedy or sampled)
- `product.rs`: Strict MME GEMM planner for Muse Glimmer 1.5 30B (BF16 weights in [N, K] checkpoint layout)
- `prompt.rs`: The prompt pass of a one-lane request: 512-row tiles, two at a time where no image row is in the way, from the position an earlier prompt's kept state allows
- `rapid.rs`: One text-only Muse Glimmer Direct owner for a resident Rapid session
- `rotate.rs`: Prompts read together by several cards (`crate::engine::multi_card::relay`): a block is a pair of 512-row tiles, and leaves the rings of the sliding window and …
- `runtime.rs`: Direct-SCAL session lifecycle, weight upload, DAG compilation, and single-token / block execution for Muse Glimmer 1.5 30B (up to 1,048,576 context via …
- `sample.rs`: Target draws shared by plain decode and the block verifier
- `spec.rs`: DFlash2 speculative decoding for Muse Glimmer 1.5 30B Direct-SCAL
- `taps.rs`: What Muse Glimmer Direct tells the shared taps (`engine/insight/direct`): its description, which planes its layout keeps for them and where a step's rows are
- `verify.rs`: Step 3 (per-kernel & per-GEMM) and Step 4 (Layer 0, Layer 3, and all 52 layers) Direct-SCAL hardware verification against Step 2 Hugging Face CPU references
- `worker.rs`: Worker subprocess for routed Muse Glimmer Direct serving (one lane up to 1M or text batches up to 8K)

### `gaudium/src/engine/qwen3/`

- `direct.rs`: Synchronous Direct target and speculative programs for the dense engine
- `prefill.rs`: The groups an attention core over a long K/V cache is split into: `QK_g -> softmax_g -> PV_g`, so the MME multiplies one group of chunks while the TPCs sweep …

### `gaudium/src/engine/qwen3/direct/`

- `abi.rs`: The contract of every kernel launch of the family
- `batch.rs`: Several lanes of a Qwen3 model (BF16 or FP8 weights, BF16 or FP8 K/V), whose sizes come from the checkpoint (`Dims`), dense or with routed experts (`experts`) …
- `batch_worker.rs`: Worker subprocess of several lanes of the Qwen3 family on Direct-SCAL (`--parallel 2..=64`)
- `catalog.rs`: The pinned shapes consumed by one Qwen3.8 dense lane
- `clear.rs`: Clear the private state and workspace with stock compute eDMA
- `commands.rs`: Resident program sets for a single Direct lane
- `confidence.rs`: Shorten verification when the current proposal chain is unlikely to reach its eighth edge
- `drafter.rs`: The block drafters a Direct load runs beside its target
- `engine.rs`: The one-lane engine of the Qwen3 family on its card: load, requests, drafting and teardown
- `geometry.rs`: The sizes one checkpoint of the family gives the engine, read from the graphs its description built: the layout, the prompt schedule, prompt reuse and the …
- `halves.rs`: Where the state of the recurrent layers lies between two prompt tiles
- `layout.rs`: Shared weights, recurrent state in step parity, per-width dense views and private post-product scale tables
- `nic.rs`: The radar, mind reader and observatory of a Qwen3 load, through the firmware on the NIC cores
- `product.rs`: Dense projections and QK/PV products
- `readout.rs`: Read exactly the committed prefix of a target step
- `reuse.rs`: Prompt reuse of Qwen3.8 Direct on the shared Direct prefix code (`engine/direct_prefix.rs`): the table of kept positions and prefix parking are the other …
- `rotate.rs`: Prompts read together by several cards (`crate::engine::multi_card::relay`)
- `runtime.rs`: The card side of a Qwen3 load: its session, its programs, prompt tiles and steps
- `sampler.rs`: Synchronous target readout
- `sides.rs`: Both sides of the convolution rows of the recurrent layers
- `step.rs`: Lower the actual target/verify graph
- `stream.rs`: The bytes of a Qwen3 load on their way to the card: weights, scales and tables

### `gaudium/src/engine/qwen3/direct/batch/`

- `drafts.rs`: The drafter of several lanes: the load's own block drafter, run for one lane after another behind a step that verified the drafts of all of them
- `experts.rs`: The routed experts of the lanes' steps: their weights and rows, and how a pass of them (`direct_experts`) goes into a program of a layer

### `gaudium/src/engine/qwen3/direct/catalog/`

- `made.rs`: Contracts for the sizes of a checkpoint that `catalog.rs` lists nothing for: the listed text of a kernel, or its build for the model's heads, with the …
- `paged.rs`: Pinned long-context views

### `gaudium/src/engine/qwen3/direct/runtime/`

- `embed.rs`: Texts to vectors, on the prompt programs alone
- `rapid.rs`: Replay the owner’s own serial, paired, paged and whole programs

### `gaudium/src/engine/qwen3/direct/step/`

- `bill.rs`: The command memory of a load, counted from its own programs: lowered as the load lowers them, without a kernel object or a card, at the SDK's bound of each call
- `experts.rs`: The routed experts of a step: their calls, and the route words of its programs
- `host.rs`: Binds the calls of a program without a card, against the buffers a session would own: every launch passes its kernel's contract, and the SDK infers the edges …
- `identity.rs`: The programs of the 27B checkpoint, call by call, against a fingerprint of each in `identity.txt`: a change made for another checkpoint of the family leaves …
- `list.rs`: Duration estimates of one wide prompt section's calls for the shared list schedule (`engine::direct_list`), which reissues them in a faster order
- `order.rs`: Start the narrow BA projection first
- `pages.rs`: Attention over a long context with bounded command storage
- `sites.rs`: Where a prompt program leaves the inputs of every layer's products (FP8 calibration)
- `stagger.rs`: Process two consecutive prompt tiles, keeping the first two layers ahead
- `tables.rs`: The run tables of the programs that route experts
- `tall.rs`: Two consecutive 512-row prompt tiles, the second one layer behind the first
- `whole.rs`: Steps of a long context in few programs: everything of the target up to the last norm of a one-row step, or up to the accepted rows of a verify step, and then …
- `windows.rs`: The instruction windows of a load, by the launches of its programs (`direct_windows`)
- `z_split.rs`: Separate BF16 QKV and Z projections

### `gaudium/src/engine/qwen3/direct/step/pages/`

- `half.rs`: BF16 scores in SRAM and interleaved probabilities for the long prompt over FP8 values

### `gaudium/src/engine/qwen4/`

- `graphs.rs`: Graph builders of the Qwen4-MoE steps that Direct lowers on Intel Gaudi 2
- `insight.rs`: The description of the Qwen4-MoE step tensors the shared step taps read (`engine/insight/`)
- `mod.rs`: The Qwen4-MoE architecture on Intel Gaudi 2 (`model_type: qwen4_moe`)
- `mtp.rs`: Native Multi-Token Prediction (MTP) drafter for Qwen4-MoE (`--spec mtp`)
- `packer.rs`: Qwen4 MoE weight packer: the hyper-connection, per-layer-embedding (PLE) and QSA indexer tensors of a Qwen4 checkpoint in their device layouts, on top of the …
- `ple_storage.rs`: The host memory that a Direct Qwen4 load leaves for its lookup table and its kept prompts
- `readout.rs`: Byte model of the Qwen4-MoE step for the live record's `profile` block
- `ref_twin.rs`: CPU reference twin of the Qwen4 MoE text decoder: a plain, deterministic forward pass read straight from the checkpoint, for unit tests and for numerical …

### `gaudium/src/engine/qwen4/direct/`

- `abi.rs`: Dense, statically pinned TPC programs for the one-token path
- `batch_worker.rs`: Worker subprocess for routed multi-lane Qwen 4 35B-A3B Direct-SCAL serving (`--parallel 2..=64`)
- `combine.rs`: The sum of the routed experts of a one-row step
- `dag.rs`: One resident expert graph, including the shared-branch reduction
- `decode.rs`: The one-lane Qwen4 engine: its load, its requests and how it ends
- `device.rs`: The card session of the replay tools for captured experts
- `draft.rs`: DFlash2 weight layout, handoff tensors and kernel plans for a single lane
- `experts.rs`: Replay the actual gate/up → SwiGLU → down data path
- `fp8.rs`: The two FP8 programs of a Qwen4 Direct step that come from the shared Direct FP8 pieces: the native activation cast and the per-channel scale after an FP8 …
- `group.rs`: The lookup tables of a load on several cards: one copy in the server's memory, read by all of them
- `hc.rs`: Resident hyper-connection replay
- `host.rs`: Host-memory accounting for Direct Qwen4 loads before the card is opened
- `hot.rs`: Replay the projection subset of a BF16 step at its actual SRAM addresses
- `mod.rs`: Standalone Qwen4-35B-A3B BF16 decode and validation on Direct-SCAL
- `multi.rs`: Single-lane BF16 Qwen4 replay
- `nic_profile.rs`: The `--q4-nic-profile` command: stage, check or probe a private firmware profile (`engine::shared::nic_profile` holds the checks every family opens a session …
- `options.rs`: Opt-in execution choices for the standalone BF16 decoder
- `planner.rs`: Host-only planning for one whole Qwen4 decode step
- `point.rs`: BF16 Qwen4-35B-A3B single-token point operations
- `prefix.rs`: Local, explicit decode comparison across two exclusive card owners
- `replay.rs`: Qwen4-35B-A3B, 1, 2, 4, 8, 32 or 64 BF16 rows in the replay form, over 1 through 256 KV chunks of 4096 tokens
- `resident.rs`: Lower a complete one-token checkpoint graph into immutable resident programs
- `sequence.rs`: Qwen4-35B-A3B, one BF16 decode row per lane
- `shortlist.rs`: Exact BF16 top-64 readout for Qwen4 Direct K=0 and DFlash2
- `v5.rs`: Separate V5 owner for one captured Qwen4 routed expert group
- `values.rs`: FP8 values beside BF16 keys (`--kv-cache bf16-fp8`): half the bytes of the V caches
- `weights.rs`: Load the immutable part of a BF16 one-step plan
- `wide_prompt.rs`: Committed prompt-only kernel contracts for opt-in wide Direct-SCAL Qwen4 prefill (the widths of `WIDE_ROWS`)

### `gaudium/src/engine/qwen4/direct/decode/`

- `cache.rs`: Prompt reuse of the one-row decode loop
- `profile.rs`: Records a device trace of the steps that `--profile-steps` names
- `speculative.rs`: The block verifier of the BF16 Reports token schedule: with DFlash2, with a host seed, or on its own at K=0
- `step.rs`: One row through the model, for prompts and replies of the one-row schedule
- `taps.rs`: Where the radar and mind reader find the rows of a one-row step

### `gaudium/src/engine/qwen4/direct/decode/step/`

- `rapid.rs`: Load the same one-lane K=0 verifier that serves greedy text

### `gaudium/src/engine/qwen4/direct/device/`

- `chain.rs`: One checked device dependency chain per routed slot
- `hot.rs`: Runs captured products one after another, for the replay tools

### `gaudium/src/engine/qwen4/direct/draft/`

- `custom.rs`: Pinned Direct contracts of the drafter's own TPC programs (`gaudium_df_*`, `gaudium_ds_*`) for Qwen4-35B-A3B-Dflash2: one lane, a block of 8 rows (7 drafts) …
- `lower.rs`: Device addresses for a `DraftPlan` and its checked MME products
- `ops.rs`: Pinned Direct TPC programs for the plain operations of the DFlash2 drafter
- `pack.rs`: Upload bytes of the drafter's own weights
- `store.rs`: Host bytes of the drafter's slab, read from its checkpoint

### `gaudium/src/engine/qwen4/direct/hc/`

- `rows.rs`: Hyper-connection programs across two or four token rows

### `gaudium/src/engine/qwen4/direct/multi/`

- `audit.rs`: Every byte a target step reads and writes, taken from its call lists, against the waits between the calls
- `batch.rs`: Standalone Qwen4 JSONL
- `block.rs`: Several full prompt tiles in one pass, whose routed experts read the rows of all of them at once
- `cleanup.rs`: Preserve the first error and still attempt every remaining release
- `drafter.rs`: The DFlash2 drafter beside the block verifier: its memory and its programs
- `groups.rs`: The attention of the narrow steps in groups of eight positions
- `idle.rs`: The rows of a step of several slots that no lane has: the calls for all rows read them, and nothing of their slot writes them (`RowsPlan::idle`)
- `in_place.rs`: Prompt attention on the K/V cache where it lies
- `live.rs`: The served Qwen4 load on its card: the session, its programs, the lanes and the requests
- `offline.rs`: The command pages of programs, counted on the host: the SDK builds them against an address map made up for it, and nothing reaches a card
- `pairs.rs`: Two narrow products of one input run together, one on each pair of matrix engines
- `router_card.rs`: On the card: the router's scores and the experts picked from them, in every width a step, a lane or a prompt tile has
- `sum.rs`: A product in two halves of its inputs: the halves as matrices of their own (`direct_columns_halves_gaudi2.c`), and the sum of the two FP32 products, rounded to …
- `window.rs`: The instruction windows of a step, by its launches (`direct_windows`)

### `gaudium/src/engine/qwen4/direct/multi/batch/`

- `spec.rs`: The command for pairs of requests with drafts, from a JSONL file

### `gaudium/src/engine/qwen4/direct/multi/batch/spec/`

- `cli.rs`: Validate the fixed greedy mode and all requests before acquiring the card

### `gaudium/src/engine/qwen4/direct/multi/live/`

- `block.rs`: Prompt blocks on the card (`super::super::block`): several full wide tiles in one pass, with one expert pass a layer over the rows of all of them
- `calibrate.rs`: A calibration load (`--fp8-calibrate --q4-direct`): a prompt runs on the ordinary BF16 prompt tiles, and what the matrices of an FP8 load would multiply is …
- `confidence.rs`: Use the drafter's own seven transitions to choose how many rows to verify
- `image.rs`: Images of the replay owner, encoded on the card or the host
- `kept.rs`: Prompt reuse of the Qwen4 Direct block verifiers (DFlash2 and the DFusion seed) on the shared Direct prefix code (`engine/direct_prefix.rs`): its table of kept …
- `lanes.rs`: Several lanes of the block verifier's target at K=0
- `old_rows.rs`: What earlier requests may have left in the K/V rows a prompt has not written
- `order.rs`: What a load adds behind the programs it cannot do without, and in which order: what comes last is the first to go where the command pages end, with one line …
- `placed.rs`: What a step reads for the rows of a picture, and where the rotary rows of its slots lie
- `rapid.rs`: Replay the loaded verifier through serving's prompt planner and single-row step
- `request.rs`: One request on the served load, from its prompt to its last token
- `reset.rs`: Clear only mutable Direct state
- `rotate.rs`: Prompt blocks in rotation over several cards (`crate::engine::multi_card::relay`): what a block of this family leaves for the next one is what `settle` copies …
- `settle.rs`: Prompt tiles in one state parity
- `speculate.rs`: Drafting on the served load: the drafter's programs and what each lane's drafter has still to read
- `taps.rs`: Where the radar, mind reader and observatory find the rows of a verified step

### `gaudium/src/engine/qwen4/direct/multi/live/lanes/`

- `readouts.rs`: Where the readers of the lanes find what they read (`engine/insight/direct/lanes`)

### `gaudium/src/engine/qwen4/direct/multi/live/request/`

- `lookup.rs`: Bounded, adaptive host-side suffix lookup for single-lane Direct DFlash2

### `gaudium/src/engine/qwen4/direct/planner/`

- `attention.rs`: The sparse attention of a step: its products and their memory
- `rows.rs`: Host-only layout of one replay-form target step of 1, 2, 4, 8, 32 or 64 packed rows
- `storage.rs`: K=0 model storage, independent of the command rings and firmware tables

### `gaudium/src/engine/qwen4/direct/point/`

- `rows.rs`: BF16 Qwen4-35B-A3B point operations for two or four token rows in one program

### `gaudium/src/engine/qwen4/direct/resident/`

- `token.rs`: Schedule the single-row token graph

### `gaudium/src/engine/qwen4/direct/v5/`

- `head.rs`: A separate V5 readout session

### `gaudium/src/engine/qwen4/direct/weights/`

- `packed.rs`: Load one full-K, Kn matrix per checkpoint projection

### `gaudium/src/engine/qwen_image/`

- `cli.rs`: The image command: one prompt from the command line to a PNG file
- `config.rs`: Reads and checks the configuration files of an image pipeline, and its time schedule
- `direct.rs`: The card session of an image load, and its matrix products
- `direct_flow.rs`: F32 flow operations between the BF16 or row-scaled FP8 projections
- `dit.rs`: Qwen3-VL hidden rows followed by the single-stream flow transformer
- `mod.rs`: Qwen-Image 2.1 and Turbo
- `rapid.rs`: Offline image Rapid screen
- `vae.rs`: Still-image RGBA codec
- `weights.rs`: The weights of the image pipeline: their description, packing and place

### `gaudium/src/engine/qwen_image/direct/`

- `lanes.rs`: One resident owner batches timesteps

### `gaudium/src/engine/qwen_image/direct/lanes/`

- `host.rs`: Scripted device boundary for the HTTP tests

### `gaudium/src/engine/qwen_image/direct_flow/`

- `matrix.rs`: The attention of the flow transformer by the matrix engines
- `paired.rs`: Two targets share row-independent projections, including unequal tails
- `replay.rs`: Handles live for one render

## NemoChonk (Nano, Flash)

### `gaudium/src/engine/nemochonk/`

- `block.rs`: Shared block-kind interface for NemoChonk Direct execution
- `mod.rs`: Direct-SCAL engine for the NemoChonk (Mistral 5) hybrid architecture
- `state.rs`: Unified mutable sequence state, HBM layout, memory accounting, and prefix save/restore for NemoChonk (Mistral 5) across Gated DeltaProduct (`M`) and Sparse MQA …
- `vision.rs`: Pixtral-style vision tower and projector for NemoChonk (Nano and Flash) on Direct

### `gaudium/src/engine/nemochonk/cards/`

- `dag_sched.rs`: Stage-local Direct V2 issue policies
- `decode_cache.rs`: Reusable prepared-program cache and multi-block DAG joining for Direct-SCAL decode/verify
- `fp8_ffn_fused.rs`: Clean-room zero-SFU single-pass Large-VLM fused FP8 FFN activation kernel (`nc_fp8_descale_relu2_fp8_gaudi2.o`) and FP8 Dense FFN emission helper
- `fp8_linear.rs`: Clean-room shared Gaudi 2 FP8-143 linear projection helpers (`quant -> FP8 MME GEMM -> descale`)
- `live_bench.rs`: Re-export of the shared model-agnostic multi-card live transport bench (`engine::multi_card::live_bench`) preserving NemoChonk's CLI flags
- `lossless.rs`: Lossless compressed BF16 weights (LBF16) on a card stage: which matrices, and how they unpack
- `mod.rs`: Multi-card infrastructure for NemoChonk on Direct-SCAL
- `pci.rs`: Re-export of the shared model-agnostic PCI card discovery module (`engine::multi_card::pci`)
- `placement.rs`: NemoChonk adapter onto the shared model-agnostic multi-card placement and description layer (`crate::engine::multi_card::{describe, placement}`)
- `residual_write.rs`: One write to the residual streams, for every step of a stage: with one update or two, in BF16 or as the raw product of FP8 weights with its scales, alone or in …
- `stage_vision.rs`: Stage-local on-card Pixtral vision encoder wrapper for NemoChonk Direct workers
- `transport.rs`: Re-export of the shared model-agnostic inter-card transport module (`engine::multi_card::transport`)
- `window_fit.rs`: Finds room for the command pages of a new program, and says what must go first
- `worker.rs`: Re-export of the shared model-agnostic multi-card worker protocol (`engine::multi_card::worker`) with NemoChonk's CLI worker flag
- `wres_fused.rs`: Fused wide-residual write + next read(s) + RMSNorm(s) kernels (R1 Finding #11)

### `gaudium/src/engine/nemochonk/cards/dag_sched/`

- `ready.rs`: Deterministic ready-set scheduling of bound compute operations

### `gaudium/src/engine/nemochonk/cards/dag_sched/ready/`

- `v2.rs`: Bounded critical-path improvements to a wired order

### `gaudium/src/engine/nemochonk/cards/decode_cache/`

- `ctrl.rs`: What names a cached stage program
- `indexer.rs`: The attention steps of a stage as nodes, and the scratch memory of a block
- `joined_plan.rs`: The first joined plan of a stage, one row chunk with one control slab
- `mixer_input.rs`: The normed input of a mixer in the formats its products read, for every step of a stage
- `mtp.rs`: What names a cached drafter program, its control words, and the kernels that only it uses
- `mtp_batch.rs`: Batched Stage-3 MTP drafting (`M = 2..=4` concurrent lanes in ONE `DraftChain(depth)` DAG)
- `mtp_compile.rs`: Plans and prepares the programs of the drafter
- `mtp_prime.rs`: Priming of the drafter's caches over many rows: control words, work memory and the one DAG
- `mtp_step.rs`: The nodes of one step of the drafter
- `residency.rs`: Offline time-order command pages, checked by serving_command_pages_at_sixteen_slots
- `scan_len.rs`: How many keys the attention index of a decode step scans
- `stage_compile.rs`: The stand-in launches of a plan that is only looked at
- `stage_plan.rs`: The parts of a planned stage program, and the launcher its kernels go through
- `wide_moe.rs`: Opens and prepares the expert programs of a stage

### `gaudium/src/engine/nemochonk/cards/decode_stage_join/`

- `burst.rs`: Score ready operations on the two Direct queues
- `compile.rs`: Orders a planned writing program and compiles it on a live session
- `exact.rs`: The exact BF16 experts inside the writing program of a stage (`GAUDIUM_NEMO_BF16_JOIN`)
- `helpers.rs`: What the parts of a writing program cost in nodes and scratch, and small steps they share
- `layout.rs`: The control memory of a writing program, and how its scores are laid out and picked from
- `mod.rs`: Whole-stage unified WRITING program builder for NemoChonk Direct-SCAL (`T = 1..=64`)
- `plan.rs`: Plans the writing program of a whole stage
- `plan_head.rs`: The output head inside a writing program, and what the card picks from its scores
- `plan_mixer.rs`: The mixer of one block inside a writing program
- `priority.rs`: Issue orders for writing steps with compressed weights
- `residual.rs`: The residual steps between the blocks of a stage: the write of one part and the read of the next as one launch, for the steps of one lane and for the packed …

### `gaudium/src/engine/nemochonk/cards/decode_stage_join/packed/`

- `cache.rs`: Bounded LRU + command-page-budgeted cache for packed multi-lane trunk writing programs
- `compile.rs`: Live `DagSession` compilation for packed multi-lane trunk writing programs
- `layout.rs`: Keys, safety validation, and fixed HBM control slab for packed multi-lane writing steps
- `mixer.rs`: Packed multi-lane mixer lowering: shared stateless projections run ONCE across all `total_rows`, while stateful GDP recurrence and Sparse MQA indexer+attention …
- `mod.rs`: Packed multi-lane trunk decode writing step (`M in 2..=4`, `sum(row_count) <= 16`) for `B = 2..8` multi-user NemoChonk Flash-422B and Nano-95B
- `plan.rs`: Whole-stage packed multi-lane WRITING planner (`M in 2..=4`, `sum(row_count) <= 16`)

### `gaudium/src/engine/nemochonk/cards/direct_stage/`

- `ahead.rs`: Prepares the programs of a command that waits for the card before this one
- `backend.rs`: Opens a stage, runs its programs and copies, and serves the worker's requests (`CardStageBackend`)
- `decode.rs`: Decode steps: the cached decode programs and the block loop of a lane's rows
- `draft.rs`: Drafts of the built-in MTP layers (single-lane and batched `M = 2..=4`)
- `heads.rs`: The final norm and the output head, and the reading of what they return
- `insight.rs`: What a card stage reads for the radar, the mind reader and the observatory
- `live_worker.rs`: The card worker of a served model and the start of its cluster
- `mixers.rs`: The two mixers of a trunk block, step by step: the GDP recurrence and sparse attention
- `mod.rs`: Live Direct-SCAL per-card stage execution backend (`DirectStageBackend`) for NemoChonk
- `pipeline_check.rs`: The check of the multi-user pipeline and its drafters (`--nemochonk-pipeline-check`)
- `prefill.rs`: Prompt tiles: the cached prefill programs and the wide expert programs
- `prefill_chain.rs`: Reading-only program grouping
- `prefill_room.rs`: Which prompt and wide expert programs a stage prepares at the start, keeps, and builds from one another
- `reclaim.rs`: The order in which idle programs give up their command pages
- `ref_check.rs`: The check of 1 to N cards against the CPU reference (`--nemochonk-ref-check`) and its card worker
- `session.rs`: The card session a stage shares with its transport, the kernels staged on it and the scratch allocator
- `wire.rs`: Numbers, strings and arrays on the socket between the reference check and its workers

### `gaudium/src/engine/nemochonk/cards/direct_stage/backend/`

- `open.rs`: Opens the card of a stage and loads its weights and kernels
- `prefix.rs`: A lane's kept state on one card as one block of bytes, whole or as a difference
- `run.rs`: Runs programs and copies of a stage, and answers what it holds

### `gaudium/src/engine/nemochonk/cards/direct_stage/decode/`

- `cached.rs`: Prepares the programs of a decode step ahead of time and runs the prepared ones
- `lane_rows.rs`: Runs the rows of one lane, with prepared programs or step by step
- `packed.rs`: Opt-in packed multi-lane trunk writing step dispatch (`GAUDIUM_NEMO_PACKED_STEP=1`)
- `residency.rs`: Replay a short-context serving matrix using the host bind costs from serving_command_pages_at_sixteen_slots

### `gaudium/src/engine/nemochonk/cards/direct_stage/mixers/`

- `gdp.rs`: The GDP recurrence of a trunk block, step by step
- `sparse.rs`: The sparse attention of a trunk block and of the drafter, step by step

### `gaudium/src/engine/nemochonk/cards/direct_stage/ref_check/`

- `compare.rs`: Reads the reference and says how far a result is from it
- `forward.rs`: Sends one request to all stages and collects their replies
- `run.rs`: The check itself: starts a worker for each card, feeds the prompts and compares with the reference

### `gaudium/src/engine/nemochonk/cards/lossless/`

- `admission.rs`: Counts the command pages of a load with compressed weights, before a card opens
- `inline.rs`: Expand packed products in topological order, alongside the stage's ordinary operations
- `policy.rs`: Optional decode cost policy for otherwise eligible v7 trunk matrices
- `prepare.rs`: Compresses the matrices of a load on the host's threads
- `products.rs`: The products of prompt tiles and of the output head with compressed weights
- `programs.rs`: Lower only registered full-K products, preserving the order of SRAM phases
- `trunk.rs`: The list of the compressed matrices of a stage, and where each lies

### `gaudium/src/engine/nemochonk/cards/lossless/admission/`

- `lanes.rs`: Host contracts for the exact stage worker, including the last lane of a shifted cut
- `tail.rs`: Compare the control stream and actual score kernels of the two prompt partitions

### `gaudium/src/engine/nemochonk/cards/lossless/programs/`

- `waves.rs`: Consecutive attention waves share the ping-pong buffers

### `gaudium/src/engine/nemochonk/cards/prefill_cache/`

- `compile.rs`: Compiles the planned prompt programs, or builds them from ones the stage already holds
- `layout.rs`: What names a prompt program, and the control memory and parts of one
- `mask.rs`: The mask and row counts that let one prompt program serve tiles of any length
- `mod.rs`: Cached and fused wide-prefill stage programs (D1 + R1 Finding #11) for NemoChonk Direct-SCAL
- `options.rs`: What a prompt program may do differently
- `order.rs`: Which programs of a prompt tile are planned together (`super::PrefillOptions` orders the steps)
- `page_budget.rs`: The command pages the prompt programs of a stage take, estimated before a card opens
- `plan.rs`: Plans the programs of one prompt tile through a stage
- `plan_dense.rs`: A dense layer of a prompt tile
- `plan_dsa.rs`: The sparse attention of a prompt tile: its index scan and its attention
- `plan_gdp.rs`: The GDP recurrence of a prompt tile, wave after wave
- `record.rs`: Kernel launches a planner names before their kernels are on the card, and what two programs must have in common to be one
- `split.rs`: Mixers of a tile wider than 1,024 rows whose programs run once for each piece of it (`MixerSplit`)
- `tile_options.rs`: How a stage reads prompt tiles beyond their width: what runs in pieces of 1,024 rows, what the command pages are kept for, and which programs the users share

### `gaudium/src/engine/nemochonk/cards/stage_loader/`

- `compact.rs`: Exact packed V2 charges for the existing contiguous-stage planner
- `formats.rs`: The formats of one NemoChonk load and the rule its stages are cut by, settled once before a card is opened
- `live.rs`: Loads the weights of one card stage from the checkpoint to their places in the arena, and the check of that load (`--nemochonk-load-check`) with its card worker
- `mod.rs`: Per-card HBM weight/state arena layout and parallel streaming loader for NemoChonk
- `plan.rs`: Where every weight and buffer of a card stage lies: sizes, offsets and the arena plan
- `reads.rs`: What the programs of a stage read of its resident weights: the bytes a writing step and one draft pass over, by part, in the formats the arena was planned in
- `speed.rs`: Per-stage estimates for writing steps, draft passes and prompt projections

### `gaudium/src/engine/nemochonk/cards/stage_loader/live/`

- `check.rs`: The check of the load on several cards (`--nemochonk-load-check`): the parent's side
- `enqueue.rs`: The same weights built on host threads and queued for the card
- `stage.rs`: The load of a whole stage: every block's weights to their places, and the samples read back from the card
- `upload.rs`: The uploads of one kind of weights each: padded matrices and vectors, the mixers, the draft head, and what an upload reports

### `gaudium/src/engine/nemochonk/experts/`

- `activation.rs`: The activations of a dense or expert block kept in SRAM, where they fit
- `card_check.rs`: Real-card hardware verification and timing for MXFP4 & NemoChonk TPC kernels
- `dense.rs`: Dense clamped squared-ReLU FFN blocks (`-`, in BF16 or Gaudi 2 FP8-143), S-stream wide-residual primitives (init, read+norm, write), token embedding …
- `direct_kernels.rs`: Pinned Direct-SCAL TPC kernel catalog for MXFP4 experts, NemoChonk routing, clamped squared-ReLU activation, S-stream wide residuals (BF16 & FP8), and reused …
- `mod.rs`: NemoChonk (Mistral 5) MXFP4 routed experts, routing, dense FFN (BF16 & FP8), single-stream MTP MoE, S-stream wide residuals, final readout/norm, and FP32 LM …
- `storage.rs`: Optional resident FP8 expert matrices on top of the ordinary checkpoint placement
- `wide.rs`: Unified MXFP4 MoE execution for ALL widths `T = 1..=1,024` using ONE arithmetic path …

### `gaudium/src/engine/nemochonk/experts/blocks_check/`

- `bit_identity.rs`: Step A Nano Option A and bit-identity qualification across wide MoE schedules
- `block3.rs`: Block 3 real-card verification and HBM bandwidth benchmark (`T = 1..512`)
- `check_blocks.rs`: Top-level `--nc-direct-check blocks` runner, Embed+Block0 check, and Final Head check
- `common.rs`: Shared arena bump allocator, `.npy`/byte conversion, diff metrics, and DAG timing helpers
- `mod.rs`: Real-card Nano block-by-block verification against N1's 32-bit CPU reference dumps (`<ref_dir>`) and full hardware time / HBM-bandwidth breakdown of a real …
- `split_pool.rs`: Flash 512-expert >2 GiB split-pool verification
- `wide_live_qual.rs`: Wide live-expert qualification runner (`--nc-direct-check wide-live`)
- `wide_qual.rs`: Wide MoE qualification runner (`--nc-direct-check wide-qual`)
- `wide_v2_diag.rs`: Wide V2 FP8-143 diagnostic runner (`--nc-direct-check wide-v2-diag`)
- `wide_v2_qual.rs`: Wide V2 FP8-143 qualification runner (`--nc-direct-check wide-v2`)

### `gaudium/src/engine/nemochonk/experts/card_check/`

- `bench.rs`: The time of each kernel on Nano and Flash shapes, and the qualification of the first MXFP4 step
- `mxfp4.rs`: The MXFP4 kernels on the card: unpacking every code and scale, and the routed expert products
- `nc_kernels.rs`: The NemoChonk kernels on the card: routing, the clamped squared ReLU, the wide residuals and their FP8 forms
- `stress.rs`: The kernels beside a busy MME, and on the expert weights of a real Nano checkpoint

### `gaudium/src/engine/nemochonk/experts/direct_kernels/`

- `contracts.rs`: What a launch of each kernel must hold: the embedding and add steps, MXFP4 unpacking and products, routing, the squared ReLU, the wide residuals and the shared …
- `contracts_v2.rs`: What a launch must hold: the kernels of the second expert path
- `contracts_wave.rs`: What a launch must hold: the wave plan kernels, the gather of expert rows and the pieces of the combine
- `spaces.rs`: How the work of a kernel is split over the cores: the tiles of MXFP4 codes and the index spaces

### `gaudium/src/engine/nemochonk/experts/moe/`

- `block.rs`: The expert block behind the interface that all blocks share, and the kernels it needs
- `config.rs`: Geometry of an expert block and the scratch memory of a tile of rows
- `mod.rs`: Shortcut Latent MoE block (`E`) and single-stream MTP MoE layer (`mtp_layers.0`) on the Direct-SCAL engine for any geometry described by `NemoChonkSpec` (Nano …
- `mtp.rs`: The expert block of the drafter: geometry, scratch memory and nodes
- `shortcut.rs`: The nodes of an expert block of the trunk
- `stages.rs`: The stages that the trunk and the drafter share: products in pieces, the routed experts, the shared expert

### `gaudium/src/engine/nemochonk/experts/weights/`

- `census.rs`: A versioned, checkpoint-bound bitmap of exactly the expert rows retained by V2
- `enqueue.rs`: Parallel batched weight enqueue helpers plus dense FFN and final head uploaders
- `layout.rs`: Dense weight precision, cache-line alignment cursor, span slices, and FP8-143 packing
- `mod.rs`: HBM weight layout, byte accounting, and streaming safetensors loader for NemoChonk expert blocks (`E`), dense FFN blocks (`-`), single-stream MTP MoE layers …
- `other_plans.rs`: MTP MoE, dense FFN, and final LM head weight plans and HBM span binding
- `plans.rs`: MoE and live-compacted MoE weight plans, key helpers, and HBM span binding
- `upload.rs`: Synchronous tensor upload helpers, MoE weight upload, and live-expert scan/upload
- `upload_v2.rs`: V2 FP8-143 MoE upload, MTP MoE upload, and MXFP4 pool upload
- `v2_plan.rs`: V2 FP8-143 expert weight plans, matrix layouts, expanded binding, and upload stats

### `gaudium/src/engine/nemochonk/experts/weights/upload_v2/`

- `stream.rs`: Bounded V2 packing, assembly and upload through the shared pinned pool

### `gaudium/src/engine/nemochonk/experts/wide/`

- `banks.rs`: SRAM banks that experts of different sizes share
- `chain.rs`: Put consecutive reading chunks in one tiled DAG
- `combine.rs`: What follows the routed experts: their sum, the shared experts, and the write to the residuals
- `joined.rs`: The exact BF16 experts of a written step as plain nodes of a whole-stage program
- `mtp.rs`: The expert block of the drafter as a schedule
- `mtp_inline.rs`: The expert block of the drafter as nodes inside a larger program
- `paired_v2.rs`: Wide prompt programs that lay work of one part of a chunk over the other (`GAUDIUM_NEMO_V2_OVERLAP`)
- `pieces.rs`: The pieces a schedule is made of: tile counts, banks, compact trains, and the order of the programs
- `plan.rs`: Waves, pieces and scratch memory of the BF16 path for a number of rows
- `plan_v2.rs`: Chunks, slots and scratch memory of the FP8 path for a number of rows
- `post_v2.rs`: The last steps of the FP8 programs: the sum of the experts, the shared expert, and the write to the residuals
- `programs.rs`: The nodes of each program: which stages it joins, and the router and wave plan ahead of the experts
- `programs_v2.rs`: The programs of the FP8 path that run a chunk phase after phase, and the one that combines chunks
- `prompt_train.rs`: Expert programs that only read a prompt, chained without a stop between their parts
- `routed.rs`: The stages of the routed experts: unpack, first product, squared ReLU, second product
- `schedule.rs`: Opens a schedule for a class of work and answers what it holds
- `sram.rs`: Which SRAM each phase of a block may use, checked before launch
- `steps_v2.rs`: The steps every FP8 program is put together from: routing, the plan of the slots, and the waves

### `gaudium/src/engine/nemochonk/recurrent/`

- `mod.rs`: Gated DeltaProduct (GDP) linear recurrence for NemoChonk (Mistral 5) on the Direct engine

### `gaudium/src/engine/nemochonk/reference/`

- `dump.rs`: Minimal dependency-free NumPy `.npy` v1.0 writer/reader and reference dump I/O
- `mod.rs`: Clean-room 32-bit (`f32`) processor reference for NemoChonk (Mistral 5)

### `gaudium/src/engine/nemochonk/runtime/`

- `drafter.rs`: Generic speculative drafter slot and built-in 3-deep MTP drafter for NemoChonk
- `engine.rs`: `GenEngine` implementation and alias planning entry point for NemoChonk
- `mod.rs`: NemoChonk runtime: multi-user pipeline scheduler, generic drafter slot (built-in 3-deep MTP, DSpine, DFlash2), and server/CLI integration
- `scheduler.rs`: Multi-user pipelined scheduler for NemoChonk across `N >= 1` card stages
- `tap_capture.rs`: Hidden-state tap capture for NemoChonk (`GDMTAPS1` binary format)

### `gaudium/src/engine/nemochonk/runtime/engine/`

- `commands.rs`: Resolve the command area and the formats that fit beside it in one placement

### `gaudium/src/engine/nemochonk/runtime/scheduler/`

- `batching.rs`: Combine ready work for one scheduler turn, keeping the original lane sequence numbers for verification
- `host.rs`: Kept prompts of all cards of a pipeline in host memory and on disk
- `observations.rs`: Sends the readouts of a step to the readers of its request, up to the accepted token
- `waves.rs`: Which lanes step together, and the turns between prompt tiles and steps

### `gaudium/src/engine/nemochonk/runtime/scheduler/host/`

- `capture.rs`: Disk-only checkpoint capture
- `delta.rs`: Worker frames contain fresh state and compact suffixes
- `disk.rs`: Disk files carry the stage images in rank order
- `followers.rs`: Requests that wait for another one to read the text they share
- `lease.rs`: Holds a kept prompt in host memory while somebody reads it
- `manifest.rs`: A single directory for the RAM state and the first bytes of the checksummed file payload
- `monitor.rs`: The counters of the kept prompts, for the server's status pages
- `prefetch.rs`: Copies the next piece of a kept prompt ahead of the transfer to the card
- `writeback.rs`: The thread that writes kept prompts to disk, and its counters

### `gaudium/src/engine/nemochonk/sparse/`

- `attention.rs`: Attention over the selected keys, and the write to the residuals
- `attention_contig.rs`: Opt-in Exact-Mask Contiguous-KV DSA (`GAUDIUM_NEMO_DSA_CONTIG_KV=1`) for `2,048 < kv_len <= 8,192`
- `attention_dense.rs`: Opt-in dense short-context bypass (`GAUDIUM_NEMO_DSA_DENSE_SHORT=1`) for `active_keys <= topk`
- `geometry.rs`: Shapes of the attention and its indexer, which blocks share a selection, and what a step costs
- `indexer.rs`: Scans the keys of a lane and selects the best, over HBM
- `kernels.rs`: The kernels, with the digest and the operands of each, and how one is launched
- `mod.rs`: Deep/Dynamic Sparse Attention (DSA) + 1M-context Lightning Indexer for NemoChonk (Mistral 5) on the Direct engine
- `reference.rs`: The selection on the host, to compare with
- `steps.rs`: One launch for each kernel: shapes, scalars and index space
- `stream.rs`: Scans the keys of a lane and selects the best, tile by tile in SRAM
- `stream_split.rs`: Splits the key scan of a prompt program, so that a tile leaves out keys nothing has written yet
- `validate.rs`: What each kernel asks of its tensors, scalars and index space

## Weight formats

### `gaudium/src/engine/`

- `fp8_graph.rs`: FP8 (`fp8_143`) weight GEMMs on the Gaudi 2 MME: graph builder, tensor naming, and the activation-scale calibrator
- `fp8_onescale.rs`: FP8-143 dense weights with one power-of-two scale per matrix, and the scale table that cancels those scales on the card without a dequantising pass
- `fp8_pack.rs`: Weight packer extension for block-FP8 checkpoints, FP8 device weights and MoE wide MLPs

### `gaudium/src/engine/fp8_pack/`

- `avx2.rs`: The native compiler has no AVX2 intrinsics
- `encode_x86_64.S`: Turns a row of BF16 weights into FP8 codes, 16 at a time (AVX2)

### `gaudium/src/engine/lbf16/`

- `cache.rs`: Atomic on-disk `*.lbf16` cache for tiled `LBF16-4E` v7 weights
- `codec.rs`: Pure-Rust bit-exact `LBF16-4E` v7 encoder, reference decoder, and SRAM tile slicer
- `kernel.rs`: Pinned `g2cf-exec` `KernelSpec` and strict tensor/index-space validator for `lbf16_4e_asm_pf_gaudi2.o` (hand-scheduled Gaudi 2 VLIW `LBF16-4E` v7 decompressor)
- `mod.rs`: Shared, model-agnostic Lossless BF16 (`LBF16-4E` v7) weight compression and Gaudi 2 SRAM-streaming decompression for Direct-SCAL engines
- `stream.rs`: Reusable Direct-SCAL SRAM ping-pong streaming helper for `LBF16-4E` v7 projections

### `gaudium/src/engine/w4/`

- `live.rs`: Finds the columns of an MXFP4 expert that hold any weight, and packs only those
- `mod.rs`: Shared description, host reference, and packed device layout for 4-bit block-scaled weight formats on Direct: **NVFP4** (Inkling 2: E2M1 codes, UE4M3 scale per …
- `pack.rs`: Packs 4-bit experts from safetensors or GGUF files into the tiles the card reads
- `v2_fp8.rs`: Converts 4-bit experts to the compacted FP8 form of the second expert path

### `gaudium/src/engine/w4/pack/`

- `tile.rs`: Where a code and a scale lie in a tile, and the packers of one tile (plain, SSE2 and assembly)
- `tile_x86_64.S`: Packs one tile of 4-bit expert codes and scales (SSE2)

## Radar, mind reader, observatory, steering

### `gaudium/src/engine/insight/`

- `calibrate.rs`: Probes a model makes for itself (`--mind-reader` without a file, or `auto`)
- `direct.rs`: Radar, Mind Reader and the optional observer share one leased DAG owner
- `mod.rs`: What the readouts of a decode step (`--context-radar`, `--mind-reader`) read of a model, for every engine family
- `tap_file.rs`: GDMTAPS1 framing shared by the capture paths

### `gaudium/src/engine/insight/direct/`

- `capture.rs`: The rows a calibrating load keeps for its model's probes
- `decode_capture.rs`: Capture the committed BF16 rows that a Direct model already retains until its next decode
- `lanes.rs`: Context radar, mind reader and observatory for a load with several lanes
- `link.rs`: What crosses a Direct worker's private socket for the taps: the features its parent selected for the model, and the readouts it sends back
- `observer.rs`: A single read-only ARC follows retained Direct target rows
- `profile.rs`: Release pins and read-only discovery checks shared by Direct-SCAL owners
- `selftest.rs`: `--nic-selftest <image>` on a Direct session: the checks of `crate::nic::selftest` without a model
- `source.rs`: The one interface a Direct engine implements for Radar, Mind Reader and the Observatory
- `stock.rs`: A guarded NIC image beside stock compute firmware: the profile every Direct owner on the stock MME opens for its taps

### `gaudium/src/engine/insight/direct/observer/`

- `frame.rs`: One record of the observatory: the times and counts of a step
- `gather.rs`: Shared eDMA gather and background reduction for Direct observatory frames
- `lanes.rs`: The observatory of a load with several lanes

### `gaudium/src/observatory/`

- `report.rs`: An on-demand reduction over the public wire records

### `gaudium/src/steer/`

- `mod.rs`: Activation steering (`--steer <patch file>`): a direction per layer of the hidden state, how far each generated token's hidden rows point along it, and the …

### `tools/nic_insight/`

- `check_stream.py`: Check live NIC readouts on a Gaudium server with a synthetic prompt
- `make_prompts.py`: make_prompts.py &lt;out dir>: writes the prompt sets the tap captures run on
- `radar_check.py`: radar_check.py &lt;capture dir> &lt;model dir> &lt;needle dir> [chunk tokens]
- `taps.py`: Reader of a tap capture (`gaudium --tap-capture <dir>`: `<dir>/taps.bin`), and the token helpers the other tools here share
- `train_probes.py`: train_probes.py --model &lt;model dir> --prompts &lt;prompt dir> --out &lt;probes.json> --report &lt;report.md>                    [--x-base 128] [--layer &lt;l>] …

### `tools/steer/`

- `benign.py`: Screen benign prompts and compare saved replies with an unedited judge
- `dimmer.py`: dimmer.py <step> [options]: makes and grades a steering patch for `gaudium --steer` (docs/steering.md)
- `thinking.py`: Fit a single benign contrast from a single-lane decode capture

## Learned drafts, prompt cache, prompts on disk

### `gaudium/src/cache_ram/`

- `entry.rs`: Host-RAM cache entry structures, segment records, public descriptor/view types, and kept-state selection (`states_due`)
- `mod.rs`: Host-RAM tier of prefix reuse: the store (`--cache-ram`)
- `save.rs`: Lookup, restore (`begin_read`/`end_read`), and save (`open_save`, row/state/ring commit, trimming, and abort) operations on `HostCache`
- `shared.rs`: Server-shared handle (`SharedCache`) and startup budget resolution (`resolve_budget`)
- `stream.rs`: Block-at-a-time streaming of `HostCache` entries to and from files and save-behind lanes, plus entry inspection helpers

### `gaudium/src/dfusion/`

- `config.rs`: The options of DFusion: its modes and its sources of examples
- `direct.rs`: Which Direct loads can run DFusion, and with which block sizes
- `evaluation.rs`: Compare checkpoints on the same labelled continuations, outside serving
- `mod.rs`: DFusion adapts proposals from verified output
- `model.rs`: The kinds of DFusion models and their sizes
- `power.rs`: Optional, read-only power admission for background generation (and the card readout's power sensor, `server/telemetry.rs`)
- `runtime.rs`: DFusion beside a served model: learning, evaluation and checkpoints
- `stream.rs`: The ring that carries accepted tokens from the engine to the learner

### `gaudium/src/dfusion/adapter/`

- `codec.rs`: The bytes of an adapter in a checkpoint: lengths, checksums and the checks on reading
- `features.rs`: The features the adapter scores: of the context, of a candidate token, and the base scores
- `mod.rs`: Online low-rank bilinear residual adapter for Gaudium DFusion
- `train.rs`: One training step of the adapter: its loss, its gradients and the optimizer

### `gaudium/src/dfusion/checkpoint/`

- `binding.rs`: What a DFusion checkpoint belongs to: the target, its tokenizer and the drafter, by digest and in words
- `mod.rs`: Private atomic checkpoints
- `state.rs`: The state a DFusion checkpoint holds, and how it is written and read
- `store.rs`: The checkpoint's file: a lock beside it and its atomic replacement
- `wire.rs`: Writes and reads the plain fields of a DFusion checkpoint

### `gaudium/src/dfusion/curriculum/`

- `loader.rs`: Loads the owner's labelled examples and deals them out for training and for evaluation
- `mod.rs`: Owner-supplied labelled workloads and disjoint built-in generation exercises
- `prompts.rs`: The prompts of the exercises, and which language or format an example asks for
- `segments.rs`: Splits a reply into its parts (reasoning, tool calls, code by language) while it is written

### `gaudium/src/dfusion/runtime/`

- `batch.rs`: DFusion for the standalone batch commands
- `lanes.rs`: Direct batch owners return verified target tokens at K=0

### `gaudium/src/prompt_store/`

- `crc.rs`: CRC-32C of a file block, by the processor's instruction where it has one
- `crc_x86_64.S`: CRC-32C with the processor's own instruction

### `tools/draft_distill/`

- `__init__.py`: On-HPU soft-KL draft-head self-distillation tooling using Gaudium --tap-capture hidden states
- `data.py`: Prepare clean training trajectories from Gaudium `--tap-capture` (`taps.bin`) captures and optional on-policy verify logs
- `distill.py`: On-HPU top-K soft-KL self-distillation of a Gaudium draft head from `--tap-capture` data
- `fp8_export.py`: Gaudi 2 `fp8_143` (E4M3, bias 7, max finite 240.0) quantization and Gaudium DSpine FP8 export
- `models.py`: Draft-head PyTorch models matching Gaudium's runtime graphs and checkpoint contracts
- `prompts.py`: Prompt generator for on-policy `--tap-capture` self-distillation datasets

## Images and video for models

### `gaudium/src/engine/direct_vit/`

- `head.rs`: Rectangular attention with a contiguous visibility interval per query
- `kernels.rs`: The TPC kernels of the on-card vision encoder: pinned texts and the contract of every launch
- `load.rs`: Checkpoint weights in the layouts the encoder's programs read
- `mod.rs`: The shared on-card vision encoder of the Direct engines
- `plan.rs`: Geometry and HBM layout of an on-card vision encoder
- `qwen_vl.rs`: The Qwen-VL towers (Qwen3.5 / 3.8, Qwen4) on the card
- `room.rs`: A workspace that a model's steps and its picture encoder take turns in
- `rows.rs`: The host's work on rows beside the encoder, on several threads

### `gaudium/src/vision/`

- `cli.rs`: Command-line glue for image prompts: load and prepare the images, put the vision placeholders into the prompt, and size the tower for exactly these images
- `cpu.rs`: Which wide instructions the host vision code may use: one answer for each process
- `cpu_x86_64.S`: Asks the processor which wide instructions it has
- `host_vit.rs`: Host-CPU vision tower for the Qwen3.5 / 3.8 / Qwen4 ViT architecture (issue #283)
- `kept.rs`: Encoded images and audio clips kept from one request to the next
- `media.rs`: The media of one request: images, animations and videos from what the API carries to what the vision tower takes
- `mod.rs`: Image and video input for the Qwen3.5/3.8 vision-language family on Intel Gaudi 2, and the model-independent parts (decoders, request media, budgets) that the …
- `mrope.rs`: Prompt layout and interleaved M-RoPE for image and video prompts
- `packer.rs`: Vision tower weights and per-image host tables
- `preprocess.rs`: Host image preparation for the vision tower
- `resize.rs`: Antialiased bicubic resampling of RGB8, as the reference image processors do it: uint8 in and out, int16 fixed-point weights, the horizontal pass first, each …
- `resize_x86_64.S`: The inner loops of the image resize (AVX2)

### `gaudium/src/vision/host_vit/`

- `microkernel.rs`: 6x16 host-vision GEMM/attention microkernels (AVX2+FMA and portable scalar)
- `microkernel_x86_64.S`: The matrix products of the host vision tower (AVX2 and FMA)

### `gaudium/src/vision/suite/`

- `judge.rs`: Judges the report of one run of the vision suite
- `manifest.rs`: Reads the suite's file: images, questions, accepted answers and methods
- `mod.rs`: The vision regression suite (`gaudium --vision-suite <suite.json>`): every speculative method with fixed images, checked against the engine's own K=0 stream …
- `parse.rs`: Reads what a run printed: its tokens, its identity report and close calls
- `runner.rs`: Starts one process for each row of the suite and collects the results

## Other single parts of the engine crate

### `gaudium/src/`

- `checkpoint_id.rs`: The identity of a checkpoint folder, for files that hold what its weights computed or became: saved prompts and packed weights
- `ghost.rs`: Ghost drafts (`--ghost-drafts`): the drafts a speculative step verifies, handed to the server while the step runs, so a streamed reply that asked can show them …
- `grammar.rs`: The grammar of `gaudium-text`, and its test with the sampler, which lies above that crate
- `lib.rs`: Host inference engine for Intel Gaudi 2
- `logprobs.rs`: Per-token log-probabilities (`logprobs` / `top_logprobs`) from a logits row read back from the card
- `model_spec_rattle.rs`: `ModelSpec::from_config_json`, read by the library in Rattle
- `model_text.rs`: A model's text resources, for a model given as a checkpoint directory or as a GGUF file (or a directory holding one GGUF model): its tokenizer, chat template …
- `moe_cache.rs`: Slot book of the routed-expert slot cache (`engine/moe_slots.rs`): which expert each device slot of a spilled MoE layer holds, which slot each expert is in …
- `observatory.rs`: The bounded, process-local Direct observation stream
- `own_card.rs`: The card of a machine without a card queue (`--own-card-lock`): this process takes a lock of its own and grants itself the card, where a queue would have done …
- `prompt_capture.rs`: The prompt rows of `--tap-capture`, written the same way for every family
- `prompt_store.rs`: `--prompt-store <dir>` and `--prompt-save <last|N>`: prompts already read, kept on disk, off by default
- `sampler.rs`: Bit-exact CPU reference of the Gaudium on-card Gumbel-max sampler
- `sampler_penalty.rs`: Per-request sampler penalties and token biases, applied on the host to a logits row the card read out: `presence_penalty`, `frequency_penalty` …
- `shared_mem.rs`: Host memory that several processes of one server share: an anonymous memory file that one makes and the others open by its place
- `stock_config.rs`: The scheduler configuration for loads on the vendor's own firmware images, where nothing names one
- `tokenizer.rs`: The tokenizers of `gaudium-text`, and the one that a GGUF file holds
- `tree.rs`: Model-agnostic speculative draft-tree manager
- `weight_compare.rs`: Tensor-by-tensor comparison of two weight sources of one model (`gaudium --compare-weights`): a checkpoint directory against a GGUF file of the same model, two …

### `gaudium/src/core/`

- `inkling2.rs`: Inkling 2 geometry: the schedule of layer applications, block-state counts, ring sizes and the shape guard
- `mod.rs`: Wrappers around the decision crate (`gaudium/decisions/src/`)

### `gaudium/src/nic/`

- `mod.rs`: The NIC cores of the card crate, under the path the engine uses

### `gaudium/src/sampler/`

- `whole.rs`: The sampler over every entry of a row, block by block as its kernels run: what the pass over the entries near the largest one has to give, bit for bit

### `gaudium/src/tokenizer/`

- `gguf.rs`: The metadata of a GGUF file, as `gaudium_text::tokenizer::gguf` reads a tokenizer from it

## Programs that run on the card

### `kernels/sim/`

- `sim_check.cpp`: sim_check: runs Gaudium TPC kernels on the Intel Gaudi SDK's TPC simulator (no card) and compares them with host references

### `kernels/tpc/`

- `accept_e_gaudi2.c`: gaudium_accept_e: speculative-decode acceptance decided on the device, engine version (one TPC, scalar code)
- `accept_t_gaudi2.c`: gaudium_accept_t: speculative acceptance on the device for a draft TREE (chain + single-node leaves), one TPC, scalar
- `accept_three.h`: Compare the three links of a fully computed chain in parallel
- `accept_tree_gaudi2.c`: gaudium_accept_tree: speculative acceptance of a draft TREE on the device (model-agnostic tree manager part)
- `add_norm_fp8_gaudi2.c`: gaudium_fused_add_norm, FP8_OUT builds only (add_norm_fp8 = -DFP8_OUT, add_norm_fp8y = -DFP8_OUT -DWRITE_Y): residual add + full-row RMSNorm (zero-centred 1 + …
- `add_norm_gaudi2.c`: gaudium_fused_add_norm (v2): residual-add + full-row RMSNorm in ONE node. sum[t][c] = bf16_rne(x[t][c] + res[t][c])                 (the running residual, == …
- `attn_cols_exp_gaudi2.c`: attn_cols_exp: turn one block of attention scores into unnormalised attention weights, in place, with the KEYS as rows
- `attn_cols_finish_gaudi2.c`: attn_cols_finish: the attention output of a prompt tile from the running sums of attn_cols_fold: each row's summed value product divided by its summed weight …
- `attn_cols_fold_gaudi2.c`: attn_cols_fold: add the partial value products of one page program to the running sums of a prompt tile's attention pass. attn_cols_exp keeps one fixed …
- `attn_cols_stage_gaudi2.c`: attn_cols_stage: copy the keys of one cache block into the row order of an interleaved value cache
- `attn_combine_gaudi2.c`: gaudium_attn_combine: merge the per-chunk partial outputs of the chunked attention core (gaudium_attn_softmax_chunk + PV GEMM)
- `attn_cursors_gaudi2.c`: gaudium_attn_cursors: the group cursors of a paired 512-row prompt tile's resident attention jobs, written on the card by the tile's own query work instead of …
- `attn_kexp8_gaudi2.c`: gaudium_attn_kexp8: rows of an FP8 key cache widened to bf16, for the prompt tiles' QK products (their queries are bf16)
- `attn_merge_gaudi2.c`: attn128_combine_vp_acc, attn128_combine_vp_oct: fold pages of a chunked attention into its running sums, in one pass over the rows
- `attn_out_gaudi2.c`: gaudium_attn_out: the end of an attention: the row's sum of values divided by its sum of weights, times sigmoid(gate) with ATT_GATED, as the input of the …
- `attn_post_f32_gaudi2.c`: gaudium_attn_post_f32: output gate of Qwen3.5 attention from the f32 output of the chunked core (gaudium_attn_combine) and re-layout to the bf16 row the o_proj …
- `attn_post_gaudi2.c`: gaudium_attn_post: output gate of Qwen3.5 attention and re-layout to the bf16 row the o_proj GEMM reads. core[h] = attn_out[h] * sigmoid(gate[h]);  gate[h] = …
- `attn_prep_gaudi2.c`: gaudium_attn_prep: Qwen3.5 full-attention front end for T new tokens at device cursor (+ coff). q heads (24): per-head RMSNorm (w) -> partial NeoX RoPE on …
- `attn_qs16_gaudi2.c`: gaudium_attn_qs16: the queries of a prefill attention layer scaled by 512 log2 e, for the half-width core (GAUDIUM_PREFILL_S16): the QK GEMM then writes its …
- `attn_rows_gaudi2.c`: gaudium_attn_rows: the front end of full attention for T new tokens, over K/V caches whose row holds every head of a position. a query per token and query …
- `attn_shape.h`: compile-time shape of the full-attention kernels (issue #7)
- `attn_softmax16_coeffs.h`: Coefficients of the BF16 softmax polynomial, shared with its precomputed FP8-path mantissas
- `attn_softmax16_gaudi2.c`: gaudium_attn_softmax16: the HALF-WIDTH chunk softmax of the prefill attention core (GAUDIUM_PREFILL_S16)
- `attn_softmax16_ring_gaudi2.c`: gaudium_attn_softmax16_ring: 2-row software-pipelined, branchless BF16-score sliding-window ring softmax matching attn_softmax16 (-DPOLY8, zero SFU LUTs -> 80 …
- `attn_softmax8_gaudi2.c`: gaudium_attn_softmax8: the chunk softmax with FP8 weights on 256-lane vectors
- `attn_softmax_chunk_gaudi2.c`: gaudium_attn_softmax_chunk: chunked two-pass masked softmax with per-chunk statistics (the flash-decoding form of gaudium_attn_softmax; with nch = 1 and C = …
- `attn_softmax_fresh_gaudi2.c`: gaudium_attn_softmax_fresh: masked two-pass softmax over the FRESH WINDOW of a chained MTP pass (engine step recipe)
- `attn_softmax_gaudi2.c`: gaudium_attn_softmax: cursor-aware masked softmax over the score rows of the attention batch_gemm
- `attn_stage_gaudi2.c`: gaudium_attn_stage: the visible keys and values of a paired 512-row prompt tile's diagonal page, copied to one fixed place so that one set of diagonal …
- `attn_v4dq_gaudi2.c`: gaudium_attn_v4dq: streaming INT4-V -> BF16 dequantization for `--kv-cache k8v4` (issue #292)
- `attn_vnat8_gaudi2.c`: Convert the prefill V cache to the row and channel order consumed by FP8 PV
- `attn_vnat_gaudi2.c`: gaudium_attn_vnat: the V chunks of a prefill attention layer in the key order of the half-width core's P (GAUDIUM_PREFILL_S16)
- `attn_watch_gaudi2.c`: gaudium_attn_watch: what the context radar multiplies with the keys of a position, for T tokens of attention over K/V rows that hold every head: channel c of a …
- `cert_compact_gaudi2.c`: gaudium_cert_compact: candidate index lists of the certified screening readout (scalar code)
- `cert_final_gaudi2.c`: gaudium_cert_final: exact argmax over the certified candidate set (scalar code)
- `cert_hq_gaudi2.c`: gaudium_cert_hq: activation split of the certified screening readout (notes/engine-mtp-certified.md)
- `cert_mark_gaudi2.c`: gaudium_cert_mark: candidate test of the certified screening readout, per vocabulary lane j (notes/engine-mtp-certified.md)
- `clip_bounds.h`: The bounds some checkpoints were trained with around their projections
- `df_attn_prep_gaudi2.c`: gaudium_df_attn_prep: DFlash2 draft attention front end for the T rows of one block at positions cur + t. 32 q heads x 128: per-head RMSNorm(w) -> full NeoX …
- `df_conv_gaudi2.c`: gaudium_df_conv: DFlash2 two-tap dynamic grouped convolution over the T rows of one draft block (block = the T rows)
- `df_ctx_body.h`
- `df_ctx_gaudi2.c`: gaudium_df_ctx: DFlash2 context K/V for T verified rows: the drafter's per-layer K/V projections of hidden_norm(fc(target features)) -> k_norm -> RoPE at …
- `df_ids_gaudi2.c`: gaudium_df_ids: the DFlash2 block input ids: out {T} = [tokens[0, a], mask, ..., mask]. scalar: mask id
- `df_next_gaudi2.c`: gaudium_df_next: next verify ids {N} = [tokens[0, a], drafts[0..S-1], alts[0..L-1]] with L = N - 1 - S (tree leaves, rank 2; for N - 1 - S > S the rest come …
- `df_post_gaudi2.c`: gaudium_df_post: re-layout of the DFlash2 attention output rows {128, DF_GQ*T, NKV} (row (h%DF_GQ)*T + t of group h/DF_GQ = head h) into the bf16 row {128*NQ …
- `df_select_gaudi2.c`: gaudium_df_score / gaudium_df_walk: the DFlash2 candidate selector. score (index space S = T-1 steps): scores[c, p, s] = unary[c, s+1] + bf16( sum_r …
- `df_softmax_gaudi2.c`: gaudium_df_softmax: DFlash2 block attention softmax over two key sets: the context cache (positions [0, cur), sliding window W: p >= cur + t - (W-1), with the …
- `df_topk_gaudi2.c`: gaudium_df_topk1 / gaudium_df_topk2: exact top-16 (value, index) per row of bf16 logits {V, T}, V = 128 * VB
- `dg_add_gaudi2.c`: gaudium_dg_add: BF16 residual add {C, T}: y = bf16(f32(x) + f32(res))
- `dg_attn_prep_gaudi2.c`: gaudium_dg_attn_prep: DFlash2 drafter Q/K per-head RMSNorm (with weights), half-split RoPE (theta = 500000 via the shared target tables), and K/V scatter
- `dg_ctx_prep_gaudi2.c`: gaudium_dg_ctx_prep: DFlash2 context-K preparation for one drafter layer
- `dg_embed_gaudi2.c`: gaudium_dg_embed: raw token embedding gather for the DFlash2 drafter (no RMSNorm; the drafter consumes plain embed_tokens rows)
- `dg_prep.h`
- `dg_ungroup_gaudi2.c`: gaudium_dg_ungroup: DFlash2 attention output un-grouping (no gate). out[t, h*128 + d] = ao[d, gl*T + t, g] with h = g * 4 + gl
- `direct_chscale_gaudi2.c`: Apply the per-output-channel scale after a full-K FP8 product: y = x * s per channel, one bf16 multiply per element
- `direct_columns_halves_gaudi2.c`: Direct: the two halves of the columns of a matrix as matrices of their own, one behind the other, so each can be the whole input of a product
- `direct_df_add_gaudi2.c`: Direct DFlash2 drafter: the BF16 sum of two tensors, one native BF16 addition per element
- `direct_df_cast_gaudi2.c`: Direct DFlash2 drafter: BF16 to FP32, exact, in element order
- `direct_df_dvmap_gaudi2.c`: Direct DFlash2 drafter: draft-vocabulary rows to token ids
- `direct_df_embed_gaudi2.c`: Direct DFlash2 drafter: the embedding rows of a block's tokens
- `direct_df_fold_sum_gaudi2.c`: Direct DFlash2 drafter: the sum of the five FP32 parts of the folded context projection, rounded to BF16 once (nearest even), in element order
- `direct_df_lanes.h`: Direct DFlash2 drafter: lane order between a BF16 block and its FP32 lanes
- `direct_df_mul_gaudi2.c`: Direct DFlash2 drafter: the BF16 product of two tensors, one native BF16 multiplication per element
- `direct_ds_taps_gaudi2.c`: Concatenate the target's residual streams of TAP_W channels, five or (-DTAPS8) eight, into the drafter input
- `direct_embed_gaudi2.c`: Qwen4 BF16 K=0
- `direct_f32_add_gaudi2.c`: Matching FP32 views with exactly 64 elements per point
- `direct_f32_rows_gaudi2.c`: Direct: the FP32 scores of a readout as BF16 rows, and the largest score of each row
- `direct_f32_state_gaudi2.c`: Dense 128x128 row-major matrices for 48 heads, bound as [64,256,48]
- `direct_f32_sum_gaudi2.c`: Direct: the sum of the FP32 parts of one result, rounded to BF16 once (nearest even), in element order
- `direct_ids8_gaudi2.c`: Eight tokens, each the first word of its own tensor, in one row (Direct engines): the anchor and the drafts of a block of eight as the ids of the pass that …
- `direct_ik_act_gaudi2.c`: The soft-capped SwiGLU of the Inkling 2 experts over routed slots (Direct): one row of a slot is one row of one expert. a[i] = bf16( cap(g, cg) sigmoid(g) …
- `direct_prompt_prepa_gaudi2.c`: gaudium_gdn_prepa: phase A of the row-parallel prefill conv prep (causal conv + SiLU of the 80 q/k/v channel blocks; sigmoid table only)
- `direct_q4_taps_gaudi2.c`: Five layer taps, each reduced in the same pair order and with the same intermediate BF16 stores as the four-branch training graph
- `direct_q4_taps_keep_gaudi2.c`: The five layer taps of a step of one row a lane, reduced as direct_q4_taps does it, for a drafter that reads them later
- `direct_row_cat_gaudi2.c`: Two BF16 tensors side by side, row by row (Direct engines): out {A + B, T} = [a {A, T} | b {B, T}]
- `direct_row_list_gaudi2.c`: direct_row_list: the KEPT largest scores of each of the 128 lanes of a logits row, with the number of the vector each came from, the largest score left out and …
- `direct_rows_copy_gaudi2.c`: The route words of a list, one per physical work descriptor, once more to where a train reads them. words          u32 {n}            what the planner listed …
- `direct_rows_from.h`: The routes of a row for the programs that group the rows of a step by expert
- `direct_rows_group_gaudi2.c`: One point groups the query rows of a step by expert, keeping up to SLOT_ROWS rows per output slot
- `direct_rows_observe_gaudi2.c`: After the target drains, project its first row onto the observer's one-row wire format
- `direct_rows_plan8_gaudi2.c`: The slots of a step of eight rows, with -DROWS_FROM_5 of five to eight
- `direct_rows_plan_gaudi2.c`: Qwen4 BF16 verify with T rows (1..4)
- `direct_rows_share_gaudi2.c`: The grouping of a wide prompt tile's rows by expert, on every core: three launches in place of direct_rows_group's one core
- `direct_rows_slots.h`: The slots of the routed experts for steps of 1 to 8 rows, shared by the planners of direct_rows_plan_gaudi2.c and direct_rows_plan8_gaudi2.c (rows by expert) …
- `direct_rows_zero_gaudi2.c`: Zeros in the rows that a step of several slots has for those without a lane: output bf16 {2048, R}, with -DFP8 hf8 {4096, R}, with -DF32 f32 {1024, R}
- `direct_shortlist_gaudi2.c`: direct_shortlist1 / direct_shortlist2: clean-room exact top-64 BF16 logit shortlist + exact tail_max + full-row non-finite detection for Qwen4 Direct-SCAL K=0 …
- `direct_silu_gaudi2.c`: Qwen4 hyper-connection SiLU
- `direct_swiglu_gaudi2.c`: Keep both BF16 scale roundings and the exact SiLU expression
- `direct_wave_plan_gaudi2.c`: Qwen4 BF16 K=0
- `draft_groups_gaudi2.c`: Grouped draft head: score only the output rows that can win
- `draft_rms4.h`: Four head rows share one reciprocal square root
- `draft_shortlist_head_gaudi2.c`: gaudium_draft_shortlist_head: shared family-agnostic TPC kernels for a draft-only FP8 shortlist LM head and 24-core on-card coupled Gumbel-max / greedy sampler …
- `ds_bridge_gaudi2.c`: gaudium_ds_read / _codes / _msg / _finish: the DSpine code bridge after each drafter layer
- `ds_ctxr_gaudi2.c`: gaudium_ds_ctxr: context K / V rows of a block drafter's layer into RINGS of any length
- `ds_cwalk_gaudi2.c`: gaudium_ds_cwalk: DSpine's serial walk for sampled requests, COUPLED to the verify's sampler
- `ds_gwalk_gaudi2.c`: gaudium_ds_gwalk: DSpine's greedy serial walk (gaudium_df_walk: same choices, same ties) that also says how sure it is of its drafts
- `ds_softr_gaudi2.c`: gaudium_ds_softr: block attention softmax of a block drafter over two key sets, the layer's context RING and the block itself (causal inside the block; -DBIDIR …
- `ds_tail_gaudi2.c`: gaudium_ds_base / gaudium_ds_score: DSpine's serial last-write refinement (code_bridge_second_pass = serial_table), greedy form
- `dsa_attn_dense_gaudi2.c`: clean-room Gaudi 2 TPC kernels for opt-in NemoChonk DSA dense short-context bypass (GAUDIUM_NEMO_DSA_DENSE_SHORT=1, ctx &lt;= topk)
- `dsa_attn_fp8_gaudi2.c`: clean-room Gaudi 2 TPC kernels for opt-in NemoChonk DSA FP8 MME attention (GAUDIUM_NEMO_DSA_FP8_MME=1, KV = FP8, T >= 16), plus combined dense short FP8 MME
- `dsa_contig_kv_gaudi2.c`: clean-room Gaudi 2 TPC kernels for opt-in Exact-Mask Contiguous-KV DSA (GAUDIUM_NEMO_DSA_CONTIG_KV=1, 2,048 &lt; kv_len &lt;= 8,192)
- `dsa_gather_gaudi2.c`: gathers each token's K_top (2,048) selected single-head K[256] and V[256] positions from NemoChonk's KV cache into contiguous BF16 MME operands …
- `dsa_idx_pack_gaudi2.c`: Compact selected positions in ascending order using aligned 64-element v_i32_st_tnsr stores, 4-chunk lockstep bit-rank selection (SELECTED_LANE_QUAD) on …
- `dsa_idx_prep_gaudi2.c`: NemoChonk DSA Lightning Indexer pre-MME prep: 1. k_ln = LayerNorm(k_raw, k_norm_w, k_norm_b, eps) over 128 dims (two-pass variance, NoPE) 2
- `dsa_idx_score_gaudi2.c`: NemoChonk DSA Lightning Indexer signed score reduction + causal mask + monotonic 32-bit unsigned sort-key (ukey) encoding
- `dsa_idx_select_gaudi2.c`: exact 32-bit unsigned bit-plane top-K selector for NemoChonk DSA indexer (up to 65,536 candidates per invocation in 80 KiB VLM, zero SFU LUTs, zero …
- `dsa_idx_stream_gaudi2.c`: 48 MiB SRAM descending (newest->oldest) exact threshold-streaming top-K indexer kernels for NemoChonk DSA (zero HBM intermediates, zero read-back, zero stale …
- `dsa_kv_write_gaudi2.c`: writes single-head K[256] and V[256] (NoPE) into NemoChonk Sparse MQA cache at row slot = cursor + coff + t
- `dsa_layernorm_gaudi2.c`: standard BF16 LayerNorm (with weight + bias, runtime width C % 128 == 0, eps_bits)
- `dsa_out_gaudi2.c`: normalizes NemoChonk Sparse MQA PV partials by softmax sum and stores linear BF16 output directly ready for wo projection
- `dsa_softmax_gaudi2.c`: sparse attention softmax over NemoChonk's K_top (2,048) gathered slots
- `exp_decay.h`: e^d for d &lt;= 0 as the kernels use it, in place of the vendor's v_exp_f32
- `f8_row.h`: Rows of an FP8 K/V cache and of the queries that meet it
- `fpos_gaudi2.c`: gaudium_fpos: slot -> absolute position tables of the fresh window for the MTP passes of one engine step (one TPC, scalar)
- `ga_act_gaudi2.c`: gaudium_ga_act: the two activations of a Gemma 4 audio encoder layer, the formula in f32 from bf16 inputs
- `ga_argmax_gaudi2.c`: gaudium_ga_argmax: the index of the largest value of each column, the LOWEST index among equal maxima: the greedy readout of the Gemma 4 family
- `ga_biasnorm_gaudi2.c`: ga_biasnorm: the end of a dense product with a bias and the weightless norm behind it: v = bf16( x + b ),   y = bf16( v (mean_c v^2 + eps)^-1/2 )
- `ga_combine_gaudi2.c`: gaudium_ga_combine: merge the per-chunk partial outputs of a Gemma 4 attention core
- `ga_dwconv_gaudi2.c`: gaudium_ga_dwconv: the causal depthwise convolution over time of a Gemma 4 audio encoder layer's light-convolution block
- `ga_gelu_gaudi2.c`: gaudium_ga_gelu: the Gemma 4 MLP activation and its product in one node. m = bf16( bf16(gelu_tanh(g)) * u ),   gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2 / pi) (x + …
- `ga_halves_gaudi2.c`: gaudium_ga_halves: rows of 256 H bytes apart into rows of 256, bytes 256 j.. of batch b in batch H b + j, as they are
- `ga_kv_gaudi2.c`: gaudium_ga_kv: the key / value half of gaudium_ga_prep for rows that bring no queries: the context rows of a block drafter whose layers have Gemma-shaped heads
- `ga_lnorm_gaudi2.c`: gaudium_ga_lnorm: LayerNorm over the C channels of one row (a weight and a bias), C any multiple of 128: the three normalisations of the Gemma 4 unified image …
- `ga_lnrelu_gaudi2.c`: gaudium_ga_lnrelu: LayerNorm over the channels of one position (a weight, no bias), then ReLU: the normalisation of the two subsampling stages of the Gemma 4 …
- `ga_ple_gaudi2.c`: gaudium_ga_ple: the per-layer inputs of the Gemma 4 E sizes, for every layer of a pass at once: p     = bf16( proj ps )                               the pass …
- `ga_prep_gaudi2.c`: gaudium_ga_prep: Gemma 4 attention front end for T new tokens at device cursor (+ coff)
- `ga_qprep_gaudi2.c`: gaudium_ga_qprep: the QUERY half of gaudium_ga_prep, for a pass that owns no keys or values: the layers of the Gemma 4 drafter, which attend to the target's K …
- `ga_relattn_gaudi2.c`: gaudium_ga_relattn: the attention of a Gemma 4 audio encoder layer
- `ga_resnorm_gaudi2.c`: gaudium_ga_resnorm: the end of a Gemma 4 sublayer and the norm the next one starts with, in one pass over a row: n   = bf16( x (mean x^2 + eps)^-1/2 w1 ) …
- `ga_rmsnorm_gaudi2.c`: gaudium_ga_rmsnorm: Gemma4RMSNorm with a weight over the C channels of one row, C any multiple of 128: y = bf16( x (mean_c x^2 + eps)^-1/2 w ) in f32 with one …
- `ga_softcap_gaudi2.c`: gaudium_ga_softcap: the Gemma 4 final logit soft cap. y = bf16( bf16(tanh( bf16(x / cap) )) * cap )      (transformers Gemma4ForCausalLM: logits / cap; tanh; * …
- `ga_softmax_ring_gaudi2.c`: gaudium_ga_softmax_ring: masked softmax of a Gemma 4 SLIDING layer over its K / V ring
- `ga_subsample_gaudi2.c`: ga_subsample: a stage of the Gemma 4 audio encoder's subsampling, a 3 x 3 convolution with a step of two and one position of zeros in front of both axes (a …
- `gdn_batch_coeff_gaudi2.c`: gaudium_gdn_batch_coeff: the batched build of gaudium_gdn_chunk (gdn_chunk_gaudi2.c with -DGDN_BATCHED) with a fast path for C == 64
- `gdn_chunk_gaudi2.c`: gaudium_gdn_chunk: the per-row (independent) coefficient work of the chunked gated delta rule (Idea A, prefill path), one index-space point per (value head h …
- `gdn_chunks_gaudi2.c`: gdn_chunks: what the vector cores do of the recurrence of gdn_grid.h in a prompt tile of whole chunks, between the matrix engines' products. n chunks, T = 64 n …
- `gdn_f32_gaudi2.c`: gaudium_gdn_f32 v3: gated DeltaNet recurrence, one value head per index-space point, T tokens serially, 128x128 fp32 state resident in VLM in a …
- `gdn_f32b_gaudi2.c`: gaudium_gdn_f32b: the committed prompt build of the gated DeltaNet recurrence (gdn_f32v_gaudi2.c, flags = 0) with the state held still for four rows at a time
- `gdn_f32r_gaudi2.c`: gaudium_gdn_f32r: the gated DeltaNet recurrence of a speculative verify step WITHOUT per-row state checkpoints
- `gdn_f32v_gaudi2.c`: gaudium_gdn_f32v: gaudium_gdn_f32 -DSLOT (the gated DeltaNet recurrence of the decode / verify rows, state checkpoint per row) with the two per-row gate …
- `gdn_gate_gaudi2.c`: gaudium_gdn_gate: per-token, per-head gating of the gated delta rule. beta = sigmoid(b)            eg = exp(g),  g = -exp(A_log) * softplus(a + dt_bias)
- `gdn_grid.h`: the vector form of the one definition of the gated DeltaNet recurrence on Direct (kernels gdn_grid*)
- `gdn_grid_gaudi2.c`: gdn_grid: the gated DeltaNet recurrence of gdn_grid.h, in a step of T rows from any position
- `gdn_norm_rows.h`: Reciprocal norms of 16 rows in one vector, the packing of gdn_posta_gaudi2.c (see there), for every kernel that takes them
- `gdn_one_gaudi2.c`: gdn_one: a gated DeltaNet layer between its products, for a step of one row, in one launch
- `gdn_ops.h`: the element functions of the gated DeltaNet kernels around the recurrence, one definition for all of them
- `gdn_post2_gaudi2.c`: DGATE_SIGMOID build (qwen4_exp / Qwen3.8-Flash-Next): the output gate is sigmoid(z) instead of silu(z) = z * sigmoid(z)
- `gdn_post_gaudi2.c`: DGATE_SIGMOID build (qwen4_exp / Qwen3.8-Flash-Next): the output gate is sigmoid(z) instead of silu(z) = z * sigmoid(z)
- `gdn_post_wide_gaudi2.c`: gdn_post for a tile of 64 rows and more: the output norm and gate of two adjacent value heads per point, bit-identical to gdn_post_gaudi2.c
- `gdn_prep2_gaudi2.c`: gaudium_gdn_prep, row-parallel prefill build (selected by flags bit6 in the MME prefill recipes, chunked layout only)
- `gdn_prep_dec_gaudi2.c`: the DECODE / VERIFY build of gaudium_gdn_prep (integration)
- `gdn_prep_gaudi2.c`: gaudium_gdn_prep: depthwise causal conv (kernel 4) + SiLU over the mixed q|k|v projections, with conv state in/out, then per-head l2-norm of q and k (q also …
- `gdn_prepa_gaudi2.c`: gaudium_gdn_prepa: phase A of the row-parallel prefill conv prep as its OWN node, so that one kernel uses one special-function table. gdn_prep2 alternates the …
- `gdn_prepb_gaudi2.c`: gaudium_gdn_prepb: phase B of the prefill conv prep: l2norm of the conv+SiLU output of the 32 q/k blocks, the q scale, the GQA repeat (x3) into the chunked …
- `gdn_relayout_gaudi2.c`: gaudium_gdn_relayout: DeltaNet state between the gdn_f32 kernel's group-interleaved blob {64, 256, HV} and the plain row-major matrix {128(v), 128(c), HV} the …
- `gdn_shape.h`: compile-time shape of the gated-DeltaNet (linear attention) kernels (issue #7)
- `gdn_unit_gaudi2.c`: gaudium_gdn_unit: identity seeds of the seeded Neumann rounds. out0 A, out1 B   f32 {64, 64, HV, NCH}: every 64 x 64 block (head h, chunk j) is the identity …
- `gdn_vcommit_gaudi2.c`: gaudium_gdn_vcommit: the TPC half of a verify step's ONE DeltaNet state update per linear layer (see gdn_vrec_gaudi2.c)
- `gdn_vrec_gaudi2.c`: gaudium_gdn_vrec: the gated delta rule of the VERIFY rows without touching the state
- `gdp_chunks_gaudi2.c`: TPC kernels between MME DenseF32Batch::strict() products for wide GDP prompt tiles
- `gdp_gate_gaudi2.c`: per-token, per-head gating of NemoChonk Gated DeltaProduct (GDP). g[h] = max(-exp(A_log[h]) * softplus(decay_in[h] + dt_bias[h]), lower_bound)   eg[h] = …
- `gdp_grid_gaudi2.c`: exact chunk-16 (48 Householder sub-steps) Gated DeltaProduct recurrence on TPC
- `gdp_post_gaudi2.c`: Mamba2 gated RMSNorm (gate BEFORE norm) with per-head weights for NemoChonk GDP. u[h] = o[h] * silu(z[h])                    (64 channels per head, DV = 64) …
- `gdp_prep_gaudi2.c`: depthwise causal conv (kernel 4, no bias) + SiLU over [Q | K | V], then L2-norm of Q (scaled by 1/sqrt(128)) and K (3 Householder steps), projected onto the …
- `gdp_prep_wide_gaudi2.c`: two-phase single-SFU-LUT-per-kernel wide prompt conv + SiLU + L2-norm + grid projection for NemoChonk GDP (runtime H even, &lt;= 64, T multiple of 16)
- `hc_comb_norm_gaudi2.c`: gaudium_hc_comb_norm: fused hyper-connection write-back + next hyper-connection per-stream RMSNorm in ONE TPC node
- `hc_combine_gaudi2.c`: gaudium_hc_combine: the hyper-connection write-back (qwen4_exp; HF Qwen4ExpTextDecoderLayer: hyper_input + injection)
- `hc_mix_gaudi2.c`: gaudium_hc_mix: the hyper-connection read-out (qwen4_exp; HF Qwen4ExpTextGatedResidual.forward, mixed_input)
- `hc_norm_gaudi2.c`: gaudium_hc_norm: RMSNorm per hyper-connection stream (qwen4_exp / Qwen3.8-Flash-Next; HF Qwen4ExpTextRMSNorm with group_size = HID)
- `ik_argmax.h`: Shared greedy scan
- `ik_argmax_gaudi2.c`: gaudium_ik_argmax: the index of the largest of the first NV values of each column, the LOWEST index among equal maxima: the greedy readout of the Inkling 2 …
- `ik_comb.h`: one block of 128 channels of the routed experts' weighted sum (ik_w4_comb_gaudi2.c and the merged ik_conv build). r_ (float128, declared here) = sum over k &lt; …
- `ik_combine_gaudi2.c`: gaudium_ik_combine: the back end of an Inkling 2 attention layer: merge the chunk partials, add the attention sink, normalise, and gate the result with the …
- `ik_common.h`: shared pieces of the Inkling 2 kernels (ik_*_gaudi2.c)
- `ik_conv_gaudi2.c`: gaudium_ik_conv: the short causal convolution after the attention and after the experts of an Inkling 2 layer, with its residual: y[t] = bf16( ( sum over lag &lt; …
- `ik_dcomb_gaudi2.c`: gaudium_ik_dcomb: the back end of a block-drafter layer's attention: merge the context chunks' partials and the block's, normalise
- `ik_deq_gaudi2.c`: gaudium_ik_deq_{w4,w8}_{gu,dn}: expand one layer's packed routed experts (the code and scale pools gaudium_ik_w{4,8}_{gu,dn} read) into dense BF16 matrices for …
- `ik_dkv_gaudi2.c`: gaudium_ik_dkv: the block drafter's context keys and values of T committed rows, into a layer's state by position: K = rope( bf16( k rsqrt(mean(k^2) + eps) w …
- `ik_dmix_gaudi2.c`: gaudium_ik_dmix: the block drafter's context inputs
- `ik_dqprep_gaudi2.c`: gaudium_ik_dqprep: the block drafter's query, key and value heads of the T block rows (row t at position cursor + t): q, k = rope( bf16( x rsqrt(mean(x^2) + …
- `ik_dsoft_gaudi2.c`: gaudium_ik_dsoft: the softmax numerator of a block-drafter layer over two key sets: the layer's context state and the block's own keys
- `ik_dswiglu_gaudi2.c`: gaudium_ik_dswiglu: the plain SwiGLU of a block-drafter layer: a = bf16( silu(g) u ) in f32 with one rounding
- `ik_gin_gaudi2.c`: gaudium_ik_gin: the input of an Inkling 2 message gate: the layer's state h and the message m of the previous pass over the looped layers, each normalised …
- `ik_kvprep_gaudi2.c`: gaudium_ik_kvprep: the key / value side of an Inkling 2 attention layer for T rows: the short causal convolution over the projected rows, then the key clip or …
- `ik_margmax_gaudi2.c`: gaudium_ik_margmax: the greedy token of one row of the block drafter's head: the arg-max over the first NV ids of z = bf16( base[:, col] + bias + bf ) …
- `ik_mcap_gaudi2.c`: gaudium_ik_mcap: MTP block drafter logits (base[:, col] + bias + bf) -> bf16 + softcap + padding mask {V, 1}
- `ik_mgate_gaudi2.c`: gaudium_ik_mgate: an Inkling 2 message gate
- `ik_mix_gaudi2.c`: gaudium_ik_mix: the block attention residual of an Inkling 2 layer
- `ik_moe_act_gaudi2.c`: gaudium_ik_moe_act: the soft-capped SwiGLU of the Inkling 2 experts in their dense-masked form
- `ik_mstep_gaudi2.c`: gaudium_ik_mstep: one step of the block drafter's recurrent ("Markov") head: raw = bf16( ctxp[:, col] + swp + rb )                     [gate | candidate | …
- `ik_mtp.h`: pieces shared by the kernels of the Inkling 2 block drafter (ik_d*_gaudi2.c, ik_m*_gaudi2.c), after ik_common.h
- `ik_norm_gaudi2.c`: gaudium_ik_norm: the weighted RMS norm of an Inkling 2 layer on an f32 row: y = bf16( x rsqrt(mean(x^2) + eps) w ) in f32 with one rounding
- `ik_parts.h`: Where a head's part of an attention's answer lies, which its value products left. {128, R, B}          a product a head: page and head b, row r at {0, r, b} …
- `ik_qprep_gaudi2.c`: gaudium_ik_qprep: the query side of an Inkling 2 attention layer for T rows. query heads (NH = NKV GQ, 128 channels):  q = bf16( clip( q w_q , thr_q ) ) [ …
- `ik_route_gaudi2.c`: gaudium_ik_route: the Inkling 2 router's top-K selection and weights for T rows
- `ik_route_r_gaudi2.c`: gaudium_ik_route_r: routed Inkling 2 top-K selection and weights for T rows (ascending expert id order). score_e = sigmoid(logit_e);   selection: the K largest …
- `ik_save_gaudi2.c`: gaudium_ik_save: the rows of a pass into a short ring by position, so that the short causal convolutions of an Inkling 2 layer read the rows before a pass from …
- `ik_softcap_gaudi2.c`: gaudium_ik_softcap: logit soft cap + padding-tail masking (-MAX bf16 = 0xFF7F for v >= NV) on a 128-lane grid. y = bf16( bf16(tanh( bf16(x / cap) )) * cap ) …
- `ik_softmax_gaudi2.c`: gaudium_ik_softmax: the masked softmax numerator of an Inkling 2 attention layer over its K / V ring or its chunked cache, with the layer's relative-position …
- `ik_w4_comb_gaudi2.c`: gaudium_ik_w4_comb: weighted sum of the K routed expert outputs into BF16 {H, T} in ascending k (= expert id) order
- `ik_w4_mv_body.h`: row-group body of ik_w4_mv_gaudi2.c instantiated for N = 1..4 rows
- `ik_w4_mv_gaudi2.c`: gaudium_ik_w4_gu / _dn / _w8_gu / _w8_dn: Inkling 2 routed expert MV kernels (block-16 NVFP4 or block-32 W8)
- `ik_w4_plan_gaudi2.c`: gaudium_ik_w4_plan: routed-expert dispatch plan when all experts reside on-card (no slot_of / dev)
- `ik_w4_q8_gaudi2.c`: gaudium_ik_w4_q8 / gaudium_ik_w8_q8: Inkling 2 routed expert input quantization to symmetric int8
- `ik_whole.h`: The points of a box of gaudium_ik_softmax (-DHEADS) that lie in the chunks 0 .. whole - 1, where point pp = (row G + g) nch + ch
- `image_attention_gaudi2.c`: F32 q,out {4096,N}, k,v {4096,K}, I32 end {N}
- `image_common.h`: The flow transformer keeps natural-order F32 rows between projections
- `image_heads_gaudi2.c`: Per-head RMSNorm followed by adjacent-pair RoPE
- `image_join_gaudi2.c`: The projection following attention takes one F32 row per token
- `image_mix_gaudi2.c`: Time embedding SiLU, MLP SiLU(gate) * up or Euler latent update
- `image_pack_gaudi2.c`: One item converts a complete F32 row for the BF16 or FP8 MME
- `image_restore_gaudi2.c`: Restore natural F32 channel order and multiply by row and channel scales
- `image_split_gaudi2.c`: Token-major F32 Q,K,V -> head-major BF16 for the two matrix products
- `image_stream_gaudi2.c`: F32 {4096,N} x,y,out and {4096} mod
- `kv_commit_gaudi2.c`: gaudium_kv_commit: move the accepted rows of the previous step's fresh window into the big (chunked) KV cache of the MTP layer
- `lbf16_4e_asm_pf_gaudi2.s`: LBF16-4E v7, Gaudi 2
- `lbf16_tile_join_gaudi2.c`: gaudium_lbf16_tile_join: reassemble contiguous PerTile MME BF16 outputs `src [128, (M * N) / 128]` (tile k of width w_k laid out row-major as `[w_k, M]` at …
- `mg_attn_gate_batch_gaudi2.c`: gaudium_mg_attn_gate_batch: Per-lane batched Muse Glimmer attention output un-grouping + sigmoid gating
- `mg_attn_gate_f32_gaudi2.c`: gaudium_mg_attn_gate_f32: Muse Glimmer attention output un-grouping + sigmoid(gate_proj) gating directly from deinterleaved F32 online-softmax accumulator …
- `mg_attn_gate_fp8_gaudi2.c`: gaudium_mg_attn_gate_fp8: Muse Glimmer attention output un-grouping + sigmoid(gate_proj) gating with an FP8-143 output for the FP8 o_proj of the Direct-SCAL …
- `mg_attn_gate_gaudi2.c`: gaudium_mg_attn_gate: Muse Glimmer attention output un-grouping + sigmoid(gate_proj) gating
- `mg_attn_prep_batch_gaudi2.c`: gaudium_mg_attn_prep_batch: Per-lane batched Muse Glimmer Q/K weightless RMSNorm, Q * qk_scale_factor (3.87), conditional half-split RoPE (sliding layers only …
- `mg_attn_prep_gaudi2.c`: gaudium_mg_attn_prep: Muse Glimmer Q/K weightless RMSNorm, Q * qk_scale_factor (3.87), conditional half-split RoPE (sliding layers only; NoPE when use_rope == …
- `mg_copy_gaudi2.c`: gaudium_mg_copy: plain BF16 copy {C, T} -> {C, T} (hidden-state taps and other span-to-span moves)
- `mg_embed_gaudi2.c`: gaudium_mg_embed: Muse Glimmer token embedding lookup + weightless RMSNorm
- `mg_kv_stage_gaudi2.c`: gaudium_mg_kv_stage: Stage one 16,384-key global KV chunk (K + two 8,192-key V halves) and its 64-element i32 chunk_start vector into shared staging buffers so …
- `mg_logit_softcap_gaudi2.c`: gaudium_mg_logit_softcap: Muse Glimmer output_multiplier + Gemma-style tanh softcap
- `mg_norm.h`: Row RMS scale and the normalising pass of the Muse Glimmer norm kernels (mg_rmsnorm, mg_post_norm_add, mg_rmsnorm_fp8, mg_resnorm). s = rsqrt(mean(f32(x)^2) + …
- `mg_online_accum_gaudi2.c`: gaudium_mg_online_accum: FlashAttention-2 normalized online merge of one 16384-key chunk's two 8192-key UNNORMALIZED BF16 PV halves (pv0 + pv1 = lc * O_chunk) …
- `mg_online_softmax_gaudi2.c`: gaudium_mg_online_softmax: Muse Glimmer chunked causal online-softmax over a 16384-key chunk
- `mg_post_norm_add_gaudi2.c`: gaudium_mg_post_norm_add: Muse Glimmer centered post-sublayer RMSNorm + residual add
- `mg_pv_reduce_gaudi2.c`: gaudium_mg_pv_reduce: sum the BF16 partial outputs of the K-chunked attention values product (mg Dense::attn_values tiles) into the BF16 attention output
- `mg_repack_a_gaudi2.c`: gaudium_mg_repack_a: split the attention probabilities into contiguous per-tile A matrices for the K-chunked values product
- `mg_rmsnorm_fp8_gaudi2.c`: gaudium_mg_rmsnorm_fp8: Muse Glimmer centered (1 + w) layer RMSNorm with an FP8-143 output for the FP8 dense projections of the Direct-SCAL engine
- `mg_rmsnorm_gaudi2.c`: gaudium_mg_rmsnorm: Muse Glimmer RMSNorm (centered (1+w) for layer norms when plus1=1; plain w for final norm when plus1=0). y = bf16( f32(x) * …
- `mg_sigmoid.h`: Sigmoid of a BF16 vector in F32, shared by the Inkling 2 gate, merge and activation kernels
- `mg_softmax_batch_gaudi2.c`: gaudium_mg_softmax_batch: Per-lane batched causal + optional sliding-window softmax over KV_LEN &lt;= 8192
- `mg_softmax_gaudi2.c`: gaudium_mg_softmax: Muse Glimmer causal + optional sliding-window softmax over KV_LEN &lt;= 32768
- `mg_swa_stage_gaudi2.c`: gaudium_mg_swa_stage: copy one SWA layer's K and V caches ({128, 2560, 2} bf16 each) into shared staging buffers so all 39 SWA layers share prefill attention …
- `mg_swiglu_gaudi2.c`: gaudium_mg_swiglu: the activation of the Muse Glimmer MLP (and of its drafter's), silu(gate) * up. out = bf16( bf16(silu(g)) up ) …
- `moe_act_gaudi2.c`: gaudium_moe_act: the routed SwiGLU activation of a MoE layer in its DENSE-MASKED form (issue #8)
- `moe_ar_expand_gaudi2.c`: gaudium_moe_ar_expand / gaudium_moe_ar_expandd: mixed-precision AutoRound sub-4-bit (2/3/4-bit) routed MoE expert expansion into BF16 scratch or hot BF16 slots …
- `moe_expand_gaudi2.c`: gaudium_moe_expand: the routed experts a pass reads, expanded from the layer's packed expert store into BF16 matrices (the packed expert tier …
- `moe_hot_gaudi2.c`: gaudium_moe_hot: the BF16 slots of a packed layer's hot experts (the packed expert tier, gaudium/src/engine/moe_pack.rs)
- `moe_idx_gaudi2.c`: Direct 24-TPC indexed routed-MoE matvec kernels for low-batch decode and speculative verify (T = 1..32)
- `moe_mme_dq_gaudi2.c`: gaudium_moe_mdq13 / gaudium_moe_mdq2: dequantise slots of a W4L / W8 expert pool to bf16 for the MME prefill path
- `moe_mme_gc_gaudi2.c`: The row movers of the MME prefill path
- `moe_mme_sw_gaudi2.c`: gaudium_moe_mswiglu: SwiGLU of the MME prefill path's gate+up GEMM output
- `moe_pack_ids_gaudi2.c`: gaudium_moe_pack_ids: which experts a pass over a packed layer expands, each once, and where each assignment then finds its expert (the packed expert tier …
- `moe_route_gaudi2.c`: gaudium_moe_route: the MoE router's top-K selection and weights for T rows (issue #8)
- `moe_slot_gate_gaudi2.c`: gaudium_moe_slot_gate: the slot gate of a routed-expert layer whose experts do not all live on the card (the expert slot cache, gaudium/src/engine/moe_slots.rs)
- `moe_w4_comb_gaudi2.c`: gaudium_moe_combine: out bf16 {H, T} = bf16_rne(add + sum over k = 0 .
- `moe_w4_common.h`: shared pieces of the W4L / W8 routed-expert kernels (moe_w4_*_gaudi2.c)
- `moe_w4_gate_gaudi2.c`: gaudium_moe_gate: the device-side miss gate of a hybrid routed-expert layer in a decode step (expert cache)
- `moe_w4_mv_body.h`: the row-group body of moe_w4_mv_gaudi2.c, instantiated for N = 1..4 rows (included once per N; tpc-clang 2.7.33 crashes on a template here, signal 11)
- `moe_w4_mv_gaudi2.c`: gaudium_moe_gu / gaudium_moe_dn: routed-expert matrix-vector products on W4L (4-bit codes + 16-level table) or W8 (int8) slot pools, experts selected on the …
- `moe_w4_plan_gaudi2.c`: gaudium_moe_plan: the work list of one routed-expert call
- `moe_w4_q8_gaudi2.c`: gaudium_moe_q8: the MoE block input quantised for the int8 expert MACs
- `moe_wave_gaudi2.c`: On-card Wave MME routed-MoE planner, gather/quant, fused SwiGLU, and combine kernels for G2CF_MME_INDIRECT_V1 and V2
- `mtp_topk_gaudi2.c`: gaudium_mtp_topk1 / gaudium_mtp_topk2 (port of feature/dflash2 df_topk with K = KTOP, default 4): top-KTOP (value, index) per row of the drafter's bf16 logits …
- `mxfp4_common.h`: shared bit-exact MXFP4 (E2M1 + UE8M0) decode and NemoChonk clamped squared-ReLU
- `mxfp4_deq_gaudi2.c`: gaudium_mxfp4_deq / gaudium_mxfp4_deq_sel: bit-exact MXFP4 unpack from packed tiled HBM pools into dense BLayout::Kn BF16 matrices for MME / CompactTrain
- `mxfp4_deq_live_gaudi2.c`: dead-channel-compacted MXFP4 unpack from variable-width tiled HBM pools into dense BLayout::Kn BF16 weight banks for MME / CompactTrain
- `mxfp4_mv_body.h`: row-group body of mxfp4_mv_gaudi2.c instantiated for NR = 1..2 rows
- `mxfp4_mv_gaudi2.c`: gaudium_mxfp4_mv_w1 / gaudium_mxfp4_mv_w2: direct TPC MXFP4 x BF16 routed-expert GEMV on packed HBM pools
- `nc_fp8_descale_multi_gaudi2.c`: clean-room zero-SFU Large-VLM multi-output FP8 GEMM output descalers (`pair` for 2 sibling projections, `triple` for 3 sibling projections) sharing one per-row …
- `nc_fp8_ffn_fused_gaudi2.c`: clean-room zero-SFU fused FP8 FFN activation kernel (`descale + clamped ReLU^2 + dynamic per-row FP8-143 quantization`) for Dense MLP (`w1 -> w2`) and Shared …
- `nc_fp8_gaudi2.c`: gaudium_nc_fp8: NemoChonk Dense-FP8 wide-residual & clamped-ReLU2 kernels using Gaudi 2 fp8_143 (bias 7, max finite +-240.0) with dynamic per-row upward …
- `nc_fp8_quant_gaudi2.c`: clean-room Gaudi 2 dynamic per-row BF16 -> FP8-E4M3-143 quantizer and single-pass FP8 GEMM output descaler matching Gaudium's nc_wres_read_norm_fp8 …
- `nc_relu2_gaudi2.c`: gaudium_nc_relu2 / gaudium_nc_relu2_p2: NemoChonk clamped squared-ReLU activation on dense shared / MME expert tensors. y = bf16_rne(relu(clamp_scale * …
- `nc_route_gaudi2.c`: gaudium_nc_route / gaudium_nc_route_p: NemoChonk top-K sigmoid router with load-balancing bias
- `nc_wave_plan_gaudi2.c`: gaudium_nc_wave_{plan,count,sum,place}: on-card wave-packed expert router & CompactTrain route-word publisher for unified MXFP4 MoE across all widths T = …
- `nc_wres_fused_gaudi2.c`: fused wide-residual write + next read(s) + RMSNorm(s) in a single pass over the S residual streams (S = 3, any S &lt;= 8; H multiple of 128, up to 8192)
- `nc_wres_gaudi2.c`: gaudium_nc_wres_{init,read_norm,write,write2}: NemoChonk S-stream wide residual operations (S = 3, any S &lt;= 8)
- `nemo_commit_gaudi2.c`: Copy a contiguous range of opaque rows
- `next_ids_gaudi2.c`: gaudium_next_ids: assemble the next verify step's ids on the device
- `pld_scan_gaudi2.c`: gaudium_pld_scan: prompt-lookup n-gram search on the device, part 1 of 2 (index space NM members, scalar code)
- `pld_scanx_gaudi2.c`: gaudium_pld_scanx: prompt-lookup search on the device with a longer match and a movable key end, part 1 of 2 (index space NM members, scalar code)
- `pld_tail_gaudi2.c`: gaudium_pld_tail: prompt-lookup rows, part 2 of 2 (one member)
- `pld_tailx_gaudi2.c`: gaudium_pld_tailx: prompt-lookup rows, part 2 of 2 (one member), for gaudium_pld_scanx
- `ple_conv_gaudi2.c`: gaudium_ple_conv: the n-gram embedding's dilated causal depthwise conv and the residual update (qwen4_exp; HF Qwen4ExpTextPLELayer._short_conv: Conv1d(groups = …
- `ple_gate_gaudi2.c`: gaudium_ple_gate: the n-gram embedding's stream gate (qwen4_exp; HF Qwen4ExpTextPLELayer.forward, gate and gated_value)
- `ple_gather_gaudi2.c`: One work item copies one packed BF16 head
- `ple_sync_gaudi2.c`: gaudium_ple_sync: the device-side gate of the n-gram (PLE) rows of a decode step (qwen4_exp)
- `qsa_flat_softmax_gaudi2.c`: gaudium_qsa_flat_softmax: the softmax of prompt rows over the first positions of the cache where they lie, in one piece
- `qsa_flat_values_gaudi2.c`: gaudium_qsa_flat_values: the first positions of a layer's V cache with every K/V head in one piece, so that one matrix product adds a row's values over all of …
- `qsa_gather_gaudi2.c`: gaudium_qsa_gather: gathered sparse attention core of QSA (Qwen3.8-Flash-Next), step 1 of 4: copy each query row's attended keys / values (its selected 4-token …
- `qsa_near_gaudi2.c`: The copy of QSA's gathered attention for a step of few rows (gaudium_qsa_gather puts every row's picked blocks one behind the other, keys and values alike)
- `qsa_pack_gaudi2.c`: gaudium_qsa_pack: where the softmax of prompt rows (gaudium_qsa_flat_softmax -DPACKED) puts the scores a row picked, so that it takes the exponential of few …
- `qsa_prep_gaudi2.c`: gaudium_qsa_prep: QSA indexer front end (Qwen3.8-Flash-Next)
- `qsa_score_gaudi2.c`: gaudium_qsa_score: QSA block scores of each query row
- `qsa_select_gaudi2.c`: gaudium_qsa_select: exact top-K block selection of each query row -> the softmax's mask words
- `qsa_sp_out_gaudi2.c`: gaudium_qsa_sp_out: gathered sparse attention core of QSA, step 4 of 4: normalise the PV partials and lay them out as the chunk core's combine output (what …
- `qsa_sp_softmax_gaudi2.c`: gaudium_qsa_sp_softmax: gathered sparse attention core of QSA, step 3 of 4: the softmax over each row's gathered slots (gaudium_qsa_gather) with per-row …
- `qsa_sum.h`: The sum of a row's exponentials that does not depend on their order, for the rows whose attention does not depend on where its positions lie …
- `resnorm_gaudi2.c`: gaudium_resnorm: the end of a half layer with a norm on its output, and the norm the next half starts with, in one pass over rows. sum = bf16( res + bf16( x …
- `rmw_add_gaudi2.c`: gaudium_rmw_add: probe of ST_TNSR with RMW (fabric-side read-modify-write accumulate into an RMW section). inputs x, b; output y (must live in a Synapse RMW …
- `samp_block_noise.h`: A 1024-logit block uses 16 vectors (4 KiB)
- `samp_gaudi2.c`: Gaudium on-card sampler (Gumbel-max over an exactly searched top-k / top-p / min-p support)
- `samp_noise.h`: the on-card sampler's position-keyed Gumbel noise and its exp / log polynomials, shared by the sampler kernels (samp_gaudi2.c) and DSpine's coupled walk …
- `sel_gaudi2.c`: gaudium_sel: out[j] = tok[0, idx[0] + j] for j &lt; M (M = size of out)
- `sigmoid_lut.h`: Sigmoid and SiLU of BF16 vectors from the function tables, shared by the Muse Glimmer activation, attention-gate and attention-output kernels. (mg_sigmoid.h …
- `softmax_rows.h`: Several rows of a masked softmax side by side, over pieces of 128 keys: their loads, reductions and exp chains overlap, so no row waits alone for its scores or …
- `steer_gaudi2.c`: gaudium_steer: one direction projected out of each row of C channels, C any multiple of 128 (docs/steering.md): y = bf16( x - dose (x . r) r ) in f32 with one …
- `tree_cand_gaudi2.c`: gaudium_tree_cand: the candidate table for the NEXT step's tree, from this step's MTP passes (qwen35 drafting)
- `tree_ids_gaudi2.c`: gaudium_tree_ids: the verify ids of a static tree shape from the candidate table the previous step wrote
- `tree_plan_gaudi2.c`: gaudium_tree_plan: plan this step's draft tree on the device from the drafter's own probabilities
- `v2_act_ops_gaudi2.c`: 2-row BF16-exact FP8-143 activation split, single-pass table-free VLM clamped ReLU^2 + 2-row FP8 split, and hoisted fixed-order 2-row expert combine with exact …
- `v2_copy_fp8_gaudi2.c`: vector HBM -> SRAM/HBM bank copy for opt-in pre-unpacked FP8-143 V2 Pass 4b experts, driven by the exact same compact 4-word slot_meta {4, N_slots} as …
- `v2_mxfp4_deq_fp8_gaudi2.c`: 3-VPU-op MXFP4 -> Gaudi 2 FP8-143 (bias 7) unpack directly into SRAM/HBM BLayout::Kn buffers for MME FP8-143 GEMM, driven by compact 4-word per-slot metadata
- `v2_route_plan_gaudi2.c`: device-side ascending-ID expert router & compact 4-word slot_meta planner for V2 FP8-143 SRAM-B living-row MoE across all widths T = 1..=4,096 (zero host …
- `vit_adapter_act_gaudi2.c`: vit_adapter_act: adapter activation/cast between dense projections: o = act(y + b)
- `vit_common.h`: Shared pieces of the vision encoder kernels (engine/direct_vit)
- `vit_gated_gelu_gaudi2.c`: vit_gated_gelu: the gated activation between two projections:   o = gelu_tanh(g) u,   gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))
- `vit_gated_silu_gaudi2.c`: vit_gated_silu: SwiGLU activation between two projections:   o = silu(g) u,   silu(x) = x / (1 + exp(-x))
- `vit_gelu_gaudi2.c`: vit_gelu: the activation between two projections, with the first one's bias:   o = gelu(y + b)
- `vit_heads_gaudi2.c`: vit_heads: one projection of a vision encoder layer (queries, keys or values) split into heads, one dense matrix a head
- `vit_join_gaudi2.c`: vit_join: the heads' f32 results side by side, as the two parts the projection behind them reads (vit_parts.h)
- `vit_normheads_gaudi2.c`: vit_normheads: one projection of a vision encoder layer (queries, keys or values) split into heads like vit_heads, for layers that norm every head's row:   o = …
- `vit_parts.h`: What the vision encoder kernels (engine/direct_vit) read from a matrix product and hand to the next one
- `vit_residual_gaudi2.c`: vit_residual: a sublayer's output added to the residual stream, and the LayerNorm the next sublayer reads. x' = x + (y + yb),   h = (x' - mean x') / sqrt(var …
- `vit_rms_residual_gaudi2.c`: vit_rms_residual: pre-RMSNorm residual update without post-norm or bias (Mistral/Pixtral vision layers). x' = x + y,   h = rms(x') g2,   rms(v) = v / …
- `vit_sandwich_gaudi2.c`: vit_sandwich: a sublayer's output normed and added to the residual stream, and the norm the next sublayer reads. x' = x + rms(y) g1,   h = rms(x') g2,   rms(v) …
- `vit_softmax_gaudi2.c`: vit_softmax: attention weights of a vision encoder
- `vit_softmax_wide_gaudi2.c`: vit_softmax_wide: attention weights of a vision encoder supporting up to 16,384 keys (1540x1540 @ patch 14 = 12,100)
- `vtest_bf16_gaudi2.c`: gaudium_vtest_bf16: lane order of the bf16&lt;->f32 conversions
- `vtest_f32_gaudi2.c`: gaudium_vtest_f32: empirical semantics of SHUFFLE and MOV_DUAL_GROUP_ALL on f32 vectors. in: x {64} ; out: y {64, 6}:  row0 = shuffle(x, PAT(p=5)) ; row1 = …
- `vtest_f8_gaudi2.c`: gaudium_vtest_f32 with the vtest_f8 ELF: lane order and rounding of the Gaudi 2 f32 -> fp8 conversions the FP8 KV cache uses. in: x f32 {64, 4} (four float64 …
- `wh256.h`: in-register 256-point orthonormal Rademacher + Fast Walsh-Hadamard Transform (H_256 D) for Gaudi 2 TPC-C (`--kv-cache k8v4`, issue #292)
- `zero_gaudi2.c`: gaudium_zero: out0 f32 {64, R} := 0: the per-request reset of the engine's state block on the 24 TPCs. synMemsetD32Async ran at ~62 GB/s (one DMA engine: 444 …

## Our firmware for the NIC cores

### `firmware/nic-core/`

- `build.sh`: Build the Gaudium NIC-core firmware image with the public ARC GNU toolchain

### `firmware/nic-core/check/`

- `gen_gdb.py`: gen_gdb.py &lt;plain disassembly> &lt;scenario file>: writes a gdb script (stdout) that runs the NIC-core firmware under QEMU's ARCv2 model with the same scenario …
- `gen_scenario.py`: gen_scenario.py &lt;radar|probes|watchdog|recorder|patcher|observer|idle> > scenario_&lt;name>.txt
- `run_fwcheck.sh`: run_fwcheck.sh &lt;scenario file> [elf]: runs ArcFwCheck in headless Ghidra's p-code emulator on the firmware ELF
- `run_simcheck.sh`: run_simcheck.sh &lt;scenario file>: the scenario the Ghidra check runs, under QEMU's ARCv2 model driven by gdb

### `firmware/nic-core/fw/`

- `crt0.S`: Gaudium NIC-core firmware start file: vector table, reset code, fault handler, data-cache flush
- `main.c`: Gaudium NIC-core firmware: boot, the runtime's start handshake, the mailbox and the workers
- `nicfw.h`: Gaudium NIC-core firmware: the layout the image and the engine share
- `pack.py`: Pack the firmware's HBM image into the engine-image container the runtime library loads

## Browser code

### `ui/`

- `sw-reset.js`: Served at /sw.js while "/" is the Gaudium UI: clears any stale service worker cached from an older UI so the current Gaudium page always loads fresh

### `ui/e2e/`

- `a2ui.mjs`: Interactive interfaces (A2UI) in the real page: a scripted reply holds an interface with every component, which is filled in, sent back and updated; then a …
- `browser.mjs`: A headless Chromium driven over the DevTools protocol on a pipe, for the end-to-end checks beside this file (no extra packages)
- `observatory.mjs`: Runs inside the browser via the existing DevTools pipe
- `recorder.mjs`: The Web UI's microphone, end to end: a real headless browser records a speech clip, the page converts and sends it, and a served audio model answers
- `run.mjs`: End-to-end checks of the Web UI in a real headless browser against the real server, with no card
- `setup.mjs`: The Engine & Model screen in a real headless browser against a small stand-in server: slow loads, loads that somebody else starts, a server that goes away …

### `ui/js/`

- `app.js`: The application: state, the send / stream / tool loop, branches, conversations, the Gaudium event stream, shortcuts
- `images.js`: The image page: its form, the request and the picture it shows
- `main.js`: Starts the chat page

### `ui/js/lib/`

- `a2ui.js`: A2UI 1.0 (agent-to-user-interface) on the client: finding the model's interface blocks in a reply, checking and applying their messages to surfaces, data …
- `a2ui_functions.js`: The evaluation half of A2UI 1.0 (lib/a2ui.js holds the messages and surfaces): JSON Pointers and the data model, dynamic values, the basic catalog's functions …
- `api.js`: The server API: OpenAI-compatible endpoints and Gaudium extensions
- `attachments.js`: Files the user attaches: images (sent to the vision tower), animated images and video files (sent as a video: models with video input), text files (sent as …
- `audio.js`: Audio clips for a model with audio input (/props modalities.audio)
- `card.js`: The card queue as the engine record tells it (no DOM; tested in ui/test/card.test.mjs)
- `context.js`: Context use: the ring around the send button, the projection that triggers automatic compaction, and the fallback estimates
- `db.js`: Conversations in the browser (IndexedDB "gaudium-ui"): "convs" holds the list (title, times, search text), "trees" the message tree of each
- `dfusion.js`: The words and numbers of the DFusion panel (no DOM)
- `drafts.js`: Draft tokens: how many tokens the model's drafter guesses ahead in a step (the request field gaudium_draft_tokens, docs/server.md 7.4)
- `formats.js`: What a model is loaded in, as the server describes it (`load_options`)
- `ghost.js`: Ghost drafts (gaudium --ghost-drafts; docs/ghost-drafts.md): what the server offers, what a request asks for, and the state the reply draws
- `images.js`: One image request to the server, with its progress
- `insight.js`: Readouts of the features on the card's NIC cores (docs/context-radar.md): what the server offers, what a request asks for, and the state the panels draw
- `markdown.js`: Markdown -> sanitized HTML: marked (GFM), DOMPurify, KaTeX for $…$ / $$…$$ / \(…\) / \[…\], highlight.js for code
- `mcp.js`: A small MCP client in the browser: the browser talks to MCP servers and runs the tool loop
- `media.js`: Moving pictures: what an animated image file holds (read from its bytes, no decoding), which frames of a video file the browser extracts for the model, and how …
- `methods.js`: Which drafting methods the page offers, and what a request asks for
- `migrate.js`: Stored-conversation schema and its migrations (IndexedDB "gaudium-ui" and the export files)
- `model.js`: What the model is, and the optional sections of one request (docs/server.md 7.8)
- `net.js`: Every request of the page to its own server goes through `request`: one place says what a failure means, in plain words (no DOM; tested in ui/test/net.test.mjs)
- `oldpage.js`: A page left open over an update of the server keeps running its old code
- `options.js`: The settings of a reply, as the panel shows them (Settings, Replies): one entry per setting with its group, plain words and the range the server takes
- `pcm-capture.worklet.js`: The microphone's samples, as they arrive (an AudioWorklet: runs on the audio thread)
- `profile.js`: What the readout says about the card's memory traffic and the time of a step, from the `profile` block of a live record (docs/profiling.md)
- `settings.js`: UI settings, kept in localStorage (per browser)
- `setup.js`: The choices of the model screen: which models, contexts and features can be loaded
- `setupjob.js`: What the button of the model screen starts: it changes the configuration if that is asked, loads the model and follows it to its end
- `stats.js`: Live and per-message numbers from the stream's own timings (timings_per_token) and the engine's final details
- `steer.js`: Activation steering (docs/steering.md): the patch the server offers for a model, the readings a reply's stream carries, and the numbers the Dimmer's cards show
- `stream.js`: Server-sent events and the chat-completion chunk reducer
- `tex.js`: TeX that models write but KaTeX cannot parse, rewritten to the nearest form it can (no DOM)
- `tree.js`: The conversation tree: every edit or regenerate adds a sibling branch; `active` on a node picks the child shown
- `xray.js`: Pure (no DOM) calculations for Brain Scan X-Ray mode: Shannon entropy (bits) and alternate branch ordering from #144 per-token logprobs Click-to-fork prefix …

### `ui/js/observatory/`

- `analysis.js`: The numbers beside the observatory's picture
- `app.js`: The observatory page: playback, controls and the live connection
- `chip.js`: Which parts of the card a recorded step used
- `fallback.js`: Draws the observatory on a flat canvas where WebGL is missing
- `geometry.js`: Where every part of the card stands in the observatory
- `gpu.js`: Draws the observatory with WebGL
- `icons.js`: The observatory's icons
- `inspector.js`: The observatory's detail panel for the part a reader picked
- `scene.js`: The observatory's stage: camera, picking and the choice of the drawing code
- `shaders.js`: The observatory's WebGL shaders
- `source.js`: Where the observatory's records come from: the live server or a file
- `timeline.js`: The observatory's time axis
- `trace.js`: Reads and checks the observatory's records

### `ui/js/ui/`

- `a2ui.js`: A2UI 1.0 surfaces drawn with the page's own components (the basic catalog)
- `composer.js`: The message box: text, attachments (button, paste, drop), microphone recording (models with audio input), thinking / effort method, send and stop, and the …
- `dfusion.js`: The DFusion panel of the model screen
- `dialogs.js`: Dialogs: settings (incl. MCP servers), the engine and model, keyboard shortcuts, confirmation, the API key
- `drafts.js`: The "draft tokens" control of the message box and of the settings (lib/drafts.js)
- `fields.js`: The form parts that the dialogs share: a labelled field and a row of exclusive buttons
- `follow.js`: Follow the bottom of a scrolling box while it grows (a streaming reply, the live reasoning): stay pinned while the reader is at the bottom, let go as soon as …
- `formats.js`: The rows of the model screen for what is loaded: weights, cache, drafter and their formats
- `h.js`: Preact + htm: components are plain functions returning html`...` (no build step, no JSX)
- `icons.js`: Inline icons (24-unit stroke paths), so the bundle needs no icon font
- `insight.js`: The panels of the NIC-core features, beside the chat (docs/context-radar.md)
- `message.js`: One message: the user's bubble, or the assistant's turn (reasoning, answer, tool calls, the readout, actions, branches)
- `oldpage.js`: The notice of a page that is older than the one the server has now (lib/oldpage.js)
- `options.js`: The settings of a reply (Settings, Replies): the groups of lib/options.js, a mark at each value that differs from the default, and one button that puts them …
- `readout.js`: The engine readout: what only Gaudium can show, live while a reply streams and kept with the message afterwards
- `setup.js`: The model screen: pick a model, its formats and features, and load it
- `sidebar.js`: The conversations rail: new chat, search, the list (grouped by age), rename / delete, import / export, links
- `steer.js`: The cards of activation steering in the insights column (docs/steering.md): the Dimmer's control, the reply's verdict, the layer-by-token map and the token …
- `xray.js`: Brain Scan X-Ray views: Shannon-entropy token shading, hover alternate-branch popover, click-to-fork trigger, and MoE expert routing overlay

## Terminal client

### `cli/gaudium_cli/`

- `__init__.py`: Gaudium's interactive terminal client
- `__main__.py`: Runs the terminal client as `python -m gaudium_cli`
- `activity.py`: Keep the interactive footer current even when the HTTP stream is silent
- `app.py`: Entry points for interactive and one-shot Gaudium chat
- `composer.py`: Turn bracketed file drops into attachment events before submitting the prompt
- `display.py`: Terminal output for a single completion and inline attachment previews
- `extensions.py`: Local Markdown skills and Streamable HTTP tools through Gaudium's MCP proxy
- `images.py`: Read local image attachments and recognize terminal path drops
- `lsp.py`: Lazy workspace language servers and versioned push/pull diagnostics over stdio
- `modes.py`: Execution modes selected by the terminal user for the current process
- `session_state.py`: Encode and restore the conversation data owned by one terminal session
- `sessions.py`: Private local chat sessions
- `settings.py`: User preferences shared by terminal sessions
- `sidebar.py`: Keep session information alongside the native terminal transcript
- `tasks.py`: A shared checklist for the model's function calls and the terminal's /todo command
- `toolbox.py`: Route model calls to the same checklist, workspace and MCP tools shown in the UI
- `transport.py`: HTTP client for Gaudium's model, capability, and streamed chat endpoints
- `turn.py`: Accumulate one user's chat turn and continue confirmed MCP calls
- `workspace.py`: Review local UTF-8 file changes before applying them to the selected workspace

## Tuning, quality and measurement tools

### `gaudium/src/engine/`

- `rapid_family.rs`: Single-device Direct experiments

### `gaudium/src/engine/rapid/`

- `group.rs`: Card-free validation for a single ordered set of workers and the evidence they return
- `live.rs`: Open-ended Unix-socket live Rapid session for real-time single-candidate screening
- `mod.rs`: The Rapid runner of the NemoChonk models: a resident load that replays candidate programs
- `overlay.rs`: The candidate's programs that are on the card beside the load's own
- `plan.rs`: Portable, card-free decisions shared by the experiment runner and host tests
- `program.rs`: A candidate program in place of the served one, and the record of what ran
- `rank.rs`: Per-card operations run on the existing worker thread between commands
- `replay.rs`: Coordinator for the native per-card workers

### `tools/`

- `card_share_stress.py`: Stress test of card sharing (docs/card-sharing.md): several agents and a chat server share one fake device through the real card-queue tool
- `dump_compare.py`: Compare two step dumps tensor by tensor: a reference (the graph-compiler path's `GAUDIUM_IK_DUMP`) against a Direct one (`--ik2-direct-batch --dump`, which …
- `flight_recorder.py`: Reads a Gaudium flight-recorder file (`gaudium --flight-recorder <file> ...`)
- `lanes_check.py`: Parallel HTTP check of a Gaudium server's lanes (`--parallel N`)
- `park_bench.py`: Replay multi-turn chats against a Gaudium server and record what the client saw
- `rapid`: Experiment with multiple Direct programs on one resident model
- `step_ahead_check.py`: Token identity of the enqueue-ahead K=0 loop against the plain loop, for the requests that a step queued behind another could disturb …

### `tools/api_check/`

- `anthropic_sdk_check.py`: The official Anthropic Python SDK against the server's Messages API, with no card
- `claude_code_check.sh`: Claude Code as a client of the server's Messages API, with no card
- `hf_tokenizer_check.py`: The engine's tokenizer against the Hugging Face `tokenizers` library, with no card
- `make_video_clips.py`: Make the small video files and the picture for `request_features.py --videos` (docs/api-checks.md)
- `mock_server.py`: Starting and stopping card-free `gaudium --serve --mock-engine` servers for the client checks
- `openai_responses_check.py`: The official OpenAI Python SDK against the server's Responses API, with no card
- `request_features.py`: Check over HTTP that every request feature works on one served model (docs/api-checks.md)

### `tools/bench/`

- `bench.py`: Gaudium bench client: one JSONL record per timed run, in the format of docs/bench.md
- `compare.py`: Summarise and compare bench records (tools/bench/bench.py, docs/bench.md)
- `direct_prefill.py`: Screen a Direct DSpine change and qualify survivors on long synthetic prompts
- `eos_queue.py`: Matched pairs of streaming requests for the Qwen EOS scheduling experiment
- `host_gap.py`: Streaming runs for the host-gap baseline (docs/measurements/host-gap/README.md)
- `host_gap_report.py`: Summarises a host-gap baseline run (docs/measurements/host-gap/README.md)
- `live_lanes.py`: Check engine JSONL records against independent streaming client intervals
- `needle.py`: Run a reproducible Qwen4 needle grid, or replay its chat fixtures
- `q4_direct_pair.py`: Check completed Qwen4 Direct-SCAL logs in ABBA or ABBA BAAB order
- `q4_direct_profile.py`: Check and summarize consecutive Qwen4 K=0 decode rows from --profile-steps

### `tools/gate/`

- `gate.py`: Regression gate: token identity of the served methods, on the card, run by hand (docs/gate.md)

### `tools/pdf/`

- `core14_metrics.py`: Writes third_party/pdf-core14-metrics/metrics.rs: the advance widths of the 14 standard PDF fonts and the built-in encodings of Symbol and ZapfDingbats, for …

### `tools/quality/`

- `bar.py`: Does a weight format get the same work done as BF16? Paired task scores of two loads of one model
- `block_exact.py`: Does a reply depend on how its rows were read? Checks a running server, bit for bit
- `chat_screen.py`: Matched greedy chat requests for precision comparisons
- `check_dfusion.py`: Check a running Gaudium server with short, synthetic requests
- `check_direct.py`: Offline Qwen4 BF16 Direct-SCAL comparisons
- `check_embeddings.py`: Check on a running server that the vector of a text does not depend on the texts it is read with
- `check_serving.py`: Compare saved Gaudium HTTP replies offline
- `heldout_math.py`: A fixed, paired math screen, separate from chat_screen's original six problems
- `math_diagnostic.py`: Separate cap diagnostic for chat_screen's six math tasks
- `quality.py`: Quality suite: how far a precision variant (FP8 weights, FP8 K/V cache) moves from the BF16 reference (docs/quality.md)
- `rows.py`: Compares the logits rows two loads gave at the same forced positions
- `tasks.py`: About 120 short tasks with one right answer each, to compare weight formats by what the model gets done

### `tools/quality/sixlet/`

- `b2.py`: Recreate two-lane Qwen4 inputs or compare saved K=0 and paired K=3 batch outputs
- `compare_logits.py`: Compare aligned teacher-forced vocabulary rows
- `host.rs`: Offline Qwen4 prompt creation, token decoding and server parser replay
- `lane_clock.py`: Bound the time to first prediction for closed FIFO batches using CLI durations
- `lanes.py`: Compare saved Qwen4 K=0 CLI runs at different lane counts without inference
- `lookup.py`: Prepare Qwen4 prompt-lookup inputs or check saved BF16 Direct greedy CLI logs
- `lookup_http.py`: Verify sampled Qwen4 Direct lookup against K=0 on loopback, or replay saved SSE offline
- `mixed_itl.py`: Qwen4 Direct K=0 mixed-length ITL screen
- `mixed_sampling.py`: Local Qwen4 Direct K=0 request-isolation test
- `prefill.py`: Compare saved Qwen4 Direct single-lane prompt programs and their output tokens
- `screen.py`: Prepare exact Qwen4 prompts or score saved greedy outputs without inference
- `tasks.py`: Eight deterministic free-generation tasks

### `tools/rapid_lib/`

- `adapter.py`: Build a Rapid runner of a committed engine, in a private export of that commit
- `captures.py`: Identify which control, placement and workload produced a saved graph or kernel list
- `example_order.py`: Example local planner for tools/rapid order
- `facts.py`: Living Gaudi 2 hardware facts reader and concurrent-safe appender (#1378)
- `kernels.py`: Build a single edited kernel with the engine's own make recipe
- `live.py`: Client helpers for open-ended Rapid live card sessions (#1312)
- `orders.py`: Compile a locally authored scheduling function into data, with no executable on the card host
- `placement.py`: One bounded, line-oriented Direct planner session per offline preparation
- `plans.py`: The JSON editing surface and bounded, non-executable runner input
- `results.py`: Validate the complete event stream before ranking warm stage measurements
- `scope.py`: What Rapid can show and what it cannot

## Host programs beside the engine

### `gaudium/checkpoint/src/`

- `main.rt`: Offline checkpoint utilities

### `gaudium/examples/`

- `files_rust_and_rattle.rs`: Reads the heads of GGUF files and the configs of models in Rust and in Rattle, compares every answer bit by bit and prints the times …
- `nemochonk_ref.rs`: Standalone 32-bit CPU reference runner for NemoChonk (Mistral 5)
- `q4_dense_scales.rs`: Offline audit for Qwen4-35B-A3B, routed FP8 pack and BF16 KV
- `q4_direct_plan.rs`: Build a Qwen4 decode plan using model metadata only
- `vdec_check.rs`: Decodes a JPEG or MP4 file on the Gaudi 2 decoder cores and writes the raw NV12 frames, so that a software decoder's frames can be compared byte for byte

### `gaudium/examples/q4_direct_plan/`

- `trace.rs`: Attribute a recorded K=0 trace to the **source** graph

### `gaudium/src/bin/`

- `rapid-family.rs`: The Rapid runner of the models on one card (`tools/rapid`), with the engine's own allocator
- `rapid-stage.rs`: The NemoChonk runner of `tools/rapid`: one load, many prefill and decode programs on the same tokens

## Tests of the whole engine

### `gaudium/tests/`

- `card_owner_waits.rs`: Card owners and the code they wait on use gaudium_both's backend-aware waits
- `cli_mode.rs`: Tests of the command line: which word selects the command, and which options each takes
- `cli_old_commands.rs`: Regression tests for #1135: old start commands must either keep working consistently across one-model and multi-model starts or be refused by option/setting …
- `direct_default.rs`: Tests that every start command selects the Direct engine and refuses what it cannot run
- `direct_kernel_sources.rs`: Notices a kernel source edit that needs new Direct pins
- `direct_load_entry.rs`: Hardware-free integration tests for the shared standalone Direct loader (`engine::load_engine` and `engine::DirectLoad`) matched against the CLI standalone …
- `direct_planner.rs`: The shared Direct planner as a host program (`gaudium/rattle/planner`), built by two compilers
- `direct_routes.rs`: Direct routes of several aliases, from the command line and from the model registry
- `direct_signals.rs`: Tests of the stop signals around a load that fails
- `firmware_selection.rs`: Firmware selection must fail before opening a device
- `host_vit_kernels.rs`: CPU-only contract for the host-vision 6x16 BF16 and F32 microkernels in both frontends
- `kernel_read_back.rs`: Names every pinned kernel that both loads and stores one of its operands
- `lane_step_feed.rs`: Every lane engine reports each request's decode launches (`LaneOut::Step`, #315)
- `mem_report.rs`: Every model family reports its device-memory plan through `engine/mem_report.rs` (`AGENTS.md` section 8)
- `model_reuse.rs`: Catch large copied engine blocks, including copies in newly added families
- `nemochonk_spec_ownership.rs`: Narrow ownership and re-export equivalence regression checks for `model_spec::nemochonk`
- `neutral_graph_boundary.rs`: Compile-time and source-level boundary checks for the device-independent neutral graph owner (`gaudium_base::graph`) vs Synapse recipe compilation …
- `outstanding_features.rs`: docs/outstanding-features.md lists what the last version with graph engines could do and Direct cannot yet
- `own_card.rs`: `--own-card-lock` and `--h6 auto` on the command line
- `prompt_crc.rs`: CPU-only contract for the same prompt store source in both frontends
- `rapid.rs`: Card-free contracts of the optional resident runner
- `rapid_child_exits.rs`: Run the Rapid executables with inherited dispositions and no device grant
- `reference_docs.rs`: Keeps `gaudium --help-all` and `docs/reference.md` true to the code
- `release_contract.rs`: No Direct owner drops how a release or a close ended, and none stops behind the first that failed
- `request_log.rs`: No request waits for the log (#1082)
- `serve_h6.rs`: A server checks the files, the cards and the queue options of its Direct families before anything takes effect: no global option, no calibration in a child …
- `steer_admission.rs`: Off-card integration tests for #1152: every Direct family that `steer::apply_status_for` marks as wired must accept `--steer` identically on sole-model …
- `tap_contract.rs`: Every engine family describes its step taps for the shared layer (`engine/insight`), so that `--context-radar`, `--mind-reader`, `--observatory` and …
- `vendor_environment.rs`: Cargo host coverage of startup callers
- `version.rs`: `gaudium --version` names the crate version, which is the version a release tag must carry
- `vision_resize.rs`: CPU-only contract for the same vision resize and processor check source in both frontends
- `w4_pack.rs`: CPU-only contract for the same W4 tile packer source in both Cargo and native OpenRattle

## OpenRattle parts, builds and proofs

### `gaudium/rattle/`

- `build.rs`: Links the object that names the Rattle library's functions

### `gaudium/rattle/planner/src/`

- `bounds.rt`: The bounds that the native planner holds each answer to before it writes it, with their proofs (`../specs/Lib.antt` says what each means, `../proofs/` why it …
- `direct_order.rs`: DAG edges of a Direct program lowered from a graph in program order
- `direct_prompt.rs`: Prompt submissions for Direct loads with one or two tile buffers
- `main.rs`: The shared Direct planner as a host program: one request a line on standard input, one answer a line on standard output (`protocol.rs` has the words of both)
- `priority.rs`: A list schedule of one program by the priorities of its operations
- `protocol.rs`: The words of the host planner

### `gaudium/rattle/rt/retention/src/`

- `main.rt`: The retention sizes of Gaudium's Rattle library, proved by themselves: `sizing` is the library's own file

### `gaudium/rattle/rt/src/`

- `bounds.rt`: Proved Gaudi 2 HBM, DMA window, alignment, and step-position bounds
- `direct_prefix.rt`: Checked two-sided pitched extent, offset, limit, coalescing and split decisions for the shared Direct prefix transfer planner …
- `files.rt`: What `gaudium-files` reads: base64, JSON and the header of safetensors files
- `gguf.rt`: The head of a GGUF file, as `gaudium::gguf` reads it in Rust: its keys, their values and its list of tensors, checked against the size of the file
- `grammar.rt`: The parts of the grammar compiler (`gaudium/text/src/grammar`) that work through what a client's schema holds
- `hostmem.rt`: Pre-load host memory admission decisions of `gaudium_base::hostmem::admission`: sharing available host RAM between a resident table, saved prompts and the 16 …
- `lib.rt`: The parts of Gaudium written in Rattle
- `media.rt`: The heads of the media files that a request carries, as `gaudium_base` reads them in Rust: what a WAV, PNG, BMP, GIF, WebP or JPEG file says of its size and of …
- `model_spec.rt`: The `config.json` of a model, as `gaudium::model_spec` reads it in Rust: which family it is of, and its sizes
- `model_text.rt`: Shared chat-segment writer, iterative JSON serializer, and whitespace helpers for Mistral v15 (`mistral.rt`) and Qwen4 (`qwen4.rt`) segment-safe chat protocols
- `nemochonk_spec.rt`: NemoChonk (Mistral 5) `params.json` parser and validator with proven layer bounds
- `retention.rt`: Load-time sizes of what the lanes of a Direct load keep of their prompts: a copy of the overwritten state at every kept position, and on each shelf whole …
- `safety.rt`: The decisions that keep a card safe, as `gaudium_base` makes them in Rust, each with what it promises: parking (`prefix_park`), the circuit breaker …
- `server_text.rt`: The parts of the server (`gaudium/src/server`) that work through text it did not write: a model's chat template and the reply of a model
- `tokenizer.rt`: Proved `#![never_panics]` tokenizer core, split into focused submodules for the `text` layer: UTF-8 decoding and byte helpers (`mod.rt`), Unicode NFC …
- `trial.rs`: Panics that the tests of the panic guard raise
- `video.rt`: Proved `#![never_panics]` video container parsing core (`family-crates.md` Layer 1 `video`): container sniffing & probe helpers (`probe.rt`), MP4 …

### `gaudium/rattle/rt/src/direct_prefix/`

- `plan.rt`: Checked two-sided pitched extent, offset, limit, coalescing and split decisions for the shared Direct prefix transfer planner …

### `gaudium/rattle/rt/src/files/`

- `base64.rt`: Base64 (RFC 4648), as `gaudium_base::base64` in Rust
- `json.rt`: The strict JSON parser of `gaudium_base::json`
- `safetensors.rt`: The JSON header of a safetensors file, as `gaudium_base::safetensors` reads it in Rust: each tensor's name, type, shape and bytes, checked against the size of …

### `gaudium/rattle/rt/src/grammar/`

- `calendar.rt`: String formats: the dates and times of `grammar/calendar.rs`, and the fixed shapes of `regex::format_pattern`
- `range.rt`: Number ranges: `minimum`, `maximum`, their exclusive forms and `multipleOf`, as `grammar/range.rs`
- `regex.rt`: Patterns: the automaton of a string that matches every `pattern`, as `grammar/regex.rs`
- `schema.rt`: What a schema becomes: the tries of keys and literals within the budget, and the walk over alternatives, as `grammar/tries.rs`

### `gaudium/rattle/rt/src/grammar/regex/`

- `dfa.rt`: The automaton of a string: the patterns together, its length, and the words that must not come
- `nfa.rt`: The automaton of one pattern: Thompson's construction
- `parse.rt`: Reads a pattern into its parts
- `sets.rt`: Sets of states, each kept once

### `gaudium/rattle/rt/src/hostmem/`

- `admission.rt`: Shared pre-load host memory admission arithmetic (`gaudium_base::hostmem::admission`)

### `gaudium/rattle/rt/src/media/`

- `bmp.rt`: The header of a BMP file, as `gaudium_pictures::image::decode::bmp` reads it in Rust
- `gif.rt`: The blocks of a GIF file up to the pixels of each image, as `gaudium_pictures::image::decode::gif` walks them in Rust
- `jpeg.rt`: The markers of a JPEG file and its frame header, as `gaudium_pictures::image::decode::jpeg` reads them in Rust
- `pdf_lex.rt`: The words of a PDF file (ISO 32000-1, 7.2 and 7.3), as `gaudium_pictures::pdf::lex` reads them in Rust: white space and comments, names, the two kinds of …
- `png.rt`: The chunks of a PNG file and its IHDR, as `gaudium_pictures::image::decode::png` reads them in Rust
- `wav.rt`: The chunks of a RIFF / WAVE file, as `gaudium_pictures::audio::wav` reads them in Rust
- `webp.rt`: The chunks of a WebP file, as `gaudium_pictures::image::decode::webp` reads them in Rust: the canvas, the frames and where the alpha, the image and the EXIF …

### `gaudium/rattle/rt/src/model_text/`

- `mistral.rt`: Mistral v15 / Tekken chat, thinking, tool-call, and tool-result segment formatter in Rattle
- `qwen4.rt`: Qwen4 chat, think-tag, tool-call, and tool-result segment formatter in Rattle

### `gaudium/rattle/rt/src/nemochonk_spec/`

- `fields.rt`: NemoChonk `params.json` schema constants, key tables, object scanner, and typed field readers
- `pattern.rt`: NemoChonk top-level scalar/section assembly, quantifier-free layer-bound adapters, and hybrid layer pattern validation
- `sections.rt`: Per-section validators for NemoChonk `params.json` (GDP, DSA, MoE, residual, quantization, vision encoder, and MTP drafter)

### `gaudium/rattle/rt/src/retention/`

- `sizing.rt`: The sizes themselves, each with what it promises

### `gaudium/rattle/rt/src/safety/`

- `circuit_breaker.rt`: The circuit breaker of `gaudium_base::circuit_breaker`: which logits are no numbers, when a reply that repeats itself is a loop, and what the guard of a …
- `ctx_budget.rt`: Shared context-budget split decision (`gaudium_base::ctx_budget`, `server::ctx_budget`): one slot keeps the whole budget; several split it evenly in whole K/V …
- `nic_core.rt`: What a network core that runs our firmware is given, as `gaudium_decisions::nic_core` and `device_block` decide it: the state of a core and when it reads the …
- `prefix_park.rt`: Prefix parking of `gaudium_base::prefix_park`: what the options may ask for, how many slots a load plans and where their pieces lie, which slot the next prompt …
- `radar.rt`: Which rows of the K/V cache and which places of its table the context radar's core is given, as `gaudium_decisions::radar` and `insight_taps` decide it: how …
- `snapshot_mem.rt`: The memory decisions of `gaudium_base::decisions` that a load makes before it allocates: what of the card's memory is usable, whether a plan fits in it, how …
- `snapshot_slots.rt`: The slot decisions of `gaudium_base::decisions`: how many prefix slots a plan is granted, the life of a slot that is filled, read and retired, and the pool of …

### `gaudium/rattle/rt/src/server_text/`

- `jinja_behind.rt`: What stands behind a value in an expression of a chat template: attributes, subscripts, calls, filters and tests
- `jinja_expr.rt`: Reads the expressions of a chat template, as `ExprParser` of `server/jinja.rs`, without recursion: `open` has what is begun and waits for a value
- `jinja_items.rt`: What a chat template is made of, as it is handed to the Rust side: a flat list in which every value and every block stands behind its parts
- `jinja_lex.rt`: Cuts a chat template into text and tags, and the tags into tokens: `lex` and `lex_tag` of `server/jinja.rs`
- `jinja_parse.rt`: Reads the statements of a chat template, as `TemplateParser` of `server/jinja.rs`: `open` has the blocks that are begun
- `outparse_calls.rt`: The next step of a reader of tool calls: what the text of a block says from here on, as `server/outparse/steps.rs`
- `outparse_stop.rt`: Finds stop strings and tags in the text of a reply that arrives in pieces, and what must be held back because it may still become one: `scan` of …
- `outparse_tags.rt`: The calls in a message to a tool, `<atem:invoke name="...">` with their `<atem:parameter name="...">`: `parse_atem_invokes` of `server/outparse/muse_glimmer.rs`

### `gaudium/rattle/rt/src/tokenizer/`

- `bpe.rt`: Proved `#![never_panics]` BPE merge loops: tiktoken/Tekken rank-table BPE (`gr_tiktoken_merge`) and Hugging Face pair-table BPE (`gr_bpe_merge_all`) using flat …
- `char_classes.rt`: Character-class lookup and pre-tokenization piece splitting (Qwen2, Qwen3.5, LetterCase, Tekken v15) in `#![never_panics]` Rattle
- `nfc.rt`: Unicode NFC normalization (canonical decomposition, canonical ordering, canonical composition) in `#![never_panics]` Rattle
- `tekken.rt`: Tekken v15 JSON top-level section scanner, JSON-unescaped base64 decoder, and streaming `vocab` array parser in `#![never_panics]` Rattle
- `tiktoken.rt`: Tiktoken rank-table line parser (`<base64> <rank>`) and shared streaming base64 decoder (supporting optional JSON backslash-unescape for Tekken) in …

### `gaudium/rattle/rt/src/video/`

- `mp4_boxes.rt`: MP4 / ISOBMFF box header scanner, track orientation (`tkhd`), media header (`mdhd`), video sample description (`stsd`), and H.264/HEVC codec configuration …
- `mp4_tracks.rt`: MP4 / ISOBMFF primary video track and sample-table (`stsz`, `stts`, `ctts`, `stss`, `stco`/`co64`, `stsc`) demuxer in `#![never_panics]` Rattle
- `probe.rt`: Untrusted video container sniffing (`is_video_file` / MP4 vs WebM/MKV detection) and pure control-node path/name helpers from `media/probe.rs` in …
- `webm_ebml.rt`: WebM / Matroska EBML variable-length integer (`vint`) and iterative element/track/cluster demuxer (`RFC 8794`, `RFC 9559`) in `#![never_panics]` Rattle

### `gaudium/rattle/src/`

- `bounds.rs`: Safe Rust wrappers for the proved Gaudi 2 bounds helpers in `rt/src/bounds.rt`
- `direct_prefix.rs`: Checked two-sided pitched transfer planning of `rt/src/direct_prefix/plan.rt`: one FFI crossing per move sequence, reusing the same checked extent, offset …
- `gguf.rs`: The head of a GGUF file, read by the library in Rattle
- `lib.rs`: The border to the parts of Gaudium written in Rattle: the C functions of `rt/`, behind safe Rust
- `media.rs`: The heads of the media files that a request carries, read by the library in Rattle (`rt/src/media`): what each says of its size and of where its parts lie
- `model_spec.rs`: The `config.json` of a model, read by the library in Rattle
- `nemochonk_spec.rs`: Safe Rust FFI wrapper over Rattle's NemoChonk `params.json` parser (`gr_nemochonk_params`)
- `retention.rs`: The load-time retention sizes of `rt/src/retention.rt`: one call for a whole load

### `gaudium/rattle/src/files/`

- `base64.rs`: Base64, both ways
- `json.rs`: The nodes that the JSON parser in Rattle writes, read one by one
- `mod.rs`: The border of `rt/src/files/`, for the crate `gaudium-files`
- `safetensors.rs`: The header of a safetensors file, read by the library in Rattle

### `gaudium/rattle/src/grammar/`

- `calendar.rs`: String formats and the patterns of their values
- `mod.rs`: The parts of the grammar compiler that the library in Rattle does: numbers and codes, from which `gaudium::grammar` makes its own types and messages
- `range.rs`: Number ranges
- `regex.rs`: Patterns
- `schema.rs`: Tries of keys and literals, and alternatives

### `gaudium/rattle/src/hostmem/`

- `admission.rs`: The host memory admission decisions of `gaudium_base::hostmem::admission`, as `rt/src/hostmem/admission.rt` implements and proves them
- `mod.rs`: Pre-load host memory admission decisions from `rt/src/hostmem.rt`

### `gaudium/rattle/src/media/`

- `bmp.rs`: The header of a BMP file
- `gif.rs`: The blocks of a GIF file up to the pixels of each image
- `jpeg.rs`: The markers of a JPEG file and its frame header
- `pdf_lex.rs`: The words of a PDF file
- `png.rs`: The chunks of a PNG file and its IHDR
- `wav.rs`: The chunks of a RIFF / WAVE file
- `webp.rs`: The chunks of a WebP file

### `gaudium/rattle/src/model_text/`

- `mistral.rs`: Safe Rust FFI wrapper for Rattle's Mistral v15 chat formatter (`gr_mistral_format`)
- `mod.rs`: Safe Rust FFI bridge for Rattle's Mistral v15 and Qwen4 chat/tool/think formatters
- `qwen4.rs`: Safe Rust FFI wrapper for Rattle's Qwen4 chat formatter (`gr_qwen4_format`)

### `gaudium/rattle/src/safety/`

- `circuit_breaker.rs`: The circuit breaker, as `rt/src/safety/circuit_breaker.rt` decides it
- `ctx_budget.rs`: Context-budget split decisions, as `rt/src/safety/ctx_budget.rt` proves and computes them
- `mod.rs`: The decisions that keep a card safe, made by the library in Rattle (`rt/src/safety/`), where each is proved never to panic and to keep what its contract says
- `nic_core.rs`: What a network core with our firmware is given, as `rt/src/safety/nic_core.rt` decides it
- `prefix_park.rs`: Prefix parking, as `rt/src/safety/prefix_park.rt` decides it
- `radar.rs`: Which rows and places the context radar's core is given, as `rt/src/safety/radar.rt` decides it
- `snapshot_mem.rs`: The memory decisions of `gaudium_base::decisions`, as `rt/src/safety/snapshot_mem.rt` makes them
- `snapshot_slots.rs`: The slot decisions of `gaudium_base::decisions`, as `rt/src/safety/snapshot_slots.rt` makes them

### `gaudium/rattle/src/server_text/`

- `jinja.rs`: Chat templates: the parts of one in the order in which it is built
- `mod.rs`: Chat templates and the replies of a model
- `outparse.rs`: The reader of a reply: tags and stop strings in it, and the steps through its tool calls

### `gaudium/rattle/src/tokenizer/`

- `bpe.rs`: Safe Rust border for BPE merge loops (`gr_tiktoken_merge`, `gr_bpe_merge_all`) and flat open-addressing rank/merge tables in …
- `char_classes.rs`: Safe Rust border for character-class lookup and pre-tokenization piece splitting in `gaudium/rattle/rt/src/tokenizer/char_classes.rt`
- `mod.rs`: Safe Rust border to `gaudium/rattle/rt/src/tokenizer/` (`mod.rt` and its submodules)
- `nfc.rs`: Safe Rust border for Unicode NFC normalization in `gaudium/rattle/rt/src/tokenizer/nfc.rt`
- `tekken.rs`: Safe Rust border for Tekken v15 JSON section scanning, JSON-base64 decoding, and streaming vocab parsing in `gaudium/rattle/rt/src/tokenizer/tekken.rt`
- `tiktoken.rs`: Safe Rust border for tiktoken rank-table line parsing in `gaudium/rattle/rt/src/tokenizer/tiktoken.rt`

### `gaudium/rattle/src/video/`

- `mod.rs`: Rust FFI bridge to the proved `#![never_panics]` video container parsing modules in `gaudium/rattle/rt/src/video*.rt` (`family-crates.md` Layer 1 `video` …
- `mp4.rs`: Safe Rust wrapper for `video/mp4_tracks.rt` (`gr_mp4_demux`)
- `probe.rs`: Safe Rust wrappers for `video/probe.rt` (untrusted container sniffing and pure control-node path/index helpers)
- `webm.rs`: Safe Rust wrapper for `video/webm_ebml.rt` (`gr_webm_demux`)

### `tools/`

- `check-native`: Build Gaudium with pinned OpenRattle and run its CPU-only host contracts

### `tools/rattle/`

- `cargo`: cargo, with the parts of the engine that are written in OpenRattle: RATTLE_HOME=/path/to/openrattle/rattle tools/rattle/cargo build --release
- `check-checkpoint`: Compare a native checkpoint tool with a Cargo-built engine using local files
- `identity.py`: Verify OpenRattle toolchain, library, and Gaudium Rattle source identity
- `join-cc`: The linker behind tools/rattle/cargo: links with cc, then joins the compiled OpenRattle library objects into any ELF binary that contains a `.rattle.imports` …
- `native`: Build a host program from source with OpenRattle, without running Cargo
- `native_cache.py`: Local, checked OpenRattle intermediates
- `native_features.py`: Cargo feature resolution for the crates of a native OpenRattle build
- `native_sdk.py`: Validate a separately built G2CFirm SDK before compiling a native client
- `native_source.py`: Catch uses of Rust's Unix child-launch extensions in shared production code
- `planner`: The shared Direct planner as a native OpenRattle program (gaudium/rattle/planner): RATTLE_HOME=/path/to/openrattle/rattle tools/rattle/planner build OUT …
- `prove`: Checks OpenRattle proofs in three distinct modes and reports their exact scope
- `theorem.py`: Read and validate OpenRattle library proof artifacts (`.theorem` and `.typing`)
- `verdict.py`: Shared OpenRattle BEP, verdict sibling, standalone theorem, and prove-mode checkers
- `verify`: Offline qualification of OpenRattle toolchain identity, link modes, proofs, and ASM selection

## Repository checks

### `tools/`

- `code-map`: Writes docs/code-map.md, one line for every source file, from the line each file opens with
- `hygiene.sh`: tools/hygiene.sh: what a commit may publish (AGENTS.md section 9)

### `tools/githooks/`

- `commit-msg`: Optional commit-msg hook (tools/githooks/README.md): a commit message is published as well, so it gets the secret, site and e-mail checks of tools/hygiene.sh
- `pre-commit`: Optional pre-commit hook of this repository (tools/githooks/README.md): install it with git config core.hooksPath tools/githooks It refuses a commit that would …

## Releases and packages

### `packaging/`

- `build-packages.sh`: Builds the Linux packages of Gaudium (.deb, .rpm, Arch .pkg.tar.zst) from the release archive
- `crate-version.sh`: Prints the version of the gaudium crate (the `version` of `[package]` in gaudium/Cargo.toml)
- `engine.py`: Chooses what builds and what runs as the release executable: Cargo or native OpenRattle
- `native-record.py`: Checks a native OpenRattle executable against its build record and packs that record
- `package-release.sh`: Builds the release archive of Gaudium from an already built tree

### `packaging/linux/`

- `gaudium-build-kernels`: gaudium-build-kernels: compiles Gaudium's TPC kernel objects with this host's Intel Gaudi SDK
- `postinstall.sh`: After install or upgrade: let systemd see the unit, and say what is left to do
- `postremove.sh`: After removal: let systemd forget the unit
- `preremove.sh`: Before a removal (not an upgrade): stop and disable the service, so it does not keep the card open from a deleted binary and leave a dangling unit link. deb …

## Guides and recorded measurements

### `docs/`

- `api-checks.md`: API checks: clients, tokenizers and request features
- `batches.md`: Request batches
- `bench.md`: Benchmarks: the record format and the tools
- `card-sharing.md`: Card sharing: one Gaudi 2, a server and several agents
- `context-radar.md`: Context radar (`--context-radar`)
- `dfusion.md`: DFusion
- `direct-planner.md`: The Direct planner as a host program
- `files-api.md`: Files API: the store directory
- `first-token.md`: Why the first word of a reply can change between builds
- `flight-recorder.md`: Flight recorder (`--flight-recorder`)
- `g2cfirm.md`: Running Gaudium with G2CFirm
- `gate.md`: Regression gate
- `gaudi2-facts.md`: Gaudi 2 (HL-225) Living Hardware Facts
- `gemma4-audio.md`: Gemma 4 audio input
- `ghost-drafts.md`: Ghost drafts (`--ghost-drafts`)
- `host-tuning.md`: Host OS Setup & Production Tuning for Intel Gaudi 2
- `kernel-sim.md`: TPC kernels on the simulator
- `lm-head-fp8.md`: Opt-in FP8 readout matrix (`--lm-head`)
- `mcp-proxy-https.md`: The MCP proxy and HTTPS
- `mind-reader.md`: Mind reader (`--mind-reader`)
- `module-ownership.md`: Module ownership checks
- `nic-cores.md`: Work on the idle NIC cores (`--nic-firmware`)
- `observatory.md`: Direct inference observatory
- `outstanding-features.md`: Features that are still missing on the Direct engines
- `prefix-park.md`: Prefix parking
- `profiling.md`: Built-in profiling: the live record's `profile` block
- `prompt-store.md`: Prompts on disk (`--prompt-store`)
- `quality.md`: Quality suite
- `qwen-image.md`: Qwen-Image 2.1 and Turbo
- `qwen4-direct-prefill-gdn.md`: Direct Qwen4 prompt state
- `rapid.md`: Rapid
- `rattle.md`: OpenRattle Host Builds, Link Modes, and Proof Boundaries
- `reference.md`: Gaudium reference: command line and environment
- `releasing.md`: Releasing Gaudium
- `schema-constraints.md`: Constraints on structured replies
- `server.md`: The HTTP server: API and live protocol
- `steering.md`: Activation steering (`--steer`)
- `ui-e2e.md`: Web UI end-to-end checks (no card)
- `ui.md`: The Web UI
- `upgrading.md`: Upgrading from a version with graph engines
- `vision-suite.md`: Vision regression suite

## Processes, signals, panics, and the choice between Rust and OpenRattle parts (`gaudium/both/`)

### `gaudium/both/src/`

- `both.rs`: Which language runs a part of the engine that is written in both (feature `rattle`): `GAUDIUM_RATTLE` is `rattle` (as without it), `rust`, or `both`
- `c_error.rs`: The error of a call into the C library
- `environment.rs`: Process settings installed before loading vendor libraries
- `inherit_fd.rs`: A descriptor that one started program keeps, under the Rust library's `Command`
- `lib.rs`: The bottom of the workspace: which language runs a part that exists in Rust and in Rattle, the process's way out after a panic there, and the signals that way …
- `panic_guard.rs`: What ends the process in order when a fault signal reaches it, in every build for Linux on x86-64
- `panic_park_x86_64.S`: Async-signal-safe panic park and stop-signal handlers for native OpenRattle
- `presence.rs`: Whether a child of this process is still there, asked without its number's entry in procfs
- `process.rs`: Native Linux subprocesses
- `queue_waiter.rs`: The start of a waiter in the card's queue under the Rust library's `Command`
- `signals.rs`: Process-wide signal dispositions: SIGINT, SIGTERM, SIGHUP and SIGQUIT for clean shutdown between synced launches, and SIGPIPE ignored
- `threads.rs`: Waits used by card owners and by the helpers that must return before they can close
- `trial.rs`: Faults of Rust code, for the tests of the panic guard in a build without `rattle-trial`

### `gaudium/both/src/process/`

- `linux.rs`: The Linux x86-64 process boundary
- `spawn_x86_64.S`: Direct Linux x86-64 clone3 / clone + vfork + pidfd spawn boundary

## Decision functions of numbers that every crate shares, one file per topic: memory, lanes, slots, cache rows, requests (`gaudium/decisions/`)

### `gaudium/decisions/src/`

- `a2ui.rs`: Whether a reply may use the agent-to-user-interface format, and where its instructions go in the conversation
- `attn_groups.rs`: How the K/V chunks of one attention step are cut into groups
- `audio_frames.rs`: How many samples, feature frames and soft tokens an audio clip has
- `card_share.rs`: The server as a member of the card queue: when it waits for, opens, keeps and returns the card
- `choices.rs`: Chat completions with several choices: how many are allowed, their seeds, and when the request ends
- `circuit_breaker.rs`: When a reply is ended because its logits are no numbers or because it repeats itself
- `draft_lookup.rs`: The rows of a block drafter's step: prompt lookup rows, valid rows, the accept cap and the verify area
- `draft_taps.rs`: The rows of a drafter's tap buffers that hold no row of the prompt
- `effort.rs`: How a request's reasoning effort meets the levels that a chat template accepts
- `file_store.rs`: The bytes and ids of the server's file store: quota, uploads, holds and deletes
- `flight_recorder.rs`: The flight recorder: which offsets it may read and write, and the size of its ring
- `flight_waterfall.rs`: The launch waterfall of the flight recorder: which launch is active, and which engine an entry is counted for
- `fp8_fuse.rs`: When the fused FP8 decode kernels may replace the separate operations
- `gemma4_audio.rs`: Shapes and row positions of the Gemma 4 audio encoder
- `gemma4_bounds.rs`: Gemma 4 dimension checks, the channel order of its tensors, and the pinning of host memory
- `gemma4_lanes.rs`: Gemma 4 with several lanes: what is allowed, the K/V source of a layer, and the size of the sliding ring
- `gemma4_vision.rs`: Gemma 4 image input: resized sizes, soft tokens against the budget, and rows of the tower
- `gguf_bounds.rs`: Every length, count, size and offset that the GGUF reader takes from a file
- `ghost.rs`: Whether a request gets ghost drafts, and which of the shown drafts a step kept
- `grammar.rs`: Constrained replies: which tokens may be picked or emitted, and the budgets of the grammar compiler
- `graph_reuse.rs`: Which buffers a graph's own tensors may share
- `hbm_budget.rs`: Whether a load fits in the card's memory, and the ledger of what each category uses
- `heap_meter.rs`: Which counter a freed or resized heap block is charged to
- `host_cache.rs`: The prompt cache in host memory: what is saved, read, evicted and restored, and how copies are packed
- `host_preflight.rs`: Whether the host is ready before the card is opened
- `host_vision.rs`: The vision tower on the host processor: placement, working memory and admission
- `inkling2.rs`: Inkling 2: the schedule of its looped layers, residual states, rings, dimension checks and row sizes
- `inkling2_fp8.rs`: Inkling 2 with FP8 weights, FP8 K/V cache and FP8 drafter: rows, lanes and the choice of layers
- `inkling2_hbm.rs`: Inkling 2: the bytes of a tensor and of a whole plan, without overflow
- `inkling2_lanes.rs`: Inkling 2 with several lanes: memory per lane, admission, and when the card may be handed on
- `inkling2_mmproj.rs`: Which projector file beside an Inkling 2 GGUF model is used
- `inkling2_mtp.rs`: The Inkling 2 block drafter: which context rows a block reads and where they lie in the ring
- `inkling2_mtpfile.rs`: Which drafter file beside an Inkling 2 GGUF model is used, and whether its tables hold every row
- `inkling2_routed.rs`: Inkling 2 with routed experts: when to use it, and where codes and scales of packed experts lie
- `inkling2_vision.rs`: Inkling 2 image input: the tile grid, the tower's sizes and the rows for the prefill
- `insight_taps.rs`: Which part of the card's memory a radar or probe tap may read, and how the lanes share a cache
- `kv_cache.rs`: The K/V cache in BF16 or FP8: bytes per row, scale rows, and which caches take the chosen format
- `kv_pool.rs`: The pool of host blocks for K/V rows, and when a prefix may be reused
- `lane_turns.rs`: Whose turn it is between the prefill of one lane and the decode steps of the others
- `lanes.rs`: Several requests in one engine: the life of a lane, routing, admission, step batches and what fits in memory
- `lib.rs`: The decision functions of the engine, the one place where every crate takes them from: plain functions of numbers, one file per topic
- `lifecycle.rs`: The states of the device, a compiled recipe, a request and a cache slot, and which step each allows
- `lm_head.rs`: Which format the readout matrix gets, or why a load is refused
- `logprobs.rs`: Log probabilities of tokens: how many alternatives are allowed and where their rows lie
- `loop_guard.rs`: When the server cuts a reply that repeats itself
- `mcp_proxy.rs`: The MCP proxy: which addresses, redirects, headers and sizes pass
- `message_blocks.rs`: Reading a reply that is written as typed message blocks
- `mme_indirect.rs`: Our firmware on the MME cores: when it may start, the state of a core, and the memory window it may touch
- `mme_wave.rs`: Routed experts in waves on the MME engines: slots, table size and which shapes are eligible
- `model_list.rs`: Which models one page of the model list holds
- `model_text.rs`: Where a model's tokenizer, chat template and token names come from, and the bounds of its vocabulary
- `moe_autoround.rs`: Experts with 2, 3 or 4 bits: which shapes are valid, their bytes, and how many keep full precision
- `moe_pack.rs`: The packed tier of routed experts: which layers are packed and how a pass expands them
- `moe_slots.rs`: The slot cache of routed experts: which layers give up slots and where a pass finds an expert
- `net_edma.rs`: Copies on the network DMA engines: when they may open, submit and free, and which ranges are allowed
- `nic_core.rs`: Work on the network cores: when their firmware starts and which addresses, lengths and rows a core gets
- `pdf_bounds.rs`: Every offset, length, count, depth and byte budget that the PDF reader takes from a document
- `prefix_park.rs`: Prompts parked in device memory: where a slot lies, which position is kept, and the life of a slot
- `prefix_reuse.rs`: Reusing the rows of an earlier prompt: how far two prompts agree, which slot is taken and which is dropped
- `prompt_tokens.rs`: Whether a token id from a client is inside the vocabulary
- `qwen35_gguf.rs`: Where the drafter head of a Qwen3.5 or 3.8 GGUF model comes from
- `qwen4.rs`: Qwen4: dimension checks, expert groups, the lookup table, sparse attention and drafter geometry
- `qwen4_lanes.rs`: Qwen4 with several lanes: admission, offsets of the lookup table and the rows in use
- `radar.rs`: Context radar: how the context is cut into chunks, where their key rows lie, and which summaries are kept
- `recipe_launch.rs`: Whether the addresses bound to a launch are valid
- `recipe_prepare.rs`: When a recipe may be prepared while the card is idle
- `response_store.rs`: The store of past responses: what is kept, added and dropped
- `route_auth.rs`: Whether a request without a key may reach a route
- `sampler_penalty.rs`: Penalties and token bias: which token ids count and whether a request leaves anything to choose
- `server_names.rs`: Whether the host names in a request are names of this server
- `server_tools.rs`: Tools that the server runs itself: admission, routing, the call budget and what happens to a result
- `step_eager.rs`: Which decode steps are prepared at load
- `tensor_bounds.rs`: Alignment, tensor shapes, the lane order of packed rows and the bounds of a draft tree
- `think_budget.rs`: How a thinking budget caps the reasoning part of a reply
- `tls_cert.rs`: Which certificate files one run writes and how long they are valid
- `tls_listener.rs`: HTTPS: whether it starts, which protocol a connection speaks and what plain HTTP gets
- `token_budget.rs`: How many tokens a prompt and a reply may have
- `tool_calls.rs`: Tool calls: the choice policy, the life of a streamed call and why a reply ended
- `turn_prefill.rs`: Whether the start of the next turn is prefilled while the card is idle
- `vdec.rs`: The video decoder: which codec runs where, its memory plan and its slots
- `vision_budget.rs`: Images and video in a request: allowed sources, sizes, pixel budgets and frames
- `vision_suite.rs`: Whether one model and drafting method passed the vision suite
- `wait_poll.rs`: How long a wait polls before it sleeps
- `with_rattle.rs`: The decisions that a load makes while it plans its memory, and that exist in Rattle too (`gaudium/rattle/rt/src/safety/snapshot_mem.rt` and `snapshot_slots.rt`)

## JSON, base64, safetensors headers (`gaudium/files/`)

### `gaudium/files/src/`

- `base64.rs`: Base64 (RFC 4648), the one encoder and decoder of the crate
- `json.rs`: Minimal, dependency-free strict JSON parser preserving object key order
- `lib.rs`: The formats every other crate reads: JSON, base64 and the header of safetensors files
- `safetensors.rs`: Zero-copy memory-mapped Safetensors multi-shard reader

## Tokenizers and grammars (`gaudium/text/`)

### `gaudium/text/src/`

- `lib.rs`: The text of a request and of a reply: tokenizers, and the grammar that holds a reply to a schema
- `tokenizer.rs`: Zero-dependency BPE tokenizer and streaming UTF-8 decoder

### `gaudium/text/src/grammar/`

- `build.rs`: Compiling a reply grammar: the JSON Schema subset, and the reply forms built on it
- `calendar.rs`: The quoted RFC 3339 subset used for schema-constrained generation
- `constraint.rs`: One constrained request's run: the reply phase, the token mask of every automaton state it reaches (computed once, cached up to a byte cap), and the commit of …
- `merge.rs`: Schemas made of other schemas: `allOf` with several schemas, `anyOf` / `oneOf` beside other keywords, and the checks `oneOf` and literals need
- `mod.rs`: Constrained decoding: a reply grammar (JSON mode, a JSON schema, strict tool calls) compiled to a byte-level pushdown automaton, applied per decode step as a …
- `range.rs`: Decimal ranges for structured output: `minimum`, `maximum`, their exclusive forms and `multipleOf`
- `regex.rs`: `pattern` and the fixed-shape string `format`s: a bounded subset of ECMA-262 regular expressions compiled to one DFA over the bytes of a string's value (its …
- `tries.rs`: What the compiler builds from the names, the literals and the alternatives of a schema: a trie of an object's keys or of literals within the compile budget …
- `vocab.rs`: The model's vocabulary as the grammar sees it: each token id's byte string (what the server's decoder turns it into), its kind, and a byte trie over the text …

### `gaudium/text/src/grammar/rattle/`

- `range.rs`: The ranges that the library in Rattle makes, and the messages for its codes
- `regex.rs`: The automata that the library in Rattle makes, and the messages for its codes
- `tries.rs`: The tries that the library in Rattle grows, as the compiler's own

### `gaudium/text/src/tokenizer/`

- `char_classes.rs`: The character classes that the tokenizers split text by
- `gguf.rs`: The tokenizer of a GGUF file's metadata: the same tables `tokenizer.json` gives, read straight from the file's mapping (each token text is copied once into …
- `nfc.rs`: Unicode NFC normalization (canonical decomposition, canonical ordering, canonical composition), for `tokenizer.json` files whose normalizer is `NFC`
- `nfc_tables.rs`: The Unicode tables of the NFC normalisation
- `tekken.rs`: Mistral Tekken tokenizer (`tekken.json`, version `v15`), as shipped with NemoChonk checkpoints
- `tiktoken.rs`: The tiktoken rank-table form of a byte-level BPE vocabulary (`tiktoken.model`), as the Qwen4 checkpoints ship it, and its special tokens from …

## States and memory plans, host memory, neutral graph, TLS (`gaudium/base/`)

### `gaudium/base/examples/`

- `rust_and_rattle.rs`: Runs the parts that exist in Rust and in Rattle on the same inputs, compares every answer bit by bit and prints the times …

### `gaudium/base/src/`

- `card_meter.rs`: What the card itself counted while a request ran: the bytes its memory moved and how much of the time its engines worked
- `card_node.rs`: Which of the machine's cards this process means: its control node and the driver's number of it
- `child_program.rs`: The program this process starts for work it hands to a process of its own: the workers of the Direct engines, the measuring of activation scales, the video …
- `ctx_budget.rs`: Shared context-budget split decision across served slots
- `digest.rs`: Small non-cryptographic hashes shared across crates
- `fp8.rs`: Gaudi 2 FP8 (`fp8_143` = E4M3, bias 7, max finite 240.0, exp 15 = NaN/Inf) & BF16 numerics
- `fp8_names.rs`: Pure FP8 matrix name predicates and dense-bias slot selection
- `heap_meter.rs`: A count of the heap one thread holds while a metered task runs (the PDF reader)
- `host_clock.rs`: Asks for the full clock of the cores this process runs on
- `hw_block.rs`: Shared `hlthunk_get_hw_block` + `mmap` helper for Gaudi 2 engine ARC DCCM mappings
- `lib.rs`: Gaudium base crate: the engine's states and plans, host memory, clocks and counters, TLS
- `log_behind.rs`: Lines of the log that no request waits for
- `logit_row.rs`: One row of BF16 logits, read in plain loops the compiler turns into wide lanes
- `openrattle_media.rs`: The host modules needed for media decoding, without the device SDK
- `own_files.rs`: A folder that belongs to one process among several that work in the same place, and to a program it starts for as long as that runs
- `prefix_park.rs`: `--prefix-park-gb`, `--prefix-park-rows`, `--prefix-park-copy`: prefix parking, off by default
- `rattle_bounds.rs`: Proved Gaudi 2 HBM, DMA window, alignment, and step-position bounds
- `signals.rs`: The process's signals (`gaudium_both::signals`), and the two calls that need the SDK
- `tls.rs`: TLS through the system's OpenSSL, loaded at run time
- `tls_cert.rs`: The certificate of the server's HTTPS listener: `gaudium --make-cert <dir>`
- `wide.rs`: Loops the compiler turns into wide lanes on a host that has them

### `gaudium/base/src/core/`

- `a2ui.rs`: Wrappers for the A2UI negotiation decisions of `gaudium/decisions/src/a2ui.rs`
- `batch.rs`: The lifecycle of a request batch (`/v1/messages/batches`, `/v1/batches`): the batch's phase and each request's state, with the counts kept in step
- `budget.rs`: Wrappers for token/context budget arithmetic & sampler compatibility lattice
- `card_share.rs`: The server as a member of the card queue (`docs/card-sharing.md`): its membership state and its idle rules
- `cert.rs`: Wrappers for the certificate-setup decisions of `gaudium/decisions/src/tls_cert.rs` (`gaudium --make-cert`)
- `chunks.rs`: The K/V chunk counts a context has recipes for
- `effort.rs`: Wrapper for the reasoning-effort decisions of `gaudium/decisions/src/effort.rs`
- `gemma4.rs`: Wrappers for Gemma 4 deinterleaved channel layouts, attention/multimodal dimension guards, RoPE tables, and atomic chunked host-memory pinning
- `hbm.rs`: Wrappers for HBM pre-allocation planning & 5-category byte-exact ledger accounting
- `kv_cache.rs`: K/V cache element type and the FP8 scale table of the trunk's attention: the wrapper of `gaudium/decisions/src/kv_cache.rs`
- `kv_pool.rs`: Wrappers for KV-cache / host-RAM block pool accounting & prefix reuse rules
- `lanes.rs`: Lanes of one loaded engine (`--parallel N`): several requests at once, each in a lane of its own (its own K/V rows, recurrent state and prefix table), decoded …
- `lifecycle.rs`: Wrappers for HPU device, Synapse recipe, MoE expert slot, request, multi-lane gate, and single-resident model router lifecycles
- `listener.rs`: Wrappers for the HTTPS listener decisions of `gaudium/decisions/src/tls_listener.rs`
- `mod.rs`: Wrappers around the decision crate (`gaudium/decisions/src/`)
- `proxy.rs`: Wrappers for the MCP proxy decisions of `gaudium/decisions/src/mcp_proxy.rs`
- `qwen4.rs`: Wrappers around the verified Qwen4-MoE, general MoE shared-expert, host-backed N-gram PLE, Qwen Sparse Attention (QSA), and DFlash2 bounds …
- `server_names.rs`: Wrappers for the Host check of `gaudium/decisions/src/server_names.rs`
- `shapes.rs`: Wrappers for tensor alignment, channel permutation, kernel-baked dimension validation, ViT patch grids, draft-tree bounds, and lane state-block relocation
- `think_budget.rs`: Wrapper for the thinking budget of `gaudium/decisions/src/think_budget.rs`
- `tool_calls.rs`: Wrappers for the tool-calling decisions of `gaudium/decisions/src/tool_calls.rs`
- `vdec.rs`: Wrappers for Gaudi 2 VDEC split buffer planning, codec/hardware routing, and DPB/frame slot pool accounting
- `vision.rs`: Wrappers for vision input admission, budgets and frame arithmetic

### `gaudium/base/src/graph/`

- `builder.rs`: Host-side `GraphBuilder` construction, tensor/section/node inspection, validation, reordering, FP8 matrix policy, and dependency-closure pruning
- `mod.rs`: Pure, device-independent graph description, tensor views, typed operator parameters, and host-side structural validation shared by Direct planners and Synapse …
- `ops.rs`: ABI-verified operator parameter structs and typed op helpers on `GraphBuilder`
- `types.rs`: Pure, device-independent tensor and graph scalar metadata enums

### `gaudium/base/src/heap_meter/`

- `backend.rs`: Rust allocator hooks
- `openrattle.rs`: OpenRattle's Heap is the backing allocator here

### `gaudium/base/src/hostmem/`

- `admission.rs`: What a load needs, how it shares the host, and the leave every mapping draws from
- `cgroup.rs`: The memory control groups of a process, read from the kernel's files
- `host.rs`: What the host and the control groups of this process can still give
- `map.rs`: The anonymous mapping of the engine's large buffers
- `media.rs`: What this process holds for the pictures and clips of its requests
- `mod.rs`: Host memory for the engine's own large buffers: anonymous mappings that go back to the system when they are dropped, what the host and its control groups can …

### `gaudium/base/src/prefix_park/`

- `plan.rs`: What parking may be asked for, and what a load plans of it: how many slots of how many bytes

## Media readers and the video decoder (`gaudium/pictures/`, `gaudium/video/`)

### `gaudium/pictures/examples/`

- `media_rust_and_rattle.rs`: Reads the heads of media files in Rust and in Rattle, damaged and whole, compares every answer and prints the times …
- `media_times.rs`: Times the decoders of media files as a request runs them, once with their heads read in Rust and once in Rattle …

### `gaudium/pictures/src/`

- `lib.rs`: The readers of what a request carries beside its text: sounds (WAV), pictures (JPEG, PNG, GIF, WebP, BMP and PPM) and PDF files
- `media_both.rs`: The heads of media files in Rust and in Rattle on the same inputs: WAV, the image formats and the words of a PDF file

### `gaudium/pictures/src/audio/`

- `features.rs`: The log-mel features of the Gemma 4 audio frontend, as the model's feature extractor makes them (16 kHz samples; half a frame of zeros before the clip …
- `mod.rs`: Audio input of the Gemma 4 E sizes: WAV decoding, resampling to the model's rate, and the frontend's log-mel features and soft-token count (what the model's …
- `wav.rs`: WAV decoding: RIFF / WAVE files with integer PCM (8, 16, 24 or 32 bits) or IEEE float (32 or 64 bits) samples, plain or in the extensible header, any channel …

### `gaudium/pictures/src/image/`

- `mod.rs`: Decoded pictures and the decoders of picture files

### `gaudium/pictures/src/image/decode/`

- `bmp.rs`: BMP decoder (device-independent bitmaps in a "BM" file)
- `gif.rs`: GIF decoder: GIF87a and GIF89a, still images and animations, to RGB8
- `inflate.rs`: zlib streams (RFC 1950) and their DEFLATE payload (RFC 1951), for the PNG decoder
- `jpeg.rs`: JPEG decoder (ITU T.81 with the JFIF and Adobe conventions), bit-exact with the reference image library
- `mod.rs`: Host decoders for the image files a request carries: JPEG, PNG, GIF, WebP, BMP and binary PPM, each written for this crate (no dependencies) and bit-exact with …
- `png.rs`: PNG decoder (PNG specification, third edition; zlib and DEFLATE in `inflate.rs`)
- `types.rs`: Shared types of the host image decoders
- `video_file.rs`: Whether a file is a video, by its first bytes
- `vp8.rs`: Lossy WebP bitstream (the `VP8 ` chunk): the key-frame decoder of RFC 6386, and the conversion of its YUV 4:2:0 output to RGB as the reference decoder does it
- `vp8l.rs`: Lossless WebP bitstream (the `VP8L` chunk, RFC 9649), and the same coding when it carries the alpha plane of a lossy image
- `webp.rs`: WebP files: the RIFF container with its simple (`VP8 ` / `VP8L`) and extended (`VP8X`) layouts, alpha planes (`ALPH`), animations (`ANIM` / `ANMF`) and the …

### `gaudium/pictures/src/pdf/`

- `content.rs`: Content streams (ISO 32000-1, sections 8.4, 9.3, 9.4): the text-showing operators and the state they depend on, interpreted to recover a page's text in reading …
- `doc.rs`: The file structure (ISO 32000-1, section 7.5): the cross-reference data (xref tables, xref streams, hybrid files, /Prev chains), indirect objects, object …
- `filter.rs`: Stream filters (ISO 32000-1, section 7.4): FlateDecode (with PNG predictors), LZWDecode, ASCIIHexDecode, ASCII85Decode and RunLengthDecode
- `font.rs`: Fonts as the text reader needs them (ISO 32000-1, section 9.5 to 9.10): how a string's bytes split into character codes, the Unicode text of each code, and its …
- `image.rs`: Page images: the image XObjects a page without a text layer draws (a scanned page), as image files the vision path reads (`crate::image::decode`)
- `leaf.rs`: The leaves of the PDF syntax (ISO 32000-1, 7.2 and 7.3): what stands at a cursor behind the white space and the comments
- `lex.rs`: PDF objects and their syntax (ISO 32000-1, section 7.2 and 7.3): the lexer and the object parser shared by the file reader, content streams and CMaps
- `mod.rs`: PDF text extraction, written from the PDF specification (ISO 32000-1)

### `gaudium/video/src/`

- `config.rs`: Configuration and CLI parsers for hardware/CPU media decode and buffer split planning
- `container_rattle.rs`: Thin dual-mode (`gaudium_both::both::run`) bridge between `gaudium_video` and the proved `#![never_panics]` Rattle video container parsers …
- `lib.rs`: Model-independent hardware/CPU media codec, split HBM/Host-RAM surface pool, and MP4 container demuxing abstractions for Gaudium
- `mp4.rs`: Zero-dependency, bounds-checked MP4 / ISOBMFF video demuxer supporting H.264 (`avc1`/`avc3` + `avcC`) and HEVC (`hvc1`/`hev1` + `hvcC`)
- `probe.rs`: Non-exclusive questions to the driver about this process's Gaudi 2 card, and which card that is
- `still.rs`: CPU still-image decoding and JPEG SOF inspection for hardware VDEC routing
- `surface.rs`: Hardware-agnostic media buffers (`MediaSurface`), split HBM/Host-RAM buffer pools (`SplitMediaPool`), and `core::hbm` / `MemReport` budget accounting
- `webm.rs`: Reader of WebM / Matroska video files (RFC 8794, RFC 9559): the first video track with the place and the time of each of its frames, as the MP4 reader gives …

### `gaudium/video/src/native/`

- `bits.rs`: Bit reader for parameter sets and slice headers, and Annex B unit splitting
- `h264.rs`: H.264 on a decoder core
- `h264_tables.rs`: Start values of the H.264 arithmetic coder's contexts: (m, n) for contexts 0 to 459, once for intra slices and once for each `cabac_init_idc` (ITU-T H.264 …
- `hevc.rs`: HEVC on a decoder core
- `jpeg.rs`: Baseline JPEG on a decoder core: header parsing and the register image
- `loan.rs`: The decoder cores of a card that a worker process of this program has open
- `mem.rs`: Host memory the decoder cores read and write, mapped into the card's address space
- `mod.rs`: Native driver for the Gaudi 2 video decoder cores, on the kernel driver's interface alone
- `picture.rs`: Memory for decoded pictures: the reference frames a core reads back, and the raster picture its output unit writes
- `regs.rs`: Register image of one decoder core: named fields, and the check that no value was cut
- `thunk.rs`: The five driver library calls the decoder cores need, resolved at run time
- `track.rs`: The frames of an MP4 video that a caller asks for, decoded in several places at once: on the cores of a card, or in processes on the processor
- `vcmd.rs`: The command unit in front of each decoder core: command buffers, submission, completion
- `vp9.rs`: VP9 streams: picks the references, writes the register image of each frame, and carries the probabilities from one frame to the next
- `vp9_header.rs`: The parts of a VP9 packet, and the header of one frame (clauses 6.1, 6.2 and annex B of the VP9 bitstream specification)
- `vp9_probs.rs`: The probabilities of a VP9 stream: how a frame changes them with its compressed header (clause 6.3 of the VP9 bitstream specification), and how the symbols …
- `vp9_tables.rs`: Starting probabilities of VP9, and those that every key frame uses (tables 10.4 and 10.5 of the VP9 bitstream specification)

### `gaudium/video/src/soft/`

- `arithmetic.rs`: The arithmetic decoder of H.264 (clause 9.3) and HEVC (ITU-T H.265, clause 9.3.4.3), which is the same
- `h264.rs`: H.264 on the processor (ITU-T H.264, clause 8): frame pictures in 4:2:0 or grey, 8 or 10 bits, both entropy codings
- `h264_cabac.rs`: The values of a slice in CABAC (ITU-T H.264, clause 9.3)
- `h264_cavlc.rs`: The values of a slice in the code without arithmetic (ITU-T H.264, clauses 9.1 and 9.2)
- `h264_filter.rs`: The filter at the edges of blocks (ITU-T H.264, clause 8.7)
- `h264_intra.rs`: Prediction of intra blocks from the samples around them (ITU-T H.264, clause 8.3)
- `h264_motion.rs`: Sample interpolation and weighted prediction for ITU-T H.264 progressive 4:2:0 / monochrome pictures (8-bit and 10-bit)
- `h264_reader.rs`: Reads the macroblocks of an H.264 slice (ITU-T H.264, clauses 7.3.4 and 7.3.5) and checks every value on the way
- `h264_residual.rs`: Scaling and inverse transforms of coefficients (ITU-T H.264, clauses 8.5.9 to 8.5.13)
- `h264_vectors.rs`: Vectors and references of inter macroblocks (ITU-T H.264, clause 8.4.1)
- `hevc.rs`: HEVC on the processor (ITU-T H.265, clause 8): Main and Main 10, in 4:2:0
- `hevc_cabac.rs`: The values of a slice in HEVC (ITU-T H.265, clauses 7.3.8 and 9.3)
- `hevc_filter.rs`: What happens to a picture after its blocks are drawn: the edges are smoothed and the samples of each coding tree block get offsets (ITU-T H.265, clause 8.7)
- `hevc_header.rs`: The header of a slice segment in HEVC (ITU-T H.265, clauses 7.3.6 and 7.4.7), as far as the decoder cores read it themselves
- `hevc_intra.rs`: Prediction of intra blocks from the samples around them (ITU-T H.265, clause 8.4.4.2)
- `hevc_motion.rs`: Sample interpolation and weighted prediction for ITU-T H.265 (HEVC) progressive 4:2:0 pictures (8-bit and 10-bit, `high_precision_offsets_enabled_flag == 0`)
- `hevc_residual.rs`: What a block adds to its prediction (ITU-T H.265, clauses 8.6.2 to 8.6.4)
- `hevc_vectors.rs`: Motion vectors (ITU-T H.265, clause 8.5.3.2)
- `mod.rs`: Video decoding on the processor, for streams that no decoder core may get or where there is none
- `process.rs`: Decoding in a process of its own
- `sandbox.rs`: What a decoder process gives up before it reads its first byte of a file (Linux, x86-64)

### `gaudium/video/src/soft/process/`

- `trial.rs`: Real decoder processes, and what the server makes of them when they do something else than decode

## Device access, firmware start, transfers, live telemetry (`gaudium/card/`)

### `gaudium/card/src/`

- `lib.rs`: Gaudium card-access crate: Synapse runtime, MME/NIC firmware sidecars, live telemetry
- `live_profile.rs`: Level-0 live profiling for the live-stats record's optional `profile` block

### `gaudium/card/src/live_profile/`

- `parts.rs`: Where the time of a step goes: the parts a thread marks while it works
- `timeline.rs`: The timeline of the launches: the samples of a window, the prefill, and the block the dashboard reads
- `traffic.rs`: The byte model of a launch: what each node of a graph moves, by kind and phase

### `gaudium/card/src/live_report/`

- `lifecycle.rs`: `LiveReporter` constructors, card-meter attachment, phase/HBM/metadata setters, and `Drop` teardown
- `lock.rs`: Live-directory and card-lock environment resolution, holder-record metadata updates, and device-open lock refusal checks
- `mod.rs`: Live telemetry reporter for the Gaudi card status dashboard (`schema: 1` live-stats protocol)
- `request.rs`: Request, multi-lane, prefill, decode-step, and launch-profile reporting on `LiveReporter`, plus the in-process read handle `ProfileHandle`
- `state.rs`: Internal `State` and `Shared` telemetry accumulators, rolling rates, traffic cache, and lifecycle/progress formatting
- `writer.rs`: Background heartbeat writer thread, atomic JSON status flushing, `/proc` memory readers, and JSON value formatting

### `gaudium/card/src/mme/`

- `cores.rs`: Host client for Gaudi 2 MME Engine ARC firmware (ABI 1 with optional V2 buckets)
- `fp8_names.rs`: Compatibility re-export of pure FP8 matrix name predicates owned by `gaudium_base::fp8_names`
- `layout.rs`: Frozen V1 control layout and the optional V2 bucket protocol
- `mod.rs`: Gaudi 2 MME Engine ARC sidecar firmware (`--mme-firmware <image>`, ABI `G2CF_MME_INDIRECT_V1`)
- `recipe_map.rs`: Hardware-exact MME activation map extracted directly from a serialized Gaudi 2 SynapseAI `.recipe` binary (`RecipeSerializer` format)
- `selftest.rs`: `--mme-selftest`: live Gaudi 2 verification of `eng_g2cf_mme.bin` (V1 and optional V2)
- `start.rs`: `--mme-firmware <image>`: load an external MME Engine ARC firmware image (ABI 1, optional V2) on Gaudi 2's compute MME ARCs (`DCORE0_MME_0` / `ARC31` and …

### `gaudium/card/src/mme/cores/`

- `link.rs`: The link to one MME compute core: its control block, the commands and their acknowledgement
- `pair.rs`: The pair of MME compute cores of an open device: one owner, the modes it sets on both, and how it starts

### `gaudium/card/src/mme/recipe_map/`

- `mme_decode.rs`: MME dynamic ECB work-distribution decoding and static ECB QMAN operand decoding
- `parse.rs`: Top-level SynapseAI `.recipe` binary parsing into dual-engine `RecipeMmeActivations`
- `tpc_decode.rs`: TPC broadcast static ECB tensor/kernel decoding and dynamic ECB schedule validation
- `v2.rs`: The activation map for the second bucket protocol of the MME firmware, read from a compiled recipe
- `wave.rs`: Wave MME activation map extraction (`extract_wave_map`, `parse_and_extract_wave_map`)
- `wave_verify.rs`: Wave MME operand-A slot-order, W12 SRAM ring, and TPC anchor arity verification helpers

### `gaudium/card/src/nic/`

- `cores.rs`: The engine's link to the NIC cores that run its firmware: each core's data memory mapped into the process, the one-request mailbox in it, and the core's …
- `insight.rs`: What a request receives beside its tokens from the features on the NIC cores, and the queue it travels in
- `layout.rs`: The layout the NIC-core firmware and the engine share: the numbers of `firmware/nic-core/fw/nicfw.h`
- `mod.rs`: Work on the card's idle NIC cores: the engine's own firmware on the NIC queue-manager ARC cores (`--nic-firmware <image>`), opt-in and off by default
- `options.rs`: The front options of the features built on the NIC cores, and of the capture of the step tensors they read
- `probe_train.rs`: Training of the mind reader's probes on the host: what `tools/nic_insight/train_probes.py` does offline, as the engine's own bounded step (`--mind-reader auto`)
- `probes.rs`: Mind reader (`--mind-reader <probes file>`): linear probes on the hidden state of every generated token, computed on a NIC core
- `radar.rs`: Context radar: the thread that keeps a NIC core's summaries of the context up to date and asks it for the scores of each decode step
- `recorder.rs`: The flight recorder on a NIC core (`--flight-recorder-nic`, with `--nic-firmware`): the core with ARC number 47 follows three counters of each of the 16 signal …
- `selftest.rs`: `--nic-selftest`: the engine's firmware on the NIC cores, checked on the card against the engine's own model of it, at the shapes of a real model
- `start.rs`: `--nic-firmware <image>`: load the engine's own firmware on the card's NIC cores
- `twin.rs`: The engine's own model of what the NIC-core firmware computes, in integers, bit for bit
- `wire.rs`: The requests the engine sends a NIC core: their parameter words, and the cutting of a run of device memory into pieces that each lie inside one of the core's …

### `gaudium/card/src/nic/twin/`

- `observe.rs`: What the firmware observes: the summary of the radar, the products of the probes, and the values that are not finite
- `steer.rs`: The steering of the firmware: the reading of a cell, the rule of the dose, a lane's state and the control table

### `gaudium/card/src/synapse/`

- `comm_layer.rs`: `--no-comm-layer`: start the SynapseAI runtime without its collective-communication layer
- `device.rs`: Verified RAII Intel Gaudi 2 device, stream, HBM allocator (`AllocGuard`) and DMA shell
- `ffi.rs`: Intel Gaudi 2 SynapseAI 1.24 C ABI definitions & dynamic `dlopen` loader (`libSynapse.so`)
- `mod.rs`: Intel Gaudi 2 SynapseAI runtime, HBM allocator (`AllocGuard`), centralized graph builder, compiled-recipe cache, and checked launcher
- `ops.rs`: Compatibility re-export of pure operator parameter structs owned by `gaudium_base::graph::ops`
- `pin_watch.rs`: A watchdog over long-term pins of host memory (`synHostMap`)
- `placement.rs`: `--check-placement <dir>`: refuse a compiled recipe that puts one of the graph compiler's workspace tensors inside a kept tensor (a K/V cache, a ring: a …
- `preflight.rs`: Host readiness and pre-open Gaudi 2 preflight diagnostics
- `profiler.rs`: The launch windows `--profile-steps` names
- `scal_fw.rs`: Shared Gaudi 2 SCAL engine-cluster firmware staging helpers (`HABANA_SCAL_BIN_PATH` and RFC 6902 `SCAL_CFG_OVERRIDE_PATH` composition)
- `wait_poll.rs`: `--busy-wait <us>`: poll for the end of device work before sleeping for it
- `waterfall.rs`: The launch waterfall: one frame per launch the card ran, from the counters of the compute sync manager's signal sets (`docs/flight-recorder.md`)

### `gaudium/card/src/synapse/device/`

- `launch.rs`: Stream synchronization, draining, Synapse events (`DeviceEvent`), and network-eDMA / HBM copy dispatch for `HpuDevice`
- `memory.rs`: HBM allocation, `AllocGuard` sealing, host memory pinning (`PinnedBuf`, `host_map_extents`), and H2D / D2H / D2D / memset DMA helpers for `HpuDevice`
- `open.rs`: Device teardown (`Drop`), compile-only session (`CompileSession`), lifecycle accessors, and partial-open cleanup helpers for `HpuDevice`

### `gaudium/card/src/synapse/flight_recorder/`

- `format.rs`: The flight recorder's file format and front options, and the sync objects it follows
- `mod.rs`: `--flight-recorder <file>`: a host-side record of the card's progress inside each launch
- `recorder.rs`: The flight recorder's thread: which sync objects it polls and when it writes a record
- `storage.rs`: The two mappings of the flight recorder: its record file and the card's sync-object block

### `gaudium/card/src/synapse/graph/`

- `compile.rs`: Deterministic `GraphBuilder` SHA-256 fingerprinting, recipe-cache load/save, and SynapseAI `synGraphCreate`/`synGraphCompile`/`synGraphDestroy` execution
- `mod.rs`: SynapseAI recipe compiler, deterministic recipe fingerprinter, immediate `synGraphDestroy` enforcement, and checked launcher layered over the pure neutral …
- `recipe.rs`: `CompiledRecipe` metadata, verified launch preparation/execution (`PreparedLaunch`), parallel cached-recipe loading, and `Drop` teardown

### `gaudium/card/src/synapse/net_edma/`

- `commands.rs`: The commands of a copy on the network DMA engines: their encoding, and how ranges are cut into them
- `engine.rs`: The network DMA transport of an open device: its rings, its submissions and its teardown
- `mod.rs`: Direct device-to-device copies on the card's idle network DMA engines (opt-in, off by default: `--prefix-park-copy edma`)
- `probe.rs`: `--probe-park-copy`: checks the network DMA copies on the card before any model uses them
- `scal.rs`: The calls of the vendor's SCAL library that the network DMA transport needs, resolved at run time

### `gaudium/card/src/synapse/preflight/`

- `report.rs`: What a preflight report says: whether it blocks the open, its warnings, and the text of the doctor
- `scan.rs`: What the preflight reads of the host: the kernel release, the IOMMU domain, the holders of the device, uverbs and the PCS counters

### `gaudium/card/src/synapse/recipe_cache/`

- `bindings.rs`: Checks a launch's tensors against what its compiled recipe expects
- `elf.rs`: The digest of a TPC kernel object: independent of the folder it was built in, or of its code alone
- `mod.rs`: Compiled-recipe cache, zero-dependency SHA-256, build-path-independent TPC ELF hashing, and recipe placement / binding guards
- `sha256.rs`: SHA-256 without dependencies
- `store.rs`: The folder of compiled recipes on disk: lookup, atomic writes and the lock of a writer

### `gaudium/card/src/synapse/upload/`

- `direct_io.rs`: Reads a mapped checkpoint past the page cache: finds the file behind a slice and reads it in parallel
- `mod.rs`: Pipelined host-to-device weight upload
- `streamer.rs`: The upload pipeline: a ring of pinned buffers that host threads fill while the card copies

### `gaudium/card/src/synapse/xfer/`

- `copy.rs`: Device-to-host and host-to-device ring transfer loops (`d2h`/`h2d`) and multi-threaded host copy workers (`run_jobs`)
- `mod.rs`: Bulk copies between device memory and ordinary host memory, in both directions, through a small ring of pinned buffers
- `probe.rs`: Raw DMA link rate measurement (`link_rates`) and standalone `--probe-copy` transfer benchmark (`probe`)
- `stream.rs`: A copy into a pinned buffer that goes past the processor's caches
- `stream_x86_64.s`: Copies whole 64-byte lines past the processor's caches

<!-- map:end -->
