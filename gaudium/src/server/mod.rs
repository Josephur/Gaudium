//! Zero-dependency OpenAI-compatible HTTP/SSE + Gaudium Web UI server.
//!
//! Serves:
//! - Gaudium Web UI static assets (`GET /`, `/sw.js`, `/css/*`, `/js/*`, `/img/*`, `/vendor/*`)
//! - OpenAI-compatible chat & model endpoints (`/v1/models`, `/v1/chat/completions`, `/props`,
//!   `/health`, `/tokenize`, `/detokenize`, `/slots`, `/models/load`, `/models/unload`)
//! - Plain text completions without a chat template (`/v1/completions`, `/completions` in the
//!   OpenAI text-completion shape, `/completion` in the native shape; see `completion.rs`)
//! - The OpenAI Responses API (`POST /v1/responses`; stored responses at `GET` / `DELETE
//!   /v1/responses/{id}`, `GET /v1/responses/{id}/input_items`, `POST /v1/responses/{id}/cancel`;
//!   input token counting at `POST /v1/responses/input_tokens`; see `responses.rs`,
//!   `response_store.rs`)
//! - The model list as server-sent events for a model picker (`/models/sse`)
//! - Gaudium UI telemetry & card-lifecycle endpoints (`/gaudium/ui`, `/gaudium/engine`,
//!   `/gaudium/live`, `/gaudium/events`, `/gaudium/count_tokens`, `/v1/chat/completions/control`)
//! - The streamed replies still running (`/v1/streams/lookup`) and, with `--debug-endpoints`,
//!   the recent requests (`/gaudium/requests`); see `requests.rs`
//! - A2UI interfaces as a per-request option (`--a2ui`, the request field `gaudium_a2ui`,
//!   `/gaudium/a2ui`, instructions hot-reloaded from `--a2ui-prompt <file>`; see `a2ui.rs`)
//! - The MCP proxy for the Web UI's MCP servers (`--mcp-proxy`, `/cors-proxy`, `/gaudium/proxy`;
//!   see `proxy.rs`), which also carries the Messages MCP connector (`mcp_servers`: the server
//!   runs those tools itself over several generation rounds; see `tool_loop.rs`, `mcp_client.rs`)
//! - The Files API in the OpenAI and the Messages-API shapes (`/v1/files`, `--files-dir`), and
//!   `file_id` sources in chat and Messages requests; see `files.rs` and `file_store.rs`
//!
//! HTTP and HTTPS share the port (`--tls-cert`, `--tls-key`; see `conn.rs`): the first byte of a
//! connection says which of the two the client speaks. With HTTPS served, a plain-HTTP request is
//! answered or sent to HTTPS as `--tls-http` says (`verified/tls_listener.bend`, `ls_plain_act`),
//! and responses over TLS carry Strict-Transport-Security (`--hsts-max-age`).
//!
//! Single-card safety & verified core invariants:
//! - Uses `core::lifecycle::can_switch_resident_model` before switching resident models or parking.
//! - Uses `core::lifecycle::RequestGuard` and `core::budget::SequenceBudget` per request.
//! - Supports `--lazy` startup and `--idle-park` automatic card release so `/dev/accel/accel0` is
//!   only held while actively serving or within the idle window.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::core::budget::SequenceBudget;
use crate::core::card_share::{idle_releases, IdleFacts, IdleLimits};
use crate::core::think_budget::{ThinkBudget, ThinkStep};
use crate::core::effort::EffortLevels;
use crate::core::lifecycle::{can_switch_resident_model, is_backend_card_released, RequestGuard};
use crate::core::tool_calls::{finish_reason_name, generation_end, stop_reason_name, GenEnd};
use crate::core::vision::{drafter_runs_with_vision, planned_image_tokens, MediaLimits};
use crate::engine::qwen3::{Qwen3Config, Qwen3GenParams, KV_CHUNK};
use crate::engine::{load_engine, GenEngine, LaneDone, LaneJob, LaneOut};
use crate::json::{self, JsonValue};
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::model_text::ModelText;
use crate::tokenizer::{StreamDecoder, Tokenizer};
use crate::verified::{BackendState, CsState, ReqEvent};
use crate::vision::media::{DecodePass, MediaCounts, RequestMedia, VisionServe, NEVER_GONE};
use crate::vision::VisionSpec;

mod a2ui;
mod callback_clock;
mod card_queue;
pub use card_queue::{CardLane, CardQueueConfig, Control as CardControl};
mod anthropic;
pub mod batches;
mod audio_in;
mod documents;
mod chat;
mod chat_fields;
mod choices;
pub use choices::{DEFAULT_MAX_CHOICES, MAX_CHOICES};
mod completion;
mod conn;
mod ctx_budget;
mod embeddings;
pub mod fault_exit;
pub mod file_store;
mod files;
pub(crate) use files::rfc3339;
mod http_head;
mod insight;
mod weight_control;
mod ghost;
mod jinja;
mod lane_launches;
mod load_origin;
mod lanes;
pub mod loop_guard;
mod mcp_client;
mod multipart;
mod outparse;
mod turn_prefill;
mod typed_markers;
mod penalty_fields;
mod sampling_fields;
mod proxy;
mod recipe_prepare;
mod fusion;
mod direct;
mod context;
mod setup;
mod formats;
mod registry;
pub use direct::{run_alias_server, run_direct_server, run_dspine_server, run_routed_server, run_step_server, DirectAliases};
mod media_lease;
pub use recipe_prepare::RecipePreparation;
use recipe_prepare::{
    reclaim_recipe_staging, server_recipe_cache, spawn_idle_recipe_worker,
    validate_recipe_preparation, PendingDecodeRecipe,
};
mod readout;
mod requests;
mod routes;
mod refused_prompts;
mod response_store;
pub mod telemetry;
mod responses;
mod structured;
mod stream_out;
mod tool_loop;

use chat::{ChatPrompt, ChatTemplate};

/// Default of `--hsts-max-age`: one day. A browser that saw it goes to HTTPS for this host name
/// for a day, on every port; short, so that a server whose HTTPS is turned off again strands a
/// browser for a day at most.
pub const DEFAULT_HSTS_MAX_AGE: u64 = 86_400;

/// The HSTS max-age the server sends, from `--hsts-max-age` (`None` when not given), whether TLS
/// is on, and the listening port. A browser that has the header rewrites `http://host/` and
/// `http://host:80/` to port 443 (RFC 6797, section 8.3), so on port 80 a nonzero max-age would
/// send saved HTTP links to a port this listener does not serve: there the default is 0
/// (`max-age=0`, which also clears an earlier one), and an explicit nonzero value is refused.
pub fn hsts_max_age_for(tls: bool, port: u16, requested: Option<u64>) -> Result<u64, String> {
    match (tls && port == 80, requested) {
        (true, Some(n)) if n > 0 => Err(format!(
            "--hsts-max-age {n} with HTTPS on port 80: browsers that saw the header would send \
             http:// links for this host to port 443, which this server does not serve; use \
             another --port, or --hsts-max-age 0"
        )),
        (true, _) => Ok(0),
        (false, r) => Ok(r.unwrap_or(DEFAULT_HSTS_MAX_AGE)),
    }
}
use conn::Conn;
pub use http_head::{HeadLimits, DEFAULT_HTTP_MAX_HEADERS, DEFAULT_HTTP_MAX_HEADER_KB};
use http_head::RequestError;
pub use proxy::ProxyOptions;
pub use response_store::{StoreLimits as ResponseStoreLimits, DEFAULT_ENTRIES as DEFAULT_RESPONSE_STORE_ENTRIES, DEFAULT_MIB as DEFAULT_RESPONSE_STORE_MIB};
use outparse::{Delta, OutputFormat, OutputParser};
use readout::{DrafterFacts, RunFacts, Timings};
use stream_out::{ChunkForm, LpEntry, SseSink, StreamOut};

/// Largest request body. Images and video frames travel inside the request as base64.
const MAX_REQUEST_BODY_BYTES: usize = 256 * 1024 * 1024;
/// How long `POST /v1/responses/{id}/cancel` waits for the cancelled response's own reply.
const CANCEL_REPLY_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Server defaults of the vision tower (`--vision-max-patches`, `--vision-max-tokens`): images
/// of up to 4096 patches (1024 x 1024 pixels; larger ones are resized down to it) and 16384
/// image tokens per request.
pub const DEFAULT_VISION_MAX_PATCHES: u64 = 4096;
pub const DEFAULT_VISION_MAX_TOKENS: u64 = 16_384;
/// Audio soft tokens one request may hold on a model with audio input (`--audio-max-tokens`):
/// one 30 s clip, where the E sizes' processor cuts a clip.
pub const DEFAULT_AUDIO_MAX_TOKENS: u64 = 750;

#[derive(Debug, Clone)]
pub struct ModelSpecEntry {
    pub id: String,
    pub dir: PathBuf,
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Optional, per-model background proposal training.
    pub dfusion: Option<crate::dfusion::Options>,
    pub host: String,
    pub port: u16,
    pub models: Vec<ModelSpecEntry>,
    pub kernels_dir: PathBuf,
    pub ui_dir: Option<PathBuf>,
    pub max_ctx: u64,
    pub cache_dir: Option<PathBuf>,
    pub no_cache: bool,
    pub recipe_preparation: RecipePreparation,
    pub lazy: bool,
    /// `--mock-engine`: every model is served by the card-free stand-in engine
    /// (`engine/mock.rs`) at this many tokens a second; `None`: the real engines.
    pub mock_engine: Option<f64>,
    pub idle_park_secs: u64,
    /// Minimum seconds a loaded model remains resident before a request for another model may
    /// swap it out (`--switch-hold`, `0` = off; capped at [`MAX_SWITCH_HOLD_SECS`]).
    pub switch_hold_secs: u64,
    /// End the process when a fault closes the card for good, and keep the notes of such exits in
    /// this directory (`--exit-on-card-fault`, `fault_exit.rs`). `None`: the server stays, closed.
    pub exit_on_card_fault: Option<PathBuf>,
    /// Card-queue settings file (`queue.conf`), re-read on every turn decision; missing = defaults.
    pub queue_config: Option<PathBuf>,
    /// Membership in the card queue (`--card-queue`): the server queues for the card like any
    /// job and gives it back by the verified idle rules. `None`: the old `--idle-park` rule.
    pub card_queue: Option<CardQueueConfig>,
    pub api_key: Option<String>,
    /// Offer A2UI: a request that declares renderer capabilities (`gaudium_a2ui`) gets the
    /// instructions that teach the model to write interface blocks.
    pub a2ui: bool,
    /// Read the A2UI instructions from this file instead of the built-in text, again whenever it
    /// changes on disk (a file that fails its checks is not served; see `a2ui.rs`).
    pub a2ui_prompt: Option<PathBuf>,
    /// Offer ghost drafts (`--ghost-drafts`, `ghost.rs`): a streamed chat request that asks
    /// (`gaudium_ghost`) is shown each speculative step's drafts while the step runs.
    pub ghost_drafts: bool,
    pub verbose: bool,
    /// Serve the debug endpoints (`--debug-endpoints`): `GET /gaudium/requests`, the recent
    /// requests and what each last did (`requests.rs`). Off: those paths answer 404.
    pub debug_endpoints: bool,
    /// Offer the Web UI's X-ray mode (`--xray`): `/props` says so, and only then does the page
    /// show its toggle and ask for per-token logprobs. Off by default.
    pub xray: bool,
    /// Per-model options keyed by served model id.
    pub per_model: Vec<(String, ModelRunOptions)>,
    /// DSpine draft widths (one value = fixed, several = adaptive).
    pub draft_k: Vec<u64>,
    /// DSpine draft options of the command line (`StepOpts::set_draft_option`); each DSpine
    /// model takes those it can (`StepOpts::apply_draft_options`).
    pub draft_step: crate::engine::step_opts::StepOpts,
    /// Load the vision tower of models that have one (image and video input).
    pub vision: bool,
    /// Largest image the vision tower is planned for, in patches (its device buffers grow with
    /// the square of this); larger images are resized down to it.
    pub vision_max_patches: u64,
    /// Image tokens one request may hold (the tower's embedding buffer).
    pub vision_max_tokens: u64,
    /// Run supported vision towers (Qwen4-MoE, Qwen3.5 / 3.8) on the host CPU from system RAM
    /// instead of planning HBM for them (`--vision-host`, or per model via
    /// `--model-vision <id>=host[:N]`).
    pub vision_host: bool,
    /// Host RAM budget (MiB) for one host-vision image encode (`--vision-host-mb`; 0 = automatic
    /// against live available host/cgroup memory minus reserve).
    pub vision_host_mb: u64,
    /// Audio soft tokens one request may hold on a model with audio input (0 = no audio input).
    pub audio_max_tokens: u64,
    /// Prefix reuse across requests: positions of the previous prompt whose recurrent state an
    /// engine keeps on the card (0 = off; a load keeps as many as fit beside the context).
    pub prefix_slots: u64,
    /// `prefix_slots` was given with `--prefix-cache` (the default is not): Direct Qwen3.8 keeps it
    /// before its faster prompt tiles. The context comes before both.
    pub prefix_cache_asked: bool,
    /// The MCP proxy (`--mcp-proxy` and its options).
    pub mcp_proxy: ProxyOptions,
    /// What one PDF in a request may cost (`--pdf-max-mb`, `--pdf-max-pages`,
    /// `--pdf-max-inflate-mb`, `--pdf-max-forms`, `--pdf-max-work`).
    pub pdf: crate::pdf::Limits,
    /// PEM certificate chain of the HTTPS listener (`--tls-cert`).
    pub tls_cert: Option<PathBuf>,
    /// PEM private key of the HTTPS listener (`--tls-key`). Only its path is held here.
    pub tls_key: Option<PathBuf>,
    /// What plain-HTTP requests get while HTTPS is served (`--tls-http`).
    pub tls_http: crate::core::listener::PlainHttpMode,
    /// `max-age` of the Strict-Transport-Security header of responses over TLS, in seconds
    /// (`--hsts-max-age`; 0 tells browsers to forget an earlier one).
    pub hsts_max_age: u64,
    /// What the head of one request may hold (`--http-max-header-kb`, `--http-max-headers`).
    pub http_head: HeadLimits,
    pub ple_tier: Option<crate::engine::qwen4_ple_tier::PleTier>,
    /// Budget of the host-RAM tier of prefix reuse in bytes (`--cache-ram`): `None` = a share
    /// of the host memory available at start, `Some(0)` = off.
    pub cache_ram_bytes: Option<u64>,
    /// Requests a model runs at once (`--parallel`): lanes of their own, decoded together.
    /// Models whose engine or drafter has no batched steps are served with one lane.
    pub parallel: u64,
    /// Choices a chat request may ask for (`n`, `--max-choices`).
    pub max_choices: u64,
    /// Trim the recipe cache to a budget in the background (`--cache-max-gb`); `None` = never.
    pub cache_trim: Option<crate::synapse::recipe_trim::ServerTrim>,
    /// Device-trace windows (`--profile-steps`) of the batched launches of a model served with
    /// lanes; empty = none.
    pub profile: Vec<crate::synapse::profiler::ProfileWindow>,
    /// Bounds of the in-memory store of past responses (`--response-store`,
    /// `--response-store-mb`; 0 entries = off).
    pub response_store: ResponseStoreLimits,
    /// The file store of the Files API (`--files-dir`, `--files-quota-gb`, `--files-max-mb`,
    /// `--files-max-count`).
    pub files: file_store::FileStoreOptions,
    /// Request batches (`--batch-dir`, `--batch-quota-gb`, `--batch-max-requests`,
    /// `--batch-max-mb`, `--batch-keep-days`; `batches.rs`).
    pub batches: batches::BatchOptions,
    /// `--turn-prefill`: after a reply and a pause, read the opening of the conversation's next turn
    /// ahead while the card is idle (`turn_prefill.rs`).
    pub turn_prefill: bool,
    /// Hardware/CPU media decoder & split buffer pool configuration (`--vdec`, `--vdec-pool`,
    /// `--vdec-split`).
    pub vdec: crate::media::VdecConfig,
    /// The repetition guard (`--loop-guard`, `loop_guard.rs`): a reply that repeats a passage
    /// over and over is cut. On by default; a request may set its own (`gaudium_loop_guard`).
    pub loop_guard: loop_guard::Config,
    /// Packed sequence batch budget in tokens for embedding models (`--embed-batch`, `0` = default 512).
    pub embed_batch: u64,
    /// Embedding pooling override (`--pooling`: `last`, `mean`, or `cls`); `None` = model default.
    pub pooling: Option<crate::model_spec::PoolingType>,
    /// Serve all configured models as embedding models (`--embeddings`).
    pub embeddings: bool,
}

/// Largest accepted `--switch-hold` duration in seconds (24 hours; avoids `Instant` overflow).
pub const MAX_SWITCH_HOLD_SECS: u64 = 86_400;

/// Token ids an own-MTP drafter reads out per draft (the old engine's measured default: the same
/// acceptance as the full vocabulary at about 1 ms less per launch).
const OWN_MTP_DRAFT_VOCAB: u64 = 98_304;

/// Optional per-model run configuration (speculative drafter, FP8 tables).
#[derive(Debug, Clone)]
pub struct ModelRunOptions {
    /// Filled once during Direct route admission. This also disambiguates
    /// renamed assistant directories without opening files per request.
    pub(crate) direct_family: Option<ModelFamily>,
    pub ple_tier: Option<crate::engine::qwen4_ple_tier::PleTier>,
    /// Drafter checkpoint: enables speculative decoding for this model.
    pub draft_model: Option<PathBuf>,
    /// A second drafter beside it (`--draft-beside <id=dir>`, Direct Gemma 4 on one lane).
    pub draft_beside: Option<PathBuf>,
    /// Drafter weights as FP8 or BF16 (`--draft-fp8 <id=0|1>`; `None`: the engine's default).
    pub draft_fp8: Option<bool>,
    /// Lookup rows after this model's draft block instead of the server's
    /// (`--draft-lookup <id=L>`; 0: none, and no wider step in its device-memory plan).
    pub draft_lookup: Option<u64>,
    /// Weight precision instead of the automatic one (`fp8` quantises a BF16 checkpoint at
    /// load, with its activation-scale table from `fp8_act`).
    pub precision: Option<crate::engine::fp8_graph::WeightPrecision>,
    /// Readout-matrix precision (`--lm-head`): `None` keeps the BF16 head.
    pub lm_head: Option<crate::engine::lm_head::LmHeadPrecision>,
    /// Speculative decoding with the model's own MTP head (no drafter checkpoint).
    pub own_mtp: bool,
    /// Mixture-of-experts execution form (`--moe-form`): `None` defaults to `auto`.
    pub moe_form: Option<crate::verified::IkMoeForm>,
    /// Routed-expert HBM cap in MiB (`--moe-cache-mb`, 0 = off) and the host memory its spilled
    /// experts may take (`--moe-cache-host-mb`, 0 = no cap).
    pub moe_cache_mb: u64,
    pub moe_cache_host_mb: u64,
    /// Where the experts past the cap are kept (`--moe-cache-tier`).
    pub moe_cache_tier: crate::engine::qwen3::MoeCacheTier,
    /// Lanes (`--parallel`) for this mixture-of-experts model (default `true`; `--moe-lanes <id>=off` opts out).
    pub moe_lanes: bool,
    /// Context size for this model instead of the server-wide one (still clamped to the
    /// model's own limit).
    pub max_ctx: Option<u64>,
    /// FP8 activation-scale table for an FP8 checkpoint.
    pub fp8_act: Option<PathBuf>,
    /// Directory caching the quantised FP8 matrices.
    pub fp8_cache: Option<PathBuf>,
    /// The vision tower of this model instead of the server-wide setting: its largest image in
    /// patches, or 0 for no tower (text only).
    pub vision_patches: Option<u64>,
    /// Where this model's vision tower runs (`--model-vision <id>=host[:N]` sets `VisHost`,
    /// `--model-vision <id>=<N>` sets `VisCard`; `None` follows `ServerConfig::vision_host`).
    pub vision_device: Option<crate::verified::VisDevice>,
    /// The model's own options ask for no images, so what it has of them is the server's default. Set for
    /// a Direct alias, whose options are filled in at the start.
    pub images_by_default: bool,
    /// Why this model is served without the images the server's default would give it.
    pub images_left_out: Option<String>,
    /// The options the model screen's choice of formats replaced (`None`: it runs those of the start).
    pub(crate) started: Option<Box<formats::Started>>,
    /// Why the formats kept in the registry were not applied at this start.
    pub(crate) formats_lost: Option<String>,
    /// The reasoning-effort levels instead of the ones read from the model's chat template.
    pub effort_levels: Option<EffortLevels>,
    /// [kv8] The K/V cache dtype of this model (`None`: BF16).
    pub kv_dtype: Option<crate::verified::KvDtype>,
    /// What `--kv-cache` asks of the values beside BF16 keys (`core::kv_cache::parse_kv_cache`).
    pub kv_fp8_values: Option<bool>,
    /// [kv8] The K/V calibration of an FP8 K/V load (`None`: the model's default table).
    pub kv_scales: Option<PathBuf>,
    /// Positions past the model's own context (`--rope-scaling <id=s>`).
    pub rope_scaling: crate::engine::rope::RopeScaling,
    /// Packed sequence batch budget for this embedding model (`--embed-batch <id=N>`).
    pub embed_batch: Option<u64>,
    /// Pooling strategy override for this embedding model (`--pooling <id=p>`).
    pub pooling: Option<crate::model_spec::PoolingType>,
    /// Concurrent slots / parallel lanes for this model (`--parallel <id=N>`).
    pub parallel: Option<u64>,
    /// Minimum residency before a request for another model may swap this model out (`--switch-hold <id=secs>`).
    pub switch_hold_secs: Option<u64>,
}

impl Default for ModelRunOptions {
    fn default() -> Self {
        Self {
            direct_family: None,
            ple_tier: None,
            draft_model: None,
            draft_beside: None,
            draft_fp8: None,
            draft_lookup: None,
            precision: None,
            lm_head: None,
            own_mtp: false,
            moe_form: None,
            moe_cache_mb: 0,
            moe_cache_host_mb: 0,
            moe_cache_tier: crate::engine::qwen3::MoeCacheTier::default(),
            moe_lanes: true,
            max_ctx: None,
            fp8_act: None,
            fp8_cache: None,
            vision_patches: None,
            vision_device: None,
            images_by_default: false,
            images_left_out: None,
            started: None,
            formats_lost: None,
            effort_levels: None,
            kv_dtype: None,
            kv_fp8_values: None,
            kv_scales: None,
            rope_scaling: Default::default(),
            embed_batch: None,
            pooling: None,
            parallel: None,
            switch_hold_secs: None,
        }
    }
}

struct RegisteredModel {
    id: String,
    dir: PathBuf,
    spec: ModelSpec,
    tokenizer: Arc<Tokenizer>,
    extra_eos_ids: Vec<i32>,
    max_ctx: u64,
    /// The configured context (the total of the model's parallel slots) and the slots it is
    /// split over; `max_ctx` is one slot's share.
    ctx_budget: ctx_budget::CtxBudget,
    /// Gemma 4 only: the model's template closes an empty thought channel after the generation
    /// prompt of a non-thinking request.
    gemma_closes_thought: bool,
    /// The model's own chat template; `None`: the built-in text templates (no tool calling).
    chat: Option<ChatTemplate>,
    /// The checkpoint encodes chats with the Qwen4 segment protocol
    /// (`ModelText::uses_qwen4_protocol`): it is rendered by `chat::render_qwen4_chat`, not by
    /// `chat`, and each segment is tokenized with its own special-token flag.
    qwen4_protocol: bool,
    /// How the family writes its reasoning and its tool calls.
    format: OutputFormat,
    /// Sampler settings of a request that names none: the model's own `generation_config.json`.
    gen_defaults: SamplerDefaults,
    /// The tokens the model must never emit (`ModelText::suppressed_ids`).
    suppressed: Vec<u32>,
    /// The token a text without a template starts with (`ModelText::begin_id`).
    begin_id: Option<i32>,
    /// Image and video input: what the model's vision tower is loaded for. `None`: text only.
    vision: Option<VisionServe>,
    /// Why it has none, where the server's default would give it some
    /// ([`ModelRunOptions::images_left_out`]).
    images_left_out: Option<String>,
    /// The model's own context limit (`ModelText::max_positions`), read once at registration.
    n_ctx_train: Option<u64>,
    /// The longest context the model offers with its `--rope-scaling` (`engine::offered_ctx`):
    /// past `n_ctx_train` for a model whose card extends it.
    n_ctx_max: Option<u64>,
    /// Audio input: what the model's encoder is loaded for. `None`: no audio.
    audio: Option<audio_in::AudioServe>,
    /// Lanes the model is served with (`--parallel`; 1 = one request at a time).
    lanes: usize,
    /// Model text resource handle (GGUF or tokenizer config side files).
    text: ModelText,
    /// Whether this model serves embeddings (`/v1/embeddings`).
    is_embedding: bool,
    /// Resolved packed token batch budget for embedding requests.
    embed_batch: u64,
    /// Resolved default pooling strategy for embedding requests.
    pooling: crate::model_spec::PoolingType,
    /// Minimum residency before a request for another model may swap this model out.
    switch_hold: Duration,
}

/// Sampler settings a request falls back to (temperature, top-k, top-p).
#[derive(Debug, Clone, Copy, PartialEq)]
struct SamplerDefaults {
    temperature: f32,
    top_k: u64,
    top_p: f32,
}

impl SamplerDefaults {
    const FALLBACK: Self = Self {
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
    };

    /// Reads `generation_config.json` text; a missing or unusable key keeps the fallback value.
    fn from_generation_config(text: &str) -> Self {
        let mut d = Self::FALLBACK;
        if let Ok(v) = crate::json::parse_json(text) {
            if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) {
                if sampling_fields::temperature_taken(t) {
                    d.temperature = t as f32;
                }
            }
            if let Some(k) = v.get("top_k").and_then(|x| x.as_u64()) {
                d.top_k = k;
            }
            if let Some(p) = v.get("top_p").and_then(|x| x.as_f64()) {
                if p > 0.0 && p <= 1.0 {
                    d.top_p = p as f32;
                }
            }
        }
        d
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Lifecycle {
    Parked,
    Loading(usize),
    Ready(usize),
    Stopping,
    Failed(String),
}

impl Lifecycle {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Parked => "parked",
            Self::Loading(_) => "loading",
            Self::Ready(_) => "ready",
            Self::Stopping => "stopping",
            Self::Failed(_) => "failed",
        }
    }

    /// Where the engine stands, in the card-sharing state machine's terms (what its idle rules
    /// look at).
    fn as_card_state(&self) -> CsState {
        match self {
            Self::Parked | Self::Failed(_) => CsState::CsOff,
            Self::Loading(_) => CsState::CsOpening,
            Self::Ready(_) => CsState::CsHeld,
            Self::Stopping => CsState::CsYielding,
        }
    }

    fn as_backend_state(&self) -> BackendState {
        match self {
            Self::Parked => BackendState::BeParked,
            Self::Loading(_) => BackendState::BeLoading,
            Self::Ready(_) => BackendState::BeReady,
            Self::Stopping => BackendState::BeStopping,
            Self::Failed(_) => BackendState::BeFailed,
        }
    }
}

struct EngineSlot {
    weight_selection: crate::weight_patch::Active,
    engine: Option<Box<dyn GenEngine>>,
    resident_idx: Option<usize>,
    lifecycle: Lifecycle,
    detail: String,
    since: Instant,
    last_activity: Instant,
    admin_parked: bool,
    hold: bool,
    active_requests: u64,
    /// Chat requests that arrived and are waiting for the card (a model load or another
    /// request), by model index.
    waiting: Vec<u64>,
    switches: u64,
    last_switch_s: Option<f64>,
    /// The model a switch is for, from the release of the old model until the new one is ready
    /// or the switch ends (reported as `switching_to`; decides nothing).
    disabled_taps: std::collections::BTreeMap<usize, u8>,
    loaded_taps_off: u8,
    /// The load that runs or ran last, and who asked for it (decides nothing).
    loads: load_origin::Loads,
    switching_for: Option<usize>,
    last_warmup_s: Option<f64>,
    last_live_json: Option<String>,
    /// The newest `request` event (for `/gaudium/live`, which a polling client reads).
    last_request_json: Option<String>,
    hbm_bytes: Option<[u64; 5]>,
    /// How the resident model runs, read from its loaded engine.
    facts: Option<RunFacts>,
    /// Prefix reuse of the resident engine as of its last request (`None`: no engine, or one
    /// without it).
    prefix: Option<crate::engine::qwen3::prefix_cache::PrefixStats>,
    /// The resident engine's host-RAM tier as of its last request (`None`: no engine, or one
    /// without it).
    host_tier: Option<crate::engine::qwen3::host_tier::TierFacts>,
    /// A chat request ended and the engine has not had its idle time since
    /// (`AppState::idle_work`).
    idle_due: bool,
    decode_recipes: VecDeque<PendingDecodeRecipe>,
    /// Per model: the features on the NIC cores asked for that its load left off, and why
    /// (`None`: not loaded in this process yet). Shown in `/props`.
    insight_off: Vec<Option<Vec<crate::nic::options::Unavailable>>>,
    /// Set when device drain, `synDeviceRelease`, or `synDestroy` failed during engine teardown,
    /// refusing automatic card handoff/reuse until operator intervention.
    teardown_failed: Option<String>,
}

struct EventHubState {
    seq: u64,
    ring: VecDeque<(u64, String)>,
    closed: bool,
}

struct EventHub {
    mu: Mutex<EventHubState>,
    cv: Condvar,
}

impl EventHub {
    fn new() -> Self {
        Self {
            mu: Mutex::new(EventHubState {
                seq: 0,
                ring: VecDeque::new(),
                closed: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn publish(&self, json: String) -> u64 {
        let mut g = self.mu.lock().unwrap();
        g.seq += 1;
        let seq = g.seq;
        g.ring.push_back((seq, json));
        while g.ring.len() > 256 {
            g.ring.pop_front();
        }
        self.cv.notify_all();
        seq
    }

    fn since(&self, after: u64, wait: Duration) -> (Vec<(u64, String)>, bool) {
        let g = self.mu.lock().unwrap();
        let (g, _) = self
            .cv
            .wait_timeout_while(g, wait, |st| st.seq <= after && !st.closed)
            .unwrap();
        let evs = g
            .ring
            .iter()
            .filter(|(seq, _)| *seq > after)
            .cloned()
            .collect();
        (evs, g.closed)
    }

    fn last_seq(&self) -> u64 {
        self.mu.lock().unwrap().seq
    }

    fn close(&self) {
        self.mu.lock().unwrap().closed = true;
        self.cv.notify_all();
    }
}

struct AppState {
    dfusion: Option<(usize, crate::dfusion::Runtime)>,
    comparison: Option<direct::Comparison>,
    cfg: ServerConfig,
    models: Vec<RegisteredModel>,
    /// The models no load of this start's settings can serve, by id, and why ([`launch_checks`]).
    refused: Refusals,
    slot: Mutex<EngineSlot>,
    /// Serializes device-level load/generate/unload operations without blocking status reads.
    card_op: Mutex<()>,
    /// The server's membership in the card queue (`--card-queue`); `None`: not a member.
    card: Option<Arc<card_queue::CardQueue>>,
    /// What a cancel by reply id reaches (`POST /v1/chat/completions/control`, a DELETE or a
    /// cancel of a response): every generation the reply runs.
    cancels: Mutex<HashMap<String, Arc<CancelEntry>>>,
    next_req_id: AtomicU64,
    hub: EventHub,
    /// Data types of a model's step graph by `(model, fp8 weights, routed experts, KV cache dtype,
    /// where the routed experts are)`.
    #[allow(clippy::type_complexity)]
    dtypes: Mutex<HashMap<(usize, bool, bool, &'static str, String), Option<crate::engine::qwen3_traffic::StepDtypes>>>,
    /// Chat requests take turns on the card through this queue (model load + generation in one turn).
    turns: TurnQueue,
    /// The MCP proxy (off unless the server was started with `--mcp-proxy`).
    proxy: proxy::McpProxy,
    /// The certificate of the HTTPS listener; `None`: plain HTTP only.
    tls: Option<crate::tls::TlsServer>,
    /// The host-RAM tier of prefix reuse (`--cache-ram`): entries outlive the engine that made
    /// them (another model, the idle release). `None`: off.
    host_cache: Option<Arc<crate::cache_ram::SharedCache>>,
    /// The lane queues of models served with `--parallel` lanes.
    lanes: lanes::LaneHub,
    /// The recent chat requests (`/gaudium/requests`, `/v1/streams/lookup`); reported only.
    recent: requests::RecentRequests,
    /// The context of the last request that asked for the NIC-core readouts
    /// (`/gaudium/insight/passage`); shown only.
    insight_ctx: Mutex<insight::Contexts>,
    /// How long a streamed chat reply goes without a write before a keep-alive goes out (ms):
    /// [`SSE_HEARTBEAT`] in service, shorter in tests.
    stream_heartbeat_ms: AtomicU64,
    /// Past responses of `POST /v1/responses` (bounded; `response_store.rs`), and the request
    /// context of those still being generated.
    responses: response_store::ResponseStore,
    /// The file store of the Files API; `None`: off (no `--files-dir`).
    files: Option<Arc<file_store::FileStore>>,
    /// The batch queue (`--batch-dir`); `None`: off.
    batches: Option<Arc<batches::BatchStore>>,
    /// The next turns that are read ahead (`--turn-prefill`, `turn_prefill.rs`).
    turn: turn_prefill::TurnPrefill,
    fault_exit: fault_exit::FaultExit,
    refused_prompts: refused_prompts::RefusedPrompts,
    /// Shared Gaudi 2 VDEC / CPU media decode runtime and verified split buffer/slot pool.
    media: Mutex<crate::media::MediaRuntime>,
    /// Per-model dynamic batching queue for `/v1/embeddings` requests.
    embeds: embeddings::EmbedHub,
}

impl AppState {
    /// The idle rules' verdict now: `Some(why)` when the card is to be given back. `batch`: a
    /// batch request runs now, and the idle clock stood there before it (the request is neither
    /// activity nor a busy request to the rules).
    fn idle_verdict(&self, batch: Option<Instant>) -> Option<String> {
        if self.cfg.idle_park_secs == 0 && self.card.is_none() {
            return None;
        }
        let embed_sessions = self.embeds.sessions();
        let (running, queued, hold, idle_s, lifecycle_state) = {
            let s = self.slot.lock().unwrap();
            let own = u64::from(batch.is_some());
            (
                s.active_requests.saturating_sub(own) + embed_sessions,
                // admitted requests that wait for their turn run next: busy, too (until the
                // max wait is due)
                s.waiting.iter().sum::<u64>(),
                s.hold,
                batch.unwrap_or(s.last_activity).elapsed().as_secs(),
                s.lifecycle.as_card_state(),
            )
        };
        match &self.card {
            // a member of the queue: the verified idle rules over what the queue shows
            Some(cq) => cq.idle_verdict(running, queued, hold, idle_s),
            None => {
                // outside the card queue the server cannot see who waits: release after the
                // idle time
                let limits = IdleLimits::release_only(self.cfg.idle_park_secs);
                let facts = IdleFacts {
                    active: running,
                    queued,
                    hold,
                    idle_s,
                    ..IdleFacts::default()
                };
                idle_releases(lifecycle_state, &facts, &limits)
                    .then(|| "idle auto-release (will reload on next chat)".to_string())
            }
        }
    }

    /// The card queue's oldest job has waited `--card-fair-max-wait`: no request starts until
    /// the card has gone back between two requests.
    fn max_wait_due(&self) -> bool {
        let hold = self.slot.lock().unwrap().hold;
        self.card.as_ref().is_some_and(|cq| cq.max_wait_due(hold))
    }

    /// An interactive request waits for its turn. A batch's own request, waiting for its turn
    /// on the runner's behalf, is not one: counted, it would stop the very job it belongs to.
    // TODO(rusty-bends-overhaul): interactive_waiting iff the slot's waiting requests outnumber
    // the batch requests among them; a batch request never preempts its own job.
    fn interactive_waiting(&self) -> bool {
        let s = self.slot.lock().unwrap();
        s.waiting.iter().sum::<u64>() > batches::own_waiting(self)
    }

    /// A batch request for `model` (`None`: the resident one) may start now: its model is
    /// resident and ready, nothing else runs or waits, and the idle rules keep the card. One for a
    /// model the server does not serve starts at once and ends with the handler's refusal.
    // TODO(rusty-bends-overhaul): a batch request starts only on a resident, idle, unparked engine,
    // or for a model whose requests the handler ends without the card.
    fn batch_may_run(&self, model: Option<&str>) -> bool {
        let idx = match model.filter(|m| !m.is_empty()) {
            Some(name) => match self.model_named(name) {
                Some(i) => i,
                // the handler refuses it, without the card
                None => return true,
            },
            None => match self.slot.lock().unwrap().resident_idx {
                Some(i) => i,
                None => return false,
            },
        };
        if self.refusal(idx).is_some() {
            return true;
        }
        let ready = {
            let s = self.slot.lock().unwrap();
            s.teardown_failed.is_none()
                && !s.admin_parked
                && matches!(s.lifecycle, Lifecycle::Ready(cur) if cur == idx)
                && s.engine.is_some()
                && s.active_requests == 0
                && s.waiting.iter().sum::<u64>() == 0
        };
        ready && self.embeds.sessions() == 0 && self.idle_verdict(None).is_none()
    }

    /// Snapshot of the currently resident model and its active switch-hold deadline.
    fn resident_state(&self) -> ResidentState {
        let s = self.slot.lock().unwrap();
        let Lifecycle::Ready(i) = s.lifecycle else {
            return ResidentState::unheld(None);
        };
        let hold = self.models.get(i).map_or(Duration::ZERO, |m| m.switch_hold);
        let hold_until = (!hold.is_zero())
            .then(|| s.since.checked_add(hold))
            .flatten();
        ResidentState {
            ready: Some(i),
            hold_until,
        }
    }

    /// The features on the NIC cores that model `idx`'s load left off (`None`: not loaded in this
    /// process yet).
    fn insight_off(&self, idx: usize) -> Option<Vec<crate::nic::options::Unavailable>> {
        self.slot.lock().unwrap().insight_off.get(idx).cloned().flatten()
    }

    /// The model a chat request names: the resident one when it names none, the first one when
    /// it names one that is not served (clients send model names of their own).
    fn find_model(&self, requested: Option<&str>) -> usize {
        let Some(name) = requested.filter(|s| !s.is_empty()) else {
            return self.slot.lock().unwrap().resident_idx.unwrap_or(0);
        };
        self.model_named(name).unwrap_or(0)
    }

    /// The served model of id `name` (an exact match first, then one that differs only in case);
    /// `None`: no served model has that id.
    fn model_named(&self, name: &str) -> Option<usize> {
        self.models
            .iter()
            .position(|m| m.id == name)
            .or_else(|| {
                self.models
                    .iter()
                    .position(|m| m.id.eq_ignore_ascii_case(name))
            })
    }

    /// Why no load of this start's settings can serve model `idx`; `None`: nothing rules it out.
    fn refusal(&self, idx: usize) -> Option<&str> {
        self.refused.get(&self.models[idx].id).map(String::as_str)
    }

    fn publish_engine_event(&self) {
        let hello = self.hello_json();
        let eng = self.engine_status_json(true);
        self.hub.publish(hello);
        self.hub.publish(eng);
    }

    /// The drafter the configuration gives model `idx` ([`planned_drafter_of`]).
    fn planned_drafter(&self, idx: usize) -> Option<(Option<PathBuf>, &'static str, Vec<u64>)> {
        planned_drafter_of(&self.cfg, &self.models[idx].id)
    }

    /// How model `idx` runs: read from its engine while it is resident, else what the
    /// configuration will load (`from_engine == false`).
    fn run_facts(&self, idx: usize) -> RunFacts {
        {
            let s = self.slot.lock().unwrap();
            if let (Some(f), Lifecycle::Ready(r)) = (&s.facts, &s.lifecycle) {
                if *r == idx {
                    return f.clone();
                }
            }
        }
        let m = &self.models[idx];
        // the configured precision, else the engine's automatic one: FP8 graphs for a
        // block-FP8 checkpoint, and the checkpoint's own formats on a Direct engine
        let resolved_precision = {
            use crate::engine::fp8_graph::WeightPrecision as P;
            let configured = self
                .cfg
                .per_model
                .iter()
                .find(|(id, _)| *id == m.id)
                .and_then(|(_, o)| o.precision);
            let direct = self.is_direct(idx);
            match configured.unwrap_or(P::Auto) {
                P::Auto if direct => P::Auto.of_checkpoint(&m.spec),
                P::Auto if m.spec.fp8_quantized => P::Fp8All,
                format => format,
            }
        };
        let (fp8_weights, fp8_moe_experts) = resolved_precision.runs(m.spec.family);
        let lbf16_weights = resolved_precision == crate::engine::fp8_graph::WeightPrecision::Lbf16;
        // the readout matrix the load will settle on (a request it refuses never loads)
        let lm_head = {
            let req = self
                .cfg
                .per_model
                .iter()
                .find(|(id, _)| *id == m.id)
                .and_then(|(_, o)| o.lm_head)
                .unwrap_or_default();
            let mut s = m.spec.clone();
            s.fp8_weights = fp8_weights;
            s.fp8_moe_experts = fp8_moe_experts;
            s.lbf16_weights = lbf16_weights;
            match crate::engine::lm_head::resolve(req, &mut s, false) {
                Ok(()) => s.lm_head,
                Err(_) => Default::default(),
            }
        };
        let (kv_asked, values) = self.cfg.per_model.iter().find(|(id, _)| *id == m.id).map_or((None, None), |(_, o)| (o.kv_dtype, o.kv_fp8_values));
        let fp8_values = self.is_direct(idx) && {
            let kv_dtype = kv_asked.unwrap_or(crate::verified::KvDtype::KvBf16);
            let spec = ModelSpec { fp8_weights, kv_dtype, is_embedding: m.spec.is_embedding || self.cfg.embeddings, ..m.spec.clone() };
            crate::engine::planned_fp8_values(spec, values)
        };
        RunFacts {
            from_engine: false,
            fp8_weights,
            fp8_moe_experts,
            lbf16_weights,
            lm_head,
            moe_routed: planned_moe_routed(
                &m.spec,
                self.cfg
                    .per_model
                    .iter()
                    .find(|(id, _)| *id == m.id)
                    .and_then(|(_, o)| o.moe_form)
                    .unwrap_or(crate::verified::IkMoeForm::IkMoeAuto),
            ),
            moe_slots: Default::default(),
            kv_dtype: kv_asked.unwrap_or(crate::verified::KvDtype::KvBf16),
            fp8_values,
            drafter: self.planned_drafter(idx).map(|(dir, kind, mut ks)| {
                let is_q4_dflash = m.spec.family == ModelFamily::Qwen4Moe && kind == "dflash2";
                let is_q4_mtp = m.spec.family == ModelFamily::Qwen4Moe && kind == "mtp";
                let direct = self.is_direct(idx);
                if is_q4_dflash && direct {
                    ks = vec![7, 3, 1];
                } else if is_q4_dflash {
                    ks = crate::engine::qwen4::Q4_DEFAULT_WIDTHS.to_vec();
                    crate::engine::qwen4::fit_wave_defaults(
                        &mut ks,
                        m.lanes,
                        fp8_moe_experts,
                        crate::mme::start::started().is_some_and(|s| s.buckets_requested),
                    );
                } else if is_q4_mtp {
                    ks = crate::engine::qwen4::Q4_MTP_DEFAULT_WIDTHS.to_vec();
                } else if direct && m.lanes > 1 && m.spec.family == ModelFamily::Qwen35Dense {
                    direct::lanes_widths(&mut ks);
                }
                ks.sort_unstable_by(|a, b| b.cmp(a));
                DrafterFacts {
                    kind: kind.to_string(),
                    draft_k: ks,
                    samples: if direct {
                        matches!(m.spec.family, ModelFamily::Qwen35Dense | ModelFamily::Qwen4Moe | ModelFamily::MuseGlimmer)
                    } else {
                        !(is_q4_dflash || is_q4_mtp || kind == "dfusion")
                    },
                    tree: None,
                    matrix: formats::served(&m.id).and_then(|(c, _)| c.draft_fp8).map(|fp8| {
                        use crate::synapse::ffi::SynDataType::{Bf16, Fp8_143};
                        if fp8 { Fp8_143 } else { Bf16 }
                    }),
                    checkpoint: dir.as_deref().and_then(dir_name),
                }
            }),
            vision: m.vision.is_some(),
            hbm_bytes: None,
        }
    }

    /// Data types of model `idx`'s step graph under `facts` (built once per precision / form).
    fn step_dtypes(
        &self,
        idx: usize,
        facts: &RunFacts,
    ) -> Option<crate::engine::qwen3_traffic::StepDtypes> {
        let key = (
            idx,
            facts.fp8_weights,
            facts.moe_routed,
            facts.kv_name(),
            format!(
                "{:?} {:?} {} {}",
                facts.moe_slots, facts.lm_head, facts.fp8_moe_experts, facts.lbf16_weights
            ),
        );
        if let Some(v) = self.dtypes.lock().unwrap().get(&key) {
            return v.clone();
        }
        let spec = readout::run_spec(&self.models[idx].spec, facts);
        // a graph description only; a shape the builders refuse yields no data types
        let v = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::engine::qwen3_traffic::step_dtypes(&spec)
        }))
        .ok()
        .flatten();
        self.dtypes.lock().unwrap().insert(key, v.clone());
        v
    }

    fn model_desc_with(&self, idx: usize, facts: &RunFacts) -> String {
        let m = &self.models[idx];
        let dt = self.step_dtypes(idx, facts);
        readout::model_desc_json(
            &m.id,
            &dir_name(&m.dir).unwrap_or_else(|| m.id.clone()),
            &m.spec,
            m.max_ctx,
            facts,
            dt.as_ref(),
        )
    }

    fn engine_info_json(&self, idx: usize, startup_s: Option<f64>) -> String {
        let m = &self.models[idx];
        let facts = self.run_facts(idx);
        let desc = self.model_desc_with(idx, &facts);
        let (greedy, sampled, loaded, greedy_only) = readout::method_set(facts.drafter.as_ref());
        let selectable = readout::selectable_methods(facts.drafter.as_ref(), self.spec_off_ok(idx));
        let startup_str = startup_s
            .filter(|_| facts.from_engine)
            .map(|v| format!(",\"startup_s\":{v:.1}"))
            .unwrap_or_default();
        format!(
            "{{\"model\":{},\"precision\":{},\"n_ctx\":{},\"greedy\":{},\"sampled\":{},\
             \"methods\":{},\"greedy_only\":[{}],\"selectable\":{},\"speculative\":{},\"build\":{}{startup_str},\
             \"context_budget\":{{\"total\":{},\"slots\":{},\"per_slot\":{}}},\"model_desc\":{desc}}}",
            jq(&m.id),
            jq(readout::precision_word(&facts)),
            m.max_ctx,
            jq(&greedy),
            jq(&sampled),
            jq(&loaded),
            greedy_only
                .iter()
                .map(|g| jq(g))
                .collect::<Vec<_>>()
                .join(","),
            jq_list(&selectable),
            facts.drafter.is_some(),
            jq(&format!("gaudium-rust {}", crate::version())),
            m.ctx_budget.total,
            m.ctx_budget.slots,
            m.max_ctx,
        )
    }

    fn hello_json(&self) -> String {
        let (res_idx, state_str, warmup_s) = {
            let s = self.slot.lock().unwrap();
            (
                s.resident_idx.unwrap_or(0),
                s.lifecycle.as_str(),
                s.last_warmup_s,
            )
        };
        let m = &self.models[res_idx];
        let facts = self.run_facts(res_idx);
        let info = self.engine_info_json(res_idx, warmup_s);
        let desc = self.model_desc_with(res_idx, &facts);
        let (greedy, sampled, loaded, greedy_only) = readout::method_set(facts.drafter.as_ref());
        let selectable = readout::selectable_methods(facts.drafter.as_ref(), self.spec_off_ok(res_idx));
        format!(
            "{{\"type\":\"hello\",\"backend\":\"engine\",\"model\":{},\"n_ctx\":{},\"vision\":{},\
             \"speculative\":{},\"logprobs\":{},\"precision\":{},\
             \"methods\":{{\"greedy\":{},\"sampled\":{},\"loaded\":{},\"greedy_only\":[{}],\"selectable\":{}}},\
             \"engine_info\":{info},\"model_desc\":{desc},\
             \"build\":{},\"supports_inject\":false,\"mock_card\":false,\
             \"state\":{},\"ui\":{{\"root\":\"gaudium\",\"gaudium\":\"/\",\"llama\":null}},\
             \"api\":{{\"events\":\"/gaudium/events\",\"live\":\"/gaudium/live\",\"observatory\":\"/gaudium/observatory\",\"waterfall\":\"/gaudium/waterfall\",\"engine\":\"/gaudium/engine\",\
             \"count_tokens\":\"/gaudium/count_tokens\",\"version\":1}}}}",
            jq(&m.id),
            m.max_ctx,
            facts.vision,
            facts.drafter.is_some(),
            self.host_readout(res_idx),
            jq(readout::precision_word(&facts)),
            jq(&greedy),
            jq(&sampled),
            jq(&loaded),
            greedy_only.iter().map(|g| jq(g)).collect::<Vec<_>>().join(","),
            jq_list(&selectable),
            jq(&format!("gaudium-rust {}", crate::version())),
            jq(state_str),
        )
    }

    fn engine_status_json(&self, include_type: bool) -> String {
        // per-model facts first: `run_facts` takes the slot lock itself
        let per_model: Vec<(bool, &'static str, String, String, Vec<String>)> = (0..self.models.len())
            .map(|i| {
                let f = self.run_facts(i);
                let (g, smp, _, _) = readout::method_set(f.drafter.as_ref());
                let sel = readout::selectable_methods(f.drafter.as_ref(), self.spec_off_ok(i));
                (f.drafter.is_some(), readout::precision_word(&f), g, smp, sel)
            })
            .collect();
        let s = self.slot.lock().unwrap();
        let res_idx = s.resident_idx.unwrap_or(0);
        let state_for_s = s.since.elapsed().as_secs();
        let idle_for_s = s.last_activity.elapsed().as_secs();
        let active_reqs = s.active_requests;
        let waiting_total: u64 = s.waiting.iter().sum();
        let state_str = s.lifecycle.as_str();
        let detail = s.detail.clone();
        let hold = s.hold;
        let switch_hold_left_s = match s.lifecycle {
            Lifecycle::Ready(r) => {
                let hold = self.models.get(r).map_or(Duration::ZERO, |m| m.switch_hold);
                let rem = hold.saturating_sub(s.since.elapsed());
                u64::try_from(rem.as_millis().saturating_add(999) / 1000).unwrap_or(u64::MAX)
            }
            _ => 0,
        };
        let admin_parked = s.admin_parked;
        let load = s.loads.json(|i| self.models[i].id.clone());
        let switches = s.switches;
        let last_switch_s = s.last_switch_s;
        let last_warmup_s = s.last_warmup_s;
        let last_error = match &s.lifecycle {
            Lifecycle::Failed(err) => err.clone(),
            _ => String::new(),
        };
        let resident_id = self.models[res_idx].id.clone();
        let switching_to = match s.lifecycle {
            Lifecycle::Loading(idx) if Some(idx) != s.resident_idx => {
                Some(self.models[idx].id.clone())
            }
            Lifecycle::Stopping | Lifecycle::Parked | Lifecycle::Loading(_) => {
                s.switching_for.map(|idx| self.models[idx].id.clone())
            }
            _ => None,
        };
        let mut models_arr = String::from("[");
        for (i, m) in self.models.iter().enumerate() {
            if i > 0 {
                models_arr.push(',');
            }
            let mstate = match &s.lifecycle {
                Lifecycle::Ready(r) if *r == i => "ready",
                Lifecycle::Loading(r) if *r == i => "loading",
                Lifecycle::Failed(_) if s.resident_idx == Some(i) => "failed",
                _ => "parked",
            };
            let is_res = s.resident_idx == Some(i) && matches!(s.lifecycle, Lifecycle::Ready(_));
            models_arr.push_str(&format!(
                "{{\"id\":{},\"state\":{},\"resident\":{},\"running\":{},\"waiting\":{},\"n_ctx\":{},\"switch_hold_s\":{},\"vision\":{},\"speculative\":{},\"precision\":{},\"greedy\":{},\"sampled\":{},\"selectable\":{}}}",
                jq(&m.id),
                jq(mstate),
                is_res,
                if is_res { active_reqs } else { 0 },
                s.waiting.get(i).copied().unwrap_or(0),
                m.max_ctx,
                m.switch_hold.as_secs(),
                m.vision.is_some(),
                per_model[i].0,
                jq(per_model[i].1),
                jq(&per_model[i].2),
                jq(&per_model[i].3),
                jq_list(&per_model[i].4),
            ));
        }
        models_arr.push(']');
        drop(s);

        let info = self.engine_info_json(res_idx, last_warmup_s);
        // the mock engine (`--mock-engine`) never holds the card
        let mock = self.cfg.mock_engine.is_some();
        let mut state_str = state_str;
        let mut detail = detail;
        let holds = !mock && (state_str == "ready" || state_str == "loading");
        let owner = self
            .cfg
            .card_queue
            .as_ref()
            .map_or("server/gaudium-rust", |c| c.owner.as_str());
        let mut holder = if holds { Some(owner.to_string()) } else { None };
        // jobs that wait: this server's own requests, or (in the card queue) the other tickets
        let mut waiting_jobs = waiting_total;
        // a member of the card queue: where it stands there, and who has the card
        let mut card_queue = String::new();
        if let Some(cq) = &self.card {
            let q = cq.status(last_warmup_s);
            if let Some((st, d)) = q.show {
                state_str = st;
                detail = d;
            }
            holder = q.other_holder.or(q.holds.then(|| owner.to_string()));
            waiting_jobs = q.waiters;
            card_queue = format!(",\"card_queue\":{}", q.json);
        }
        let holder_str = jq(holder.as_deref().unwrap_or(""));
        let card_holder_str = holder.as_deref().map_or("null".into(), jq);
        let owner = jq(owner);
        let warmup_val = last_warmup_s
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "null".into());
        // the last measured start of this process; unknown (null) before the first one
        let expected_ready = warmup_val.clone();
        // outside the queue the only idle rule: release after `--idle-park` seconds idle
        let (yield_s, release_s) = match &self.cfg.card_queue {
            Some(c) => (c.limits.yield_s, c.limits.release_s),
            None => (self.cfg.idle_park_secs, self.cfg.idle_park_secs),
        };
        let idle_yield = if yield_s > 0 {
            format!("\"idle_yield_s\":{yield_s},")
        } else {
            String::new()
        };

        let busy_now = crate::live_report::current_busy();
        let busy_json = match &busy_now {
            Some((secs, what)) => format!("\"busy\":{},\"busy_for_s\":{secs},", jq(what)),
            None => "\"busy\":null,\"busy_for_s\":null,".into(),
        };

        let mut out = String::with_capacity(1024);
        out.push('{');
        if include_type {
            out.push_str("\"type\":\"engine\",");
        }
        // the card's power, temperature and utilization (`--card-telemetry`), when sampled
        if let Some(t) = telemetry::active() {
            out.push_str(&format!("\"telemetry\":{},", t.json()));
        }
        out.push_str(&format!(
            "\"available\":true,\"mock\":{mock},\"state\":{},\"detail\":{},\"state_for_s\":{},{busy_json}\
             \"holder\":{holder_str},\"owner\":{owner},\"waiting_jobs\":{waiting_jobs},\
             \"idle_s\":{idle_for_s},\"idle_for_s\":{idle_for_s},{idle_yield}\
             \"idle_release_s\":{},\"idle_park_s\":{},\
             \"expected_ready_s\":{expected_ready},\"last_warmup_s\":{warmup_val},\"last_start_to_ready_s\":{warmup_val},\
             \"last_error\":{},\"info\":{info},\
             \"hold\":{hold},\"switch_hold_left_s\":{switch_hold_left_s},\"admin_parked\":{admin_parked},\"running\":{active_reqs},\"residency\":\"swap\",\"resident\":{},\
             \"switching_to\":{},\"load\":{load},\"switches\":{switches},\"last_switch_s\":{},\"models\":{models_arr},\
             \"card\":{{\"owner\":{owner},\"holder\":{card_holder_str},\"waiting_jobs\":{waiting_jobs}}}{card_queue}}}",
            jq(state_str),
            jq(&detail),
            state_for_s,
            release_s,
            self.cfg.idle_park_secs,
            jq(&last_error),
            jq(&resident_id),
            switching_to.as_deref().map(jq).unwrap_or_else(|| "null".into()),
            last_switch_s
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "null".into()),
        ));
        out
    }

    /// Hands the event stream the launch waterfall's new frames (once: the hub sends them to
    /// every listener).
    fn publish_waterfall(&self) {
        if crate::synapse::waterfall::pending() {
            let w = crate::synapse::waterfall::drain();
            if !w.frames.is_empty() {
                self.hub.publish(readout::waterfall_json(&w, Some("waterfall")));
            }
        }
    }

    fn live_snapshot_json(&self) -> String {
        let (last_live, last_req) = {
            let s = self.slot.lock().unwrap();
            (s.last_live_json.clone(), s.last_request_json.clone())
        };
        let mut out = format!(
            "{{\"hello\":{},\"engine\":{}",
            self.hello_json(),
            self.engine_status_json(true),
        );
        if let Some(r) = last_req {
            out.push_str(&format!(",\"request\":{r}"));
        }
        if let Some(live) = last_live {
            out.push_str(&format!(",\"live\":{live}"));
        }
        out.push_str(&format!(",\"seq\":{}}}", self.hub.last_seq()));
        out
    }

    /// The slots of the resident model: one per lane (`--parallel`), each with its state and its
    /// request, and what the model runs as.
    fn slots_json(&self) -> String {
        let (active, idx) = {
            let s = self.slot.lock().unwrap();
            (s.active_requests, s.resident_idx.unwrap_or(0))
        };
        let m = &self.models[idx];
        let facts = self.run_facts(idx);
        let (greedy, sampled, _, _) = readout::method_set(facts.drafter.as_ref());
        let kv_cache = (!m.is_embedding && m.spec.n_full_attention_layers() > 0)
            .then(|| facts.kv_name());
        let view = if m.lanes > 1 {
            self.lanes.view(idx)
        } else {
            Vec::new()
        };
        let mut out = String::from("[");
        for lane in 0..m.lanes.max(1) {
            if lane > 0 {
                out.push(',');
            }
            let v = view.get(lane);
            let state = v.map_or(
                if m.lanes <= 1 && active > 0 {
                    "busy"
                } else {
                    "free"
                },
                |v| v.state,
            );
            let processing = if m.lanes > 1 {
                state != "free"
            } else {
                active > 0
            };
            out.push_str(&format!(
                "{{\"id\":{lane},\"is_processing\":{processing},\"state\":{},\"model\":{},\"n_ctx\":{},\
                 \"speculative\":{},\"precision\":{},\"greedy\":{},\"sampled\":{},\"loaded\":{}",
                jq(state),
                jq(&m.id),
                m.max_ctx,
                facts.drafter.is_some(),
                jq(readout::precision_word(&facts)),
                jq(&greedy),
                jq(&sampled),
                facts.from_engine,
            ));
            if let Some(name) = kv_cache {
                out.push_str(&format!(",\"kv_cache\":{}", jq(name)));
            }
            if let Some(v) = v.filter(|v| v.job.is_some()) {
                out.push_str(&format!(
                    ",\"job\":{},\"prompt_tokens\":{},\"reused_tokens\":{},\"generated\":{}",
                    v.job.unwrap_or(0),
                    v.prompt_tokens,
                    v.reused,
                    v.generated
                ));
            }
            out.push('}');
        }
        out.push(']');
        out
    }

    /// Publishes a `request` event of request `job` and keeps it for `/gaudium/live` and as that
    /// request's newest event in the recent-requests table (`/gaudium/requests`).
    fn publish_request(&self, job: u64, json: String) {
        self.recent.record(job, &json);
        self.slot.lock().unwrap().last_request_json = Some(json.clone());
        self.hub.publish(json);
    }

    fn model_entry_json(&self, idx: usize) -> String {
        let m = &self.models[idx];
        let facts = self.run_facts(idx);
        let (greedy, sampled, _, _) = readout::method_set(facts.drafter.as_ref());
        let s = self.slot.lock().unwrap();
        let (status_val, resident) = match &s.lifecycle {
            Lifecycle::Ready(r) if *r == idx => ("loaded", true),
            Lifecycle::Loading(r) if *r == idx => ("loading", false),
            Lifecycle::Failed(_) if s.resident_idx == Some(idx) => ("failed", false),
            _ if self.refusal(idx).is_some() => ("failed", false),
            _ => ("unloaded", false),
        };
        drop(s);

        let n_ctx_train = m.n_ctx_train.map_or("null".to_string(), |n| n.to_string());
        let n_ctx_max = m.n_ctx_max.map_or("null".to_string(), |n| n.to_string());
        // both API shapes in one object: `object`, `owned_by` and `created` (OpenAI), `type`,
        // `display_name` and `created_at` (Messages); the two share `id` and clash nowhere
        let mut out = format!(
            "{{\"id\":{},\"object\":\"model\",\"owned_by\":\"gaudium\",\"created\":{MODEL_CREATED},\
             \"type\":\"model\",\"display_name\":{},\"created_at\":{},\
             \"context_length\":{},\"architecture\":{{\"input_modalities\":{}}},\
             \"meta\":{{\"n_ctx_train\":{n_ctx_train},\"n_ctx_max\":{n_ctx_max},\"speculative\":{},\"precision\":{},\
             \"greedy\":{},\"sampled\":{},\"family\":{},\"layers\":{},\"hidden\":{}",
            jq(&m.id),
            jq(&m.id),
            jq(MODEL_CREATED_AT),
            m.max_ctx,
            input_modalities_json(m),
            facts.drafter.is_some(),
            jq(readout::precision_word(&facts)),
            jq(&greedy),
            jq(&sampled),
            jq(&format!("{:?}", m.spec.family)),
            m.spec.n_layers,
            m.spec.hidden,
        );
        out.push_str(&format!(
            ",\"embedding\":{},\"pooling\":{}",
            m.is_embedding,
            jq(m.pooling.as_str())
        ));
        if !m.is_embedding {
            // the configured total, the slots it is split over and one slot's share
            // (`context_length` above is that share, the limit of one request)
            out.push_str(&format!(
                ",\"context_budget\":{{\"total\":{},\"slots\":{},\"per_slot\":{}}}",
                m.ctx_budget.total, m.ctx_budget.slots, m.max_ctx
            ));
        }
        if let Some(d) = &facts.drafter {
            out.push_str(&format!(",\"drafter\":{}", jq(&d.kind)));
        }
        out.push('}');
        if self.models.len() > 1 {
            out.push_str(&format!(
                ",\"status\":{{\"value\":{}}},\"resident\":{}",
                jq(status_val),
                resident
            ));
        }
        out.push('}');
        out
    }

    // A checkpoint may have a graph alias and a Direct batch alias. Only
    // advertise host-side controls when the selected worker returns rows.
    fn host_readout(&self, idx: usize) -> bool {
        let m = &self.models[idx];
        if m.is_embedding {
            return false;
        }
        if let Some(readout) = self.comparison.as_ref().and_then(|c| c.host_readout(&m.id)) {
            return readout;
        }
        crate::engine::has_logprob_readout(m.spec.family, m.lanes)
    }

    fn is_direct(&self, idx: usize) -> bool {
        self.comparison.as_ref().is_some_and(|owner| owner.direct_alias(&self.models[idx].id))
    }

    /// Whether the engine of model `idx` can run one request without its drafter
    /// (`gaudium_method: "0"`).
    fn spec_off_ok(&self, idx: usize) -> bool {
        let m = &self.models[idx];
        crate::engine::spec_off_per_request(m.spec.family, m.lanes, self.is_direct(idx))
    }

    /// The tokens a request of model `idx` bans for the model: its suppressed ones, where a
    /// Direct engine does not mask them on the card. The graph engines do not suppress tokens.
    fn host_bans(&self, idx: usize) -> &[u32] {
        let m = &self.models[idx];
        if self.is_direct(idx) && !crate::engine::direct_masks_suppressed(m.spec.family) {
            &m.suppressed
        } else {
            &[]
        }
    }

    fn offers_ghosts(&self, idx: usize) -> bool {
        self.cfg.ghost_drafts
            && (if self.is_direct(idx) {
                true
            } else {
                // a graph-path engine whose speculative steps report no drafts offers none
                crate::engine::option_support::honours(
                    self.models[idx].spec.family,
                    crate::engine::option_support::LoadOption::GhostDrafts,
                )
                .is_ok()
            })
            && (!self.is_direct(idx)
                || self.run_facts(idx).drafter.is_some()
                    && self
                        .comparison
                        .as_ref()
                        .is_some_and(|c| c.preview_worker(&self.models[idx].id)))
    }

    fn props_json(&self, idx: usize, include_router: bool) -> String {
        let m = &self.models[idx];
        let speculative = self.run_facts(idx).drafter.is_some();
        let gd = m.gen_defaults;
        let (d_temp, d_top_k, d_top_p) = (gd.temperature, gd.top_k, gd.top_p);
        // tools reach the model through its own chat template (or the Qwen4 protocol)
        let tools = m.qwen4_protocol || m.chat.as_ref().is_some_and(|t| t.supports_tools);
        // the reasoning-effort levels of the template (the verified plan keeps each of them), or
        // the protocol's own levels
        let (effort_on, effort_levels) = if m.qwen4_protocol {
            (true, chat::QWEN4_EFFORT_LEVELS.to_vec())
        } else {
            let effort = m.chat.as_ref().map_or(EffortLevels::NONE, |t| t.effort);
            (effort.supported(), effort.advertised())
        };
        let effort_levels = format!(
            "[{}]",
            effort_levels.into_iter().map(jq).collect::<Vec<_>>().join(",")
        );
        let family = jq(template_family(m.spec.family));
        // what a request's images and videos must fit (the Web UI sizes its estimates by it)
        let vision = m.vision.is_some();
        let video = m.vision.as_ref().is_some_and(|v| v.spec.video.is_some());
        // what a request's audio clips must fit (the Web UI's recorder stops at the clip limit)
        let audio = m.audio.is_some();
        let audio_limits = match &m.audio {
            Some(a) => format!(
                "{{\"max_clip_s\":{},\"max_clip_tokens\":{},\"max_tokens\":{},\"rate\":{}}}",
                a.max_clip_s(),
                a.budget.clip_tokens,
                a.budget.request_tokens,
                crate::audio::RATE
            ),
            None => "null".into(),
        };
        let vision_limits = match &m.vision {
            Some(v) => format!(
                "{{\"max_patches\":{},\"max_tokens\":{},\"patch\":{},\"merge\":{},\"min_pixels\":{},\
                 \"max_pixels\":{},\"max_file_bytes\":{},\"max_items\":{},\"max_request_bytes\":{},\"video\":{}}}",
                v.max_patches,
                v.max_tokens,
                v.spec.patch,
                v.spec.merge,
                v.spec.min_pixels,
                v.spec.max_pixels,
                v.limits.max_bytes,
                v.limits.max_items,
                MAX_REQUEST_BODY_BYTES,
                match v.spec.video {
                    Some(x) => format!(
                        "{{\"fps\":{},\"min_frames\":{},\"max_frames\":{},\"min_pixels\":{},\"max_pixels\":{}}}",
                        x.fps, x.min_frames, x.max_frames, x.min_pixels, x.max_pixels
                    ),
                    None => "null".into(),
                },
            ),
            None => "null".into(),
        };
        let mut out = format!(
            "{{\"default_generation_settings\":{{\"n_ctx\":{},\"params\":{{\"seed\":-1,\"temperature\":{d_temp},\
             \"top_k\":{d_top_k},\"top_p\":{d_top_p},\"min_p\":0.0,\"max_tokens\":-1,\"n_predict\":-1,\"stream\":false,\
             \"timings_per_token\":false,\"reasoning_format\":\"auto\",\"speculative\":{speculative},\
             \"samplers\":[\"top_k\",\"top_p\",\"min_p\",\"temperature\"]}}}},\
             \"total_slots\":{},\"model_alias\":{},\"model_path\":{},\
             \"modalities\":{{\"vision\":{vision},\"audio\":{audio},\"video\":{video}}},\
             \"vision\":{vision_limits},\"audio\":{audio_limits},\
             \"endpoint_slots\":true,\"endpoint_props\":false,\"endpoint_metrics\":false,\"ui\":{},\
             \"ui_settings\":{{}},\"chat_template\":{family},\
             \"chat_template_caps\":{{\"supports_string_content\":true,\"supports_typed_content\":true,\
             \"supports_tools\":{tools},\"supports_tool_calls\":{tools},\"supports_parallel_tool_calls\":{tools},\
             \"supports_system_role\":true,\"supports_preserve_reasoning\":true,\"supports_reasoning_effort\":{effort_on},\
             \"supports_object_arguments\":false,\"reasoning_effort_levels\":{effort_levels}}},\
             \"bos_token\":{},\"eos_token\":{},\"build_info\":{},\"is_sleeping\":false,\
             \"cors_proxy_enabled\":{},\"a2ui\":{},\"xray\":{}",
            m.max_ctx,
            m.lanes.max(1),
            jq(&m.id),
            jq(&m.dir.display().to_string()),
            self.cfg.ui_dir.is_some(),
            jq(m.chat.as_ref().map_or("", |t| t.token("bos_token"))),
            jq(m.chat.as_ref().map_or("<|im_end|>", |t| t.token("eos_token"))),
            jq(&format!("gaudium-rust {}", crate::version())),
            self.proxy.enabled(),
            a2ui::capabilities_json(self.cfg.a2ui, false),
            self.cfg.xray,
        );
        // the repetition guard as the server runs it (a request may set its own)
        out.push_str(&format!(",\"loop_guard\":{}", self.cfg.loop_guard.props_json()));
        if m.is_embedding {
            out.push_str(&format!(
                ",\"embedding\":true,\"pooling\":{},\"embed_batch\":{}",
                jq(m.pooling.as_str()),
                m.embed_batch
            ));
        }
        // (only a server with a feature on the NIC cores says so: nothing is added without one)
        weight_control::props(self, idx, &mut out);
        out.push_str(&insight::props_member(
            self.insight_off(idx).as_deref(),
            &self.models[idx].id,
            self.models[idx].spec.family,
            self.is_direct(idx),
        ));
        out.push_str(&crate::engine::option_support::props_member(self.insight_off(idx).as_deref()));
        // (only a server started with --ghost-drafts says so: nothing is added without it)
        out.push_str(&ghost::props_member(self.offers_ghosts(idx)));
        // what this model is and how it runs (the same description the event stream carries)
        out.push_str(&format!(
            ",\"model_desc\":{}",
            self.model_desc_with(idx, &self.run_facts(idx))
        ));
        // prefix reuse of this model's engine while it is on the card (null: not loaded, or an
        // engine that prefills every prompt whole)
        let prefix = {
            let s = self.slot.lock().unwrap();
            match (&s.lifecycle, s.prefix) {
                (Lifecycle::Ready(r), Some(p)) if *r == idx => readout::prefix_json(&p),
                _ => "null".to_string(),
            }
        };
        out.push_str(&format!(",\"prefix_cache\":{prefix}"));
        if self.cfg.turn_prefill {
            out.push_str(&format!(",\"turn_prefill\":{}", self.turn.json()));
        }
        // the host-RAM tier: what it holds for every model (null: off), and the resident
        // engine's measured rates while this model is on the card
        // (null too for a model whose engine keeps nothing in it)
        let takes_ram = self.is_direct(idx)
            || crate::engine::option_support::honours(
                self.models[idx].spec.family,
                crate::engine::option_support::LoadOption::CacheRam,
            )
            .is_ok();
        // (a Direct worker's prompts are in its own store, within this server's budget)
        let own = {
            let s = self.slot.lock().unwrap();
            s.prefix.filter(|_| matches!(&s.lifecycle, Lifecycle::Ready(r) if *r == idx)).and_then(|p| p.host)
        };
        let cache_ram = match (own, self.host_cache.as_ref().filter(|_| takes_ram)) {
            (Some(own), _) => {
                let (store, facts) = own.get();
                readout::cache_ram_json(&store, Some(&facts))
            }
            (None, Some(c)) => {
                let facts = {
                    let s = self.slot.lock().unwrap();
                    match (&s.lifecycle, s.host_tier) {
                        (Lifecycle::Ready(r), Some(f)) if *r == idx => Some(f),
                        _ => None,
                    }
                };
                readout::cache_ram_json(&c.stats(), facts.as_ref())
            }
            (None, None) => "null".to_string(),
        };
        out.push_str(&format!(",\"cache_ram\":{cache_ram}"));
        if include_router && self.models.len() > 1 {
            out.push_str(",\"role\":\"router\",\"max_instances\":1,\"models_autoload\":true");
        }
        out.push('}');
        out
    }

    /// Ensures `target_idx` is loaded and resident on Gaudi 2, cleanly parking any previous model.
    fn ensure_loaded(&self, target_idx: usize, force_unpark: bool) -> Result<(), String> {
        self.ensure_loaded_with(target_idx, force_unpark, &|| false, &|| false)
    }

    /// Waiting for a queue grant and preparing a loaded engine have separate cancellation
    /// observations. TCP read-side EOF is used by the queue wait only.
    fn ensure_loaded_with(
        &self,
        target_idx: usize,
        force_unpark: bool,
        wait_cancelled: &dyn Fn() -> bool,
        prepare_cancelled: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        // TODO(rusty-bends-overhaul): a refused model never takes the card or stops another one.
        if let Some(why) = self.refusal(target_idx) {
            return Err(why.into());
        }
        let open = |cfg: &Qwen3Config| {
            let unedited;
            let cfg = if self.is_direct(target_idx) {
                unedited = self.edited(target_idx, cfg)?;
                &unedited
            } else {
                cfg
            };
            if let Some(selected) = &self.comparison {
                let id = &self.models[target_idx].id;
                match selected {
                    direct::Comparison::Direct(owner) => return owner.load(cfg),
                    direct::Comparison::DSpine {h6,nic,..} => {
                        #[cfg(all(target_os="linux",target_arch="x86_64"))]
                        return crate::engine::qwen3::direct::load(cfg,h6,nic.as_deref(),cfg.vision_max_patches>0);
                        #[cfg(not(all(target_os="linux",target_arch="x86_64")))]
                        {let _=(h6,nic);return Err("--q3-direct requires Linux x86-64".into())}
                    }
                    direct::Comparison::Aliases(routes) => {
                        if let Some(owner) = routes.get(id).filter(|_| self.cfg.mock_engine.is_none()) {
                            // The existing card_op guard already retired the old
                            // owner and checked the grant before reaching here.
                            return owner.load(cfg, self.card.as_deref().map(|queue| queue.config()));
                        }
                    }
                    direct::Comparison::WaveSteps => {}
                }
            }
            match self.cfg.mock_engine {
                Some(tok_s) => crate::engine::mock::MockEngine::load(cfg, tok_s)
                    .map(|e| Box::new(e) as Box<dyn GenEngine>),
                None => load_engine(cfg),
            }
        };
        // a model that makes its own probes (`--mind-reader auto`) makes them at this load, in
        // the model's own chat form, before the first request can reach it
        let m = &self.models[target_idx];
        // "reasoning off" is the least reasoning the chat form can be asked for: the flag where
        // the template reads it or has an off level, else the lowest of its effort levels
        let least = m.chat.as_ref().map_or(crate::core::effort::OFF, |t| t.least_effort());
        let prompt = |text: &str, think: bool| {
            let switch = match (think, least) {
                (false, level) if level != crate::core::effort::OFF => format!("\"reasoning_effort\":\"{level}\""),
                _ => format!("\"chat_template_kwargs\":{{\"enable_thinking\":{think}}}"),
            };
            let body = crate::json::parse_json(&format!(
                "{{\"messages\":[{{\"role\":\"user\",\"content\":{}}}],{switch}}}",
                crate::json::quote_json(text)
            )).map_err(|e| format!("calibration prompt: {e}"))?;
            let rendered = render_prompt(m, &body)?;
            tokenize_prompt_with_media(m, &rendered, false, None).map(|(ids, _, _)| ids)
        };
        let chat = crate::engine::insight::calibrate::Chat {
            tokenizer: &m.tokenizer,
            prompt: &prompt,
            think_open: &m.format.think_open,
            think_close: &m.format.think_close,
            eos: &m.extra_eos_ids,
        };
        let chat = direct::makes_probes(&self.cfg, &m.id, self.is_direct(target_idx)).map(|()| &chat);
        self.ensure_loaded_using(target_idx, force_unpark, wait_cancelled, prepare_cancelled, |cfg| {
            crate::engine::insight::calibrate::load(Some(&m.id), cfg, chat, &open)
        })
    }

    /// `cfg` for a load of the Direct model `idx`: from the checkpoint, or from a folder with the edits
    /// of `--weight-patch` and of the live patch in use. The slot keeps that folder and what it is.
    // TODO(rusty-bends-overhaul): the selection the slot names is the one the loaded weights have.
    fn edited(&self, idx: usize, cfg: &Qwen3Config) -> Result<Qwen3Config, String> {
        // (a load that measures the unedited model has no patches)
        let (live, ready) = match cfg.live_patches.is_empty() {
            true => Default::default(),
            false => {
                let weights = &mut self.slot.lock().unwrap().weight_selection;
                (weights.wanted(idx), weights.ready.take())
            }
        };
        let (cfg, view) = crate::weight_patch::view::direct(cfg, &live, ready)?;
        let mut s = self.slot.lock().unwrap();
        s.weight_selection.selection = live;
        s.weight_selection.view = view;
        Ok(cfg)
    }

    fn ensure_loaded_using(
        &self,
        target_idx: usize,
        force_unpark: bool,
        wait_cancelled: &dyn Fn() -> bool,
        prepare_cancelled: &dyn Fn() -> bool,
        load: impl FnOnce(&Qwen3Config) -> Result<Box<dyn GenEngine>, String>,
    ) -> Result<(), String> {
        self.ensure_loaded_using_with_stop(
            target_idx,
            force_unpark,
            wait_cancelled,
            prepare_cancelled,
            &crate::signals::term_requested,
            load,
        )
    }

    fn ensure_loaded_using_with_stop(
        &self,
        target_idx: usize,
        force_unpark: bool,
        wait_cancelled: &dyn Fn() -> bool,
        prepare_cancelled: &dyn Fn() -> bool,
        prepare_stopping: &dyn Fn() -> bool,
        load: impl FnOnce(&Qwen3Config) -> Result<Box<dyn GenEngine>, String>,
    ) -> Result<(), String> {
        // a batch request never loads a model or waits for the card: it runs on a resident one
        if batches::in_batch() {
            let s = self.slot.lock().unwrap();
            let ready = !s.admin_parked
                && matches!(s.lifecycle, Lifecycle::Ready(cur) if cur == target_idx)
                && s.engine.is_some();
            if !ready {
                drop(s);
                batches::defer();
                return Err("a batch request waits for its model to be resident".into());
            }
        }
        // a member of the card queue waits for its turn before it takes the card's operations; a
        // turn that went again in between (the idle rules, a park) is waited for once more
        let _claim = self.cancel_turn_prefill();
        let _want = self.card.as_ref().map(|cq| cq.want());
        let _op = loop {
            if let Some(cq) = &self.card {
                let ready = {
                    let s = self.slot.lock().unwrap();
                    if let Some(err) = &s.teardown_failed {
                        return Err(err.clone());
                    }
                    if s.admin_parked && !force_unpark {
                        return Err("engine is parked (card released); click Start or POST /gaudium/engine {\"action\":\"start\"} to resume".into());
                    }
                    matches!(s.lifecycle, Lifecycle::Ready(cur) if cur == target_idx)
                        && s.engine.is_some()
                };
                if force_unpark {
                    cq.set_parked(false);
                }
                if !ready {
                    cq.wait_turn(wait_cancelled)?;
                }
            }
            let op = self.card_op.lock().unwrap();
            // The comparison lease ends with this process. A client or admin
            // request waiting on the operation lock must not reopen the
            // device after shutdown has parked its owner.
            if self.comparison.is_some() && crate::signals::term_requested() {
                return Err("Qwen4 comparison server is shutting down".into());
            }
            if self.card.as_ref().map_or(true, |cq| cq.has_turn()) {
                break op;
            }
        };
        let need_drop_prev;
        let load_stop;
        {
            let mut s = self.slot.lock().unwrap();
            if let Some(err) = &s.teardown_failed {
                return Err(err.clone());
            }
            if s.admin_parked && !force_unpark {
                return Err("engine is parked (card released); click Start or POST /gaudium/engine {\"action\":\"start\"} to resume".into());
            }
            let disabled = s.disabled_taps.get(&target_idx).copied().unwrap_or_default();
            let weights = !self.is_direct(target_idx) || s.weight_selection.selection == s.weight_selection.wanted(target_idx);
            if weights && disabled == s.loaded_taps_off && matches!(s.lifecycle, Lifecycle::Ready(cur) if cur == target_idx)
                && s.engine.is_some()
            {
                s.last_activity = Instant::now();
                return Ok(());
            }
            if s.active_requests > 0 {
                s.switching_for = None;
                return Err("cannot switch resident model while a request is active".into());
            }
            need_drop_prev = s.engine.is_some();
            let by = s.loads.begin(target_idx, force_unpark);
            eprintln!("[server] loading model '{}', asked by {}", self.models[target_idx].id, by.words());
            if need_drop_prev {
                s.lifecycle = Lifecycle::Stopping;
                s.switching_for = Some(target_idx);
                s.detail = format!(
                    "releasing card before loading {}",
                    self.models[target_idx].id
                );
                s.since = Instant::now();
                // what the card holds for its conversation goes to host memory first
                if let Some(e) = s.engine.as_mut() {
                    e.before_release();
                }
                let prev_eng = s.engine.take().expect("need_drop_prev checked above");
                s.lifecycle = Lifecycle::Parked;
                s.hbm_bytes = None;
                s.facts = None;
                s.prefix = None;
                s.host_tier = None;
                drop(s);
                // the old model's release can take seconds: clients see the switch start now
                self.publish_engine_event();
                self.finish_engine_drop(prev_eng, "model switch")?;
                s = self.slot.lock().unwrap();
                if !is_backend_card_released(s.lifecycle.as_backend_state()) {
                    return Err("verified card-release invariant failed before switching model".into());
                }
            }
            if !can_switch_resident_model(s.active_requests, s.lifecycle.as_backend_state()) {
                return Err("verified single-resident guard refused card switch".into());
            }
            s.admin_parked = false;
            s.resident_idx = Some(target_idx);
            s.decode_recipes.clear();
            s.idle_due = false;
            self.turn.clear();
            // TODO(rusty-bends-overhaul): change tap selection only after the previous engine drains.
            s.loaded_taps_off = disabled;
            crate::nic::options::select_disabled(disabled);
            s.lifecycle = Lifecycle::Loading(target_idx);
            load_stop = {
                let mut stop = self.turn.load_stop.lock().unwrap();
                *stop = stop.next();
                stop.clone()
            };
            s.detail = format!("loading {} onto Gaudi 2", self.models[target_idx].id);
            s.since = Instant::now();
        }
        if need_drop_prev {
            crate::hostmem::trim_allocator_heap();
        }
        self.publish_engine_event();

        // a member of the queue opens the device only where the verified state machine says
        // (after the grant, or a reopen that keeps the lock) and only onto a free device
        let card_ready = match &self.card {
            Some(cq) => cq.reopen_if_held().and_then(|()| cq.begin_load()),
            None => {
                if need_drop_prev {
                    // Brief grace interval for the accelerator driver's post-release reset cycle.
                    thread::sleep(Duration::from_millis(1200));
                }
                Ok(())
            }
        };
        if let Err(e) = card_ready {
            if let Some(cq) = &self.card {
                cq.end_load(false);
            }
            let mut s = self.slot.lock().unwrap();
            s.lifecycle = Lifecycle::Failed(e.clone());
            s.switching_for = None;
            s.loads.end(&e);
            s.detail = format!("load refused: {e}");
            s.since = Instant::now();
            drop(s);
            self.publish_engine_event();
            return Err(e);
        }

        let m = &self.models[target_idx];
        let t0 = Instant::now();
        let (mut qcfg, drafter_dir) = engine_config_of(&self.cfg, &m.id, &m.dir, m.max_ctx);
        qcfg.live_patches = crate::weight_patch::options().live_for(&m.id);
        qcfg.weight_patch = crate::weight_patch::options().for_model(Some(&m.id));
        qcfg.q4_step_prefill = matches!(self.comparison, Some(direct::Comparison::WaveSteps));
        qcfg.host_cache = self.host_cache.clone();
        qcfg.cache_ram_asked = self.cfg.cache_ram_bytes.is_some();
        // Direct PLE comes first before default --cache-ram; reserve only an explicitly named --cache-ram budget.
        qcfg.ple_prefix_reserve = Some(if self.cfg.cache_ram_bytes.is_some() {
            match &self.host_cache {
                Some(c) => {
                    let st = c.stats();
                    st.budget_bytes.saturating_sub(st.held_bytes)
                }
                None => 0,
            }
        } else {
            0
        });
        if let Some(direct::Comparison::Aliases(routes)) = &self.comparison {
            if let Some(route) = routes.get(&m.id) {
                route.configure(&mut qcfg);
            }
        }

        // what this load leaves off of the features on the NIC cores (`nic::options::decide`)
        crate::nic::options::begin_load();
        let load_td = Arc::new(Mutex::new(None));
        qcfg.teardown_err = Some(Arc::clone(&load_td));
        qcfg.load_stop = load_stop;
        let eng = match load(&qcfg) {
            Ok(eng) => eng,
            Err(e) => {
                // a plan that does not fit says what the tower takes of it
                let e = match (&m.vision, e.contains("HBM")) {
                    (Some(v), true) => format!(
                        "{e} (this model is loaded with a vision tower for images of {} patches: a smaller --model-vision {}=<patches>, or =off, needs less device memory)",
                        v.max_patches, m.id
                    ),
                    _ => e,
                };
                let td = load_td.lock().unwrap().take();
                return Err(self.finish_failed_load(e, td, "load failed"));
            }
        };
        // A Direct worker has no Synapse recipes. The setting remains
        // unchanged for every Wave model, including the same checkpoint.
        let preparation = if self.is_direct(target_idx) {
            RecipePreparation::OnDemand
        } else {
            self.cfg.recipe_preparation
        };
        let jobs = match preparation {
            RecipePreparation::OnDemand => VecDeque::new(),
            RecipePreparation::Idle => eng.decode_recipes().into_iter().map(Into::into).collect(),
            RecipePreparation::Eager => {
                if let Err(e) = self.prepare_eager_recipes(
                    &*eng,
                    &m.id,
                    prepare_cancelled,
                    prepare_stopping,
                ) {
                    let td_handle = eng.teardown_status();
                    drop(eng);
                    let td = td_handle
                        .and_then(|slot| slot.lock().unwrap().take())
                        .or_else(|| load_td.lock().unwrap().take());
                    let e = match (&m.vision, e.contains("HBM")) {
                        (Some(v), true) => format!(
                            "{e} (this model is loaded with a vision tower for images of {} patches: a smaller --model-vision {}=<patches>, or =off, needs less device memory)",
                            v.max_patches, m.id
                        ),
                        _ => e,
                    };
                    return Err(self.finish_failed_load(e, td, "eager recipe preparation"));
                }
                VecDeque::new()
            }
        };
        let dt = t0.elapsed().as_secs_f64();
        let hbm = eng.hbm_bytes();
        let prefix = eng.prefix_stats();
        let host_tier = eng.host_tier_facts();
        // what the readout says about this model comes from the engine that loaded it
        // (the stand-in of a Direct engine runs no format: it says the ones that were planned)
        let planned = (self.cfg.mock_engine.is_some() && self.is_direct(target_idx)).then(|| self.run_facts(target_idx));
        let facts = if let Some(planned) = planned { RunFacts { from_engine: true, hbm_bytes: Some(hbm), ..planned } } else { RunFacts {
            from_engine: true,
            fp8_weights: eng.spec().fp8_weights,
            fp8_moe_experts: eng.spec().fp8_moe_experts,
            lbf16_weights: eng.spec().lbf16_weights,
            lm_head: eng.spec().lm_head,
            moe_routed: eng.spec().moe_routed,
            moe_slots: eng.spec().moe_slots,
            kv_dtype: eng.spec().kv_dtype,
            fp8_values: self.is_direct(target_idx) && crate::engine::fp8_values(eng.spec()),
            drafter: eng.spec_info().map(|i| {
                DrafterFacts::from_engine(&i, drafter_dir.as_deref().and_then(dir_name))
            }),
            vision: eng.vision_spec().is_some(),
            hbm_bytes: Some(hbm),
        } };
        let mut s = self.slot.lock().unwrap();
        if need_drop_prev {
            s.switches += 1;
            s.last_switch_s = Some(dt);
        }
        s.last_warmup_s = Some(dt);
        s.insight_off[target_idx] = Some(crate::nic::options::load_notes());
        if !self.is_direct(target_idx) {
            s.weight_selection.selection = Default::default();
            s.weight_selection.view = None;
        }
        s.engine = Some(eng);
        s.decode_recipes = jobs;
        s.resident_idx = Some(target_idx);
        s.lifecycle = Lifecycle::Ready(target_idx);
        s.switching_for = None;
        s.loads.end("");
        s.detail = format!("{} ready ({:.1}s init)", m.id, dt);
        s.since = Instant::now();
        s.last_activity = Instant::now();
        s.hbm_bytes = Some(hbm);
        s.facts = Some(facts);
        s.prefix = prefix;
        s.host_tier = host_tier;
        drop(s);
        crate::hostmem::trim_allocator_heap();
        if let Some(cq) = &self.card {
            cq.end_load(true);
        }
        self.publish_engine_event();
        self.turns.wake();
        if self.cfg.verbose {
            eprintln!("[server] model '{}' ready on Gaudi 2 in {:.2}s", m.id, dt);
        }
        Ok(())
    }

    fn finish_failed_load(&self, e: String, td_err: Option<String>, context: &str) -> String {
        eprintln!("[server] {context}: {e}");
        if let Some(td) = td_err {
            let full = self.record_teardown_failure(&format!("{context} ({e}): {td}"));
            crate::hostmem::trim_allocator_heap();
            return full;
        }
        let mut s = self.slot.lock().unwrap();
        s.engine = None;
        s.weight_selection.view = None;
        s.facts = None;
        s.lifecycle = Lifecycle::Failed(e.clone());
        s.switching_for = None;
        s.loads.end(&e);
        s.detail = format!("load failed: {e}");
        s.since = Instant::now();
        drop(s);
        crate::hostmem::trim_allocator_heap();
        if let Some(cq) = &self.card {
            // the device is closed; a switch that stopped this load opens it next, in this turn
            cq.end_load(self.turn.keeps_the_turn());
        }
        self.publish_engine_event();
        self.turns.wake();
        e
    }

    /// Keeps the card closed until the server starts again, and returns what every request is told
    /// from now on.
    fn record_teardown_failure(&self, why: &str) -> String {
        let full = format!("the card is closed after a fault; restart the server ({why})");
        {
            let mut s = self.held(&self.slot);
            s.teardown_failed = Some(full.clone());
            s.weight_selection.view = None;
            s.admin_parked = true;
            s.lifecycle = Lifecycle::Failed(full.clone());
            s.switching_for = None;
            s.loads.end(&full);
            s.detail = full.clone();
            s.since = Instant::now();
            s.hbm_bytes = None;
            s.facts = None;
            s.prefix = None;
            s.host_tier = None;
            s.resident_idx = None;
            s.idle_due = false;
            s.active_requests = 0;
        }
        if let Some(cq) = &self.card {
            cq.teardown_failed(&full);
        }
        self.fault_exit.card_closed(&self.cfg, why);
        self.publish_engine_event();
        self.turns.wake();
        full
    }

    /// Drops `eng`, checks any recorded device teardown status (`synStreamSynchronize`,
    /// `synDeviceRelease`, `synDestroy`), and blocks automatic card reuse when teardown failed.
    fn finish_engine_drop(&self, eng: Box<dyn GenEngine>, context: &str) -> Result<(), String> {
        let td = eng.teardown_status();
        drop(eng);
        self.held(&self.slot).weight_selection.view = None;
        let err_opt = td.and_then(|m| self.held(&m).take());
        if let Some(err) = err_opt {
            let why = if err.contains(context) { err } else { format!("{context}: {err}") };
            return Err(self.record_teardown_failure(&why));
        }
        Ok(())
    }

    /// Disposes a poisoned engine, clears resident slot metadata while preserving `Lifecycle::Failed`,
    /// checks teardown status via [`Self::finish_engine_drop`], and releases any held card queue on
    /// clean teardown. Caller must hold `self.card_op`.
    pub(super) fn dispose_poisoned_engine(
        &self,
        engine: Box<dyn GenEngine>,
        why: String,
        dec_active: bool,
    ) -> String {
        {
            let mut s = self.slot.lock().unwrap();
            s.engine = None;
            s.lifecycle = Lifecycle::Failed(why.clone());
            s.switching_for = None;
            s.detail = format!("engine poisoned: {why}");
            s.since = Instant::now();
            s.hbm_bytes = None;
            s.prefix = None;
            s.host_tier = None;
            s.facts = None;
            s.resident_idx = None;
            s.idle_due = false;
            s.decode_recipes.clear();
            if dec_active {
                s.active_requests = s.active_requests.saturating_sub(1);
            } else {
                s.active_requests = 0;
            }
            s.last_activity = Instant::now();
        }
        match self.finish_engine_drop(engine, &why) {
            Ok(()) => {
                crate::hostmem::trim_allocator_heap();
                if let Some(cq) = &self.card {
                    cq.released_engine(&why);
                }
                self.turns.wake();
                why
            }
            Err(td_why) => {
                crate::hostmem::trim_allocator_heap();
                self.turns.wake();
                td_why
            }
        }
    }

    /// A card operation claims priority and stops a running turn prefill at its next tile.
    fn cancel_turn_prefill(&self) -> turn_prefill::TurnBlock<'_> {
        self.interrupt_fusion();
        let _s = self.held(&self.slot);
        turn_prefill::TurnBlock::claim(&self.turn, false)
    }

    fn idle_work(&self) {
        if let Ok(_op) = self.card_op.try_lock() {
            self.idle_work_locked();
        }
    }

    /// Hold the operation lock through both higher-priority idle tasks. The idle recipe
    /// worker retries this same work if a closing connection could not take the lock.
    fn idle_work_locked(&self) {
        turn_prefill::run(self);
        if self.host_cache.is_none() {
            return;
        }
        let taken = {
            let mut s = self.slot.lock().unwrap();
            let ready = matches!(s.lifecycle, Lifecycle::Ready(_)) && s.engine.is_some();
            let starts = crate::verified::hc_idle_starts(s.idle_due, s.active_requests, ready);
            s.idle_due = crate::verified::hc_idle_left(s.idle_due, starts);
            if starts { s.engine.take() } else { None }
        };
        let Some(mut engine) = taken else { return };
        let waiting = || self.slot.lock().unwrap().waiting.iter().sum();
        engine.idle_work(&waiting);
        if engine.is_poisoned() {
            let _ = self.dispose_poisoned_engine(
                engine,
                "engine stream drain failed during idle work; discarded".to_string(),
                false,
            );
            self.publish_engine_event();
            return;
        }
        let host_tier = engine.host_tier_facts();
        let mut s = self.slot.lock().unwrap();
        s.engine = Some(engine);
        s.host_tier = host_tier;
    }

    /// Cleanly drains and releases `/dev/accel/accel0`.
    fn park(&self, admin_parked: bool, reason: &str) -> Result<(), String> {
        // a load that runs now would be undone at once: it ends at its next boundary instead
        let stop = self.held(&self.turn.load_stop).claim();
        self.park_when(admin_parked, Some(stop), &|| Some(reason.to_string()))
    }

    /// Loads `idx` because the user picked it, not because a request needs it: a load of another
    /// model that no request waits for ends at its next boundary, and the server keeps its turn on
    /// the card for this one.
    // TODO(rusty-bends-overhaul): a model switch stops only a load no request waits for, and a
    // turn kept for it is used or given back.
    fn switch_to(&self, idx: usize) -> Result<(), String> {
        if let Some(why) = self.refusal(idx) {
            return Err(why.into());
        }
        let stopped = {
            let s = self.slot.lock().unwrap();
            let unwanted = matches!(s.lifecycle, Lifecycle::Loading(cur)
                if cur != idx && s.waiting.get(cur).is_some_and(|n| *n == 0));
            if unwanted {
                self.turn.switches.fetch_add(1, Ordering::SeqCst);
                self.turn.load_stop.lock().unwrap().stop();
            }
            unwanted
        };
        let loaded = self.ensure_loaded(idx, true);
        if stopped {
            self.turn.switches.fetch_sub(1, Ordering::SeqCst);
            if loaded.is_err() {
                self.give_back_unused_turn();
            }
        }
        loaded
    }

    /// Gives the card back to its queue if the server holds it with no engine on it.
    fn give_back_unused_turn(&self) {
        let _op = self.card_op.lock().unwrap();
        let empty = self.slot.lock().unwrap().engine.is_none();
        if let Some(cq) = self.card.as_ref().filter(|cq| empty && cq.state() == CsState::CsHeld) {
            cq.released_engine("the model switch did not load");
        }
    }

    /// Releases the card if `why`, asked while no other card operation runs, gives a reason.
    /// `stop`: the caller's stop of a load that runs, held until the card is this call's.
    fn park_when(
        &self,
        admin_parked: bool,
        stop: Option<crate::signals::LoadStopClaim>,
        why: &dyn Fn() -> Option<String>,
    ) -> Result<(), String> {
        let _claim = {
            let _s = self.held(&self.slot);
            self.interrupt_fusion();
            turn_prefill::TurnBlock::claim(&self.turn, true)
        };
        let _op = self.held(&self.card_op);
        drop(stop);
        let Some(reason) = why() else {
            return Ok(());
        };
        let reason = reason.as_str();
        let mut s = self.held(&self.slot);
        if let Some(err) = s.teardown_failed.clone() {
            s.admin_parked = true;
            s.lifecycle = Lifecycle::Failed(err.clone());
            s.switching_for = None;
            s.detail = err.clone();
            s.since = Instant::now();
            return Err(err);
        }
        if !can_switch_resident_model(s.active_requests, BackendState::BeParked) {
            return Err("cannot release card while a request is active".into());
        }
        s.admin_parked = admin_parked;
        s.decode_recipes.clear();
        s.idle_due = false;
        self.turn.clear();
        let mut had_engine = false;
        if let Some(mut e) = s.engine.take() {
            had_engine = true;
            s.lifecycle = Lifecycle::Stopping;
            s.detail = reason.to_string();
            s.since = Instant::now();
            // what the card holds for its conversation goes to host memory first, so the next
            // turn after the release does not prefill it again (not when the server is
            // stopping: the store goes with the process)
            if !crate::signals::term_requested() {
                e.before_release();
            }
            s.hbm_bytes = None;
            s.facts = None;
            s.prefix = None;
            s.host_tier = None;
            drop(s);
            self.finish_engine_drop(e, reason)?;
            s = self.held(&self.slot);
        }
        s.lifecycle = Lifecycle::Parked;
        s.switching_for = None;
        if !is_backend_card_released(s.lifecycle.as_backend_state()) {
            return Err("verified card-release invariant failed after parking".into());
        }
        s.detail = reason.to_string();
        s.since = Instant::now();
        drop(s);
        if had_engine {
            crate::hostmem::trim_allocator_heap();
        }
        if let Some(cq) = &self.card {
            if admin_parked {
                cq.set_parked(true);
            }
            // the lock goes back only once the device check passes (verified `cs_unlocks`)
            if had_engine {
                cq.released_engine(reason);
            }
        }
        self.publish_engine_event();
        self.turns.wake();
        if had_engine && self.cfg.verbose {
            eprintln!("[server] card released ({reason})");
        }
        Ok(())
    }
}

/// The host-RAM tier's store of a server with this configuration (`None`: off): its budget
/// from `--cache-ram`, or the default share of the host memory available now, checked against
/// what the host and its control groups can give beside what a loaded engine takes for its
/// copies (the pinned transfer ring, and the buffer of its first copies at each load). A
/// budget that was asked for and cannot be honoured is an error with the numbers. This is the
/// plan; each of those allocations is asked for again when it is made
/// (`hostmem::Admitted`).
fn host_cache_of(cfg: &ServerConfig) -> Result<Option<Arc<crate::cache_ram::SharedCache>>, String> {
    use crate::synapse::xfer::{XferRing, RING_BUFS, RING_BUF_BYTES};
    if cfg.prefix_slots == 0 {
        if cfg.cache_ram_bytes.is_some_and(|b| b > 0) {
            eprintln!("[server] cache-ram: off (--prefix-cache 0: no engine keeps a position to resume a prefill from)");
        }
        return Ok(None);
    }
    let ring = XferRing::planned_bytes(RING_BUFS, RING_BUF_BYTES);
    let first_copies = crate::engine::qwen3::host_tier::first_copies_bytes();
    let mem = crate::hostmem::HostMemory::read();
    let (budget, how) =
        crate::cache_ram::resolve_budget(cfg.cache_ram_bytes, ring + first_copies, &mem)?;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    if budget == 0 {
        eprintln!("[server] cache-ram: {how}");
        return Ok(None);
    }
    eprintln!(
        "[server] cache-ram: {:.2} GiB of host memory for prefixes the card no longer holds ({how}); taken as prefixes are saved, plus {} MiB of pinned transfer buffers while a model is loaded and {} MiB for the first copies at each load",
        gib(budget),
        ring >> 20,
        first_copies >> 20,
    );
    // a budget the operator named stays theirs when a limit stops being readable later
    Ok(Some(Arc::new(
        crate::cache_ram::SharedCache::new(budget, ring, cfg.verbose, true)
            .budget_named(cfg.cache_ram_bytes.is_some()),
    )))
}

/// Starts the Gaudium HTTP/SSE + Web UI server (blocks until terminated).
/// The drafter the configuration gives the served model `id`: `(checkpoint, kind, draft widths)`.
/// The drafter kind is read off the checkpoint directory name: a block drafter (`dflash2`,
/// one width; for Gemma 4 the block and half of it), a model's own per-token drafter (`mtp`, a `-assistant` checkpoint: 4 drafts, alone on one Direct Gemma 4 lane 6 or 3) or a
/// DSpine drafter (`dspine`, an adaptive pair of widths). `--draft-k` sets the DSpine widths.
///
/// A model configured to draft with its own MTP head has no checkpoint (`None`): 4 drafts
/// per launch, 3 in the routed mixture-of-experts form (its measured best widths).
fn planned_drafter_of(
    cfg: &ServerConfig,
    id: &str,
) -> Option<(Option<PathBuf>, &'static str, Vec<u64>)> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let family = own.and_then(|o| o.direct_family);
    if fusion::selected(cfg, id) && !own.is_some_and(|o| o.own_mtp || o.draft_model.is_some()) {
        // Direct batch workers emit K=0 labels. Keep their lane admission
        // and advertised methods independent of the single-lane verifier.
        if family.is_some() && own.and_then(|o| o.parallel).unwrap_or(cfg.parallel) > 1 {
            return None;
        }
        let default = if family == Some(ModelFamily::MuseGlimmer) { 15 } else { 7 };
        let widths = if cfg.draft_k.is_empty() { vec![default] } else { cfg.draft_k.clone() };
        return Some((None, "dfusion", widths));
    }
    let opts = own?;
    if opts.own_mtp {
        let dir = cfg.models.iter().find(|m| m.id == id).map(|m| m.dir.as_path());
        let form = opts.moe_form.unwrap_or(crate::verified::IkMoeForm::IkMoeAuto);
        return Some((None, "mtp", vec![own_mtp_width(dir, form)]));
    }
    let dir = opts.draft_model.as_ref()?;
    match family {
        Some(ModelFamily::MuseGlimmer) => return Some((Some(dir.clone()), "dflash2", vec![15])),
        Some(ModelFamily::Qwen4Moe) => return Some((Some(dir.clone()), "dflash2", vec![7])),
        Some(ModelFamily::Qwen35Dense) if crate::engine::qwen3::spec::dflash2::DFlash2Cfg::names_itself(dir) => {
            return Some((Some(dir.clone()), "dflash2", vec![7]));
        }
        Some(ModelFamily::Qwen35Dense) => {
            let widths = if cfg.draft_k.is_empty() { vec![7, 15] } else { cfg.draft_k.clone() };
            return Some((Some(dir.clone()), "dspine", widths));
        }
        _ => {}
    }
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    // (a DFlash2 drafter's GGUF file is known by its architecture, whatever its name)
    let (kind, draft_k) = if name.contains("dflash") || crate::gguf::dflash2::is_dflash_gguf(dir) {
        let gemma = family == Some(ModelFamily::Gemma4);
        ("dflash2", if gemma { crate::engine::gemma4::spec::dflash::G4DFlash::widths(dir) } else { vec![7] })
    } else if name.ends_with("-assistant") {
        // (lanes that share a step have one width, and so has an assistant beside a block drafter)
        let alone = family == Some(ModelFamily::Gemma4) && opts.parallel.unwrap_or(cfg.parallel) <= 1 && opts.draft_beside.is_none();
        ("mtp", if alone { crate::engine::gemma4::spec::ASSISTANT_ALONE.to_vec() } else { vec![4] })
    } else if !cfg.draft_k.is_empty() {
        ("dspine", cfg.draft_k.clone())
    } else {
        ("dspine", vec![7, 15])
    };
    Some((Some(dir.clone()), kind, draft_k))
}

/// Check the entire serving configuration even when an offline build
/// selects only a subset of models. MTP and block drafters own their widths.
fn check_draft_k_target(cfg: &ServerConfig) -> Result<(), String> {
    if cfg.draft_k.is_empty()
        || cfg
            .models
            .iter()
            .any(|m| matches!(planned_drafter_of(cfg, &m.id), Some((_, "dspine" | "dfusion", _))))
    {
        return Ok(());
    }
    Err("--draft-k under --serve requires DSpine or a DFusion seed. Omit it for MTP, DFlash2 or an assistant checkpoint.".into())
}

/// `--draft-beside` reaches only a load that hands over between two drafters.
// TODO(rusty-bends-overhaul): a configured second drafter is one the load of its model reads.
fn check_second_drafter(cfg: &ServerConfig) -> Result<(), String> {
    for (id, own) in cfg.per_model.iter().filter(|(_, o)| o.draft_beside.is_some()) {
        if own.direct_family != Some(ModelFamily::Gemma4) || own.draft_model.is_none() || own.parallel.unwrap_or(cfg.parallel) > 1 {
            return Err(format!("--draft-beside {id}: only a Direct Gemma 4 model on one lane, with its first drafter in --draft-model, takes a second one"));
        }
    }
    Ok(())
}

/// `--draft-fp8` reaches only a drafter whose layers load in either format.
// TODO(rusty-bends-overhaul): an accepted drafter format is the format the load reads.
fn check_draft_format(cfg: &ServerConfig) -> Result<(), String> {
    for (id, own) in cfg.per_model.iter().filter(|(_, o)| o.draft_fp8.is_some()) {
        let dir = cfg.models.iter().find(|m| &m.id == id).map(|m| m.dir.as_path());
        let family = own.direct_family;
        let ok = match planned_drafter_of(cfg, id) {
            Some((Some(_), "dflash2", _)) => family.is_some_and(|f| {
                use ModelFamily::{MuseGlimmer, Qwen3, Qwen35Dense, Qwen35Moe};
                matches!(f, MuseGlimmer | Qwen3 | Qwen35Dense | Qwen35Moe)
            }),
            Some((Some(_), "mtp", _)) => family == Some(ModelFamily::Gemma4),
            Some((Some(_), "dspine", _)) => family.is_none(),
            Some((None, "mtp", _)) => dir
                .and_then(|d| ModelText::open(d).and_then(|t| t.spec()).ok())
                .is_some_and(|s| s.family == ModelFamily::Inkling2),
            _ => false,
        };
        if !ok {
            return Err(match (planned_drafter_of(cfg, id), family) {
                (Some((_, "dspine", _)), Some(_)) => format!(
                    "--draft-fp8 {id}: the DSpine drafter of a Direct model takes its format from the model, so it cannot be chosen. Leave the option out"
                ),
                _ => format!(
                    "--draft-fp8 {id}: only the DSpine drafter of a graph model, the Inkling 2 MTP head, the DFlash2 drafter of a Direct Muse Glimmer or Qwen3 model and the assistant of a Direct Gemma 4 model have a choice of format"
                ),
            });
        }
    }
    Ok(())
}

/// The speculative method of a planned drafter ([`planned_drafter_of`]): what a load runs, and
/// what the lane rule judges.
fn planned_method(
    kind: &str,
    dir: Option<PathBuf>,
) -> Option<crate::engine::qwen3::spec::SpecMethod> {
    use crate::engine::qwen3::spec::SpecMethod;
    Some(match (kind, dir) {
        ("dfusion", None) => SpecMethod::DFusion,
        ("dflash2", Some(draft_model)) => SpecMethod::DFlash2 { draft_model },
        ("mtp", Some(draft_model)) => SpecMethod::Assistant { draft_model },
        ("mtp", None) => SpecMethod::Mtp {
            tree: None,
            reference: Vec::new(),
            draft_vocab: OWN_MTP_DRAFT_VOCAB,
        },
        (_, Some(draft_model)) => SpecMethod::DSpine { draft_model },
        (_, None) => return None,
    })
}

/// Lanes the configuration serves model `id` with (`--parallel`): its engine and its drafter must
/// have batched steps, else one lane, with the reason.
fn served_lanes(cfg: &ServerConfig, id: &str, spec: &ModelSpec) -> (usize, Option<&'static str>) {
    let step_opts = crate::engine::step_opts::StepOpts::from_env();
    served_lanes_with_opts(cfg, id, spec, &step_opts)
}

/// Resolved anti-thrash switch hold for model `id`.
fn switch_hold_of(cfg: &ServerConfig, id: &str) -> Duration {
    let secs = cfg
        .per_model
        .iter()
        .find(|(k, _)| k == id)
        .and_then(|(_, o)| o.switch_hold_secs)
        .unwrap_or(cfg.switch_hold_secs)
        .min(MAX_SWITCH_HOLD_SECS);
    Duration::from_secs(secs)
}

/// Resolved embedding settings for model `id`: `(is_embedding, embed_batch, pooling)`.
fn embed_settings_of(
    cfg: &ServerConfig,
    id: &str,
    spec: &ModelSpec,
) -> Result<(bool, u64, crate::model_spec::PoolingType), String> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let is_embedding = spec.is_embedding || cfg.embeddings;
    let raw_batch = own.and_then(|o| o.embed_batch).unwrap_or(cfg.embed_batch);
    let embed_batch = crate::engine::embed::normalize_embed_batch(raw_batch)?;
    let asked_pooling = own.and_then(|o| o.pooling).or(cfg.pooling);
    if asked_pooling.is_some() && !is_embedding {
        return Err(format!(
            "model '{id}': --pooling requires an embedding model (or --embeddings)"
        ));
    }
    let pooling = asked_pooling.unwrap_or(spec.pooling);
    Ok((is_embedding, embed_batch, pooling))
}

fn served_lanes_with_opts(
    cfg: &ServerConfig,
    id: &str,
    spec: &ModelSpec,
    step_opts: &crate::engine::step_opts::StepOpts,
) -> (usize, Option<&'static str>) {
    use crate::verified::{ln_lanes_ok, ln_served_lanes};
    let defaults = ModelRunOptions::default();
    let own = cfg
        .per_model
        .iter()
        .find(|(k, _)| k == id)
        .map_or(&defaults, |(_, o)| o);
    let parallel = own.parallel.unwrap_or(cfg.parallel);
    if embed_settings_of(cfg, id, spec).is_ok_and(|(is_emb, _, _)| is_emb) {
        return (
            parallel.clamp(1, crate::engine::MAX_EMBED_LANES) as usize,
            None,
        );
    }
    let method = planned_drafter_of(cfg, id).and_then(|(dir, kind, _)| planned_method(kind, dir));
    // Inkling 2 MTP does not use DeltaNet verify forms, so bypass `step_opts.gdn_verify`;
    // Gemma 4 uses checkpoint verify.
    let verify = match spec.family {
        ModelFamily::Inkling2 => crate::engine::step_opts::GdnVerify::Replay,
        ModelFamily::Gemma4 => crate::engine::step_opts::GdnVerify::Checkpoint,
        _ => crate::engine::lane_verify(step_opts, parallel),
    };
    let draft_kind = method.as_ref().map(|m| m.lane_kind());
    let drafter = crate::engine::lane_drafter(draft_kind, verify);
    let form = own.moe_form.unwrap_or(crate::verified::IkMoeForm::IkMoeAuto);
    let (step_prefill, verify_check, dump_on, mtp_dump_on) = if spec.family == ModelFamily::Inkling2 {
        (
            crate::engine::inkling2::step_prefill_from_env(),
            crate::engine::inkling2::verify_check_from_env(),
            crate::engine::inkling2::dump_dir_from_env().is_some(),
            crate::engine::inkling2::mtp_dump_dir_from_env().is_some(),
        )
    } else {
        (false, 0, false, false)
    };
    let moe = crate::engine::MoeLanes {
        asked: own.moe_lanes,
        routed: planned_moe_routed(spec, form),
        cached: own.moe_cache_mb > 0,
        cache_batches: crate::engine::moe_pack::tier_batches(
            spec,
            own.moe_cache_tier,
            own.moe_cache_mb,
        ),
        fp8_calibrate: false,
        draft_fp8_calibrate: false,
        step_prefill,
        verify_check,
        dump_on,
        mtp_dump_on,
        draft_kind,
    };
    let mut engine_ok = crate::engine::lanes_supported(spec, moe, drafter);
    if spec.family == ModelFamily::Gemma4 {
        use crate::engine::qwen3::spec::SpecMethod;
        let g4_drafter = match &method {
            None => crate::verified::G4LaneDrafter::G4LdNone,
            Some(SpecMethod::DFlash2 { .. }) => crate::verified::G4LaneDrafter::G4LdDFlash,
            Some(SpecMethod::Assistant { .. }) => crate::verified::G4LaneDrafter::G4LdAssist,
            Some(_) => crate::verified::G4LaneDrafter::G4LdOther,
        };
        let drafter_kind = match &method {
            Some(SpecMethod::DFlash2 { .. }) => Some("dflash2"),
            Some(SpecMethod::Assistant { .. }) => Some("mtp"),
            _ => None,
        };
        // at the context of the lanes asked for: this decides the lanes
        let has_vision = cfg.models.iter().find(|m| m.id == id).is_some_and(|m| {
            let ctx = served_max_ctx_over(cfg, id, &m.dir, ctx_budget::CtxBudget::asked(cfg, id));
            vision_plan_of(cfg, id, &m.dir, ctx).is_some()
        });
        engine_ok = engine_ok
            && (!has_vision || crate::core::vision::drafter_runs_with_vision(drafter_kind, spec.family))
            && crate::verified::g4l_lanes_allowed(false, g4_drafter);
    }
    // (the server never calibrates; the route of a Direct alias refuses more lanes than its engine runs)
    let max_lanes = if own.direct_family.is_some() || matches!(spec.family, ModelFamily::MuseGlimmer | ModelFamily::Qwen35Dense | ModelFamily::Qwen4Moe) {
        crate::engine::MAX_EMBED_LANES
    } else {
        crate::engine::MAX_LANES
    };
    let n = ln_served_lanes(
        parallel,
        max_lanes,
        ln_lanes_ok(engine_ok, drafter, false),
    ) as usize;
    let why = (parallel > 1 && n <= 1).then_some(
        if spec.family == ModelFamily::Inkling2
            && crate::verified::ikl_single_stream_only(
                false,
                false,
                step_prefill,
                verify_check,
                dump_on,
                mtp_dump_on,
            )
        {
            "GAUDIUM_IK_STEP_PREFILL, GAUDIUM_IK_VERIFY_CHECK, GAUDIUM_IK_DUMP, or GAUDIUM_IK_MTP_DUMP requires one lane"
        } else if engine_ok || (spec.family == ModelFamily::Inkling2 && moe.asked) {
        "its drafter has no batched steps yet"
    } else if spec.family == ModelFamily::Qwen4Moe {
        if !moe.asked {
            "parallel lanes disabled by --moe-lanes <id>=off"
        } else if moe.cached {
            "Qwen4-MoE refuses --moe-cache-mb with parallel lanes"
        } else {
            "its drafter has no batched steps yet"
        }
    } else if spec.is_moe() {
        "a mixture-of-experts model takes lanes without --moe-lanes <id>=off, with K=0, \
         its MTP head or a DFlash2 drafter, and without host-spilled expert slots"
    } else {
        "its engine has no batched steps"
    });
    (n, why)
}

/// [`served_lanes`] at registration, saying why a model asked for lanes gets one.
fn lanes_of(cfg: &ServerConfig, id: &str, spec: &ModelSpec) -> usize {
    let (n, why) = served_lanes(cfg, id, spec);
    if let Some(why) = why {
        let parallel = cfg
            .per_model
            .iter()
            .find(|(k, _)| k == id)
            .and_then(|(_, o)| o.parallel)
            .unwrap_or(cfg.parallel);
        eprintln!(
            "[server] model '{id}': served with one lane (--parallel {parallel}: {why})",
        );
    }
    n
}

fn planned_moe_routed(spec: &ModelSpec, form: crate::verified::IkMoeForm) -> bool {
    let default_routed = matches!(spec.family, ModelFamily::Inkling2 | ModelFamily::Qwen4Moe)
        || spec.autoround.is_some();
    let dims_ok = match spec.family {
        ModelFamily::Inkling2 => crate::engine::inkling2::inkling2_routed_ok(spec),
        ModelFamily::Qwen4Moe => crate::engine::moe::supported_shape(spec),
        _ => spec.is_moe(),
    };
    crate::verified::ikr_use_routed(default_routed, form, dims_ok)
}

/// Drafts per launch of a model's own MTP drafter (`--draft-model <id>=mtp`): delegates routed vs
/// dense width selection for Inkling 2 to `verified::ikr_mtp_width`.
fn own_mtp_width(dir: Option<&Path>, moe_form: crate::verified::IkMoeForm) -> u64 {
    use crate::engine::inkling2::mtp::MtpConfig;
    use crate::verified::{ikr_mtp_width, ikr_use_routed, IkMoeForm};
    let (inkling, dims_ok, block) = dir
        .map(|d| {
            let spec = ModelText::open(d).and_then(|t| t.spec()).ok();
            let is_ik = spec
                .as_ref()
                .is_some_and(|s| s.family == ModelFamily::Inkling2);
            let ok = spec
                .as_ref()
                .is_some_and(crate::engine::inkling2::inkling2_routed_ok);
            let block = if is_ik {
                std::fs::read_to_string(d.join("config.json"))
                    .ok()
                    .and_then(|t| MtpConfig::from_config_json(&t).ok())
                    .map(|c| c.block)
                    .or_else(|| {
                        crate::gguf::looks_like_gguf(d)
                            .then(|| {
                                crate::gguf::Gguf::open(d)
                                    .ok()
                                    .and_then(|g| {
                                        crate::engine::inkling2::mtp::gguf::model_drafter(d, &g)
                                            .ok()
                                    })
                                    .map(|c| c.block)
                            })
                            .flatten()
                    })
                    .unwrap_or(8)
            } else {
                8
            };
            (is_ik, ok, block)
        })
        .unwrap_or((false, false, 8));
    if inkling {
        let routed = ikr_use_routed(true, moe_form, dims_ok);
        ikr_mtp_width(routed, block)
    } else if matches!(moe_form, IkMoeForm::IkMoeRouted) {
        3
    } else {
        4
    }
}

/// `--effort-levels`: the model's reasoning-effort levels instead of the ones read from its chat
/// template. A level the template raises on is refused.
fn effort_override(
    chat: Option<&mut ChatTemplate>,
    levels: EffortLevels,
) -> Result<(), String> {
    let Some(t) = chat else {
        return match levels.supported() {
            true => Err("the model has no chat template".into()),
            false => Ok(()),
        };
    };
    if let Some(bad) = levels
        .advertised()
        .into_iter()
        .find(|l| !t.effort_renders(l))
    {
        return Err(format!(
            "the model's chat template raises on reasoning_effort '{bad}'"
        ));
    }
    t.effort = levels;
    Ok(())
}

/// The `architecture.input_modalities` of a model list entry: text and documents (a PDF's text
/// layer and text files, read for any model) always, images and videos when the model is served
/// with its vision tower, audio when it is served with its audio encoder.
/// A JSON array of strings.
fn jq_list(items: &[String]) -> String {
    format!("[{}]", items.iter().map(|s| jq(s)).collect::<Vec<_>>().join(","))
}

fn input_modalities_json(m: &RegisteredModel) -> String {
    let mut out = String::from("[\"text\",\"file\"");
    if let Some(v) = &m.vision {
        out.push_str(",\"image\"");
        if v.spec.video.is_some() {
            out.push_str(",\"video\"");
        }
    }
    if m.audio.is_some() {
        out.push_str(",\"audio\"");
    }
    out.push(']');
    out
}

/// The `chat_template` family name `/props` reports.
fn template_family(family: ModelFamily) -> &'static str {
    match family {
        ModelFamily::Qwen3 | ModelFamily::Qwen3Moe => "qwen3",
        ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe => "qwen3.5",
        ModelFamily::Qwen4Moe => "qwen4",
        ModelFamily::Gemma4 | ModelFamily::Gemma4Assistant => "gemma4",
        ModelFamily::Inkling2 => "inkling2",
        ModelFamily::MuseGlimmer => "muse_glimmer",
    }
}

/// The context each request of the served model `id` runs at: its slot's share of `--max-ctx`
/// (or the model's own `--model-ctx`, the total of its `--parallel` slots, `ctx_budget`) in whole
/// KV chunks, clamped to the longest context the model offers (with its `--rope-scaling`). An
/// embedding model's context is its input limit and is not split.
fn served_max_ctx(cfg: &ServerConfig, id: &str, dir: &Path) -> u64 {
    served_max_ctx_over(cfg, id, dir, ctx_budget::CtxBudget::of(cfg, id))
}

/// The lanes model `id` is served with: the one resolution that admission, the memory plan, the
/// worker start and the advertised context share. A Direct alias gets the lanes asked for (its
/// route refuses a lane count it cannot run, it never falls back); a Synapse model the lanes
/// [`served_lanes`] grants, one when its engine or drafter has no batched steps.
// TODO(rusty-bends-overhaul): 1 <= resolved_lanes <= asked lanes, and == served_lanes(..).0 for
// a Synapse model whose checkpoint reads.
fn resolved_lanes(cfg: &ServerConfig, id: &str) -> u64 {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let asked = own.and_then(|o| o.parallel).unwrap_or(cfg.parallel).max(1);
    if asked == 1 || own.is_some_and(|o| o.direct_family.is_some()) {
        return asked;
    }
    let spec = cfg
        .models
        .iter()
        .find(|m| m.id == id)
        .and_then(|m| ModelText::open(&m.dir).and_then(|t| t.spec()).ok());
    // a checkpoint that does not read fails its load with the reason; the split stands until then
    spec.map_or(asked, |s| (served_lanes(cfg, id, &s).0 as u64).clamp(1, asked))
}

/// [`served_max_ctx`] over a given budget.
fn served_max_ctx_over(
    cfg: &ServerConfig,
    id: &str,
    dir: &Path,
    budget: ctx_budget::CtxBudget,
) -> u64 {
    if let Ok(mt) = ModelText::open(dir) {
        if let Ok(spec) = mt.spec() {
            if let Ok((true, embed_batch, _)) = embed_settings_of(cfg, id, &spec) {
                let own_ctx = cfg
                    .per_model
                    .iter()
                    .find(|(k, _)| k == id)
                    .and_then(|(_, o)| o.max_ctx);
                let asked = own_ctx.unwrap_or(cfg.max_ctx);
                let cap_pos = mt.max_positions();
                let clamped = cap_pos.map_or(asked, |mp| asked.min(mp));
                return if clamped > embed_batch {
                    let up = crate::verified::align_up(clamped, KV_CHUNK);
                    match cap_pos {
                        Some(mp) if mp >= KV_CHUNK => up.min((mp / KV_CHUNK) * KV_CHUNK),
                        _ => up,
                    }
                } else {
                    clamped.max(crate::engine::embed::MIN_EMBED_BATCH)
                };
            }
        }
    }
    // The configured context is the model's total; each parallel slot gets its share
    // (`ctx_budget`). A budget too small to split is refused at registration.
    let per_slot = budget.per_slot().unwrap_or(KV_CHUNK);
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    crate::engine::clamp_ctx_to_model(
        crate::verified::align_up(per_slot.max(KV_CHUNK), KV_CHUNK),
        dir,
        own.map_or_else(Default::default, |o| o.rope_scaling),
    )
}

/// Whether the engine of a model family runs its checkpoint's image path (the Qwen3.5 / 3.8,
/// Qwen4-MoE, Inkling 2 and Gemma 4 families).
fn engine_runs_tower(family: ModelFamily) -> bool {
    matches!(
        family,
        ModelFamily::Qwen35Dense
            | ModelFamily::Qwen35Moe
            | ModelFamily::Qwen4Moe
            | ModelFamily::Inkling2
            | ModelFamily::Gemma4
            | ModelFamily::MuseGlimmer
    )
}

/// Whether a model family's vision tower supports host-CPU execution (`VisDevice::VisHost`):
/// Qwen4-MoE and Qwen3.5 / 3.8 (all of which share `vision::vit::VisionTower`).
fn engine_supports_host_vision(family: ModelFamily) -> bool {
    matches!(
        family,
        ModelFamily::Qwen4Moe
            | ModelFamily::Qwen35Dense
            | ModelFamily::Qwen35Moe
            | ModelFamily::MuseGlimmer
    )
}

/// Resolved `(largest image in patches, image tokens per request, execution device)` for a served
/// model, or `None` for text only.
fn vision_plan_of(
    cfg: &ServerConfig,
    id: &str,
    dir: &Path,
    max_ctx: u64,
) -> Option<(u64, u64, crate::verified::VisDevice)> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let own_patches = own.and_then(|o| o.vision_patches);
    let own_device = own.and_then(|o| o.vision_device);
    if own_patches == Some(0) {
        return None;
    }
    if own_patches.is_none() && own_device.is_none() && !cfg.vision {
        return None;
    }
    // (only the Direct engine embeds images)
    let embeds = ModelText::open(dir).and_then(|mt| mt.spec()).is_ok_and(|spec| embed_settings_of(cfg, id, &spec).is_ok_and(|(on, ..)| on));
    if embeds && own.is_none_or(|o| o.direct_family.is_none()) {
        return None;
    }
    // vision: a checkpoint with a tower, or a GGUF model with a projector file beside it
    let spec = crate::vision::model_with_tower(dir)?;
    if !engine_runs_tower(spec.family) && !(embeds && spec.family == ModelFamily::Qwen3) {
        return None;
    }
    let drafter = planned_drafter_of(cfg, id).map(|(_, kind, _)| kind);
    if !drafter_runs_with_vision(drafter, spec.family) {
        return None;
    }
    let device = match own_device {
        Some(d) => d,
        None if cfg.vision_host && engine_supports_host_vision(spec.family) => {
            crate::verified::VisDevice::VisHost
        }
        None => crate::verified::VisDevice::VisCard,
    };
    let patches = match own_patches {
        Some(p) => p,
        None if device == crate::verified::VisDevice::VisHost => {
            // In host-vision mode without an explicit `:N` cap, do not artificially cap images at
            // the card's 4096-patch HBM default: allow up to the checkpoint's native pixel cap
            // (bounded per request by the verified host-memory budget).
            if let Ok(vs) = VisionSpec::from_model_dir(dir) {
                let p2 = vs.patch.saturating_mul(vs.patch).max(1);
                let ppt = vs.patches_per_token().max(1);
                let native = (vs.max_pixels / p2) / ppt * ppt;
                native.max(cfg.vision_max_patches)
            } else {
                cfg.vision_max_patches
            }
        }
        None => cfg.vision_max_patches,
    };
    if patches == 0 {
        return None;
    }
    let tokens = planned_image_tokens(
        cfg.vision_max_tokens,
        crate::core::budget::advertised_served_ctx(max_ctx),
    );
    (tokens > 0).then_some((patches, tokens, device))
}

/// What requests to the served model `id` may carry as images and videos (`None`: text only).
/// An error is a configuration the tower cannot be loaded with.
fn vision_serve_of(
    cfg: &ServerConfig,
    id: &str,
    dir: &Path,
    max_ctx: u64,
) -> Result<Option<VisionServe>, String> {
    let Some((patches, tokens, device)) = vision_plan_of(cfg, id, dir, max_ctx) else {
        return Ok(None);
    };
    if device == crate::verified::VisDevice::VisHost {
        if let Some(ms) = crate::vision::model_with_tower(dir) {
            if !engine_supports_host_vision(ms.family) {
                return Err(format!(
                    "--model-vision {id}=host is supported on Qwen4-MoE, Qwen3.5/3.8 and Muse Glimmer models only"
                ));
            }
        }
    }
    let spec = VisionSpec::from_model_dir(dir)?;
    let ppt = spec.patches_per_token();
    // a model whose tokens are 3 x 3 patches (Gemma 4) plans whole tokens of the patch count
    let patches = if matches!(spec.processor, crate::vision::ImageProcessor::Gemma4 { .. }) {
        crate::verified::g4v_whole_token_patches(patches, ppt)
    } else {
        patches
    };
    if !patches.is_multiple_of(ppt) {
        return Err(format!(
            "the largest image ({patches} patches) must be a multiple of {ppt} patches"
        ));
    }
    let mut serve = VisionServe::new(spec, patches, tokens, MediaLimits::default())?;
    if device == crate::verified::VisDevice::VisHost {
        serve = serve.with_host_budget(cfg.vision_host_mb.saturating_mul(1 << 20));
    }
    Ok(Some(serve))
}

/// The engine configuration the served model `id` is loaded with, and its drafter checkpoint.
/// The widths of `ks` (drafts per launch) a plain DSpine drafter of block `block` (rows: the
/// anchor and its drafts) takes: those with a row for every draft. All of `ks` when none is left
/// or the block is not known here (the load then reports what it refuses).
fn widths_within_block(ks: &[u64], block: Option<u64>) -> Vec<u64> {
    let within: Vec<u64> = match block {
        Some(b) => ks
            .iter()
            .copied()
            .filter(|&k| crate::verified::ds_width_in_step(k.saturating_add(1), b, 0))
            .collect(),
        None => Vec::new(),
    };
    if within.is_empty() {
        ks.to_vec()
    } else {
        within
    }
}

/// The widths of a chain drafter with `rows` lookup rows after its block: its own, and one that
/// verifies the rows too.
fn widths_with_lookup(mut ks: Vec<u64>, rows: u64) -> Vec<u64> {
    if let (Some(&k), true) = (ks.iter().max(), rows > 0) {
        // (the step that verifies the root, the widest width's drafts and every lookup row)
        ks.push(crate::verified::ds_step_ids(k.saturating_add(1), rows).saturating_sub(1));
    }
    ks
}

/// The server's draft options as model `id` takes them: its own lookup rows
/// (`--draft-lookup <id=L>`) win over the server-wide ones.
// TODO(rusty-bends-overhaul): an own value, 0 included, is never replaced by the server-wide one.
fn draft_step_of(cfg: &ServerConfig, id: &str) -> crate::engine::step_opts::StepOpts {
    let mut step = cfg.draft_step.clone();
    let own = cfg.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.draft_lookup);
    step.draft_lookup = own.or(step.draft_lookup);
    step
}

/// The one place that turns the server's options into an engine configuration: a model load and
/// [`build_cache`] both take it from here, so the recipes one compiles are the recipes the
/// other looks up.
fn engine_config_of(
    cfg: &ServerConfig,
    id: &str,
    dir: &Path,
    max_ctx: u64,
) -> (Qwen3Config, Option<PathBuf>) {
    let mut qcfg = Qwen3Config::new(dir.to_path_buf(), cfg.kernels_dir.clone());
    let dir_of_model = dir;
    qcfg.max_ctx = max_ctx;
    qcfg.mixed_bucket_server = serves_several_models(cfg);
    qcfg.probes_file = crate::nic::options::get().probes_for(Some(id));
    qcfg.steer_file = crate::nic::options::get().steer_for(Some(id));
    qcfg.park = crate::prefix_park::config_for(Some(id));
    qcfg.cache_dir = cfg.cache_dir.clone();
    qcfg.no_cache = cfg.no_cache;
    qcfg.verbose = cfg.verbose;
    qcfg.step.profile = cfg.profile.clone();
    qcfg.prefix_slots = cfg.prefix_slots;
    qcfg.prefix_cache_asked = cfg.prefix_cache_asked;
    qcfg.prefix_ram_reservation = cfg.cache_ram_bytes;
    qcfg.ple_tier = cfg
        .per_model
        .iter()
        .find(|(k, _)| k == id)
        .and_then(|(_, opts)| opts.ple_tier)
        .or(cfg.ple_tier);
    let spec = ModelText::open(dir).and_then(|t| t.spec()).ok();
    qcfg.lanes = spec
        .as_ref()
        .map_or(1, |s| served_lanes(cfg, id, s).0 as u64);
    if let Some(s) = &spec {
        if let Ok((is_emb, eb, pool)) = embed_settings_of(cfg, id, s) {
            qcfg.embed_mode = is_emb;
            qcfg.embed_batch = eb;
            if is_emb {
                qcfg.embed_pooling = Some(pool);
            }
        }
    }
    let is_inkling2 = spec
        .as_ref()
        .is_some_and(|s| s.family == ModelFamily::Inkling2);
    let is_qwen4 = spec
        .as_ref()
        .is_some_and(|s| s.family == ModelFamily::Qwen4Moe);
    if let Some((patches, tokens, device)) = vision_plan_of(cfg, id, dir, max_ctx) {
        qcfg.vision_max_patches = patches;
        qcfg.vision_max_tokens = tokens;
        qcfg.vision_device = device;
        qcfg.vision_host_budget_bytes = cfg.vision_host_mb.saturating_mul(1 << 20);
        if device == crate::verified::VisDevice::VisCard {
            // The card tower's buffers are planned for the largest image. Its recipes are compiled
            // at load for that size (so the shared workspace covers them); other image sizes
            // compile on their first use and stay in the recipe cache.
            qcfg.vision_precompile = vec![patches];
            // `--build-cache` also compiles the sizes that usual pictures come to
            if let Ok(Some(serve)) = vision_serve_of(cfg, id, dir, max_ctx) {
                qcfg.vision_cache_sizes = serve.common_patch_counts();
            }
        }
        // audio input (the encoder's soft tokens land in the image path's feature buffer): the
        // registration's rule, so a load plans what the server advertises
        if let Ok(Some(_)) = audio_in::audio_serve_of(dir, cfg.audio_max_tokens, true) {
            qcfg.audio_max_tokens = cfg.audio_max_tokens;
        }
    }
    if let Some((_, opts)) = cfg.per_model.iter().find(|(k, _)| k == id) {
        qcfg.fp8_act = opts.fp8_act.clone();
        qcfg.fp8_cache = opts.fp8_cache.clone();
        if opts.draft_fp8.is_some() {
            qcfg.step.draft_fp8 = opts.draft_fp8;
        }
        let form = opts.moe_form.unwrap_or(crate::verified::IkMoeForm::IkMoeAuto);
        qcfg.moe_form = form;
        qcfg.moe_routed = spec
            .as_ref()
            .map_or(matches!(form, crate::verified::IkMoeForm::IkMoeRouted), |s| {
                planned_moe_routed(s, form)
            });
        qcfg.moe_cache_mb = opts.moe_cache_mb;
        qcfg.moe_cache_host_mb = opts.moe_cache_host_mb;
        qcfg.moe_cache_tier = opts.moe_cache_tier;
        qcfg.moe_lanes = opts.moe_lanes;
        if let Some(d) = opts.kv_dtype {
            qcfg.kv_dtype = d;
            qcfg.kv_fp8_values = opts.kv_fp8_values;
        }
        qcfg.kv_scales = opts.kv_scales.clone();
        qcfg.rope_scaling = opts.rope_scaling;
        if let Some(p) = opts.precision {
            qcfg.precision = p;
        }
        if let Some(p) = opts.lm_head {
            qcfg.lm_head = p;
        }
    }
    let drafter_dir = planned_drafter_of(cfg, id).and_then(|(dir, kind, mut draft_k)| {
        use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
        let method = planned_method(kind, dir.clone())?;
        // Leave Inkling 2's own MTP default empty so `Inkling2Engine::load` resolves
        // `ikr_mtp_width` identically for both CLI and server.
        if is_inkling2 && matches!(method, SpecMethod::Mtp { .. }) {
            draft_k.clear();
        }
        // and Qwen4-MoE drafters their engine's set of verify widths
        if is_qwen4 && matches!(method, SpecMethod::DFlash2 { .. } | SpecMethod::Mtp { .. }) {
            draft_k.clear();
        }
        let mut draft_k = draft_k;
        let draft_step = draft_step_of(cfg, id);
        if let SpecMethod::DSpine { draft_model } = &method {
            let hybrid = ModelText::open(dir_of_model)
                .and_then(|t| t.spec())
                .is_ok_and(|spec| spec.n_linear_layers() > 0);
            let applied = draft_step.apply_draft_options(&mut qcfg.step, hybrid, qcfg.lanes <= 1);
            // a model that opted out of the server's lookup rows leaves out the widths that
            // only those rows fill
            let opted_out = draft_step.draft_lookup == Some(0) && draft_step.draft_block.is_none();
            if !applied || opted_out {
                // (a width past the checkpoint's block needs the lookup rows or the longer
                // block of the draft options, which this model does not take)
                let block = std::fs::read_to_string(draft_model.join("config.json"))
                    .ok()
                    .and_then(|t| {
                        crate::engine::qwen3::spec::dspine::DSpineCfg::from_json(&t).ok()
                    })
                    .map(|c| c.block);
                draft_k = widths_within_block(&draft_k, block);
            }
        }
        // the other chain drafters take the lookup rows: one wider step beside their own
        let takes_rows = spec
            .as_ref()
            .is_some_and(|s| crate::engine::chain_takes_lookup_rows(s.family));
        let chain = takes_rows
            && match &method {
                SpecMethod::DFlash2 { .. } => true,
                SpecMethod::Mtp { tree, .. } => tree.is_none(),
                _ => false,
            };
        if chain {
            // the drafts before the rows: the widest width, or the checkpoint's whole block
            let block = match &method {
                // (a checkpoint directory or a GGUF drafter, read as the load reads it)
                SpecMethod::DFlash2 { draft_model } => {
                    crate::engine::qwen3::spec::dflash2::DFlash2Cfg::of_drafter(draft_model)
                        .map_or(0, |c| c.block.saturating_sub(1))
                }
                _ => 0,
            };
            let widest = draft_k.iter().copied().max().unwrap_or(1).max(block);
            let rows = draft_step
                .apply_lookup_options(&mut qcfg.step, qcfg.lanes <= 1, widest);
            draft_k = widths_with_lookup(draft_k, rows);
        }
        qcfg.spec = Some(SpecConfig { method, draft_k });
        qcfg.draft_beside = cfg.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.draft_beside.clone());
        dir
    });
    (qcfg, drafter_dir)
}

/// The start's check of every served model's context (`engine::launch_check`), with the engine
/// configuration a load of the model takes ([`engine_config_of`]): a context the engine's
/// kernels do not reach, or whose smallest device-memory plan is larger than the card's whole
/// user HBM (`card_hbm`, `None` when no card is visible), is refused with the numbers. So is a
/// Direct model whose plan is larger than a load may use. The server starts without the refused
/// models and says why; it does not start when no model is left. A graph model whose configuration
/// cannot be planned here is left to its load, which reports it.
// TODO(rusty-bends-overhaul): the start fails only when every model is refused.
fn launch_checks(cfg: &ServerConfig, card_hbm: Option<u64>, selection: Option<&direct::Comparison>) -> Result<Refusals, String> {
    use crate::engine::LaunchCheck;
    let mut refused = Refusals::new();
    // (the engine decides the NIC-core features as the server it starts in does)
    crate::nic::options::set_several_models(serves_several_models(cfg));
    for entry in &cfg.models {
        if let Some(direct::Comparison::Aliases(routes)) = selection {
            if let Some(owner) = routes.get(&entry.id) {
                if let Err(why) = owner.check_memory(&entry.id, card_hbm) {
                    refused.insert(entry.id.clone(), why);
                }
                continue;
            }
        }
        let max_ctx = served_max_ctx(cfg, &entry.id, &entry.dir);
        let (qcfg, _) = engine_config_of(cfg, &entry.id, &entry.dir, max_ctx);
        match crate::engine::launch_check(&qcfg, card_hbm) {
            Ok(Some(LaunchCheck::Passed(line))) => {
                eprintln!("[server] model '{}': {line}", entry.id)
            }
            Ok(Some(LaunchCheck::Refused(why))) => {
                refused.insert(entry.id.clone(), format!("model '{}' cannot be served as configured: {why}", entry.id));
            }
            Ok(None) => {}
            Err(e) => eprintln!(
                "[server] model '{}': its context could not be checked at the start ({e}); its load reports it",
                entry.id
            ),
        }
    }
    if refused.len() == cfg.models.len() {
        return Err(refused.into_values().collect::<Vec<_>>().join("\n"));
    }
    for (id, why) in &refused {
        eprintln!("[server] WARNING: model '{id}' is not served, the others are: {why}");
    }
    Ok(refused)
}

/// Models that are not served, by id, and why.
type Refusals = std::collections::BTreeMap<String, String>;

/// Whether this server serves several models: the input of the NIC-core feature decision
/// (`nic::options::set_several_models`), set the same way by the server and by its off-card build.
fn serves_several_models(cfg: &ServerConfig) -> bool {
    cfg.models.len() > 1
}

// Validate the entire model set before an off-card build or a lazy server start.
// A build filtered to a secondary model still uses the serving configuration.
fn check_bucket_targets(cfg: &ServerConfig) -> Result<(), String> {
    if !crate::mme::start::started().is_some_and(|s| s.buckets_requested) {
        return Ok(());
    }
    let ids = bucket_targets(cfg)?;
    eprintln!("[server] --mme-buckets-v2 targets {}", ids.join(", "));
    Ok(())
}

/// Whether a Direct worker process serves `id` (`server/direct/aliases.rs`, `prepare`), never a graph engine.
// TODO(rusty-bends-overhaul): an alias passes the V2 geometry check unchecked only if no graph engine can load it.
fn is_direct_alias(cfg: &ServerConfig, id: &str) -> bool {
    cfg.per_model.iter().any(|(own, o)| own == id && o.direct_family.is_some())
}

fn bucket_targets(cfg: &ServerConfig) -> Result<Vec<&str>, String> {
    use crate::engine::mme_moe::{bucket_target_allowed, v2_model};
    if cfg.mock_engine.is_some() {
        return Err("--mme-buckets-v2 cannot run on a mock engine".into());
    }
    let mut ids = Vec::new();
    for m in &cfg.models {
        let spec = crate::engine::model_spec(&m.dir).map_err(|e| format!("model '{}': {e}", m.id))?;
        // A Direct worker takes neither this flag nor the graph path's expert windows.
        if !is_direct_alias(cfg, &m.id) && !bucket_target_allowed(&spec, serves_several_models(cfg)) {
            return Err(format!("model '{}': incompatible with --mme-buckets-v2", m.id));
        }
        if v2_model(&spec) {
            ids.push(m.id.as_str());
        }
    }
    if ids.is_empty() {
        return Err("--mme-buckets-v2 requires a served Qwen4-35B-A3B model".into());
    }
    Ok(ids)
}

/// `--serve ... --build-cache`: compiles the off-card set of recipes for the served models
/// into the recipe cache without opening the card or listening. `only`
/// limits it to those model ids. Each model takes the engine configuration a load of it takes
/// ([`engine_config_of`]). A model family without an off-card build is skipped with a note.
pub fn build_cache(cfg: &ServerConfig, only: &[String]) -> Result<(), String> {
    if cfg.models.is_empty() {
        return Err("at least one --model <dir> is required for --serve --build-cache".into());
    }
    if let Some(id) = only
        .iter()
        .find(|o| !cfg.models.iter().any(|m| &m.id == *o))
    {
        return Err(format!(
            "--build-cache-only '{id}': no --model with that id"
        ));
    }
    check_draft_k_target(cfg)?;
    check_draft_format(cfg)?;
    check_second_drafter(cfg)?;
    check_bucket_targets(cfg)?;
    let cache = server_recipe_cache(cfg);
    if !cache.is_enabled() && crate::synapse::placement::dir().is_none() {
        return Err("--serve --build-cache requires a recipe cache (--cache-dir or GAUDIUM_RECIPE_CACHE)".into());
    }
    reclaim_recipe_staging(&cache);
    // the off-card build decides the NIC-core features as the server it prepares does: on a
    // server of several models a feature a model cannot take is off for it (and its recipes are
    // those of an engine without it), so it must not fail that model's build. The count is that
    // of the served models, not of the ones `only` picks.
    crate::nic::options::set_several_models(serves_several_models(cfg));
    let mut failed: Vec<String> = Vec::new();
    for entry in cfg
        .models
        .iter()
        .filter(|m| only.is_empty() || only.contains(&m.id))
    {
        let max_ctx = served_max_ctx(cfg, &entry.id, &entry.dir);
        let (qcfg, _) = engine_config_of(cfg, &entry.id, &entry.dir, max_ctx);
        eprintln!(
            "[server] build-cache: model '{}' at context {max_ctx}",
            entry.id
        );
        let family = ModelText::open(&entry.dir)
            .and_then(|t| t.spec())
            .map(|s| s.family)
            .map_err(|e| format!("model description of '{}': {e}", entry.id))?;
        if !crate::engine::has_offcard_build(family) {
            eprintln!(
                "[server] build-cache: model '{}' skipped: no off-card build for family {family:?} (its recipes compile on its first load)",
                entry.id
            );
            continue;
        }
        if let Err(e) = crate::engine::build_cache(&qcfg, &[]) {
            eprintln!("[server] build-cache: model '{}' FAILED: {e}", entry.id);
            failed.push(entry.id.clone());
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(format!("build-cache failed for: {}", failed.join(", ")))
    }
}

/// The HTTPS listener's certificate, as the flags and this machine allow
/// (`verified/tls_listener.bend`, `ls_start`): `None` serves plain HTTP only; an error refuses
/// the start. The key file is read by the TLS library; neither its contents nor the library's
/// view of it appear in a message.
fn start_tls(cfg: &ServerConfig) -> Result<Option<crate::tls::TlsServer>, String> {
    use crate::core::listener;
    let (cert, key) = (cfg.tls_cert.as_deref(), cfg.tls_key.as_deref());
    // the library is only looked for when HTTPS was asked for
    let lib = (cert.is_some() || key.is_some()).then(crate::tls::availability);
    let server = match (cert, key, &lib) {
        (Some(c), Some(k), Some(Ok(_))) => Some(crate::tls::TlsServer::new(c, k)),
        _ => None,
    };
    let start = listener::tls_start(
        cert.is_some(),
        key.is_some(),
        matches!(lib, Some(Ok(_))),
        matches!(server, Some(Ok(_))),
    );
    if listener::start_refused(start) {
        return Err(match server {
            Some(Err(e)) => format!("HTTPS listener (--tls-cert, --tls-key): {e}"),
            _ => "--tls-cert and --tls-key go together: give both files, or neither".into(),
        });
    }
    if listener::start_warns(start) {
        eprintln!(
            "[server] HTTPS was asked for (--tls-cert, --tls-key) and is NOT offered: {}. Serving plain HTTP only.",
            lib.as_ref().and_then(|l| l.as_ref().err()).cloned().unwrap_or_default()
        );
    }
    if !listener::serves_tls(start) {
        return Ok(None);
    }
    if let Some(Ok(version)) = &lib {
        eprintln!("[server] HTTPS on: {version}");
    }
    if let Some(c) = cert {
        log_cert_expiry(c);
    }
    Ok(server.and_then(Result::ok))
}

/// Days before its end from which the start-up line warns that the certificate needs renewing.
const CERT_RENEW_WARN_DAYS: i64 = 30;

/// The start-up line on the end of the HTTPS certificate (reported only; the server serves the
/// certificate it was given either way).
fn log_cert_expiry(cert: &Path) {
    let renew = "renew it (gaudium --make-cert <dir> --cert-overwrite, then restart)";
    match crate::tls_cert::cert_file_expiry(cert) {
        Ok((until, days)) if days < 0 => eprintln!(
            "[server] WARNING: the HTTPS certificate {} has EXPIRED ({until}): browsers refuse it; {renew}",
            cert.display()
        ),
        Ok((until, days)) if days < CERT_RENEW_WARN_DAYS => eprintln!(
            "[server] WARNING: the HTTPS certificate {} ends in {days} days ({until}): {renew}",
            cert.display()
        ),
        Ok((until, days)) => {
            eprintln!("[server] HTTPS certificate valid until {until} ({days} days left)")
        }
        Err(e) => eprintln!("[server] HTTPS certificate: its end could not be read ({e})"),
    }
}

/// Longest wait for a connection before the accept loop looks at the stop request again.
const ACCEPT_WAIT_MS: i32 = 200;

pub fn run_server(cfg: ServerConfig) -> Result<(), String> {
    let mut cfg = cfg;
    registry::restore(&mut cfg)?;
    run_server_with(cfg, None)
}

/// Answers each connection on a thread of its own until the server stops or leaves.
fn accept_requests(state: &Arc<AppState>, listener: &TcpListener) {
    accept_while(state, listener, || !crate::signals::term_requested() && !state.fault_exit.due());
}

fn accept_while(state: &Arc<AppState>, listener: &TcpListener, on: impl Fn() -> bool) {
    while on() {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let st = Arc::clone(state);
                thread::spawn(move || handle_connection(st, stream));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                // Remove the observatory watch marker once nobody has polled for ~10 s.
                crate::observatory::prune_idle_watch();
                // Nothing to accept: wait for a connection, not for a sleep tick (a request is
                // taken when it arrives). The timeout bounds how long a stop request waits.
                crate::signals::wait_readable(
                    std::os::fd::AsRawFd::as_raw_fd(listener),
                    ACCEPT_WAIT_MS,
                );
            }
            Err(e) => {
                eprintln!("[server] accept error: {e}");
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

fn run_server_with(cfg: ServerConfig, comparison: Option<direct::Comparison>) -> Result<(), String> {
    struct WatchCleanup;
    impl Drop for WatchCleanup {
        fn drop(&mut self) {
            crate::observatory::cleanup_watch_file();
        }
    }
    let _watch_cleanup = WatchCleanup;
    if cfg.models.is_empty() {
        return Err("at least one --model <dir> is required for --serve".into());
    }
    check_draft_k_target(&cfg)?;
    check_draft_format(&cfg)?;
    check_second_drafter(&cfg)?;
    check_bucket_targets(&cfg)?;
    fault_exit::check(&cfg)?;
    if let Some(dir) = &cfg.exit_on_card_fault {
        crate::engine::direct_restarts::keep_in(dir, cfg.port);
    }
    let cache = server_recipe_cache(&cfg);
    validate_recipe_preparation(
        cfg.recipe_preparation,
        cfg.mock_engine.is_some(),
        cache.is_enabled(),
        crate::synapse::placement::dir().is_some(),
    )?;
    if cfg.mock_engine.is_none() {
        reclaim_recipe_staging(&cache);
    }
    // Settings that can refuse the start are checked before anything is loaded.
    let mut proxy = proxy::McpProxy::new(&cfg.mcp_proxy, cfg.api_key.is_some())?;
    let tls = start_tls(&cfg)?;
    // the names of the HTTPS certificate are names the server is opened by
    if let (true, Some(_), Some(cert)) = (proxy.enabled(), &tls, cfg.tls_cert.as_deref()) {
        match crate::tls_cert::cert_file_dns_names(cert) {
            Ok(n) => proxy.add_server_names(&n),
            Err(e) => eprintln!(
                "[server] the names of the HTTPS certificate could not be read ({e}); the MCP proxy takes only localhost, addresses and --server-name"
            ),
        }
    }
    // Shared stop-request handler; re-asserted by the device layer after every card open, because
    // the runtime replaces signal dispositions while initializing.
    crate::signals::install();
    // The readout reads each engine's launch feed and profile block in-process, whether or not
    // a live-record directory is configured.
    crate::live_report::enable_in_memory();
    if let Some(p) = &cfg.a2ui_prompt {
        a2ui::use_prompt_file(p.clone());
    }
    let media_rt = match crate::media::MediaRuntime::init(&cfg.vdec, Some(0), 32) {
        Ok(rt) => {
            eprintln!("[server] vdec: {}", rt.status_summary());
            rt
        }
        Err(e) => {
            eprintln!("[server] vdec init warning ({e}); using CPU media fallback");
            let mut fallback = cfg.vdec;
            fallback.mode = crate::verified::VdecMode::VdecModeCpu;
            fallback.hbm_bps = 0;
            crate::media::MediaRuntime::init(&fallback, Some(0), 32)
                .expect("CPU fallback MediaRuntime must initialize")
        }
    };

    let mut models = Vec::with_capacity(cfg.models.len());
    let mut tokenizers = crate::model_text::SharedTokenizers::default();
    for entry in &cfg.models {
        // a checkpoint directory or a GGUF file: its text resources from one place
        let text = ModelText::open(&entry.dir).map_err(|e| format!("model '{}': {e}", entry.id))?;
        let mut spec = text
            .spec()
            .map_err(|e| format!("model description of '{}': {e}", entry.id))?;
        spec.validate()
            .map_err(|e| format!("invalid ModelSpec for '{}': {e}", entry.id))?;
        let tok = tokenizers
            .of(&text, spec.vocab)
            .map_err(|e| format!("load tokenizer for '{}': {e}", entry.id))?;
        let mut extra_eos_ids = Vec::new();
        // `<|tool_response>`: where a Gemma 4 reply hands over to the tool results of its calls
        for special in ["<|im_end|>", "<|endoftext|>", "<turn|>", "<|tool_response>"] {
            if let Some(id) = tok.token_id(special) {
                extra_eos_ids.push(id);
            }
        }
        let mut chat = match ChatTemplate::load_model(&text) {
            Ok(Some((t, note))) => {
                if let Some(note) = note {
                    eprintln!(
                        "[server] model '{}': {note}; reasoning and tool calls are parsed in the default form",
                        entry.id
                    );
                }
                Some(t)
            }
            Ok(None) => {
                eprintln!(
                    "[server] model '{}' has no chat template: built-in text template, no tool calling",
                    entry.id
                );
                None
            }
            Err(e) => {
                eprintln!(
                    "[server] model '{}': chat template not usable ({e}): built-in text template, no tool calling",
                    entry.id
                );
                None
            }
        };
        if let Some(levels) = cfg
            .per_model
            .iter()
            .find(|(k, _)| k == &entry.id)
            .and_then(|(_, o)| o.effort_levels)
        {
            effort_override(chat.as_mut(), levels)
                .map_err(|e| format!("--effort-levels {}: {e}", entry.id))?;
        }
        if let Some(t) = chat.as_ref().filter(|t| t.effort.supported()) {
            eprintln!(
                "[server] model '{}': reasoning effort levels {}",
                entry.id,
                t.effort.advertised().join(", ")
            );
        }
        let qwen4_protocol = text.uses_qwen4_protocol();
        if qwen4_protocol {
            eprintln!(
                "[server] model '{}': Qwen4 chat protocol (segment-safe), reasoning effort levels {}",
                entry.id,
                chat::QWEN4_EFFORT_LEVELS.join(", ")
            );
        }
        let format = match &chat {
            // the protocol fixes the output form
            _ if qwen4_protocol => builtin_format(spec.family),
            Some(t) => t.format.clone(),
            None => builtin_format(spec.family),
        };
        // the tokens that end a reply of the model's own output form (a block form: its
        // end-of-sequence token and the other roles' headers)
        for marker in format.stop_markers() {
            if let Some(id) = tok.token_id(marker).filter(|id| !extra_eos_ids.contains(id)) {
                extra_eos_ids.push(id);
            }
        }
        // `--max-ctx` (or the model's own `--model-ctx`), the total of its parallel slots: each
        // slot's share, clamped to the model's own limit.
        let budget = ctx_budget::CtxBudget::of(&cfg, &entry.id);
        if !embed_settings_of(&cfg, &entry.id, &spec).is_ok_and(|(emb, _, _)| emb) {
            budget.per_slot().map_err(|e| format!("model '{}': {e}", entry.id))?;
            if let Some(line) = budget.log_line(&entry.id) {
                eprintln!("{line}");
            }
        }
        let max_ctx = served_max_ctx(&cfg, &entry.id, &entry.dir);
        let mut vision = vision_serve_of(&cfg, &entry.id, &entry.dir, max_ctx)
            .map_err(|e| format!("vision input of '{}': {e}", entry.id))?;
        // the graph engine of Gemma 4 reads images only
        let direct = comparison.as_ref().is_some_and(|c| c.direct_alias(&entry.id));
        if direct {
            crate::engine::settle_values(&mut spec, || engine_config_of(&cfg, &entry.id, &entry.dir, max_ctx).0);
        }
        if crate::nic::options::get().steer_for(Some(&entry.id)).is_some() {
            let apply = crate::steer::apply_status_for(spec.family, direct);
            if !apply.wired {
                eprintln!(
                    "[server] model '{}': --steer reads and reports only on this engine ({})",
                    entry.id, apply.why
                );
            }
        }
        if let Some(v) = vision.as_mut().filter(|_| !direct && spec.family == ModelFamily::Gemma4) {
            v.spec.video = None;
        }
        if vision.is_none() && spec.has_vision && engine_runs_tower(spec.family) && cfg.vision {
            if let Some((_, kind, _)) =
planned_drafter_of(&cfg, &entry.id).filter(|d| {
                    !drafter_runs_with_vision(Some(d.1), spec.family)
                })
            {
                eprintln!(
                    "[server] model '{}': served text only: its {kind} drafter is not validated with image input for this model family (plain decode, DSpine, a Qwen model's DFlash2 drafter and MTP head, Inkling 2's own drafter and Gemma 4's -assistant drafter are)",
                    entry.id
                );
            }
        }
        if let Some(v) = &vision {
            eprintln!(
                "[server] model '{}': image{} input, images up to {} patches ({} pixels), {} image tokens per request",
                entry.id,
                if v.spec.video.is_some() { " and video" } else { "" },
                v.max_patches,
                v.spec.max_pixels,
                v.max_tokens,
            );
        }
        let audio = audio_in::audio_serve_of(&entry.dir, cfg.audio_max_tokens, vision.is_some())
            .map_err(|e| format!("audio input of '{}': {e}", entry.id))?;
        if let Some(a) = &audio {
            eprintln!(
                "[server] model '{}': audio input, clips up to {} soft tokens ({:.1} s), {} audio tokens per request",
                entry.id,
                a.budget.clip_tokens,
                a.max_clip_s(),
                a.budget.request_tokens,
            );
        }
        let (is_embedding, embed_batch, pooling) = embed_settings_of(&cfg, &entry.id, &spec)?;
        // (a Direct owner states the formats it embeds in itself)
        if is_embedding && cfg.per_model.iter().all(|(id, own)| *id != entry.id || own.direct_family.is_none()) {
            let (plan, _) = engine_config_of(&cfg, &entry.id, &entry.dir, max_ctx);
            crate::engine::fp8_graph::require_bf16(&plan, "embedding")
                .map_err(|e| format!("model '{}': {e}", entry.id))?;
        }
        let lanes = lanes_of(&cfg, &entry.id, &spec);
        let switch_hold = switch_hold_of(&cfg, &entry.id);
        if !switch_hold.is_zero() {
            eprintln!(
                "[server] model '{}': switch hold {}s (minimum residency before another model may swap it out)",
                entry.id,
                switch_hold.as_secs()
            );
        }
        let n_ctx_train = text.max_positions();
        let n_ctx_max = crate::engine::offered_ctx(
            &entry.dir,
            cfg.per_model.iter().find(|(k, _)| *k == entry.id).map_or_else(Default::default, |(_, o)| o.rope_scaling),
        );
        models.push(RegisteredModel {
            id: entry.id.clone(),
            dir: entry.dir.clone(),
            spec,
            chat,
            qwen4_protocol,
            format,
            begin_id: text.begin_id(&tok),
            tokenizer: tok,
            extra_eos_ids,
            max_ctx,
            ctx_budget: budget,
            vision,
            images_left_out: cfg.per_model.iter().find(|(id, _)| *id == entry.id).and_then(|(_, own)| own.images_left_out.clone()),
            gen_defaults: text
                .generation_config()
                .map(|t| SamplerDefaults::from_generation_config(&t))
                .unwrap_or(SamplerDefaults::FALLBACK),
            suppressed: text.suppressed_ids().map_err(|e| format!("model {}: {e}", entry.id))?,
            gemma_closes_thought: text
                .chat_template_source()
                .map(|t| crate::tokenizer::gemma4_template_closes_thought(&t))
                .unwrap_or(false),
            n_ctx_train,
            n_ctx_max,
            audio,
            lanes,
            text,
            is_embedding,
            embed_batch,
            pooling,
            switch_hold,
        });
    }

    // A context no load can run is refused here, not on the first request for the model.
    let mut refused = Refusals::new();
    if cfg.mock_engine.is_none() {
        let card_hbm = context::capacity(&cfg)?;
        let resident = match &comparison {
            Some(direct::Comparison::Direct(owner)) => Some(owner.resident_bytes),
            Some(direct::Comparison::DSpine {resident_bytes,..}) => Some(*resident_bytes),
            _ => None,
        };
        if let Some(planned) = resident {
            if let Some(capacity) = card_hbm.map(crate::engine::direct_hbm::limit_of).filter(|&n| n < planned) {
                return Err(format!("Direct-SCAL needs {planned} HBM bytes, and a load may use {capacity}"));
            }
            eprintln!("[server] Direct-SCAL resident allocation {planned} bytes including SDK reservations");
        } else {
            refused = launch_checks(&cfg, card_hbm, comparison.as_ref())?;
        }
    }

    // The plans and the tokenizers' files took several hundred MiB that are free again. The next
    // trim comes with the first load, which on a `--lazy` server may be hours away and on any needs
    // the memory itself; the size of the prompt cache below goes by what the host has free.
    crate::hostmem::trim_allocator_heap();
    let host_cache = host_cache_of(&cfg)?;
    let files = match &cfg.files.dir {
        Some(dir) => {
            let st = file_store::FileStore::open(
                dir,
                cfg.files.quota_bytes,
                cfg.files.max_file_bytes,
                cfg.files.max_files,
            )?;
            let (used, free, quota) = st.usage();
            let (count, max_count) = st.file_count();
            eprintln!(
                "[server] Files API on: {used} of {quota} bytes in use, {free} free, files up to {} bytes, {count} of {max_count} files",
                st.cap()
            );
            let (n, bytes) = st.unreachable(&file_store::Owner::of_config(cfg.api_key.as_deref()));
            if n > 0 {
                eprintln!(
                    "[server] Files API: {n} files ({bytes} bytes) are not served (stored under \
                     another API key or none, or with unreadable metadata) and count against the \
                     quota; docs/files-api.md says how to remove them"
                );
            }
            Some(Arc::new(st))
        }
        None => None,
    };

    let batches = match &cfg.batches.dir {
        Some(_) => {
            let st = batches::BatchStore::open(cfg.batches.clone())?;
            eprintln!("[server] batches on: {}", batches::summary(&st));
            Some(Arc::new(st))
        }
        None => None,
    };

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
    let _ = listener.set_nonblocking(true);

    let n_models = models.len();
    // a feature on the NIC cores that a model cannot take is off for that model on a server of
    // several models, and fails the load of a server of one (`nic::options::decide`)
    crate::nic::options::set_several_models(serves_several_models(&cfg));
    let dfusion = fusion::open(&cfg, &models, comparison.as_ref(), &refused)?;
    registry::commit()?;
    let state = Arc::new(AppState {
        dfusion,
        comparison,
        cfg: cfg.clone(),
        models,
        refused,
        slot: Mutex::new(EngineSlot {
            weight_selection: Default::default(),
            engine: None,
            resident_idx: Some(0),
            lifecycle: Lifecycle::Parked,
            detail: if cfg.lazy {
                "ready (lazy: will load on first request)".into()
            } else {
                "initializing".into()
            },
            since: Instant::now(),
            last_activity: Instant::now(),
            admin_parked: false,
            hold: false,
            active_requests: 0,
            waiting: vec![0; n_models],
            switches: 0,
            last_switch_s: None,
            disabled_taps: Default::default(),
            loaded_taps_off: 0,
            loads: Default::default(),
            switching_for: None,
            last_warmup_s: None,
            last_live_json: None,
            last_request_json: None,
            hbm_bytes: None,
            facts: None,
            prefix: None,
            host_tier: None,
            idle_due: false,
            decode_recipes: VecDeque::new(),
            insight_off: vec![None; n_models],
            teardown_failed: None,
        }),
        card_op: Mutex::new(()),
        card: cfg.card_queue.clone().map(card_queue::CardQueue::new),
        cancels: Mutex::new(HashMap::new()),
        next_req_id: AtomicU64::new(1),
        hub: EventHub::new(),
        dtypes: Mutex::new(HashMap::new()),
        turns: TurnQueue::default(),
        proxy,
        tls,
        host_cache,
        files,
        batches,
        turn: turn_prefill::TurnPrefill::pausing(turn_prefill::PAUSE),
        fault_exit: Default::default(),
        refused_prompts: Default::default(),
        lanes: lanes::LaneHub::new(n_models),
        recent: requests::RecentRequests::new(requests::RECENT_REQUESTS),
        insight_ctx: Mutex::new(insight::Contexts::default()),
        stream_heartbeat_ms: AtomicU64::new(SSE_HEARTBEAT_MS),
        responses: response_store::ResponseStore::new(cfg.response_store),
        media: Mutex::new(media_rt),
        embeds: embeddings::EmbedHub::new(n_models),
    });
    if cfg.card_queue.is_some() {
        // the queue's holder record and log are the queue's own: the live record writes neither
        crate::live_report::set_queue_member();
    }
    {
        let weak = Arc::downgrade(&state);
        crate::live_report::set_busy_on_change(Some(Arc::new(move || {
            if let Some(st) = weak.upgrade() {
                st.publish_engine_event();
            }
        })));
    }
    if let Some(cq) = &state.card {
        let weak = Arc::downgrade(&state);
        cq.set_on_change(Box::new(move || {
            if let Some(st) = weak.upgrade() {
                st.publish_engine_event();
            }
        }));
        cq.start();
        let c = cq.config();
        eprintln!(
            "[server] card queue: {} (state {}), owner {}, lease {} min per renewal, idle yield {} s, fair wait {} s / pause {} s, idle release {} s",
            c.tool.display(),
            c.dir.display(),
            c.owner,
            c.lease_min,
            c.limits.yield_s,
            c.limits.fair_s,
            c.limits.pause_s,
            c.limits.release_s
        );
    }

    if state.batches.is_some() {
        batches::spawn_runner(Arc::clone(&state));
    }

    if cfg.turn_prefill {
        for (i, m) in state.models.iter().enumerate().filter(|(_, m)| !m.is_embedding) {
            eprintln!("{}", turn_prefill::told(m, state.is_direct(i)));
        }
        turn_prefill::spawn(Arc::clone(&state), crate::signals::term_requested).map_err(|e| format!("start the turn prefill: {e}"))?;
    }

    let recipe_worker = if cfg.recipe_preparation == RecipePreparation::Idle || state.dfusion.is_some() {
        Some(spawn_idle_recipe_worker(Arc::clone(&state), crate::signals::term_requested)?)
    } else {
        None
    };

    // The recipe-cache trim starts once the first load has taken (and marked) its recipes, so it
    // never races that load for an entry; with --lazy it starts now.
    let (trim_start, trim_wait) = std::sync::mpsc::channel::<()>();
    if let Some(trim) = cfg.cache_trim.clone() {
        if let Err(e) = crate::synapse::recipe_trim::spawn_server_trim(trim, trim_wait) {
            eprintln!("[server] recipe cache trim not started: {e}");
        }
    }

    // Optional eager warm-up in a background thread so HTTP/UI responds immediately!
    if !cfg.lazy {
        let st = Arc::clone(&state);
        thread::Builder::new()
            .name("gaudium-eager-load".into())
            .spawn(move || {
                // the first model that can be served (`launch_checks` leaves one)
                let first = (0..st.models.len()).find(|&i| st.refusal(i).is_none()).unwrap_or(0);
                st.slot.lock().unwrap().loads.ask(first, load_origin::By::Start, None);
                let loaded = st.ensure_loaded(first, true);
                st.slot.lock().unwrap().loads.answered(first, &loaded);
                if let Err(e) = loaded {
                    eprintln!("[server] initial model load failed: {e}");
                }
                let _ = trim_start.send(());
            })
            .ok();
    } else {
        drop(trim_start);
    }

    // Card power, temperature and utilization for the readout (`--card-telemetry`), sampled
    // on a thread of its own.
    {
        let st = Arc::clone(&state);
        telemetry::start(move |ev| {
            st.hub.publish(ev);
        });
    }

    // Idle auto-park watchdog thread (keeps card free when unused!).
    if cfg.idle_park_secs > 0 || state.card.is_some() {
        let st = Arc::clone(&state);
        // a member of the queue looks every second: its pauses are short
        let every = Duration::from_secs(if state.card.is_some() { 1 } else { 5 });
        thread::Builder::new()
            .name("gaudium-idle-park".into())
            .spawn(move || loop {
                if crate::signals::term_requested() {
                    break;
                }
                thread::sleep(every);
                // past the max wait no request starts (those that wait keep their turn), so the
                // card goes back once the running ones end, however close the chats come
                st.turns.set_gate(st.max_wait_due());
                let verdict = || st.idle_verdict(None);
                if verdict().is_some() {
                    // asked again once no other card operation runs: a load that came first is not
                    // undone
                    let _ = st.park_when(false, None, &verdict);
                }
            })
            .ok();
    }

    if let Some(line) = state.proxy.summary(cfg.api_key.is_some()) {
        eprintln!("[server] {line}");
        let loopback = cfg.host.eq_ignore_ascii_case("localhost")
            || cfg
                .host
                .trim_start_matches('[')
                .trim_end_matches(']')
                .parse::<std::net::IpAddr>()
                .is_ok_and(|a| a.is_loopback());
        if !loopback && cfg.api_key.is_none() {
            eprintln!(
                "[server] WARNING: the MCP proxy is reachable from other machines ({}) without authentication: no --api-key is set",
                cfg.host
            );
        }
    }
    if let Some(tok_s) = cfg.mock_engine {
        eprintln!(
            "[server] MOCK ENGINE (--mock-engine): no model runs and the card is never opened; every request gets a fixed reply at {tok_s} tokens a second"
        );
    }
    eprintln!(
        "[server] repetition guard ({}): {}",
        loop_guard::FLAG,
        cfg.loop_guard.describe()
    );
    eprintln!(
        "[server] listening on http://{0}/{1} (models: {2}, lazy={3}, idle_park={4}s, ui={5})",
        addr,
        if state.tls.is_some() {
            use crate::core::listener::PlainHttpMode as M;
            let plain = match cfg.tls_http {
                M::LsHttpRedirect => "redirected to https, loopback clients answered",
                M::LsHttpStrict => "redirected to https",
                M::LsHttpAllow => "answered",
            };
            format!(" and https://{addr}/ (same port; plain HTTP {plain}; --tls-http)")
        } else {
            String::new()
        },
        state
            .models
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        cfg.lazy,
        cfg.idle_park_secs,
        cfg.ui_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".into()),
    );

    accept_requests(&state, &listener);
    shut_down(&state, &listener, recipe_worker)
}

/// The end of a server that was asked to stop, or leaves. It says how it is until then, and ends by its
/// limit whatever hangs.
fn shut_down(state: &Arc<AppState>, listener: &TcpListener, recipe_worker: Option<thread::JoinHandle<()>>) -> Result<(), String> {
    let stopped = state.fault_exit.stop();
    let deadline = fault_exit::Deadline::new(state, stopped);
    let ends = AtomicBool::new(false);
    thread::scope(|s| {
        s.spawn(|| accept_while(state, listener, || !ends.load(Ordering::Acquire)));
        s.spawn(|| fault_exit::end_replies(state, stopped, &ends));
        // (also behind a panic, which would else wait for that thread for good)
        struct Ends<'a>(&'a AtomicBool);
        impl Drop for Ends<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _ends = Ends(&ends);
        let released = close_all(state, recipe_worker);
        // (before the server leaves the queue of the card: its worker may still hold it)
        crate::engine::direct_left::outlive();
        deadline.waited();
        if let Some(cq) = &state.card {
            // (a panic would end the server with a code of its own, maybe beside a worker)
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cq.shutdown()));
        }
        // (a reply that ended late still has a moment to be sent)
        match state.fault_exit.answered(stopped.max(Instant::now() - Duration::from_secs(7))) {
            0 => {}
            n => crate::engine::direct_left::tell(format_args!("[server] {n} replies were still being sent and end here, cut off")),
        }
        if state.comparison.is_some() {
            released?;
        }
        Ok(())
    })
}

/// Closes the engine and whatever else the server runs. A panic in it, or a request that a panic ended,
/// leaves no engine open: its worker would never be asked to close the card.
fn close_all(state: &Arc<AppState>, recipe_worker: Option<thread::JoinHandle<()>>) -> Result<(), String> {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let failed = |_| Err("the shutdown failed with a panic".to_string());
    let released = catch_unwind(AssertUnwindSafe(|| close_in_order(state, recipe_worker))).unwrap_or_else(failed);
    if released.is_err() {
        let last = catch_unwind(AssertUnwindSafe(|| {
            let _stop = state.held(&state.turn.load_stop).claim();
            let _op = state.held(&state.card_op);
            let mut s = state.held(&state.slot);
            // (whoever counted one has ended: each has the card operation)
            s.active_requests = 0;
            let Some(engine) = s.engine.take() else { return Ok(()) };
            s.lifecycle = Lifecycle::Stopping;
            drop(s);
            state.finish_engine_drop(engine, "server shutdown")
        }));
        if let Err(e) = last.unwrap_or_else(failed) {
            crate::engine::direct_left::tell(format_args!("[server] the last engine did not close in order: {e}"));
        }
    }
    released
}

fn close_in_order(state: &Arc<AppState>, recipe_worker: Option<thread::JoinHandle<()>>) -> Result<(), String> {
    state.fault_exit.begin();
    // Graceful shutdown on SIGINT / SIGTERM: close SSE streams and release card + cardlock!
    // A recipe worker may be running turn prefill. Signal its cancellation before joining
    // the worker, which still finishes any recipe compile already in progress.
    let _shutdown_claim = state.cancel_turn_prefill();
    state.hub.close();
    if let Some(cq) = &state.card {
        // no load starts from here on (the park below waits for one that runs)
        cq.stop();
    }
    if let Some(worker) = recipe_worker {
        let _ = worker.join();
    }
    let released = state.park(false, "server shutdown");
    if let Some((_, runtime)) = &state.dfusion {
        let checkpoint = if released.is_ok() {
            runtime.finish_server()
        } else {
            runtime.save()
        };
        if let Err(e) = checkpoint {
            eprintln!("[server] DFusion shutdown checkpoint failed: {e}");
        }
    }
    released
}

// ============================================================================
// Minimal Zero-Dep HTTP/1.1 Parser & Router
// ============================================================================

struct HttpRequest {
    method: String,
    /// The request target as sent (path and query, not decoded).
    target: String,
    path: String,
    query: HashMap<String, String>,
    headers: HashMap<String, String>,
    body: Vec<u8>,
    /// For a request whose handler streams its body (an upload, `files::streams_body`): the body
    /// bytes already read past the head; `body` is then empty and the rest is still on the
    /// connection.
    streamed: Option<Vec<u8>>,
}

/// Reads one request. Its head (request line and headers) is bounded by `limits`: past them the
/// error is a 431, and an obsolete folded header line is a 400.
fn read_http_request(
    stream: &mut Conn,
    limits: HeadLimits,
) -> Result<Option<HttpRequest>, RequestError> {
    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    let mut head_left = limits.bytes;
    let n = http_head::read_head_line(&mut reader, &mut req_line, &mut head_left, limits)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed HTTP request line".into());
    }
    let interim = parts.get(2).is_some_and(|v| *v == "HTTP/1.1");
    reader.get_mut().accepts_interim(interim);
    let method = parts[0].to_uppercase();
    let raw_target = parts[1];
    let (raw_path, raw_query) = raw_target
        .split_once('?')
        .map_or((raw_target, ""), |(p, q)| (p, q));
    let path = percent_decode(raw_path);
    let query = parse_query(raw_query);

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut header_lines = 0;
    loop {
        let mut line = String::new();
        let r = http_head::read_head_line(&mut reader, &mut line, &mut head_left, limits)?;
        if r == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        http_head::check_header_line(&line, header_lines, limits)?;
        header_lines += 1;
        if let Some((k, v)) = line.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            // RFC 9112: a request with more than one Host is refused (which one would count?)
            if k == "host" && headers.contains_key("host") {
                return Err("more than one Host header".into());
            }
            // RFC 9110 5.3 / RFC 7239: each front end of a chain may add its own line. Every
            // line is kept, joined into one list in the order received, so the hosts an outer
            // front end names are checked as well as the inner one's.
            if k == "x-forwarded-host" || k == "forwarded" {
                if let Some(prev) = headers.get_mut(&k) {
                    prev.push_str(", ");
                    prev.push_str(v.trim());
                    continue;
                }
            }
            headers.insert(k, v.trim().to_string());
        }
    }

    if files::streams_body(&method, &path) {
        let prefix = reader.buffer().to_vec();
        return Ok(Some(HttpRequest {
            method,
            target: raw_target.to_string(),
            path,
            query,
            headers,
            body: Vec::new(),
            streamed: Some(prefix),
        }));
    }

    let mut body = Vec::new();
    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    if is_chunked {
        loop {
            // The size line (with any chunk extensions) is bounded like a head line.
            let mut sz_line = String::new();
            reader
                .by_ref()
                .take(limits.bytes as u64)
                .read_line(&mut sz_line)
                .map_err(|e| format!("read chunk size: {e}"))?;
            if sz_line.len() >= limits.bytes && !sz_line.ends_with('\n') {
                return Err("chunk size line too long".into());
            }
            let hex = sz_line.trim().split(';').next().unwrap_or("0");
            let sz = usize::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid chunk size '{hex}'"))?;
            if sz == 0 {
                break;
            }
            if body.len().saturating_add(sz) > MAX_REQUEST_BODY_BYTES {
                return Err("request body exceeds 32 MiB limit".into());
            }
            let start = body.len();
            body.resize(start + sz, 0);
            reader
                .read_exact(&mut body[start..])
                .map_err(|e| format!("read chunk bytes: {e}"))?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(cl_str) = headers.get("content-length") {
        let cl: usize = cl_str.parse().map_err(|_| "invalid Content-Length")?;
        if cl > MAX_REQUEST_BODY_BYTES {
            return Err("request body exceeds 32 MiB limit".into());
        }
        body.resize(cl, 0);
        if cl > 0 {
            reader
                .read_exact(&mut body)
                .map_err(|e| format!("read body: {e}"))?;
        }
    }

    let target = raw_target.to_string();
    Ok(Some(HttpRequest {
        method,
        target,
        path,
        query,
        headers,
        body,
        streamed: None,
    }))
}

fn write_response_with_body(
    stream: &mut Conn,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    send_body: bool,
) {
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, X-Api-Key\r\n\
         {}{}\
         Connection: close\r\n\r\n",
        body.len(),
        stream.hsts_line(),
        stream.retry_line()
    );
    let _ = stream.write_all(head.as_bytes());
    if send_body && !body.is_empty() {
        let _ = stream.write_all(body);
    }
    let _ = stream.flush();
}

fn write_response(
    stream: &mut Conn,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) {
    write_response_with_body(stream, status, reason, content_type, body, true);
}

fn write_json(stream: &mut Conn, status: u16, json: &str) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        429 => "Too Many Requests",
        413 => "Payload Too Large",
        422 => "Unprocessable Content",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        529 => "Overloaded",
        _ => "Internal Server Error",
    };
    write_response(
        stream,
        status,
        reason,
        "application/json; charset=utf-8",
        json.as_bytes(),
    );
}

/// What `GET /health` says. A server that loads, or loads again behind a failed request, is well: only
/// one whose card stays closed until it starts again is not. Answered without a key, so it says nothing
/// of the fault itself. One that stops, since when, says what it waits for.
// TODO(rusty-bends-overhaul): a server is unwell exactly while it stops or its card is closed for good.
fn health(closed_for_good: bool, stopping: Option<(Instant, fault_exit::Waits)>) -> (u16, String) {
    let unwell = |status, reason, message: &str, more: String| {
        (503, format!(r#"{{"status":"{status}","reason":"{reason}"{more},"error":{{"message":"{message}","type":"server_error","code":503}}}}"#))
    };
    if let Some((since, waits)) = stopping {
        let more = format!(r#","waited_s":{},"limit_s":{}"#, since.elapsed().as_secs(), crate::engine::direct_left::stop_limit().as_secs());
        let (reason, words) = waits.told();
        return unwell("stopping", reason, &format!("the server was asked to stop and {words}"), more);
    }
    if closed_for_good {
        return unwell("error", "card_closed", "the card is closed after a fault; restart the server", String::new());
    }
    (200, r#"{"status":"ok"}"#.into())
}

fn write_error(stream: &mut Conn, status: u16, err_type: &str, msg: &str) {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"code\":{}}}}}",
        jq(msg),
        jq(err_type),
        status
    );
    write_json(stream, status, &body);
}

/// An error about one request field, named in `param`.
fn write_param_error(stream: &mut Conn, status: u16, err_type: &str, param: &str, msg: &str) {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"param\":{},\"code\":{}}}}}",
        jq(msg),
        jq(err_type),
        jq(param),
        status
    );
    write_json(stream, status, &body);
}

fn write_sse_headers(stream: &mut Conn) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream; charset=utf-8\r\n\
         Transfer-Encoding: chunked\r\n\
         Cache-Control: no-cache, no-store\r\n\
         X-Accel-Buffering: no\r\n\
         Access-Control-Allow-Origin: *\r\n\
         {}\
         Connection: close\r\n\r\n",
        stream.hsts_line()
    );
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

fn write_sse_chunk(stream: &mut Conn, data: &[u8]) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    // one write per chunk (one TLS record on an HTTPS connection)
    let mut out = Vec::with_capacity(data.len() + 16);
    out.extend_from_slice(format!("{:x}\r\n", data.len()).as_bytes());
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    stream.write_all(&out)?;
    stream.flush()
}

fn write_sse_end(stream: &mut Conn) {
    let _ = stream.write_all(b"0\r\n\r\n");
    let _ = stream.flush();
}

/// The credential a request authenticated with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Credential<'a> {
    /// The server has no API key: every request is let in.
    Open,
    /// The server's configured key, which the request presented as a Bearer token or as
    /// `x-api-key` (the configured value, never the text the request sent).
    Key(&'a str),
}

/// The credential that lets `req` in, or `None` when it presents none that matches. A request may
/// carry both headers; one of them matching the configured key is enough, and the other is
/// ignored. Authentication (`check_auth`) and file ownership (`files::owner_of`) both read this,
/// so a file always belongs to the key that let its request in, never to a header that did not.
fn credential<'a>(cfg: &'a ServerConfig, req: &HttpRequest) -> Option<Credential<'a>> {
    let Some(expected) = cfg.api_key.as_deref() else {
        return Some(Credential::Open);
    };
    let bearer = req
        .headers
        .get("authorization")
        .and_then(|a| a.strip_prefix("Bearer "))
        .is_some_and(|t| key_matches(t.trim(), expected));
    let x_key = req
        .headers
        .get("x-api-key")
        .is_some_and(|k| key_matches(k.trim(), expected));
    (bearer || x_key).then_some(Credential::Key(expected))
}

/// Whether `presented` equals the configured key `expected`, in time that depends only on the
/// length of `expected`: every byte of the key is compared whatever the first mismatch, so the
/// response time does not tell a client how much of a guess was right.
// TODO(rusty-bends-overhaul): key_matches(a, b) == (a == b) for every a and b, and its work depends only on b.len().
fn key_matches(presented: &str, expected: &str) -> bool {
    let (p, e) = (presented.as_bytes(), expected.as_bytes());
    let mut diff = u8::from(p.len() != e.len());
    for (i, &b) in e.iter().enumerate() {
        diff = std::hint::black_box(diff | (p.get(i).copied().unwrap_or(0) ^ b));
    }
    diff == 0
}

fn check_auth(cfg: &ServerConfig, req: &HttpRequest) -> bool {
    credential(cfg, req).is_some()
}

/// Serves one accepted socket: plain HTTP, or TLS when the client opens with a handshake and the
/// server has a certificate.
fn handle_connection(state: Arc<AppState>, tcp: TcpStream) {
    // An address that cannot be read counts as another machine's (the request is redirected).
    let loopback = tcp
        .peer_addr()
        .is_ok_and(|a| a.ip().to_canonical().is_loopback());
    if let Some(stream) = Conn::open(tcp, state.tls.as_ref(), state.cfg.hsts_max_age) {
        handle_request(Arc::clone(&state), stream, loopback);
    }
    // The connection is closed: nothing of a response waits for what follows. After a chat
    // request the engine now gets its idle time (the host-RAM tier's save).
    if state.fault_exit.stopping().is_none() {
        state.idle_work();
    }
}

/// The `Location` that sends a plain-HTTP request to HTTPS on the same host and port: `host` is
/// the request's `Host` header, `target` its request target. `None` when either cannot be used
/// as given (nothing the client sent is reflected unchecked): `host` must be a DNS name, an IPv4
/// address or a bracketed IPv6 address, with an optional port of 1 to 65535; `target` must be a
/// path (`/...`) of visible ASCII. HTTPS answers on the port plain HTTP came in on, so the port
/// is kept, and a `Host` without one means the default HTTP port, 80.
fn https_location(host: &str, target: &str) -> Option<String> {
    let host = host.trim();
    let (name, port) = if let Some(rest) = host.strip_prefix('[') {
        let (addr, after) = rest.split_once(']')?;
        addr.parse::<std::net::Ipv6Addr>().ok()?;
        let port = match after {
            "" => None,
            p => Some(p.strip_prefix(':')?),
        };
        (format!("[{}]", addr.to_ascii_lowercase()), port)
    } else {
        let (name, port) = match host.split_once(':') {
            Some((n, p)) => (n, Some(p)),
            None => (host, None),
        };
        let label_ok = |l: &str| {
            !l.is_empty()
                && l.len() <= 63
                && !l.starts_with('-')
                && !l.ends_with('-')
                && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        };
        let bare = name.strip_suffix('.').unwrap_or(name);
        if bare.is_empty() || name.len() > 253 || !bare.split('.').all(label_ok) {
            return None;
        }
        (name.to_ascii_lowercase(), port)
    };
    let port: u16 = match port {
        None => 80,
        Some(p) if !p.is_empty() && p.len() <= 5 && p.bytes().all(|b| b.is_ascii_digit()) => {
            p.parse().ok().filter(|&n| n != 0)?
        }
        Some(_) => return None,
    };
    let target_ok = target.starts_with('/') && target.bytes().all(|b| (0x21..=0x7e).contains(&b));
    if !target_ok {
        return None;
    }
    Some(format!("https://{name}:{port}{target}"))
}

/// Sends a plain-HTTP request to HTTPS: 308 keeps the method and the body for every request
/// (a 301 lets a client turn a POST into a GET). The answer is not cached (`no-store`, like
/// every answer of this server), so a server whose HTTPS is turned off again is reached at once.
fn write_https_redirect(stream: &mut Conn, req: &HttpRequest) {
    let host = req.headers.get("host").map_or("", String::as_str);
    let Some(location) = https_location(host, &req.target) else {
        write_error(
            stream,
            400,
            "invalid_request_error",
            "this server answers plain HTTP with a redirect to HTTPS, and needs a valid Host \
             header and a path to build it: open the https:// address instead",
        );
        return;
    };
    let body = format!("Use HTTPS: {location}\n");
    let head = format!(
        "HTTP/1.1 308 Permanent Redirect\r\n\
         Location: {location}\r\n\
         Content-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    if req.method != "HEAD" {
        let _ = stream.write_all(body.as_bytes());
    }
    let _ = stream.flush();
}

/// After answering a request that could not be read: half-closes a plain connection, then reads
/// and drops what the client still sends, for at most 2 s and 1 MiB, so closing with its unread bytes does not reset the
/// connection before the client has read the answer.
fn drain_refused(stream: &mut Conn) {
    stream.close_writes();
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut left = 1usize << 20;
    let mut buf = [0u8; 8192];
    while left > 0 {
        let Some(wait) = deadline.checked_duration_since(Instant::now()) else {
            return;
        };
        if wait.is_zero() || stream.set_read_timeout(Some(wait)).is_err() {
            return;
        }
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => return,
            Ok(n) => left = left.saturating_sub(n),
        }
    }
}

/// `loopback`: the client connected over this machine's loopback interface.
fn handle_request(state: Arc<AppState>, mut stream: Conn, loopback: bool) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let req = match read_http_request(&mut stream, state.cfg.http_head) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => {
            write_error(&mut stream, e.status, "invalid_request_error", &e.msg);
            drain_refused(&mut stream);
            return;
        }
    };
    let _ = stream.set_read_timeout(None);
    // (an event stream has no end of its own)
    let endless = req.method == "GET" && matches!(req.path.as_str(), "/gaudium/events" | "/models/sse" | "/cors-proxy");
    let _answering = (!endless).then(|| state.fault_exit.answering());

    if !crate::core::listener::request_served(
        stream.protocol(),
        state.tls.is_some(),
        state.cfg.tls_http,
        loopback,
    ) {
        write_https_redirect(&mut stream, &req);
        return;
    }

    if req.method == "OPTIONS" {
        write_response(&mut stream, 204, "No Content", "text/plain", &[]);
        return;
    }

    // Which routes need the API key: the route table (`routes.rs`) and the verified gate
    // (`verified/route_auth.bend`). Closed by default: a route the table does not list needs it.
    let key_ok = check_auth(&state.cfg, &req);
    if state.fault_exit.stopping().is_some() && !matches!(req.path.as_str(), "/health" | "/v1/health") {
        api_of(&req).error(&mut stream, 503, "server_error", fault_exit::STOPS);
        return;
    }

    if !routes::admits(&req.method, &req.path, state.cfg.api_key.is_some(), key_ok) {
        write_error(
            &mut stream,
            401,
            "authentication_error",
            "invalid or missing API key",
        );
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        // every method: the proxy answers the ones it does not forward itself
        (_, "/cors-proxy") => {
            state.proxy.handle(&req, key_ok, &mut stream);
        }
        ("GET", "/gaudium/proxy") => {
            write_json(&mut stream, 200, &state.proxy.status_json());
        }
        ("GET", "/health") | ("GET", "/v1/health") => {
            let stopping = state.fault_exit.stopping().map(|since| (since, state.waits()));
            // (a server that stops waits for no lock here)
            let closed = stopping.is_none() && state.slot.lock().unwrap_or_else(|p| p.into_inner()).teardown_failed.is_some();
            let (status, json) = health(closed, stopping);
            write_json(&mut stream, status, &json);
        }
        ("GET", "/props") => {
            let model_q = req.query.get("model").map(|s| s.as_str());
            let idx = state.find_model(model_q);
            let json = state.props_json(idx, model_q.is_none());
            write_json(&mut stream, 200, &json);
        }
        ("GET", "/v1/models") | ("GET", "/models") => match models_page_of(&state, &req) {
            Ok(page) => write_json(&mut stream, 200, &models_page_json(&state, &page)),
            Err(msg) => api_of(&req).error(&mut stream, 400, "invalid_request_error", &msg),
        },
        ("GET", p) if p.starts_with("/v1/models/") => {
            let id = &p["/v1/models/".len()..];
            match state.model_named(id) {
                Some(idx) => write_json(&mut stream, 200, &state.model_entry_json(idx)),
                None => api_of(&req).error(
                    &mut stream,
                    404,
                    "not_found_error",
                    &format!("model {id:?} is not served here"),
                ),
            }
        }
        ("GET", "/models/sse") => handle_models_sse(&state, &mut stream),
        ("POST", "/models/load") => handle_model_load(&state, &req, &mut stream, true),
        ("POST", "/models/unload") => handle_model_load(&state, &req, &mut stream, false),
        ("GET", "/gaudium/ui") => {
            // `llama` is the path of a second, legacy Web UI; this server serves none
            let body = format!(
                "{{\"root\":\"gaudium\",\"gaudium\":\"/\",\"llama\":null,\"events\":true,\"files\":{}}}",
                if state.cfg.ui_dir.is_some() { 1 } else { 0 }
            );
            write_json(&mut stream, 200, &body);
        }
        ("GET", "/gaudium/a2ui") => {
            write_json(
                &mut stream,
                200,
                &a2ui::capabilities_json(state.cfg.a2ui, true),
            );
        }
        ("GET", "/gaudium/insight/passage") => handle_insight_passage(&state, &req, &mut stream),
        ("GET", "/gaudium/engine") => {
            write_json(&mut stream, 200, &state.engine_status_json(false));
        }
        ("POST", "/gaudium/engine") => handle_engine_action(&state, &req, loopback, &mut stream),
        ("GET", "/gaudium/dfusion") => fusion::handle(&state, &req, loopback, &mut stream),
        ("POST", "/gaudium/dfusion") => fusion::handle(&state, &req, loopback, &mut stream),
        ("POST", "/gaudium/patch") => handle_patch_control(&state, &req, &mut stream),
        ("GET", "/gaudium/observatory") => {
            let param = |key: &str| req.query.get(key).map(String::as_str);
            match crate::observatory::snapshot(
                param("since"), param("limit"), param("stream"),
                param("view"), param("layer"), param("run"),
            ) {
                Ok(json) => write_json(&mut stream, 200, &json),
                Err(msg) => write_error(&mut stream, 400, "invalid_request_error", msg),
            }
        }
        ("GET", "/gaudium/waterfall") => {
            let since = req.query.get("since").and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let w = crate::synapse::waterfall::snapshot(since);
            write_json(&mut stream, 200, &readout::waterfall_json(&w, None));
        }
        ("GET", "/gaudium/live") => {
            write_json(&mut stream, 200, &state.live_snapshot_json());
        }
        ("GET", "/gaudium/events") => handle_events_sse(&state, &mut stream),
        ("GET", "/slots") => {
            write_json(&mut stream, 200, &state.slots_json());
        }
        ("GET", "/gaudium/requests") => {
            if state.cfg.debug_endpoints {
                write_json(&mut stream, 200, &state.recent.list_json());
            } else {
                write_error(
                    &mut stream,
                    404,
                    "not_found_error",
                    "debug endpoints are off: start the server with --debug-endpoints",
                );
            }
        }
        ("POST", "/v1/streams/lookup") => handle_streams_lookup(&state, &req, &mut stream),
        ("POST", "/tokenize") => handle_tokenize(&state, &req, &mut stream),
        ("POST", "/detokenize") => handle_detokenize(&state, &req, &mut stream),
        ("POST", "/gaudium/count_tokens") => handle_count_tokens(&state, &req, &mut stream),
        ("POST", "/v1/chat/completions/control") => handle_chat_control(&state, &req, &mut stream),
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat_completions(&state, &req, &mut stream);
        }
        ("POST", "/v1/embeddings") | ("POST", "/embeddings") => {
            embeddings::handle_embeddings(&state, &req, &mut stream);
        }
        ("POST", "/v1/messages") => handle_messages(&state, &req, &mut stream),
        ("POST", "/completion") => handle_completions(&state, &req, &mut stream, true),
        ("POST", "/completions") | ("POST", "/v1/completions") => {
            handle_completions(&state, &req, &mut stream, false);
        }
        ("GET", "/completion") | ("GET", "/completions") | ("GET", "/v1/completions") => {
            write_error(
                &mut stream,
                405,
                "invalid_request_error",
                &format!("{} takes POST with a JSON body holding a 'prompt'", req.path),
            );
        }
        ("POST", "/v1/files") => files::handle_upload(&state, &req, &mut stream),
        ("GET", "/v1/files") => files::handle_list(&state, &req, &mut stream),
        ("GET", p) if p.starts_with("/v1/files/") => files::handle_file(&state, &req, &mut stream),
        ("DELETE", p) if p.starts_with("/v1/files/") => {
            files::handle_file(&state, &req, &mut stream)
        }
        ("POST", "/v1/messages/count_tokens") => handle_messages_count(&state, &req, &mut stream),
        ("POST", "/v1/messages/batches") => batches::handle(&state, &req, &mut stream),
        ("GET", "/v1/messages/batches") => batches::handle(&state, &req, &mut stream),
        ("GET", p) if p.starts_with("/v1/messages/batches/") => batches::handle(&state, &req, &mut stream),
        ("POST", p) if p.starts_with("/v1/messages/batches/") => {
            batches::handle(&state, &req, &mut stream)
        }
        ("DELETE", p) if p.starts_with("/v1/messages/batches/") => {
            batches::handle(&state, &req, &mut stream)
        }
        ("POST", "/v1/batches") => batches::handle(&state, &req, &mut stream),
        ("GET", "/v1/batches") => batches::handle(&state, &req, &mut stream),
        ("GET", p) if p.starts_with("/v1/batches/") => batches::handle(&state, &req, &mut stream),
        ("POST", p) if p.starts_with("/v1/batches/") => batches::handle(&state, &req, &mut stream),
        ("POST", "/v1/responses") => handle_responses(&state, &req, &mut stream),
        ("POST", "/v1/responses/input_tokens") => handle_responses_count(&state, &req, &mut stream),
        ("GET", p) if p.starts_with("/v1/responses/") => {
            handle_stored_response(&state, "GET", &p["/v1/responses/".len()..], &req, &mut stream);
        }
        ("DELETE", p) if p.starts_with("/v1/responses/") => {
            handle_stored_response(&state, "DELETE", &p["/v1/responses/".len()..], &req, &mut stream);
        }
        ("POST", p) if p.starts_with("/v1/responses/") => {
            handle_stored_response(&state, "POST", &p["/v1/responses/".len()..], &req, &mut stream);
        }
        ("POST", "/apply-template") => handle_apply_template(&state, &req, &mut stream),
        ("GET", _) => handle_static_ui(&state, &req.path, &mut stream, true),
        ("HEAD", _) => handle_static_ui(&state, &req.path, &mut stream, false),
        _ => write_error(
            &mut stream,
            404,
            "not_found_error",
            &format!("unknown endpoint {} {}", req.method, req.path),
        ),
    }
}

/// The live stream's keep-alive after 10 s of silence (section 9 of `docs/server.md`).
const EVENTS_PING: &[u8] = b"event: ping\ndata: {}\n\n";

fn handle_events_sse(state: &AppState, stream: &mut Conn) {
    if write_sse_headers(stream).is_err() {
        return;
    }
    let mut seq = state.hub.last_seq();
    let init = [state.hello_json(), state.engine_status_json(true)];
    for msg in &init {
        if write_sse_chunk(stream, format!("data: {msg}\n\n").as_bytes()).is_err() {
            return;
        }
    }
    let last_live = state.slot.lock().unwrap().last_live_json.clone();
    if let Some(live) = last_live {
        if write_sse_chunk(stream, format!("data: {live}\n\n").as_bytes()).is_err() {
            return;
        }
    }
    let mut quiet_since = Instant::now();
    loop {
        // while a source fills the launch waterfall, its new frames go out within a second
        state.publish_waterfall();
        let wait = if crate::synapse::waterfall::active() { Duration::from_secs(1) } else { Duration::from_secs(10) };
        let (evs, closed) = state.hub.since(seq, wait);
        if closed {
            break;
        }
        if evs.is_empty() {
            if quiet_since.elapsed() >= Duration::from_secs(10) {
                // a named event: `onmessage` readers never see it, but a client can listen for it
                // and reopen a stream that has gone quiet without an error (a dead connection)
                if write_sse_chunk(stream, EVENTS_PING).is_err() {
                    break;
                }
                quiet_since = Instant::now();
            }
            continue;
        }
        quiet_since = Instant::now();
        for (s, payload) in evs {
            seq = s;
            if write_sse_chunk(stream, format!("data: {payload}\n\n").as_bytes()).is_err() {
                return;
            }
        }
    }
    write_sse_end(stream);
}

/// `created` of every model entry: the engine has no creation date of its own for a model.
const MODEL_CREATED: u64 = 0;
/// [`MODEL_CREATED`] in RFC 3339 (`created_at` of the Messages shape).
const MODEL_CREATED_AT: &str = "1970-01-01T00:00:00Z";

/// The API shape of a request's errors outside the chat endpoints: the Messages shape when the
/// request carries an `anthropic-version` header, the OpenAI shape otherwise.
fn api_of(req: &HttpRequest) -> Api {
    if req.headers.contains_key("anthropic-version") {
        Api::Messages {
            show_thinking: true,
        }
    } else {
        Api::Chat
    }
}

/// One page of the model list, as the query of `GET /v1/models` asks for it (positions in
/// `AppState::models`; `verified/model_list.bend` decides which positions are on the page).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ModelsPage {
    /// The position after the `after_id` model (0: no `after_id`).
    lo: u64,
    /// The position of the `before_id` model (the list length: no `before_id`).
    hi: u64,
    /// The most entries the page holds (`limit`; no `limit`: the whole list).
    limit: u64,
    /// The page ends at the `before_id` cursor (a `before_id` without an `after_id`).
    back: bool,
}

impl ModelsPage {
    /// The whole list.
    fn all(n: usize) -> Self {
        Self {
            lo: 0,
            hi: n as u64,
            limit: u64::MAX,
            back: false,
        }
    }
}

/// The page the query of a `GET /v1/models` request asks for: `limit` (at least 1; none: the
/// whole list), `after_id` and `before_id` (ids of served models). `Err`: the reason the query
/// is refused.
fn models_page_of(state: &AppState, req: &HttpRequest) -> Result<ModelsPage, String> {
    let mut page = ModelsPage::all(state.models.len());
    if let Some(v) = req.query.get("limit") {
        page.limit = match v.trim().parse::<u64>() {
            Ok(n) if n >= 1 => n,
            _ => return Err(format!("limit must be a whole number of at least 1, not {v:?}")),
        };
    }
    let cursor = |key: &str| -> Result<Option<u64>, String> {
        match req.query.get(key) {
            None => Ok(None),
            Some(id) => match state.model_named(id) {
                Some(i) => Ok(Some(i as u64)),
                None => Err(format!("{key} {id:?} is not the id of a served model")),
            },
        }
    };
    let after = cursor("after_id")?;
    let before = cursor("before_id")?;
    if let Some(a) = after {
        page.lo = a + 1;
    }
    if let Some(b) = before {
        page.hi = b;
    }
    page.back = before.is_some() && after.is_none();
    Ok(page)
}

/// A page of the served models as `GET /v1/models` lists them: the OpenAI list (`object`,
/// `data`) and the Messages list (`data`, `has_more`, `first_id`, `last_id`) in one object.
fn models_page_json(state: &AppState, page: &ModelsPage) -> String {
    let n = state.models.len() as u64;
    let on_page: Vec<usize> = (0..state.models.len())
        .filter(|&i| {
            crate::verified::ml_on_page(i as u64, n, page.lo, page.hi, page.limit, page.back)
        })
        .collect();
    let more = crate::verified::ml_more(n, page.lo, page.hi, page.limit);
    let id_of = |i: Option<&usize>| i.map_or("null".to_string(), |&i| jq(&state.models[i].id));
    let entries: Vec<String> = on_page.iter().map(|&i| state.model_entry_json(i)).collect();
    format!(
        "{{\"object\":\"list\",\"data\":[{}],\"has_more\":{more},\"first_id\":{},\"last_id\":{}}}",
        entries.join(","),
        id_of(on_page.first()),
        id_of(on_page.last()),
    )
}

/// The served models as `GET /v1/models` lists them without a query (the whole list).
fn models_list_json(state: &AppState) -> String {
    models_page_json(state, &ModelsPage::all(state.models.len()))
}

/// `GET /models/sse`: the model list of `GET /v1/models` as server-sent events, for a model
/// picker. The first event is the list as it stands; a new one follows whenever a model's state
/// changes (loading, loaded, unloaded, failed; a switch of the resident model). A comment line
/// goes out whenever 10 s pass without a write, so the connection stays open and a client that
/// went away is noticed, however busy the server is. The stream ends when the server stops or the
/// client goes away.
fn handle_models_sse(state: &AppState, stream: &mut Conn) {
    models_sse(state, stream, SSE_HEARTBEAT);
}

/// How long an event stream goes without a write before a comment line keeps it open.
const SSE_HEARTBEAT: Duration = Duration::from_secs(10);

/// How often a streamed reply that waits in the card queue gets a new estimate.
const CARD_WAIT_NOTICE: Duration = Duration::from_secs(5);

/// [`SSE_HEARTBEAT`] in milliseconds, the start value of `AppState::stream_heartbeat_ms`.
const SSE_HEARTBEAT_MS: u64 = SSE_HEARTBEAT.as_secs() * 1000;

/// `handle_models_sse` with the heartbeat interval as a parameter, so a test can run it short.
fn models_sse(state: &AppState, stream: &mut Conn, heartbeat: Duration) {
    if write_sse_headers(stream).is_err() {
        return;
    }
    // Every state change publishes `hello` and `engine` events on the hub
    // (`publish_engine_event`): any event is a cue to read the list again, and a list equal to
    // the one last sent is not sent twice.
    let mut seq = state.hub.last_seq();
    let mut sent = models_list_json(state);
    if write_sse_chunk(stream, format!("data: {sent}\n\n").as_bytes()).is_err() {
        return;
    }
    // Most hub events change no model's state (a reply's live telemetry comes every 400 ms), and
    // they wake this loop without a write. So the heartbeat counts from the last write, not from
    // the last wake, or a stream that a long reply keeps waking would never get one.
    let mut last_write = Instant::now();
    loop {
        let wait = heartbeat.saturating_sub(last_write.elapsed());
        let (evs, closed) = state.hub.since(seq, wait);
        if let Some(&(last, _)) = evs.last() {
            seq = last;
            let now = models_list_json(state);
            if now != sent {
                if write_sse_chunk(stream, format!("data: {now}\n\n").as_bytes()).is_err() {
                    return;
                }
                sent = now;
                last_write = Instant::now();
            }
        }
        // a change published just before the server stopped is still sent (above)
        if closed {
            break;
        }
        if last_write.elapsed() >= heartbeat {
            if write_sse_chunk(stream, b":\n\n").is_err() {
                return;
            }
            last_write = Instant::now();
        }
    }
    write_sse_end(stream);
}

/// `POST /v1/streams/lookup`: the streamed chat replies still being written, newest first, in the
/// shape of the `/gaudium/requests` items (`requests.rs`). A body `{"ids": [...]}` keeps only the
/// replies with those ids; an empty body, or one without `ids`, lists them all.
///
/// This tells a client that reloaded (a Web UI page) which of its replies are still running. It
/// can not take over the stream: the reply goes only to the connection that asked for it. A
/// running reply is stopped with `POST /v1/chat/completions/control` and its id.
fn handle_streams_lookup(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body = String::from_utf8_lossy(&req.body);
    let ids: Option<Vec<String>> = if body.trim().is_empty() {
        None
    } else {
        let Ok(val) = json::parse_json(&body) else {
            write_error(stream, 400, "invalid_request_error", "invalid JSON body");
            return;
        };
        match val.get("ids") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Array(arr)) => {
                let mut ids = Vec::with_capacity(arr.len());
                for v in arr {
                    let Some(id) = v.as_str() else {
                        write_error(
                            stream,
                            400,
                            "invalid_request_error",
                            "ids must be an array of reply id strings",
                        );
                        return;
                    };
                    ids.push(id.to_string());
                }
                Some(ids)
            }
            Some(_) => {
                write_error(
                    stream,
                    400,
                    "invalid_request_error",
                    "ids must be an array of reply id strings",
                );
                return;
            }
        }
    };
    write_json(
        stream,
        200,
        &state.recent.running_streams_json(ids.as_deref()),
    );
}

/// A `weights` request selects one startup-registered weight patch on an idle model.
/// Otherwise `POST /gaudium/patch` changes the live steering
/// control of a model's patch (`--steer`) without a reload, and answers with the patch as
/// `/props` shows it. The change reaches a running reply before its next decode step.
fn handle_patch_control(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    let idx = match val.get("model").map(|v| v.as_str().filter(|s| !s.is_empty())) {
        // a model that is named must be one this server has: a control is never set on another
        Some(Some(name)) => match state.model_named(name) {
            Some(i) => i,
            None => {
                write_error(stream, 404, "invalid_request_error", &format!("no model '{name}'"));
                return;
            }
        },
        Some(None) => {
            write_error(stream, 400, "invalid_request_error", "'model' must be the name of a served model");
            return;
        }
        None => state.find_model(None),
    };
    let m = &state.models[idx];
    if val.get("weights").is_some() {
        return weight_control::handle(state, idx, &val, stream);
    }
    match insight::steer_set(
        &val,
        state.insight_off(idx).as_deref(),
        &m.id,
        m.spec.family,
        state.is_direct(idx),
    ) {
        Ok(steer) => write_json(stream, 200, &format!("{{\"model\":{},\"steer\":{steer}}}", json::quote_json(&m.id))),
        Err(e) => write_error(stream, 400, "invalid_request_error", &e),
    }
}

fn handle_engine_action(state: &Arc<AppState>, req: &HttpRequest, loopback: bool, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    let action = val
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let model = val.get("model").and_then(|v| v.as_str());
    if matches!(action.as_str(), "register" | "heads" | "select_head" | "set_context" | "set_formats" | "context_limits" | "load_options" | "management") {
        return registry::handle(state, req, loopback, stream, &action, &val);
    }
    // The model screen's catalog follows the rule of `load` and the other engine actions (the
    // route's key when one is set), not the stricter one of the registry's editing actions: the
    // screen reads it to switch models and features from any browser that may switch them, and
    // it changes nothing (#459).
    if action == "setup" {
        write_json(stream, 200, &setup::catalog(state));
        return;
    }
    // a name this server does not have never loads another model in its place
    if let Some(name) = model.filter(|m| !m.is_empty() && state.model_named(m).is_none()) {
        write_error(stream, 400, "invalid_request_error", &format!("no model '{name}'"));
        return;
    }
    let idx = state.find_model(model);
    if let Some(why) = state.refusal(idx).filter(|_| matches!(action.as_str(), "start" | "unpark" | "load")) {
        write_error(stream, 409, "invalid_request_error", why);
        return;
    }
    let selection = if let Some(value) = val.get("disabled_taps") {
        let Some(bits) = value.as_u64().filter(|&b| b <= 7 && action == "load"
            && model.and_then(|id| state.model_named(id)) == Some(idx)
            && b as u8 & !setup::available(state, idx) == 0) else {
            write_error(stream, 400, "invalid_request_error", "Invalid model or NIC selection");
            return;
        };
        Some(bits as u8)
    } else { None };

    let result: Result<String, String> = match action.as_str() {
        "start" | "unpark" | "load" => {
            {
                let mut s = state.slot.lock().unwrap();
                if let Some(bits) = selection {
                    if s.active_requests != 0 || s.switching_for.is_some()
                        || matches!(s.lifecycle, Lifecycle::Loading(_) | Lifecycle::Stopping) {
                        drop(s);
                        write_error(stream, 409, "invalid_request_error", "Engine busy. Wait for the current request or switch to finish.");
                        return;
                    }
                    s.disabled_taps.insert(idx, bits);
                }
                if s.active_requests == 0 {
                    // a loaded model stays the resident one until the switch releases it: the
                    // hello names the model the card holds, the engine event the switch's target
                    if s.engine.is_none() {
                        s.resident_idx = Some(idx);
                    } else if s.resident_idx != Some(idx) {
                        s.switching_for = Some(idx);
                    }
                    s.admin_parked = false;
                }
                let client = load_origin::client_tag(val.get("client").and_then(|v| v.as_str()));
                let by = if client.is_some() { load_origin::By::Screen } else { load_origin::By::Program };
                s.loads.ask(idx, by, client);
            }
            state.publish_engine_event();
            let st_clone = Arc::clone(state);
            thread::spawn(move || {
                let loaded = st_clone.switch_to(idx);
                st_clone.slot.lock().unwrap().loads.answered(idx, &loaded);
                st_clone.publish_engine_event();
            });
            Ok(format!("loading {}", state.models[idx].id))
        }
        "park" | "stop" => state
            .park(true, "parked by admin")
            .map(|()| "parked".to_string()),
        "release" => state
            .park(false, "released by admin")
            .map(|()| "released".to_string()),
        "hold" => {
            state.slot.lock().unwrap().hold = true;
            state.publish_engine_event();
            Ok("hold enabled".to_string())
        }
        "unhold" => {
            state.slot.lock().unwrap().hold = false;
            state.publish_engine_event();
            Ok("hold disabled".to_string())
        }
        _ => Err(format!(
            "unknown action '{action}' (expected start, unpark, load, park, release, hold, unhold)"
        )),
    };

    match result {
        Ok(msg) => write_json(
            stream,
            200,
            &format!(
                "{{\"success\":true,\"ok\":true,\"message\":{},\"status\":{}}}",
                jq(&msg),
                state.engine_status_json(false)
            ),
        ),
        Err(msg) => write_error(stream, 409, "invalid_request_error", &msg),
    }
}

fn handle_model_load(state: &AppState, req: &HttpRequest, stream: &mut Conn, load: bool) {
    let body_str = String::from_utf8_lossy(&req.body);
    let val = json::parse_json(&body_str).unwrap_or(JsonValue::Null);
    let model = val.get("model").and_then(|v| v.as_str());
    let idx = state.find_model(model);
    if load {
        match state.switch_to(idx) {
            Ok(()) => write_json(stream, 200, "{\"success\":true}"),
            Err(e) => write_error(stream, 503, "server_error", &e),
        }
    } else {
        match state.park(false, "unloaded via /models/unload") {
            Ok(()) => write_json(stream, 200, "{\"success\":true}"),
            Err(e) => write_error(stream, 409, "invalid_request_error", &e),
        }
    }
}

fn handle_tokenize(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    let Some(content) = val.get("content").and_then(|v| v.as_str()) else {
        write_error(
            stream,
            400,
            "invalid_request_error",
            "'content' must be a string",
        );
        return;
    };
    let idx = state.find_model(val.get("model").and_then(|v| v.as_str()));
    let parse_special = val
        .get("parse_special")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let ids = state.models[idx].tokenizer.encode(content, parse_special);
    let list = ids
        .iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",");
    write_json(stream, 200, &format!("{{\"tokens\":[{list}]}}"));
}

/// `GET /gaudium/insight/passage?from=<position>&to=<position>[&job=<n>]`: the text of a run of
/// positions of the context of request `job` (the `job` of the caller's `gaudium_insight`
/// member; without one, the newest request that asked for the NIC-core readouts). Each request
/// keeps its own context (`insight::Contexts`), so two requests served at once each answer for
/// themselves; a context no longer kept answers 409, never another request's text.
fn handle_insight_passage(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    if !insight::offered() {
        write_error(stream, 404, "not_found_error", "no feature on the NIC cores is on");
        return;
    }
    let num = |k: &str| req.query.get(k).and_then(|v| v.parse::<u64>().ok());
    let (Some(from), Some(to)) = (num("from"), num("to")) else {
        write_error(stream, 400, "invalid_request_error", "'from' and 'to' must be positions");
        return;
    };
    let job = req.query.get("job").map(|j| j.parse::<u64>().ok());
    let ctx = match job {
        Some(None) => {
            write_error(stream, 400, "invalid_request_error", "'job' must be a number");
            return;
        }
        Some(Some(j)) => state.insight_ctx.lock().unwrap().get(Some(j)).cloned(),
        None => state.insight_ctx.lock().unwrap().get(None).cloned(),
    };
    let Some(ctx) = ctx else {
        write_error(
            stream,
            409,
            "invalid_request_error",
            "this context is no longer held: newer requests have asked for readouts since",
        );
        return;
    };
    let Some((a, b)) = insight::passage_range(&ctx, from, to, 4096) else {
        write_error(stream, 404, "not_found_error", "no such positions in the last context");
        return;
    };
    let text = state.models[ctx.model].tokenizer.decode(&ctx.ids[a..b], false);
    write_json(
        stream,
        200,
        &format!("{{\"job\":{},\"from\":{a},\"to\":{b},\"positions\":{},\"text\":{}}}", ctx.job, ctx.ids.len(), jq(&text)),
    );
}

fn handle_detokenize(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    let Some(arr) = val.get("tokens").and_then(|v| v.as_array()) else {
        write_error(
            stream,
            400,
            "invalid_request_error",
            "'tokens' must be an array",
        );
        return;
    };
    let Some(raw) = arr.iter().map(JsonValue::as_u64).collect::<Option<Vec<u64>>>() else {
        write_error(
            stream,
            400,
            "invalid_request_error",
            "'tokens' must hold non-negative integer token ids",
        );
        return;
    };
    let idx = state.find_model(val.get("model").and_then(|v| v.as_str()));
    let m = &state.models[idx];
    // every id a row of the embedding and a token the tokenizer names (`prompt_token_ok`)
    let ids = match completion::vocab_ids(&raw, m.spec.vocab, m.tokenizer.vocab_size() as u64, "token") {
        Ok(ids) => ids,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    let text = m.tokenizer.decode(&ids, false);
    write_json(stream, 200, &format!("{{\"content\":{}}}", jq(&text)));
}

fn handle_count_tokens(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    if let Err(e) = expand_documents(state, req, &mut val, DocShape::Chat) {
        write_error(stream, 400, "invalid_request_error", &e);
        return;
    }
    let idx = state.find_model(val.get("model").and_then(|v| v.as_str()));
    let m = &state.models[idx];
    let prompt = match prepare_prompt(state.cfg.a2ui, m, &val) {
        Ok(p) => p,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    // image and video sizes come from the files' headers: no pixels are decoded for a count
    let pass = DecodePass::Routed(&state.media, NEVER_GONE);
    let (ids, media, clips) = match tokenize_prompt_with_media(m, &prompt, false, Some(pass)) {
        Ok(x) => x,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    let n_prompt = ids.len() as u64;
    let req_max = val.get("max_tokens").and_then(|v| v.as_u64());
    let (fits, max_tokens) = match SequenceBudget::admit(n_prompt, req_max, m.max_ctx) {
        Ok(b) => (true, b.max_new()),
        Err(_) => (false, 0),
    };
    let c = media.map(|md| md.counts()).unwrap_or_default();
    // `return_tokens`: the prompt's token ids too (the ids a chat request with this body runs)
    let tokens = if val.get("return_tokens").and_then(|v| v.as_bool()) == Some(true) {
        format!(",\"tokens\":{}", ids_json(&ids))
    } else {
        String::new()
    };
    write_json(
        stream,
        200,
        &format!(
            "{{\"n_prompt_tokens\":{n_prompt},\"n_ctx\":{},\"max_tokens\":{max_tokens},\"fits\":{fits},\
             \"images\":{},\"videos\":{},\"image_tokens\":{},\"audio_clips\":{},\"audio_tokens\":{}{tokens}}}",
            m.max_ctx,
            c.images,
            c.videos,
            c.tokens,
            clips.heard().count(),
            clips.heard().map(|c| c.tokens).sum::<usize>()
        ),
    );
}

/// How far a request for the loaded model may jump the queue: no request is passed over once it has waited
/// `max_wait` or been passed over `max_skips` times. Read from the card-queue settings file
/// (`queue.conf`, keys `group_max_wait_min` and `group_max_skips`), the same file the card lock reads.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TurnLimits {
    max_wait: Duration,
    max_skips: u32,
}

impl Default for TurnLimits {
    fn default() -> Self {
        Self {
            max_wait: Duration::from_secs(45 * 60),
            max_skips: 3,
        }
    }
}

impl TurnLimits {
    /// `key=value` lines, `#` starts a comment; a missing file, key or unparsable value keeps the default.
    fn parse(text: &str) -> Self {
        let mut l = Self::default();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("");
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let Ok(v) = v.trim().parse::<u64>() else {
                continue;
            };
            match k.trim() {
                "group_max_wait_min" => l.max_wait = Duration::from_secs(v.saturating_mul(60)),
                "group_max_skips" => l.max_skips = u32::try_from(v).unwrap_or(u32::MAX),
                _ => {}
            }
        }
        l
    }

    fn read(path: Option<&Path>) -> Self {
        path.and_then(|p| fs::read_to_string(p).ok())
            .map(|t| Self::parse(&t))
            .unwrap_or_default()
    }
}

/// The chat server's card queue. Requests get the card in arrival order, except that a request for the
/// model already loaded goes ahead of older requests for another model, so the card is not unloaded and
/// reloaded between them. The model index is the whole configuration: every load option is fixed per model
/// at startup, and per-request settings (sampling, method) never reload the card. No request is passed over
/// beyond the `TurnLimits` of the settings file (the verified `turn_rank`: a due waiter goes first).
struct TurnQueue {
    mu: Mutex<TurnState>,
    cv: Condvar,
    /// The clock the verified turn rules compare arrivals on (ns since this instant).
    epoch: Instant,
}

impl Default for TurnQueue {
    fn default() -> Self {
        Self {
            mu: Mutex::default(),
            cv: Condvar::new(),
            epoch: Instant::now(),
        }
    }
}

#[derive(Default)]
struct TurnState {
    busy: bool,
    /// The card is to go back between two requests (`--card-fair-max-wait`): no turn starts and
    /// no lane session admits more.
    gate: bool,
    next_id: u64,
    waiting: Vec<TurnWaiter>,
}

struct TurnWaiter {
    id: u64,
    model: usize,
    since: Instant,
    skips: u32,
}

/// Snapshot of the currently resident model and its active anti-thrash switch-hold deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResidentState {
    ready: Option<usize>,
    hold_until: Option<Instant>,
}

impl ResidentState {
    fn unheld(ready: Option<usize>) -> Self {
        Self {
            ready,
            hold_until: None,
        }
    }

    // TODO(rusty-bends-overhaul): prove hold_remaining is Some(>0) iff ready.is_some() and now < hold_until.
    fn hold_remaining(&self, now: Instant) -> Option<Duration> {
        let _ = self.ready?;
        let until = self.hold_until?;
        until.checked_duration_since(now).filter(|d| !d.is_zero())
    }

    fn is_held_for(&self, model: usize, now: Instant) -> bool {
        self.ready == Some(model) && self.hold_remaining(now).is_some()
    }
}

/// May no request pass `w` over any more (the verified `turn_due`)?
fn waiter_due(w: &TurnWaiter, now: Instant, lim: TurnLimits) -> bool {
    let ms = |d: Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
    crate::core::lanes::waiter_due(
        ms(now.duration_since(w.since)),
        ms(lim.max_wait),
        u64::from(w.skips),
        u64::from(lim.max_skips),
    )
}

/// The waiter that gets the card next, honoring any active anti-thrash switch hold.
// TODO(rusty-bends-overhaul): prove that while hold_remaining(now).is_some() for ready == Some(r),
// only waiters with w.model == r can be selected (in arrival order), never a different model,
// and once now >= hold_until, standard verified turn_rank resumes without starving non-resident waiters.
fn next_turn_with_hold(
    waiting: &[TurnWaiter],
    resident: ResidentState,
    now: Instant,
    lim: TurnLimits,
) -> Option<usize> {
    if let Some(r) = resident.ready {
        if resident.hold_remaining(now).is_some() {
            return waiting.iter().position(|w| w.model == r);
        }
    }
    crate::core::lanes::next_turn_of(
        waiting
            .iter()
            .map(|w| (waiter_due(w, now, lim), resident.ready == Some(w.model))),
    )
}

/// The waiter that gets the card next: its position in `waiting` (arrival order).
#[cfg(test)]
fn next_turn(
    waiting: &[TurnWaiter],
    ready: Option<usize>,
    now: Instant,
    lim: TurnLimits,
) -> Option<usize> {
    next_turn_with_hold(waiting, ResidentState::unheld(ready), now, lim)
}

/// Holding the card: dropping it hands the card to the next waiter.
struct Turn<'a>(&'a TurnQueue);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.mu.lock().unwrap().busy = false;
        self.0.cv.notify_all();
    }
}

impl TurnQueue {
    /// Waits for this request's turn on the card. `ready` reads the model loaded now (it takes the slot
    /// lock; this queue's lock is always taken first).
    #[cfg(test)]
    fn acquire(
        &self,
        model: usize,
        ready: impl Fn() -> Option<usize>,
        limits: impl Fn() -> TurnLimits,
    ) -> Turn<'_> {
        self.acquire_from(model, Instant::now(), ready, limits)
    }

    /// [`Self::acquire`] for a request that may be cancelled while it waits: `gone` turns true
    /// when it is (polled at least once a second, and on [`Self::wake`]). `None`: it left the
    /// queue without the card.
    fn acquire_unless(
        &self,
        model: usize,
        resident: impl Fn() -> ResidentState,
        limits: impl Fn() -> TurnLimits,
        gone: impl Fn() -> bool,
    ) -> Option<Turn<'_>> {
        self.wait_turn(model, Instant::now(), resident, limits, gone)
    }

    /// [`Self::acquire`] for a waiter that has waited since `since` (a lane/embed session queues at
    /// its oldest request's arrival), leaving the queue cleanly if `gone` returns true.
    fn acquire_from_unless(
        &self,
        model: usize,
        since: Instant,
        resident: impl Fn() -> ResidentState,
        limits: impl Fn() -> TurnLimits,
        gone: impl Fn() -> bool,
    ) -> Option<Turn<'_>> {
        self.wait_turn(model, since, resident, limits, gone)
    }

    /// [`Self::acquire`] for a waiter that has waited since `since` (a lane session queues at its
    /// oldest request's arrival): it takes its place in arrival order.
    #[cfg(test)]
    fn acquire_from(
        &self,
        model: usize,
        since: Instant,
        ready: impl Fn() -> Option<usize>,
        limits: impl Fn() -> TurnLimits,
    ) -> Turn<'_> {
        self.wait_turn(
            model,
            since,
            || ResidentState::unheld(ready()),
            limits,
            || false,
        )
        .expect("a waiter that never gives up gets its turn")
    }

    /// Closes (`true`) or opens the gate that stops every turn from starting while the card is to
    /// go back between two requests.
    // TODO(rusty-bends-overhaul): while the gate is closed no waiter is granted a turn and blocks()
    // is true; opening it grants the next turn by the unchanged turn rules.
    fn set_gate(&self, closed: bool) {
        let mut st = self.mu.lock().unwrap();
        if std::mem::replace(&mut st.gate, closed) && !closed {
            drop(st);
            self.cv.notify_all();
        }
    }

    /// Wakes every waiter, so one whose request was cancelled leaves the queue now.
    fn wake(&self) {
        self.cv.notify_all();
    }

    fn wait_turn(
        &self,
        model: usize,
        since: Instant,
        resident: impl Fn() -> ResidentState,
        limits: impl Fn() -> TurnLimits,
        gone: impl Fn() -> bool,
    ) -> Option<Turn<'_>> {
        let mut st = self.mu.lock().unwrap();
        let id = st.next_id;
        st.next_id += 1;
        let at = st.waiting.partition_point(|w| w.since <= since);
        st.waiting.insert(
            at,
            TurnWaiter {
                id,
                model,
                since,
                skips: 0,
            },
        );
        loop {
            if gone() {
                // it leaves its place; the waiters behind it may now be next
                st.waiting.retain(|w| w.id != id);
                drop(st);
                self.cv.notify_all();
                return None;
            }
            let now = Instant::now();
            let res = resident();
            if !st.busy && !st.gate {
                if let Some(pos) = next_turn_with_hold(&st.waiting, res, now, limits()) {
                    if st.waiting[pos].id == id {
                        // the waiters it takes the card before, that arrived first, were passed
                        // over once more (the verified rule a lane session's admissions use)
                        let at = self.clock(st.waiting[pos].since);
                        for (i, w) in st.waiting.iter_mut().enumerate() {
                            if i != pos {
                                let passed =
                                    crate::core::lanes::passes_over(self.clock(w.since), at);
                                w.skips = crate::core::lanes::skips_after(w.skips, passed);
                            }
                        }
                        st.waiting.remove(pos);
                        st.busy = true;
                        return Some(Turn(self));
                    }
                }
            }
            // Wake on the earlier of 1s (cancellation/limit polling) or active hold expiry.
            let wait = match res.hold_remaining(now) {
                Some(rem) if rem < Duration::from_secs(1) => rem,
                _ => Duration::from_secs(1),
            };
            st = self.cv.wait_timeout(st, wait).unwrap().0;
        }
    }

    /// An arrival on the clock the verified turn rules compare (ns since the queue began).
    fn clock(&self, t: Instant) -> u64 {
        u64::try_from(t.saturating_duration_since(self.epoch).as_nanos()).unwrap_or(u64::MAX)
    }

    /// [lanes] Would admitting a request for `model` that arrived at `since` pass over a waiter
    /// whose turn is due? Never blocks while `model` is actively held by its switch hold.
    fn blocks_for(&self, model: usize, since: Instant, resident: ResidentState, lim: TurnLimits) -> bool {
        if resident.is_held_for(model, Instant::now()) {
            return false;
        }
        self.blocks(since, lim)
    }

    /// [lanes] Would admitting a request that arrived at `since` pass over a waiter whose turn
    /// is due? (A lane session admits nothing more then.) Every waiter counts, not only the
    /// first: a lane session that queued again stands among them in arrival order.
    fn blocks(&self, since: Instant, lim: TurnLimits) -> bool {
        let st = self.mu.lock().unwrap();
        if st.gate {
            return true;
        }
        let now = Instant::now();
        st.waiting.iter().any(|w| {
            crate::core::lanes::admission_blocked(
                waiter_due(w, now, lim),
                self.clock(w.since),
                self.clock(since),
            )
        })
    }

    /// [lanes] A lane session admitted a request that arrived at `since`: every waiter it passes
    /// over (one that arrived first) was passed over once more, as when a request of the loaded
    /// model takes the card before them.
    fn passed_over(&self, since: Instant) {
        let at = self.clock(since);
        let mut st = self.mu.lock().unwrap();
        for w in st.waiting.iter_mut() {
            let passed = crate::core::lanes::passes_over(self.clock(w.since), at);
            w.skips = crate::core::lanes::skips_after(w.skips, passed);
        }
    }
}

/// One chat request's place in the card queue: counted in `EngineSlot::waiting` from its arrival
/// until it holds the card, and removed on any early exit (load error, client gone).
struct WaitTicket<'a> {
    state: &'a AppState,
    _foreground: Option<crate::dfusion::Foreground<'a>>,
    idx: usize,
    counted: bool,
    /// A batch request's ticket (`batches::note_waiting`).
    batch: bool,
}

impl<'a> WaitTicket<'a> {
    fn enter(state: &'a AppState, idx: usize) -> Self {
        let foreground = {
            let mut s = state.slot.lock().unwrap();
            if let Some(w) = s.waiting.get_mut(idx) {
                *w += 1;
            }
            let batch = batches::note_waiting(state);
            // a running turn prefill gives way (set under the slot lock: `turn_prefill::run`)
            state.turn.cancel.store(true, Ordering::SeqCst);
            (state.dfusion.as_ref().map(|(_, f)| f.foreground()), batch)
        };
        let (foreground, batch) = foreground;
        state.publish_engine_event();
        Self {
            state,
            _foreground: foreground,
            idx,
            counted: true,
            batch,
        }
    }

    /// Leaves the queue under the caller's slot lock, so `running` and `waiting` move together.
    fn leave(&mut self, s: &mut EngineSlot) {
        if std::mem::take(&mut self.counted) {
            if let Some(w) = s.waiting.get_mut(self.idx) {
                *w = w.saturating_sub(1);
            }
            if self.batch {
                batches::left_waiting(self.state);
            }
        }
    }
}

impl Drop for WaitTicket<'_> {
    fn drop(&mut self) {
        if self.counted {
            match self.state.slot.lock() {
                Ok(mut s) => self.leave(&mut s),
                // (a second panic in a request that ends by one would end the server beside its worker)
                Err(p) => return self.leave(&mut p.into_inner()),
            }
            self.state.publish_engine_event();
        }
    }
}

/// The lane session of model `idx` (`--parallel`): takes the card's turn, loads the model and
/// hands the model's waiting requests to the engine's lanes until no lane is busy and nothing
/// waits. Started by the request that found no session running (`lanes::LaneHub::submit`). When
/// the oldest waiter for the card becomes due, the session lets its lanes drain, hands the turn
/// back and waits for its next one.
fn drive_lanes(state: Arc<AppState>, idx: usize) {
    let limits = || TurnLimits::read(state.cfg.queue_config.as_deref());
    loop {
        // queued at the arrival of the oldest request it serves, so a session that handed the
        // card back keeps its requests' place in line
        let since = state.lanes.oldest(idx).unwrap_or_else(Instant::now);
        let Some(turn) = state.turns.acquire_from_unless(
            idx,
            since,
            || state.resident_state(),
            limits,
            || !state.lanes.drop_cancelled(idx),
        ) else {
            if state.lanes.end_if_empty(idx) {
                return;
            }
            continue;
        };
        // a member of the card queue stops waiting once no lane request waits any more
        let gave_up = std::cell::Cell::new(false);
        let cancelled = || {
            gave_up.set(!state.lanes.drop_cancelled(idx));
            gave_up.get()
        };
        if let Err(e) = state.ensure_loaded_with(idx, false, &cancelled, &cancelled) {
            drop(turn);
            if gave_up.get() {
                // every request was cancelled: the session ends, unless one has just arrived
                if state.lanes.end_if_empty(idx) {
                    return;
                }
                continue;
            }
            state.lanes.fail_waiting(idx, &e);
            return;
        }
        let op = state.card_op.lock().unwrap();
        let engine = {
            let mut s = state.slot.lock().unwrap();
            match s.engine.take() {
                Some(e) if s.resident_idx == Some(idx) => {
                    // the session counts as an active request while it runs (no idle release)
                    s.active_requests = crate::core::lanes::session_active(0);
                    s.last_activity = Instant::now();
                    Some(e)
                }
                other => {
                    s.engine = other;
                    None
                }
            }
        };
        let Some(mut engine) = engine else {
            drop(op);
            drop(turn);
            state
                .lanes
                .fail_waiting(idx, "model unloaded concurrently; retry request");
            return;
        };
        state.publish_engine_event();
        let mut feed = state.lanes.feed(idx, engine.vision_shares_decode_rope());
        feed.media_beside = engine.lanes_keep_media();
        let st = &state;
        let mut last_busy = crate::core::lanes::session_active(0);
        feed.on_lanes = Some(Box::new(move |busy| {
            let busy = crate::core::lanes::session_active(busy);
            if busy != last_busy {
                last_busy = busy;
                {
                    let mut s = st.slot.lock().unwrap();
                    s.active_requests = busy;
                    s.last_activity = Instant::now();
                }
                st.publish_engine_event();
            }
        }));
        // the queue settings are read once per turn, like the turn queue's own
        let lim = limits();
        feed.blocks = Some(Box::new(move |since| {
            st.turns.blocks_for(idx, since, st.resident_state(), lim)
        }));
        feed.on_admit = Some(Box::new(move |since| st.turns.passed_over(since)));
        // the session's requests read the engine's profile block (HBM flow, step split) here:
        // the engine is on this thread, not theirs
        state
            .lanes
            .set_profile(idx, engine.live_profile().filter(|h| h.is_live()));
        let res = engine.serve_lanes(&mut feed);
        state.lanes.set_profile(idx, None);
        let (ended, yielded, taken) = (feed.ended, feed.yielded, feed.taken);
        drop(feed);
        let poisoned = engine.is_poisoned();
        if poisoned {
            let why = res
                .err()
                .unwrap_or_else(|| "engine stream drain failed; engine discarded".to_string());
            let full_why = state.dispose_poisoned_engine(engine, why, false);
            drop(op);
            drop(turn);
            eprintln!(
                "[server] lane session of '{}' poisoned after failed drain: {full_why}",
                state.models[idx].id
            );
            state.publish_engine_event();
            // The requests that came while the engine closed had no part in it. Where the card is well
            // the model is loaded again for them, as for one that comes a moment later.
            // TODO(rusty-bends-overhaul): every load follows a session that ended a request of its own, so
            // no request is loaded for twice without one more failing.
            if taken && state.slot.lock().unwrap().teardown_failed.is_none() {
                state.lanes.engine_gone(idx);
                if state.lanes.end_if_empty(idx) {
                    return;
                }
                continue;
            }
            state.lanes.fail_waiting(idx, &full_why);
            state.publish_engine_event();
            return;
        }
        let prefix = engine.prefix_stats();
        let host_tier = engine.host_tier_facts();
        {
            let mut s = state.slot.lock().unwrap();
            s.engine = Some(engine);
            s.prefix = prefix;
            s.host_tier = host_tier;
            s.idle_due = state.host_cache.is_some();
            s.active_requests = 0;
            s.last_activity = Instant::now();
        }
        drop(op);
        drop(turn);
        if let Err(e) = &res {
            eprintln!(
                "[server] lane session of '{}' failed: {e}",
                state.models[idx].id
            );
        }
        state.publish_engine_event();
        match crate::verified::ln_session_after(res.is_ok(), yielded, ended) {
            // the waiter that is due takes the card; this session's requests wait for its next turn
            crate::verified::SessionAfter::SaAgain => continue,
            // the engine stopped before its feed ended the session: what still waits fails
            crate::verified::SessionAfter::SaFail => {
                let why = res
                    .err()
                    .unwrap_or_else(|| "the lane session ended".to_string());
                state.lanes.fail_waiting(idx, &why);
                state.publish_engine_event();
                return;
            }
            crate::verified::SessionAfter::SaDone => {
                // the session's connections ended while it held the card: the host-RAM tier's
                // save of every lane gets its idle time now
                state.idle_work();
                return;
            }
        }
    }
}

fn handle_chat_control(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    let id = val.get("id").and_then(|v| v.as_str()).unwrap_or("");
    let entry = state.cancels.lock().unwrap().get(id).cloned();
    if let Some(entry) = entry {
        entry.cancel();
        // a request that waits for the card leaves the queue now
        state.turns.wake();
        write_json(stream, 200, "{\"ok\":true}");
    } else {
        write_json(stream, 200, "{\"ok\":false}");
    }
}

/// Whether a resumed answer (after a thinking budget's forced close) carries the penalties' state
/// over: the answer's generation counts the kept reasoning and the marker as its own tokens
/// (`Qwen3GenParams::pen_carried`), and a bias that bans a token of the marker is refused with
/// the budget (`think_marker_banned`).
const THINK_RESUME_CARRIES_PENALTIES: bool = true;

/// Whether a resumed answer carries a grammar's state over (its reasoning phase). Not yet: a
/// budgeted request with structured output is refused (`think_penalties_ok`).
const THINK_RESUME_CARRIES_GRAMMAR: bool = false;

/// Whether `bias` bans a token of the end-of-thinking marker: the forced close would write a
/// token the request does not allow.
fn think_marker_banned(bias: &crate::sampler_penalty::TokenMask, marker: &[i32]) -> bool {
    marker.iter().any(|&t| {
        u32::try_from(t).map_or(true, |t| {
            matches!(bias.class(t), crate::verified::PenBias::PbBan)
        })
    })
}

/// Whether a resumed answer (after a thinking budget's forced close) runs for each choice of a
/// request with `n > 1` on its own. Not yet: such a request is refused (`ch_think_ok`).
const THINK_RESUME_PER_CHOICE: bool = false;

/// What a cancel by one reply id reaches: the reply's own flag, and the generations it runs now
/// (a request's [`choices::ChoiceGroup`]: one generation, or one per choice of a chat request with
/// `n > 1`). A reply with server-side tools runs one generation per round under the one id its
/// client saw first (`tool_loop.rs`): a cancel reaches whichever round runs, and the loop between
/// rounds. A stop the parser asks for (a stop string, the call limit) sets only the generation's
/// own flag, never the reply's.
pub(super) struct CancelEntry {
    reply: AtomicBool,
    engine: Mutex<Option<Arc<choices::ChoiceGroup>>>,
    /// The engine has it: it reads its prompt or writes.
    runs: AtomicBool,
    /// The stop of the server ended it ([`fault_exit::end_replies`]).
    by_stop: AtomicBool,
}

impl CancelEntry {
    /// A reply of one request, whose generations are `group`'s.
    fn single(group: &Arc<choices::ChoiceGroup>) -> Arc<CancelEntry> {
        Arc::new(CancelEntry {
            reply: AtomicBool::new(false),
            engine: Mutex::new(Some(Arc::clone(group))),
            runs: AtomicBool::new(false),
            by_stop: AtomicBool::new(false),
        })
    }

    /// A reply of several rounds, none running yet.
    pub(super) fn rounds() -> Arc<CancelEntry> {
        Arc::new(CancelEntry {
            reply: AtomicBool::new(false),
            engine: Mutex::new(None),
            runs: AtomicBool::new(false),
            by_stop: AtomicBool::new(false),
        })
    }

    /// The engine has the request from here on. `false`: the stop of the server ended it while it waited, and
    /// it is refused, also where it just got the card.
    // TODO(rusty-bends-overhaul): a request that the stop ended while it waited never becomes a reply.
    fn begins(&self) -> bool {
        // under the lock, as `end_by_stop`: one of the two comes first
        let _e = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        self.runs.store(true, Ordering::SeqCst);
        !self.ended_by_stop()
    }

    /// Ends the reply for a server that stops, as a cancel does: at its next step. One that still waits for
    /// the card is refused instead, as a request that comes during the stop. One that runs is left alone
    /// unless it is `late`, and one that was cancelled before stays so. Whether it ran, if this ended it.
    pub(super) fn end_by_stop(&self, late: bool) -> Option<bool> {
        let e = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let runs = self.runs.load(Ordering::SeqCst);
        if self.cancelled() || runs && !late {
            return None;
        }
        self.by_stop.store(true, Ordering::SeqCst);
        self.reply.store(true, Ordering::Relaxed);
        if let Some(g) = e.as_ref() {
            g.cancel_all();
        }
        Some(runs)
    }

    pub(super) fn ended_by_stop(&self) -> bool {
        self.by_stop.load(Ordering::SeqCst)
    }

    /// Who cut a reply that was cut, for its details.
    pub(super) fn cut_by(&self) -> &'static str {
        if self.ended_by_stop() { "stop" } else { "cancel" }
    }

    /// Cancels the reply and every generation it runs. Idempotent.
    pub(super) fn cancel(&self) {
        // under the lock, so an `attach` never misses it
        let e = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        self.reply.store(true, Ordering::Relaxed);
        if let Some(g) = e.as_ref() {
            g.cancel_all();
        }
    }

    /// The reply was cancelled (or its client went away: the keep-alive or a write found it
    /// gone).
    pub(super) fn cancelled(&self) -> bool {
        self.reply.load(Ordering::Relaxed)
    }

    /// `group` holds the generations the reply runs now; a reply already cancelled cancels them
    /// at once.
    fn attach(&self, group: &Arc<choices::ChoiceGroup>) {
        let mut e = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        *e = Some(Arc::clone(group));
        if self.reply.load(Ordering::Relaxed) {
            group.cancel_all();
        }
    }
}

/// A heartbeat of the reply's stream, or a write to it, that finds the client gone cancels the
/// reply and every generation it runs then, as a cancel by its id does.
impl stream_out::Cancel for CancelEntry {
    fn cancel(&self) {
        CancelEntry::cancel(self);
    }
}

/// Which API a chat request came in on: the shape of its reply and of its errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Api {
    /// `/v1/chat/completions`.
    Chat,
    /// `/v1/messages`; thinking blocks carry their text unless `show_thinking` is off.
    Messages { show_thinking: bool },
    /// `/v1/completions` and `/completions` (the text-completion shape), or `/completion`
    /// (`native`: the native completion shape).
    Completion { native: bool },
    /// `/v1/responses`: output items and semantic events (`responses.rs`).
    Responses,
}

impl Api {
    fn error(self, stream: &mut Conn, status: u16, err_type: &str, msg: &str) {
        match self {
            Api::Chat | Api::Completion { .. } => write_error(stream, status, err_type, msg),
            Api::Messages { .. } => {
                // an engine that cannot take the request now is "overloaded" to these clients
                let status = if status == 503 { 529 } else { status };
                write_json(stream, status, &anthropic::error_json(status, msg));
            }
            Api::Responses => write_json(stream, status, &responses::error_json(msg, err_type, None)),
        }
    }

    /// What keeps a streamed reply open while nothing else is written: a `ping` event on the
    /// Messages stream, a comment line on the chat-completions, completions and Responses
    /// streams (clients skip both).
    fn keep_alive_line(self) -> String {
        match self {
            Api::Chat | Api::Completion { .. } | Api::Responses => ": keep-alive\n\n".to_string(),
            Api::Messages { .. } => anthropic::sse("ping", "{\"type\":\"ping\"}"),
        }
    }

    /// An error after the event stream began (framed; the caller ends the stream).
    fn stream_error(self, status: u16, msg: &str) -> String {
        match self {
            Api::Chat | Api::Completion { native: false } => format!(
                "data: {{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                jq(msg)
            ),
            // a native stream has no end marker
            Api::Completion { native: true } => format!(
                "data: {{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}\n\n",
                jq(msg)
            ),
            Api::Messages { .. } => anthropic::sse("error", &anthropic::error_json(status, msg)),
            Api::Responses => responses::stream_error(msg),
        }
    }
}

/// A request's entry in the cancel table (`AppState::cancels`); dropping it removes the entry,
/// so a request leaves no entry behind on any way out.
struct CancelSlot<'a> {
    cancels: &'a Mutex<HashMap<String, Arc<CancelEntry>>>,
    id: &'a str,
}

impl Drop for CancelSlot<'_> {
    fn drop(&mut self) {
        self.cancels.lock().unwrap().remove(self.id);
    }
}

/// Ends a response: closes its open item, keeps it in the store unless the request said
/// `store: false`, a DELETE reached it, or the store can not take it, and hands the response
/// object to a cancel waiting for it. Returns the events still to write (the terminal one last)
/// and the response object.
fn end_response(
    state: &AppState,
    b: &mut responses::Builder,
    req_id: &str,
    ending: responses::Ending,
    usage: &str,
    extra: &str,
) -> (String, String) {
    let mut events = b.close(ending);
    let stored = match state.responses.put(req_id, b.head().store, || {
        response_store::StoredResponse {
            id: req_id.to_string(),
            response: b.response(ending, None, usage, true, extra, false),
            input: b.head().input.clone(),
            own_from: b.head().own_from,
        }
    }) {
        Ok(kept) => kept,
        Err(e) => {
            eprintln!("[server] response {req_id} not stored: {e}");
            false
        }
    };
    let resp = b.response(ending, None, usage, stored, extra, false);
    state.responses.settle(req_id, &resp);
    events.push_str(&b.finish(ending, &resp));
    (events, resp)
}

/// The events that end a stream that failed: a response that began ends as `response.failed`
/// in its own sequence (`resp`: its builder); every other stream gets its API's error event.
fn stream_fail_events(
    api: Api,
    resp: Option<&mut responses::Builder>,
    status: u16,
    msg: &str,
) -> String {
    match resp {
        Some(b) => {
            let mut events = b.close(responses::Ending::Failed);
            let r = b.response(responses::Ending::Failed, Some(msg), "null", false, "", false);
            events.push_str(&b.finish(responses::Ending::Failed, &r));
            events
        }
        None => api.stream_error(status, msg),
    }
}

/// The prompt of a chat request: rendered with the model's own chat template, else with the
/// built-in text template of its family (which has no tools).
fn prepare_prompt(
    a2ui_enabled: bool,
    m: &RegisteredModel,
    body: &JsonValue,
) -> Result<ChatPrompt, String> {
    // a request that declares A2UI renderer capabilities gets the instructions in its system turn
    let (with_a2ui, a2ui_note) = match a2ui::apply(a2ui_enabled, body)? {
        a2ui::Applied::Injected(b) => (Some(b), None),
        a2ui::Applied::Unchanged { note } => (None, note),
    };
    let body = with_a2ui.as_ref().unwrap_or(body);
    let mut prompt = render_prompt(m, body)?;
    prompt.ignored.extend(a2ui_note);
    Ok(prompt)
}

fn render_prompt(m: &RegisteredModel, body: &JsonValue) -> Result<ChatPrompt, String> {
    // an image, a video or a clip the model does not take is settled before its template sees the part
    let without = chat::without_untaken(body, &untaken(m))?;
    let (body, told) = without.as_ref().map_or((body, &[][..]), |(b, told)| (b, told));
    let mut prompt = if m.qwen4_protocol {
        chat::render_qwen4_chat(&m.format, body)?
    } else {
        // a marker someone typed is text: only the template's own are an attachment's place
        typed_markers::Markers::of(m).render(body, |body| match &m.chat {
            Some(t) => chat::render_chat(t, body),
            None => render_builtin(m, body),
        })?
    };
    prompt.ignored.extend_from_slice(told);
    Ok(prompt)
}

/// The media the model does not take, and the refusal of each.
fn untaken(m: &RegisteredModel) -> chat::Untaken {
    if m.chat.is_none() && !m.qwen4_protocol {
        let why = |what: &str| Some(format!("this model has no chat template, and the built-in text template takes no {what}"));
        return chat::Untaken { visual: why("images or videos"), audio: why("audio") };
    }
    chat::Untaken {
        visual: m.vision.is_none().then(|| no_vision(m)),
        audio: m.audio.is_none().then(|| no_audio(m)),
    }
}

fn no_vision(m: &RegisteredModel) -> String {
    if let Some(why) = &m.images_left_out {
        why.clone()
    } else if m.spec.has_vision {
        "this model is served without its vision tower (text only)".into()
    } else {
        "this model takes no images or videos (text only)".into()
    }
}

fn no_audio(m: &RegisteredModel) -> String {
    let heard = m.spec.gemma4.as_ref().is_some_and(|g| g.has_audio);
    if let Some(why) = m.images_left_out.as_ref().filter(|_| heard) {
        // (audio goes with the image path)
        why.clone()
    } else if heard {
        "this model is served without audio input (--audio-max-tokens 0, or without its image path)".into()
    } else {
        "audio input is not supported by this model".into()
    }
}

/// The prompt of a model without a chat template of its own.
fn render_builtin(m: &RegisteredModel, body: &JsonValue) -> Result<ChatPrompt, String> {
    // (it writes no date, and what is no day is refused as for every other model)
    chat::day_of(body)?;
    let text = build_model_chat_prompt(m, body, m.spec.family == ModelFamily::Qwen35Dense)?;
    let reasoning_open = match (
        text.rfind(&m.format.think_open),
        text.rfind(&m.format.think_close),
    ) {
        (Some(open), Some(close)) => close < open,
        (Some(_), None) => true,
        _ => false,
    };
    let mut ignored = Vec::new();
    if body
        .get("tools")
        .and_then(JsonValue::as_array)
        .is_some_and(|a| !a.is_empty())
    {
        ignored.push("tools (this model has no chat template)".to_string());
    }
    Ok(ChatPrompt {
        text,
        reasoning_open,
        reasoning_off: false,
        tools: None,
        forced_prefix: String::new(),
        single_call: false,
        continue_final: false,
        ignored,
        media: Vec::new(),
        segments: None,
        typed: None,
    })
}

/// The token ids of a rendered prompt and its prepared images and videos. Each video is written
/// into the text as its timed temporal patches first; after tokenising, every image / video pad
/// is expanded to its tower input's token count. `with_pixels` false computes sizes only (a
/// token count without decoding pixels).
#[cfg(test)]
fn tokenize_prompt(
    m: &RegisteredModel,
    prompt: &ChatPrompt,
    with_pixels: bool,
) -> Result<(Vec<i32>, Option<RequestMedia>, audio_in::RequestClips), String> {
    tokenize_prompt_with_media(m, prompt, with_pixels, None)
}

fn tokenize_prompt_with_media(
    m: &RegisteredModel,
    prompt: &ChatPrompt,
    with_pixels: bool,
    media_rt: Option<DecodePass<'_>>,
) -> Result<(Vec<i32>, Option<RequestMedia>, audio_in::RequestClips), String> {
    let limits = m.vision.as_ref().map_or_else(MediaLimits::default, |v| v.limits);
    let (audio, visual): (Vec<_>, Vec<_>) = prompt.media.iter().partition(|r| r.is_audio());
    // audio clips: decoded here (their features are small)
    let clips = if audio.is_empty() {
        audio_in::RequestClips::default()
    } else {
        audio_in::prepare_clips(&audio, m.audio.as_ref().ok_or_else(|| no_audio(m))?, &limits)?
    };
    let media = if visual.is_empty() {
        None
    } else {
        let visual: Vec<_> = visual.into_iter().cloned().collect();
        Some(RequestMedia::prepare_pass(&visual, m.vision.as_ref().ok_or_else(|| no_vision(m))?, with_pixels, media_rt)?)
    };
    Ok((ids_with_media(m, prompt, media.as_ref(), &clips)?, media, clips))
}

/// The token ids of a rendered prompt with its prepared media written in. In a segment-protocol prompt
/// the placeholders are expanded in the scaffolding segments only (a placeholder string a user typed is
/// data and stays text), and each segment is encoded with its own special-token flag, so message data
/// never becomes a control token.
fn ids_with_media(
    m: &RegisteredModel,
    prompt: &ChatPrompt,
    media: Option<&RequestMedia>,
    clips: &audio_in::RequestClips,
) -> Result<Vec<i32>, String> {
    let write = |text: &str| -> Result<String, String> {
        // the clips' runs first, then the pictures
        let text = if clips.is_empty() { text.to_string() } else { audio_in::expand_text(text, clips)? };
        match media {
            Some(md) => md.expand_text(&text),
            None => Ok(text),
        }
    };
    let plain = clips.is_empty() && media.is_none();
    let ids = match &prompt.segments {
        Some(segs) if plain => crate::model_text::encode_qwen4_segments(&m.tokenizer, segs),
        Some(segs) => {
            let mut segs = segs.clone();
            expand_control_segments(&mut segs, write)?;
            crate::model_text::encode_qwen4_segments(&m.tokenizer, &segs)
        }
        None if plain => prompt.encode(&m.tokenizer, prompt.to_expand()),
        None => prompt.encode(&m.tokenizer, &write(prompt.to_expand())?),
    };
    match (media, &m.vision) {
        (Some(md), Some(serve)) => md.expand_ids(&ids, &serve.spec),
        _ => Ok(ids),
    }
}

/// Applies a placeholder expansion to the scaffolding segments as one text (the expansion counts
/// and orders the placeholders across the whole prompt) and puts each piece back in its segment.
/// Data segments are left as they are.
fn expand_control_segments(
    segs: &mut [crate::model_text::qwen4_chat::Qwen4Segment],
    expand: impl FnOnce(&str) -> Result<String, String>,
) -> Result<(), String> {
    const SEP: char = '\u{0}';
    let control: Vec<usize> = (0..segs.len()).filter(|&i| segs[i].allow_special).collect();
    if control.iter().any(|&i| segs[i].text.contains(SEP)) {
        return Err("a chat protocol segment holds a NUL character".into());
    }
    let joined = control
        .iter()
        .map(|&i| segs[i].text.as_str())
        .collect::<Vec<_>>()
        .join(&SEP.to_string());
    let expanded = expand(&joined)?;
    let pieces: Vec<&str> = expanded.split(SEP).collect();
    if pieces.len() != control.len() {
        return Err("the media expansion changed the chat protocol's segments".into());
    }
    for (&i, piece) in control.iter().zip(pieces) {
        segs[i].text = piece.to_string();
    }
    Ok(())
}

/// Turns a request's binary documents into their text (`documents.rs`): Messages `document`
/// blocks, chat `file` parts or Responses `input_file` parts. An uploaded file (`file_id`) becomes
/// inline data first (`files.rs`), so it is read like an inline one. A document `url` is fetched only through the MCP
/// proxy's rules (`McpProxy::fetch`), and only when the proxy is on. Returns the fields accepted
/// but not applied, and the files of earlier messages left out because they cannot be read.
fn expand_documents(
    state: &AppState,
    req: &HttpRequest,
    val: &mut JsonValue,
    shape: DocShape,
) -> Result<Vec<String>, String> {
    let mut told = match shape {
        DocShape::Messages => files::resolve_messages(state, req, val),
        DocShape::Chat => files::resolve_chat(state, req, val),
        DocShape::Responses => files::resolve_responses(state, req, val),
    }?;
    // one verdict on the request's key, hosts and site decides a document fetch, as it decides
    // a page's request through the proxy and a request of the MCP connector: the proxy's gate
    // (`px_gate`, in `McpProxy::fetch`), which also refuses it when the proxy is off
    let caller = state.proxy.caller(req, check_auth(&state.cfg, req));
    let fetch = |url: &str, max: u64| state.proxy.fetch_document(caller, url, max);
    // a model that takes images reads a scanned page as the images it draws, within its media
    // limits
    let model = state.find_model(val.get("model").and_then(JsonValue::as_str));
    let page_images = state.models[model].vision.as_ref().map(|v| crate::pdf::ImageLimits {
        max_bytes: v.limits.max_bytes,
        max_pixels: v.limits.max_pixels,
        max_items: v.limits.max_items,
    });
    let ctx = documents::Ctx {
        limits: state.cfg.pdf,
        fetch: Some(&fetch),
        page_images,
    };
    told.extend(match shape {
        DocShape::Messages => documents::expand_messages(val, &ctx),
        DocShape::Chat => documents::expand_chat(val, &ctx),
        DocShape::Responses => documents::expand_responses(val, &ctx),
    }?);
    Ok(told)
}

/// The API shape of a request whose documents are expanded (`expand_documents`).
#[derive(Clone, Copy)]
enum DocShape {
    /// Messages `document` blocks.
    Messages,
    /// Chat-completions `file` parts.
    Chat,
    /// Responses `input_file` parts.
    Responses,
}

/// Messages and Responses pass even null through to the same type checks as chat.
fn forward_controls(body: &JsonValue, chat: &mut Vec<(&str, JsonValue)>) {
    for name in [fusion::ENABLE_FIELD, fusion::CATEGORY_FIELD, "ignore_eos"] {
        if let Some(value) = body.get(name) {
            chat.push((name, value.clone()));
        }
    }
}

fn handle_chat_completions(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn) {
    let fusion_admission = state.fusion_admission();
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    // fields this server does not apply: reported in the reply, or refused when ignoring them
    // would change the reply without a sign (`chat_fields`)
    let mut ignored = match chat_fields::check(&val) {
        Ok(ignored) => ignored,
        Err(r) => {
            write_param_error(stream, 400, "invalid_request_error", &r.field, &r.message);
            return;
        }
    };
    match expand_documents(state, req, &mut val, DocShape::Chat) {
        Ok(told) => ignored.extend(told),
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    }
    run_chat(state, &val, stream, Api::Chat, ignored, fusion_admission, None);
}

/// `POST /v1/messages`: the request is translated into a chat request and runs on the chat path
/// (a request with `mcp_servers` over the server-side tool loop, `tool_loop.rs`).
fn handle_messages(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn) {
    let fusion_admission = state.fusion_admission();
    let api = Api::Messages {
        show_thinking: true,
    };
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        api.error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    let ignored = match expand_documents(state, req, &mut val, DocShape::Messages) {
        Ok(i) => i,
        Err(e) => {
            api.error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    match anthropic::translate(&val) {
        Ok(t) => {
            let caller = state.proxy.caller(req, check_auth(&state.cfg, req));
            // the documents' notes come first, then the translation's
            tool_loop::run_messages(state, caller, &val, t, ignored, stream, fusion_admission);
        }
        Err(e) => api.error(stream, 400, "invalid_request_error", &e),
    }
}

/// `POST /v1/messages/count_tokens`: the prompt size of a Messages request without running it.
fn handle_messages_count(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let api = Api::Messages {
        show_thinking: true,
    };
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        api.error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    let caller = state.proxy.caller(req, check_auth(&state.cfg, req));
    let rendered = expand_documents(state, req, &mut val, DocShape::Messages)
        .and_then(|_| anthropic::translate(&val))
        .map_err(tool_loop::Refused::from)
        .and_then(|mut t| {
            // the MCP servers' tools are part of the prompt: they are listed for the count too
            let _tools = tool_loop::open_server_tools(state, caller, &val, &mut t)?;
            let m = &state.models[state.find_model(t.chat.get("model").and_then(|v| v.as_str()))];
            if m.is_embedding {
                return Err(tool_loop::Refused::from(format!(
                    "model '{}' is an embedding model; use /v1/embeddings",
                    m.id
                )));
            }
            let p = prepare_prompt(state.cfg.a2ui, m, &t.chat)?;
            Ok(tokenize_prompt_with_media(m, &p, false, Some(DecodePass::Routed(&state.media, NEVER_GONE)))
                .map(|(ids, _, _)| ids.len())?)
        });
    match rendered {
        Ok(n) => write_json(stream, 200, &format!("{{\"input_tokens\":{n}}}")),
        Err(e) => api.error(stream, e.status, e.kind, &e.message),
    }
}

/// `POST /v1/responses`: the request is translated into a chat request and runs on the chat
/// path; the response is kept in the response store unless it asks for `store: false`.
fn handle_responses(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn) {
    let fusion_admission = state.fusion_admission();
    let api = Api::Responses;
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        api.error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    // `input_file` parts become their text, as in the other APIs; the response store keeps the text
    let told = match expand_documents(state, req, &mut val, DocShape::Responses) {
        Ok(told) => told,
        Err(e) => {
            api.error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    let id = match responses::new_response_id() {
        Ok(id) => id,
        Err(e) => {
            write_json(stream, 500, &responses::error_json(&e, "server_error", None));
            return;
        }
    };
    let store_on = state.responses.limits().entries > 0;
    let mut t = match responses::translate(&val, &id, &|pid| state.responses.get(pid), store_on) {
        Ok(t) => t,
        Err(r) => {
            write_json(
                stream,
                r.status,
                &responses::error_json(&r.message, "invalid_request_error", r.param.as_deref()),
            );
            return;
        }
    };
    t.ignored.extend(told);
    if let Err(e) = state.responses.begin(&id, t.head) {
        write_json(stream, 503, &responses::error_json(&e, "server_error", None));
        return;
    }
    // released on every way out, a panic in the chat path included
    let _in_flight = InFlight {
        store: &state.responses,
        id: &id,
    };
    run_chat(state, &t.chat, stream, api, t.ignored, fusion_admission, None);
}

/// `POST /v1/responses/input_tokens`: the input tokens `POST /v1/responses` would run for the
/// same body, counted as that request is prepared (the same translation, `input_file` and
/// document expansion, model, prompt and tokenization, so instructions, tools, files, images and
/// `previous_response_id` count). Nothing is generated and no response is stored.
fn handle_responses_count(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let api = Api::Responses;
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        api.error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    if let Err(e) = expand_documents(state, req, &mut val, DocShape::Responses) {
        api.error(stream, 400, "invalid_request_error", &e);
        return;
    }
    let store_on = state.responses.limits().entries > 0;
    // the id only names the translated request; it is never stored
    let t = match responses::translate(&val, "resp_count", &|pid| state.responses.get(pid), store_on) {
        Ok(t) => t,
        Err(r) => {
            write_json(
                stream,
                r.status,
                &responses::error_json(&r.message, "invalid_request_error", r.param.as_deref()),
            );
            return;
        }
    };
    let m = &state.models[state.find_model(t.chat.get("model").and_then(|v| v.as_str()))];
    if m.is_embedding {
        let msg = format!("model '{}' is an embedding model; use /v1/embeddings", m.id);
        api.error(stream, 400, "invalid_request_error", &msg);
        return;
    }
    // image and video sizes come from the files' headers: no pixels are decoded for a count
    let counted = prepare_prompt(state.cfg.a2ui, m, &t.chat).and_then(|p| {
        tokenize_prompt_with_media(m, &p, false, Some(DecodePass::Routed(&state.media, NEVER_GONE)))
            .map(|(ids, _, _)| ids.len())
    });
    match counted {
        Ok(n) => write_json(
            stream,
            200,
            &format!("{{\"object\":\"response.input_tokens\",\"input_tokens\":{n}}}"),
        ),
        Err(e) => api.error(stream, 400, "invalid_request_error", &e),
    }
}

/// A response's in-flight entry; dropping it ends the entry (`ResponseStore::end`), so its
/// bytes never stay counted after the request is gone.
struct InFlight<'a> {
    store: &'a response_store::ResponseStore,
    id: &'a str,
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.store.end(self.id);
    }
}

/// `GET` / `DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items` and
/// `POST /v1/responses/{id}/cancel` (`rest`: the path after `/v1/responses/`).
fn handle_stored_response(
    state: &AppState,
    method: &str,
    rest: &str,
    req: &HttpRequest,
    stream: &mut Conn,
) {
    let not_found = |stream: &mut Conn, id: &str| {
        write_json(
            stream,
            404,
            &responses::error_json(
                &format!("No response found with id '{id}'."),
                "invalid_request_error",
                None,
            ),
        );
    };
    let (id, tail) = rest.split_once('/').unwrap_or((rest, ""));
    match (method, tail) {
        ("GET", "") => match state.responses.get(id) {
            Some(_) if req.query.get("stream").map(String::as_str) == Some("true") => write_json(
                stream,
                400,
                &responses::error_json(
                    "stream: replaying a stored response as events is not supported; read it without stream",
                    "invalid_request_error",
                    Some("stream"),
                ),
            ),
            Some(r) => write_json(stream, 200, &r.response),
            None => not_found(stream, id),
        },
        ("DELETE", "") => match state.responses.delete(id) {
            response_store::Deleted::None => not_found(stream, id),
            found => {
                // a response still being generated stops at its next step, or leaves the card's
                // queue if it waits there, and is not kept
                if found == response_store::Deleted::Running {
                    if let Some(entry) = state.cancels.lock().unwrap().get(id) {
                        entry.cancel();
                    }
                    state.turns.wake();
                }
                write_json(
                    stream,
                    200,
                    &format!("{{\"id\":{},\"object\":\"response.deleted\",\"deleted\":true}}", jq(id)),
                );
            }
        },
        ("GET", "input_items") => match state.responses.get(id) {
            Some(r) => match responses::input_items_page(
                &r,
                req.query.get("after").map(String::as_str),
                req.query.get("limit").map(String::as_str),
                req.query.get("order").map(String::as_str),
            ) {
                Ok(page) => write_json(stream, 200, &page),
                Err(e) => write_json(
                    stream,
                    400,
                    &responses::error_json(&e, "invalid_request_error", e.split(':').next()),
                ),
            },
            None => not_found(stream, id),
        },
        ("POST", "cancel") => {
            // a response still being generated stops at its next step; a finished one is final
            // the watch is taken first, so a reply that comes as soon as the flag is set is seen
            let watch = state.responses.watch(id);
            let entry = state.cancels.lock().unwrap().get(id).cloned();
            match (entry, watch) {
                (Some(entry), Some(watch)) => {
                    entry.cancel();
                    // (one that waits for the card leaves the queue now)
                    state.turns.wake();
                    // the reply is the response as its generation ends it (the same object its
                    // own request and a later GET see), once the generation has it
                    match watch.wait(CANCEL_REPLY_WAIT) {
                        Some(r) => write_json(stream, 200, &r),
                        None => {
                            // it ended without a response object (its request failed), or it
                            // did not reach its end in time
                            let head = state.responses.head(id).unwrap_or_default();
                            let created = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .map_or(0, |d| d.as_secs());
                            let b = responses::Builder::new(head, id, "", created, 0.0, 0.0);
                            write_json(
                                stream,
                                200,
                                &b.response(responses::Ending::Cancelled, None, "null", false, "", false),
                            );
                        }
                    }
                }
                _ if state.responses.get(id).is_some() => write_json(
                    stream,
                    400,
                    &responses::error_json(
                        &format!("Response '{id}' has already finished; only a response still being generated can be cancelled."),
                        "invalid_request_error",
                        None,
                    ),
                ),
                _ => not_found(stream, id),
            }
        }
        _ => write_error(
            stream,
            404,
            "not_found_error",
            &format!("unknown endpoint {} {}", req.method, req.path),
        ),
    }
}

/// `POST /apply-template`: the prompt text a chat request renders to.
fn handle_apply_template(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    if let Err(e) = expand_documents(state, req, &mut val, DocShape::Chat) {
        write_error(stream, 400, "invalid_request_error", &e);
        return;
    }
    let m = &state.models[state.find_model(val.get("model").and_then(|v| v.as_str()))];
    match prepare_prompt(state.cfg.a2ui, m, &val) {
        Ok(p) => write_json(stream, 200, &format!("{{\"prompt\":{}}}", jq(&p.text))),
        Err(e) => write_error(stream, 400, "invalid_request_error", &e),
    }
}

/// The report of a reply resumed after a forced end of thinking: `first` up to the cut, then
/// `second` (whose prefill counts as decode time, after the reply's first token). The caller sets
/// the generated tokens to the reply as kept.
fn resumed_report(
    first: crate::engine::GenReport,
    second: crate::engine::GenReport,
) -> crate::engine::GenReport {
    let decode_ms = first.decode_ms + second.ttft_ms + second.decode_ms;
    let launches = first.launches + second.launches;
    let mut generated_tokens = first.generated_tokens;
    generated_tokens.extend(second.generated_tokens);
    let mut forks = first.forks;
    forks.extend(second.forks);
    let mut rep = crate::engine::GenReport {
        generated_tokens,
        decode_ms,
        ms_per_step: if launches > 0 {
            decode_ms / launches as f64
        } else {
            0.0
        },
        stopped_by_eos: second.stopped_by_eos,
        stopped_by_cancel: second.stopped_by_cancel,
        forks,
        launches,
        drafted: first.drafted + second.drafted,
        draft_accepted: first.draft_accepted + second.draft_accepted,
        sample_check_rows: first.sample_check_rows + second.sample_check_rows,
        sample_check_mismatches: first.sample_check_mismatches + second.sample_check_mismatches,
        shortlist_rows: first.shortlist_rows + second.shortlist_rows,
        full_rows: first.full_rows + second.full_rows,
        ..first
    };
    set_token_rates(&mut rep);
    rep
}

/// Decode tok/s and tokens per launch from the report's own token list (reported only), for a
/// report whose tokens the server replaced or joined.
fn set_token_rates(rep: &mut crate::engine::GenReport) {
    let n = rep.generated_tokens.len().saturating_sub(1) as f64;
    rep.decode_tok_s = if rep.decode_ms > 0.0 {
        n / rep.decode_ms * 1e3
    } else {
        0.0
    };
    rep.tokens_per_launch = if rep.launches > 0 {
        n / rep.launches as f64
    } else {
        0.0
    };
}

/// The events of a request's lane jobs, each tagged with its generation: first those that came
/// while the request waited for its first job's lane, then the channel's.
struct LaneEvents {
    state: Arc<AppState>,
    idx: usize,
    /// The jobs' stop flags.
    flags: Vec<Arc<AtomicBool>>,
    rx: std::sync::mpsc::Receiver<(usize, LaneOut)>,
    early: VecDeque<(usize, LaneOut)>,
}

impl LaneEvents {
    /// The next event; `None` once every job's sender is gone.
    fn recv(&mut self) -> Option<(usize, LaneOut)> {
        self.early.pop_front().or_else(|| self.wait(&|| ()))
    }

    /// The channel's next event; `look` runs four times a second until it comes.
    fn wait(&self, look: &dyn Fn()) -> Option<(usize, LaneOut)> {
        use std::sync::mpsc::RecvTimeoutError::{Disconnected, Timeout};
        loop {
            match self.rx.recv_timeout(Duration::from_millis(250)) {
                Ok(ev) => return Some(ev),
                Err(Disconnected) => return None,
                Err(Timeout) => look(),
            }
            // TODO(rusty-bends-overhaul): a cancelled job leaves the line within one wait, also
            // while every lane is busy, and its images with it.
            if self.flags.iter().any(|f| f.load(Ordering::Relaxed)) {
                self.state.lanes.drop_cancelled(self.idx);
            }
        }
    }
}

/// Puts `jobs` (generations `0..`, queued together: the first prefills the prompt, the ones that
/// find a lane beside it copy it from there) in the model's lane session, starting the session
/// when it is not running, and waits for the first one's lane: the jobs' events then come tagged
/// by generation. Each job's `out` is replaced by the channel's sender. A session that can not
/// start ends them all here; with `group` (the jobs are its generations, counted there) the
/// others are told to stop, and the error comes once each one delivered its end. The error says
/// beside its text whether the request had been cancelled before.
fn join_lanes(
    state: &Arc<AppState>,
    idx: usize,
    jobs: Vec<LaneJob>,
    group: Option<&choices::ChoiceGroup>,
    gave_up: &dyn Fn() -> bool,
) -> Result<LaneEvents, (String, bool)> {
    let (tx, rx) = std::sync::mpsc::channel::<(usize, LaneOut)>();
    let flags: Vec<Arc<AtomicBool>> = jobs.iter().map(|j| Arc::clone(&j.cancel)).collect();
    let jobs: Vec<LaneJob> = jobs
        .into_iter()
        .enumerate()
        .map(|(r, mut job)| {
            let tx = tx.clone();
            job.out = Box::new(move |ev| {
                let _ = tx.send((r, ev));
            });
            job
        })
        .collect();
    drop(tx);
    if state.lanes.submit_all(idx, jobs) {
        let st = Arc::clone(state);
        if let Err(e) = thread::Builder::new()
            .name("gaudium-lanes".into())
            .spawn(move || drive_lanes(st, idx))
        {
            state
                .lanes
                .fail_waiting(idx, &format!("start the lane session: {e}"));
        }
    }
    // the request waits for its first job's lane; a session that cannot start ends it here. While
    // the server waits in the card queue, a request whose client went away is cancelled (its
    // queued jobs then leave the line).
    let mut feed = LaneEvents { state: Arc::clone(state), idx, flags, rx, early: VecDeque::new() };
    let look = || {
        if let Some(g) = group.filter(|_| state.card.as_ref().is_some_and(|cq| !cq.has_turn()) && gave_up()) {
            g.cancel_all();
        }
    };
    let err = loop {
        match feed.wait(&look) {
            // (the reader sees it too: it says whether the launches will be reported)
            Some((0, ev @ LaneOut::Started { .. })) => {
                feed.early.push_front((0, ev));
                break None;
            }
            Some((0, LaneOut::Done(d))) => {
                if let Some(g) = group {
                    g.run_ended();
                }
                break Some(d.report.err().unwrap_or_default());
            }
            Some((0, LaneOut::Token(_))) | None => break Some("the lane session ended".to_string()),
            Some(other) => feed.early.push_back(other),
        }
    };
    let Some(e) = err else {
        return Ok(feed);
    };
    let cancelled = group.is_some_and(choices::ChoiceGroup::cancelled);
    if let Some(g) = group {
        // the other generations are stopped, and the request answers once each has ended
        g.cancel_all();
        while !g.done() {
            match feed.recv() {
                Some((_, LaneOut::Done(_))) => g.run_ended(),
                Some(_) => {}
                None => break,
            }
        }
    }
    Err((e, cancelled))
}

/// A request refused before the engine takes it: a status and an error body, or, for a later round
/// of a reply whose stream began (`begun`), an error event that ends the stream.
fn refuse(
    api: Api,
    stream: &mut Conn,
    begun: Option<&SseSink>,
    status: u16,
    kind: &str,
    msg: &str,
) {
    match begun {
        Some(s) => {
            let _ = s.write(api.stream_error(status, msg).as_bytes());
            s.end();
        }
        None => api.error(stream, status, kind, msg),
    }
}

/// Runs one chat request: prompt, card turn, generation, and the reply in the shape of `api`.
/// `ignored`: request fields the caller already found accepted but not applied. `rounds`: the
/// request is one generation round of a Messages reply with server-side tools; its blocks go on
/// from the ones before, and at its end it hands the round's outcome over instead of finishing
/// the reply (`tool_loop.rs`).
fn run_chat(
    state: &Arc<AppState>,
    val: &JsonValue,
    stream: &mut Conn,
    api: Api,
    mut ignored: Vec<String>,
    fusion_admission: Option<u64>,
    rounds: Option<&mut tool_loop::Rounds>,
) {
    let t_arrival = Instant::now();
    let begun = rounds.as_deref().and_then(|r| r.sink.clone());
    let idx = state.find_model(val.get("model").and_then(|v| v.as_str()));
    let m = &state.models[idx];
    if m.is_embedding {
        refuse(
            api,
            stream,
            begun.as_ref(),
            400,
            "invalid_request_error",
            &format!("model '{}' is an embedding model; use /v1/embeddings", m.id),
        );
        return;
    }
    if let Some(why) = state.refusal(idx) {
        refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", why);
        return;
    }
    let prompt = match prepare_prompt(state.cfg.a2ui, m, val) {
        Ok(p) => p,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    ignored.extend(prompt.ignored.iter().cloned());
    // CPU media can be prepared before admission. A hardware decoder must
    // borrow the resident context, so only probe sizes in that case. Never
    // supply an unbound decoder to a pixel-producing pass.
    let device_media = !prompt.media.is_empty() && m.vision.as_ref().is_some_and(|serve| {
        crate::vision::media::needs_card_decode(&prompt.media, serve, &state.media, state.is_direct(idx))
    });
    let peer = (!prompt.media.is_empty()).then(|| stream.try_clone().ok()).flatten();
    let gone = || peer.as_ref().is_some_and(Conn::peer_closed);
    let pass = if device_media {
        DecodePass::Routed(&state.media, NEVER_GONE)
    } else {
        DecodePass::Cpu(&state.media, &gone)
    };
    let (prompt_ids, media, audio) =
        match tokenize_prompt_with_media(m, &prompt, !device_media, Some(pass)) {
        Ok(x) => x,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    // a part that is left out has a note to the model in its place (`MediaPart::unusable`)
    for l in media.iter().flat_map(RequestMedia::left_out).chain(audio.left_out()) {
        eprintln!("[server] {l}");
        ignored.push(l.to_string());
    }
    let req_max = val
        .get("max_tokens")
        .or_else(|| val.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0);
    run_prompt(
        state,
        val,
        stream,
        api,
        PreparedPrompt {
            t_arrival,
            fusion_admission,
            idx,
            prompt,
            ids: prompt_ids,
            media,
            device_media,
            audio,
            req_max,
            ignored,
        },
        rounds,
    );
}

/// `POST /completion` (`native`) and `POST /completions`, `/v1/completions`: the client's own
/// prompt text or token ids, run on the chat path without a chat template.
fn handle_completions(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn, native: bool) {
    let fusion_admission = state.fusion_admission();
    let t_arrival = Instant::now();
    let api = Api::Completion { native };
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        api.error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    let creq = match completion::parse(&val, native) {
        Ok(c) => c,
        Err(e) => {
            api.error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    let idx = state.find_model(val.get("model").and_then(|v| v.as_str()));
    let m = &state.models[idx];
    if m.is_embedding {
        api.error(
            stream,
            400,
            "invalid_request_error",
            &format!("model '{}' is an embedding model; use /v1/embeddings", m.id),
        );
        return;
    }
    if let Some(why) = state.refusal(idx) {
        api.error(stream, 400, "invalid_request_error", why);
        return;
    }
    let (text, ids) = match &creq.prompt {
        completion::CompletionPrompt::Text(t) => {
            let ids = typed_markers::Markers::of(m).encode(&m.tokenizer, t);
            let begin = m.begin_id.filter(|_| creq.add_special);
            (t.clone(), Ok(completion::begun(begin, ids)))
        }
        completion::CompletionPrompt::Ids(ids) => (
            String::new(),
            completion::prompt_ids(ids, m.spec.vocab, m.tokenizer.vocab_size() as u64),
        ),
    };
    let ids = match ids {
        Ok(ids) => ids,
        Err(e) => {
            api.error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    // no template: no reasoning opening, no tools, no images
    let prompt = ChatPrompt {
        text,
        reasoning_open: false,
        reasoning_off: false,
        tools: None,
        forced_prefix: String::new(),
        single_call: false,
        continue_final: false,
        ignored: Vec::new(),
        media: Vec::new(),
        segments: None,
        typed: None,
    };
    run_prompt(
        state,
        &val,
        stream,
        api,
        PreparedPrompt {
            t_arrival,
            fusion_admission,
            idx,
            prompt,
            ids,
            media: None,
            device_media: false,
            audio: audio_in::RequestClips::default(),
            req_max: creq.max_tokens,
            ignored: creq.ignored,
        },
        None,
    );
}

/// A request's prompt, ready for the card: what [`run_prompt`] takes from the endpoint.
struct PreparedPrompt {
    /// When the request arrived (its queue time starts here).
    t_arrival: Instant,
    /// Original DFusion controls, including for a subsequent tool round.
    fusion_admission: Option<u64>,
    /// The model it runs on.
    idx: usize,
    prompt: ChatPrompt,
    /// The prompt's token ids, and its prepared images and videos.
    ids: Vec<i32>,
    media: Option<RequestMedia>,
    /// Sizes only until the model owns the card and lends the decoder its device.
    device_media: bool,
    /// The prompt's audio clips (their frontend features), in prompt order.
    audio: audio_in::RequestClips,
    /// The generation limit the request names (`None`: none).
    req_max: Option<u64>,
    /// Request fields accepted but not applied.
    ignored: Vec<String>,
}

/// Runs one prepared request: admission, card turn, generation, and the reply in the shape of
/// `api`. `val`: the request body (sampling and streaming fields). `rounds`: as [`run_chat`].
fn run_prompt(
    state: &Arc<AppState>,
    val: &JsonValue,
    stream: &mut Conn,
    api: Api,
    p: PreparedPrompt,
    mut rounds: Option<&mut tool_loop::Rounds>,
) {
    let PreparedPrompt {
        t_arrival,
        fusion_admission,
        idx,
        prompt,
        ids: prompt_ids,
        mut media,
        mut device_media,
        audio: clips,
        req_max,
        mut ignored,
    } = p;
    batches::note_generation(state);
    let m = &state.models[idx];
    // a later round of a reply with server-side tools writes on the stream its first round began
    let begun = rounds.as_deref().and_then(|r| r.sink.clone());
    let audio: Vec<_> = clips.heard().cloned().collect();
    let has_media = media.is_some() || device_media || !audio.is_empty();
    let sampling_fields::Sampling { temperature, top_k, top_p, min_p, seed } = match sampling_fields::parse(val, &m.gen_defaults) {
        Ok(fields) => fields,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    let (dfusion, fusion_request) = match state.fusion_request(idx, val, has_media, fusion_admission) {
        Ok(selected) => selected,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", e);
            return;
        }
    };
    let media_counts: MediaCounts = media.as_ref().map(|md| md.counts()).unwrap_or_default();
    let mut media_host_ms = media.as_ref().map_or(0.0, |md| md.host_ms);
    let n_images = media_counts.images + media_counts.videos;
    let n_prompt = prompt_ids.len() as u64;
    let stream_mode = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    // `reasoning_format: "none"` leaves the reasoning in the content; a completion's output is
    // its text as generated
    let split_reasoning = !matches!(api, Api::Completion { .. })
        && val.get("reasoning_format").and_then(|v| v.as_str()) != Some("none");
    // Sampled drafts follow the verify's noise unless the request turns that off.
    let coupled = val.get("coupled").and_then(|v| v.as_bool()).unwrap_or(true);
    let draft_trunc = val
        .get("draft_trunc")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let seed_named = seed.is_some();
    let seed = seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(42, |d| d.as_nanos() as u64)
    });
    // A request that names no limit may generate to the end of the model's context.
    let budget = match SequenceBudget::admit(n_prompt, req_max, m.max_ctx) {
        Ok(b) => b,
        Err(e) => {
            let msg = match api {
                Api::Chat => format!(
                    "prompt ({n_prompt} tokens) exceeds context budget {}: {e:?}",
                    m.max_ctx
                ),
                // (a completion's prompt is the client's own, and may be empty)
                Api::Completion { .. } => format!(
                    "prompt ({n_prompt} tokens) is empty or exceeds context budget {}: {e:?}",
                    m.max_ctx
                ),
                // the words these clients match to compact their context
                Api::Messages { .. } => format!(
                    "prompt is too long: {n_prompt} tokens > {} maximum",
                    crate::core::budget::advertised_served_ctx(m.max_ctx).saturating_sub(1)
                ),
                Api::Responses => format!(
                    "Your input ({n_prompt} tokens) exceeds the context window of this model ({} tokens).",
                    crate::core::budget::advertised_served_ctx(m.max_ctx)
                ),
            };
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &msg);
            return;
        }
    };

    let stop_seqs: Vec<String> = match val.get("stop") {
        Some(JsonValue::Str(s)) if !s.is_empty() => vec![s.clone()],
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().filter(|s| !s.is_empty()).map(str::to_string))
            .collect(),
        _ => Vec::new(),
    };
    let is_greedy = temperature <= 0.0;
    // Presence / frequency / repetition penalties and logit_bias: refused out of range, and
    // refused where the model's engine would pick the tokens without them.
    // the ids a request may name and emit: the logits row's, but never a padding id past the
    // tokenizer's tokens
    let emit_vocab =
        crate::verified::pen_emit_vocab(m.spec.vocab, m.tokenizer.vocab_size() as u64);
    let penalties = penalty_fields::parse(val, emit_vocab).and_then(|mut p| p.ban(state.host_bans(idx)).map(|()| p));
    let penalties = match penalties {
        Ok(p) => p,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    // The repetition guard of this request (`loop_guard.rs`): the server's, unless the request
    // sets its own.
    let loop_cfg = match loop_guard::Config::of_request(state.cfg.loop_guard, val) {
        Ok(c) => c,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    // The request's own steering control (`gaudium_steer`, `server/insight.rs`): refused on a
    // server or a model without steering, and with a field or a dose the patch does not take.
    let steer_ask = match insight::steer_ask(
        val,
        state.insight_off(idx).as_deref(),
        &state.models[idx].id,
        state.models[idx].spec.family,
        state.is_direct(idx),
    ) {
        Ok(a) => a,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    // Structured output (`response_format`, strict tools): the reply's grammar, applied per
    // position on the same host-picked path.
    let structured_req = match structured::request(val, &prompt) {
        Ok(r) => r,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &crate::grammar::build::message(&e));
            return;
        }
    };
    // Resolve once, before admission. All choices, lanes and thinking continuations
    // inherit the same worker settings. A grammar needs its end token to finish,
    // and continuing a tool turn could generate a second call or a tool result.
    // TODO(rusty-bends-overhaul): only an explicit true on unconstrained text disables model stops.
    let stop_on_eos = match val.get("ignore_eos") {
        None | Some(JsonValue::Null) | Some(JsonValue::Bool(false)) => true,
        Some(JsonValue::Bool(true)) => {
            if state.cfg.mock_engine.is_some() {
                refuse(api, stream, begun.as_ref(), 400, "invalid_request_error",
                    "ignore_eos cannot extend the mock engine's fixed reply");
                return;
            }
            let tools = prompt.tools.as_ref().and_then(JsonValue::as_array);
            if structured_req.is_some() || tools.is_some_and(|a| !a.is_empty()) {
                refuse(api, stream, begun.as_ref(), 400, "invalid_request_error",
                    "ignore_eos cannot be true with structured output or enabled tools");
                return;
            }
            false
        }
        Some(_) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", "ignore_eos must be a boolean");
            return;
        }
    };
    // A benchmark may contain several turns. Keep the active drafter but
    // never teach it any part of this request, including a resumed answer.
    let fusion_request = fusion_request.for_turn(stop_on_eos);
    let penalised = crate::verified::gram_host_pick(penalties.active(), structured_req.is_some());
    if !crate::verified::pen_path_allowed(
        penalised,
        state.host_readout(idx) && crate::engine::applies_penalties(m.spec.family, m.lanes),
    ) {
        let what = match (penalties.active(), &structured_req) {
            (_, Some(r)) if !penalties.active() => r.label.clone(),
            (_, Some(r)) => format!("sampling penalties, logit_bias or {}", r.label),
            _ => "sampling penalties or logit_bias".to_string(),
        };
        refuse(
            api,
            stream,
            begun.as_ref(),
            400,
            "invalid_request_error",
            &format!(
                "model '{}' does not apply {what}{}",
                m.id,
                if m.lanes <= 1 && crate::engine::applies_penalties(m.spec.family, 2) {
                    " on one lane (serve it with --parallel above 1)"
                } else if m.lanes > 1 && crate::engine::applies_penalties(m.spec.family, 1) {
                    " while it is served with lanes (--parallel)"
                } else {
                    " (its engine does not apply them yet)"
                }
            ),
        );
        return;
    }
    let grammar = match &structured_req {
        None => None,
        Some(r) => {
            let mut end_ids = m.spec.eos_token_ids.clone();
            for &id in &m.extra_eos_ids {
                if !end_ids.contains(&id) {
                    end_ids.push(id);
                }
            }
            let table = structured::table(&m.id, &m.tokenizer, emit_vocab, &end_ids, &m.format);
            match structured::plan(r, &prompt, &m.format, table, !split_reasoning) {
                Ok(p) => Some(p),
                Err(e) => {
                    refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &crate::grammar::build::message(&e));
                    return;
                }
            }
        }
    };
    // Per-token log-probabilities: chat completions (`logprobs`, `top_logprobs`) and text
    // completions in the OpenAI shape (`logprobs: <int>`). (The native completion's `n_probs`,
    // the Messages API and the Responses API report or refuse their fields as not applied.)
    let lp_asked = match api {
        Api::Chat => logprob_request(val),
        Api::Completion { native: false } => completion::logprobs_field(val),
        Api::Completion { native: true } | Api::Messages { .. } | Api::Responses => Ok(None),
    };
    // (the `top_logprobs` count; each generation gets a tap of its own below, `taps`)
    let lp_top = match lp_asked {
        Ok(Some(_)) if !state.host_readout(idx) => {
            api.error(
                stream,
                400,
                "invalid_request_error",
                "logprobs are not available for this model: its engine has no log-probability readout yet",
            );
            return;
        }
        Ok(t) => t,
        Err(e) => {
            api.error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };

    // The method this request takes follows from the model's drafter, sampling mode, and
    // per-slot fallback rules (`ln_slot_uses_spec_req`): a request may name it (`gaudium_method`)
    // but can not pick another one, except `0`: no speculation (the plain K=0 decode), on an
    // engine that can run one request without its drafter (`engine::spec_off_per_request`).
    let run_facts = state.run_facts(idx);
    let drafter = run_facts.drafter.as_ref();
    let (m_greedy, m_sampled, m_loaded, _) = readout::method_set(drafter);
    let want_method = val
        .get("gaudium_method")
        .and_then(|v| v.as_str())
        .filter(|w| !w.is_empty() && *w != "default");
    let spec_off = want_method == Some(readout::METHOD_OFF);
    if !crate::verified::spec_off_admitted(drafter.is_some(), state.spec_off_ok(idx), spec_off) {
        refuse(
            api,
            stream,
            begun.as_ref(),
            400,
            "invalid_request_error",
            &format!(
                "method '0' (no speculation) is not available for model '{}': its engine runs every \
                 request in its lanes with the drafter (serve it without --parallel to turn the \
                 drafter off per request)",
                m.id
            ),
        );
        return;
    }
    // A drafting Direct lane verifies the host's choice against the proposed ID, and scores it.
    // Preserve explicit K=0 and the other engines' host-pick fallback.
    let host_verified = state.comparison.as_ref().is_some_and(|c| c.verifies_host_picks(&m.id));
    let host_requires_plain = penalised && !host_verified;
    let fusion_ready = dfusion.map_or_else(
        || drafter.is_none_or(|d| d.kind != "dfusion"),
        |runtime| runtime.uses_drafter(&prompt_ids, fusion_request),
    );
    let uses_spec = crate::core::lanes::slot_uses_spec_req(
        spec_off,
        drafter.is_some() && fusion_ready,
        host_requires_plain,
        drafter.is_some_and(|d| d.samples),
        !is_greedy,
        lp_top.is_some(),
        (host_verified || (m.lanes <= 1 && crate::engine::spec_logprobs(m.spec.family)))
            && drafter.is_some_and(|d| d.tree.is_none()),
    );
    let method = if !uses_spec {
        readout::method_label(None, !is_greedy)
    } else if is_greedy {
        m_greedy
    } else {
        m_sampled
    };
    if let Some(want) = want_method {
        if want != method {
            refuse(
                api,
                stream,
                begun.as_ref(),
                400,
                "invalid_request_error",
                &format!(
                    "method '{want}' is not available for this request: this engine runs {m_loaded} \
                     ({} requests: {method}; selectable: {})",
                    if is_greedy { "greedy" } else { "sampled" },
                    readout::selectable_methods(drafter, state.spec_off_ok(idx)).join(" "),
                ),
            );
            return;
        }
    }

    // `n` choices (chat completions; the other APIs have none, and the completion endpoints
    // refuse n > 1 when they parse the request): a count the server's bound admits
    let n_choices = match api {
        Api::Chat => match choices::requested_n(val, state.cfg.max_choices) {
            Ok(n) => n,
            Err(e) => {
                api.error(stream, 400, "invalid_request_error", &e);
                return;
            }
        },
        Api::Messages { .. } | Api::Completion { .. } | Api::Responses => 1,
    };

    let req_num = state.next_req_id.fetch_add(1, Ordering::Relaxed);
    // a round of a reply with server-side tools goes by the reply's id: the one its client saw
    // first and cancels by
    let req_id = match rounds.as_deref() {
        Some(r) => r.id.clone(),
        None => match api {
            Api::Chat => format!("chatcmpl-gaudium-{req_num}"),
            Api::Messages { .. } => format!("msg_gaudium_{req_num}"),
            Api::Completion { .. } => format!("cmpl-gaudium-{req_num}"),
            // the id the translation gave the response
            Api::Responses => val
                .get("gaudium_response_id")
                .and_then(|v| v.as_str())
                .map_or_else(|| format!("resp_gaudium_{req_num}"), str::to_string),
        },
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let max_new = budget.max_new().max(1);
    // `thinking_budget_tokens` (the Messages API's `thinking.budget_tokens`): when the reasoning
    // span reaches the budget, the family's end-of-thinking marker is written in its place and
    // the reply goes on with its answer (`core::think_budget`).
    // A budget that can not be applied is listed in `ignored` with the reason. A completion has
    // no reasoning span (its output is its text as generated): its parser already reported the
    // field as unknown.
    let think_close_ids: Vec<i32> = m.tokenizer.encode(&m.format.think_close, true);
    // (the Responses translation sets no budget: its reasoning control is `reasoning.effort`)
    let think_field = match api {
        Api::Chat | Api::Completion { .. } | Api::Responses => "thinking_budget_tokens",
        Api::Messages { .. } => "thinking.budget_tokens",
    };
    let think_budget = match val.get("thinking_budget_tokens").and_then(|v| v.as_u64()) {
        None => None,
        Some(_) if matches!(api, Api::Completion { .. }) => None,
        Some(_) if think_close_ids.is_empty() => {
            ignored.push(format!(
                "{think_field} (this model family has no end-of-thinking marker to close the reasoning with)"
            ));
            None
        }
        Some(b) => Some(ThinkBudget::new(b, max_new, think_close_ids.len() as u64)),
    };
    // The answer after a forced close is a second generation. The penalties' counts carry over
    // to it (it counts the kept reasoning and the marker as its own), but a grammar's reasoning
    // phase would not: a constrained reply is picked on the host as a penalised one is, and is
    // refused with a budget.
    let carried_refused = !crate::verified::think_penalties_ok(
        think_budget.is_some(),
        penalties.active(),
        THINK_RESUME_CARRIES_PENALTIES,
    ) || !crate::verified::think_penalties_ok(
        think_budget.is_some(),
        structured_req.is_some(),
        THINK_RESUME_CARRIES_GRAMMAR,
    );
    if carried_refused {
        let what = match &structured_req {
            Some(r) => r.label.clone(),
            None => "sampling penalties or logit_bias".to_string(),
        };
        refuse(
            api,
            stream,
            begun.as_ref(),
            400,
            "invalid_request_error",
            &format!("{think_field} can not be combined with {what} yet: send one or the other"),
        );
        return;
    }
    // the forced close writes the marker whatever the bias says: a bias that bans it is refused
    if think_budget.is_some() && think_marker_banned(&penalties.bias, &think_close_ids) {
        refuse(
            api,
            stream,
            begun.as_ref(),
            400,
            "invalid_request_error",
            &format!(
                "logit_bias bans a token of the end-of-thinking marker, which {think_field} writes when the budget is reached: lift the ban or leave the budget out"
            ),
        );
        return;
    }
    // A budgeted reply is cut and resumed as one second generation: with more than one choice,
    // each would need a think gate and a resume of its own.
    if !crate::verified::ch_think_ok(n_choices, think_budget.is_some(), THINK_RESUME_PER_CHOICE) {
        api.error(
            stream,
            400,
            "invalid_request_error",
            &format!(
                "{think_field} can not be combined with n > 1 yet: send n = 1, or leave the budget out"
            ),
        );
        return;
    }
    // The request's generations (`ch_runs`: one per sampled choice, one for all the choices of a
    // greedy request), each with a stop flag of its own; a cancel of the request stops them all.
    let runs = crate::verified::ch_runs(n_choices, is_greedy) as usize;
    let group = Arc::new(choices::ChoiceGroup::new(runs));
    // The request can be cancelled from now on (`/v1/chat/completions/control`, a DELETE or a
    // cancel of a response), while it waits for the card too: a cancelled request leaves the
    // queue and never reaches the engine. Its entry goes when this function returns. A round of
    // a reply with server-side tools is reached through the reply's entry instead, which the
    // loop holds for all its rounds (`tool_loop.rs`); a stop the parser asks for sets only this
    // generation's flag.
    let round_cancel: Option<Arc<CancelEntry>> = rounds.as_deref().map(|r| Arc::clone(&r.cancel));
    let own_cancel = round_cancel.is_none();
    // what a cancel by id, a failed write to the client and its keep-alive reach: every
    // generation of the request, through the reply's entry
    let entry: Arc<CancelEntry> = match &round_cancel {
        Some(entry) => {
            entry.attach(&group);
            Arc::clone(entry)
        }
        None => {
            let entry = CancelEntry::single(&group);
            state
                .cancels
                .lock()
                .unwrap()
                .insert(req_id.clone(), Arc::clone(&entry));
            entry
        }
    };
    batches::note_cancel(&entry);
    let fusion_request = fusion_request.cut_by(&entry.reply);
    let cancel: Arc<dyn stream_out::Cancel> = entry.clone();
    let _cancel_slot = own_cancel.then(|| CancelSlot {
        cancels: &state.cancels,
        id: &req_id,
    });
    // (an early removal of the request's own entry; a round's is the loop's)
    let release_cancel = || {
        if own_cancel {
            state.cancels.lock().unwrap().remove(&req_id);
        }
    };
    // Verified RequestGuard tracks request lifecycle transitions!
    let mut rguard = RequestGuard::new();
    fn step_request_guard(rguard: &mut RequestGuard, ev: ReqEvent, req_id: &str) {
        if let Err(e) = rguard.apply(ev) {
            eprintln!("[server] request {req_id} invalid lifecycle transition: {e:?}");
            debug_assert!(false, "request {req_id} invalid lifecycle transition: {e:?}");
        }
    }
    // A streamed request is admitted: its stream begins now, before it waits for the card (the
    // queue, a model load, a lane) and for its prefill, and a keep-alive goes out whenever a
    // heartbeat passes without a write, so no idle timeout cuts a reply that has not begun. A
    // failure from here on is an error event in the stream. (The refusals above are a status.)
    // (A later round goes on with the stream the first round began: one `message_start` and one
    // keep-alive for the whole reply, which also covers the tool calls between rounds.)
    let sink = if begun.is_some() {
        begun.clone()
    } else if stream_mode {
        match stream.try_clone() {
            Ok(c) if write_sse_headers(stream).is_ok() => Some(SseSink::new(c)),
            // the client went away
            _ => return,
        }
    } else {
        None
    };
    // (a reply with server-side tools may have begun its stream before its first round, while it
    // reached its MCP servers: its first round writes the `message_start`)
    let started = rounds.as_deref().is_some_and(|r| r.started);
    if let (Some(s), Api::Messages { .. }, false) = (&sink, api, started) {
        // the message as it begins; the client gets its blocks once the engine generates
        let _ = s.write(anthropic::Builder::message_start(&req_id, &m.id, n_prompt).as_bytes());
        if let Some(r) = rounds.as_deref_mut() {
            r.started = true;
        }
    }
    // A response's output items are built from admission on: its stream begins with
    // `response.created` and `response.in_progress`, so the client has the response's id (to
    // cancel or delete it) while it waits for the card.
    let mut resp_start = (api == Api::Responses).then(|| {
        let head = state.responses.head(&req_id).unwrap_or_default();
        responses::Builder::new(head, &req_id, &m.id, created, temperature, top_p)
    });
    if let (Some(s), Some(b)) = (&sink, resp_start.as_mut()) {
        let _ = s.write(b.start().as_bytes());
    }
    let heartbeat = Duration::from_millis(state.stream_heartbeat_ms.load(Ordering::Relaxed));
    let mut _keep_alive = None;
    let mut _client_watch = None;
    match (rounds.as_deref_mut(), &sink) {
        // the reply's own: it outlives this round (a keep-alive that stops ends its stream), and
        // a heartbeat that finds the client gone cancels the reply and the round it runs then
        (Some(r), Some(s)) if r.sink.is_none() => {
            r.sink = Some(s.clone());
            r.keep_alive = s.keep_alive(api.keep_alive_line(), heartbeat, r.cancel.clone());
        }
        (Some(_), _) => {}
        // a request's own: a heartbeat that finds the client gone stops every generation
        (None, Some(s)) => {
            _keep_alive = s.keep_alive(api.keep_alive_line(), heartbeat, Arc::clone(&cancel));
        }
        // a reply in one piece writes nothing until it is whole, so its client is watched (the
        // loop watches the client of a reply with server-side tools, over all its rounds)
        (None, None) => {
            _client_watch = stream.watch_client(heartbeat.min(conn::CLIENT_CHECK), Arc::clone(&cancel));
        }
    }
    // An error after the stream began: an error event, then the end of the stream.
    let stream_fail = |resp: &mut Option<responses::Builder>, status: u16, msg: &str| {
        if let Some(s) = &sink {
            let _ = s.write(stream_fail_events(api, resp.as_mut(), status, msg).as_bytes());
            s.end();
        }
    };
    // the fields every `request` event of this job starts with
    let req_base = |phase: &str, queued_ms: f64| {
        format!(
            "\"type\":\"request\",\"job\":{req_num},\"id\":{},\"phase\":{},\"background\":false,\
             \"method\":{},\"greedy\":{is_greedy},\"prompt_tokens\":{n_prompt},\"images\":{n_images},\
             \"max_new\":{max_new},\"queued_ms\":{queued_ms:.1}",
            jq(&req_id),
            jq(phase),
            jq(&method),
        )
    };
    // The recent-requests table holds the request as running until this handle is dropped,
    // which is when this function returns, whatever the way out.
    let _tracked = state.recent.begin(requests::RequestMeta {
        job: req_num,
        id: req_id.clone(),
        endpoint: match api {
            Api::Chat => "chat",
            Api::Messages { .. } => "messages",
            Api::Completion { native: false } => "completions",
            Api::Completion { native: true } => "completion",
            Api::Responses => "responses",
        },
        model: m.id.clone(),
        stream: stream_mode,
        created,
    });
    state.publish_request(req_num, format!("{{{}}}", req_base("queued", 0.0)));
    // Counts this request in the card queue until it holds the card; any early return leaves it.
    let mut ticket = WaitTicket::enter(state, idx);
    // A model served with lanes: the request joins the model's lane session, which takes the
    // card's turn and loads the model (`drive_lanes`). Otherwise the request takes them itself.
    let lane_mode = m.lanes > 1;
    if lane_mode && !audio.is_empty() && m.audio.is_none() {
        refuse(
            api,
            stream,
            begun.as_ref(),
            400,
            "invalid_request_error",
            "audio input is not served with --parallel lanes without an audio budget",
        );
        return;
    }
    // A loaded Direct model lends its decoder cores while it writes other replies, so the media is
    // ready when the turn comes.
    let peer = stream.try_clone().ok();
    let request_cancelled = || group.cancelled() || sink.as_ref().is_some_and(SseSink::failed);
    let nobody_waits = || request_cancelled() || peer.as_ref().is_some_and(Conn::peer_closed);
    let work = state.refused_prompts.begin(req_num, idx, lane_mode);
    let known = refused_prompts::Known {
        model: idx,
        ids: &prompt_ids,
        media: &prompt.media,
        audio: &audio,
        steer: refused_prompts::steer(steer_ask),
        body: val,
    };
    let not_again = || state.refused_prompts.knows(&known).map_or(Ok(()), |why| Err((422, why.to_string())));
    let mut early = not_again();
    if let (true, true, Some(sized)) = (early.is_ok(), device_media, &media) {
        match state.decode_beside(idx, &prompt, &prompt_ids, sized, &nobody_waits) {
            Ok(Some(pixels)) => {
                media_host_ms += pixels.host_ms;
                media = Some(pixels);
                device_media = false;
            }
            Ok(None) => {}
            Err(e) => early = Err(e),
        }
    }
    // One turn covers the model load and the generation, so no request for another model can swap the card
    // between them; a request for the model already on the card may go ahead of older ones (TurnQueue).
    // A request cancelled while it waits leaves the queue (`None`).
    // A lane session owns the turn during inference. If the media is
    // still to be decoded, take a short turn first and return it before joining lanes.
    let needs_turn = early.is_ok() && (!lane_mode || device_media);
    let mut turn = needs_turn
        .then(|| {
            state.turns.acquire_unless(
                idx,
                || state.resident_state(),
                || TurnLimits::read(state.cfg.queue_config.as_deref()),
                || group.cancelled(),
            )
        })
        .flatten();

    // Cancelled while it waited (a cancel, a DELETE of its response, the client gone, or the server
    // stops): the request ends here, without the engine.
    let end_cancelled = |resp: &mut Option<responses::Builder>, stream: &mut Conn| {
        if entry.ended_by_stop() {
            state.publish_request(
                req_num,
                format!(
                    "{{{},\"message\":{}}}",
                    req_base("error", t_arrival.elapsed().as_secs_f64() * 1e3),
                    jq(fault_exit::STOPS)
                ),
            );
            if stream_mode {
                stream_fail(resp, 503, fault_exit::STOPS);
            } else {
                api.error(stream, 503, "server_error", fault_exit::STOPS);
            }
            return;
        }
        state.publish_request(
            req_num,
            format!(
                "{{{}}}",
                req_base("cancelled", t_arrival.elapsed().as_secs_f64() * 1e3)
            ),
        );
        let client_gone = sink.as_ref().is_some_and(SseSink::failed);
        if let Some(mut b) = resp.take() {
            // the response ends as cancelled, with no output; kept unless it was deleted
            let (events, r) =
                end_response(state, &mut b, &req_id, responses::Ending::Cancelled, "null", "");
            match &sink {
                Some(s) => {
                    let _ = s.write(events.as_bytes());
                    s.end();
                }
                None => write_json(stream, 200, &r),
            }
        } else if !client_gone {
            let msg = "the request was cancelled before it started";
            match &sink {
                Some(s) => {
                    let _ = s.write(api.stream_error(409, msg).as_bytes());
                    s.end();
                }
                None => api.error(stream, 409, "cancelled", msg),
            }
        }
    };
    // (before any model load: a deleted request never swaps the card's model)
    if group.cancelled() {
        drop(turn);
        rguard.cancel();
        debug_assert!(rguard.is_terminal());
        end_cancelled(&mut resp_start, stream);
        return;
    }

    // Ensure target model is loaded on Gaudi 2 before starting generation. While the server waits
    // in the card queue, a streamed reply says where it stands (an SSE comment), and a client
    // that went away stops waiting.
    let told = std::cell::RefCell::new((Instant::now(), None::<(Option<usize>, String)>));
    let gave_up = || {
        if let (Some(cq), Some(sk)) = (&state.card, &sink) {
            let mut told = told.borrow_mut();
            let start_s = state.slot.lock().unwrap().last_warmup_s;
            let due = told.0.elapsed() >= CARD_WAIT_NOTICE;
            // a new place in line at once, a new estimate now and then
            let news = cq.waiting_text(start_s).filter(|now| match &told.1 {
                None => true,
                Some(old) => old.0 != now.0 || (due && old != now),
            });
            if let Some(now) = news {
                let line = now.1.replace(['\r', '\n'], " ");
                let _ = sk.write(format!(": {line}\n\n").as_bytes());
                *told = (Instant::now(), Some(now));
            }
        }
        nobody_waits()
    };
    if let Err((status, e)) = needs_turn
        .then(|| -> Result<(), (u16, String)> {
            let busy = |e: String| (503, e);
            if turn.is_none() {
                return Err(busy("request lost its card turn".into()));
            }
            // (while it waited, the same request may have been refused)
            not_again()?;
            state.ensure_loaded_with(idx, false, &gave_up, &request_cancelled).map_err(busy)?;
            if device_media && !request_cancelled() {
                let sized = media.as_ref().ok_or_else(|| busy("missing media sizes at admission".into()))?;
                let pixels = state.decode_on_resident(idx, &prompt, &prompt_ids, sized, &gave_up)?;
                media_host_ms += pixels.host_ms;
                media = Some(pixels);
            }
            Ok(())
        })
        .unwrap_or(early)
    {
        // a request cancelled while the server waited for the card ends as cancelled
        if entry.ended_by_stop() || state.card.is_some() && gave_up() {
            drop(turn);
            rguard.cancel();
            debug_assert!(rguard.is_terminal());
            end_cancelled(&mut resp_start, stream);
            return;
        }
        step_request_guard(&mut rguard, ReqEvent::EvReqFail, &req_id);
        state.publish_request(
            req_num,
            format!(
                "{{{},\"message\":{}}}",
                req_base("error", t_arrival.elapsed().as_secs_f64() * 1e3),
                jq(&e)
            ),
        );
        if stream_mode {
            stream_fail(&mut resp_start, status, &e);
        } else {
            stream.no_retry(status == 422);
            api.error(stream, status, if status == 503 { "unavailable_error" } else { "invalid_request_error" }, &e);
        }
        return;
    }

    if lane_mode {
        drop(turn.take());
    }
    // A half-close after sending the HTTP request still permits a reply.
    if request_cancelled() {
        drop(turn);
        rguard.cancel();
        debug_assert!(rguard.is_terminal());
        end_cancelled(&mut resp_start, stream);
        return;
    }

    let params = Qwen3GenParams {
        max_new,
        temperature,
        top_p,
        top_k,
        min_p,
        seed,
        coupled,
        draft_trunc,
        stop_on_eos,
        // Some owners check these chat terminators independently of the model IDs.
        extra_eos_ids: if stop_on_eos { m.extra_eos_ids.clone() } else { Vec::new() },
        // `cache_prompt: false` asks for a whole prefill (the reference a resumed one equals)
        cache_prompt: val
            .get("cache_prompt")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
        penalties,
        grammar,
        // `gaudium_method: "0"`: the plain K=0 decode, the drafter left out of this request
        non_speculative: spec_off,
        ..Qwen3GenParams::default()
    };
    // Each generation's own log-probability tap (the engine pushes one entry per token it
    // emits, so a tap follows one stream of tokens): the choices that read generation `r` take
    // their entries from `taps[r]` (both single-stream and in lanes).
    let taps: Vec<Option<crate::logprobs::LogprobTap>> = (0..runs)
        .map(|_| lp_top.map(crate::logprobs::LogprobTap::new))
        .collect();

    // generation `r` runs with the seed of choice `r` (a greedy request's one generation with the
    // request's seed)
    // The readouts of the features on the NIC cores (`server/insight.rs`): for a streamed
    // request that asks, on a server that offers them. They follow the reply's first generation.
    let insight_off = state.insight_off(idx);
    let insight_tap = (stream_mode && insight::asked(val, insight_off.as_deref(), &state.models[idx].id))
        .then(crate::nic::insight::InsightTap::new);
    // Steering: every generation runs with the request's own control, and the runs of one
    // generation (a reply resumed after its thinking budget) share its prompt's verdict.
    let turn_steer = turn_prefill::Steer::new(insight::steering_of(insight_off.as_deref(), &state.models[idx].id), steer_ask);
    let steer: Vec<crate::steer::Request> = (0..runs).map(|_| crate::steer::Request::new(steer_ask)).collect();
    let insight_tokens = insight::wants_tokens(insight_off.as_deref(), &state.models[idx].id);
    if insight_tap.is_some() {
        state.insight_ctx.lock().unwrap().begin(insight::Context { job: req_num, model: idx, ids: prompt_ids.clone() });
    }
    // Ghost drafts (`ghost.rs`): on a server that offers them, for a request that asks, when the
    // reply is one streamed chat choice the engine reports its launches for.
    let shows_ghosts = |reported: bool| {
        crate::verified::ghost_on(
            state.offers_ghosts(idx),
            ghost::asked(val),
            stream_mode && matches!(api, Api::Chat) && n_choices == 1 && reported,
        )
    };
    // (the lanes of a Direct model hand their steps' drafts over as events, `LaneOut::Drafts`)
    let lane_ghosts = lane_mode && shows_ghosts(state.is_direct(idx));
    let run_params = |r: usize| Qwen3GenParams {
        ghost: lane_ghosts.then(|| crate::ghost::GhostTap::new(|_| ())),
        seed: choices::choice_seed(seed, r as u64),
        logprobs: taps[r].clone(),
        insight: insight_tap.clone().filter(|_| r == 0),
        // Only models served with steering receive a steering request handle.
        steer: insight::steering_of(insight_off.as_deref(), &state.models[idx].id)
            .is_some()
            .then(|| steer[r].clone()),
        ..params.clone()
    };

    // The engine takes the request: alone (the engine out of the slot for this request), or in
    // lanes of the model's lane session (its generations queued together). Every generation, and
    // a reply resumed after its thinking budget, gives the engine the same images.
    // (every part left out: a text request)
    let turn_media = if state.cfg.turn_prefill { turn_prefill::Media::new(media.clone(), clips) } else { Default::default() };
    let tower = media.map(|md| md.into_tower_inputs()).filter(|t| !t.is_empty());
    let audio_clips = (!audio.is_empty()).then(|| audio.clone());
    let lane_training = dfusion.filter(|_| lane_mode && !spec_off)
        .and_then(|runtime| runtime.lane_capture(&prompt_ids, fusion_request));
    let mut lane_feed: Option<LaneEvents> = None;
    let mut _op = None;
    let (mut engine, hbm_bytes) = if lane_mode {
        let jobs: Vec<LaneJob> = (0..runs)
            .map(|r| LaneJob {
                id: req_num,
                prompt: prompt_ids.clone(),
                params: run_params(r),
                images: tower.clone(),
                audio: audio_clips.clone(),
                cancel: group.flag(r),
                out: Box::new(|_| {}),
            })
            .collect();
        let started = join_lanes(state, idx, jobs, Some(&group), &gave_up).and_then(|mut feed| {
            if entry.begins() {
                return Ok(feed);
            }
            // it got its lane in the moment the stop ended it: its jobs, all cancelled, leave first
            while !group.done() {
                match feed.recv() {
                    Some((_, LaneOut::Done(_))) => group.run_ended(),
                    Some(_) => {}
                    None => break,
                }
            }
            Err((String::new(), true))
        });
        let (feed, err) = match started {
            Ok(feed) => (Some(feed), None),
            Err(e) => (None, Some(e)),
        };
        if let Some((e, cancelled)) = err {
            release_cancel();
            // a request cancelled while the server waited for the card ends as cancelled
            if cancelled {
                rguard.cancel();
                debug_assert!(rguard.is_terminal());
                end_cancelled(&mut resp_start, stream);
                return;
            }
            step_request_guard(&mut rguard, ReqEvent::EvReqFail, &req_id);
            debug_assert!(rguard.is_terminal());
            state.publish_request(
                req_num,
                format!(
                    "{{{},\"message\":{}}}",
                    req_base("error", t_arrival.elapsed().as_secs_f64() * 1e3),
                    jq(&e)
                ),
            );
            if stream_mode {
                stream_fail(&mut resp_start, 503, &e);
            } else {
                api.error(stream, 503, "unavailable_error", &e);
            }
            return;
        }
        let hbm = {
            let mut s = state.slot.lock().unwrap();
            ticket.leave(&mut s);
            s.last_activity = Instant::now();
            s.hbm_bytes
        };
        state.publish_engine_event();
        step_request_guard(&mut rguard, ReqEvent::EvReqStartPrefill, &req_id);
        lane_feed = feed;
        (None, hbm)
    } else {
        // Acquire card op lock for exclusive Gaudi 2 execution.
        _op = Some(state.card_op.lock().unwrap());
        if !entry.begins() {
            release_cancel();
            rguard.cancel();
            debug_assert!(rguard.is_terminal());
            end_cancelled(&mut resp_start, stream);
            return;
        }
        {
            let mut s = state.slot.lock().unwrap();
            s.active_requests += 1;
            ticket.leave(&mut s);
            s.last_activity = Instant::now();
        }
        state.publish_engine_event();
        step_request_guard(&mut rguard, ReqEvent::EvReqStartPrefill, &req_id);

        // Take engine temporarily out of slot so status endpoints never block while generating!
        let mut s = state.slot.lock().unwrap();
        match s.engine.take() {
            Some(e) if s.resident_idx == Some(idx) => (Some(e), s.hbm_bytes),
            other => {
                s.engine = other;
                s.active_requests = s.active_requests.saturating_sub(1);
                drop(s);
                release_cancel();
                step_request_guard(&mut rguard, ReqEvent::EvReqFail, &req_id);
                debug_assert!(rguard.is_terminal());
                let msg = "model unloaded concurrently; retry request";
                state.publish_request(
                    req_num,
                    format!(
                        "{{{},\"message\":{}}}",
                        req_base("error", t_arrival.elapsed().as_secs_f64() * 1e3),
                        jq(msg)
                    ),
                );
                if stream_mode {
                    stream_fail(&mut resp_start, 503, msg);
                } else {
                    api.error(stream, 503, "unavailable_error", msg);
                }
                return;
            }
        }
    };
    // From here the engine has the request: everything before was the wait for the card (the
    // model load, or another request).
    let queued_ms = t_arrival.elapsed().as_secs_f64() * 1e3;
    state.publish_request(req_num, format!("{{{}}}", req_base("prefill", queued_ms)));

    // Each generation's text -> reasoning, content and tool calls (and the request's stop
    // strings); the choices it answers, those that read it (`ch_run_of`: greedy, one generation
    // for all of them; sampled, its own). (A completion's text passes through as generated: its
    // parser looks for no family tags.)
    struct Gen<'t> {
        decoder: StreamDecoder<'t>,
        parser: OutputParser,
        /// With `reasoning_format: "none"` and a thinking budget: a parser that reads the same
        /// text with the reasoning split off, only to tell where the reasoning span is (the
        /// reply's own parser leaves it in the content and does not track it).
        think_span: Option<OutputParser>,
        choices: Vec<usize>,
    }
    impl Gen<'_> {
        /// The text read so far leaves the reply inside its reasoning span.
        fn in_reasoning(&self) -> bool {
            self.think_span
                .as_ref()
                .map_or_else(|| self.parser.in_reasoning(), OutputParser::in_reasoning)
        }

        fn feed(&mut self, text: &str) -> Delta {
            if let Some(span) = &mut self.think_span {
                span.feed(text);
            }
            self.parser.feed(text)
        }
    }
    let n_out = n_choices as usize;
    let mut gens: Vec<Gen<'_>> = (0..runs)
        .map(|r| {
            let mut parser = OutputParser::new(
                prompt.reasoning_open,
                split_reasoning,
                prompt.tools.clone(),
                stop_seqs.clone(),
                match api {
                    Api::Completion { .. } => outparse::OutputFormat::default(),
                    _ => m.format.clone(),
                },
            );
            // a JSON answer and the rest of the caller's own message have no message header
            if structured_req.as_ref().is_some_and(|r| r.answer.is_some()) || prompt.continue_final && !prompt.reasoning_open {
                parser.begin_answer();
            }
            if prompt.single_call {
                parser.set_max_calls(1);
            }
            if !stop_on_eos {
                parser.read_past_end();
            }
            let think_span = (think_budget.is_some() && !split_reasoning).then(|| {
                let mut span = OutputParser::new(prompt.reasoning_open, true, None, Vec::new(), m.format.clone());
                if !stop_on_eos {
                    span.read_past_end();
                }
                span
            });
            Gen {
                decoder: StreamDecoder::new(&m.tokenizer),
                parser,
                think_span,
                choices: choices::choices_of(r, runs, n_out),
            }
        })
        .collect();
    let gen_choices: Vec<Vec<usize>> = gens.iter().map(|g| g.choices.clone()).collect();
    let format = &m.format;
    let mut started_decode = false;
    let tok_ref = Arc::clone(&m.tokenizer);
    let model_id = m.id.clone();
    let timings_per_token = val
        .get("timings_per_token")
        .and_then(|v| v.as_bool())
        .unwrap_or(stream_mode);
    let return_progress = val
        .get("return_progress")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // The engine's launch feed and profile block (both measured by the engine's own reporter).
    // (lanes: the engine's launch feed belongs to the whole session, not to one request)
    let live = engine
        .as_ref()
        .and_then(|e| e.live_profile())
        .filter(|h| h.is_live());
    // In a lane the engine runs on the lane session's thread: its profile block (HBM flow, step
    // split) is read through the lane hub once the session serves (`drive_lanes`), and covers
    // the whole card's launches (every busy lane's). It is taken at this reply's first token and
    // kept to its end. Only the block: the reporter's request rates mix the lanes, so a lane's
    // records carry the rates of its own lane events (`lane_launches`).
    let lane_mode = engine.is_none();
    let lane_profile: RefCell<Option<crate::live_report::ProfileHandle>> = RefCell::new(None);
    let ghost_on = if lane_mode { lane_ghosts } else { shows_ghosts(live.is_some()) };
    if ghost::asked(val) && !ghost_on {
        ignored.push(ghost::not_shown(state.offers_ghosts(idx)).into());
    }
    // one writer per choice, all on the request's one stream
    let outs: Vec<Arc<Mutex<StreamOut>>> = (0..n_out)
        .map(|c| {
            Arc::new(Mutex::new(
                StreamOut::new(
                    sink.clone(),
                    &req_id,
                    &model_id,
                    created,
                    timings_per_token,
                    return_progress,
                    n_prompt,
                    live.is_some(),
                    Arc::clone(&cancel),
                    match api {
                        Api::Chat | Api::Messages { .. } | Api::Responses => ChunkForm::Chat,
                        Api::Completion { native: false } => ChunkForm::Text,
                        Api::Completion { native: true } => ChunkForm::Native,
                    },
                )
                .with_index(c as u64)
                .with_logprobs(lp_top.is_some())
                .with_insight(insight_tap.clone().filter(|_| c == 0), req_num, insight_tokens)
                .with_ghost(ghost_on),
            ))
        })
        .collect();
    for (c, out) in outs.iter().enumerate() {
        // The chat role chunk goes out now, so a client times its request from the moment the
        // engine took it. (The Messages stream began with `message_start` at admission.)
        let mut o = out.lock().unwrap();
        match api {
            Api::Chat => {
                let init_chunk = format!(
                    "data: {{{},\"choices\":[{{\"index\":{c},\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
                    o.chunk_head(),
                );
                o.write(&init_chunk);
            }
            // (one choice: the Messages API has no `n`; a later round of a reply with
            // server-side tools goes on with the blocks of the rounds before)
            Api::Messages { show_thinking, .. } => {
                o.anth = Some(
                    rounds
                        .as_mut()
                        .and_then(|r| r.builder.take())
                        .unwrap_or_else(|| anthropic::Builder::new(show_thinking)),
                );
            }
            // an empty text chunk
            Api::Completion { .. } => {
                let init_chunk = o.text_chunk(None, "");
                o.write(&init_chunk);
            }
            // (the Responses stream began with `response.created` at admission; one choice)
            Api::Responses => o.resp = resp_start.take(),
        }
    }
    // A forced tool call's opening is already in the prompt: each parser reads it first.
    if !prompt.forced_prefix.is_empty() {
        for g in gens.iter_mut() {
            let d = g.feed(&prompt.forced_prefix);
            for &c in &g.choices {
                outs[c].lock().unwrap().add(d.clone());
            }
        }
    }

    // Ghost drafts: per generation, the bytes its decoder holds back (kept after every token)
    // and the tap the engine hands each step's drafts to. The tap reads them with a copy of the
    // decoder, so the reply's own decoder never sees a draft.
    let ghost_pending: Vec<Option<Arc<Mutex<Vec<u8>>>>> = (0..runs)
        .map(|_| ghost_on.then(|| Arc::new(Mutex::new(Vec::new()))))
        .collect();
    let ghost_taps: Vec<Option<crate::ghost::GhostTap>> = (0..runs)
        .map(|r| {
            let pending = Arc::clone(ghost_pending[r].as_ref()?);
            let tok = Arc::clone(&tok_ref);
            let writers: Vec<Arc<Mutex<StreamOut>>> =
                gen_choices[r].iter().map(|&c| Arc::clone(&outs[c])).collect();
            Some(crate::ghost::GhostTap::new(move |d| {
                let held = pending.lock().unwrap().clone();
                let pieces = ghost::pieces(&tok, &held, &d.ids);
                for o in &writers {
                    o.lock().unwrap().on_ghost(&pieces, d.width, d.before_report);
                }
            }))
        })
        .collect();
    // A generation served in a lane: its launch feed comes as lane events (`lane_launches.rs`)
    // and goes to the writers of its choices as an engine's own feed does.
    let lane_launches: RefCell<Vec<lane_launches::LaneLaunches>> =
        RefCell::new((0..runs).map(|_| lane_launches::LaneLaunches::default()).collect());
    // how long the launch feed's writers took per event (`--verbose` reports it; nothing reads
    // it): the engine's sink of a request the engine serves alone, `on_launch` of a lane's
    let feed_clock = Arc::new(Mutex::new(callback_clock::CallbackClock::default()));
    let on_launch = |r: usize, ev: &LaneOut| {
        let t0 = Instant::now();
        let launch = {
            let mut l = lane_launches.borrow_mut();
            match *ev {
                LaneOut::Drafts(ref d) => {
                    ghost_taps[r].iter().for_each(|tap| tap.emit(d));
                    None
                }
                LaneOut::Started { steps, .. } => {
                    let pf = l[r].started(steps);
                    for &c in &gen_choices[r] {
                        outs[c].lock().unwrap().set_feed(steps);
                    }
                    pf
                }
                LaneOut::PromptCached(cached) => l[r].prompt_cached(cached),
                LaneOut::PromptRead { rows, cached } => l[r].prompt_read(rows, cached),
                LaneOut::Token(_) => l[r].token(),
                LaneOut::Step {
                    emitted,
                    drafted,
                    accepted,
                } => l[r].step(emitted, drafted, accepted),
                LaneOut::Done(_) => None,
            }
        };
        if let Some(launch) = launch {
            for &c in &gen_choices[r] {
                outs[c].lock().unwrap().on_event(&launch);
            }
        }
        feed_clock.lock().unwrap().record(t0.elapsed());
    };
    let mut last_live_pub = Instant::now();
    let mut lane_done: Option<Box<LaneDone>> = None;
    // The thinking budget's gate, which every generated token passes first (one choice:
    // `ch_think_ok`); each generation's tokens as kept (a reply resumed after a forced end of
    // thinking is prompted with them); whether the client cancelled before a cut.
    let think = RefCell::new(think_budget);
    let think_cut: Cell<Option<ThinkStep>> = Cell::new(None);
    // the prompt of the answer behind a cut: the engine has seen that one last
    let given: RefCell<Option<Vec<i32>>> = RefCell::new(None);
    let client_cancelled = Cell::new(false);
    let kept: RefCell<Vec<Vec<i32>>> = RefCell::new(vec![Vec::new(); runs]);
    // The repetition guard of each generation (`loop_guard.rs`; `None`: not watched). It reads
    // the tokens as they are kept, so every decode method and lane is cut at the same token.
    let guards: RefCell<Vec<Option<loop_guard::Guard>>> =
        RefCell::new((0..runs).map(|_| loop_guard::Guard::begin(loop_cfg)).collect());
    let loop_cut = |r: usize| guards.borrow()[r].as_ref().and_then(loop_guard::Guard::cut);
    // each generation's characters of output text before its next token (a text completion's
    // `text_offset`)
    let mut lp_chars: Vec<u64> = vec![0; runs];
    // how long the callback below took per token (`--verbose` reports it; nothing reads it)
    let mut callback_clock = callback_clock::CallbackClock::default();
    let reports: Vec<Result<crate::engine::GenReport, String>> = {
        let mut token_out = |r: usize, tok_id: i32| {
            let g = &mut gens[r];
            // The token's log-probability entry: the engine pushed it on this generation's own
            // tap before the token. It is taken for every token handed over, kept or dropped, so
            // the tap stays in step.
            let mut lp_read = taps[r].as_ref().map(|tap| tap.pop());
            // a token that arrives after the repetition guard's cut is not part of the reply:
            // the thinking budget does not count it, and the guard drops it below
            let loop_cut_before = guards.borrow()[r].as_ref().is_some_and(loop_guard::Guard::is_cut);
            let mut forced = false;
            let mut toks: &[i32] = std::slice::from_ref(&tok_id);
            if let Some(tb) = think
                .borrow_mut()
                .as_mut()
                .filter(|_| !g.parser.stopped() && !loop_cut_before)
            {
                // the rest of the launch after a cut is dropped
                if think_cut.get().is_some() {
                    return;
                }
                match tb.step(g.in_reasoning()) {
                    ThinkStep::Keep => {}
                    step @ (ThinkStep::Close | ThinkStep::End) => {
                        // The engine stops this generation; what runs next runs under a fresh
                        // flag, which a cancel of the request reaches like the old one.
                        think_cut.set(Some(step));
                        let marker = if step == ThinkStep::Close { think_close_ids.len() } else { 0 };
                        outs[0].lock().unwrap().cut_thinking(marker as u64);
                        // the readouts of this run end with the tokens kept so far: the rest of
                        // the step's rows are of tokens that are dropped here
                        if let Some(t) = insight_tap.as_ref().filter(|_| r == 0) {
                            t.cut_run(kept.borrow()[r].len() as u64);
                        }
                        let (_fresh, cancelled) = group.renew(r);
                        client_cancelled.set(cancelled);
                        if step == ThinkStep::End {
                            return;
                        }
                        // the marker goes in as if generated (no draw picked it: its
                        // log-probability entries report it as forced)
                        toks = &think_close_ids;
                        forced = true;
                    }
                }
            }
            for &tok_id in toks {
                // TODO(rusty-bends-overhaul): keep through the token completing a stop or
                // tool call, then discard the rest of this launch, including forced pieces.
                // The logprobs tap above still consumes one entry per engine token.
                if g.parser.stopped() {
                    break;
                }
                // a token the launch delivers after the client cancelled is not read either: the
                // cancel ends the reply, not a repeat in the launch's tail (#351)
                let take = guards.borrow_mut()[r]
                    .as_mut()
                    .map(|x| x.token(tok_id, g.parser.stopped() || group.cancelled()));
                if take == Some(loop_guard::Take::Dropped) {
                    break;
                }
                kept.borrow_mut()[r].push(tok_id);
                // the token that trips a run is the reply's last: the generation ends here, as
                // it does at a stop string
                if take == Some(loop_guard::Take::Last) {
                    group.flag(r).store(true, Ordering::Relaxed);
                    // the readouts of this run end with it: the rest of the step's rows are of
                    // tokens that are dropped
                    if let Some(t) = insight_tap.as_ref().filter(|_| r == 0) {
                        t.cut_run(kept.borrow()[r].len() as u64);
                    }
                }
                let piece = if tok_ref.is_special(tok_id) {
                    // a special token is text only when it is part of the family's tags
                    let text = String::from_utf8_lossy(tok_ref.token_bytes(tok_id)).into_owned();
                    if format.is_marker_piece(&text) {
                        g.decoder.flush() + &text
                    } else {
                        String::new()
                    }
                } else {
                    g.decoder.push(tok_id)
                };
                if let Some(held) = &ghost_pending[r] {
                    let mut h = held.lock().unwrap();
                    h.clear();
                    h.extend_from_slice(g.decoder.pending());
                }
                let delta = if piece.is_empty() {
                    Delta::default()
                } else {
                    g.feed(&piece)
                };
                // a stop string, or the call limit: this generation ends here
                if g.parser.stopped() {
                    group.flag(r).store(true, Ordering::Relaxed);
                    if let Some(t) = insight_tap.as_ref().filter(|_| r == 0) {
                        t.cut_run(kept.borrow()[r].len() as u64);
                    }
                }
                let lp_entry = taps[r].as_ref().map(|_| {
                    let src = if forced {
                        LpSrc::Forced
                    } else {
                        LpSrc::Read(lp_read.take().flatten())
                    };
                    logprob_entry(api, &tok_ref, tok_id, src, lp_chars[r])
                });
                lp_chars[r] += piece.chars().count() as u64;
                let mut timings = None;
                let mut seen = 0;
                for &c in &g.choices {
                    let mut o = outs[c].lock().unwrap();
                    if let Some(e) = &lp_entry {
                        o.push_logprob(e.clone());
                    }
                    o.insight_token(tok_ref.token_bytes(tok_id));
                    o.push_token(delta.clone());
                    if timings.is_none() {
                        timings = Some(o.timings());
                        seen = o.seen_tokens();
                    }
                }
                if !started_decode {
                    started_decode = true;
                    step_request_guard(&mut rguard, ReqEvent::EvReqPrefillDone, &req_id);
                    state.publish_request(
                        req_num,
                        format!(
                            "{{{},\"timings\":{}}}",
                            req_base("decode", queued_ms),
                            timings.unwrap_or_default().json()
                        ),
                    );
                }
                if lane_mode && lane_profile.borrow().is_none() {
                    *lane_profile.borrow_mut() = state.lanes.profile(idx);
                }
                let now = Instant::now();
                if seen >= 3 && now.duration_since(last_live_pub).as_millis() >= 400 {
                    last_live_pub = now;
                    let rec = if let Some(h) = &live {
                        Some(readout::live_record_json(
                            "decode",
                            &method,
                            h.request_rates().as_ref(),
                            hbm_bytes,
                            h.snapshot().as_deref(),
                        ))
                    } else if lane_mode {
                        let prof = lane_profile.borrow().as_ref().and_then(|h| h.snapshot());
                        let sum = lane_launches.borrow()[r].rates(n_prompt);
                        Some(readout::live_record_json(
                            "decode",
                            &method,
                            sum.as_ref(),
                            hbm_bytes,
                            prof.as_deref(),
                        ))
                    } else {
                        None
                    };
                    if let Some(rec) = rec {
                        let msg = format!(
                            "{{\"type\":\"live\",\"job\":{req_num},\"source\":\"engine\",\"record\":{rec}}}"
                        );
                        state.slot.lock().unwrap().last_live_json = Some(msg.clone());
                        state.hub.publish(msg);
                    }
                }
            }
        };
        let mut on_token = |r: usize, tok_id: i32| {
            let t0 = Instant::now();
            token_out(r, tok_id);
            callback_clock.record(t0.elapsed());
        };
        // One generation `r` on the engine, or in a lane (it joins the lane session here),
        // under the generation's current flag; a lane's end comes with it.
        let mut generate = |r: usize,
                            prompt: &[i32],
                            params: &Qwen3GenParams,
                            images: Option<Vec<crate::vision::PreparedImage>>,
                            on_token: &mut dyn FnMut(usize, i32)|
         -> (
            Result<crate::engine::GenReport, String>,
            Option<Box<LaneDone>>,
        ) {
            let flag = group.flag(r);
            match engine.as_mut() {
                Some(engine) => {
                    // the launch feed goes to the writers of this generation's choices
                    if let Some(h) = &live {
                        let sink_outs: Vec<Arc<Mutex<StreamOut>>> =
                            gen_choices[r].iter().map(|&c| Arc::clone(&outs[c])).collect();
                        let sink_clock = Arc::clone(&feed_clock);
                        h.set_launch_sink(Some(Box::new(move |ev| {
                            let t0 = Instant::now();
                            for o in &sink_outs {
                                o.lock().unwrap().on_event(ev);
                            }
                            sink_clock.lock().unwrap().record(t0.elapsed());
                        })));
                    }
                    // The request's tower inputs go to the engine first; it runs the tower
                    // inside its prefill.
                    let images_set = match images {
                        Some(v) => engine.set_request_images(v),
                        None => Ok(()),
                    }
                    .and_then(|()| engine.set_request_audio(audio.clone()));
                    // a generation with ghost drafts hands its steps' drafts to its tap
                    let with_ghost;
                    let params = match &ghost_taps[r] {
                        Some(tap) => {
                            with_ghost = Qwen3GenParams {
                                ghost: Some(tap.clone()),
                                ..params.clone()
                            };
                            &with_ghost
                        }
                        None => params,
                    };
                    let rep = images_set.and_then(|()| {
                        crate::dfusion::generate_request(
                            dfusion, engine.as_mut(), prompt, params,
                            fusion_request, Some(&flag), &mut |t| on_token(r, t),
                        )
                    });
                    engine.release_vision_embeddings();
                    (rep, None)
                }
                None => {
                    // a lane: tokens and the end come from the lane session
                    let job = LaneJob {
                        id: req_num,
                        prompt: prompt.to_vec(),
                        params: params.clone(),
                        images,
                        audio: (!audio.is_empty()).then(|| audio.clone()),
                        cancel: flag,
                        out: Box::new(|_| {}),
                    };
                    let mut feed = match join_lanes(state, idx, vec![job], None, &|| false) {
                        Ok(f) => f,
                        Err((e, _)) => return (Err(e), None),
                    };
                    loop {
                        match feed.recv() {
                            Some((_, ev @ LaneOut::Token(t))) => {
                                on_token(r, t);
                                on_launch(r, &ev);
                            }
                            Some(
                                (_, ev @ (LaneOut::Started { .. } | LaneOut::PromptCached(_) | LaneOut::PromptRead { .. } | LaneOut::Drafts(_) | LaneOut::Step { .. })),
                            ) => {
                                on_launch(r, &ev)
                            }
                            Some((_, LaneOut::Done(mut d))) => {
                                let rep = std::mem::replace(&mut d.report, Err(String::new()));
                                break (rep, Some(d));
                            }
                            None => break (Err("the lane session ended".to_string()), None),
                        }
                    }
                }
            }
        };
        let mut reports: Vec<Option<Result<crate::engine::GenReport, String>>> =
            (0..runs).map(|_| None).collect();
        match lane_feed.take() {
            // lanes: the generations already joined; their tokens and ends come tagged by
            // generation, and the request goes on once every one delivered its end
            Some(mut feed) => {
                while !group.done() {
                    match feed.recv() {
                        Some((r, ev @ LaneOut::Token(t))) => {
                            on_token(r, t);
                            on_launch(r, &ev);
                        }
                        Some(
                            (r, ev @ (LaneOut::Started { .. } | LaneOut::PromptCached(_) | LaneOut::PromptRead { .. } | LaneOut::Drafts(_) | LaneOut::Step { .. })),
                        ) => {
                            on_launch(r, &ev)
                        }
                        Some((r, LaneOut::Done(mut d))) => {
                            reports[r] = Some(std::mem::replace(&mut d.report, Err(String::new())));
                            lane_done = Some(d);
                            group.run_ended();
                        }
                        None => break,
                    }
                }
            }
            // one generation after the other in the one lane: each later one resumes from the
            // position the engine's prefix table kept for the prompt
            None => {
                for (r, report) in reports.iter_mut().enumerate() {
                    let (rep, _) = generate(r, &prompt_ids, &run_params(r), tower.clone(), &mut on_token);
                    *report = Some(rep);
                    group.run_ended();
                }
            }
        }
        let mut reports: Vec<Result<crate::engine::GenReport, String>> = reports
            .into_iter()
            .map(|r| r.unwrap_or_else(|| Err("the lane session ended".to_string())))
            .collect();
        // A forced end of thinking with room left (one choice, `ch_think_ok`): the reply resumes
        // from the prompt, the tokens kept and the marker, with what is left of its token budget.
        if think.borrow().is_some() {
            let first = std::mem::replace(&mut reports[0], Err(String::new()));
            let resume = match (&first, think_cut.get()) {
                // (a reply the repetition guard cut does not go on)
                (Ok(_), Some(ThinkStep::Close)) if !client_cancelled.get() && loop_cut(0).is_none() => think
                    .borrow()
                    .as_ref()
                    .map(ThinkBudget::remaining)
                    .filter(|&r| r > 0),
                _ => None,
            };
            let joined = match (first, resume) {
                (Ok(rep1), Some(room)) => {
                    // (every entry of the first generation was taken with its token)
                    if let Some(tap) = taps[0].as_ref() {
                        while tap.pop().is_some() {}
                    }
                    let prompt2: Vec<i32> = prompt_ids
                        .iter()
                        .chain(kept.borrow()[0].iter())
                        .copied()
                        .collect();
                    // the answer's penalties count the kept reasoning and the marker as its own
                    let params2 = Qwen3GenParams {
                        max_new: room,
                        pen_carried: kept.borrow()[0].clone(),
                        ..run_params(0)
                    };
                    think_cut.set(None);
                    outs[0].lock().unwrap().resume_thinking(!lane_mode);
                    given.replace(Some(prompt2.clone()));
                    if lane_mode {
                        lane_launches.borrow_mut()[0].resume_after_cut(kept.borrow()[0].len() as u64);
                    }
                    // the readouts of the resumed run number its tokens after the kept ones
                    if let Some(t) = params2.insight.as_ref() {
                        t.set_base(kept.borrow()[0].len() as u64);
                    }
                    let (rep2, done2) =
                        generate(0, &prompt2, &params2, tower.clone(), &mut on_token);
                    if done2.is_some() {
                        lane_done = done2;
                    }
                    rep2.map(|rep2| resumed_report(rep1, rep2))
                }
                (r, _) => r,
            };
            // a reply the thinking budget cut reports the tokens it kept, and ends at its length
            reports[0] = joined.map(|mut rep| {
                if think_cut.get().is_some() || resume.is_some() {
                    // the rest of a launch past the cut was dropped: the rates count the kept
                    // tokens
                    rep.generated_tokens = kept.borrow()[0].clone();
                    set_token_rates(&mut rep);
                }
                if think_cut.get().is_some() {
                    rep.stopped_by_eos = false;
                    rep.stopped_by_cancel = client_cancelled.get();
                }
                rep
            });
        }
        // The parser and repetition guard can both stop inside a multi-token launch.
        // Return and bill only the prefix the same single-token decoder would have seen.
        for (r, report) in reports.iter_mut().enumerate() {
            if !gens[r].parser.stopped() && loop_cut(r).is_none() {
                continue;
            }
            if let Ok(rep) = report {
                rep.generated_tokens = kept.borrow()[r].clone();
                set_token_rates(rep);
            }
        }
        reports
    };
    if let Some(training) = lane_training {
        training.finish(&prompt_ids, &reports);
    }
    for r in 0..runs {
        if let Some(cut) = loop_cut(r) {
            eprintln!(
                "[server] request {req_num} ({req_id}): the repetition guard cut generation {r} at reply token {}: its last {} tokens repeated a {}-token passage ({}; {})",
                cut.at,
                cut.run + cut.period,
                cut.period,
                loop_guard::FLAG,
                loop_cfg.describe()
            );
        }
    }
    if state.cfg.verbose {
        // a lane's tokens reach the callback through the lane's channel, on this thread
        let thread = if engine.is_some() {
            "engine thread"
        } else {
            "request thread (lane)"
        };
        if let Some(line) = callback_clock.line("token callback", thread) {
            eprintln!("[server] request {req_num} ({req_id}): {line}");
        }
        if let Some(line) = feed_clock.lock().unwrap().line("launch feed", thread) {
            eprintln!("[server] request {req_num} ({req_id}): {line}");
        }
    }
    if let Some(h) = &live {
        h.set_launch_sink(None);
    }
    // the tower's own timings of this request (kept apart from the decoder's prefill)
    let (vision_report, prefix_stats, host_tier) = match (engine.as_ref(), lane_done.as_ref()) {
        (Some(e), _) => (
            e.last_vision_report().filter(|_| n_images > 0),
            e.prefix_stats(),
            e.host_tier_facts(),
        ),
        (None, Some(d)) => (
            d.vision.clone().filter(|_| n_images > 0),
            d.prefix,
            d.host_tier,
        ),
        (None, None) => (None, None, None),
    };

    // (before the card can read ahead again)
    let reused = reports.first().and_then(|r| r.as_ref().ok()).map_or(0, |r| r.reused_tokens);
    let turn_ran = state.turn.ran(idx, m.lanes, &prompt_ids, reused, &turn_steer, steer[0].steered());
    if let Some(engine) = engine.take() {
        if engine.is_poisoned() {
            let why = reports
                .iter()
                .find_map(|r| r.as_ref().err().cloned())
                .unwrap_or_else(|| "engine stream drain failed; engine discarded".to_string());
            let full_why = state.dispose_poisoned_engine(engine, why, true);
            drop(_op.take());
            eprintln!(
                "[server] engine '{}' poisoned during request: {full_why}",
                state.models[idx].id
            );
            state.publish_engine_event();
        } else {
            // Return engine cleanly to slot & decrement active counter!
            let mut s = state.slot.lock().unwrap();
            s.engine = Some(engine);
            s.prefix = prefix_stats;
            s.host_tier = host_tier;
            // once this connection is closed, the engine gets its idle time (`AppState::idle_work`)
            s.idle_due = state.host_cache.is_some();
            s.active_requests = s.active_requests.saturating_sub(1);
            s.last_activity = Instant::now();
            drop(s);
            drop(_op.take());
        }
    } else {
        let mut s = state.slot.lock().unwrap();
        if prefix_stats.is_some() {
            s.prefix = prefix_stats;
        }
        s.last_activity = Instant::now();
    }
    drop(turn);
    release_cancel();

    // Flush each decoder's and parser's tail, after any output the last launch left unwritten
    for g in gens.iter_mut() {
        let tail = g.decoder.flush();
        let mut tail_delta = g.parser.feed(&tail);
        tail_delta.append(g.parser.finish());
        for &c in &g.choices {
            outs[c].lock().unwrap().add(tail_delta.clone());
        }
    }
    let (builder, mut resp_builder, first_token_ms) = {
        let mut o = outs[0].lock().unwrap();
        (o.anth.take(), o.resp.take(), o.first_token_ms())
    };

    // How the request ends: a generation that failed fails the request (`ch_end`).
    let failed: Vec<&String> = reports.iter().filter_map(|r| r.as_ref().err()).collect();
    if !crate::verified::ch_end_ok(crate::verified::ch_end(failed.len() as u64)) {
        use crate::engine::direct_close;
        let e = direct_close::telling(&failed).cloned().unwrap_or_default();
        if direct_close::tells_broken_scores(&e) && !direct_close::tells_of_another(&e) {
            let how = refused_prompts::How {
                last: refused_prompts::own_rows(&prompt_ids, val, |ids| m.tokenizer.decode(ids, false)),
                step: direct_close::refused_rows(&e),
                replied: first_token_ms.is_some(),
                fixed: is_greedy || seed_named,
                own: direct_close::tells_own_scores(&e),
                doubt: direct_close::tells_of_doubt(&e),
            };
            state.refused_prompts.note(&work, &known, how);
        }
        step_request_guard(&mut rguard, ReqEvent::EvReqFail, &req_id);
        debug_assert!(rguard.is_terminal());
        state.publish_request(
            req_num,
            format!(
                "{{{},\"message\":{}}}",
                req_base("error", queued_ms),
                jq(&e)
            ),
        );
        if stream_mode {
            // a response that began ends as failed, in its own sequence (after the events
            // its output already built)
            let mut out = outs[0].lock().unwrap();
            let mut events = String::new();
            if resp_builder.is_some() {
                events.push_str(&out.take_held());
            }
            events.push_str(&stream_fail_events(api, resp_builder.as_mut(), 500, &e));
            out.write(&events);
            if let Some(s) = &sink {
                s.end();
            }
        } else {
            stream.no_retry(direct_close::costs_a_load(&e));
            api.error(stream, 500, "server_error", &e);
        }
        return;
    }
    let reports: Vec<crate::engine::GenReport> =
        reports.into_iter().map(|r| r.unwrap_or_default()).collect();

    // How each generation ended and what the client is told: the verified selection.
    let ends: Vec<(GenEnd, bool, bool)> = gens
        .iter()
        .zip(&reports)
        .enumerate()
        .map(|(r, (g, rep))| {
            let has_calls = !g.parser.tool_calls().is_empty();
            let stop_string = !g.parser.matched_stop().is_empty();
            // a call the parser closed at the end (cut by the length limit or a cancel) never
            // counts as the call limit
            let end = generation_end(
                loop_cut(r).is_some(),
                stop_string,
                g.parser.stopped(),
                g.parser.repaired(),
                rep.stopped_by_eos,
                rep.stopped_by_cancel,
            );
            (end, has_calls, stop_string)
        })
        .collect();
    // the request's lifecycle follows its first generation
    let (end, has_calls, stop_string) = ends[0];
    match end {
        GenEnd::GeCancelled => {
            rguard.cancel();
        }
        GenEnd::GeLength => {
            step_request_guard(&mut rguard, ReqEvent::EvReqFinishLength, &req_id);
        }
        GenEnd::GeEos | GenEnd::GeStopString | GenEnd::GeCallLimit => {
            if !started_decode {
                step_request_guard(&mut rguard, ReqEvent::EvReqPrefillDone, &req_id);
            }
            step_request_guard(&mut rguard, ReqEvent::EvReqFinishStop, &req_id);
        }
    }
    debug_assert!(rguard.is_terminal());
    let rep = &reports[0];
    let parser = &gens[0].parser;
    let finish_reason = finish_reason_name(end, has_calls);
    // the readout's phases are stop / length / cancelled
    let phase = if has_calls && end != GenEnd::GeCancelled {
        "stop"
    } else {
        finish_reason
    };
    let n_gen = rep.generated_tokens.len() as u64;
    if insight_tap.is_some() {
        state.insight_ctx.lock().unwrap().extend(req_num, &rep.generated_tokens);
    }
    // The reply's launches as its feed reported them: the engine's reporter, or (a lane) the
    // lane's launch events of the first generation.
    let mut lane_summary = lane_launches.borrow()[0].summary(rep);
    let mut summary = live
        .as_ref()
        .and_then(|h| h.request_summary())
        .or_else(|| lane_summary.clone());
    // A reply that ended inside its decode (a stop string, the call limit, the repetition guard)
    // counts its steps up to its last kept token, whatever ran after it (#351).
    let ended_inside = parser.stopped() || loop_cut(0).is_some();
    let decode_kept = n_gen.saturating_sub(1);
    let keep = |s: Option<&mut crate::live_report::RequestSummary>| {
        ended_inside && s.is_some_and(|s| readout::keep_launches(s, decode_kept))
    };
    let (lane_covers, summary_covers) = (keep(lane_summary.as_mut()), keep(summary.as_mut()));
    // Launches: the engine's report; an engine whose report carries none is taken at its
    // launch feed; with neither, the count is unknown and left out. A lane's report counts the
    // lane's steps, its feed the launches that committed tokens of the reply (the `aseq`
    // digits): the feed's count goes with the digits.
    let launches = if let Some(s) = lane_summary.as_ref().filter(|_| n_gen > 1) {
        Some(s.launches)
    } else if rep.launches > 0 || n_gen <= 1 {
        Some(rep.launches)
    } else {
        summary.as_ref().map(|s| s.launches)
    };
    // the steps of a reply that ended inside its decode: its kept log's, or (no log covers it)
    // at most one per kept decode token
    let lane_path = lane_summary.is_some() && n_gen > 1;
    let launches = match (ended_inside, lane_path) {
        (false, _) => launches,
        (true, true) if lane_covers => lane_summary.as_ref().map(|s| s.launches),
        (true, false) if summary_covers => summary.as_ref().map(|s| s.launches),
        (true, _) => launches.map(|l| l.min(decode_kept)),
    };
    let timings = Timings {
        prompt_ms: rep.ttft_ms,
        predicted_n: n_gen,
        predicted_ms: rep.decode_ms,
        launches,
        draft_n: rep.drafted,
        draft_n_accepted: rep.draft_accepted,
        shortlist_rows: rep.shortlist_rows,
        full_rows: rep.full_rows,
        // the prompt as reused + prefilled rows
        ..Timings::of_prompt(rep.prompt_tokens as u64, rep.reused_tokens)
    };
    let timings_json = timings.json();

    let profile = live.as_ref().and_then(|h| h.final_snapshot()).or_else(|| {
        // a lane: the card's block as of this reply's end (the reader taken at its first token)
        lane_profile
            .borrow_mut()
            .take()
            .or_else(|| lane_mode.then(|| state.lanes.profile(idx)).flatten())
            .and_then(|h| h.final_snapshot())
    });
    let final_live = format!(
        "{{\"type\":\"live\",\"job\":{req_num},\"final\":true,\"source\":\"engine\",\"record\":{}}}",
        readout::live_record_json(
            "decode",
            &method,
            summary.as_ref(),
            hbm_bytes,
            profile.as_deref(),
        )
    );
    state.slot.lock().unwrap().last_live_json = Some(final_live.clone());
    state.hub.publish(final_live);

    // The generation each choice reads, and what it generated (a greedy request's choices are
    // copies of its one generation, and count as the tokens they return).
    let gen_of = |c: usize| choices::run_of(c, runs);
    let per_run: Vec<u64> = reports
        .iter()
        .map(|r| r.generated_tokens.len() as u64)
        .collect();
    let completion = choices::completion_tokens(&per_run, n_out);
    // usage: the prompt once, the completions of every choice
    let usage = format!(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{completion},\"total_tokens\":{},\
         \"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
        rep.prompt_tokens,
        rep.prompt_tokens as u64 + completion,
        timings.cache_n,
    );
    let seed_json = |s: u64| {
        if is_greedy {
            "null".to_string()
        } else {
            s.to_string()
        }
    };
    let return_tokens = val.get("gaudium_return_tokens").and_then(|v| v.as_bool()) == Some(true);
    // The request's details. Times: `queued_ms` request received -> the engine took it
    // (model load, other requests); `reset_ms` the engine took it -> its prefill began
    // (per-request state reset); `prefill_ms` the engine's own prefill clock up to the
    // first token; `ttft_ms` the engine took it -> first token (reset + prefill).
    let mut details = format!(
        "{{\"method\":{},\"engine_method\":{},\"prefill_ms\":{:.2},\"decode_loop_ms\":{:.2},\
         \"queued_ms\":{queued_ms:.2}",
        jq(&method),
        jq(&rep.method),
        rep.ttft_ms,
        rep.decode_ms,
    );
    if let Some(t) = first_token_ms {
        details.push_str(&format!(
            ",\"ttft_ms\":{t:.2},\"reset_ms\":{:.2}",
            (t - rep.ttft_ms).max(0.0)
        ));
    }
    if let Some(l) = launches {
        details.push_str(&format!(",\"steps\":{l}"));
        if l > 0 {
            details.push_str(&format!(
                ",\"ms_per_step\":{:.3},\"tok_per_step\":{:.3},\"decode_tok_s\":{:.2}",
                rep.decode_ms / l as f64,
                n_gen.saturating_sub(1) as f64 / l as f64,
                rep.decode_tok_s,
            ));
        }
    }
    // A forced marker and the second prefill cannot be encoded as ordinary
    // decode launches. Never present the last generation's log as the full reply.
    let cut = think_cut.get().is_some() || think.borrow().as_ref().is_some_and(ThinkBudget::forced);
    if let Some(sum) = summary.as_ref().filter(|s| !cut && !s.log.is_empty()) {
        details.push_str(&format!(",\"aseq\":{}", jq(&readout::aseq(&sum.log))));
    }
    if let Some(sec) = readout::spec_section_json(&timings) {
        details.push_str(&format!(",\"spec\":{sec}"));
    }
    if has_calls {
        details.push_str(&format!(",\"tool_calls\":{}", parser.tool_calls().len()));
    }
    // the thinking budget: the reasoning cap, the reasoning tokens kept, and whether the
    // end of thinking was forced
    if let Some(tb) = think.borrow().as_ref() {
        details.push_str(&format!(
            ",\"thinking\":{{\"cap\":{},\"reasoning_tokens\":{},\"forced_close\":{}}}",
            tb.cap(),
            tb.kept(),
            tb.forced()
        ));
    }
    // prefix reuse: rows taken over from the previous request, and how many rows of
    // the prompt equal the one the engine held (a resume point lies below that)
    if prefix_stats.is_some_and(|p| p.slots > 0) {
        // `tier`: where the reused rows came from (device, host, or prefilled: none
        // were reused); `host`: what the host-RAM tier copied for this request
        details.push_str(&format!(
            ",\"prefix\":{{\"hit\":{},\"reused_tokens\":{},\"common_tokens\":{},\"tier\":\"{}\"",
            timings.cache_n > 0,
            timings.cache_n,
            rep.prefix_common,
            readout::tier_name(rep.host_tier.as_ref(), timings.cache_n),
        ));
        if let Some(t) = rep.host_tier.as_ref() {
            details.push_str(&format!(",\"host\":{}", readout::tier_json(t)));
        }
        // `park`: what prefix parking copied on the card for this request
        if let Some(p) = rep.park.as_ref() {
            details.push_str(&format!(",\"park\":{}", readout::park_json(p)));
        }
        details.push('}');
    }
    if n_images > 0 {
        details.push_str(&format!(
            ",\"vision\":{}",
            readout::vision_section_json(
                &media_counts,
                media_host_ms,
                vision_report.as_ref(),
                rep.ttft_ms,
            )
        ));
    }
    // the reply is not whole (with several choices: at least one is not), and who cut it
    if ends.iter().any(|e| e.0 == GenEnd::GeCancelled) {
        details.push_str(&format!(",\"cut\":\"{}\"", entry.cut_by()));
    }
    // the repetition guard cut the reply: where, and at which period
    if let Some(cut) = loop_cut(0) {
        details.push_str(&format!(",\"loop_guard\":{}", cut.json()));
    }
    // `gaudium_return_tokens`: the generated token ids (exactness checks between runs)
    if return_tokens {
        details.push_str(&format!(",\"tokens\":{}", ids_json(&rep.generated_tokens)));
    }
    if n_out > 1 {
        // every choice: its seed (choice `i` equals the request sent alone with that seed and
        // n = 1), what it generated and how it ended, and the prompt rows its generation took
        // over (from the lane that prefilled the prompt, or the position the lane kept)
        let per: Vec<String> = (0..n_out)
            .map(|c| {
                let r = gen_of(c);
                let (e, calls, _) = ends[r];
                let g = &reports[r];
                let mut s = format!(
                    "{{\"index\":{c},\"seed\":{},\"completion_tokens\":{},\"finish_reason\":{},\
                     \"prompt_ms\":{:.2},\"reused_tokens\":{},\"decode_tok_s\":{:.2}",
                    seed_json(choices::choice_seed(seed, r as u64)),
                    g.generated_tokens.len(),
                    jq(finish_reason_name(e, calls)),
                    g.ttft_ms,
                    g.reused_tokens,
                    g.decode_tok_s,
                );
                if g.drafted > 0 {
                    s.push_str(&format!(
                        ",\"draft_n\":{},\"draft_n_accepted\":{}",
                        g.drafted, g.draft_accepted
                    ));
                }
                if let Some(cut) = loop_cut(r) {
                    s.push_str(&format!(",\"loop_guard\":{}", cut.json()));
                }
                if return_tokens {
                    s.push_str(&format!(",\"tokens\":{}", ids_json(&g.generated_tokens)));
                }
                s.push('}');
                s
            })
            .collect();
        details.push_str(&format!(
            ",\"n\":{n_out},\"generations\":{runs},\"choices\":[{}]",
            per.join(",")
        ));
    }
    if !ignored.is_empty() {
        details.push_str(&format!(
            ",\"ignored\":[{}]",
            ignored.iter().map(|i| jq(i)).collect::<Vec<_>>().join(",")
        ));
    }
    details.push_str(&format!(
        ",\"sampling\":{{\"greedy\":{is_greedy},\"temperature\":{temperature:.3},\"top_k\":{top_k},\
         \"top_p\":{top_p:.3},\"min_p\":{min_p:.3},\"seed\":{}}}}}",
        seed_json(seed)
    ));
    state.publish_request(
        req_num,
        format!(
            "{{{},\"timings\":{timings_json},\"details\":{details}}}",
            req_base(phase, queued_ms)
        ),
    );

    // the next turn's opening (`--turn-prefill`): a reply of one choice on a chat-shaped API whose
    // turns the client sends (not a round of the server's own tool loop)
    let turn_offer = n_out == 1
        && rounds.is_none()
        && !matches!(api, Api::Completion { .. });
    if api == Api::Responses {
        // (one choice: the Responses API has no `n`)
        let mut out = outs[0].lock().unwrap();
        let pending = out.take_pending();
        let mut b = resp_builder.unwrap_or_else(|| {
            responses::Builder::new(
                state.responses.head(&req_id).unwrap_or_default(),
                &req_id,
                &model_id,
                created,
                temperature,
                top_p,
            )
        });
        let ending = match end {
            GenEnd::GeCancelled => responses::Ending::Cancelled,
            GenEnd::GeLength => responses::Ending::Incomplete,
            GenEnd::GeEos | GenEnd::GeStopString | GenEnd::GeCallLimit => {
                responses::Ending::Completed
            }
        };
        // reasoning tokens: the reasoning text as the tokenizer counts it
        let reasoning_tokens = if parser.reasoning().is_empty() {
            0
        } else {
            tok_ref.encode(parser.reasoning(), false).len() as u64
        };
        let usage = responses::usage_json(
            rep.prompt_tokens as u64,
            rep.reused_tokens,
            n_gen,
            reasoning_tokens,
        );
        let extra = format!(",\"timings\":{timings_json},\"gaudium\":{details}");
        let mut events = out.take_held() + &b.feed(&pending);
        let (end_events, resp) = end_response(state, &mut b, &req_id, ending, &usage, &extra);
        events.push_str(&end_events);
        if stream_mode {
            out.write(&events);
            if let Some(s) = &sink {
                s.end();
            }
        } else {
            write_json(stream, 200, &resp);
        }
    } else if let Api::Messages { show_thinking, .. } = api {
        // (one choice: the Messages API has no `n`)
        let mut out = outs[0].lock().unwrap();
        let pending = out.take_pending();
        let mut b = builder.unwrap_or_else(|| anthropic::Builder::new(show_thinking));
        if let Some(r) = rounds {
            // one round of several: its blocks so far go out, the loop decides the rest
            let events = out.take_held() + &b.feed(&pending);
            if stream_mode {
                out.write(&events);
            }
            r.builder = Some(b);
            r.end = Some(tool_loop::RoundEnd {
                model: model_id.clone(),
                end,
                calls: parser.tool_calls().to_vec(),
                content: parser.content().to_string(),
                reasoning: parser.reasoning().to_string(),
                stop_sequence: parser.matched_stop().to_string(),
                prompt_tokens: rep.prompt_tokens as u64,
                reused: rep.reused_tokens,
                output_tokens: n_gen,
                timings: timings_json,
                details,
                repaired: parser.repaired(),
                write_failed: out.write_failed,
            });
            return;
        }
        let stop = stop_reason_name(end, has_calls, entry.ended_by_stop());
        let usage = anthropic::usage_json_cached(rep.prompt_tokens as u64, rep.reused_tokens, n_gen);
        let extra = format!(",\"timings\":{timings_json},\"gaudium\":{details}");
        let events = out.take_held() + &b.feed(&pending);
        if stream_mode {
            out.write(&events);
            out.write(&b.finish(stop, parser.matched_stop(), &usage, &extra));
            if let Some(s) = &sink {
                s.end();
            }
        } else {
            b.close();
            let msg = b.message(
                &req_id,
                &model_id,
                stop,
                parser.matched_stop(),
                &usage,
                &extra,
            );
            write_json(stream, 200, &msg);
        }
    } else if let Api::Completion { native } = api {
        // (one choice: the completion endpoints refuse n > 1)
        let mut out = outs[0].lock().unwrap();
        let pending = out.take_pending();
        // the generated text; in a stream, what the chunks before have not carried
        let text = if stream_mode {
            stream_out::plain_text(&pending)
        } else {
            format!("{}{}", parser.reasoning(), parser.content())
        };
        let body = if native {
            // the native shape names how the generation ended
            let stop_type = match finish_reason {
                "length" => "limit",
                "cancelled" => "none",
                _ if stop_string => "word",
                _ => "eos",
            };
            format!(
                "{{\"content\":{},\"id\":{},\"model\":{},\"stop\":true,\"stop_type\":\"{stop_type}\",\
                 \"stopping_word\":{},\"tokens_predicted\":{n_gen},\"tokens_evaluated\":{},\
                 \"tokens_cached\":{},\"truncated\":false,\"usage\":{usage},\"timings\":{timings_json},\
                 \"gaudium\":{details}}}",
                jq(&text),
                jq(&req_id),
                jq(&model_id),
                jq(parser.matched_stop()),
                rep.prompt_tokens,
                timings.cache_n,
            )
        } else {
            let head = if stream_mode {
                out.chunk_head().to_string()
            } else {
                format!(
                    "\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{}",
                    jq(&req_id),
                    jq(&model_id)
                )
            };
            let lp = out.take_logprobs_json();
            format!(
                "{{{head},\"choices\":[{{\"index\":0,\"text\":{},{lp}\"finish_reason\":{}}}],\
                 \"usage\":{usage},\"timings\":{timings_json},\"gaudium\":{details}}}",
                jq(&text),
                jq(finish_reason),
            )
        };
        if stream_mode {
            // a native stream has no end marker
            let end = if native { "" } else { "data: [DONE]\n\n" };
            out.write(&format!("data: {body}\n\n{end}"));
            if !out.write_failed {
                write_sse_end(stream);
            }
        } else {
            write_json(stream, 200, &body);
        }
    } else if stream_mode {
        // each choice's last chunk with its finish reason; the last of them carries the
        // request's usage, timings and details
        for (c, out) in outs.iter().enumerate() {
            let mut out = out.lock().unwrap();
            let pending = out.take_pending();
            let (e, calls, _) = ends[gen_of(c)];
            let tail = if c + 1 == n_out {
                // the readouts of the last steps: the cores answer within milliseconds of the
                // last token
                let ins = match &insight_tap {
                    Some(t) => {
                        t.wait_idle(std::time::Duration::from_millis(300));
                        // (the readouts follow choice 0, whose writer is `out` itself when the
                        // reply has one choice)
                        if c == 0 {
                            out.take_insight_json()
                        } else {
                            outs[0].lock().unwrap().take_insight_json()
                        }
                    }
                    None => String::new(),
                };
                format!(
                    "{ins},\"usage\":{usage},\"timings\":{timings_json},\"gaudium\":{details}}}\n\ndata: [DONE]\n\n"
                )
            } else {
                "}\n\n".to_string()
            };
            // (the choice's log-probability entries its chunks have not carried)
            let lp = out.take_logprobs_json();
            let chunk = format!(
                "data: {{{},\"choices\":[{{\"index\":{c},\"delta\":{},{lp}\"finish_reason\":{}}}]{tail}",
                out.chunk_head(),
                stream_out::delta_json(&pending),
                jq(finish_reason_name(e, calls)),
            );
            out.write(&chunk);
        }
        if let Some(s) = &sink {
            s.end();
        }
    } else {
        let choices_json: Vec<String> = (0..n_out)
            .map(|c| {
                let g = &gens[gen_of(c)];
                let (e, calls, _) = ends[gen_of(c)];
                // each choice's own log-probability entries (its generation's tap)
                let lp = outs[c].lock().unwrap().take_logprobs_json();
                format!(
                    "{{\"index\":{c},\"message\":{},{lp}\"finish_reason\":{}}}",
                    assistant_message_json(&g.parser),
                    jq(finish_reason_name(e, calls)),
                )
            })
            .collect();
        let resp = format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\
             \"choices\":[{}],\"usage\":{usage},\"timings\":{timings_json},\"gaudium\":{details}}}",
            jq(&req_id),
            jq(&model_id),
            choices_json.join(","),
        );
        write_json(stream, 200, &resp);
    }
    if turn_offer {
        // a reply cut by its token limit still goes back in the next turn; a cancelled one may not
        let ended = !crate::verified::ge_is_cancelled(end);
        let last = given.into_inner().unwrap_or_else(|| prompt_ids.clone());
        turn_prefill::offer(state, idx, val, &gens[0].parser, ended, last, turn_media, params.cache_prompt, turn_steer, turn_ran);
    }
}

/// The `message` of a non-streaming chat choice: content, reasoning and tool calls as the output
/// parser read them.
fn assistant_message_json(parser: &OutputParser) -> String {
    let has_calls = !parser.tool_calls().is_empty();
    // a reply that is only tool calls has no content
    let content = if parser.content().is_empty() && has_calls {
        "null".to_string()
    } else {
        jq(parser.content())
    };
    let mut msg = format!("{{\"role\":\"assistant\",\"content\":{content}");
    if !parser.reasoning().is_empty() {
        msg.push_str(&format!(
            ",\"reasoning_content\":{}",
            jq(parser.reasoning())
        ));
    }
    if has_calls {
        msg.push_str(&format!(
            ",\"tool_calls\":{}",
            chat::tool_calls_json(parser.tool_calls()).dump()
        ));
    }
    msg.push('}');
    msg
}

/// The request's `logprobs` / `top_logprobs`: `Some(n)` asks for every token's log-probability
/// with `n` alternatives each, `None` asks for none. `top_logprobs` needs `logprobs: true` and is
/// an integer in the verified range (`crate::logprobs::top_ok`).
fn logprob_request(val: &JsonValue) -> Result<Option<u64>, String> {
    let want = match val.get("logprobs") {
        None | Some(JsonValue::Null) => false,
        Some(v) => v
            .as_bool()
            .ok_or("logprobs must be a boolean (true or false)")?,
    };
    let top = match val.get("top_logprobs") {
        None | Some(JsonValue::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .filter(|&n| v.as_f64() == Some(n as f64))
                .ok_or_else(|| {
                    format!(
                        "top_logprobs must be an integer from 0 to {}",
                        crate::logprobs::max_top()
                    )
                })?;
            if !crate::logprobs::top_ok(n) {
                return Err(format!(
                    "top_logprobs must be an integer from 0 to {} (got {n})",
                    crate::logprobs::max_top()
                ));
            }
            Some(n)
        }
    };
    match (want, top) {
        (false, Some(n)) if n > 0 => Err("top_logprobs needs logprobs: true".to_string()),
        (false, _) => Ok(None),
        (true, t) => Ok(Some(t.unwrap_or(0))),
    }
}

/// What a token's log-probability entry reports.
enum LpSrc {
    /// The readout's entry (`None`: none was pushed, never for an engine with a readout).
    Read(Option<crate::logprobs::TokenLogprob>),
    /// A token the server put in, which no draw picked: the end-of-thinking marker a thinking
    /// budget forces. It reports `logprob` 0 (it was certain) and no alternatives; a chat entry
    /// also says `"gaudium_forced": true`.
    Forced,
}

/// One token's log-probability entry in the shape of the request's API. `offset`: characters
/// of output text before the token (a text completion's `text_offset`).
fn logprob_entry(api: Api, tok: &Tokenizer, id: i32, src: LpSrc, offset: u64) -> LpEntry {
    use crate::logprobs::{logprob_json, token_text};
    match api {
        Api::Completion { native: false } => {
            let (lp, top) = match &src {
                LpSrc::Read(Some(e)) => (e.logprob, e.top.as_slice()),
                LpSrc::Read(None) => (f64::NEG_INFINITY, &[][..]),
                LpSrc::Forced => (0.0, &[][..]),
            };
            // `{text: logprob}` of the alternatives; two ids with one text keep the likelier
            let mut seen: Vec<String> = Vec::new();
            let mut parts = Vec::new();
            for &(t, l) in top {
                let text = token_text(tok.token_bytes(t));
                if !seen.contains(&text) {
                    parts.push(format!("{}:{}", jq(&text), logprob_json(l)));
                    seen.push(text);
                }
            }
            LpEntry::Text {
                token: jq(&token_text(tok.token_bytes(id))),
                logprob: logprob_json(lp),
                top: format!("{{{}}}", parts.join(",")),
                offset,
            }
        }
        _ => LpEntry::Chat(match src {
            LpSrc::Read(e) => logprob_entry_json(tok, id, e),
            LpSrc::Forced => {
                let b = tok.token_bytes(id);
                format!(
                    "{{\"token\":{},\"logprob\":0.0,\"bytes\":[{}],\"top_logprobs\":[],\"gaudium_forced\":true}}",
                    jq(&token_text(b)),
                    b.iter()
                        .map(|x| x.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                )
            }
        }),
    }
}

/// One token's entry of `choices[].logprobs.content`: `token`, `logprob`, `bytes` (the token's
/// exact bytes, also when they are not whole UTF-8) and `top_logprobs`.
fn logprob_entry_json(
    tok: &Tokenizer,
    id: i32,
    e: Option<crate::logprobs::TokenLogprob>,
) -> String {
    use crate::logprobs::{logprob_json, token_text};
    let one = |id: i32, lp: f64| {
        let b = tok.token_bytes(id);
        format!(
            "\"token\":{},\"logprob\":{},\"bytes\":[{}]",
            jq(&token_text(b)),
            logprob_json(lp),
            b.iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )
    };
    match e {
        Some(e) => {
            let tops: Vec<String> = e
                .top
                .iter()
                .map(|&(t, lp)| format!("{{{}}}", one(t, lp)))
                .collect();
            format!(
                "{{{},\"top_logprobs\":[{}]}}",
                one(id, e.logprob),
                tops.join(",")
            )
        }
        // (never for a token of an engine with a readout: the engine pushes every entry)
        None => format!("{{{},\"top_logprobs\":[]}}", one(id, f64::NEG_INFINITY)),
    }
}

// ============================================================================
// Static Gaudium UI File Server
// ============================================================================

fn resolve_static_rel(url_path: &str) -> &str {
    match url_path {
        "/" | "" | "/ui" | "/ui/" => "index.html",
        "/sw.js" | "/ui/sw-reset.js" => "sw-reset.js",
        other => other
            .strip_prefix("/ui/")
            .unwrap_or_else(|| other.trim_start_matches('/')),
    }
}

fn handle_static_ui(state: &AppState, url_path: &str, stream: &mut Conn, send_body: bool) {
    let Some(ui_root) = state.cfg.ui_dir.as_deref() else {
        write_error(
            stream,
            404,
            "not_found_error",
            "Web UI disabled (pass --ui-dir <path>)",
        );
        return;
    };

    let rel = resolve_static_rel(url_path);
    let Some(safe_path) = safe_join(ui_root, rel) else {
        write_error(stream, 400, "invalid_request_error", "invalid static path");
        return;
    };

    let target = if safe_path.is_dir() {
        safe_path.join("index.html")
    } else {
        safe_path
    };
    match fs::read(&target) {
        Ok(bytes) => {
            let mime = mime_type_for(&target);
            write_response_with_body(stream, 200, "OK", mime, &bytes, send_body);
        }
        Err(_) => write_error(
            stream,
            404,
            "not_found_error",
            &format!("asset not found: {url_path}"),
        ),
    }
}

fn safe_join(root: &Path, rel: &str) -> Option<PathBuf> {
    if rel.contains('\0') {
        return None;
    }
    let mut out = root.to_path_buf();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(seg) => out.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(out)
}

fn mime_type_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "json" | "webmanifest" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        "txt" | "md" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

// ============================================================================
// Built-in Text Templates (models without a chat template)
// ============================================================================

/// Builds the chat prompt in the registered model's own template family.
fn build_model_chat_prompt(
    m: &RegisteredModel,
    body: &JsonValue,
    preopen_think: bool,
) -> Result<String, String> {
    if builtin_template(m.spec.family) == BuiltinTemplate::Gemma4 {
        build_gemma4_chat_prompt(
            body,
            requested_thinking(body, false),
            m.gemma_closes_thought,
        )
    } else {
        build_chat_prompt(body, preopen_think)
    }
}

/// `chat_template_kwargs.enable_thinking` of a request body, else the family's `default`.
fn requested_thinking(body: &JsonValue, default: bool) -> bool {
    body.get("chat_template_kwargs")
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .unwrap_or(default)
}

/// Builds a Gemma 4 turn-template prompt from an OpenAI `/v1/chat/completions` JSON body, as the
/// model's chat template renders a text conversation without tools:
/// - a system turn first when the conversation starts with a system message or thinking is on;
///   with thinking it opens with `<|think|>`;
/// - one turn per further message (`assistant` is `model`);
/// - the generation prompt `<|turn>model\n`, followed by an empty closed thought channel for a
///   non-thinking request when the model's template writes one (`close_empty_thought`).
///
/// A thinking reply opens its thought channel itself; [`ChannelSplitter`] takes it apart.
pub fn build_gemma4_chat_prompt(
    body: &JsonValue,
    enable_thinking: bool,
    close_empty_thought: bool,
) -> Result<String, String> {
    let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) else {
        return Err("'messages' must be a non-empty array".into());
    };
    if msgs.is_empty() {
        return Err("'messages' must not be empty".into());
    }
    fn role_of(msg: &JsonValue) -> &str {
        msg.get("role").and_then(|v| v.as_str()).unwrap_or("user")
    }
    let first_is_system = matches!(role_of(&msgs[0]), "system" | "developer");
    let mut out = String::from("<bos>");
    if enable_thinking || first_is_system {
        out.push_str("<|turn>system\n");
        if enable_thinking {
            out.push_str("<|think|>\n");
        }
        if first_is_system {
            out.push_str(extract_message_text(msgs[0].get("content")).trim());
        }
        out.push_str("<turn|>\n");
    }
    for msg in &msgs[usize::from(first_is_system)..] {
        let role = match role_of(msg) {
            "assistant" => "model",
            other => other,
        };
        let content = extract_message_text(msg.get("content"));
        out.push_str("<|turn>");
        out.push_str(role);
        out.push('\n');
        out.push_str(content.trim());
        out.push_str("<turn|>\n");
    }
    out.push_str("<|turn>model\n");
    if !enable_thinking && close_empty_thought {
        out.push_str("<|channel>thought\n<channel|>");
    }
    Ok(out)
}

/// The built-in text template of a family (a model without a chat template of its own). Every
/// family answers, so a new one does not fall through to ChatML unseen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinTemplate {
    ChatMl,
    Gemma4,
}

fn builtin_template(family: ModelFamily) -> BuiltinTemplate {
    match family {
        ModelFamily::Qwen3
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen35Dense
        | ModelFamily::Qwen35Moe
        | ModelFamily::Qwen4Moe => BuiltinTemplate::ChatMl,
        ModelFamily::Gemma4 | ModelFamily::Gemma4Assistant => BuiltinTemplate::Gemma4,
        // their checkpoints carry their own template; ChatML is only the fallback of a copy
        // without one
        ModelFamily::Inkling2 | ModelFamily::MuseGlimmer => BuiltinTemplate::ChatMl,
    }
}

/// The reasoning tags of a family's built-in text template (a model without a chat template).
fn builtin_format(family: ModelFamily) -> OutputFormat {
    let mut f = OutputFormat::default();
    if builtin_template(family) == BuiltinTemplate::Gemma4 {
        // Gemma 4 writes its reasoning as a channel between two special tokens
        f.think_open = "<|channel>thought\n".into();
        f.think_close = "<channel|>".into();
    }
    f
}

/// Builds a Qwen3 / Qwen3.5 ChatML prompt from an OpenAI `/v1/chat/completions` JSON body.
pub fn build_chat_prompt(body: &JsonValue, preopen_think: bool) -> Result<String, String> {
    let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) else {
        return Err("'messages' must be a non-empty array".into());
    };
    if msgs.is_empty() {
        return Err("'messages' must not be empty".into());
    }
    let enable_thinking = body
        .get("chat_template_kwargs")
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let mut out = String::new();
    for msg in msgs {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let content = extract_message_text(msg.get("content"));
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if !enable_thinking {
        out.push_str("<think>\n\n</think>\n\n");
    } else if preopen_think {
        out.push_str("<think>\n");
    }
    Ok(out)
}

fn extract_message_text(content: Option<&JsonValue>) -> String {
    match content {
        Some(JsonValue::Str(s)) => s.clone(),
        Some(JsonValue::Array(parts)) => {
            let mut joined = String::new();
            for p in parts {
                if p.get("type").and_then(|v| v.as_str()) == Some("text") {
                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                        joined.push_str(t);
                    }
                }
            }
            joined
        }
        _ => String::new(),
    }
}

/// Token ids as a JSON array.
fn ids_json(ids: &[i32]) -> String {
    let list: Vec<String> = ids.iter().map(|x| x.to_string()).collect();
    format!("[{}]", list.join(","))
}

fn jq(s: &str) -> String {
    readout::jq(s)
}

/// Last component of a path, as a name (never a whole path) for descriptions.
fn dir_name(p: &Path) -> Option<String> {
    p.file_name().and_then(|n| n.to_str()).map(str::to_string)
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query(q: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(
            percent_decode(&k.replace('+', " ")),
            percent_decode(&v.replace('+', " ")),
        );
    }
    map
}

/// A model's own chat template, for the one-turn prompts of `gaudium --generate --chat` with a
/// model whose family has no built-in chat form.
pub struct OneTurnTemplate(chat::ChatTemplate);

impl OneTurnTemplate {
    /// The model's template; `None`: it has none.
    pub fn load(text: &ModelText) -> Result<Option<Self>, String> {
        Ok(chat::ChatTemplate::load_model(text)?.map(|(t, _)| Self(t)))
    }

    /// The prompt of one user turn (after an optional system turn), with reasoning on or off.
    pub fn render(&self, user: &str, system: Option<&str>, think: bool) -> Result<String, String> {
        self.render_effort(user, system, (!think).then_some("none"))
    }

    /// A short background response needs an explicit level when the template
    /// ignores the thinking flag and cannot turn reasoning off.
    pub(crate) fn brief_effort(&self) -> &'static str {
        self.0.least_effort()
    }

    pub(crate) fn render_effort(
        &self,
        user: &str,
        system: Option<&str>,
        effort: Option<&str>,
    ) -> Result<String, String> {
        let mut msgs = Vec::new();
        if let Some(sys) = system.filter(|s| !s.is_empty()) {
            msgs.push(format!("{{\"role\":\"system\",\"content\":{}}}", jq(sys)));
        }
        msgs.push(format!("{{\"role\":\"user\",\"content\":{}}}", jq(user)));
        let effort = effort.map_or_else(String::new, |level| format!(",\"reasoning_effort\":{}", jq(level)));
        let body = json::parse_json(&format!("{{\"messages\":[{}]{effort}}}", msgs.join(",")))
            .map_err(|e| e.to_string())?;
        chat::render_chat(&self.0, &body).map(|p| p.text)
    }
}

/// The prompt text a chat-completions request body renders to with the chat template of the
/// model at `model_dir`, a checkpoint directory or a GGUF file (`gaudium --apply-template`).
pub fn apply_chat_template(model_dir: &Path, body_json: &str) -> Result<String, String> {
    render_body(model_dir, &json::parse_json(body_json).map_err(|e| e.to_string())?)
}

/// [`apply_chat_template`] of a conversation.
pub(crate) fn render_messages(model_dir: &Path, messages: Vec<JsonValue>) -> Result<String, String> {
    render_body(model_dir, &JsonValue::Object([("messages".to_string(), JsonValue::Array(messages))].into()))
}

fn render_body(model_dir: &Path, body: &JsonValue) -> Result<String, String> {
    let Some((template, note)) = chat::ChatTemplate::load(model_dir)? else {
        return Err(format!("{} has no chat template", model_dir.display()));
    };
    if let Some(note) = note {
        eprintln!("[template] {note}");
    }
    chat::render_chat(&template, body).map(|p| p.text)
}

/// Parses `--model` spec: either `/path/to/ModelDir` (alias = basename) or `alias=/path/to/ModelDir`.
pub fn parse_model_arg(raw: &str) -> ModelSpecEntry {
    if let Some((alias, path)) = raw.split_once('=') {
        if !alias.is_empty() && !path.is_empty() {
            return ModelSpecEntry {
                id: alias.to_string(),
                dir: PathBuf::from(path),
            };
        }
    }
    let dir = PathBuf::from(raw);
    let id = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("gaudium")
        .to_string();
    ModelSpecEntry { id, dir }
}

/// Helper to keep unused import warning clean when tests build cleanly.
#[allow(dead_code)]
fn _keep_btree(_: BTreeMap<String, String>) {}

#[cfg(test)]
mod http_tests;

#[cfg(test)]
mod tests {
    use super::{next_turn, TurnLimits, TurnWaiter};

    #[test]
    fn a_model_that_takes_no_draft_options_keeps_widths_within_its_block() {
        use super::widths_within_block;
        // a 16-row block drafts 15 tokens: the 31-wide step needs the options' lookup rows
        assert_eq!(widths_within_block(&[7, 15, 31], Some(16)), [7, 15]);
        assert_eq!(widths_within_block(&[7, 15], Some(16)), [7, 15]);
        // nothing left, or the block not known here: the list as given (the load reports it)
        assert_eq!(widths_within_block(&[31], Some(16)), [31]);
        assert_eq!(widths_within_block(&[7, 31], None), [7, 31]);
    }
    use std::time::{Duration, Instant};

    #[test]
    fn one_turn_prompts_render_through_the_model_template() {
        let d = std::env::temp_dir().join(format!("gaudium-oneturn-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let text = crate::model_text::ModelText::open(&d).unwrap();
        assert!(super::OneTurnTemplate::load(&text).unwrap().is_none());
        std::fs::write(
            d.join("chat_template.jinja"),
            "{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}think={{ enable_thinking | default('unset') }}",
        )
        .unwrap();
        let t = super::OneTurnTemplate::load(&text).unwrap().unwrap();
        assert_eq!(t.render("Hi \"x\"", None, true).unwrap(), "[user:Hi \"x\"]think=unset");
        assert_eq!(
            t.render("Hi", Some("Be brief."), false).unwrap(),
            "[system:Be brief.][user:Hi]think=False"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    fn waiters(models: &[usize], now: Instant) -> Vec<TurnWaiter> {
        models
            .iter()
            .enumerate()
            .map(|(i, &model)| TurnWaiter {
                id: i as u64,
                model,
                since: now,
                skips: 0,
            })
            .collect()
    }

    #[test]
    fn turn_queue_runs_the_loaded_model_first_within_its_limits() {
        let now = Instant::now();
        let lim = TurnLimits::default();
        let mut w = waiters(&[1, 0, 0], now);
        assert_eq!(
            next_turn(&w, Some(0), now, lim),
            Some(1),
            "the loaded model goes ahead"
        );
        assert_eq!(
            next_turn(&w, Some(1), now, lim),
            Some(0),
            "the oldest already matches"
        );
        assert_eq!(
            next_turn(&w, None, now, lim),
            Some(0),
            "nothing loaded: arrival order"
        );
        assert_eq!(
            next_turn(&w, Some(2), now, lim),
            Some(0),
            "no waiter for the loaded model"
        );
        w[0].skips = lim.max_skips;
        assert_eq!(
            next_turn(&w, Some(0), now, lim),
            Some(0),
            "passed over too often"
        );
        let mut w = waiters(&[1, 0], now);
        w[0].since = now - lim.max_wait - Duration::from_secs(1);
        assert_eq!(next_turn(&w, Some(0), now, lim), Some(0), "waited too long");
        w[0].since = now - lim.max_wait + Duration::from_secs(60);
        assert_eq!(
            next_turn(&w, Some(0), now, lim),
            Some(1),
            "inside the wait limit"
        );
        assert_eq!(next_turn(&[], Some(0), now, lim), None);
    }

    #[test]
    fn lane_admissions_pass_over_older_waiters_until_one_is_due() {
        let q = TurnQueue::default();
        let lim = TurnLimits::default();
        let t0 = Instant::now();
        let later = |ms: u64| t0 + Duration::from_millis(ms);
        q.mu.lock().unwrap().waiting = waiters(&[1], t0);
        assert!(!q.blocks(later(5), lim), "a fresh waiter blocks nothing");
        // a request that arrived before the waiter does not pass it over
        q.passed_over(q.epoch);
        assert_eq!(q.mu.lock().unwrap().waiting[0].skips, 0);
        for k in 1..=lim.max_skips {
            q.passed_over(later(u64::from(k)));
        }
        assert_eq!(q.mu.lock().unwrap().waiting[0].skips, lim.max_skips);
        assert!(q.blocks(later(10), lim), "due: a younger request may not pass it over");
        assert!(
            !q.blocks(t0, lim),
            "a request that arrived with it (or before) is not blocked by it"
        );
        q.mu.lock().unwrap().waiting[0] = TurnWaiter {
            id: 0,
            model: 1,
            since: t0,
            skips: 0,
        };
        let mut st = q.mu.lock().unwrap();
        st.waiting[0].since = Instant::now() - lim.max_wait;
        let w0 = st.waiting[0].since;
        drop(st);
        assert!(q.blocks(Instant::now(), lim), "waited as long as the limit allows");
        assert!(!q.blocks(w0, lim));
        q.mu.lock().unwrap().waiting.clear();
        assert!(!q.blocks(later(10), lim), "nobody waits");
    }

    #[test]
    fn a_due_waiter_behind_one_that_is_not_due_is_never_passed_over() {
        let now = Instant::now();
        let lim = TurnLimits::default();
        // a lane session queued again (model 0, no skips yet) stands before a waiter that is due
        let mut w = waiters(&[0, 1], now);
        w[1].skips = lim.max_skips;
        assert_eq!(next_turn(&w, Some(0), now, lim), Some(1), "the due waiter goes first");
        assert_eq!(next_turn(&w, None, now, lim), Some(1));
        w[1].skips = 0;
        assert_eq!(next_turn(&w, Some(1), now, lim), Some(1), "then the loaded model");
        assert_eq!(next_turn(&w, Some(2), now, lim), Some(0), "then arrival order");
        let q = TurnQueue::default();
        let t0 = Instant::now();
        {
            let mut st = q.mu.lock().unwrap();
            st.waiting = waiters(&[0, 1], t0);
            st.waiting[1].since = t0 + Duration::from_millis(5);
            st.waiting[1].skips = lim.max_skips;
        }
        assert!(q.blocks(t0 + Duration::from_millis(9), lim), "a due waiter second in line blocks");
        assert!(!q.blocks(t0 + Duration::from_millis(5), lim), "not a request as old as it");
    }

    // #263: past the max wait no turn starts and no lane session admits more, until the gate opens
    #[test]
    fn a_closed_gate_starts_no_turn_until_it_opens() {
        let q = std::sync::Arc::new(TurnQueue::default());
        let lim = TurnLimits::default();
        q.set_gate(true);
        assert!(q.blocks(Instant::now(), lim), "a lane session admits nothing more");
        let (tx, rx) = std::sync::mpsc::channel();
        let q2 = std::sync::Arc::clone(&q);
        let h = std::thread::spawn(move || {
            let turn = q2.acquire(0, || Some(0), || lim);
            tx.send(()).unwrap();
            drop(turn);
        });
        assert!(
            rx.recv_timeout(Duration::from_millis(300)).is_err(),
            "the card is free, yet the waiter waits behind the gate"
        );
        q.set_gate(false);
        rx.recv_timeout(Duration::from_secs(5)).expect("the open gate grants the turn");
        h.join().unwrap();
        assert!(!q.blocks(Instant::now(), lim));
    }

    #[test]
    fn taking_the_turn_charges_only_the_waiters_that_arrived_first() {
        let q = TurnQueue::default();
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_millis(5);
        {
            let mut st = q.mu.lock().unwrap();
            st.waiting = waiters(&[1, 2], t0);
            st.waiting[1].since = t1;
            st.next_id = 2;
        }
        let lim = TurnLimits::default();
        // the loaded model's waiter arrives with the second one: it passes over the first only
        let turn = q.acquire_from(0, t1, || Some(0), || lim);
        {
            let st = q.mu.lock().unwrap();
            assert_eq!(st.waiting.iter().map(|w| w.skips).collect::<Vec<_>>(), vec![1, 0]);
        }
        drop(turn);
    }

    #[test]
    fn a_lane_waiter_queued_from_an_earlier_arrival_takes_its_place_in_line() {
        let q = TurnQueue::default();
        let t0 = Instant::now();
        {
            let mut st = q.mu.lock().unwrap();
            st.waiting = waiters(&[1, 2], t0 + Duration::from_millis(10));
            st.waiting[1].since = t0 + Duration::from_millis(30);
            st.next_id = 2;
        }
        let lim = TurnLimits::default();
        // model 0 is loaded, so its waiter goes ahead; it stood between the two, so it passes
        // over only the one that arrived before it
        let turn = q.acquire_from(0, t0 + Duration::from_millis(20), || Some(0), || lim);
        {
            let st = q.mu.lock().unwrap();
            assert_eq!(st.waiting.iter().map(|w| w.model).collect::<Vec<_>>(), vec![1, 2]);
            assert_eq!(st.waiting.iter().map(|w| w.skips).collect::<Vec<_>>(), vec![1, 0]);
        }
        drop(turn);
    }

    #[test]
    fn turn_limits_read_the_queue_settings_file() {
        let d = TurnLimits::default();
        assert_eq!(d.max_wait, Duration::from_secs(45 * 60));
        assert_eq!(d.max_skips, 3);
        let l = TurnLimits::parse(
            "# card queue\ngroup_max_wait_min = 10  # minutes\ngroup_max_skips=5\n",
        );
        assert_eq!(
            l,
            TurnLimits {
                max_wait: Duration::from_secs(600),
                max_skips: 5
            }
        );
        assert_eq!(
            TurnLimits::parse("group_max_wait_min=abc\nother=1\n"),
            d,
            "bad values keep defaults"
        );
        assert_eq!(TurnLimits::read(None), d);
    }

    #[test]
    fn switch_hold_blocks_other_models_until_deadline_while_serving_resident_past_max_skips() {
        let now = Instant::now();
        let lim = TurnLimits::default();
        let hold_until = now + Duration::from_secs(90);
        let held = ResidentState {
            ready: Some(0),
            hold_until: Some(hold_until),
        };

        // Even a non-resident waiter past both max_skips and max_wait cannot swap during hold.
        let mut w_other = waiters(&[1], now);
        w_other[0].skips = lim.max_skips;
        w_other[0].since = now - lim.max_wait - Duration::from_secs(1);
        assert_eq!(next_turn_with_hold(&w_other, held, now, lim), None);

        // If a resident waiter arrives behind it, the resident waiter runs immediately.
        let mut both = waiters(&[1, 0], now);
        both[0].skips = lim.max_skips;
        both[0].since = now - lim.max_wait - Duration::from_secs(1);
        assert_eq!(next_turn_with_hold(&both, held, now, lim), Some(1));

        // Once the hold deadline expires, standard due-waiter priority resumes cleanly.
        assert_eq!(next_turn_with_hold(&both, held, hold_until, lim), Some(0));

        // Lane admission checks do not block the actively held model, and resume after expiry.
        let q = TurnQueue::default();
        {
            let mut st = q.mu.lock().unwrap();
            st.waiting = waiters(&[1], now);
            st.waiting[0].skips = lim.max_skips;
        }
        assert!(
            !q.blocks_for(0, now + Duration::from_millis(5), held, lim),
            "held model is not blocked by due waiters during its switch hold"
        );
        let expired = ResidentState {
            ready: Some(0),
            hold_until: Some(Instant::now() - Duration::from_millis(1)),
        };
        assert!(
            q.blocks_for(0, Instant::now(), expired, lim),
            "due waiter blocks admission once hold expires"
        );
    }

    #[test]
    fn turn_queue_waits_for_switch_hold_and_serves_resident_during_hold() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let q = TurnQueue::default();
        let lim = TurnLimits::default();
        let start = Instant::now();
        let hold_until = start + Duration::from_millis(250);
        let res = || ResidentState {
            ready: Some(0),
            hold_until: Some(hold_until),
        };
        let waiter_entered = AtomicBool::new(false);

        std::thread::scope(|sc| {
            let other = sc.spawn(|| {
                waiter_entered.store(true, Ordering::Release);
                let turn = q
                    .acquire_from_unless(1, start, res, || lim, || false)
                    .unwrap();
                let elapsed = start.elapsed();
                drop(turn);
                elapsed
            });
            while q.mu.lock().unwrap().waiting.is_empty() {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(waiter_entered.load(Ordering::Acquire));

            // Exceed group_max_skips (3) while hold is active: all 5 resident turns run immediately.
            for _ in 0..5 {
                let turn = q
                    .acquire_from_unless(0, Instant::now(), res, || lim, || false)
                    .unwrap();
                drop(turn);
            }
            assert!(
                start.elapsed() < Duration::from_millis(200),
                "resident turns must not block behind non-resident waiter during hold"
            );

            let waited = other.join().unwrap();
            assert!(
                waited >= Duration::from_millis(230),
                "non-resident switched too early: {waited:?}"
            );
            assert!(
                waited < Duration::from_secs(2),
                "non-resident did not wake promptly after hold expiry: {waited:?}"
            );
        });
    }

    #[test]
    fn turn_queue_cancels_waiter_during_switch_hold_without_waiting_for_expiry() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let q = TurnQueue::default();
        let lim = TurnLimits::default();
        let start = Instant::now();
        let hold_until = start + Duration::from_secs(10);
        let cancelled = AtomicBool::new(false);

        std::thread::scope(|sc| {
            let h = sc.spawn(|| {
                q.acquire_unless(
                    1,
                    || ResidentState {
                        ready: Some(0),
                        hold_until: Some(hold_until),
                    },
                    || lim,
                    || cancelled.load(Ordering::Relaxed),
                )
                .is_none()
            });
            while q.mu.lock().unwrap().waiting.is_empty() {
                std::thread::sleep(Duration::from_millis(1));
            }
            std::thread::sleep(Duration::from_millis(30));
            cancelled.store(true, Ordering::Relaxed);
            q.wake();
            assert!(h.join().unwrap());
            assert!(
                start.elapsed() < Duration::from_secs(1),
                "cancelled waiter must exit without waiting for 10s switch hold"
            );
        });
    }

    use super::*;

    #[test]
    fn sampler_defaults_come_from_generation_config() {
        let d = SamplerDefaults::from_generation_config(
            r#"{"do_sample": true, "temperature": 1.0, "top_k": 20, "top_p": 0.95}"#,
        );
        assert_eq!(
            d,
            SamplerDefaults {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95
            }
        );
        // Missing or unusable keys keep the fallback values.
        let d = SamplerDefaults::from_generation_config(r#"{"top_p": 7.0}"#);
        assert_eq!(d, SamplerDefaults::FALLBACK);
        assert_eq!(
            SamplerDefaults::from_generation_config("not json"),
            SamplerDefaults::FALLBACK
        );
    }

    #[test]
    fn build_chat_prompt_formats_multiturn_and_no_think() {
        let body = json::parse_json(
            r#"{
              "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Hi!"}]}
              ],
              "chat_template_kwargs": {"enable_thinking": false}
            }"#,
        )
        .unwrap();
        let prompt = build_chat_prompt(&body, true).unwrap();
        assert_eq!(
            prompt,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn gemma4_prompt_follows_the_template_with_and_without_thinking() {
        let body = json::parse_json(
            r#"{"messages": [
                {"role": "system", "content": " Be brief. "},
                {"role": "user", "content": "Hi!"},
                {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": [{"type": "text", "text": "Again?"}]}
            ]}"#,
        )
        .unwrap();
        assert_eq!(
            build_gemma4_chat_prompt(&body, false, true).unwrap(),
            "<bos><|turn>system\nBe brief.<turn|>\n<|turn>user\nHi!<turn|>\n<|turn>model\nHello.<turn|>\n\
             <|turn>user\nAgain?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
        // thinking: the system turn opens with the think token and no channel is pre-closed
        assert_eq!(
            build_gemma4_chat_prompt(&body, true, true).unwrap(),
            "<bos><|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nHi!<turn|>\n<|turn>model\nHello.<turn|>\n\
             <|turn>user\nAgain?<turn|>\n<|turn>model\n"
        );
        let plain =
            json::parse_json(r#"{"messages": [{"role": "user", "content": "Hi"}]}"#).unwrap();
        assert_eq!(
            build_gemma4_chat_prompt(&plain, true, false).unwrap(),
            "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        );
        assert_eq!(
            build_gemma4_chat_prompt(&plain, false, false).unwrap(),
            "<bos><|turn>user\nHi<turn|>\n<|turn>model\n"
        );
        assert!(!requested_thinking(&plain, false) && requested_thinking(&plain, true));
        let off =
            json::parse_json(r#"{"chat_template_kwargs": {"enable_thinking": false}}"#).unwrap();
        assert!(!requested_thinking(&off, true));
    }

    #[test]
    fn builtin_formats_and_api_error_shapes() {
        assert_eq!(
            builtin_format(ModelFamily::Qwen35Dense),
            OutputFormat::default()
        );
        let g = builtin_format(ModelFamily::Gemma4);
        assert_eq!(
            (g.think_open.as_str(), g.think_close.as_str()),
            ("<|channel>thought\n", "<channel|>")
        );
        assert!(Api::Chat
            .stream_error(500, "x")
            .ends_with("data: [DONE]\n\n"));
        let e = Api::Messages {
            show_thinking: true,
        }
        .stream_error(503, "busy");
        assert!(e.starts_with("event: error\ndata: {\"type\":\"error\""));
    }

    #[test]
    fn safe_join_blocks_path_traversal() {
        let root = Path::new("/srv/ui");
        assert_eq!(resolve_static_rel("/"), "index.html");
        assert_eq!(resolve_static_rel("/ui/"), "index.html");
        assert_eq!(resolve_static_rel("/sw.js"), "sw-reset.js");
        assert_eq!(resolve_static_rel("/ui/js/main.js"), "js/main.js");
        assert_eq!(
            resolve_static_rel("/ui/vendor/preact/preact.module.js"),
            "vendor/preact/preact.module.js"
        );
        assert_eq!(
            safe_join(root, resolve_static_rel("/ui/js/app.js")),
            Some(PathBuf::from("/srv/ui/js/app.js"))
        );
        assert_eq!(safe_join(root, "../etc/passwd"), None);
        assert_eq!(safe_join(root, "js/../../secret"), None);
        assert_eq!(safe_join(root, "/etc/passwd"), None);
    }

    #[test]
    fn effort_levels_override_only_levels_the_template_renders() {
        let template = || ChatTemplate::from_parts(chat::EFFORT_TEMPLATE, None).unwrap().0;
        let levels = |l: &str| EffortLevels::parse(l).unwrap();
        let mut t = template();
        effort_override(Some(&mut t), levels("low,xhigh")).unwrap();
        assert_eq!(t.effort.advertised(), ["low", "xhigh"]);
        effort_override(Some(&mut t), levels("none")).unwrap();
        assert!(!t.effort.supported());
        // the template raises on high: refused, the detected levels stay
        let mut t = template();
        assert!(effort_override(Some(&mut t), levels("low,high"))
            .unwrap_err()
            .contains("'high'"));
        assert_eq!(t.effort.advertised(), ["low", "medium", "xhigh"]);
        // no chat template: no levels to give
        assert!(effort_override(None, levels("low")).is_err());
        assert!(effort_override(None, levels("none")).is_ok());
        assert_eq!(template_family(ModelFamily::Gemma4Assistant), "gemma4");
    }
}
