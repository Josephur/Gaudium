//! Server configuration, model registry entries, lifecycle state, event hub, and `AppState`.

use super::*;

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

/// Largest request body. Images and video frames travel inside the request as base64.
pub(super) const MAX_REQUEST_BODY_BYTES: usize = 256 * 1024 * 1024;
/// How long `POST /v1/responses/{id}/cancel` waits for the cancelled response's own reply.
pub(super) const CANCEL_REPLY_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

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
    /// Draft tokens of a request that names no number (`--draft-tokens`; `None`: the engine chooses).
    pub draft_tokens: Option<crate::engine::shared::spec::DraftTokens>,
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
    /// Device-trace windows (`--profile-steps`) of the batched launches of a model served with
    /// lanes; empty = none.
    pub profile: Vec<crate::profiler::ProfileWindow>,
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
    /// Hardware/CPU media decoder & buffer pool configuration (`--vdec`, `--vdec-cpu-hevc`,
    /// `--vdec-pool`).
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

/// Token ids an own-MTP drafter reads out per draft (a measured default: the same
/// acceptance as the full vocabulary at about 1 ms less per launch).
pub(super) const OWN_MTP_DRAFT_VOCAB: u64 = 98_304;

/// Optional per-model run configuration (speculative drafter, FP8 tables).
#[derive(Debug, Clone)]
pub struct ModelRunOptions {
    /// Filled once during Direct route admission. This also disambiguates
    /// renamed assistant directories without opening files per request.
    pub(crate) direct_family: Option<ModelFamily>,
    #[cfg(test)]
    pub(super) test_load: Option<fn(&RegisteredModel, &Qwen3Config) -> Box<dyn GenEngine>>,
    pub ple_tier: Option<crate::engine::qwen4_ple_tier::PleTier>,
    /// Prompt positions kept for this model instead of the server-wide `--prefix-cache`
    /// (`Some((slots, asked))`).
    pub prefix_cache: Option<(u64, bool)>,
    /// Drafter checkpoint: enables speculative decoding for this model.
    pub draft_model: Option<PathBuf>,
    /// A second drafter beside it (`--draft-beside <id=dir>`, Direct Gemma 4 on one lane).
    pub draft_beside: Option<PathBuf>,
    /// Drafter weights as FP8 or BF16 (`--draft-fp8 <id=0|1>`; `None`: BF16).
    pub draft_fp8: Option<bool>,
    /// The head the model's own drafter scores with (`--draft-head <id=bf16|fp8|fp8-groups>`; `None`: BF16).
    pub draft_head: Option<crate::engine::step_opts::DraftHead>,
    /// Lookup rows after this model's draft block instead of the server's
    /// (`--draft-lookup <id=L>`; 0: none, and no wider step in its device-memory plan).
    pub draft_lookup: Option<u64>,
    /// This model's own default number of draft tokens (`--draft-tokens <id=n>`).
    pub draft_tokens: Option<crate::engine::shared::spec::DraftTokens>,
    /// Weight precision instead of the automatic one (`fp8` quantises a BF16 checkpoint at
    /// load, with its activation-scale table from `fp8_act`).
    pub precision: Option<crate::engine::fp8_graph::WeightPrecision>,
    /// The parts of the weights that an option of their own names (`--experts`, `--dense`, ...).
    pub parts: crate::engine::part_formats::PartFormats,
    /// Readout-matrix precision (`--lm-head`): `None` keeps the BF16 head.
    pub lm_head: Option<crate::engine::lm_head::LmHeadPrecision>,
    /// Speculative decoding with the model's own MTP head (no drafter checkpoint).
    pub own_mtp: bool,
    /// Mixture-of-experts execution form (`--moe-form`): `None` defaults to `auto`.
    pub moe_form: Option<crate::decisions::IkMoeForm>,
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
    pub vision_device: Option<crate::decisions::VisDevice>,
    /// The model's own options ask for no images, so what it has of them is the server's default. Set for
    /// a Direct alias, whose options are filled in at the start.
    pub images_by_default: bool,
    /// Why this model is served without the images the server's default would give it.
    pub images_left_out: Option<String>,
    /// The options the model screen's choice of formats replaced (`None`: it runs those of the start).
    pub(crate) started: Option<Box<formats::Started>>,
    /// The slots and images chosen on the model screen, with the options they replaced (`None`: those of the start).
    pub(crate) room: Option<Box<room::Chosen>>,
    /// Why the formats kept in the registry were not applied at this start.
    pub(crate) formats_lost: Option<String>,
    /// The reasoning-effort levels instead of the ones read from the model's chat template.
    pub effort_levels: Option<EffortLevels>,
    /// [kv8] The K/V cache dtype of this model (`None`: BF16).
    pub kv_dtype: Option<crate::decisions::KvDtype>,
    /// What `--kv-cache` asks of the values beside BF16 keys (`core::kv_cache::parse_kv_cache`).
    pub kv_fp8_values: Option<bool>,
    /// Sparse-attention indexer key cache dtype (`--indexer-cache <id>=fp8|bf16`; `None`: family default).
    pub indexer_kv_dtype: Option<crate::decisions::KvDtype>,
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
    /// Comma-separated PCI addresses for multi-card Direct models (`--cards <id>=PCI0,PCI1,...`).
    pub cards: Option<String>,
    /// Inter-card transport configuration for multi-card NemoChonk aliases (network firmware OFF by default).
    pub nemochonk_transport: Option<crate::engine::nemochonk::cards::transport::TransportConfig>,
}

impl Default for ModelRunOptions {
    fn default() -> Self {
        Self {
            direct_family: None,
            #[cfg(test)]
            test_load: None,
            ple_tier: None,
            prefix_cache: None,
            draft_model: None,
            draft_beside: None,
            draft_fp8: None,
            draft_head: None,
            draft_lookup: None,
            draft_tokens: None,
            precision: None,
            parts: Default::default(),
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
            room: None,
            formats_lost: None,
            effort_levels: None,
            kv_dtype: None,
            kv_fp8_values: None,
            indexer_kv_dtype: None,
            kv_scales: None,
            rope_scaling: Default::default(),
            embed_batch: None,
            pooling: None,
            parallel: None,
            switch_hold_secs: None,
            cards: None,
            nemochonk_transport: None,
        }
    }
}

pub(super) struct RegisteredModel {
    pub(super) id: String,
    pub(super) dir: PathBuf,
    pub(super) spec: ModelSpec,
    pub(super) tokenizer: Arc<Tokenizer>,
    pub(super) extra_eos_ids: Vec<i32>,
    pub(super) max_ctx: u64,
    /// The configured context (the total of the model's parallel slots) and the slots it is
    /// split over; `max_ctx` is one slot's share.
    pub(super) ctx_budget: ctx_budget::CtxBudget,
    /// Gemma 4 only: the model's template closes an empty thought channel after the generation
    /// prompt of a non-thinking request.
    pub(super) gemma_closes_thought: bool,
    /// The model's own chat template; `None`: the built-in text templates (no tool calling).
    pub(super) chat: Option<ChatTemplate>,
    /// The checkpoint encodes chats with the Qwen4 segment protocol
    /// (`ModelText::uses_qwen4_protocol`): it is rendered by `chat::render_qwen4_chat`, not by
    /// `chat`, and each segment is tokenized with its own special-token flag.
    pub(super) qwen4_protocol: bool,
    /// When present, the checkpoint encodes chats with the Mistral v15 / Tekken segment protocol
    /// (`ModelText::uses_tekken_protocol`): rendered by `chat::render_mistral_chat`.
    pub(super) tekken_meta: Option<crate::tokenizer::tekken::TekkenMeta>,
    /// How the family writes its reasoning and its tool calls.
    pub(super) format: OutputFormat,
    /// Sampler settings of a request that names none: the model's own `generation_config.json`.
    pub(super) gen_defaults: SamplerDefaults,
    /// The tokens the model must never emit (`ModelText::suppressed_ids`).
    pub(super) suppressed: Vec<u32>,
    /// The token a text without a template starts with (`ModelText::begin_id`).
    pub(super) begin_id: Option<i32>,
    /// Image and video input: what the model's vision tower is loaded for. `None`: text only.
    pub(super) vision: Option<VisionServe>,
    /// Why it has none, where the server's default would give it some
    /// ([`ModelRunOptions::images_left_out`]).
    pub(super) images_left_out: Option<String>,
    /// The model's own context limit (`ModelText::max_positions`), read once at registration.
    pub(super) n_ctx_train: Option<u64>,
    /// The longest context the model offers with its `--rope-scaling` (`engine::offered_ctx`):
    /// past `n_ctx_train` for a model whose card extends it.
    pub(super) n_ctx_max: Option<u64>,
    /// Audio input: what the model's encoder is loaded for. `None`: no audio.
    pub(super) audio: Option<audio_in::AudioServe>,
    /// Lanes the model is served with (`--parallel`; 1 = one request at a time).
    pub(super) lanes: usize,
    /// The cards its engines are on (`--cards`), each with the whole model and its share of `lanes`.
    pub(super) cards: usize,
    /// Model text resource handle (GGUF or tokenizer config side files).
    pub(super) text: ModelText,
    /// Whether this model serves embeddings (`/v1/embeddings`).
    pub(super) is_embedding: bool,
    /// Resolved packed token batch budget for embedding requests.
    pub(super) embed_batch: u64,
    /// Resolved default pooling strategy for embedding requests.
    pub(super) pooling: crate::model_spec::PoolingType,
    /// Minimum residency before a request for another model may swap this model out.
    pub(super) switch_hold: Duration,
}

impl RegisteredModel {
    /// The requests one engine of the model runs at once: what its features depend on.
    pub(super) fn card_lanes(&self) -> usize {
        self.lanes / self.cards.max(1)
    }
}

/// Reads `generation_config.json` text on top of `base`; a missing or unusable key keeps `base`.
pub(super) fn sampler_defaults_from_generation_config(mut d: SamplerDefaults, text: &str) -> SamplerDefaults {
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
        if let Some(p) = v.get("min_p").and_then(|x| x.as_f64()) {
            if p.is_finite() && (0.0..=1.0).contains(&(p as f32)) {
                d.min_p = p as f32;
            }
        }
    }
    d
}

/// Resolves sampler defaults for a registered model: `generation_config.json` overrides
/// [`ModelFamily::sampler_defaults`], which overrides [`SamplerDefaults::FALLBACK`].
pub(super) fn sampler_defaults_for_model(family: ModelFamily, generation_config: Option<&str>) -> SamplerDefaults {
    let base = SamplerDefaults::for_family(family);
    match generation_config {
        Some(text) => sampler_defaults_from_generation_config(base, text),
        None => base,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Lifecycle {
    Parked,
    Loading(usize),
    Ready(usize),
    Stopping,
    Failed(String),
}

impl Lifecycle {
    pub(super) fn as_str(&self) -> &'static str {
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
    pub(super) fn as_card_state(&self) -> CsState {
        match self {
            Self::Parked | Self::Failed(_) => CsState::CsOff,
            Self::Loading(_) => CsState::CsOpening,
            Self::Ready(_) => CsState::CsHeld,
            Self::Stopping => CsState::CsYielding,
        }
    }

    pub(super) fn as_backend_state(&self) -> BackendState {
        match self {
            Self::Parked => BackendState::BeParked,
            Self::Loading(_) => BackendState::BeLoading,
            Self::Ready(_) => BackendState::BeReady,
            Self::Stopping => BackendState::BeStopping,
            Self::Failed(_) => BackendState::BeFailed,
        }
    }
}

pub(super) struct EngineSlot {
    pub(super) weight_selection: crate::weight_patch::Active,
    pub(super) engine: Option<Box<dyn GenEngine>>,
    pub(super) resident_idx: Option<usize>,
    pub(super) lifecycle: Lifecycle,
    pub(super) detail: String,
    pub(super) since: Instant,
    pub(super) last_activity: Instant,
    pub(super) admin_parked: bool,
    pub(super) hold: bool,
    pub(super) active_requests: u64,
    /// Chat requests that arrived and are waiting for the card (a model load or another
    /// request), by model index.
    pub(super) waiting: Vec<u64>,
    pub(super) switches: u64,
    pub(super) last_switch_s: Option<f64>,
    /// The model a switch is for, from the release of the old model until the new one is ready
    /// or the switch ends (reported as `switching_to`; decides nothing).
    pub(super) disabled_taps: std::collections::BTreeMap<usize, u8>,
    pub(super) live_views: std::collections::BTreeMap<usize, u8>,
    pub(super) loaded_taps_off: u8,
    /// The load that runs or ran last, and who asked for it (decides nothing).
    pub(super) loads: load_origin::Loads,
    pub(super) switching_for: Option<usize>,
    pub(super) last_warmup_s: Option<f64>,
    pub(super) last_live_json: Option<String>,
    /// The newest `request` event (for `/gaudium/live`, which a polling client reads).
    pub(super) last_request_json: Option<String>,
    pub(super) hbm_bytes: Option<[u64; 5]>,
    /// How the resident model runs, read from its loaded engine.
    pub(super) facts: Option<RunFacts>,
    /// Prefix reuse of the resident engine as of its last request (`None`: no engine, or one
    /// without it).
    pub(super) prefix_monitor: Option<crate::engine::nemochonk::runtime::scheduler::host::Monitor>,
    pub(super) prefix: Option<crate::engine::qwen3::prefix_cache::PrefixStats>,
    /// The resident engine's host-RAM tier as of its last request (`None`: no engine, or one
    /// without it).
    pub(super) host_tier: Option<crate::engine::qwen3::host_tier::TierFacts>,
    /// A chat request ended and the engine has not had its idle time since
    /// (`AppState::idle_work`).
    pub(super) idle_due: bool,
    /// Per model: the features on the NIC cores asked for that its load left off, and why
    /// (`None`: not loaded in this process yet). Shown in `/props`.
    pub(super) insight_off: Vec<Option<Vec<crate::nic::options::Unavailable>>>,
    /// Set when device drain, `synDeviceRelease`, or `synDestroy` failed during engine teardown,
    /// refusing automatic card handoff/reuse until operator intervention.
    pub(super) teardown_failed: Option<String>,
}

impl EngineSlot {
    /// Where the engine stands, for whoever asks the server how it is. A model whose worker has
    /// failed is not ready, whether idle, tearing down mid-request, or waiting for `teardown_failed`
    /// to be recorded.
    pub(super) fn shown(&self) -> Lifecycle {
        if self.teardown_failed.is_none() && self.worker_failed() {
            return Lifecycle::Failed(WORKER_FAILED.into());
        }
        self.lifecycle.clone()
    }

    // TODO(proof #1217): `worker_failed` holds whenever any Direct worker of this server
    // has failed, regardless of lifecycle state transitions during teardown.
    pub(super) fn worker_failed(&self) -> bool {
        crate::engine::direct_left::one_failed()
    }
}

/// What a person has to know while a worker has failed and nothing has closed it yet.
pub(super) const WORKER_FAILED: &str = "the worker of the model has failed and may still hold the card; let nothing else open the card and read the log";

pub(super) struct EventHubState {
    pub(super) seq: u64,
    pub(super) ring: VecDeque<(u64, String)>,
    pub(super) closed: bool,
}

pub(super) struct EventHub {
    pub(super) mu: Mutex<EventHubState>,
    pub(super) cv: Condvar,
}

impl EventHub {
    pub(super) fn new() -> Self {
        Self {
            mu: Mutex::new(EventHubState {
                seq: 0,
                ring: VecDeque::new(),
                closed: false,
            }),
            cv: Condvar::new(),
        }
    }

    pub(super) fn publish(&self, json: String) -> u64 {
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

    pub(super) fn since(&self, after: u64, wait: Duration) -> (Vec<(u64, String)>, bool) {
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

    pub(super) fn last_seq(&self) -> u64 {
        self.mu.lock().unwrap().seq
    }

    pub(super) fn close(&self) {
        self.mu.lock().unwrap().closed = true;
        self.cv.notify_all();
    }
}

pub(super) struct AppState {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) images: Option<images::Service>,
    pub(super) dfusion: Option<(usize, crate::dfusion::Runtime)>,
    pub(super) comparison: Option<direct::Comparison>,
    pub(super) cfg: ServerConfig,
    pub(super) models: Vec<RegisteredModel>,
    /// The models no load of this start's settings can serve, by id, and why ([`launch_checks`]).
    pub(super) refused: Refusals,
    pub(super) slot: Mutex<EngineSlot>,
    /// Serializes device-level load/generate/unload operations without blocking status reads.
    pub(super) card_op: Mutex<()>,
    /// The server's membership in the card queue (`--card-queue`); `None`: not a member.
    pub(super) card: Option<Arc<card_queue::CardQueue>>,
    /// What a cancel by reply id reaches (`POST /v1/chat/completions/control`, a DELETE or a
    /// cancel of a response): every generation the reply runs.
    pub(super) cancels: Mutex<HashMap<String, Arc<CancelEntry>>>,
    pub(super) next_req_id: AtomicU64,
    pub(super) hub: EventHub,
    /// Data types of a model's step graph by `(model, fp8 weights, routed experts, KV cache dtype,
    /// where the routed experts are)`.
    #[allow(clippy::type_complexity)]
    pub(super) dtypes: Mutex<HashMap<(usize, bool, bool, &'static str, String), Option<crate::engine::qwen3_traffic::StepDtypes>>>,
    /// Chat requests take turns on the card through this queue (model load + generation in one turn).
    pub(super) turns: TurnQueue,
    /// The MCP proxy (off unless the server was started with `--mcp-proxy`).
    pub(super) proxy: proxy::McpProxy,
    /// The certificate of the HTTPS listener; `None`: plain HTTP only.
    pub(super) tls: Option<crate::tls::TlsServer>,
    /// The host-RAM tier of prefix reuse (`--cache-ram`): entries outlive the engine that made
    /// them (another model, the idle release). `None`: off.
    pub(super) host_cache: Option<Arc<crate::cache_ram::SharedCache>>,
    /// The lane queues of models served with `--parallel` lanes.
    pub(super) lanes: lanes::LaneHub,
    /// The recent chat requests (`/gaudium/requests`, `/v1/streams/lookup`); reported only.
    pub(super) recent: requests::RecentRequests,
    /// The context of the last request that asked for the NIC-core readouts
    /// (`/gaudium/insight/passage`); shown only.
    pub(super) insight_ctx: Mutex<insight::Contexts>,
    /// How long a streamed chat reply goes without a write before a keep-alive goes out (ms):
    /// [`SSE_HEARTBEAT`] in service, shorter in tests.
    pub(super) stream_heartbeat_ms: AtomicU64,
    /// Past responses of `POST /v1/responses` (bounded; `response_store.rs`), and the request
    /// context of those still being generated.
    pub(super) responses: response_store::ResponseStore,
    /// The file store of the Files API; `None`: off (no `--files-dir`).
    pub(super) files: Option<Arc<file_store::FileStore>>,
    /// The batch queue (`--batch-dir`); `None`: off.
    pub(super) batches: Option<Arc<batches::BatchStore>>,
    /// The next turns that are read ahead (`--turn-prefill`, `turn_prefill.rs`).
    pub(super) turn: turn_prefill::TurnPrefill,
    pub(super) fault_exit: fault_exit::FaultExit,
    /// Which build of the chat page this server serves.
    pub(super) ui_page: ui_page::Page,
    pub(super) refused_prompts: refused_prompts::RefusedPrompts,
    /// Shared Gaudi 2 VDEC / CPU media decode runtime and verified split buffer/slot pool.
    pub(super) media: Mutex<crate::media::MediaRuntime>,
    /// Per-model dynamic batching queue for `/v1/embeddings` requests.
    pub(super) embeds: embeddings::EmbedHub,
}
