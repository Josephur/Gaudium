//! What a load is asked for: the one configuration every family reads (its name is older than the families).

use std::path::PathBuf;
use std::sync::Arc;
use crate::engine::shared::kv::TILE_MAX;
use crate::engine::rope;
use crate::engine::shared::kv::KV_CHUNK;
use crate::engine::shared::moe_cache_tier::MoeCacheTier;

#[derive(Debug, Clone)]
pub struct Qwen3Config {
    /// Host prefix-store reservation carried into the PLE placement plan.
    pub prefix_ram_reservation: Option<u64>,
    /// Private prompt state for standalone Qwen4 decode comparisons.
    pub q4_save_prefill: Option<PathBuf>,
    pub q4_resume_prefill: Option<PathBuf>,
    /// Use the Wave K=0 graph for each prompt token in a standalone comparison.
    pub q4_step_prefill: bool,
    /// The mixed server has a separate Qwen4 target for --mme-buckets-v2.
    pub mixed_bucket_server: bool,
    pub ple_tier: Option<crate::engine::shared::ple_tier::PleTier>,
    /// Unused host prompt-cache budget (bytes) reserved beside Direct PLE RAM (`None` = use default).
    pub ple_prefix_reserve: Option<u64>,
    pub model_dir: PathBuf,
    pub kernels_dir: PathBuf,
    pub max_ctx: u64,
    pub cache_dir: Option<PathBuf>,
    pub no_cache: bool,
    pub prefill_tile: u64,
    /// [prefill] Prefill levers, `k=v[,k=v..]` (`engine/qwen3/prefill.rs`); `None`:
    /// `GAUDIUM_PREFILL`, else the defaults.
    pub prefill: Option<String>,
    pub verbose: bool,
    /// `--mind-reader`: the probes file of this model (`nic::options::probes_for`), if any.
    pub probes_file: Option<PathBuf>,
    /// Startup edits for this model in checkpoint order.
    pub live_patches: Vec<std::sync::Arc<crate::weight_patch::Patch>>,
    pub weight_patch: Option<std::sync::Arc<crate::weight_patch::Patch>>,
    /// `--steer`: the steering patch of this model (`nic::options::steer_for`), if any.
    pub steer_file: Option<crate::steer::Source>,
    /// Largest image (in patches) the vision tower is planned for; 0 = no image input.
    pub vision_max_patches: u64,
    /// Image tokens one request may hold (0 = the tokens of one largest image).
    pub vision_max_tokens: u64,
    /// Audio soft tokens one request may hold (models with an audio encoder); 0 = no audio input.
    pub audio_max_tokens: u64,
    /// Patch counts whose tower recipes are compiled at start-up (others on first use).
    pub vision_precompile: Vec<u64>,
    /// Further patch counts whose tower recipes `build_cache` compiles into the recipe cache
    /// (image sizes a load compiles on their first use). A load ignores them.
    pub vision_cache_sizes: Vec<u64>,
    /// Evaluate the tower's GELU with the BF16 kernel (default: in F32).
    pub vision_gelu_bf16: bool,
    /// Where the shared Qwen vision tower runs (`VisCard` default, or `VisHost` on host CPU with
    /// zero HBM reserved).
    pub vision_device: crate::verified::VisDevice,
    /// Host RAM budget (bytes) for one host-vision image encode (`0` = automatic against live
    /// available host/cgroup memory minus reserve).
    pub vision_host_budget_bytes: u64,
    /// Speculative decoding (`--spec`); `None` = the non-speculative `K = 0` engine.
    pub spec: Option<crate::engine::shared::spec::SpecConfig>,
    /// [moe/fp8] Device precision of the projection / MLP weight matrices (`engine/fp8_graph.rs`).
    pub precision: crate::engine::fp8_graph::WeightPrecision,
    /// [moe/fp8] Activation-scale table of the FP8 graphs. Default: `GAUDIUM_FP8_ACT`, else
    /// `<model_dir>-gaudium-pc/act_scales_lc.txt`.
    pub fp8_act: Option<PathBuf>,
    /// [moe/fp8] Optional directory caching the quantised FP8 matrices (or `GAUDIUM_FP8_CACHE`).
    pub fp8_cache: Option<PathBuf>,
    /// [moe/fp8] Calibration load: BF16 graphs, every prefill records the GEMM input sites.
    pub fp8_calibrate: bool,
    /// Device precision of the readout matrix (`--lm-head`, `engine/lm_head.rs`): BF16 (default)
    /// or the opt-in FP8 codes.
    pub lm_head: crate::engine::lm_head::LmHeadPrecision,
    /// [moe] Requested MoE execution form (`--moe-form`: `auto`, `dense`, `routed`).
    pub moe_form: crate::verified::IkMoeForm,
    /// [moe] Routed MoE form: stacked BF16 experts read through the vendor expert-select node
    /// (decode reads only the routed experts); default: the dense-masked wide MLP.
    pub moe_routed: bool,
    /// [moe] HBM cap of the routed form's expert tensors in MiB (`--moe-cache-mb`); 0 = every
    /// expert on the card. Experts past the cap live in host memory (`engine/moe_slots.rs`).
    pub moe_cache_mb: u64,
    /// [moe] Host memory the slot cache may keep spilled experts in, MiB
    /// (`--moe-cache-host-mb`); 0 = as many layers as the cap is spread over best.
    pub moe_cache_host_mb: u64,
    /// [moe] Where the experts past the cap are kept (`--moe-cache-tier`).
    pub moe_cache_tier: MoeCacheTier,
    /// [moe] The model takes the lanes of `lanes` (`--moe-lanes`).
    pub moe_lanes: bool,
    /// Prompt-tail tile lengths `1..=N` whose prefill recipes are loaded (compiled on a recipe
    /// cache miss) while the engine loads, so the first request of a prompt length does not pay
    /// for them inside its time to first token. 0 = on first use (the default).
    pub prefill_warm_rows: u64,
    /// Per-request device state reset: `auto` (default), `dirty` or `full`
    /// (`engine/request_reset.rs`); `None` reads `GAUDIUM_REQUEST_RESET`.
    pub request_reset: Option<String>,
    /// [step] Step-recipe options: DeltaNet verify state, drafter precision / readout width,
    /// device traces (`engine/step_opts.rs`).
    pub step: crate::engine::step_opts::StepOpts,
    /// Prefix reuse across requests: positions of the previous prompt whose recurrent state is
    /// kept on the device so that a later request resumes there (`engine/shared/prefix_cache.rs`).
    /// 0 = off. A load keeps as many as fit beside the rest of its plan.
    pub prefix_slots: u64,
    /// [Direct Gemma 4] A second drafter beside the one of `spec`, which the engine hands over to where it
    /// brings more (`--draft-beside`).
    pub draft_beside: Option<PathBuf>,
    /// `prefix_slots` was asked for on the command line (a server's default prefix cache is
    /// not): an engine that keeps no prefix refuses or reports it (`option_support`).
    pub prefix_cache_asked: bool,
    /// [Direct] The prefix parking a worker process was told to plan, `(slots, rows per slot)`:
    /// the process that plans the HBM decides it from `--prefix-park-gb` (`None` there).
    pub park_told: Option<(u64, u64)>,
    /// [Direct Qwen3.8] Whether a long BF16 load runs 512-row prompt tiles, once the process that
    /// plans the HBM has settled it (`direct::kept_config`); its worker is told. `None`: not settled.
    pub direct_tall: Option<bool>,
    /// [Direct] The bytes for commands a load of one lane has beyond the common ones
    /// (`direct_owner::CommandArea::WIDE`, or 0), once the process that plans the HBM has settled it; its
    /// worker reads it from the profile it was started on. `None`: not settled, and counted as 0.
    pub more_commands: Option<u64>,
    /// `--prefix-park-gb` / `--prefix-park-rows` as asked for this model (`None`: it does not
    /// park): its own values, else the plain ones (`prefix_park::config_for`).
    pub park: Option<crate::prefix_park::Config>,
    /// `--prompt-store` / `--prompt-save`: prompts kept on disk (`None`: off).
    pub prompt_store: Option<crate::prompt_store::Config>,
    /// The host-RAM tier of prefix reuse: the server's store (`cache_ram.rs`). `None`: this
    /// engine keeps nothing in host memory.
    pub host_cache: Option<Arc<crate::cache_ram::SharedCache>>,
    /// `--cache-ram` was given (the store's default share is not asked).
    pub cache_ram_asked: bool,
    /// [kv8] Element type of the trunk's K/V caches (`--kv-cache`).
    pub kv_dtype: crate::verified::KvDtype,
    /// What was asked of the values beside BF16 keys: FP8 (`--kv-cache bf16-fp8`), BF16
    /// (`--kv-cache bf16`) or nothing (`core::kv_cache::fp8_values_unasked`).
    pub kv_fp8_values: Option<bool>,
    /// Element type of sparse-attention indexer keys (`--indexer-cache fp8|bf16`; `None`: family default).
    pub indexer_kv_dtype: Option<crate::verified::KvDtype>,
    /// Positions past the model's own context (`--rope-scaling`).
    pub rope_scaling: rope::RopeScaling,
    /// [kv8] The K/V calibration an FP8 load builds its scale tables from (`--kv-scales`);
    /// `None`: `<model_dir>-gaudium-pc/kv_scales.txt`.
    pub kv_scales: Option<PathBuf>,
    /// [kv8] Calibration load (`gaudium --kv-calibrate`): BF16 caches, read back after every
    /// prefill for their per-head maxima.
    pub kv_calibrate: bool,

    /// Requests served at once (`--parallel`): lanes with their own K/V rows, recurrent state
    /// and prefix table, decoded together in batched steps. 1 = one request at a time.
    pub lanes: u64,
    /// Explicitly run in embedding mode (`--embeddings`).
    pub embed_mode: bool,
    /// Packed sequence batch budget (`--embed-batch`, `64..=4096`, default `512`).
    pub embed_batch: u64,
    /// Override embedding pooling strategy (`--pooling`).
    pub embed_pooling: Option<crate::model_spec::PoolingType>,
    /// Comma-separated PCI addresses for multi-card Direct engines (e.g. `01:00.0,02:00.0,03:00.0,04:00.0`).
    pub cards: Option<String>,
    /// This load is the one on card number `n` of `cards`, each of which holds the whole model.
    pub card_at: Option<crate::engine::multi_card::Seat>,
    /// Optional explicit usable Direct-SCAL HBM cap in bytes (a user cap such as `--hbm-gib` or
    /// the parent's resolved minimum budget across an alias's selected cards). Never raises
    /// capacity above the physical card's own `direct_hbm::limit_of(dram)` and never masks a
    /// missing or unknown selected card.
    pub hbm_limit_bytes: Option<u64>,
    /// Multi-card inter-stage transport config for NemoChonk (default: `HostMemory`, network firmware OFF).
    pub nemochonk_transport: crate::engine::multi_card::transport::TransportConfig,
    /// Optional shared slot populated if [`HpuDevice::drop`] fails to confirm clean teardown.
    pub teardown_err: Option<std::sync::Arc<std::sync::Mutex<Option<String>>>>,
    /// Asks this load to end before the engine is ready (an unload, a switch to another model).
    pub load_stop: crate::signals::LoadStop,
}

impl Qwen3Config {
    /// The cards that hold a whole load of this model beside each other, this one with them.
    pub fn beside(&self) -> u64 {
        let list = self.cards.as_deref().filter(|_| self.card_at.is_some());
        list.map_or(1, |l| l.split(',').filter(|c| !c.trim().is_empty()).count().max(1) as u64)
    }

    pub fn new(model_dir: PathBuf, kernels_dir: PathBuf) -> Self {
        Self {
            prefix_ram_reservation: None,
            q4_save_prefill: None,
            q4_resume_prefill: None,
            q4_step_prefill: false,
            mixed_bucket_server: false,
            ple_tier: None,
            ple_prefix_reserve: None,
            model_dir,
            kernels_dir,
            max_ctx: KV_CHUNK,
            cache_dir: None,
            no_cache: false,
            prefill_tile: TILE_MAX,
            prefill: None,
            verbose: false,
            probes_file: crate::nic::options::get().probes_for(None),
            live_patches: Vec::new(),
            weight_patch: crate::weight_patch::options().for_model(None),
            steer_file: crate::nic::options::get().steer_for(None),
            vision_max_patches: 0,
            vision_max_tokens: 0,
            audio_max_tokens: 0,
            vision_precompile: Vec::new(),
            vision_cache_sizes: Vec::new(),
            vision_gelu_bf16: false,
            vision_device: crate::verified::VisDevice::VisCard,
            vision_host_budget_bytes: 0,
            spec: None,
            precision: crate::engine::fp8_graph::WeightPrecision::Auto,
            fp8_act: None,
            fp8_cache: None,
            fp8_calibrate: false,
            lm_head: crate::engine::lm_head::LmHeadPrecision::Bf16,
            moe_form: crate::verified::IkMoeForm::IkMoeAuto,
            moe_routed: false,
            moe_cache_mb: 0,
            moe_cache_host_mb: 0,
            moe_cache_tier: MoeCacheTier::Auto,
            moe_lanes: true,
            prefill_warm_rows: 0,
            request_reset: None,
            step: crate::engine::step_opts::StepOpts::from_env(),
            prefix_slots: 0,
            prefix_cache_asked: false,
            park_told: None,
            draft_beside: None,
            direct_tall: None,
            more_commands: None,
            park: crate::prefix_park::config_for(None),
            prompt_store: crate::prompt_store::config(),
            host_cache: None,
            cache_ram_asked: false,
            kv_dtype: crate::verified::KvDtype::KvBf16,
            kv_fp8_values: None,
            indexer_kv_dtype: None,
            rope_scaling: rope::RopeScaling::Auto,
            kv_scales: None,
            kv_calibrate: false,

            lanes: 1,
            embed_mode: false,
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            embed_pooling: None,
            cards: std::env::var("GAUDIUM_CARDS").ok().filter(|s| !s.trim().is_empty()),
            card_at: None,
            hbm_limit_bytes: None,
            nemochonk_transport: crate::engine::multi_card::transport::TransportConfig::default(),
            teardown_err: None,
            load_stop: crate::signals::LoadStop::default(),
        }
    }
}
